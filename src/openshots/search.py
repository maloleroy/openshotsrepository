"""Search the published results of a circuit, or of the circuits similar to it."""

import heapq
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from itertools import islice, repeat
from typing import Any
from uuid import UUID

from qiskit import QuantumCircuit

from openshots.circuits import physical_form
from openshots.client import OSRClient, check_limit
from openshots.ideal import Comparison, SearchReport, Verdict, ideal_form
from openshots.layouts import BitOrder, bit_order, is_unchanged
from openshots.models import Collection, circuit_to_hash
from openshots.runs import Match
from openshots.samplers import free_gates
from openshots.server import MAX_DOWNLOAD, MAX_LISTED, ServerRuns

log = logging.getLogger(__name__)


def search(
    client: OSRClient,
    circuit: QuantumCircuit,
    match: Match,
    backend: Any,
    filters: Mapping[str, Any],
    report: SearchReport,
) -> Iterator[Collection]:
    """List the results of similar circuits, newest first, in the bits of `circuit`.

    `filters` are those of the server. `backend` is a name, or a Qiskit backend whose
    target says which gates take no time.
    """
    exact = circuit_to_hash(circuit)
    # Circuits that were stored without their backend kept the gates that are free.
    forms = physical_form(circuit, free_gates(backend)), physical_form(circuit)
    outputs = {form.hash: form.outputs for form in forms if form is not None}
    comparison = Comparison(ideal_form(circuit)) if match == "ideal" else None
    server = ServerRuns(client)
    verdicts: dict[tuple[str, str | None, int], tuple[Verdict, BitOrder | None]] = {}
    # Other circuits, which anyone can publish, do not use up the limits of close ones.
    read, downloaded = Counter[bool](), Counter[bool]()

    def compare(
        record: Mapping[str, Any], close: bool
    ) -> tuple[Verdict, BitOrder | None]:
        """Also say how to move the bits of the result, or None to keep them.

        `close` results are those that the server lists for a hash of this circuit.
        """
        if record["n_qubits"] != circuit.num_clbits:
            return Verdict.UNDECIDED if close else Verdict.NO_MATCH, None
        if record["circuit_hash"] == exact:
            return Verdict.MATCH, None
        if record["circuit_id"] is None:
            return Verdict.UNDECIDED, None
        if (
            downloaded[close] > MAX_DOWNLOAD
            or read[close] >= MAX_LISTED
            or not close
            and comparison is not None
            and comparison.full
        ):
            return Verdict.UNCHECKED, None
        before = server.downloaded
        found = server.circuit(record["circuit_id"])
        read[close] += 1
        downloaded[close] += server.downloaded - before
        if (
            found is None
            or found.form is None
            or found.exact != record["circuit_hash"]
            or found.width != record["n_qubits"]
        ):
            return Verdict.UNDECIDED, None
        form = found.form
        if form.hash in outputs:
            order = bit_order(form.outputs, outputs[form.hash])
            if order is None:
                return Verdict.UNDECIDED, None
            return Verdict.MATCH, None if is_unchanged(order) else order
        if comparison is None:
            return Verdict.UNDECIDED, None
        return comparison.check((form.hash, form.outputs), lambda: form), None

    filters = dict(filters)
    limit = filters.pop("limit", None)
    check_limit(limit)
    # Older versions stored circuits without their physical form.
    same = [client.iter_collections(circuit_hash=exact, **filters)]
    if filters.get("n_qubits") is None:
        filters["n_qubits"] = circuit.num_clbits
    for digest in outputs:
        same.append(client.iter_collections(physical_hash=digest, **filters))
    others = client.iter_collections(**filters) if match == "ideal" else iter(())
    count = 0
    warned = False
    for collection, close in _merge(same, islice(others, MAX_LISTED)):
        if limit is not None and count >= limit:
            return
        record = collection.metadata
        name = record["circuit_id"] or record["circuit_hash"] or collection.id
        key = name, record["circuit_hash"], record["n_qubits"]
        if key not in verdicts:
            verdicts[key] = compare(record, close)
            totals = Counter(verdict for verdict, _ in verdicts.values())
            report.matched = totals[Verdict.MATCH]
            report.rejected = totals[Verdict.NO_MATCH]
            report.undecided = totals[Verdict.UNDECIDED]
            report.unchecked = totals[Verdict.UNCHECKED]
        verdict, order = verdicts[key]
        if verdict == Verdict.MATCH:
            count += 1
            yield replace(collection, bit_order=order)
        elif close and not warned:
            # Said now, because the caller may stop before the end.
            warned = True
            log.warning(
                "OSR leaves out results of circuit %s, and of any other for which the "
                "order of the bits cannot be checked",
                name,
            )
    report.truncated = next(others, None) is not None
    report.finished = True
    if not report.complete:
        log.warning("OSR may have missed results of similar circuits: %s", report)


def _merge(
    same: Sequence[Iterator[Collection]], others: Iterator[Collection]
) -> Iterator[tuple[Collection, bool]]:
    """Join lists sorted from the newest, and say if each result is in the first ones."""

    def age(item: tuple[Collection, bool]) -> tuple[datetime, UUID]:
        created_at = datetime.fromisoformat(item[0].metadata["created_at"])
        return created_at, UUID(item[0].id)

    lists = [zip(each, repeat(True)) for each in same]
    previous = None
    # Of several equal items, the merge gives that of the first list before the others.
    for item in heapq.merge(*lists, zip(others, repeat(False)), key=age, reverse=True):
        if item[0].id != previous:
            yield item
        previous = item[0].id
