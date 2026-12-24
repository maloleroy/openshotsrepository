"""Search the published results of a circuit, or of the circuits similar to it."""

import heapq
import logging
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import datetime
from itertools import islice
from typing import Any
from uuid import UUID

from qiskit import QuantumCircuit

from openshots.circuits import physical_form
from openshots.client import OSRClient
from openshots.ideal import Comparison, SearchReport, Verdict, ideal_form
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
    filters: dict[str, Any],
    report: SearchReport,
) -> Iterator[Collection]:
    """List the results of similar circuits, newest first.

    `filters` are those of the server. `backend` is a name, or a Qiskit backend whose
    target says which gates take no time.
    """
    if match == "ideal":
        return _search_ideal(client, circuit, filters, report)
    # Older versions stored circuits without their physical form.
    found = [client.iter_collections(circuit=circuit, **filters)]
    if match == "physical":
        # Circuits that were stored without their backend kept the gates that are free.
        forms = physical_form(circuit, free_gates(backend)), physical_form(circuit)
        for digest in {form.hash for form in forms if form is not None}:
            found.append(client.iter_collections(physical_hash=digest, **filters))
    return islice(_merge(*found), filters.get("limit"))


def _merge(*lists: Iterator[Collection]) -> Iterator[Collection]:
    def age(collection: Collection) -> tuple[datetime, UUID]:
        created_at = datetime.fromisoformat(collection.metadata["created_at"])
        return created_at, UUID(collection.id)

    previous = None
    for collection in heapq.merge(*lists, key=age, reverse=True):
        if collection.id != previous:
            yield collection
        previous = collection.id


def _search_ideal(
    client: OSRClient,
    circuit: QuantumCircuit,
    filters: dict[str, Any],
    report: SearchReport,
) -> Iterator[Collection]:
    exact = circuit_to_hash(circuit)
    comparison = Comparison(ideal_form(circuit))
    server = ServerRuns(client)

    def compare(record: Mapping[str, Any]) -> Verdict:
        if record["circuit_hash"] == exact:
            return Verdict.MATCH
        if record["circuit_id"] is None:
            return Verdict.UNDECIDED
        if comparison.full or server.downloaded > MAX_DOWNLOAD:
            return Verdict.UNCHECKED
        found = server.circuit(record["circuit_id"])
        if found is None or found.exact != record["circuit_hash"]:
            return Verdict.UNDECIDED
        form = found.form
        if form is None:
            return Verdict.UNDECIDED
        return comparison.check((form.hash, form.outputs), lambda: form)

    limit = filters.pop("limit", None)
    filters.setdefault("n_qubits", circuit.num_clbits)
    listed = client.iter_collections(**filters)
    verdicts: dict[str, Verdict] = {}
    count = 0
    for collection in islice(listed, MAX_LISTED):
        if limit is not None and count >= limit:
            return
        record = collection.metadata
        name = record["circuit_id"] or record["circuit_hash"] or collection.id
        if name not in verdicts:
            verdicts[name] = compare(record)
            totals = Counter(verdicts.values())
            report.matched = totals[Verdict.MATCH]
            report.rejected = totals[Verdict.NO_MATCH]
            report.undecided = totals[Verdict.UNDECIDED]
            report.unchecked = totals[Verdict.UNCHECKED]
        if verdicts[name] == Verdict.MATCH:
            count += 1
            yield collection
    report.truncated = next(listed, None) is not None
    report.finished = True
    if not report.complete:
        log.warning("OSR may have missed results of similar circuits: %s", report)
