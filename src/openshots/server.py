"""Runs of an OSR server: checked before they are used, uploaded on request.

A server only lists the runs of its caller and the public ones. The checks establish
that the records are consistent: the circuit is the one that was asked for, and the
counts are those that the contributor sent. They cannot establish that the contributor
measured them. Public results are as trustworthy as their contributors.
"""

import hashlib
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import islice
from typing import Any

from qiskit import QuantumCircuit

from openshots.circuits import PhysicalForm, parse_form
from openshots.client import OSRClient
from openshots.keys import without_password
from openshots.models import Collection
from openshots.replay import MAX_RUN_SHOTS, Histogram
from openshots.runs import Outputs, Query, Run
from openshots.samplers import canonical_text

log = logging.getLogger(__name__)

MAX_LISTED = 1000
"""Number of runs examined on a server for one circuit."""
MAX_ENTRIES = 1_000_000
"""Largest number of different outcomes in a run that is used."""
MAX_DOWNLOAD = 100_000_000
"""Size of the circuits read for one lookup, in bytes. Public ones can be large."""
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


@dataclass(frozen=True)
class ServerCircuit:
    """A circuit whose hashes were compared with the documents that they describe."""

    exact: str
    width: int
    form: PhysicalForm | None


@dataclass
class ServerRuns:
    """The runs of a server, as a place to look up."""

    client: OSRClient
    _circuits: dict[str, ServerCircuit | None] = field(default_factory=dict)
    _documents: dict[str, str | None] = field(default_factory=dict)
    """Texts of the artifacts whose hash was checked. None for those not kept."""
    _collections: dict[str, Collection] = field(default_factory=dict)
    downloaded: int = 0
    """Total size of the circuits read until now."""

    @property
    def url(self) -> str:
        """Address of the server, without the password that it can have."""
        return without_password(str(self.client.base_url)).rstrip("/")

    @property
    def account(self) -> str | None:
        """ID of the account whose private runs the server can list."""
        return self.client.account_id

    def find(self, query: Query) -> Iterator[Run]:
        """Runs accepted by the query whose circuit could be checked."""
        after, before = query.executed_after, query.executed_before
        listed = self.client.iter_collections(
            backend=query.backend,
            n_qubits=query.width,
            result_kind="hardware_counts",
            circuit_association="confirmed",
            sampler_options=query.options,
            circuit_hash=query.exact,
            physical_hash=query.physical,
            executed_after=None if after is None else after.isoformat(),
            executed_before=None if before is None else before.isoformat(),
            calibration_id=query.calibration_id,
        )
        seen = set()
        limit = self.downloaded + MAX_DOWNLOAD
        for collection in islice(listed, MAX_LISTED):
            if self.downloaded > limit:
                log.warning("OSR stopped a lookup on %s: too much data", self.url)
                return
            run = self._read(collection)
            if run is not None and run.id not in seen and query.accepts(run):
                seen.add(run.id)
                yield run

    def histogram(self, run: Run) -> Histogram:
        # Reading a collection checks its checksums, the order of states and the total.
        counts = self._collections[run.details["collection_id"]].values(as_int=True)
        return Histogram.from_counts(run.width, counts)

    def form(self, run: Run) -> str | None:
        circuit = self.circuit(run.details["circuit_id"])
        return circuit.form.text if circuit is not None and circuit.form else None

    def circuit(self, circuit_id: str) -> ServerCircuit | None:
        """Read a circuit, or return None if it does not have the hashes it gives."""
        if circuit_id not in self._circuits:
            self._circuits[circuit_id] = self._read_circuit(circuit_id)
        return self._circuits[circuit_id]

    def _read(self, collection: Collection) -> Run | None:
        """Describe a run, or return None if it cannot be used."""
        record = collection.metadata
        circuit_id, shots = record["circuit_id"], record["shots"]
        options = record["sampler_options"]
        if (
            record["result_kind"] != "hardware_counts"
            or record["circuit_association"] != "confirmed"
            or options is None
            or circuit_id is None
            or not 1 <= shots <= MAX_RUN_SHOTS
            or record["entries"] > MAX_ENTRIES
        ):
            return None
        circuit = self.circuit(circuit_id)
        if (
            circuit is None
            or circuit.exact != record["circuit_hash"]
            or circuit.width != record["n_qubits"]
        ):
            return None
        executed_at = record["executed_at"] and datetime.fromisoformat(
            record["executed_at"]
        )
        # The contributor's own identifier tells copies of one measurement apart from
        # independent ones.
        run_id = record["metadata"].get("run_id")
        known = isinstance(run_id, str) and UUID.fullmatch(run_id)
        self._collections[collection.id] = collection
        return Run(
            id=run_id if known else collection.id,
            backend=record["backend"],
            width=record["n_qubits"],
            options=canonical_text(options),
            exact=circuit.exact,
            physical=circuit.form.hash if circuit.form else None,
            outputs=circuit.form.outputs if circuit.form else None,
            shots=shots,
            server=self.url,
            # Whatever is not known to be public stays with this account.
            account=None if collection.state == "public" else self.account,
            executed_from=executed_at,
            executed_to=executed_at,
            calibration_id=record["calibration_id"],
            details={
                "collection_id": collection.id,
                "circuit_id": circuit_id,
                "state": collection.state,
                "contributor": collection.contributor,
            },
        )

    def _read_circuit(self, circuit_id: str) -> ServerCircuit | None:
        record = self.client.find_resource("circuits", circuit_id)
        if record is None:
            return None
        exact = record["circuit_hash"]
        if not self._check(record["fingerprint_artifact_id"], exact, keep=False):
            return None
        circuit = ServerCircuit(exact=exact, width=record["n_clbits"], form=None)
        physical = record["physical"]
        if physical is None:
            return circuit
        if not self._check(physical["artifact_id"], physical["hash"], keep=True):
            return None
        text = self._documents[physical["hash"]] or ""
        outputs = read_outputs(physical["outputs"], text)
        if outputs is None or len(outputs) != circuit.width:
            return None
        return replace(circuit, form=PhysicalForm(text, outputs))

    def _check(self, artifact_id: str, sha256: str, *, keep: bool) -> bool:
        """Whether an artifact has the hash that a circuit gives for it."""
        if self._documents.get(sha256) is None and (
            keep or sha256 not in self._documents
        ):
            content = self.client.get_artifact(artifact_id)
            self.downloaded += len(content)
            if hashlib.sha256(content).hexdigest() != sha256:
                return False
            text = content.decode(errors="replace") if keep else None
            self._documents[sha256] = text
        return True

    def upload(
        self,
        run: Run,
        histogram: Histogram,
        circuit: QuantumCircuit,
        *,
        form: PhysicalForm | None,
        options: Mapping[str, Any] | None,
        result_kind: str,
        job_id: str | None,
        execution: Mapping[str, Any],
        metadata: Mapping[str, Any],
        private: bool,
    ) -> str:
        """Store a run. Returns the ID of its collection."""
        record = self.client.store_circuit(circuit, form=form, private=private)
        created = self.client.create_resource(
            "executions",
            {
                "backend": run.backend,
                "circuit_id": record["id"],
                "job_id": job_id,
                "data": dict(execution),
            },
            private=private,
        )
        collection = self.client.store_collection(
            histogram.to_counts(),
            metadata={
                "result_kind": result_kind,
                "n_qubits": run.width,
                "backend": run.backend,
                "circuit_hash": record["circuit_hash"],
                "circuit_id": record["id"],
                "execution_id": created["id"],
                "circuit_association": "confirmed",
                "sampler_options": options,
                "metadata": {**metadata, "run_id": run.id},
            },
            idempotency_key=run.id,
            private=private,
        )
        return collection.id


def read_outputs(data: Any, text: str) -> Outputs | None:
    """Check where a contributor says that the classical bits of a circuit come from.

    Each measurement of the circuit must set exactly one bit.
    """
    outputs: list[tuple[int, int] | None] = []
    for output in data if isinstance(data, list) else []:
        if output is None:
            outputs.append(None)
        elif isinstance(output, list) and [type(n) for n in output] == [int, int]:
            outputs.append((output[0], output[1]))
        else:
            return None
    steps = parse_form(text)
    if steps is None:
        return None
    measured: dict[int, int] = {}
    expected: list[tuple[int, int]] = []
    for step in steps:
        if step.name == "measure":
            rank = measured.get(step.qubits[0], 0)
            expected.append((step.qubits[0], rank))
            measured[step.qubits[0]] = rank + 1
    used: Sequence[tuple[int, int]] = [output for output in outputs if output]
    return tuple(outputs) if sorted(used) == sorted(expected) else None
