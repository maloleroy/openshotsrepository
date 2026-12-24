"""Data models. Ingestion time and execution time are separate."""

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import httpx

from openshots.binary import decode_block
from openshots.layouts import BitOrder, state_mover


class Connection(Protocol):
    """What a collection needs from OSRClient to read its content."""

    def request(self, method: str, path: str) -> httpx.Response: ...


@dataclass(frozen=True)
class Record:
    """What a server says of a record of any kind, without its content."""

    id: str
    kind: str
    """`collections`, `artifacts`, or the name of a resource."""
    state: str | None
    """Who can read it: only its contributor if it is `private`, everyone if it is
    `public`. If it is `pending`, it will be public once it is approved, and only the
    moderators who review it can read it as well."""
    contributor: str | None
    """Public name of the account that stored it."""
    published_at: datetime | None
    """When it became public."""
    created_at: datetime
    bytes: int
    summary: Mapping[str, Any] = field(default_factory=dict)
    """What a request for publication shows of it."""
    metadata_fields: Sequence[str] = ()
    """Names of its free metadata, in a request for publication."""

    @classmethod
    def read(cls, data: Mapping[str, Any]) -> "Record":
        access = data["access"]
        published = access["published_at"]
        return cls(
            id=data["id"],
            kind=data["kind"],
            state=access["state"],
            contributor=access["contributor"],
            published_at=published and datetime.fromisoformat(published),
            created_at=datetime.fromisoformat(data["created_at"]),
            bytes=data["bytes"],
            summary=data.get("summary") or {},
            metadata_fields=data.get("metadata_fields") or (),
        )


@dataclass(frozen=True)
class NewKey:
    """An API key that was just created. `key` cannot be read again later."""

    id: str
    label: str
    expires_at: datetime | None
    key: str = field(repr=False)


@dataclass
class ShotMetadata:
    backend: str | None
    n_qubits: int
    timestamp: datetime
    circuit_hash: str | None
    tags: dict[str, Any] = field(default_factory=dict)
    result_kind: str = "hardware_counts"
    executed_at: datetime | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    bit_order: BitOrder | None = None
    """See `Collection.bit_order`."""
    state: str | None = None
    """See `Collection.state`."""
    contributor: str | None = None


@dataclass
class Shot:
    id: str
    counts: dict[str, int]
    metadata: ShotMetadata

    def counts_int(self) -> dict[int, int]:
        return {int(k, 2): v for k, v in self.counts.items()}


@dataclass
class Collection:
    """Metadata and lazy, bounded-memory access to a result of the server."""

    metadata: dict[str, Any]
    """The stored record, which describes the circuit that was measured."""
    _client: Connection
    bit_order: BitOrder | None = None
    """None if the states are those stored on the server. Otherwise, a search found this
    result for a circuit that puts the same measurements in other classical bits, and
    the states were moved to them: bit `i` of a state is the stored bit `bit_order[i]`.
    """

    @property
    def id(self) -> str:
        return self.metadata["id"]

    @property
    def state(self) -> str | None:
        """Who can read it: `private` to its contributor, `pending` a decision of the
        moderators, or `public`."""
        return self.metadata.get("access", {}).get("state")

    @property
    def contributor(self) -> str | None:
        """Public name of the account that stored it."""
        return self.metadata.get("access", {}).get("contributor")

    @property
    def weighted(self) -> bool:
        return not self.metadata["result_kind"].endswith("_counts")

    def iter_entries(self) -> Iterator[tuple[int, int | float]]:
        """Read states and their values, one block at a time.

        They come by increasing stored state: if `bit_order` is given, the states that
        this returns are not sorted.
        """
        entries = self._stored_entries()
        if self.bit_order is None:
            yield from entries
            return
        move = state_mover(self.bit_order)
        for state, value in entries:
            yield move(state), value

    def _stored_entries(self) -> Iterator[tuple[int, int | float]]:
        """The content of the server, once its checksums, order and total are checked."""
        previous = -1
        entries = 0
        total = 0
        for index in range(self.metadata["chunks"]):
            path = f"/collections/{self.id}/chunks/{index}"
            response = self._client.request("GET", path)
            checksum = response.headers.get("X-Content-SHA256")
            if checksum is None:
                raise ValueError("missing OSB1 checksum")
            for state, value in decode_block(
                response.content,
                width=self.metadata["n_qubits"],
                weighted=self.weighted,
                checksum=checksum,
            ):
                if (
                    self.weighted
                    and self.metadata["result_kind"] != "quasi_probabilities"
                    and value < 0
                ):
                    raise ValueError("unexpected negative distribution weight")
                if state <= previous:
                    raise ValueError("collection blocks overlap or are out of order")
                previous = state
                entries += 1
                total += value
                yield state, value
        if (
            entries != self.metadata["entries"]
            or (not self.weighted and total != self.metadata["shots"])
            or (
                self.weighted
                and not math.isclose(
                    total, self.metadata["weight_sum"], rel_tol=1e-12, abs_tol=1e-9
                )
            )
        ):
            raise ValueError("collection totals differ from payloads")

    def values(self, *, as_int: bool = False) -> dict:
        width = self.metadata["n_qubits"]
        entries = self.iter_entries()
        return {
            state if as_int else format(state, f"0{width}b"): value
            for state, value in (entries if self.bit_order is None else sorted(entries))
        }

    def shot(self) -> Shot:
        if self.weighted:
            raise TypeError(
                "weighted collections are distributions, not count histograms"
            )
        m = self.metadata
        tags = m.get("metadata", {})
        if isinstance(tags.get("legacy_tags"), dict) and str(
            tags.get("migration", "")
        ).startswith("osr-sqlite-v0.1;"):
            tags = tags["legacy_tags"]
        return Shot(
            self.id,
            self.values(),
            ShotMetadata(
                m["backend"],
                m["n_qubits"],
                datetime.fromisoformat(m["created_at"]),
                m["circuit_hash"],
                tags,
                m["result_kind"],
                datetime.fromisoformat(m["executed_at"])
                if m.get("executed_at")
                else None,
                m,
                self.bit_order,
                self.state,
                self.contributor,
            ),
        )


def _reordered_bits(circuit: Any) -> str:
    """Comment on the positions of bits, for registers that do not follow their order.

    OpenQASM only knows the registers. Without this comment, circuits that use other
    qubits or give other counts would have the same text.
    """
    comment = ""
    for name, registers in (("qubits", circuit.qregs), ("clbits", circuit.cregs)):
        places = [circuit.find_bit(bit).index for reg in registers for bit in reg]
        if places != sorted(places):
            comment += f"// positions of the {name} of the registers: {places}\n"
    return comment


def circuit_fingerprint(circuit: Any) -> tuple[bytes, str, str, str]:
    """QASM3 fingerprint, or an explicitly labeled QPY-byte fingerprint."""
    from qiskit import QuantumCircuit, qpy
    from qiskit.qasm3 import dumps
    from qiskit.qasm3.exceptions import QASM3ExporterError

    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            "expected a Qiskit QuantumCircuit; use circuit_hash for explicit fingerprints"
        )
    if circuit.num_parameters:
        raise ValueError("bind circuit parameters before storing or querying")
    try:
        text = dumps(circuit) + _reordered_bits(circuit)
        return text.encode("utf-8"), "qasm3-sha256-v1", "qasm3", "text/plain"
    except QASM3ExporterError:
        from io import BytesIO

        buffer = BytesIO()
        qpy.dump(circuit, buffer)
        return (
            buffer.getvalue(),
            "artifact-sha256-v1",
            "qpy",
            "application/octet-stream",
        )


def circuit_bytes(circuit: Any) -> bytes:
    return circuit_fingerprint(circuit)[0]


def circuit_to_hash(circuit: Any) -> str:
    return hashlib.sha256(circuit_bytes(circuit)).hexdigest()
