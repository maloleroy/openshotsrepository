"""Stand-ins for a quantum device and for a server. Nothing here uses the network."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

from openshots import OSRClient
from openshots.binary import decode_block
from openshots.cache import SamplerCache, _joint_counts


@dataclass
class Device:
    """V2 sampler whose every execution gives other shots, like hardware does."""

    name: str = "device"
    simulator: bool | None = False
    seed: int = 0
    calls: list[Any] = field(default_factory=list)

    @property
    def backend(self) -> SimpleNamespace:
        flag = {} if self.simulator is None else {"simulator": self.simulator}
        return SimpleNamespace(name=self.name, **flag)

    def run(self, pubs, *, shots: int, **kwargs):
        self.calls.append(pubs)
        seed = 1000 * self.seed + len(self.calls)
        return StatevectorSampler(seed=seed).run(pubs, shots=shots)


def cache(sampler: Any, client: OSRClient | None = None, **settings) -> SamplerCache:
    """Cache of a sampler that has no options to declare."""
    return SamplerCache(sampler, client, **{"options": {}, **settings})


def counts(circuit: QuantumCircuit, job) -> dict[int, int]:
    """Joint counts of a job on one circuit."""
    return _joint_counts(circuit, job.result()[0].data, ())


ACCOUNT = "11111111-1111-4111-8111-111111111111"
KEY = f"osr_key_{ACCOUNT.replace('-', '')}_{'2' * 32}_{'3' * 64}"
"""Looks like an API key, but no server knows it."""


@dataclass
class FakeServer:
    """In-memory server with the same answers as the real one, open to tampering."""

    artifacts: dict[str, bytes] = field(default_factory=dict)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    uploads: dict[str, dict[str, Any]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    tamper: Callable[[str, dict[str, Any]], None] = lambda path, item: None
    """Changes the JSON answers to GET requests."""
    state: str = "public"
    """State of what is uploaded, as if someone approved it at once."""

    def client(self, api_key: str | None = KEY) -> OSRClient:
        transport = httpx.MockTransport(self.answer)
        url = "https://fake"
        http = httpx.Client(transport=transport, base_url=url)
        return OSRClient(url, _client=http, api_key=api_key)

    def access(self) -> dict[str, Any]:
        return {"state": self.state, "contributor": "someone", "published_at": None}

    @property
    def paths(self) -> Counter[str]:
        """Number of requests of each method and resource."""
        paths = (r.url.path.split("/")[1] for r in self.requests)
        pairs = zip(self.requests, paths, strict=True)
        return Counter(f"{request.method} {path}" for request, path in pairs)

    def collections(self) -> list[dict[str, Any]]:
        return [r for r in self.records.values() if "result_kind" in r]

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        match request.method, request.url.path.strip("/").split("/"):
            case "POST", ["artifacts"]:
                artifact = str(uuid4())
                self.artifacts[artifact] = request.content
                digest = hashlib.sha256(request.content).hexdigest()
                return httpx.Response(200, json={"id": artifact, "sha256": digest})
            case "GET", ["artifacts", artifact]:
                return binary(self.artifacts[artifact])
            case "POST", ["uploads"]:
                body = {**json.loads(request.content), "id": str(uuid4()), "chunks": []}
                key = request.headers["Idempotency-Key"]
                return httpx.Response(200, json=self.uploads.setdefault(key, body))
            case "PUT", ["uploads", upload, "chunks", _]:
                self._upload(upload)["chunks"].append(request.content.hex())
                return httpx.Response(204)
            case "POST", ["uploads", upload, "finalize"]:
                return httpx.Response(200, json=self._publish(self._upload(upload)))
            case "POST", ["circuits" | "executions"]:
                record = {**json.loads(request.content), "id": str(uuid4())}
                self.records[record["id"]] = record
                return httpx.Response(200, json=record)
            case "GET", ["collections", collection, "chunks", index]:
                chunk = self._upload(collection)["chunks"][int(index)]
                return binary(bytes.fromhex(chunk))
            case "GET", ["collections"]:
                filters = dict(request.url.params)
                start = int(filters.pop("cursor", 0))
                stop = start + int(filters.pop("limit"))
                items = self._search(filters)
                page = items[start:stop]
                for item in page:
                    self.tamper("collections", item)
                following = str(stop) if stop < len(items) else None
                return httpx.Response(
                    200, json={"items": page, "next_cursor": following}
                )
            case "GET", ["circuits", record]:
                item = json.loads(json.dumps(self.records[record]))
                self.tamper("circuits", item)
                return httpx.Response(200, json=item)
        return httpx.Response(404)

    def _upload(self, id: str) -> dict[str, Any]:
        return next(upload for upload in self.uploads.values() if upload["id"] == id)

    def _publish(self, upload: dict[str, Any]) -> dict[str, Any]:
        weighted = not upload["result_kind"].endswith("_counts")
        entries = [
            entry
            for chunk in upload["chunks"]
            for entry in decode_block(
                bytes.fromhex(chunk),
                width=upload["n_qubits"],
                weighted=weighted,
                checksum=hashlib.sha256(bytes.fromhex(chunk)).hexdigest(),
            )
        ]
        record = {
            "executed_at": None,
            "calibration_id": None,
            "sampler_options": None,
            "circuit_id": None,
            **upload,
            "access": self.access(),
            "created_at": datetime.now().astimezone().isoformat(),
            "chunks": len(upload["chunks"]),
            "entries": len(entries),
            "shots": None if weighted else sum(int(n) for _, n in entries),
            "weight_sum": sum(n for _, n in entries) if weighted else None,
        }
        return self.records.setdefault(record["id"], record)

    def _search(self, filters: dict[str, str]) -> list[dict[str, Any]]:
        physical = filters.pop("physical_hash", None)
        options = filters.pop("sampler_options", None)
        kind = filters.pop("result_kind", None)
        found = []
        for record in reversed(self.collections()):
            circuit = self.records.get(record["circuit_id"] or "", {})
            form = circuit.get("physical") or {}
            if (
                all(str(record[name]) == value for name, value in filters.items())
                and physical in (None, form.get("hash"))
                and (
                    options is None or record["sampler_options"] == json.loads(options)
                )
                and kind in (None, "counts", record["result_kind"])
            ):
                found.append(json.loads(json.dumps(record)))
        return found


def binary(content: bytes) -> httpx.Response:
    digest = hashlib.sha256(content).hexdigest()
    return httpx.Response(200, content=content, headers={"X-Content-SHA256": digest})
