"""HTTP API, immutable resources and chunked result transport."""

import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field
from datetime import datetime
from typing import Any

import httpx

from openshots.binary import encode_blocks, normalize
from openshots.circuits import PHYSICAL_SCHEME, PhysicalForm, physical_form
from openshots.equivalence import (
    EquivalentProblem,
    EquivalentProblems,
    parse_mapping,
)
from openshots.errors import error_of
from openshots.ideal import SearchReport
from openshots.keys import KeyTransport, account_of, check_address, origin
from openshots.models import (
    Collection,
    NewKey,
    Record,
    Shot,
    circuit_fingerprint,
    circuit_to_hash,
)
from openshots.publication import Preview, Publication, Review, read_artifact
from openshots.runs import Match
from openshots.samplers import name_of_backend

DEFAULT_URL = "http://localhost:8000"


@dataclass
class OSRClient:
    """Access to a server: without a key, to the public data only.

    What you store is meant to be public, under the licence CC-BY-4.0. You can use it at
    once, and everyone can once a moderator has approved it. All the methods that store
    something take `private=True`, which keeps it for you.

    `api_key` is taken from the environment variable `OSR_API_KEY` if it is not given.
    An empty text means no key. The key is never shown, stored or logged. It is only
    sent to this server, over https unless the server is this machine.
    """

    base_url: str | None = None
    timeout: float = 30.0
    _client: httpx.Client | None = field(default=None, repr=False)
    _: KW_ONLY
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        configured = os.environ.get("OSR_SERVER_URL", DEFAULT_URL)
        self.base_url = self.base_url or configured
        if self.api_key is None and (key := os.environ.get("OSR_API_KEY")):
            # The key in the environment is that of the server in the environment.
            if "OSR_SERVER_URL" not in os.environ or (
                origin(httpx.URL(self.base_url)) == origin(httpx.URL(configured))
            ):
                self.api_key = key.strip()
        self.api_key = self.api_key or None
        if self.api_key is not None:
            account_of(self.api_key)
            check_address(httpx.URL(self.base_url))

    @property
    def account_id(self) -> str | None:
        """ID of the account of the API key, or None without a key."""
        return None if self.api_key is None else account_of(self.api_key)

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            url = httpx.URL(self.base_url or DEFAULT_URL)
            transport = None
            if self.api_key is not None:
                transport = KeyTransport(lambda: self.api_key, url)
            self._client = httpx.Client(
                base_url=url,
                timeout=self.timeout,
                transport=transport,
                follow_redirects=False,
            )
        return self._client

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def request(self, method: str, path: str, **kwargs) -> httpx.Response:
        """Send a request, and raise an `OSRError` if the server refuses it."""
        return self._checked(self.client.request(method, path, **kwargs))

    def _checked(self, response: httpx.Response) -> httpx.Response:
        if response.is_success:
            return response
        hint = ""
        if response.status_code == 401:
            hint = ". Give a valid key with api_key= or OSR_API_KEY"
            if self.api_key is None and os.environ.get("OSR_API_KEY"):
                hint = (
                    ". The key in OSR_API_KEY was not sent, because it is for the "
                    "server in OSR_SERVER_URL: use api_key= for this one"
                )
        raise error_of(response, hint)

    def _json(self, method: str, path: str, **kwargs):
        return self.request(method, path, **kwargs).json()

    def account(self) -> dict:
        """Your account: public name, role, and storage used and allowed, in bytes.

        Public records do not use your storage. Moderators have no limit: their
        `quota_bytes` is None.
        """
        return self._json("GET", "/account")

    def list_keys(self) -> list[dict]:
        """Your API keys, newest first: labels and dates, not the keys themselves."""
        return self._json("GET", "/keys")["items"]

    def create_key(
        self, label: str = "", *, expires_at: datetime | None = None
    ) -> NewKey:
        """Create an API key for your account. This is the only time it can be read."""
        time = None if expires_at is None else expires_at.astimezone().isoformat()
        new = self._json("POST", "/keys", json={"label": label, "expires_at": time})
        return NewKey(new["id"], label, expires_at, new["key"])

    def revoke_key(self, key_id: str) -> None:
        """Make one of your keys useless, at once and for good."""
        self.request("DELETE", f"/keys/{key_id}")

    def my_records(
        self,
        *,
        kind: str | None = None,
        state: str | None = None,
        limit: int | None = None,
    ) -> Iterator[Record]:
        """List what you stored on the server, newest first.

        `kind` is `collections`, `artifacts` or the name of a resource. `state` says who
        can read a record, see `Record`.
        """
        filters = {"kind": kind, "state": state, "limit": limit}
        for record in self._pages("/records", filters):
            yield Record.read(record)

    def record(self, record_id: str) -> Record:
        """State and contributor of a record of any kind."""
        return Record.read(self._json("GET", f"/records/{record_id}"))

    def delete_record(self, record_id: str, *, unused: bool = False) -> list[str]:
        """Delete one of your records that is not public, for good, with its content.

        With `unused`, also delete the records that only this one used, such as its
        circuit. Returns the IDs of what was deleted. Records that others refer to, or
        that a moderator is reviewing, cannot be deleted.
        """
        path = f"/records/{record_id}"
        return self._json("DELETE", path, params={"unused": unused})["deleted"]

    def my_uploads(self) -> Iterator[dict]:
        """List your uploads that were not finished. They use your storage."""
        yield from self._pages("/uploads", {})

    def delete_upload(self, upload_id: str) -> None:
        """Abandon an upload that was not finished."""
        self.request("DELETE", f"/uploads/{upload_id}")

    def keep_private(self, record_ids: Iterable[str]) -> list[str]:
        """Change your mind about records that wait for a review: they stay private.

        So do the records that refer to them. Returns the IDs of those that waited. If
        the review has started, use `withdraw_publication` instead.
        """
        body = {"records": list(record_ids)}
        answer = self._json("POST", "/publications/keep-private", json=body)
        return answer["kept_private"]

    def preview_publication(
        self, record_ids: Iterable[str], *, include_solutions: bool = False
    ) -> Preview:
        """List everything that publishing some of your private records would make public.

        What you stored without `private=True` does not need this: it is reviewed anyway.
        This includes the records that they refer to, such as circuits, jobs and source
        files. Solutions of the problems only are with `include_solutions`. Nothing is
        sent to the moderators.
        """
        body = {"records": list(record_ids), "include_solutions": include_solutions}
        data = self._json("POST", "/publications/preview", json=body)
        return Preview.read(data, include_solutions)

    def request_publication(
        self, preview: Preview, *, licence: str, confirms_rights: bool, note: str = ""
    ) -> Publication:
        """Ask the moderators to make public, for good, what a preview lists.

        With `licence="CC-BY-4.0"`, you accept that anyone can reuse these data with
        credit to your public name. With `confirms_rights=True`, you confirm that you
        have the right to publish them. `note` is for the moderators.

        Only you and the moderators can read the records until the decision. You can use
        them, but not delete them. Raises an error if they changed since the preview.
        """
        body = {
            "records": preview.requested,
            "include_solutions": preview.include_solutions,
            "digest": preview.digest,
            "licence": licence,
            "confirms_rights": confirms_rights,
            "note": note,
        }
        return Publication.read(self._json("POST", "/publications", json=body))

    def my_publications(
        self, *, state: str | None = None, limit: int | None = None
    ) -> Iterator[Publication]:
        """List the requests to publish your records, newest first, without the records.

        This includes the `automatic` ones, for what you stored without `private=True`.
        """
        for found in self._pages("/publications", {"state": state, "limit": limit}):
            yield Publication.read(found)

    def publication(self, publication_id: str) -> Publication:
        """State and records of a request to publish your records."""
        return Publication.read(self._json("GET", f"/publications/{publication_id}"))

    def withdraw_publication(self, publication_id: str) -> Publication:
        """Take back a pending request. Its records are private again."""
        path = f"/publications/{publication_id}/withdraw"
        return Publication.read(self._json("POST", path))

    def submitted_publications(
        self, *, state: str | None = "pending", limit: int | None = None
    ) -> Iterator[Publication]:
        """For moderators: list the requests of all the accounts, newest first.

        To list the pending ones, this first makes a request with what each account has
        stored to be public, unless its last one still waits for a decision.
        """
        filters = {"state": state, "limit": limit}
        if state == "pending":
            self.request("POST", "/moderation/requests")
        for found in self._pages("/moderation/requests", filters):
            yield Publication.read(found)

    def review(self, publication_id: str) -> Review:
        """For moderators: read a request and the content of its records."""
        data = self._json("GET", f"/moderation/requests/{publication_id}")
        return Review(Publication.read(data), self)

    def approve(
        self,
        review: Review,
        *,
        leave_out: Iterable[str] = (),
        reason: str | None = None,
    ) -> Publication:
        """For moderators: make public, for good, exactly what was reviewed.

        `leave_out` has the IDs of records to keep private, for the `reason` given to
        their owner. The records of the request that refer to them are left out as well.
        """
        request = review.publication
        body = {
            "digest": request.digest,
            "leave_out": list(leave_out),
            "reason": reason,
        }
        path = f"/moderation/requests/{request.id}/approve"
        return Publication.read(self._json("POST", path, json=body))

    def reject(self, publication_id: str, *, reason: str) -> Publication:
        """For moderators: refuse a request. Its owner reads the reason."""
        path = f"/moderation/requests/{publication_id}/reject"
        return Publication.read(self._json("POST", path, json={"reason": reason}))

    def withdraw_records(
        self, record_ids: Iterable[str], *, reason: str, leave_dependents: bool = False
    ) -> dict:
        """For moderators: remove public records from what everyone can read.

        Everyone who asks for them reads the reason. If other public records refer to
        them, this raises an error that names them, unless `leave_dependents` is true.
        The answer lists these `dependents`, the records that the withdrawn ones refer to
        (`references_still_public`), and the results that were corrected by a withdrawn
        one (`current_again`).
        """
        body = {
            "records": list(record_ids),
            "reason": reason,
            "leave_dependents": leave_dependents,
        }
        return self._json("POST", "/moderation/withdrawals", json=body)

    def moderation_log(self, *, limit: int | None = None) -> Iterator[dict]:
        """For moderators: list all the decisions, newest first."""
        yield from self._pages("/moderation/log", {"limit": limit})

    @staticmethod
    def _headers(idempotency_key):
        return (
            {"Idempotency-Key": idempotency_key} if idempotency_key is not None else {}
        )

    def create_resource(
        self,
        resource: str,
        data: dict,
        *,
        idempotency_key: str | None = None,
        private: bool = False,
    ) -> dict:
        """Store a source, problem, solution, circuit, calibration or execution.

        It will be public once it is approved, unless it is `private`.
        """
        if resource not in {
            "sources",
            "problems",
            "solutions",
            "circuits",
            "calibrations",
            "executions",
        }:
            raise ValueError("unknown resource")
        return self._json(
            "POST",
            f"/{resource}",
            params=visibility(private),
            json=data,
            headers=self._headers(idempotency_key),
        )

    def get_resource(self, resource: str, resource_id: str) -> dict:
        return self._json("GET", f"/{resource}/{resource_id}")

    def find_resource(self, resource: str, resource_id: str) -> dict | None:
        """Read a resource, or return None if it was deleted or withdrawn."""
        response = self.client.get(f"/{resource}/{resource_id}")
        if response.status_code in (404, 410):
            return None
        return self._checked(response).json()

    def iter_resources(self, resource: str, **filters):
        yield from self._pages(f"/{resource}", filters)

    def equivalent_problems(
        self, problem_id: str, *, limit: int | None = None
    ) -> EquivalentProblems:
        """List the problems that are the same as this one up to a variable change.

        Raises ValueError if the server could not decide, or if the problem has no
        quadratic objective: neither means that no equivalent problem exists.
        """
        path = f"/problems/{problem_id}/equivalents"
        summary = self._json("GET", path, params={"limit": 1})
        equivalence = summary["equivalence"]
        if equivalence["status"] != "canonical":
            raise ValueError(
                f"equivalence of problem {problem_id} is {equivalence['status']}: "
                f"{equivalence['detail']}"
            )
        problems = [
            EquivalentProblem(item["problem"], parse_mapping(item["mapping"]))
            for item in self._pages(path, {"limit": limit})
        ]
        return EquivalentProblems(
            canonical_hash=equivalence["canonical_hash"],
            problems=problems,
            complete=summary["complete"] and (limit is None or len(problems) < limit),
        )

    def store_artifact(
        self,
        content: bytes,
        *,
        format: str,
        media_type: str = "application/octet-stream",
        private: bool = False,
    ) -> dict:
        """Store a file, once for each account, whatever the number of calls.

        It will be public once it is approved, unless it is `private` in every call.
        """
        described = {"format": format, "media_type": media_type}
        return self._json(
            "POST",
            "/artifacts",
            params={**described, **visibility(private)},
            content=content,
        )

    def get_artifact(self, artifact_id: str) -> bytes:
        return read_artifact(self, artifact_id)

    def store_circuit(
        self,
        circuit,
        *,
        problem_id=None,
        qaoa_p=None,
        data=None,
        idempotency_key=None,
        form: PhysicalForm | None = None,
        private: bool = False,
    ):
        """Store a bound circuit, with its physical form if it has one.

        `form` replaces the form computed here, which assumes that no gate is free. The
        circuit will be public once it is approved, unless it is `private`.
        """
        payload, scheme, format, media_type = circuit_fingerprint(circuit)
        form = form or physical_form(circuit)
        physical = None
        if form is not None:
            document = self.store_artifact(
                form.text.encode(),
                format=PHYSICAL_SCHEME,
                media_type="text/plain",
                private=private,
            )
            physical = {
                "scheme": PHYSICAL_SCHEME,
                "hash": document["sha256"],
                "artifact_id": document["id"],
                "outputs": form.outputs,
            }
        artifact = self.store_artifact(
            payload, format=format, media_type=media_type, private=private
        )
        return self.create_resource(
            "circuits",
            {
                "circuit_hash": artifact["sha256"],
                "fingerprint_scheme": scheme,
                "fingerprint_artifact_id": artifact["id"],
                "n_qubits": circuit.num_qubits,
                "n_clbits": circuit.num_clbits,
                "problem_id": problem_id,
                "qaoa_p": qaoa_p,
                "data": {**(data or {}), "bound": True},
                "physical": physical,
            },
            idempotency_key=idempotency_key,
            private=private,
        )

    def start_upload(
        self, metadata: dict, *, idempotency_key=None, private: bool = False
    ) -> dict:
        """Start to store a collection, block by block.

        It will be public once it is approved, unless it is `private`.
        """
        return self._json(
            "POST",
            "/uploads",
            params=visibility(private),
            json=metadata,
            headers=self._headers(idempotency_key),
        )

    def upload_status(self, upload_id: str) -> dict:
        return self._json("GET", f"/uploads/{upload_id}")

    def put_chunk(self, upload_id: str, index: int, payload: bytes):
        self.request(
            "PUT",
            f"/uploads/{upload_id}/chunks/{index}",
            content=payload,
            headers={"Content-Type": "application/vnd.osr.osb1"},
        )

    def finalize_upload(
        self, upload_id: str, *, expected_chunks: int | None = None
    ) -> Collection:
        params = {} if expected_chunks is None else {"expected_chunks": expected_chunks}
        return Collection(
            self._json("POST", f"/uploads/{upload_id}/finalize", params=params), self
        )

    def store_entries(
        self,
        entries: Iterable[tuple[int, int | float]],
        *,
        metadata: dict,
        idempotency_key=None,
        private: bool = False,
    ) -> Collection:
        """Upload sorted entries without building a string-keyed histogram.

        The result will be public once it is approved, unless it is `private`. Then the
        records that it refers to can be private too.
        Retrying with the same key verifies each chunk against existing data.
        """
        upload = self.start_upload(
            metadata, idempotency_key=idempotency_key, private=private
        )
        weighted = not metadata.get("result_kind", "hardware_counts").endswith(
            "_counts"
        )
        count = 0
        for count, payload in enumerate(
            encode_blocks(entries, metadata["n_qubits"], weighted), 1
        ):
            self.put_chunk(upload["id"], count - 1, payload)
        if not count:
            raise ValueError("empty collection")
        return self.finalize_upload(upload["id"], expected_chunks=count)

    def store_collection[KeyT: str | int](
        self,
        values: Mapping[KeyT, int | float],
        *,
        metadata: dict,
        idempotency_key=None,
        private: bool = False,
    ) -> Collection:
        """Store counts, probabilities or weights by state, like `store_entries`."""
        weighted = not metadata.get("result_kind", "hardware_counts").endswith(
            "_counts"
        )
        return self.store_entries(
            normalize(values, metadata["n_qubits"], weighted),
            metadata=metadata,
            idempotency_key=idempotency_key,
            private=private,
        )

    def store_shot(
        self,
        counts: dict[str, int],
        *,
        backend: str,
        circuit=None,
        circuit_hash=None,
        n_qubits: int,
        tags=None,
        private: bool = False,
        **metadata,
    ) -> Shot:
        """Store the counts of a circuit, and the circuit if it is given.

        They will be public once they are approved, unless they are `private`.
        """
        if circuit is not None:
            if n_qubits != circuit.num_clbits:
                raise ValueError("n_qubits must equal the measured classical width")
            record = self.store_circuit(circuit, private=private)
            circuit_hash = record["circuit_hash"]
            metadata.setdefault("circuit_id", record["id"])
        elif circuit_hash is None:
            raise ValueError("Either circuit or circuit_hash must be provided")
        idempotency_key = metadata.pop("idempotency_key", None)
        meta = {
            "result_kind": "hardware_counts",
            "backend": backend,
            "n_qubits": n_qubits,
            "circuit_hash": circuit_hash,
            "circuit_association": "confirmed",
            "metadata": tags or {},
            **metadata,
        }
        collection = self.store_collection(
            counts, metadata=meta, idempotency_key=idempotency_key, private=private
        )
        return collection.shot()

    def _pages(self, path, filters):
        filters = {k: v for k, v in filters.items() if v is not None}
        remaining = filters.pop("limit", None)
        check_limit(remaining)
        seen = set()
        while remaining is None or remaining > 0:
            page = self._json(
                "GET",
                path,
                params={
                    **filters,
                    "limit": min(1000, remaining) if remaining is not None else 100,
                },
            )
            for item in page["items"]:
                yield item
                if remaining is not None:
                    remaining -= 1
            cursor = page["next_cursor"]
            if cursor is None:
                break
            if cursor in seen:
                raise ValueError("repeated pagination cursor")
            seen.add(cursor)
            filters["cursor"] = cursor

    def iter_collections(
        self,
        *,
        circuit=None,
        circuit_hash=None,
        backend: Any = None,
        match: Match = "exact",
        report: SearchReport | None = None,
        **filters,
    ) -> Iterator[Collection]:
        """List the public results and your own, newest first.

        `match` says how similar to `circuit` the circuit of a result must be. States
        are given in the classical bits of `circuit`: see `Collection.bit_order`. With
        `physical` and `ideal`, results that cannot be compared are left out, with a
        warning, and `report` receives the numbers of circuits compared or left out.
        Without `circuit`, states are in the bits of the circuits that were measured.
        `backend` is a name or a Qiskit backend, whose target says which gates are free
        when circuits are compared as `physical`.
        """
        from openshots.search import search

        if backend is not None:
            filters["backend"] = name_of_backend(backend)
            if filters["backend"] is None:
                raise ValueError("backend must be a name, or a backend that has one")
        if match != "exact":
            if circuit is None or circuit_hash is not None:
                raise ValueError(f"match={match!r} compares with circuit=, not a hash")
            report = report or SearchReport()
            yield from search(self, circuit, match, backend, filters, report)
            return
        if circuit is not None:
            circuit_hash = circuit_to_hash(circuit)
        if circuit_hash is not None:
            filters["circuit_hash"] = circuit_hash
        for metadata in self._pages("/collections", filters):
            yield Collection(metadata, self)

    def get_collection(self, collection_id: str) -> Collection:
        return Collection(self._json("GET", f"/collections/{collection_id}"), self)

    def iter_shots(self, **filters):
        filters.setdefault("result_kind", "counts")
        for collection in self.iter_collections(**filters):
            if not collection.weighted:
                yield collection.shot()

    def query_shots(
        self,
        *,
        backend=None,
        circuit=None,
        circuit_hash=None,
        n_qubits=None,
        limit=None,
        **filters,
    ) -> list[Shot]:
        return list(
            self.iter_shots(
                backend=backend,
                circuit=circuit,
                circuit_hash=circuit_hash,
                n_qubits=n_qubits,
                limit=limit,
                **filters,
            )
        )

    def get_shot(self, shot_id: str) -> Shot:
        return self.get_collection(shot_id).shot()

    def sample_cache(
        self,
        *,
        backend: str,
        n_qubits: int,
        shots: int,
        circuit_hash: str,
        sampler_options: Mapping[str, Any],
        **filters,
    ) -> dict:
        """Draw shots at random among the public runs of one exact circuit, and yours.

        Each call is a separate draw from the same runs: two calls can return the same
        shots. SamplerCache does not use this method.
        """
        return self._json(
            "POST",
            "/cache/sample",
            json={
                "backend": backend,
                "circuit_hash": circuit_hash,
                "n_qubits": n_qubits,
                "shots": shots,
                "sampler_options": sampler_options,
                **filters,
            },
        )

    def health_check(self) -> bool:
        """Whether the server works. A wrong API key is an error, not a bad server."""
        try:
            response = self.client.get("/health")
            if response.status_code == 401:
                self._checked(response)
            return response.status_code == 200
        except httpx.RequestError:
            return False


def visibility(private: bool) -> dict[str, str]:
    """Parameters of a request that stores something."""
    return {"private": "true"} if private else {}


def check_limit(limit: Any) -> None:
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer")


_default_client: OSRClient | None = None


def get_client() -> OSRClient:
    global _default_client
    if _default_client is None:
        _default_client = OSRClient()
    return _default_client


def set_client(client: OSRClient) -> None:
    global _default_client
    _default_client = client
