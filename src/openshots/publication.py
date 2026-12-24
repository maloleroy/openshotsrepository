"""Requests to make records public, and their review by a moderator.

The server makes a request with what an account stored without `private=True`. The owner
of private records can also ask for their publication.
"""

import hashlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from openshots.models import Collection, Connection, Record

LICENCE = "CC-BY-4.0"
"""The licence of public data: anyone can reuse it, and credits its contributor."""


def listed(records: list[Record]) -> str:
    """Describe records for a person who decides about them, one on each line."""
    lines = []
    for record in records:
        found = {k: v for k, v in record.summary.items() if v is not None}
        if record.metadata_fields:
            found["metadata"] = ", ".join(record.metadata_fields)
        details = "; ".join(f"{name}: {value}" for name, value in found.items())
        lines.append(f"{record.kind} {record.id} ({details})")
    return "\n".join(lines)


@dataclass(frozen=True)
class Preview:
    """Everything that a request for publication would make public. Print it to read it."""

    records: list[Record]
    requested: list[str]
    """IDs of the records that you chose. The others are those that they refer to."""
    include_solutions: bool
    solutions_left_out: list[str]
    """Your private solutions of the same problems, which would stay private."""
    public_references: list[str]
    """IDs of records that are already public."""
    digest: str
    """Identifies these records and their content."""

    @classmethod
    def read(cls, data: Mapping[str, Any], include_solutions: bool) -> "Preview":
        return cls(
            records=[Record.read(record) for record in data["records"]],
            requested=data["requested"],
            include_solutions=include_solutions,
            solutions_left_out=data["solutions_left_out"],
            public_references=data["public_references"],
            digest=data["digest"],
        )

    def __str__(self) -> str:
        kinds = Counter(record.kind for record in self.records)
        counts = ", ".join(f"{number} {kind}" for kind, number in kinds.items())
        text = f"{len(self.records)} records would be public: {counts}\n"
        if self.solutions_left_out:
            number = len(self.solutions_left_out)
            text += f"{number} solutions of these problems would stay private\n"
        return text + listed(self.records)


@dataclass(frozen=True)
class Publication:
    """A request to make records public. Print it to read what it covers."""

    id: str
    state: str
    """`pending`, `approved`, `rejected`, or `withdrawn` by its owner."""
    contributor: str
    automatic: bool
    """The server made it, with what the contributor stored to be public."""
    note: str | None
    """None for the moderators once the request was rejected or withdrawn."""
    created_at: datetime
    decided_at: datetime | None
    reason: str | None
    """Why the moderator decided this."""
    decided_by_contributor: bool
    """The contributor is a moderator, and decided about their own request."""
    n_records: int
    n_left_out: int
    """Number of records that the moderator left out, which are private again."""
    records: list[Record] | None = field(repr=False)
    """What it covers. None in a list of requests, and for the moderators once it was
    rejected or withdrawn. Records that were deleted or withdrawn since are not there."""
    public_references: list[str] | None = field(repr=False)
    """IDs of public records that these refer to."""
    left_out: list[str] | None = field(repr=False)
    """IDs of what was left out. None in a list of requests, and for the moderators."""
    digest: str | None = field(repr=False)

    @classmethod
    def read(cls, data: Mapping[str, Any]) -> "Publication":
        records = data.get("records")
        decided = data["decided_at"]
        return cls(
            id=data["id"],
            state=data["state"],
            contributor=data["contributor"],
            automatic=data["automatic"],
            note=data["note"],
            created_at=datetime.fromisoformat(data["created_at"]),
            decided_at=decided and datetime.fromisoformat(decided),
            reason=data["reason"],
            decided_by_contributor=data["decided_by_contributor"],
            n_records=data["n_records"],
            n_left_out=data["n_left_out"],
            records=records and [Record.read(record) for record in records],
            public_references=data.get("public_references"),
            left_out=data.get("left_out"),
            digest=data.get("digest"),
        )

    def __str__(self) -> str:
        date = self.created_at.date()
        kind = "automatic request" if self.automatic else "request"
        text = f"{self.state} {kind} of {self.contributor}, {date}: {self.note or ''}"
        if self.n_left_out:
            text += f"\n{self.n_left_out} records were left out: {self.reason}"
        return f"{text}\n{listed(self.records or [])}".strip()


@dataclass(frozen=True)
class Review:
    """What a moderator reads before deciding about a pending request."""

    publication: Publication
    _client: Connection = field(repr=False)

    def request(self, method: str, path: str) -> httpx.Response:
        """Read a record of the request, by the path that it has once it is public."""
        content = f"/moderation/requests/{self.publication.id}/content"
        return self._client.request(method, content + path)

    def read(self, record: Record) -> Collection | bytes | dict:
        """Content of a record: results of a collection, bytes of an artifact, or fields
        of anything else."""
        if record.kind == "artifacts":
            return read_artifact(self, record.id)
        data = self.request("GET", f"/{record.kind}/{record.id}").json()
        return Collection(data, self) if record.kind == "collections" else data


def read_artifact(connection: Connection, artifact_id: str) -> bytes:
    response = connection.request("GET", f"/artifacts/{artifact_id}")
    checksum = hashlib.sha256(response.content).hexdigest()
    if checksum != response.headers.get("X-Content-SHA256"):
        raise ValueError("artifact checksum mismatch")
    return response.content
