"""Requests for publication, without a server. The rules are tested with a real one."""

import hashlib
import json
from collections.abc import Iterator

import pytest

from openshots import Collection, OSRClient, Record
from tests.stand_ins import KEY

SERVER = "https://osr.example"
DATE = "2026-01-02T03:04:05+00:00"


@pytest.fixture
def client() -> Iterator[OSRClient]:
    with OSRClient(SERVER, api_key=KEY) as client:
        yield client


def record(kind: str, number: int, **summary) -> dict:
    return {
        "id": f"id-{number}",
        "kind": kind,
        "bytes": 1100,
        "created_at": DATE,
        "access": {"state": "private", "contributor": "Ada", "published_at": None},
        "summary": summary,
        "metadata_fields": ["options"] if kind == "executions" else None,
    }


RECORDS = [
    record("executions", 1, backend="device", job_id="job-7", calibration_id=None),
    record("collections", 2, backend="device", shots=10),
]
PREVIEW = {
    "records": RECORDS,
    "requested": ["id-2"],
    "solutions_left_out": ["id-3"],
    "public_references": [],
    "digest": "d" * 64,
}
REQUEST = {
    "id": "request-1",
    "state": "pending",
    "contributor": "Ada",
    "automatic": False,
    "note": "Bell states",
    "created_at": DATE,
    "decided_at": None,
    "reason": None,
    "decided_by_contributor": False,
    "n_records": 2,
    "n_left_out": 0,
}


def test_what_is_sent_is_what_was_previewed(client, httpx_mock):
    httpx_mock.add_response(url=f"{SERVER}/publications/preview", json=PREVIEW)
    httpx_mock.add_response(
        url=f"{SERVER}/publications", json={**REQUEST, "records": RECORDS}
    )
    preview = client.preview_publication(iter(["id-2"]), include_solutions=True)
    text = str(preview)
    assert "2 records would be public: 1 executions, 1 collections" in text
    assert "1 solutions of these problems would stay private" in text
    assert "job_id: job-7; metadata: options" in text and "calibration_id" not in text
    request = client.request_publication(
        preview, licence="CC-BY-4.0", confirms_rights=True, note="Bell states"
    )
    first, second = (json.loads(sent.content) for sent in httpx_mock.get_requests())
    assert first == {"records": ["id-2"], "include_solutions": True}
    assert second == {
        **first,
        "digest": PREVIEW["digest"],
        "licence": "CC-BY-4.0",
        "confirms_rights": True,
        "note": "Bell states",
    }
    assert request.records == preview.records
    assert "pending request of Ada, 2026-01-02: Bell states" in str(request)


def test_a_moderator_approves_what_they_read(client, httpx_mock):
    request = f"{SERVER}/moderation/requests/request-1"
    shown = {**REQUEST, "records": RECORDS, "digest": "e" * 64}
    httpx_mock.add_response(url=request, json=shown)
    review = client.review("request-1")
    # Records are read as part of the request, blocks of results included.
    path = f"{request}/content/collections/id-2"
    metadata = {
        "id": "id-2",
        "chunks": 1,
        "n_qubits": 2,
        "result_kind": "hardware_counts",
    }
    httpx_mock.add_response(url=path, json=metadata)
    httpx_mock.add_response(url=f"{path}/chunks/0", content=b"not a block")
    content = review.read(Record.read(RECORDS[1]))
    assert isinstance(content, Collection)
    with pytest.raises(ValueError, match="checksum"):
        content.values()

    file = Record.read(record("artifacts", 5))
    checksum = {"X-Content-SHA256": hashlib.sha256(b"right").hexdigest()}
    url = f"{request}/content/artifacts/id-5"
    httpx_mock.add_response(url=url, content=b"right", headers=checksum)
    assert review.read(file) == b"right"
    httpx_mock.add_response(url=url, content=b"wrong", headers=checksum)
    with pytest.raises(ValueError, match="checksum"):
        review.read(file)

    # A decision about it says which content was reviewed.
    decided = {**shown, "state": "approved", "decided_at": DATE}
    httpx_mock.add_response(url=f"{request}/approve", json=decided)
    approved = client.approve(review)
    assert approved.decided_at is not None
    body = json.loads(httpx_mock.get_requests()[-1].content)
    assert body == {"digest": "e" * 64, "leave_out": [], "reason": None}


def test_a_moderator_can_leave_records_out(client, httpx_mock):
    request = f"{SERVER}/moderation/requests/request-1"
    shown = {**REQUEST, "records": RECORDS, "digest": "e" * 64, "automatic": True}
    httpx_mock.add_response(url=request, json=shown)
    decided = {
        **shown,
        "state": "approved",
        "decided_at": DATE,
        "reason": "wrong device",
        "records": RECORDS[:1],
        "n_records": 1,
        "n_left_out": 1,
    }
    httpx_mock.add_response(url=f"{request}/approve", json=decided)
    review = client.review("request-1")
    assert "pending automatic request of Ada" in str(review.publication)
    approved = client.approve(review, leave_out=iter(["id-2"]), reason="wrong device")
    body = json.loads(httpx_mock.get_requests()[-1].content)
    assert body["leave_out"] == ["id-2"] and body["reason"] == "wrong device"
    assert "1 records were left out: wrong device" in str(approved)
    assert approved.left_out is None  # only its owner is told which ones
    mine = {**decided, "left_out": ["id-2"]}
    httpx_mock.add_response(url=f"{SERVER}/publications/request-1", json=mine)
    assert client.publication("request-1").left_out == ["id-2"]


def test_pending_requests_include_the_new_uploads(client, httpx_mock):
    url = f"{SERVER}/moderation/requests"
    httpx_mock.add_response(method="POST", url=url, json={"requests": ["request-1"]})
    page = {"items": [{**REQUEST, "automatic": True}], "next_cursor": None}
    for state in ("pending", "approved"):
        httpx_mock.add_response(
            method="GET", url=f"{url}?state={state}&limit=100", json=page
        )
    assert [found.id for found in client.submitted_publications()] == ["request-1"]
    assert len(list(client.submitted_publications(state="approved"))) == 1
    methods = [request.method for request in httpx_mock.get_requests()]
    assert methods == ["POST", "GET", "GET"]


def test_a_contributor_can_keep_uploads_private(client, httpx_mock):
    url = f"{SERVER}/publications/keep-private"
    httpx_mock.add_response(url=url, json={"kept_private": ["id-1", "id-2"]})
    assert client.keep_private(iter(["id-1"])) == ["id-1", "id-2"]
    sent = json.loads(httpx_mock.get_requests()[0].content)
    assert sent == {"records": ["id-1"]}


def test_records_and_uploads_of_an_account(client, httpx_mock):
    listed = {"items": RECORDS, "next_cursor": None}
    url = f"{SERVER}/records?kind=collections&state=private&limit=2"
    httpx_mock.add_response(url=url, json=listed)
    found = list(client.my_records(kind="collections", state="private", limit=2))
    assert [(record.id, record.state, record.bytes) for record in found] == [
        ("id-1", "private", 1100),
        ("id-2", "private", 1100),
    ]
    httpx_mock.add_response(
        method="DELETE",
        url=f"{SERVER}/records/id-2?unused=true",
        json={"deleted": ["id-2", "id-1"]},
    )
    assert client.delete_record("id-2", unused=True) == ["id-2", "id-1"]
    httpx_mock.add_response(method="DELETE", url=f"{SERVER}/uploads/id-9")
    client.delete_upload("id-9")
