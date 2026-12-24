"""Integration tests that require a running server.

Run these with the API keys of three accounts of a server that is only used for tests,
two of them users and the last one a moderator:

    OSR_INTEGRATION_TESTS=1 OSR_SERVER_URL=http://localhost:8000 \
        OSR_API_KEY=... OSR_OTHER_API_KEY=... OSR_MODERATOR_API_KEY=... \
        uv run pytest tests/test_integration.py -v

Start the server and create each account with:

    cd ../server && export DATABASE_URL=postgres://...
    cargo run --locked
    cargo run --locked -- account create "Test user"  # or --role moderator
    cargo run --locked -- key create "Test user"
"""

import os
import random
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from openshots import (
    AuthenticationError,
    Collection,
    LocalStore,
    NotAllowedError,
    OSRClient,
    OSRError,
    Shot,
    WithdrawnError,
    results,
)
from openshots.models import circuit_to_hash
from tests.stand_ins import Device, cache, counts
from tests.test_layouts import Places, by_qubit, circuit, shuffled

# Skip all tests if server is not available
pytestmark = pytest.mark.skipif(
    os.environ.get("OSR_INTEGRATION_TESTS") != "1",
    reason="Integration tests disabled. Set OSR_INTEGRATION_TESTS=1 to run.",
)


def connect(variable: str) -> Iterator[OSRClient]:
    with OSRClient(api_key=os.environ[variable]) as client:
        yield client


@pytest.fixture
def client():
    """Get a client connected to the test server."""
    yield from connect("OSR_API_KEY")


@pytest.fixture
def other():
    """Another user of the server."""
    yield from connect("OSR_OTHER_API_KEY")


@pytest.fixture
def moderator():
    yield from connect("OSR_MODERATOR_API_KEY")


@pytest.fixture
def anonymous():
    with OSRClient(api_key="") as client:
        yield client


def approve_uploads(moderator: OSRClient) -> None:
    """Decide about all that the other tests uploaded."""
    for found in moderator.submitted_publications():
        moderator.approve(moderator.review(found.id))


class TestIntegration:
    def test_health_check(self, client):
        assert client.health_check() is True

    def test_store_and_retrieve_shot(self, client):
        # Store a shot
        shot = client.store_shot(
            counts={"00": 500, "11": 500},
            backend="integration_test",
            circuit_hash="a" * 64,
            n_qubits=2,
            tags={"test": True},
        )

        assert shot.id is not None
        assert shot.counts == {"00": 500, "11": 500}
        assert shot.metadata.backend == "integration_test"

        # Retrieve it
        retrieved = client.get_shot(shot.id)
        assert retrieved.id == shot.id
        assert retrieved.counts == shot.counts

    def test_query_with_filters(self, client):
        # Store shots with different properties
        for i, backend in enumerate(["backend_a", "backend_a", "backend_b"]):
            client.store_shot(
                counts={"00": 100 + i},
                backend=backend,
                circuit_hash=str(i) * 64,
                n_qubits=2,
            )

        # Query with filter
        shots = client.query_shots(backend="backend_a")
        assert len(shots) >= 2
        for shot in shots:
            assert shot.metadata.backend == "backend_a"

    def test_query_interface(self, client):
        from openshots import results

        # Store a shot
        client.store_shot(
            counts={"00": 250, "11": 250},
            backend="query_interface_test",
            circuit_hash="b" * 64,
            n_qubits=2,
        )

        # Query using the results interface
        query = results(client).filter(backend="query_interface_test")
        count = query.count()
        assert count >= 1

        # Test iteration
        for histogram in query:
            assert isinstance(histogram, dict)
            assert all(isinstance(k, str) for k in histogram)

    def test_concat_results(self, client):
        from openshots import results_int

        # Store multiple shots
        for _ in range(3):
            client.store_shot(
                counts={"00": 100, "11": 100},
                backend="concat_test",
                circuit_hash="c" * 64,
                n_qubits=2,
            )

        # Concat results
        query = results_int(client).filter(backend="concat_test", circuit_hash="c" * 64)
        combined = query.concat()

        assert isinstance(combined, dict)
        # All keys should be integers
        assert all(isinstance(k, int) for k in combined)
        # Should have 0 (for "00") and 3 (for "11") as keys
        assert 0 in combined or 3 in combined


def bell(angle: float):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    qc = QuantumCircuit(
        QuantumRegister(2, "q"), ClassicalRegister(1, "a"), ClassicalRegister(1, "b")
    )
    qc.ry(angle, 0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def reordered(angle: float):
    """The same circuit, with its results in the other order."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2)
    qc.ry(angle, 0)
    qc.cx(0, 1)
    qc.measure([1, 0], [0, 1])
    return qc


def folded(angle: float):
    qc = bell(angle)
    qc.data.insert(1, qc.data[1])
    qc.data.insert(1, qc.data[1])
    return qc


def test_uploaded_runs_can_be_reused_at_once_by_their_account_only(
    client, other, moderator, anonymous, tmp_path
):
    name = f"device-{uuid4()}"

    def user(folder: str, by: OSRClient = client, **settings):
        store = LocalStore(tmp_path / folder / "runs.sqlite3")
        return cache(Device(name=name), by, store=store, **settings)

    # Nothing is uploaded unless it is asked.
    user("a").run(bell(1.0), shots=300).result()
    assert list(client.iter_collections(backend=name)) == []

    job = user("b", upload=True).run([bell(1.0), folded(1.0)], shots=300)
    job.result()
    uploaded = list(client.iter_collections(backend=name))
    assert len(uploaded) == 2
    assert {c.metadata["result_kind"] for c in uploaded} == {"hardware_counts"}
    assert {c.state for c in uploaded} == {"pending"}
    assert {c.contributor for c in uploaded} == {client.account()["name"]}

    received = user("c").run(bell(1.0), shots=300)
    assert received.from_cache
    assert counts(bell(1.0), received) == counts(bell(1.0), job)
    origin = received.result()[0].metadata["osr"]
    assert origin["collection_ids"][0][0] in {c.id for c in uploaded}
    assert origin["runs"][0][0]["state"] == "pending"

    # Nobody else is told that they exist, not even with the local file of this user.
    for number, stranger in enumerate((other, moderator, anonymous)):
        assert list(stranger.iter_collections(backend=name)) == []
        for collection in uploaded:
            for read in (stranger.get_collection, stranger.record, stranger.get_shot):
                with pytest.raises(OSRError, match="404 resource not found"):
                    read(collection.id)
        assert not user(f"s{number}", stranger).run(bell(1.0), shots=1).from_cache
        assert not user("c", stranger).run(bell(1.0), shots=1).from_cache
    assert user("c").run(bell(1.0), shots=300).from_cache
    # The same script gets the same shots again, and other objects do not run out.
    assert counts(bell(1.0), user("c").run(bell(1.0), shots=300)) == counts(
        bell(1.0), job
    )
    same = user("d").run(reordered(1.0), shots=300)
    assert same.from_cache
    assert counts(reordered(1.0), same) == counts(bell(1.0), job)

    assert not user("e", match="exact").run(reordered(1.0), shots=300).from_cache
    assert not user("f").run(bell(1.0), shots=301).from_cache
    assert user("g", match="ideal").run(bell(1.0), shots=600).from_cache
    assert not user("h").run(bell(1.1), shots=300).from_cache
    assert not user("i", options={"twirling": True}).run(bell(1.0)).from_cache


def test_results_without_options_are_found_but_not_reused(client, tmp_path):
    from openshots import results
    from tests.stand_ins import Device, cache

    name = f"device-{uuid4()}"
    client.store_shot({"00": 10, "11": 10}, backend=name, circuit=bell(1.0), n_qubits=2)
    assert not cache(Device(name=name), client).run(bell(1.0), shots=5).from_cache
    for match in ("exact", "physical", "ideal"):
        query = results(client).filter(backend=name, circuit=bell(1.0), match=match)
        assert query.all()[0].counts == {"00": 10, "11": 10}


def test_searches_by_match_level(client):
    from openshots import results

    name = f"device-{uuid4()}"
    for i, qc in enumerate((bell(1.0), reordered(1.0), folded(1.0), bell(1.1))):
        client.store_shot({"00": i + 1}, backend=name, circuit=qc, n_qubits=2)
    expected = {"exact": [1], "physical": [2, 1], "ideal": [3, 2, 1]}
    for match, shots in expected.items():
        query = results(client).filter(backend=name, circuit=bell(1.0), match=match)
        assert [counts["00"] for counts in query] == shots
        assert query.count() == len(shots)
        if match == "ideal":
            assert query.report is not None and query.report.complete
            assert query.report.rejected == 1


def test_counts_come_back_in_the_bits_of_the_circuit(client, tmp_path):
    """Eleven qubits, several registers, and one classical bit that is never set."""
    rng, angle = random.Random(3), random.uniform(0.5, 2.5)
    places: Places = [*range(11), None]
    published: Counter[frozenset[int]] = Counter()
    hashes = []
    for i, registers in enumerate([[3, 9], [12], [5, 1, 6]]):
        layout = shuffled(rng, places)
        qc = circuit(layout, registers, angle)
        store = LocalStore(tmp_path / f"publisher{i}.sqlite3")
        device = Device(seed=random.randrange(2**20), name="layouts")
        sampler = cache(device, client, upload=True, auto_store=False, store=store)
        # Different options: each run is measured instead of reusing the previous one.
        sampler.options = {"run": i}
        published += by_qubit(counts(qc, sampler.run(qc, shots=100)), layout)
        hashes.append(circuit_to_hash(qc))
    wanted = shuffled(rng, places)
    qc = circuit(wanted, [2, 7, 3], angle)
    for match in ("physical", "ideal"):
        query = results(client).filter(circuit=qc, match=match, backend="layouts")
        assert query.count() == 3
        assert by_qubit(query.concat(), wanted) == published
        assert sum((by_qubit(found, wanted) for found in query), Counter()) == published
        first = query.first()
        assert isinstance(first, Shot) and first.metadata.bit_order is not None
        # The record on the server is still in the bits of its own circuit.
        stored = client.get_collection(first.id)
        assert stored.bit_order is None and stored.values() != first.counts
        assert sorted(stored.values().values()) == sorted(first.counts.values())
        listed = client.iter_collections(circuit=qc, match=match, backend="layouts")
        assert [c.metadata["circuit_hash"] for c in listed] == hashes[::-1]

    received: Counter[frozenset[int]] = Counter()
    for i in range(3):
        store = LocalStore(tmp_path / f"reader{i}.sqlite3")
        sampler = cache(
            Device(name="layouts"),
            client,
            options={"run": i},
            auto_store=i > 0,
            store=store,
        )
        for shots in (30, 70):
            job = sampler.run(qc, shots=shots)
            assert job.from_cache
            received += by_qubit(counts(qc, job), wanted)
        assert store.path.exists() == (i > 0)
    assert received == published


def test_sampling_on_the_server_requires_the_options(client):
    import httpx

    from openshots.models import circuit_to_hash

    name = f"device-{uuid4()}"
    options = {"scheme": "sampler-options-v1", "sampler": "declared", "options": {}}
    client.store_shot(
        {"00": 10},
        backend=name,
        circuit=bell(1.0),
        n_qubits=2,
        sampler_options=options,
    )

    def sample(value: dict) -> dict:
        return client.sample_cache(
            backend=name,
            n_qubits=2,
            shots=4,
            sampler_options=value,
            circuit_hash=circuit_to_hash(bell(1.0)),
        )

    assert sample(options)["counts"] == {"00": 4}
    assert not sample({**options, "options": {"twirling": True}})["hit"]
    with pytest.raises(httpx.HTTPStatusError):
        sample({})


def test_simulated_results_are_uploaded_as_such(client):
    from qiskit.primitives import StatevectorSampler

    from openshots import SamplerCache

    name = f"simulator-{uuid4()}"
    simulator = SamplerCache(
        StatevectorSampler(seed=1), client, _backend_name=name, upload=True
    )
    job = simulator.run(bell(1.0), shots=11)
    assert not job.from_cache
    returned = job.result()
    assert job.result() is returned
    rows = client.query_shots(backend=name)
    assert len(rows) == 1 and sum(rows[0].counts.values()) == 11
    assert rows[0].metadata.result_kind == "simulation_counts"
    assert not simulator.run(bell(1.0), shots=11).from_cache


def test_equivalent_problems_translate_states_and_objectives(client):
    import random
    from fractions import Fraction

    rng = random.Random()
    n = 7
    pairs = [(i, j) for j in range(n) for i in range(j)]
    # Random weights keep this run apart from the records of earlier ones.
    weights = {pair: rng.randint(-(10**9), 10**9) for pair in pairs}
    linear = [Fraction(rng.randint(-99, 99), 100) for _ in range(n)]
    place = rng.sample(range(n), n)
    flips = [rng.random() < 0.5 for _ in range(n)]
    scale = Fraction(5, 4)

    def cost(state: int) -> Fraction:
        x = [state >> i & 1 for i in range(n)]
        value = sum((a * b for a, b in zip(linear, x, strict=True)), Fraction(0))
        return value + sum(w * x[i] * x[j] for (i, j), w in weights.items())

    # The same problem over spins, with other variables, as a maximisation.
    fields = [-a / 2 for a in linear]
    for (i, j), w in weights.items():
        fields[i] -= Fraction(w, 4)
        fields[j] -= Fraction(w, 4)
    sign = [-1 if flip else 1 for flip in flips]
    spin_linear = {place[i]: -scale * sign[i] * fields[i] for i in range(n)}
    spin_quadratic = {
        (place[i], place[j]): -scale * sign[i] * sign[j] * Fraction(w, 4)
        for (i, j), w in weights.items()
    }

    def gain(state: int) -> Fraction:
        s = [1 - 2 * (state >> i & 1) for i in range(n)]
        value = sum((h * s[i] for i, h in spin_linear.items()), Fraction(0))
        return value + sum(w * s[i] * s[j] for (i, j), w in spin_quadratic.items())

    def store(objective: dict) -> dict:
        data = {"quadratic_objective": objective}
        return client.create_resource(
            "problems", {"kind": "test", "n_variables": n, "data": data}
        )

    first = store(
        {
            "form": "qubo",
            "sense": "minimize",
            "linear": [[i, float(a)] for i, a in enumerate(linear)],
            "quadratic": [[i, j, w] for (i, j), w in weights.items()],
        }
    )
    second = store(
        {
            "form": "ising",
            "sense": "maximize",
            "linear": [[i, float(h)] for i, h in spin_linear.items()],
            "quadratic": [[i, j, float(w)] for (i, j), w in spin_quadratic.items()],
        }
    )
    weights[0, 1] += 1
    near_miss = store(
        {
            "form": "qubo",
            "sense": "minimize",
            "linear": [[i, float(a)] for i, a in enumerate(linear)],
            "quadratic": [[i, j, w] for (i, j), w in weights.items()],
        }
    )
    weights[0, 1] -= 1

    found = client.equivalent_problems(first["id"])
    assert [p.problem["id"] for p in found.problems] == [second["id"]]
    assert near_miss["equivalence"]["canonical_hash"] != found.canonical_hash
    by_hash = client.iter_resources("problems", canonical_hash=found.canonical_hash)
    assert {p["id"] for p in by_hash} == {first["id"], second["id"]}

    mapping = found.problems[0].mapping
    for state in range(1 << n):
        assert gain(mapping.apply(state)) == mapping.objective(cost(state))
    back = client.equivalent_problems(second["id"]).problems[0].mapping
    assert back == mapping.inverse()

    # A solution of the first problem is a solution of the second one.
    best = min(range(1 << n), key=cost)
    assert gain(mapping.apply(best)) == max(map(gain, range(1 << n)))
    solution = client.create_resource(
        "solutions",
        {
            "problem_id": second["id"],
            "state": mapping.apply(format(best, f"0{n}b")),
            "status": "optimal",
        },
    )
    stored = bytes.fromhex(solution["state"].removeprefix("\\x"))
    assert int.from_bytes(stored, "little") == mapping.apply(best)


def test_deletion_and_quota(client, other):
    before = client.account()["used_bytes"]
    name = f"device-{uuid4()}"
    shot = client.store_shot({"00": 1}, backend=name, circuit=bell(1.0), n_qubits=2)
    circuit_id = shot.metadata.provenance["circuit_id"]
    assert shot.metadata.state == "pending"
    assert client.account()["used_bytes"] > before
    listed = [record.id for record in client.my_records(kind="collections", limit=1)]
    assert listed == [shot.id]
    with pytest.raises(OSRError, match="this record is used by"):
        client.delete_record(circuit_id)
    with pytest.raises(OSRError, match="404"):
        other.delete_record(shot.id)
    deleted = client.delete_record(shot.id, unused=True)
    # The circuit and its two artifacts, unless another test uses the same ones.
    assert {shot.id, circuit_id} <= set(deleted) and len(deleted) <= 4
    with pytest.raises(OSRError, match="404"):
        client.get_shot(shot.id)
    assert client.account()["used_bytes"] <= before

    upload = client.start_upload({"n_qubits": 2, "backend": name})
    assert upload["id"] in {found["id"] for found in client.my_uploads()}
    client.delete_upload(upload["id"])
    assert upload["id"] not in {found["id"] for found in client.my_uploads()}


def test_keys_are_managed_by_their_account(client, other, anonymous):
    new = client.create_key("test", expires_at=datetime.now(UTC) + timedelta(hours=1))
    assert new.key not in repr(new)
    with OSRClient(api_key=new.key) as second:
        assert second.account_id == client.account()["id"] == second.account()["id"]
        known = {key["id"]: key for key in second.list_keys()}
        assert known[new.id]["label"] == "test"
        with pytest.raises(OSRError, match="404"):
            other.revoke_key(new.id)
        client.revoke_key(new.id)
        # Even for public data: a wrong key is never treated like no key. The body can
        # be larger than what the connection holds before the server answers.
        for use in (
            lambda: list(second.iter_collections(limit=1)),
            lambda: second.store_artifact(bytes(30_000_000), format="test"),
        ):
            with pytest.raises(AuthenticationError, match="invalid API key"):
                use()
    for refused in (anonymous.account, anonymous.list_keys):
        with pytest.raises(AuthenticationError, match="needs an API key"):
            refused()
    with pytest.raises(AuthenticationError, match="needs an API key"):
        anonymous.store_shot({"0": 1}, backend="x", circuit_hash="a" * 64, n_qubits=1)
    assert isinstance(list(anonymous.iter_collections(limit=1)), list)


def test_uploads_become_public_without_a_request(
    client, other, moderator, anonymous, tmp_path
):
    approve_uploads(moderator)
    name = f"device-{uuid4()}"

    def user(folder: str, by: OSRClient, **settings):
        store = LocalStore(tmp_path / folder / "runs.sqlite3")
        return cache(Device(name=name), by, store=store, **settings)

    # Angles that no other test uses, so that each circuit has its own files.
    good, wrong, mine = (bell(random.uniform(0.1, 3.0)) for _ in range(3))
    owner = user("owner", client, upload=True)
    owner.run([good, wrong], shots=300).result()
    user("private", client, upload=True, private=True).run(mine, shots=300).result()
    hashes = {circuit_to_hash(c): c for c in (good, wrong, mine)}
    stored = {
        found.metadata["circuit_hash"]: found
        for found in client.iter_collections(backend=name)
    }
    first, second, third = (stored[text] for text in hashes)
    assert [c.state for c in (first, second, third)] == [
        "pending",
        "pending",
        "private",
    ]
    # What will be public cannot refer to what is private.
    metadata = {"n_qubits": 2, "backend": name, "parents": [third.id]}
    with pytest.raises(OSRError, match=f"{third.id} is private"):
        client.store_collection({"00": 1}, metadata=metadata)
    derived = client.store_collection({"00": 1}, metadata=metadata, private=True)
    assert derived.state == "private"

    # The moderator finds all of it in one request, and refuses one circuit.
    found = [r for r in moderator.submitted_publications() if r.automatic]
    [request] = [r for r in found if r.contributor == client.account()["name"]]
    review = moderator.review(request.id)
    listed = {record.id for record in review.publication.records or []}
    assert {first.id, second.id} <= listed and not {third.id, derived.id} & listed
    assert client.record(first.id).state == "pending"
    with pytest.raises(OSRError, match=request.id):
        client.keep_private([first.id])
    refused = second.metadata["circuit_id"]
    approved = moderator.approve(review, leave_out=[refused], reason="wrong angle")
    assert approved.n_records == len(listed) - approved.n_left_out
    result = client.publication(request.id)
    assert (result.state, result.reason) == ("approved", "wrong angle")
    assert {refused, second.id} <= set(result.left_out or [])

    states = [client.get_collection(c.id).state for c in (first, second, third)]
    assert states == ["public", "private", "private"]
    for number, by in enumerate((other, moderator, anonymous)):
        assert [c.id for c in by.iter_collections(backend=name)] == [first.id]
        assert user(f"good {number}", by).run(good, shots=300).from_cache
        for hidden in (wrong, mine):
            assert not user(f"hidden {number}", by).run(hidden, shots=1).from_cache
    # The same circuit can be shared again, in a new request.
    record = client.store_circuit(wrong)
    assert record["access"]["state"] == "pending"
    assert record["id"] in client.keep_private([record["id"]])
    assert client.record(record["id"]).state == "private"


def test_publication_with_two_users_and_a_moderator(
    client, other, moderator, anonymous, tmp_path
):
    """From a private run to a public one that everyone reuses, then to its withdrawal."""
    approve_uploads(moderator)
    name = f"device-{uuid4()}"
    others = {"other": other, "moderator": moderator, "anonymous": anonymous}

    def user(folder: str, by: OSRClient, **settings):
        store = LocalStore(tmp_path / folder / "runs.sqlite3")
        return cache(Device(name=name), by, store=store, **settings)

    def reused(attempt: str) -> set[str]:
        """Who gets the shots of the user, on a new machine."""
        return {
            person
            for person, by in others.items()
            if user(f"{person} {attempt}", by).run(bell(1.0), shots=1).from_cache
        }

    owner = user("owner", client, upload=True, private=True)
    job = owner.run([bell(1.0), folded(1.0)], shots=300)
    job.result()
    first, second = client.iter_collections(backend=name)
    assert reused("private") == set()

    # The owner checks what would be public, then asks.
    preview = client.preview_publication([first.id, second.id])
    assert {first.id, second.id} == set(preview.requested)
    kinds = Counter(record.kind for record in preview.records)
    assert kinds["collections"] == kinds["executions"] == kinds["circuits"] == 2
    assert name in str(preview) and "metadata" in str(preview)
    assert list(client.my_publications(state="pending")) == []
    with pytest.raises(OSRError, match="licence must be CC-BY-4.0"):
        client.request_publication(preview, licence="", confirms_rights=True)
    with pytest.raises(OSRError, match="right to publish"):
        client.request_publication(preview, licence="CC-BY-4.0", confirms_rights=False)
    request = client.request_publication(
        preview, licence="CC-BY-4.0", confirms_rights=True, note="Two Bell circuits"
    )
    assert request.state == "pending" and request.records is not None
    listed = {record.id for record in request.records}
    assert listed == {record.id for record in preview.records}
    assert client.get_collection(first.id).state == "pending"
    with pytest.raises(OSRError, match="withdraw the request first"):
        client.delete_record(first.id)

    # Users are not moderators, and other requests do not exist for them.
    for refused in (
        lambda: list(other.submitted_publications()),
        lambda: other.review(request.id),
        lambda: other.withdraw_records([first.id], reason="no"),
        lambda: list(client.moderation_log()),
    ):
        with pytest.raises(NotAllowedError, match="only for moderators"):
            refused()
    with pytest.raises(OSRError, match="404"):
        other.publication(request.id)
    assert reused("pending") == set()

    # The moderator reads everything, but only as part of the request.
    assert request.id in {found.id for found in moderator.submitted_publications()}
    review = moderator.review(request.id)
    assert review.publication.note == "Two Bell circuits"
    assert review.publication.contributor == client.account()["name"]
    for record in review.publication.records or []:
        content = review.read(record)
        if isinstance(content, Collection):
            assert content.state == "pending"
            assert content.values() == client.get_collection(record.id).values()
        elif isinstance(content, bytes):
            assert content == client.get_artifact(record.id)
        else:
            assert content == client.get_resource(record.kind, record.id)
        with pytest.raises(OSRError, match="404"):
            moderator.record(record.id)

    approved = moderator.approve(review)
    assert approved.state == "approved" and not approved.decided_by_contributor
    with pytest.raises(OSRError, match="already approved"):
        moderator.reject(request.id, reason="too late")
    assert reused("approved") == set(others)
    seen = anonymous.get_collection(first.id)
    assert (seen.state, seen.contributor) == ("public", client.account()["name"])
    assert anonymous.record(first.id).published_at == approved.decided_at
    public = {collection.id for collection in anonymous.iter_collections(backend=name)}
    assert public == {first.id, second.id}
    with pytest.raises(OSRError, match="a public record cannot be deleted"):
        client.delete_record(first.id)
    decisions = [d for d in moderator.moderation_log() if d["actor"] is not None]
    assert decisions[0]["publication_id"] == request.id

    # Runs that were copied while they were public can be used by anyone on this machine.
    again = user("other approved", anonymous).run(bell(1.0), shots=1)
    assert again.from_cache
    origin = again.result()[0].metadata["osr"]["runs"][0][0]
    assert (origin["state"], origin["contributor"]) == ("public", seen.contributor)

    # A withdrawal removes them for everyone, their owner included.
    circuits = [c.metadata["circuit_id"] for c in (first, second)]
    with pytest.raises(OSRError, match=first.id):
        moderator.withdraw_records(circuits, reason="wrong angles")
    answer = moderator.withdraw_records([first.id, second.id], reason="wrong angles")
    assert set(answer["withdrawn"]) == {first.id, second.id}
    assert reused("withdrawn") == set()
    assert not user("owner withdrawn", client).run(bell(1.0), shots=1).from_cache
    for reader in (client, *others.values()):
        assert list(reader.iter_collections(backend=name)) == []
        with pytest.raises(WithdrawnError) as error:
            reader.get_collection(first.id)
        assert error.value.reason == "wrong angles"


def test_rejected_and_withdrawn_requests(client, moderator):
    name = f"device-{uuid4()}"
    shot = client.store_shot(
        {"00": 1}, backend=name, circuit_hash="a" * 64, n_qubits=2, private=True
    )
    consent = {"licence": "CC-BY-4.0", "confirms_rights": True}
    request = client.request_publication(
        client.preview_publication([shot.id]), **consent
    )
    review = moderator.review(request.id)
    assert client.withdraw_publication(request.id).state == "withdrawn"
    with pytest.raises(OSRError, match="already withdrawn"):
        moderator.approve(review)

    request = client.request_publication(
        client.preview_publication([shot.id]), **consent
    )
    moderator.reject(request.id, reason="Which circuit is it?")
    found = client.publication(request.id)
    assert (found.state, found.reason) == ("rejected", "Which circuit is it?")
    assert [record.id for record in found.records or []] == [shot.id]
    hidden = moderator.review(request.id).publication
    assert (hidden.note, hidden.records) == (None, None)
    states = {found.state for found in client.my_publications(limit=2)}
    assert states == {"rejected", "withdrawn"}

    # The records are private again, and can be deleted.
    preview = client.preview_publication([shot.id])
    client.delete_record(shot.id)
    with pytest.raises(OSRError, match="unknown record"):
        client.request_publication(preview, **consent)


def test_a_correction_replaces_a_public_result_once_approved(client, other, moderator):
    name = f"device-{uuid4()}"
    metadata = {"n_qubits": 2, "backend": name}

    def publish(collection_id: str):
        preview = client.preview_publication([collection_id])
        request = client.request_publication(
            preview, licence="CC-BY-4.0", confirms_rights=True
        )
        moderator.approve(moderator.review(request.id))

    old = client.store_collection({"00": 1}, metadata=metadata)
    publish(old.id)
    new = {**metadata, "supersedes_id": old.id}
    with pytest.raises(NotAllowedError):
        other.store_collection({"00": 2}, metadata=new)
    new = client.store_collection({"00": 2}, metadata=new)

    def current(by: OSRClient) -> list[str]:
        return [found.id for found in by.iter_collections(backend=name)]

    assert current(client) == [new.id] and current(other) == [old.id]
    publish(new.id)
    assert current(client) == current(other) == [new.id]
