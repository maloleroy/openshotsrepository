"""Integration tests that require a running server.

Run these with:
    OSR_INTEGRATION_TESTS=1 OSR_SERVER_URL=http://localhost:8000 \
        uv run pytest tests/test_integration.py -v

Make sure the server is running:
    cd ../server && DATABASE_URL=postgres://... cargo run --locked
"""

import os
import random
from collections import Counter

import pytest

from openshots import LocalStore, Shot, results
from openshots.models import circuit_to_hash
from tests.stand_ins import Device, cache
from tests.stand_ins import counts as joint_counts
from tests.test_layouts import Places, by_qubit, circuit, shuffled

# Skip all tests if server is not available
pytestmark = pytest.mark.skipif(
    os.environ.get("OSR_INTEGRATION_TESTS") != "1",
    reason="Integration tests disabled. Set OSR_INTEGRATION_TESTS=1 to run.",
)


@pytest.fixture
def client():
    """Get a client connected to the test server."""
    from openshots.client import OSRClient

    client = OSRClient(
        base_url=os.environ.get("OSR_SERVER_URL", "http://localhost:8000")
    )
    yield client
    client.close()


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
        for counts in query:
            assert isinstance(counts, dict)
            assert all(isinstance(k, str) for k in counts)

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


def test_published_runs_reach_other_users(client, tmp_path):
    from uuid import uuid4

    from openshots import LocalStore
    from tests.stand_ins import Device, cache, counts

    name = f"device-{uuid4()}"

    def user(folder: str, **settings):
        store = LocalStore(tmp_path / folder / "runs.sqlite3")
        return cache(Device(name=name), client, store=store, **settings)

    # Nothing is published unless it is asked.
    user("a").run(bell(1.0), shots=300).result()
    assert list(client.iter_collections(backend=name)) == []

    job = user("b", publish=True).run([bell(1.0), folded(1.0)], shots=300)
    job.result()
    published = list(client.iter_collections(backend=name))
    assert len(published) == 2
    assert {c.metadata["result_kind"] for c in published} == {"hardware_counts"}

    received = user("c").run(bell(1.0), shots=300)
    assert received.from_cache
    assert counts(bell(1.0), received) == counts(bell(1.0), job)
    origin = received.result()[0].metadata["osr"]
    assert origin["collection_ids"][0][0] in {c.id for c in published}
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
    from uuid import uuid4

    from openshots import results
    from tests.stand_ins import Device, cache

    name = f"device-{uuid4()}"
    client.store_shot({"00": 10, "11": 10}, backend=name, circuit=bell(1.0), n_qubits=2)
    assert not cache(Device(name=name), client).run(bell(1.0), shots=5).from_cache
    for match in ("exact", "physical", "ideal"):
        query = results(client).filter(backend=name, circuit=bell(1.0), match=match)
        assert query.all()[0].counts == {"00": 10, "11": 10}


def test_searches_by_match_level(client):
    from uuid import uuid4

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
        sampler = cache(device, client, publish=True, auto_store=False, store=store)
        # Different options: each run is measured instead of reusing the previous one.
        sampler.options = {"run": i}
        published += by_qubit(joint_counts(qc, sampler.run(qc, shots=100)), layout)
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
            received += by_qubit(joint_counts(qc, job), wanted)
        assert store.path.exists() == (i > 0)
    assert received == published


def test_sampling_on_the_server_requires_the_options(client):
    from uuid import uuid4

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


def test_simulated_results_are_published_as_such(client):
    from uuid import uuid4

    from qiskit.primitives import StatevectorSampler

    from openshots import SamplerCache

    name = f"simulator-{uuid4()}"
    simulator = SamplerCache(
        StatevectorSampler(seed=1), client, _backend_name=name, publish=True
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
