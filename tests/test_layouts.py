"""Results of circuits that only differ by the classical bits they measure into.

Such circuits have the same physical form, so that a search or a cache can use the
results of one for the other. The counts must then come back in the bits of the
circuit that was asked for. The reference used here is what each qubit gave.
"""

import hashlib
import random
from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Qubit
from qiskit.qasm3 import dumps

from openshots import SearchReport, fields, ideal, layouts, results, results_int, search
from openshots.circuits import physical_form
from openshots.local import LocalStore
from openshots.models import Shot, circuit_to_hash
from tests.stand_ins import Device, FakeServer, cache, counts

type Places = list[int | None]
"""For each classical bit, the qubit measured into it."""


def circuit(places: Places, registers: list[int], angle: float = 1.0) -> QuantumCircuit:
    """Entangle the qubits, flip some of them, and measure them into the given bits."""
    qubits = max(place for place in places if place is not None) + 1
    qc = QuantumCircuit(
        QuantumRegister(qubits, "q"),
        *(ClassicalRegister(size, f"c{i}") for i, size in enumerate(registers)),
    )
    qc.ry(angle, 0)
    for i in range(1, qubits):
        if i % 3:
            qc.cx(0, i)
        if i % 2:
            qc.x(i)
        if i % 4 == 0:
            qc.ry(angle, i)
    for bit, place in enumerate(places):
        if place is not None:
            qc.measure(place, bit)
    return qc


def by_qubit(states: dict, places: Places) -> Counter[frozenset[int]]:
    """Occurrences of each set of qubits that gave 1, whatever the bits they went to."""
    seen = Counter()
    for state, n in states.items():
        value = state if isinstance(state, int) else int(state, 2)
        ones = [place for bit, place in enumerate(places) if value >> bit & 1]
        assert None not in ones, "a bit that is never set has the value 1"
        seen[frozenset(ones)] += n
    return seen


def shuffled(rng: random.Random, places: Places) -> Places:
    return rng.sample(places, len(places))


FIRST: Places = [0, 1, 2, 3, 4, 5, 6, 7, 8, None]
"""Nine qubits measured in order. The last of the ten bits is never set."""


def publish(
    server: FakeServer, places: Places, registers: list[int], **metadata
) -> str:
    """Publish 200 shots of a circuit, measured by a stand-in device."""
    qc = circuit(places, registers)
    found = counts(qc, Device(seed=len(server.uploads)).run([qc], shots=200))
    return publish_values(server, places, registers, found, **metadata)


def publish_values(server, places, registers, values, **metadata) -> str:
    qc = circuit(places, registers)
    client = server.client()
    record = client.store_circuit(qc)
    collection = client.store_collection(
        values,
        metadata={
            "result_kind": "hardware_counts",
            "backend": "device",
            "n_qubits": qc.num_clbits,
            "circuit_hash": record["circuit_hash"],
            "circuit_id": record["id"],
            "circuit_association": "confirmed",
            "metadata": {},
            **metadata,
        },
        idempotency_key=str(len(server.uploads)),
    )
    return collection.id


@pytest.mark.parametrize("match", ["physical", "ideal"])
@pytest.mark.parametrize("seed", range(5))
def test_searches_answer_in_the_bits_of_the_circuit(match, seed):
    rng = random.Random(seed)
    server = FakeServer()
    layouts = [FIRST, shuffled(rng, FIRST), shuffled(rng, FIRST)]
    for places in layouts:
        publish(server, places, [3, 7])
    stored = [
        by_qubit(collection.values(), places)
        for collection, places in zip(
            reversed(list(server.client().iter_collections())), layouts, strict=True
        )
    ]
    newest_first = stored[::-1]
    wanted = shuffled(rng, FIRST)
    qc = circuit(wanted, [4, 1, 5])
    client = server.client()
    arguments: dict[str, Any] = {"circuit": qc, "match": match}

    query = results(client).filter(**arguments)
    assert [by_qubit(found, wanted) for found in query] == newest_first
    assert query.count() == 3
    shots = [shot for shot in query.all() if isinstance(shot, Shot)]
    assert [by_qubit(shot.counts, wanted) for shot in shots] == newest_first
    assert query.first() == shots[0]
    assert by_qubit(query.concat(), wanted) == sum(stored, Counter())
    integers = results_int(client).filter(**arguments)
    assert [by_qubit(found, wanted) for found in integers] == newest_first
    assert by_qubit(integers.concat(), wanted) == sum(stored, Counter())

    projected = results([fields.counts, fields.solution(int), fields.probability])
    projected._client = client
    for (found, solution, shares), expected in zip(
        projected.filter(**arguments), newest_first, strict=True
    ):
        assert by_qubit(found, wanted) == expected
        assert by_qubit({solution: 1}, wanted) <= Counter(expected.keys())
        assert found[format(solution, "010b")] == max(expected.values())
        assert shares == {state: n / 200 for state, n in found.items()}

    for shots in (
        client.query_shots(**arguments),
        list(client.iter_shots(**arguments)),
    ):
        assert [by_qubit(shot.counts, wanted) for shot in shots] == newest_first
    found = [c.values(as_int=True) for c in client.iter_collections(**arguments)]
    assert [by_qubit(values, wanted) for values in found] == newest_first


@pytest.mark.parametrize("match", ["physical", "ideal"])
def test_weighted_results_are_moved_too(match):
    server = FakeServer()
    weights = {"0000000001": 0.25, "0000000110": 0.5, "0100000000": 0.25}
    kind = "probabilities"
    publish_values(server, FIRST, [10], weights, result_kind=kind, backend=None)
    wanted: Places = [8, 1, None, 2, 0, 3, 4, 5, 6, 7]
    found = server.client().iter_collections(circuit=circuit(wanted, [10]), match=match)
    assert [collection.values() for collection in found] == [
        {"0000010000": 0.25, "0000001010": 0.5, "0000000001": 0.25}
    ]


def test_each_level_includes_the_previous_one():
    server = FakeServer()
    rng = random.Random(2)
    layouts = [shuffled(rng, FIRST) for _ in range(4)]
    for places in layouts:
        publish(server, places, [10])
    for places in layouts:
        found = {}
        for match in ("exact", "physical", "ideal"):
            listed = server.client().iter_collections(
                circuit=circuit(places, [10]), match=match
            )
            found[match] = {collection.id for collection in listed}
        assert len(found["exact"]) == 1
        assert found["exact"] < found["physical"] == found["ideal"]


def test_a_cache_that_stores_nothing_writes_nothing(tmp_path):
    server = FakeServer()
    qc, other = circuit(FIRST, [10]), circuit(FIRST[::-1], [10])
    publisher = LocalStore(tmp_path / "publisher" / "runs.sqlite3")
    job = cache(Device(), server.client(), publish=True, store=publisher).run(
        qc, shots=300
    )
    expected = by_qubit(counts(qc, job), FIRST)
    store = LocalStore(tmp_path / "mine" / "runs.sqlite3")
    device = Device()
    sampler = cache(device, server.client(), auto_store=False, store=store)
    received = Counter()
    for each, places in ((qc, FIRST), (other, FIRST[::-1]), (qc, FIRST)):
        job = sampler.run(each, shots=100)
        assert job.from_cache
        received.update(by_qubit(counts(each, job), places))
    # Three disjoint parts of the published run, in the bits of each circuit.
    assert received == expected
    assert not sampler.run(qc, shots=1).from_cache
    assert not store.path.parent.exists()


@pytest.mark.parametrize("match", ["physical", "ideal"])
@pytest.mark.parametrize("empty", [False, True])
def test_a_cache_that_stores_nothing_only_reads_its_file(match, empty, tmp_path):
    server = FakeServer()
    qc, other = circuit(FIRST, [10]), circuit(FIRST[::-1], [10])
    publisher = LocalStore(tmp_path / "publisher.sqlite3")
    cache(Device(), server.client(), publish=True, store=publisher).run(
        qc, shots=100
    ).result()
    store = LocalStore(tmp_path / "mine" / "runs.sqlite3")
    if empty:
        store.path.parent.mkdir()
        store.path.touch(0o600)
    else:
        cache(Device(seed=1), store=store).run(qc, shots=100).result()
    before = store.path.read_bytes(), store.path.stat().st_mtime_ns
    sampler = cache(
        Device(), server.client(), auto_store=False, store=store, match=match
    )
    servers = []
    for _ in range(1 if empty else 2):
        job = sampler.run(other, shots=100)
        assert job.from_cache
        runs = job.result()[0].metadata["osr"]["runs"][0]
        servers += [run["server"] for run in runs]
    # The file is used first, then the server, and nothing twice.
    assert servers == ([] if empty else [None]) + ["http://fake"]
    assert not sampler.run(other, shots=1).from_cache
    assert before == (store.path.read_bytes(), store.path.stat().st_mtime_ns)
    assert [path.name for path in store.path.parent.iterdir()] == ["runs.sqlite3"]


def test_the_circuits_used_here_have_one_physical_form():
    rng = random.Random(0)
    forms = [
        physical_form(circuit(shuffled(rng, FIRST), registers))
        for registers in ([10], [3, 7], [1, 1, 8])
    ]
    assert len({form.hash for form in forms if form}) == 1
    assert len({form.outputs for form in forms if form}) == 3


def test_a_cache_that_stores_nothing_compares_what_it_keeps(tmp_path):
    server = FakeServer()
    qc = circuit(FIRST, [10])
    same = qc.copy_empty_like()
    same.barrier()  # another physical form, but the same results on a perfect machine
    same.compose(qc, inplace=True)
    publisher = LocalStore(tmp_path / "publisher.sqlite3")
    settings: dict[str, Any] = {"publish": True, "store": publisher}
    cache(Device(), server.client(), **settings).run(same, shots=100).result()
    store = LocalStore(tmp_path / "mine" / "runs.sqlite3")
    settings = {"auto_store": False, "store": store, "match": "ideal"}
    sampler = cache(Device(), server.client(), **settings)
    before = None
    for _ in range(2):
        job = sampler.run(qc, shots=50)
        runs = job.result()[0].metadata["osr"]["runs"][0]
        assert [run["match"] for run in runs] == ["ideal"]
        # The second part comes from memory, without asking the server again.
        assert before in (None, server.paths)
        before = server.paths
    assert not store.path.parent.exists()


def test_a_moved_result_says_so_and_keeps_its_record():
    server = FakeServer()
    stored = publish(server, FIRST, [10])
    client = server.client()
    same = next(client.iter_collections(circuit=circuit(FIRST, [4, 6]), match="ideal"))
    # Other registers, but the same bits: nothing to move.
    assert same.id == stored and same.bit_order is None
    assert same.shot().metadata.bit_order is None
    wanted = FIRST[::-1]
    moved = next(client.iter_collections(circuit=circuit(wanted, [10]), match="ideal"))
    assert moved.bit_order == moved.shot().metadata.bit_order == tuple(range(9, -1, -1))
    original = next(client.iter_collections())
    assert moved.metadata == original.metadata
    assert moved.values(as_int=True) == {
        int(state[::-1], 2): n for state, n in original.values().items()
    }
    assert list(moved.values()) == sorted(moved.values())


@pytest.mark.parametrize("match", ["physical", "ideal"])
@pytest.mark.parametrize("damage", ["chunks", "shots", "entries"])
def test_moved_results_are_still_checked(match, damage):
    server = FakeServer()
    publish(server, FIRST, [10])
    if damage == "chunks":
        upload = next(iter(server.uploads.values()))
        upload["chunks"] *= 2
    server.tamper = lambda path, item: (
        item.update({damage: item[damage] + 1}) if path == "collections" else None
    )
    found = server.client().iter_collections(
        circuit=circuit(FIRST[::-1], [10]), match=match
    )
    message = "overlap" if damage == "chunks" else "totals differ"
    with pytest.raises(ValueError, match=message):
        next(found).values()


def tampering(change: str):
    def tamper(path: str, item: dict[str, Any]) -> None:
        if path != "circuits":
            return
        physical = item["physical"]
        match change:
            case "no form":
                item["physical"] = None
            case "a measurement twice":
                physical["outputs"][0] = physical["outputs"][1]
            case "a bit too many":
                physical["outputs"].append(None)
            case "a width that differs":
                item["n_clbits"] += 1
            case "another circuit":
                item["circuit_hash"] = "0" * 64
            case "another form":
                physical["hash"] = "0" * 64

    return tamper


@pytest.mark.parametrize("match", ["physical", "ideal"])
@pytest.mark.parametrize(
    "change",
    [
        "no form",
        "a measurement twice",
        "a bit too many",
        "a width that differs",
        "another circuit",
        "another form",
    ],
)
def test_results_in_an_unknown_order_are_left_out(match, change, caplog):
    server = FakeServer()
    publish(server, FIRST, [10])
    server.tamper = tampering(change)
    query = results(server.client()).filter(
        circuit=circuit(FIRST[::-1], [10]), match=match
    )
    assert query.first() is None and "leaves out" in caplog.text
    assert query.concat() == {} and query.count() == 0
    assert query.report == SearchReport(undecided=1, finished=True)
    # The circuit itself needs no comparison.
    query = results(server.client()).filter(circuit=circuit(FIRST, [10]), match=match)
    assert query.count() == 1 and query.report and query.report.complete


@pytest.mark.parametrize("match", ["physical", "ideal"])
@pytest.mark.parametrize(
    "names", [["circuit_hash"], ["circuit_id"], ["circuit_hash", "circuit_id"]]
)
def test_results_of_a_circuit_that_is_not_theirs_are_left_out(match, names):
    server = FakeServer()
    publish(server, FIRST, [10])
    larger = QuantumCircuit(9, 11)
    larger.barrier()
    larger.compose(circuit(FIRST, [10]), clbits=range(10), inplace=True)
    other = server.client().store_circuit(larger)
    values = {"circuit_hash": other["circuit_hash"], "circuit_id": other["id"]}
    server.tamper = lambda path, item: (
        item.update({name: values[name] for name in names})
        if path == "collections"
        else None
    )
    query = results(server.client()).filter(
        circuit=circuit(FIRST[::-1], [10]), match=match
    )
    assert query.all() == [] and query.report
    assert query.report.undecided == 1 and not query.report.complete


@pytest.mark.parametrize("name, value", [("MAX_DOWNLOAD", 1), ("MAX_LISTED", 1)])
@pytest.mark.parametrize("match", ["physical", "ideal"])
def test_reading_circuits_is_bounded(match, name, value, monkeypatch, caplog):
    monkeypatch.setattr(search, name, value)
    server = FakeServer()
    rng = random.Random(1)
    for _ in range(4):
        publish(server, shuffled(rng, FIRST), [10])
    query = results(server.client()).filter(circuit=circuit(FIRST, [10]), match=match)
    assert query.count() == 1 and server.paths["GET circuits"] == 1
    assert query.report and (query.report.matched, query.report.unchecked) == (1, 3)
    assert "leaves out" in caplog.text and "may have missed" in caplog.text


@pytest.mark.parametrize("match", ["physical", "ideal"])
def test_limits_count_the_results_that_are_returned(match):
    server = FakeServer()
    good = publish(server, FIRST, [10])
    publish(server, FIRST[::-1], [10])
    newest = server.collections()[-1]["circuit_id"]
    server.tamper = lambda path, item: (
        item.update(physical=None) if item["id"] == newest else None
    )
    wanted = circuit([*FIRST[1:], 0], [10])
    shots = server.client().query_shots(circuit=wanted, match=match, limit=1)
    assert [shot.id for shot in shots] == [good]
    with pytest.raises(ValueError, match="nonnegative"):
        server.client().query_shots(circuit=wanted, match=match, limit=-1)


@pytest.mark.parametrize("name, value", [("MAX_WIRES", 2), ("MAX_CIRCUITS", 0)])
def test_equal_circuits_need_no_simulation(name, value, monkeypatch):
    # Found even when nothing can be simulated, or among many newer results.
    monkeypatch.setattr(ideal, name, value)
    monkeypatch.setattr(search, "MAX_LISTED", 2)
    server = FakeServer()
    good = publish(server, FIRST, [10])
    for angle in (0.1, 0.2, 0.3):
        qc = circuit(FIRST, [10], angle)
        server.client().store_shot(
            {"0" * 10: 1},
            backend="device",
            circuit=qc,
            n_qubits=10,
            idempotency_key=f"{angle}",
        )
    found = server.client().iter_collections(
        circuit=circuit(FIRST[::-1], [10]), match="ideal"
    )
    assert [collection.id for collection in found] == [good]


@pytest.mark.parametrize("width", [1, 7, 8, 9, 64, 65, 256])
def test_states_and_shots_are_moved_alike(width):
    rng = random.Random(width)
    unset = rng.sample(range(width), width // 5)
    stored = [None if i in unset else (i, 0) for i in range(width)]
    wanted = rng.sample(stored, width)
    order = layouts.bit_order(tuple(stored), tuple(wanted))
    assert order is not None and sorted(order) == list(range(width))
    size = (width + 7) // 8
    states = [rng.getrandbits(width) for _ in range(50)]
    moved = [layouts.state_mover(order)(state) for state in states]
    for state, result in zip(states, moved, strict=True):
        bits = {output: state >> i & 1 for i, output in enumerate(stored)}
        for i, output in enumerate(wanted):
            assert output is None or result >> i & 1 == bits[output]
        assert result.bit_count() == state.bit_count()
    rows = np.array([list(state.to_bytes(size, "big")) for state in states], np.uint8)
    shots = layouts.move_shots(rows, order)
    assert [int.from_bytes(row.tobytes(), "big") for row in shots] == moved


def test_orders_between_other_measurements_do_not_exist():
    a, b = (0, 0), (1, 0)
    for stored, wanted in [
        ((a,), (b,)),
        ((a, b), (a,)),
        ((a,), (a, None)),
        ((a, a), (a, None)),
    ]:
        assert layouts.bit_order(stored, wanted) is None


def crossed(kind: str, places: list[int]) -> QuantumCircuit:
    """A register over bits taken in the given order. OpenQASM does not show it."""
    bits = [Clbit() for _ in places]
    qubits = [Qubit() for _ in places]
    of_bits, of_qubits = [
        [items[i] for i in places] if kind == name else items
        for name, items in (("clbits", bits), ("qubits", qubits))
    ]
    qc = QuantumCircuit(qubits, bits)
    q, c = (
        QuantumRegister(bits=of_qubits, name="q"),
        ClassicalRegister(bits=of_bits, name="c"),
    )
    qc.add_register(q)
    qc.add_register(c)
    qc.x(q[0])
    qc.measure(q, c)
    return qc


@pytest.mark.parametrize("kind", ["clbits", "qubits"])
def test_exact_circuits_have_their_bits_at_the_same_places(kind, tmp_path):
    plain, other = crossed(kind, [0, 1, 2]), crossed(kind, [2, 0, 1])
    assert dumps(plain) == dumps(other)
    assert circuit_to_hash(plain) == hashlib.sha256(dumps(plain).encode()).hexdigest()
    assert circuit_to_hash(other) == circuit_to_hash(crossed(kind, [2, 0, 1]))
    assert (
        len({circuit_to_hash(qc) for qc in (plain, other, crossed(kind, [2, 1, 0]))})
        == 3
    )
    server = FakeServer()
    for exact in (None, server.client()):
        store = LocalStore(tmp_path / f"{exact is None}.sqlite3")
        sampler = cache(
            Device(), exact, store=store, match="exact", publish=exact is not None
        )
        assert sampler.run(plain, shots=50).result()[0].data.c.get_counts() == {
            "001": 50
        }
        again = replace(sampler)
        assert again.run(plain, shots=50).from_cache
        job = again.run(other, shots=50)
        assert not job.from_cache
        assert job.result()[0].data.c.get_counts() == {"001": 50}
    client = server.client()
    query = results(client).filter(circuit=other)
    assert list(query) == [{format(1 << 2, "03b") if kind == "clbits" else "001": 50}]
    for each in (plain, other):
        assert results(client).filter(circuit=each).count() == 1
