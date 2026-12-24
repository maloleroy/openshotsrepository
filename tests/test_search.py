import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from openshots import ideal, results, results_int, search
from openshots.filters import circuit_hash
from openshots.models import circuit_to_hash
from tests.stand_ins import FakeServer
from tests.test_ideal import ghz, layered

BACKEND = FakeManilaV2()


def store(server: FakeServer, circuit: QuantumCircuit, shots: int, **metadata) -> str:
    """Publish a result that its number of shots identifies."""
    return (
        server.client()
        .store_shot(
            {"0" * circuit.num_clbits: shots},
            backend=metadata.pop("backend", BACKEND.name),
            circuit=circuit,
            n_qubits=circuit.num_clbits,
            idempotency_key=f"{shots}",
            **metadata,
        )
        .id
    )


def found(server: FakeServer, circuit: QuantumCircuit, match=None, **filters) -> list:
    query = results(server.client()).filter(circuit=circuit, match=match, **filters)
    return [sum(counts.values()) for counts in query]


@pytest.fixture
def server() -> FakeServer:
    """Results of a compiled circuit, written and compiled in several ways."""
    server = FakeServer()
    logical = layered(random.Random(3), 3, 1)
    compiled = transpile(logical, BACKEND, initial_layout=[0, 1, 2], seed_transpiler=1)
    moved = transpile(logical, BACKEND, initial_layout=[4, 3, 2], seed_transpiler=1)
    renamed = QuantumCircuit(QuantumRegister(5, "x"), ClassicalRegister(3, "y"))
    renamed.compose(compiled, inplace=True)
    server.records["circuits"] = {
        "logical": logical,
        "compiled": compiled,
        "renamed": renamed,
    }
    store(server, compiled, 1)
    store(server, renamed, 2)
    store(server, moved, 3)
    store(server, layered(random.Random(4), 3, 1), 4)
    store(server, compiled, 5)
    return server


def circuit(server: FakeServer, name: str) -> QuantumCircuit:
    return server.records["circuits"][name]


def test_levels_widen_a_search(server):
    compiled = circuit(server, "compiled")
    assert found(server, compiled) == [5, 1]
    assert found(server, compiled, "exact") == [5, 1]
    assert found(server, compiled, "physical") == [5, 2, 1]
    assert found(server, compiled, "ideal") == [5, 3, 2, 1]
    assert found(server, circuit(server, "logical"), "physical") == []
    assert found(server, circuit(server, "logical"), "ideal") == [5, 3, 2, 1]


def test_other_filters_and_functions_still_apply(server):
    compiled = circuit(server, "compiled")
    store(server, compiled, 6, backend="other")
    store(server, circuit(server, "renamed"), 7, result_kind="simulation_counts")
    for match in ("physical", "ideal"):
        assert found(server, compiled, match)[:2] == [7, 6]
        assert found(server, compiled, match, backend="other") == [6]
        assert found(server, compiled, match, backend=BACKEND)[:2] == [7, 5]
        assert found(server, compiled, match, result_kind="simulation_counts") == [7]
        assert found(server, compiled, match, n_qubits=4) == []
        query = results_int(server.client()).filter(circuit=compiled, match=match)
        shots = server.client().query_shots(circuit=compiled, match=match)
        assert query.all() == shots
        assert query.count() == len(shots) == len(list(query))
        first = query.first()
        assert first is not None and first == shots[0]
        assert query.concat() == {0: sum(sum(s.counts.values()) for s in shots)}
        client = server.client()
        limited = client.query_shots(circuit=compiled, match=match, limit=2)
        assert limited == shots[:2]
        assert client.query_shots(circuit=compiled, match=match, limit=0) == []


def test_free_gates_are_ignored_if_the_backend_is_given():
    server = FakeServer()
    plain = QuantumCircuit(5, 1)
    plain.sx(0)
    phase = plain.copy()
    phase.rz(0.3, 0)
    for each in (plain, phase):
        each.measure(0, 0)
    store(server, plain, 1)
    assert found(server, phase, "physical", backend=BACKEND) == [1]
    assert found(server, phase, "physical", backend=BACKEND.name) == []
    store(server, phase, 2)
    assert found(server, phase, "physical", backend=BACKEND) == [2, 1]
    with pytest.raises(ValueError, match="backend must be"):
        found(server, phase, "physical", backend=SimpleNamespace())


def test_report_of_an_ideal_search(server, caplog):
    compiled = circuit(server, "compiled")
    query = results(server.client()).filter(circuit=compiled, match="ideal")
    assert query.report is None
    query.first()
    assert query.report is not None and not query.report.complete
    query.all()
    assert query.report == ideal.SearchReport(matched=4, rejected=1, finished=True)
    assert query.report.complete and "missed" not in caplog.text

    # A result without its circuit, one that is not unitary, and one without a form.
    server.client().store_shot(
        {"000": 6}, backend="x", circuit_hash="a" * 64, n_qubits=3, idempotency_key="6"
    )
    dynamic = compiled.copy()
    with dynamic.if_test((dynamic.clbits[0], 1)):
        dynamic.x(1)
    store(server, dynamic, 7)
    old = circuit(server, "logical").copy()
    old.name = "old"
    store(server, old, 8)
    server.collections()[-1]["circuit_id"] = None
    assert len(query.all()) == 4
    assert query.report.undecided == 3 and not query.report.complete
    assert "may have missed" in caplog.text


def test_large_circuits_are_undecided():
    server = FakeServer()
    large = ghz(ideal.MAX_WIRES + 1)
    padded = large.copy()
    padded.barrier()
    store(server, padded, 1)
    store(server, large, 2)
    query = results(server.client()).filter(circuit=large, match="ideal")
    assert [sum(counts.values()) for counts in query] == [2]
    assert query.report == ideal.SearchReport(matched=1, undecided=1, finished=True)


@pytest.mark.parametrize("name, value", [("MAX_CIRCUITS", 2), ("MAX_LISTED", 3)])
def test_searches_are_bounded(server, monkeypatch, name, value):
    monkeypatch.setattr(ideal if name == "MAX_CIRCUITS" else search, name, value)
    logical = circuit(server, "logical")
    query = results(server.client()).filter(circuit=logical, match="ideal")
    query.all()
    report = query.report
    assert report is not None and not report.complete and report.finished
    if name == "MAX_CIRCUITS":
        assert (report.matched, report.rejected, report.unchecked) == (1, 1, 3)
        assert server.paths["GET circuits"] == 2
    else:
        assert report.truncated and report.matched + report.rejected == 3


def test_inconsistent_circuits_do_not_match(server):
    def tamper(path, item):
        if path == "circuits":
            item["circuit_hash"] = "0" * 64

    server.tamper = tamper
    query = results(server.client()).filter(
        circuit=circuit(server, "logical"), match="ideal"
    )
    assert query.all() == []
    assert query.report is not None and query.report.undecided == 5


def test_invalid_levels_and_replaced_circuits(server):
    compiled = circuit(server, "compiled")
    query = results(server.client())
    with pytest.raises(ValueError, match="give circuit="):
        query.filter(match="ideal")
    with pytest.raises(ValueError, match="must be one of"):
        query.filter(circuit=compiled, match="close")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="not a hash"):
        server.client().query_shots(circuit_hash="a" * 64, match="ideal")
    digest = circuit_to_hash(compiled)
    ideal_query = query.filter(circuit=compiled, match="ideal")
    for replaced in (
        ideal_query.filter(circuit=compiled),
        ideal_query.filter(circuit_hash=digest),
        ideal_query.filter(circuit_hash == digest),
    ):
        assert replaced._filters == {"circuit_hash": digest}
    again = query.filter(circuit_hash="a" * 64).filter(circuit=compiled, match="ideal")
    assert again._filters == {"circuit": compiled, "match": "ideal"}


def test_physical_search_of_a_circuit_without_a_form():
    server = FakeServer()
    inner = QuantumCircuit(1, name="custom")
    inner.h(0)
    custom = QuantumCircuit(1, 1)
    custom.append(inner.to_gate(), [0])
    custom.measure(0, 0)
    store(server, custom, 1)
    assert found(server, custom, "physical") == [1]
    assert found(server, custom, "ideal") == [1]


def test_nothing_is_stored_locally_by_a_search(server, cache_path: Path):
    found(server, circuit(server, "logical"), "ideal")
    assert not cache_path.exists()
