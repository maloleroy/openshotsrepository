import itertools
import math
import random
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Clbit, Gate, Parameter, Qubit
from qiskit.circuit.library import CXGate, UnitaryGate, efficient_su2
from qiskit.converters import circuit_to_dag
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from openshots.circuits import GATES, STANDARD, PhysicalForm, parse_form, physical_form
from openshots.samplers import free_gates

ANGLES = (0.0, 0.3, math.pi / 2, -1.25)
FREE = free_gates(FakeManilaV2())


def form(circuit: QuantumCircuit, is_free=None) -> PhysicalForm:
    found = physical_form(circuit, is_free) if is_free else physical_form(circuit)
    assert found is not None
    return found


def random_circuit(rng: random.Random, qubits: int, size: int) -> QuantumCircuit:
    """Random gates, barriers, delays, resets and measurements, each to its own bit."""
    circuit = QuantumCircuit(QuantumRegister(qubits, "q"), ClassicalRegister(size, "c"))
    for i in range(size):
        a, b = rng.sample(range(qubits), 2)
        match rng.randrange(9):
            case 0:
                circuit.sx(a)
            case 1 | 2:
                circuit.rz(rng.choice(ANGLES), a)
            case 3 | 4:
                circuit.cz(a, b)
            case 5:
                circuit.barrier(rng.sample(range(qubits), rng.randint(1, qubits)))
            case 6:
                circuit.delay(rng.choice((16, 32)), a, unit="dt")
            case 7:
                circuit.measure(a, i)
            case 8:
                circuit.reset(a)
    return circuit


def rebuild(circuit: QuantumCircuit, order: Sequence[Any]) -> QuantumCircuit:
    result = circuit.copy_empty_like()
    for instruction in order:
        result.append(instruction)
    return result


def shuffle(circuit: QuantumCircuit, rng: random.Random) -> QuantumCircuit:
    """Swap neighbours that share no bit, many times. Written without a DAG."""
    order = list(circuit.data)
    for _ in range(len(order) ** 2):
        i = rng.randrange(len(order) - 1)
        a, b = order[i], order[i + 1]
        if not {*a.qubits, *a.clbits} & {*b.qubits, *b.clbits}:
            order[i], order[i + 1] = b, a
    return rebuild(circuit, order)


def rename(circuit: QuantumCircuit, rng: random.Random) -> QuantumCircuit:
    """Other registers, names, labels, metadata and global phase, same indices."""
    split = rng.randint(1, circuit.num_qubits - 1)
    result = QuantumCircuit(
        QuantumRegister(split, "left"),
        QuantumRegister(circuit.num_qubits - split, "right"),
        ClassicalRegister(circuit.num_clbits, "bits"),
        name="renamed",
        global_phase=rng.random(),
        metadata={"note": rng.random()},
    )
    for instruction in circuit.data:
        operation = instruction.operation.to_mutable()
        operation.label = f"label {rng.random()}"
        result.append(
            operation,
            [circuit.find_bit(bit).index for bit in instruction.qubits],
            [circuit.find_bit(bit).index for bit in instruction.clbits],
        )
    return result


@pytest.mark.parametrize("seed", range(60))
def test_rewrites_that_the_hardware_does_not_see_keep_the_form(seed):
    rng = random.Random(seed)
    circuit = random_circuit(rng, rng.randint(2, 6), rng.randint(2, 40))
    other = rename(shuffle(circuit, rng), rng)
    # Independent check that the test compares equal circuits, by Qiskit.
    names = rename(circuit, random.Random(0)), rename(other, random.Random(0))
    for named in names:
        named.global_phase = 0
    assert_same_dag(*names, same=True)
    assert form(other) == form(circuit)


def without_labels(circuit: QuantumCircuit) -> QuantumCircuit:
    """Copy with sorted barriers, whose order of qubits has no meaning."""
    result = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for instruction in circuit.data:
        operation = instruction.operation.to_mutable()
        operation.label = None
        qubits = [circuit.find_bit(bit).index for bit in instruction.qubits]
        clbits = [circuit.find_bit(bit).index for bit in instruction.clbits]
        if operation.name == "barrier":
            qubits.sort()
        result.append(operation, qubits, clbits)
    return result


def assert_same_dag(a: QuantumCircuit, b: QuantumCircuit, *, same: bool) -> None:
    dags = [circuit_to_dag(without_labels(circuit)) for circuit in (a, b)]
    assert (dags[0] == dags[1]) == same


def mutate(circuit: QuantumCircuit, rng: random.Random) -> QuantumCircuit:
    """Change one thing: an angle, a qubit, a delay, a barrier, or the order."""
    order = list(circuit.data)
    i = rng.randrange(len(order))
    instruction = order[i]
    operation, qubits = instruction.operation, list(instruction.qubits)
    others = [qubit for qubit in circuit.qubits if qubit not in qubits]
    match rng.randrange(5):
        case 0:
            del order[i]
        case 1 if operation.params:
            changed = operation.to_mutable()
            step = 1 if operation.name == "delay" else rng.choice((1, 1e-3))
            changed.params = [operation.params[0] + step]
            order[i] = instruction.replace(operation=changed)
        case 2 if others:
            qubits[0] = rng.choice(others)
            order[i] = instruction.replace(qubits=qubits)
        case 3 if i:
            order[i - 1], order[i] = order[i], order[i - 1]
        case _:
            barrier = QuantumCircuit(1)
            barrier.barrier(0)
            added = barrier.data[0].replace(qubits=[rng.choice(circuit.qubits)])
            order.insert(i, added)
    return rebuild(circuit, order)


def test_forms_agree_with_qiskit_on_random_changes():
    """Qiskit's own comparison of dependency graphs is the independent criterion."""
    outcomes = {True: 0, False: 0}
    for seed in range(600):
        rng = random.Random(seed)
        circuit = random_circuit(rng, rng.randint(2, 4), rng.randint(2, 12))
        other = mutate(shuffle(circuit, rng), rng)
        same = form(circuit) == form(other)
        assert_same_dag(circuit, other, same=same)
        outcomes[same] += 1
    assert outcomes[True] > 30 and outcomes[False] > 300


def test_forms_of_all_small_circuits():
    """Every order of the same instructions: one form for each sequence per qubit."""
    base = QuantumCircuit(3)
    base.sx(0)
    base.rz(0.5, 0)
    base.cz(0, 1)
    base.x(2)
    base.barrier(1, 2)
    base.delay(8, 2)
    texts: dict[tuple, set[str]] = {}
    for order in itertools.permutations(range(6)):
        circuit = rebuild(base, [base.data[i] for i in order])
        # Two circuits are the same if every qubit sees the same sequence.
        sequences = tuple(
            tuple(i for i in order if qubit in base.data[i].qubits)
            for qubit in base.qubits
        )
        texts.setdefault(sequences, set()).add(form(circuit).text)
    assert all(len(found) == 1 for found in texts.values())
    assert len(set.union(*texts.values())) == len(texts) == 72


def measured(*steps, clbits: int = 1) -> QuantumCircuit:
    """Circuit on 5 qubits: a list of (method, *arguments)."""
    circuit = QuantumCircuit(5, clbits)
    for method, *arguments in steps:
        method(circuit, *arguments)
    return circuit


SX, MEASURE = (QuantumCircuit.sx, 0), (QuantumCircuit.measure, 0, 0)


@pytest.mark.parametrize(
    "first, second",
    [
        ([(QuantumCircuit.rz, 0.5, 0)], [(QuantumCircuit.rz, 0.5 + 1e-15, 0)]),
        ([(QuantumCircuit.rz, 0.5, 0)], [(QuantumCircuit.rz, 0.5 + 2 * math.pi, 0)]),
        ([(QuantumCircuit.rz, 0.5, 0)], [(QuantumCircuit.p, 0.5, 0)]),
        ([(QuantumCircuit.cz, 0, 1)], [(QuantumCircuit.cz, 0, 2)]),
        (
            [(QuantumCircuit.cz, 0, 1)],
            [(QuantumCircuit.cz, 1, 0)],
        ),  # the pulses may differ
        ([SX], [(QuantumCircuit.sx, 1)]),
        ([SX], [SX, (QuantumCircuit.barrier, 0)]),
        (
            [(QuantumCircuit.barrier, 0, 1)],
            [(QuantumCircuit.barrier, 0), (QuantumCircuit.barrier, 1)],
        ),
        ([(QuantumCircuit.delay, 100, 0)], [(QuantumCircuit.delay, 101, 0)]),
        ([(QuantumCircuit.delay, 100, 0)], [(QuantumCircuit.delay, 100, 0, "ns")]),
        ([SX], [SX, (QuantumCircuit.delay, 0, 0)]),
        ([SX, (QuantumCircuit.rz, 0.5, 0)], [(QuantumCircuit.rz, 0.5, 0), SX]),
        ([(QuantumCircuit.x, 0), (QuantumCircuit.x, 0)], []),
        ([(QuantumCircuit.id, 0)], []),
        ([(QuantumCircuit.reset, 0)], []),
        ([MEASURE], [(QuantumCircuit.measure, 1, 0)]),
    ],
)
def test_near_misses_have_other_forms(first, second):
    assert form(measured(*first)).hash != form(measured(*second)).hash


def test_folded_circuit_has_another_form():
    circuit = QuantumCircuit(2, 2)
    circuit.sx(0)
    circuit.cz(0, 1)
    folded = circuit.copy()
    folded.compose(circuit.inverse(), inplace=True)
    folded.compose(circuit, inplace=True)
    for each in (circuit, folded):
        each.measure([0, 1], [0, 1])
    assert form(circuit).hash != form(folded).hash


def test_size_of_the_device_matters():
    # Twirling can act on every qubit of the circuit, used or not.
    assert form(QuantumCircuit(2)).hash != form(QuantumCircuit(3)).hash


def test_text_is_the_documented_one():
    circuit = QuantumCircuit(QuantumRegister(3, "a"), ClassicalRegister(2, "b"))
    circuit.rz(-0.0, 2)
    circuit.sx(2)
    circuit.barrier(2, 0)
    circuit.cz(1, 0)
    circuit.delay(100, 1)
    circuit.measure([2, 1], [0, 1])
    # Hashes are published: neither this text nor its order can ever change.
    assert form(circuit) == PhysicalForm(
        "osr-physical-v1\n"
        "qubits 3\n"
        "rz 2 | 0x0.0p+0\n"
        "sx 2\n"
        "barrier 0 2\n"
        "cz 1 0\n"
        "delay 1 | dt 0x1.9000000000000p+6\n"
        "measure 1\n"
        "measure 2\n",
        ((2, 0), (1, 0)),
    )
    assert form(circuit).hash == (
        "01bbfd7de15d3ad6d687bc2783b00bd15c3cdf6108c9232a8d40ddfb632305c8"
    )


def test_place_of_results_is_kept_apart():
    first = measured(
        (QuantumCircuit.measure, 0, 0), (QuantumCircuit.measure, 3, 1), clbits=3
    )
    second = measured(
        (QuantumCircuit.measure, 3, 2), (QuantumCircuit.measure, 0, 1), clbits=3
    )
    assert form(first).text == form(second).text
    assert form(first).outputs == ((0, 0), (3, 0), None)
    assert form(second).outputs == (None, (0, 0), (3, 0))
    twice = measured(
        (QuantumCircuit.measure, 0, 1),
        (QuantumCircuit.x, 0),
        (QuantumCircuit.measure, 0, 0),
        clbits=2,
    )
    assert form(twice).outputs == ((0, 1), (0, 0))


def test_free_diagonal_gates_before_the_final_measurement():
    plain = form(measured(SX, MEASURE), FREE)
    rz, s = (QuantumCircuit.rz, 0.5, 0), (QuantumCircuit.s, 0)
    assert form(measured(SX, rz, MEASURE), FREE) == plain
    assert form(
        measured(SX, rz, rz, MEASURE, (QuantumCircuit.barrier, 0)), FREE
    ).hash == (form(measured(SX, MEASURE, (QuantumCircuit.barrier, 0)), FREE).hash)
    for kept in (
        [rz, SX, MEASURE],  # changes the result
        [SX, s, MEASURE],  # takes time, or may: the target does not have it
        [SX, rz, (QuantumCircuit.barrier, 0), MEASURE],  # not directly before
        [SX, rz, (QuantumCircuit.delay, 100, 0), MEASURE],
        [SX, rz, MEASURE, SX],  # changes the phase of the last pulse
        [SX, rz],
        [SX, (QuantumCircuit.rz, 0.5, 1), MEASURE],
    ):
        circuit = measured(*kept)
        assert form(circuit, FREE) == form(circuit) != plain
    # Nothing is dropped without a target that says that the gate is free.
    assert form(measured(SX, rz, MEASURE)) != form(measured(SX, MEASURE))


def test_angles_are_read_whatever_their_type():
    theta = Parameter("theta")
    symbolic = QuantumCircuit(1)
    symbolic.rz(2 * theta, 0)
    assert physical_form(symbolic) is None
    texts = {form(symbolic.assign_parameters({theta: 1})).text}
    for angle in (2, 2.0, np.float64(2), np.int64(2)):
        circuit = QuantumCircuit(1)
        circuit.rz(angle, 0)
        texts.add(form(circuit).text)
    assert len(texts) == 1


def unsupported() -> dict[str, QuantumCircuit]:
    circuits = {name: QuantumCircuit(2, 2) for name in range(9)}
    circuits[0].append(
        Gate("rz", 1, [0.5]), [0]
    )  # only has the name of a standard gate
    circuits[1].append(CXGate(ctrl_state=0), [0, 1])
    circuits[2].append(UnitaryGate(np.eye(2)), [0])
    circuits[3].measure([0, 1], [0, 0])
    circuits[4].measure(0, 0)
    with circuits[4].if_test((circuits[4].clbits[0], 1)):
        circuits[4].x(1)
    circuits[5].append(Gate("opaque", 2, []), [0, 1])
    circuits[6].rz(math.inf, 0)
    circuits[7].rz(1e-300, 0)
    circuits[8].delay(circuits[8].add_stretch("s"), 0)
    return {str(name): circuit for name, circuit in circuits.items()}


@pytest.mark.parametrize("name", sorted(unsupported()))
def test_other_circuits_have_no_form(name):
    assert physical_form(unsupported()[name]) is None


def test_every_supported_gate_exists_and_is_read_back():
    for name, (qubits, angles) in GATES.items():
        gate = STANDARD[name]
        assert (gate.num_qubits, len(gate.params)) == (qubits, angles)
        circuit = QuantumCircuit(4)
        values = [0.1 * (i + 1) for i in range(angles)]
        circuit.append(gate.base_class(*values), range(qubits))
        steps = parse_form(form(circuit).text)
        assert steps is not None and len(steps) == 1
        assert (steps[0].name, steps[0].values) == (name, tuple(values))


@pytest.mark.parametrize("seed", range(20))
def test_reading_a_form_back(seed):
    rng = random.Random(seed)
    text = form(random_circuit(rng, 5, 30)).text
    steps = parse_form(text)
    assert steps is not None
    lines = text.splitlines()
    assert [step.text for step in steps] == lines[2:]
    # Damaged texts are refused, or still well formed. They never raise.
    for _ in range(100):
        i = rng.randrange(len(text))
        parse_form(text[:i] + rng.choice("0 9|\nxz-") + text[i + rng.randint(0, 2) :])


@pytest.mark.parametrize(
    "body",
    [
        "x 5\n",
        "x 0 1\n",
        "cz 1 1\n",
        "cz 1\n",
        "x 0",
        "\n",
        "rz 0\n",
        "rz 0 | 1.5\n",
        "rz 0 | 0x1.0p+9999\n",
        "rz 0 | nan\n",
        "rz 0 | dt 0x1.0p+0\n",
        "delay 0 | 0x1.0p+0\n",
        "delay 0 | eons 0x1.0p+0\n",
        "x -1\n",
        "x  1\n",
        "drop_table 1\n",
        "x 1 \n",
        "x ٣\n",
    ],
)
def test_invalid_forms_are_refused(body):
    assert parse_form("osr-physical-v1\nqubits 5\nx 0\n") is not None
    assert parse_form("osr-physical-v1\nqubits 5\n" + body) is None


def test_invalid_headers_are_refused():
    for text in ("", "osr-physical-v1", "osr-physical-v2\nqubits 5\n"):
        assert parse_form(text) is None
    for size in ("qubits 0", "qubits 100000", "qubits", "bits 5"):
        assert parse_form(f"osr-physical-v1\n{size}\n") is None


def test_transpiled_circuits_have_a_form():
    backend = FakeManilaV2()
    circuit = efficient_su2(5, reps=2, entanglement="full")
    circuit.measure_all()
    circuit = circuit.assign_parameters(
        [0.1 * i for i in range(circuit.num_parameters)]
    )
    first, again, other = (
        transpile(circuit, backend, seed_transpiler=1, initial_layout=layout)
        for layout in ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [4, 3, 2, 1, 0])
    )
    assert form(first, FREE) == form(again, FREE)
    assert form(first, FREE).hash != form(other, FREE).hash


def test_bits_outside_registers():
    loose = QuantumCircuit([Qubit(), Qubit()], [Clbit()])
    loose.x(1)
    loose.measure(1, 0)
    named = QuantumCircuit(2, 1)
    named.x(1)
    named.measure(1, 0)
    assert form(loose) == form(named)
    assert re.fullmatch("[0-9a-f]{64}", form(loose).hash)
