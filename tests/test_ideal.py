import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, UnitaryGate, efficient_su2
from qiskit.quantum_info import Statevector, random_unitary
from qiskit_ibm_runtime.fake_provider import FakeManilaV2, FakeSherbrooke

from openshots.circuits import PhysicalForm, physical_form
from openshots.ideal import (
    MAX_STEPS,
    MAX_WIRES,
    STEP_WORK,
    TOLERANCE,
    Comparison,
    Distribution,
    Memory,
    Verdict,
    distance,
    ideal_form,
    network,
    signature,
    simulate,
)
from openshots.samplers import free_gates
from tests.test_circuits import mutate, random_circuit, shuffle


def brute_force(circuit: QuantumCircuit) -> dict[int, float]:
    """Distribution of the classical bits, written with Qiskit only.

    Follows every outcome of every measurement and reset, as separate states.
    """
    branches = [(Statevector.from_label("0" * circuit.num_qubits), 0)]
    for instruction in circuit.data:
        name = instruction.operation.name
        qubits = [circuit.find_bit(bit).index for bit in instruction.qubits]
        if name in ("barrier", "delay"):
            continue
        if name not in ("measure", "reset"):
            branches = [
                (state.evolve(instruction.operation, qubits), bits)
                for state, bits in branches
            ]
            continue
        split = []
        for state, bits in branches:
            for outcome in (0, 1):
                kept = np.array(state.data)
                kept[np.arange(len(kept)) >> qubits[0] & 1 != outcome] = 0
                after = Statevector(kept)
                if name == "reset" and outcome:
                    flip = QuantumCircuit(1)
                    flip.x(0)
                    after = after.evolve(flip, qubits)
                if name == "measure":
                    clbit = circuit.find_bit(instruction.clbits[0]).index
                    split.append((after, bits & ~(1 << clbit) | outcome << clbit))
                else:
                    split.append((after, bits))
        branches = [(s, b) for s, b in split if np.vdot(s.data, s.data).real > 1e-30]
    result: dict[int, float] = {}
    for state, bits in branches:
        weight = np.vdot(state.data, state.data).real
        result[bits] = result.get(bits, 0) + float(weight)
    return result


def brute_distance(a: QuantumCircuit, b: QuantumCircuit) -> float:
    p, q = brute_force(a), brute_force(b)
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in p.keys() | q.keys()) / 2


def as_dict(distribution: Distribution) -> dict[int, float]:
    return {
        sum(
            1 << bit
            for bit, value in zip(distribution.bits, index, strict=True)
            if value
        ): p
        for index, p in np.ndenumerate(distribution.probabilities)
    }


def of(circuit: QuantumCircuit) -> Distribution:
    form = ideal_form(circuit)
    assert form is not None
    prepared = network(form)
    assert prepared is not None
    return simulate(prepared)


def compare(a: QuantumCircuit, b: QuantumCircuit) -> Verdict:
    return Comparison(ideal_form(a)).verdict(ideal_form(b))


def generic_circuit(rng: random.Random, size: int) -> QuantumCircuit:
    """Random instructions between rotations, so that most of them have an effect."""
    middle = random_circuit(rng, 3, size)
    circuit = QuantumCircuit(3, size + 3)
    for i in range(3):
        circuit.ry(rng.uniform(0.5, 2.5), i)
    circuit.compose(middle, clbits=range(size), inplace=True)
    for i in range(3):
        circuit.ry(rng.uniform(0.5, 2.5), i)
    circuit.measure(range(3), range(size, size + 3))
    return circuit


@pytest.mark.parametrize("seed", range(80))
def test_distributions_with_measurements_and_resets_in_the_middle(seed):
    rng = random.Random(seed)
    circuit = generic_circuit(rng, rng.randint(3, 12))
    expected, found = brute_force(circuit), as_dict(of(circuit))
    for state in expected.keys() | found.keys():
        assert math.isclose(expected.get(state, 0), found.get(state, 0), abs_tol=1e-12)


def layered(rng: random.Random, qubits: int, layers: int) -> QuantumCircuit:
    circuit = QuantumCircuit(qubits, qubits)
    circuit.h(range(qubits))
    for _ in range(layers):
        for i in range(qubits - 1):
            circuit.rzz(rng.uniform(-3, 3), i, i + 1)
        for i in range(qubits):
            circuit.rx(rng.uniform(-3, 3), i)
    circuit.measure(range(qubits), range(qubits))
    return circuit


@pytest.mark.parametrize("level", range(4))
def test_compiled_circuits_match_and_near_misses_do_not(level):
    rng = random.Random(level)
    backend = FakeManilaV2()
    circuit = layered(rng, 5, 2)
    other = circuit.copy()
    changed = other.data[7].operation.to_mutable()
    changed.params = [changed.params[0] + 1e-3]
    other.data[7] = other.data[7].replace(operation=changed)
    assert brute_distance(circuit, other) > 1e-6
    memory = Memory()
    comparison = Comparison(ideal_form(circuit), memory)
    hashes = set()
    for seed in range(4):
        layout = rng.sample(range(5), 5)
        compiled, near_miss = (
            transpile(
                each,
                backend,
                seed_transpiler=seed,
                optimization_level=level,
                initial_layout=layout,
            )
            for each in (circuit, other)
        )
        form = physical_form(compiled, free_gates(backend))
        assert form is not None
        hashes.add(form.hash)
        assert comparison.verdict(form) == Verdict.MATCH
        assert comparison.verdict(ideal_form(near_miss)) == Verdict.NO_MATCH
        assert brute_distance(circuit, compiled) < 1e-12
    assert len(hashes) > 1


def test_verdicts_agree_with_brute_force_after_random_changes():
    outcomes = dict.fromkeys(Verdict, 0)
    for seed in range(300):
        rng = random.Random(seed)
        circuit = generic_circuit(rng, rng.randint(2, 8))
        other = mutate(shuffle(circuit, rng), rng)
        same = brute_distance(circuit, other) <= TOLERANCE
        verdict = compare(circuit, other)
        assert verdict == (Verdict.MATCH if same else Verdict.NO_MATCH)
        outcomes[verdict] += 1
    # Changes such as a barrier or an added delay keep the distribution.
    assert outcomes[Verdict.MATCH] > 60 and outcomes[Verdict.NO_MATCH] > 60


def test_different_unitaries_with_the_same_distribution_match():
    circuit = layered(random.Random(1), 4, 1)
    phases = circuit.copy_empty_like()
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            phases.rz(0.7, instruction.qubits[0])
        phases.append(instruction)
    assert compare(circuit, phases) == Verdict.MATCH
    assert brute_distance(circuit, phases) < 1e-12
    entangled = circuit.remove_final_measurements(inplace=False)
    assert entangled is not None
    entangled.cz(0, 3)
    entangled.measure_all(add_bits=True)
    direct = circuit.remove_final_measurements(inplace=False)
    assert direct is not None
    direct.measure_all()
    assert compare(direct, entangled) == Verdict.MATCH


def test_folded_circuit_matches_here_but_not_at_physical():
    circuit = efficient_su2(4, reps=1)
    circuit = circuit.assign_parameters(
        [0.2 * i for i in range(circuit.num_parameters)]
    )
    folded = circuit.copy()
    folded.compose(circuit.inverse(), inplace=True)
    folded.compose(circuit, inplace=True)
    circuit.measure_all()
    folded.measure_all()
    assert compare(circuit, folded) == Verdict.MATCH
    first, second = ideal_form(circuit), ideal_form(folded)
    assert first is not None and second is not None
    assert first.hash != second.hash


def test_tolerance_is_on_the_distance():
    def rotated(angle: float) -> QuantumCircuit:
        circuit = QuantumCircuit(1, 1)
        circuit.rx(angle, 0)
        circuit.measure(0, 0)
        return circuit

    # The probability of 1 is sin(angle / 2)^2.
    just_below = 2 * math.asin(math.sqrt(0.9 * TOLERANCE))
    just_above = 2 * math.asin(math.sqrt(1.1 * TOLERANCE))
    assert compare(rotated(0), rotated(just_below)) == Verdict.MATCH
    assert compare(rotated(0), rotated(just_above)) == Verdict.NO_MATCH


def test_place_of_the_results_matters():
    circuit = QuantumCircuit(2, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    moved = QuantumCircuit(2, 3)
    moved.x(1)
    moved.measure([1, 0], [0, 2])  # an idle qubit gives 0, like a bit that is not set
    assert compare(circuit, moved) == Verdict.MATCH
    swapped = QuantumCircuit(2, 3)
    swapped.x(0)
    swapped.measure([0, 1], [2, 0])
    assert compare(circuit, swapped) == Verdict.NO_MATCH


def test_idle_and_unmeasured_qubits_do_not_count():
    small = layered(random.Random(2), 3, 1)
    large = QuantumCircuit(127, 127)
    large.compose(small, qubits=[9, 70, 100], clbits=[0, 1, 2], inplace=True)
    for i in range(3, 100):
        large.h(i) if i not in (9, 70) else large.barrier(i)
    large.measure(range(120, 127), range(120, 127))
    wide = QuantumCircuit(3, 127)
    wide.compose(small, clbits=[0, 1, 2], inplace=True)
    assert compare(wide, large) == Verdict.MATCH


def test_custom_gates_of_the_circuit_are_expanded():
    circuit = QuantumCircuit(3, 3)
    circuit.append(UnitaryGate(random_unitary(4, seed=1)), [0, 2])
    circuit.append(CXGate(ctrl_state=0), [0, 1])
    circuit.append(efficient_su2(2).assign_parameters([0.1] * 16).to_gate(), [1, 2])
    circuit.measure(range(3), range(3))
    expected, found = brute_force(circuit), as_dict(of(circuit))
    assert all(abs(expected.get(k, 0) - p) < 1e-10 for k, p in found.items())


def ghz(qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(qubits, qubits)
    circuit.h(0)
    for i in range(qubits - 1):
        circuit.cx(i, i + 1)
    circuit.measure(range(qubits), range(qubits))
    return circuit


def test_undecided_is_never_a_match():
    large = ghz(MAX_WIRES + 1)
    also_large = large.copy()
    also_large.barrier()
    assert compare(large, also_large) == Verdict.UNDECIDED
    assert compare(ghz(3), large) == compare(large, ghz(3)) == Verdict.UNDECIDED
    # The same instructions always give the same results, whatever their number.
    assert compare(large, large.copy()) == Verdict.MATCH

    opaque = QuantumCircuit(1, 1)
    opaque.append(Gate("opaque", 1, []), [0])
    opaque.measure(0, 0)
    assert ideal_form(opaque) is None
    assert compare(opaque, opaque) == Verdict.UNDECIDED

    dynamic = ghz(2)
    with dynamic.if_test((dynamic.clbits[0], 1)):
        dynamic.x(1)
    assert compare(ghz(2), dynamic) == Verdict.UNDECIDED

    for text in (
        "not a form",
        "osr-physical-v1\nqubits 1\n" + "x 0\n" * (MAX_STEPS + 1),
    ):
        hostile = PhysicalForm(text, ((0, 0),))
        assert Comparison(ideal_form(ghz(2))).verdict(hostile) == Verdict.UNDECIDED


def test_work_is_limited_in_a_reproducible_way():
    circuits = [layered(random.Random(i), 6, 1) for i in range(6)]
    forms = [ideal_form(circuit) for circuit in circuits]
    sizes = [prepared.work for f in forms if f and (prepared := network(f))]
    assert forms[0] is not None
    reading = STEP_WORK * forms[0].text.count("\n")
    memory = Memory()
    for _ in range(2):
        # The second time, everything is remembered. The verdicts are the same.
        limited = Comparison(forms[5], memory, remaining=sizes[0] + reading + 1)
        assert [limited.verdict(form) for form in forms] == [
            Verdict.NO_MATCH,
            Verdict.NO_MATCH,
            Verdict.UNCHECKED,
            Verdict.UNCHECKED,
            Verdict.UNCHECKED,
            Verdict.MATCH,  # identical, which needs no work
        ]


def test_signatures_are_bounded_by_the_distance():
    rng = random.Random(4)
    for _ in range(100):
        circuit = random_circuit(rng, 4, 12)
        a, b = of(circuit), of(mutate(circuit, rng))
        for x, y in zip(signature(a), signature(b), strict=True):
            assert abs(x - y) <= 2 * distance(a, b) + 1e-12


def test_compiled_for_a_large_device():
    backend = FakeSherbrooke()
    circuit = layered(random.Random(5), 8, 1)
    first, second = (
        physical_form(
            transpile(circuit, backend, seed_transpiler=1, initial_layout=layout),
            free_gates(backend),
        )
        for layout in (list(range(8)), list(range(20, 28)))
    )
    assert first is not None and second is not None and first.hash != second.hash
    assert Comparison(first).verdict(second) == Verdict.MATCH
