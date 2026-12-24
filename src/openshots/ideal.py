"""Whether two circuits have the same results on a perfect machine.

Both circuits are simulated exactly from |0...0>, and the distributions of their
classical bits are compared. This says nothing about noise: on hardware, two such
circuits can give very different results.
"""

import hashlib
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit

from openshots.circuits import STANDARD, PhysicalForm, Step, parse_form, physical_form
from openshots.runs import Outputs

TOLERANCE = 1e-9
"""Largest total variation distance between two distributions that match.

No test on N shots can tell such distributions apart with an advantage over chance of
more than N * TOLERANCE, which is 1% for the largest run (10^7 shots). Rounding errors
of the simulation and of the angles written by a compiler are far smaller."""
MAX_WIRES = 20
"""Largest number of qubits simulated, once those that cannot matter are removed. A
qubit that is used again after a measurement or a reset counts once more."""
MAX_STEPS = 20_000
"""Largest number of instructions, before any is removed."""
STEP_WORK = 1 << 10
"""Cost of reading one instruction, in the unit of the limits below."""
MAX_WORK = 1 << 29
"""Limit for one circuit: number of merged gates, times 2^qubits. About 5 seconds."""
MAX_TOTAL_WORK = 1 << 31
"""Limit for all the circuits compared with one. About 20 seconds."""
MAX_CIRCUITS = 200
"""Number of different circuits compared with one."""

DIAGONAL = frozenset(
    {"rz", "p", "u1", "z", "s", "sdg", "t", "tdg"}
    | {"cz", "cs", "csdg", "cp", "cu1", "crz", "rzz", "ccz"}
)
TIMING = frozenset({"barrier", "delay", "id"})
"""Instructions that a perfect machine does not notice."""

type Tensor = NDArray[np.complex128]
type Key = tuple[str, Outputs]


class Verdict(StrEnum):
    MATCH = "match"
    NO_MATCH = "no match"
    UNDECIDED = "undecided"
    """The circuit is too large, or its form is not known. This is not a match."""
    UNCHECKED = "unchecked"
    """The limit of work was reached before. This is not a match either."""


@dataclass(frozen=True)
class Block:
    """Gates merged into one matrix. The first wire is the highest bit of its indices."""

    wires: tuple[int, ...]
    matrix: Tensor


@dataclass(frozen=True)
class Network:
    """What is left to simulate: a wire is a qubit between two resets."""

    size: int
    blocks: Sequence[Block]
    outputs: dict[int, int]
    """Wire that holds each classical bit. The bits that are always 0 are left out."""

    @property
    def work(self) -> int:
        return sum(1 << self.size + max(0, len(b.wires) - 2) for b in self.blocks)


@dataclass(frozen=True, eq=False)
class Distribution:
    """Probability of each value of the classical bits. All other bits are 0."""

    bits: tuple[int, ...]
    """Classical bits, in increasing order. Each one is an axis of `probabilities`."""
    probabilities: NDArray[np.float64]


@lru_cache(maxsize=1024)
def _matrix(name: str, values: tuple[float, ...]) -> Tensor:
    """Matrix of a gate, with its first qubit as the highest bit of the indices."""
    matrix = np.asarray(STANDARD[name].base_class(*values).to_matrix(), complex)
    count = len(matrix).bit_length() - 1
    axes = [*reversed(range(count)), *reversed(range(count, 2 * count))]
    return matrix.reshape((2,) * (2 * count)).transpose(axes).reshape(matrix.shape)


def _apply(tensor: Tensor, matrix: Tensor, wires: Sequence[int]) -> Tensor:
    """Apply a gate to a tensor that has one axis per wire, then any others."""
    front = range(len(wires))
    moved = np.moveaxis(tensor, wires, front)
    result = matrix @ moved.reshape(len(matrix), -1)
    return np.moveaxis(result.reshape(moved.shape), front, wires)


def _wire_steps(
    steps: Sequence[Step], outputs: Outputs
) -> tuple[list[Step], dict[int, int]]:
    """Replace measurements and resets by gates on additional wires."""
    steps = [step for step in steps if step.name not in TIMING]
    following: list[str] = []
    upcoming: dict[int, str] = {}
    for step in reversed(steps):
        following.append(upcoming.get(step.qubits[0], "reset"))
        upcoming.update(dict.fromkeys(step.qubits, step.name))
    following.reverse()
    wires: dict[int, int] = {}
    measured: dict[tuple[int, int], int] = {}
    ranks: dict[int, int] = {}
    gates = []
    created = 0
    for step, after in zip(steps, following, strict=True):
        for qubit in step.qubits:
            if qubit not in wires or step.name == "reset":
                wires[qubit] = created
                created += 1
        qubit = step.qubits[0]
        if step.name == "measure":
            rank = ranks.get(qubit, 0)
            ranks[qubit] = rank + 1
            measured[qubit, rank] = wires[qubit]
            if after != "reset":
                # The qubit is used again: its value is copied to a wire of its own.
                gates.append(Step("cx", (wires[qubit], created)))
                measured[qubit, rank] = created
                created += 1
        elif step.name != "reset":
            places = tuple(wires[qubit] for qubit in step.qubits)
            gates.append(Step(step.name, places, step.values))
    places = enumerate(outputs)
    return gates, {bit: measured[output] for bit, output in places if output}


def _useful(gates: Sequence[Step], outputs: Iterable[int]) -> list[Step]:
    """Drop the gates that cannot change the distribution of the output wires.

    From the end, a gate is useless if no later gate or output uses its wires. If it is
    diagonal, it is also useless when its wires are only measured after it: it changes
    phases, not probabilities.
    """
    measured = set(outputs)
    used: set[int] = set()
    kept = []
    for gate in reversed(gates):
        wires = set(gate.qubits)
        if not wires & used and (gate.name in DIAGONAL or not wires & measured):
            continue
        used |= wires
        kept.append(gate)
    kept.reverse()
    return kept


def _merge(gates: Iterable[Step]) -> list[Block]:
    """Multiply successive gates that act on the same one or two wires."""
    blocks: dict[int, Block] = {}
    last: dict[int, int] = {}
    for i, gate in enumerate(gates):
        matrix = _matrix(gate.name, gate.values)
        previous = {last[wire] for wire in gate.qubits if wire in last}
        target = blocks[min(previous)] if len(previous) == 1 else None
        if target is None or not set(gate.qubits) <= set(target.wires):
            # Start a block, with the single-wire blocks that come just before it.
            identity = np.eye(len(matrix), dtype=complex)
            target = Block(gate.qubits, identity)
            for j in previous:
                if len(blocks[j].wires) == 1:
                    target = _extend(target, blocks.pop(j))
            for wire in gate.qubits:
                last[wire] = i
            place = i
        else:
            place = min(previous)
        blocks[place] = _extend(target, Block(gate.qubits, matrix))
    return list(blocks.values())


def _extend(block: Block, gate: Block) -> Block:
    """Apply a gate after a block that contains its wires."""
    size = len(block.matrix)
    tensor = block.matrix.reshape((2,) * len(block.wires) + (size,))
    places = [block.wires.index(wire) for wire in gate.wires]
    result = _apply(tensor, gate.matrix, places)
    return Block(block.wires, result.reshape(size, size))


def _length(form: PhysicalForm) -> int:
    return form.text.count("\n")


def network(form: PhysicalForm) -> Network | None:
    """Prepare the simulation of a circuit, or return None if it is too large."""
    if _length(form) > MAX_STEPS:
        return None
    steps = parse_form(form.text)
    if steps is None:
        return None
    gates, outputs = _wire_steps(steps, form.outputs)
    gates = _useful(gates, outputs.values())
    active = sorted({wire for gate in gates for wire in gate.qubits})
    if len(active) > MAX_WIRES:
        return None
    place = {wire: i for i, wire in enumerate(active)}
    blocks = _merge(
        Step(gate.name, tuple(place[wire] for wire in gate.qubits), gate.values)
        for gate in gates
    )
    kept = {bit: place[wire] for bit, wire in outputs.items() if wire in place}
    result = Network(len(active), blocks, kept)
    return result if result.work <= MAX_WORK else None


def simulate(prepared: Network) -> Distribution:
    """Exact distribution of the classical bits."""
    state = np.zeros((2,) * prepared.size, dtype=complex)
    state[(0,) * prepared.size] = 1
    for block in prepared.blocks:
        state = _apply(state, block.matrix, block.wires)
    bits = tuple(sorted(prepared.outputs))
    wires = [prepared.outputs[bit] for bit in bits]
    weights = np.moveaxis(np.abs(state) ** 2, wires, range(len(wires)))
    return Distribution(bits, weights.sum(axis=tuple(range(len(wires), prepared.size))))


def distance(a: Distribution, b: Distribution) -> float:
    """Total variation distance: largest difference of probability of any event."""
    common = set(a.bits) & set(b.bits)
    inside_a, inside_b = (
        # A bit that is missing from the other distribution is 0 there.
        each.probabilities[tuple(slice(None) if b in common else 0 for b in each.bits)]
        for each in (a, b)
    )
    outside = a.probabilities.sum() - inside_a.sum()
    outside += b.probabilities.sum() - inside_b.sum()
    return float(np.abs(inside_a - inside_b).sum() + outside) / 2


@lru_cache(maxsize=256)
def _word(bit: int) -> np.uint64:
    """Fixed pseudo-random number for a classical bit."""
    digest = hashlib.sha256(f"openshots bit {bit}".encode()).digest()
    return np.frombuffer(digest[:8], "<u8")[0]


def signature(distribution: Distribution) -> tuple[float, float]:
    """Averages of two fixed pseudo-random functions of the outcome, from -1 to 1.

    They differ by at most twice the distance between two distributions. This rules out
    most circuits without keeping their distributions, which can take megabytes.
    """
    # Bits that are always 0 add nothing, so it does not matter if they are listed.
    mixed = np.zeros((), np.uint64)
    for bit in distribution.bits:
        mixed = np.stack([mixed, mixed + _word(bit)], axis=-1)
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        mixed = (mixed ^ (mixed >> np.uint64(shift))) * np.uint64(factor)
    high, low = mixed >> np.uint64(32), mixed & np.uint64(0xFFFFFFFF)
    weights = distribution.probabilities
    first, second = (float((weights * (v / 2**31 - 1)).sum()) for v in (high, low))
    return first, second


def ideal_form(circuit: QuantumCircuit) -> PhysicalForm | None:
    """Physical form of a circuit after expanding its custom gates, if it has one."""
    for _ in range(10):
        form = physical_form(circuit)
        if form is not None:
            return form
        names = {
            i.operation.name for i in circuit.data if i.operation.name not in STANDARD
        }
        expanded = circuit.decompose(gates_to_decompose=sorted(names))
        if expanded == circuit:
            return None
        circuit = expanded
    return None


@dataclass(frozen=True)
class Profile:
    """What is remembered of a circuit that was simulated."""

    work: int
    signature: tuple[float, float]


@dataclass
class Memory:
    """Results of earlier simulations. They never change the verdicts."""

    profiles: dict[Key, Profile | None] = field(default_factory=dict)
    matches: dict[tuple[Key, Key], bool] = field(default_factory=dict)


@dataclass
class Comparison:
    """Compare circuits with a given one, in the order in which they are submitted.

    The limits count operations instead of time, so that the verdicts only depend on
    the circuits submitted until then.
    """

    target: PhysicalForm | None
    memory: Memory = field(default_factory=Memory)
    remaining: int = MAX_TOTAL_WORK
    verdicts: dict[Hashable, Verdict] = field(default_factory=dict)
    """Result for each circuit submitted to `check`."""

    @property
    def full(self) -> bool:
        """Whether nothing else will be compared."""
        checked = sum(v != Verdict.UNCHECKED for v in self.verdicts.values())
        return self.remaining <= 0 or checked >= MAX_CIRCUITS

    def check(self, key: Hashable, load: Callable[[], PhysicalForm | None]) -> Verdict:
        """Compare a circuit, unless it was already submitted with this key."""
        if key not in self.verdicts:
            full = self.full
            self.verdicts[key] = Verdict.UNCHECKED if full else self.verdict(load())
        return self.verdicts[key]

    def verdict(self, form: PhysicalForm | None) -> Verdict:
        if form is None or self.target is None:
            return Verdict.UNDECIDED
        if form == self.target:
            return Verdict.MATCH
        if self.remaining <= 0:
            return Verdict.UNCHECKED
        # Circuits that turn out to be too large also have a cost.
        self.remaining -= STEP_WORK * min(_length(form), MAX_STEPS)
        expected = self._profile(self.target)
        found = expected and self._profile(form)
        if expected is None or found is None:
            return Verdict.UNDECIDED
        self.remaining -= found.work
        pairs = zip(expected.signature, found.signature, strict=True)
        if any(abs(a - b) > 2 * TOLERANCE + 1e-12 for a, b in pairs):
            return Verdict.NO_MATCH
        key = _key(self.target), _key(form)
        if key not in self.memory.matches:
            a, b = network(self.target), network(form)
            self.memory.matches[key] = (
                a is not None
                and b is not None
                and distance(simulate(a), simulate(b)) <= TOLERANCE
            )
        return Verdict.MATCH if self.memory.matches[key] else Verdict.NO_MATCH

    def _profile(self, form: PhysicalForm) -> Profile | None:
        key = _key(form)
        if key not in self.memory.profiles:
            prepared = network(form)
            self.memory.profiles[key] = prepared and Profile(
                prepared.work, signature(simulate(prepared))
            )
        return self.memory.profiles[key]


def _key(form: PhysicalForm) -> Key:
    return form.hash, form.outputs


@dataclass
class SearchReport:
    """What a search with `match="ideal"` found, in numbers of stored circuits."""

    matched: int = 0
    rejected: int = 0
    undecided: int = 0
    """Too large to be simulated, or stored without what is needed to compare them."""
    unchecked: int = 0
    """Found after the limits on the number of circuits and of operations."""
    truncated: bool = False
    """Whether older results exist that were not looked at."""
    finished: bool = False
    """False if the results were not read until the end."""

    @property
    def complete(self) -> bool:
        """Whether every result that matches was found."""
        missing = self.undecided or self.unchecked or self.truncated
        return self.finished and not missing
