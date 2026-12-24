"""What a circuit asks the hardware to do, whatever the way it is written.

The physical form of a circuit is a text that two circuits share only if they differ by
rewrites that do not change what the hardware does. Its format is defined here, and does
not depend on a Qiskit exporter.
"""

import hashlib
import heapq
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import (
    Barrier,
    Delay,
    Instruction,
    Operation,
    ParameterExpression,
)
from qiskit.circuit.library import get_standard_gate_name_mapping

from openshots.runs import Outputs

PHYSICAL_SCHEME = "osr-physical-v1"

# Name: (number of qubits, number of angles). Changing this table changes which circuits
# have a physical form, but not the forms of the others.
GATES = {
    **dict.fromkeys(("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg"), (1, 0)),
    **dict.fromkeys(("sx", "sxdg"), (1, 0)),
    **dict.fromkeys(("rx", "ry", "rz", "p", "u1"), (1, 1)),
    **dict.fromkeys(("r", "u2"), (1, 2)),
    **dict.fromkeys(("u", "u3"), (1, 3)),
    **dict.fromkeys(("cx", "cy", "cz", "ch", "cs", "csdg", "csx"), (2, 0)),
    **dict.fromkeys(("dcx", "ecr", "swap", "iswap"), (2, 0)),
    **dict.fromkeys(("cp", "crx", "cry", "crz", "cu1"), (2, 1)),
    **dict.fromkeys(("rxx", "ryy", "rzz", "rzx"), (2, 1)),
    **dict.fromkeys(("xx_minus_yy", "xx_plus_yy"), (2, 2)),
    "cu3": (2, 3),
    "cu": (2, 4),
    **dict.fromkeys(("ccx", "ccz", "cswap", "rccx"), (3, 0)),
    **dict.fromkeys(("c3sx", "rcccx"), (4, 0)),
}
DIAGONAL_GATES = frozenset({"rz", "p", "u1", "z", "s", "sdg", "t", "tdg"})
"""Single-qubit gates that cannot change the outcome of a measurement after them."""

STANDARD = get_standard_gate_name_mapping()
FLOAT = r"-?0x[01]\.[0-9a-f]{1,13}p[+-][0-9]{1,3}"
UNITS = "dt|s|ms|us|ns|ps"
LINE = re.compile(
    rf"([a-z0-9_]+)((?: [0-9]{{1,5}})+)(?: \|(?: ({UNITS}))?((?: {FLOAT})+))?"
)
MAX_TEXT = 16 * 1024 * 1024


@dataclass(frozen=True)
class Step:
    """One instruction. Barriers list their qubits by increasing index."""

    name: str
    qubits: tuple[int, ...]
    values: tuple[float, ...] = ()
    """Angles in radians, or the duration of a delay."""
    unit: str = ""

    @property
    def action(self) -> str:
        return " ".join([self.name, *map(str, self.qubits)])

    @property
    def text(self) -> str:
        if not self.values:
            return self.action
        unit = [self.unit] if self.unit else []
        return " ".join([self.action, "|", *unit, *(v.hex() for v in self.values)])


@dataclass(frozen=True)
class PhysicalForm:
    """Canonical text of a circuit, and where its classical bits come from.

    The text lists instructions one per line, after the scheme and the number of qubits.
    An instruction is its name, its qubits as indices in the circuit, then its angles in
    radians as exact hexadecimal numbers. The order is the first one in lexicographic
    order, by name and qubits, among those that keep the sequence of instructions of
    every qubit.
    """

    text: str
    outputs: Outputs

    @cached_property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def _real(value: Any) -> float | None:
    """An angle as a float. Negative zero becomes zero."""
    if isinstance(value, ParameterExpression):
        if value.parameters:
            return None
        value = value.numeric()
    if isinstance(value, complex) or not math.isfinite(value):
        return None
    # Keeps exponents to three digits, which `parse_form` reads without overflow.
    if value and not 1e-270 < abs(value) < 1e270:
        return None
    return float(value) + 0.0


def _step(operation: Operation, qubits: tuple[int, ...]) -> Step | None:
    """An instruction that this module knows how to compare, or None."""
    name = operation.name
    if isinstance(operation, Barrier):
        return Step("barrier", tuple(sorted(qubits)))
    if name not in GATES and name not in ("measure", "reset", "delay"):
        return None
    # A custom instruction can have the name of a standard one.
    if (
        not isinstance(operation, Instruction)
        or operation.base_class is not STANDARD[name].base_class
    ):
        return None
    if isinstance(operation, Delay):
        if type(operation.duration) not in (int, float):
            return None
        duration = _real(operation.duration)
        if duration is None or duration != operation.duration:
            return None
        return Step("delay", qubits, (duration,), operation.unit)
    values = tuple(_real(value) for value in operation.params)
    angles = tuple(value for value in values if value is not None)
    if len(angles) != len(values):
        return None
    return Step(name, qubits, angles)


def _never_free(name: str, qubit: int) -> bool:
    return False


def physical_form(
    circuit: QuantumCircuit, is_free: Callable[[str, int], bool] = _never_free
) -> PhysicalForm | None:
    """Physical form of a circuit, or None if it cannot be established.

    Dropped: names, labels, metadata, the global phase, the order of the instructions
    that share no qubit, the place of each result in the classical registers, and the
    diagonal gates directly before the final measurement of a qubit if `is_free` says
    that they take no time there.

    Kept: everything else, including barriers, delays and the direction of symmetric
    gates. Circuits with other instructions than `GATES`, measurements, resets, delays
    and barriers have no physical form, nor do those with control flow, or with a
    classical bit that is set twice.
    """
    if circuit.num_parameters or circuit.num_identifiers:
        return None
    qubit_index = {qubit: i for i, qubit in enumerate(circuit.qubits)}
    clbit_index = {clbit: i for i, clbit in enumerate(circuit.clbits)}
    steps: list[Step] = []
    wires: list[list[int]] = [[] for _ in circuit.qubits]
    outputs: list[tuple[int, int] | None] = [None] * circuit.num_clbits
    measured = [0] * circuit.num_qubits
    for instruction in circuit.data:
        if instruction.operation.name == "global_phase" or not instruction.qubits:
            continue
        qubits = tuple(qubit_index[qubit] for qubit in instruction.qubits)
        step = _step(instruction.operation, qubits)
        if step is None:
            return None
        if step.name == "measure":
            clbit = clbit_index[instruction.clbits[0]]
            if outputs[clbit] is not None:
                return None
            outputs[clbit] = (qubits[0], measured[qubits[0]])
            measured[qubits[0]] += 1
        for qubit in qubits:
            wires[qubit].append(len(steps))
        steps.append(step)
    dropped: set[int] = set()
    for qubit, wire in enumerate(wires):
        last = len(wire) - 1
        while last >= 0 and steps[wire[last]].name == "barrier":
            last -= 1
        if last < 0 or steps[wire[last]].name != "measure":
            continue
        for index in reversed(wire[:last]):
            name = steps[index].name
            if name not in DIAGONAL_GATES or not is_free(name, qubit):
                break
            dropped.add(index)
    lines = _first_order(steps, [[i for i in w if i not in dropped] for w in wires])
    header = [PHYSICAL_SCHEME, f"qubits {circuit.num_qubits}"]
    return PhysicalForm("\n".join([*header, *lines, ""]), tuple(outputs))


def _first_order(steps: list[Step], wires: list[list[int]]) -> list[str]:
    """Texts of the steps, always taking the ready one with the smallest action."""
    waiting = [0] * len(steps)
    following: list[list[int]] = [[] for _ in steps]
    for wire in wires:
        for before, after in zip(wire, wire[1:], strict=False):
            following[before].append(after)
            waiting[after] += 1
    kept = {index for wire in wires for index in wire}
    # Ready steps share no qubit, so their actions differ.
    ready = [(steps[index].action, index) for index in kept if not waiting[index]]
    heapq.heapify(ready)
    lines = []
    while ready:
        _, index = heapq.heappop(ready)
        lines.append(steps[index].text)
        for after in following[index]:
            waiting[after] -= 1
            if not waiting[after]:
                heapq.heappush(ready, (steps[after].action, after))
    return lines


def parse_form(text: str) -> tuple[Step, ...] | None:
    """Read the text of a physical form. It can come from anyone: None if invalid."""
    scheme, _, rest = text.partition("\n")
    size, _, body = rest.partition("\n")
    if (
        len(text) > MAX_TEXT
        or scheme != PHYSICAL_SCHEME
        or not re.fullmatch(r"qubits [1-9][0-9]{0,4}", size)
        or not (body == "" or body.endswith("\n"))
    ):
        return None
    count = int(size.removeprefix("qubits "))
    steps = []
    for line in body.split("\n")[:-1]:
        step = _parse_line(line, count)
        if step is None:
            return None
        steps.append(step)
    return tuple(steps)


def _parse_line(line: str, count: int) -> Step | None:
    match = LINE.fullmatch(line)
    if match is None:
        return None
    name, unit = match[1], match[3] or ""
    qubits = tuple(map(int, match[2].split()))
    values = tuple(map(float.fromhex, (match[4] or "").split()))
    if len(set(qubits)) != len(qubits) or max(qubits) >= count:
        return None
    if name == "barrier":
        expected = (len(qubits), 0)
    else:
        others = {"measure": (1, 0), "reset": (1, 0), "delay": (1, 1)}
        expected = others.get(name) or GATES.get(name)
    if expected != (len(qubits), len(values)) or bool(unit) != (name == "delay"):
        return None
    return Step(name, qubits, values, unit)
