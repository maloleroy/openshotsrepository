"""Move results between circuits that measure the same qubits into other bits.

Circuits with the same physical form can differ by the classical bit that receives each
measurement. The results of one are only valid for the other once their bits are moved.
"""

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from openshots.runs import Outputs

type BitOrder = tuple[int, ...]
"""For each classical bit of a circuit, the bit of a stored result that it receives."""


def bit_order(stored: Outputs, wanted: Outputs) -> BitOrder | None:
    """How to read a stored result as one of another circuit of the same physical form.

    None if the circuits do not have the same measurements and number of bits.

    Every stored bit is used once: those that are never set go to the bits that are
    never set. Different states thus stay different, and totals do not change.
    """
    place = {output: i for i, output in enumerate(stored) if output is not None}
    unset = [i for i, output in enumerate(stored) if output is None]
    measured = {output for output in wanted if output is not None}
    if (
        place.keys() != measured
        or len(unset) != wanted.count(None)
        or len(stored) != len(wanted)
    ):
        return None
    free = iter(unset)
    return tuple(next(free) if output is None else place[output] for output in wanted)


def is_unchanged(order: BitOrder) -> bool:
    return order == tuple(range(len(order)))


@lru_cache(maxsize=64)
def state_mover(order: BitOrder) -> Callable[[int], int]:
    """Function that moves the bits of a state, given as an integer."""
    size = (len(order) + 7) // 8
    # tables[i][v] is what the value v of byte i becomes.
    tables = [[0] * 256 for _ in range(size)]
    for bit, source in enumerate(order):
        table, mask = tables[source // 8], 1 << source % 8
        for value in range(256):
            if value & mask:
                table[value] |= 1 << bit

    def move(state: int) -> int:
        moved = 0
        for table, value in zip(tables, state.to_bytes(size, "little"), strict=True):
            moved |= table[value]
        return moved

    return move


def unpack(shots: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Bits of big-endian rows, one per shot. Column `i` is classical bit `i`."""
    return np.unpackbits(shots, axis=1)[:, ::-1]


def pack(bits: NDArray[np.uint8]) -> NDArray[np.uint8]:
    padding = -bits.shape[1] % 8
    return np.packbits(np.pad(bits, ((0, 0), (0, padding)))[:, ::-1], axis=1)


def move_shots(shots: NDArray[np.uint8], order: BitOrder) -> NDArray[np.uint8]:
    """Move the bits of shots, given as big-endian rows."""
    return shots if is_unchanged(order) else pack(unpack(shots)[:, list(order)])
