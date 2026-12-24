"""Which stored shots answer a request.

Stored runs keep counts, not the order of the shots. Each run gets a fixed
pseudo-random order instead, and its shots are handed out in that order, once each.
Everything here is a function of the stored runs and of the shots already received, so
a script that is run again receives the same shots.
"""

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

SHOT_ORDER = "osr-shot-order-v1"
MAX_RUN_SHOTS = 10_000_000
"""Larger runs are never used: ordering their shots would take too much memory."""


@dataclass(frozen=True, eq=False)
class Histogram:
    """Counts of the distinct states of a run, by increasing state."""

    width: int
    states: NDArray[np.uint8]
    """One row per state, most significant byte first, as in Qiskit's BitArray."""
    counts: NDArray[np.int64]

    @property
    def shots(self) -> int:
        return int(self.counts.sum())

    @classmethod
    def from_shots(cls, width: int, shots: NDArray[np.uint8]) -> "Histogram":
        states, counts = np.unique(shots, axis=0, return_counts=True)
        return cls(width, states, counts.astype(np.int64))

    @classmethod
    def from_counts(cls, width: int, counts: Mapping[int, int]) -> "Histogram":
        size = (width + 7) // 8
        rows = b"".join(state.to_bytes(size, "big") for state in sorted(counts))
        states = np.frombuffer(rows, np.uint8).reshape(-1, size)
        values = [counts[state] for state in sorted(counts)]
        return cls(width, states, np.array(values, np.int64))

    def to_counts(self) -> dict[int, int]:
        states = (int.from_bytes(row.tobytes(), "big") for row in self.states)
        return dict(zip(states, self.counts.tolist(), strict=True))


def draw(histogram: Histogram, run_id: str, start: int, stop: int) -> NDArray[np.uint8]:
    """Shots `start` to `stop` of a run in its fixed order, one row per shot.

    List the shots by increasing state. Shot `i` gets the `i`-th 64-bit little-endian
    word of SHAKE-256("osr-shot-order-v1:<run id>"), and the shots are ordered by
    increasing word, then by `i`. This is a uniformly random order, so any slice is a
    draw without replacement. The run ID makes the orders of two runs independent, even
    if their counts are the same.
    """
    if not 0 <= start <= stop <= histogram.shots <= MAX_RUN_SHOTS:
        raise ValueError("the slice is not within the run")
    seed = f"{SHOT_ORDER}:{run_id}".encode()
    words = np.frombuffer(
        hashlib.shake_256(seed).digest(8 * histogram.shots), np.dtype("<u8")
    )
    shots = np.argsort(words, kind="stable")[start:stop]
    rows = np.searchsorted(np.cumsum(histogram.counts), shots, side="right")
    return histogram.states[rows]


class PlannedRun(Protocol):
    """What planning needs to know about a stored run."""

    @property
    def id(self) -> str: ...
    @property
    def shots(self) -> int: ...
    @property
    def batch(self) -> int: ...


@dataclass(frozen=True)
class Slice[RunT: PlannedRun]:
    """Shots `start` to `stop` of a run, in its fixed order."""

    run: RunT
    start: int
    stop: int


def _allocate[RunT: PlannedRun](
    pool: Sequence[RunT], shots: int, used: dict[str, int]
) -> list[Slice[RunT]] | None:
    """Take unused shots from a pool, and count them in `used`."""
    unused = [run.shots - used.get(run.id, 0) for run in pool]
    if sum(unused) < shots:
        return None
    enough = [run for run, n in zip(pool, unused, strict=True) if n >= shots]
    if enough:
        newest = max(run.batch for run in enough)
        pool = [next(run for run in enough if run.batch == newest)]
    slices = []
    for run in pool:
        start = used.get(run.id, 0)
        stop = min(run.shots, start + shots)
        if stop > start:
            slices.append(Slice(run, start, stop))
            used[run.id] = stop
            shots -= stop - start
    return slices


def plan[RunT: PlannedRun](
    pools: Mapping[str, Sequence[RunT]],
    requests: Sequence[tuple[str, int]],
    used: Mapping[str, int],
) -> list[list[Slice[RunT]]] | None:
    """Choose the shots that answer a call, or return None if there are not enough.

    `pools` lists the runs that can answer each key, by increasing batch: runs stored
    together share a batch. `requests` are the (key, shots) of the call, and `used`
    counts the shots of each run that were already received.

    The call is answered from the oldest batches that suffice, so batches added later
    never change the answer. Within them, a request is answered by one run of the
    newest batch that can, or else by joining runs, oldest first. As a result, a call
    that had to be measured gets the runs that were stored for it when it is replayed.
    """
    limits = {0}
    needed = Counter[str]()
    for key, shots in requests:
        needed[key] += shots
    for key, shots in needed.items():
        for run in pools[key]:
            shots -= run.shots - used.get(run.id, 0)
            if shots <= 0:
                limits.add(run.batch)
                break
        else:
            return None
    # Pools can overlap; a call can then need more batches than each key alone.
    first = max(limits)
    later = {run.batch for key in needed for run in pools[key] if run.batch > first}
    for limit in [first, *sorted(later)]:
        within = {
            key: [run for run in pools[key] if run.batch <= limit] for key in needed
        }
        received = dict(used)
        slices = []
        for key, shots in requests:
            answer = _allocate(within[key], shots, received)
            if answer is None:
                break
            slices.append(answer)
        else:
            return slices
    return None
