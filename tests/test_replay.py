import hashlib
import math
import random
from dataclasses import dataclass

import numpy as np
import pytest

from openshots.replay import MAX_RUN_SHOTS, Histogram, draw, plan


@dataclass(frozen=True)
class StoredRun:
    id: str
    shots: int
    batch: int


def as_integers(rows: np.ndarray) -> list[int]:
    return [int.from_bytes(row.tobytes(), "big") for row in rows]


def test_histogram_conversions_keep_wide_states():
    counts = {0: 1, 1: 2, 1 << 64: 3, (1 << 130) - 1: 4}
    histogram = Histogram.from_counts(130, counts)
    assert histogram.to_counts() == counts
    assert histogram.shots == 10
    assert histogram.states.shape == (4, 17)
    again = Histogram.from_shots(130, draw(histogram, "run", 0, 10))
    assert again.to_counts() == counts


def test_shot_order_is_the_documented_one():
    # Written from the documentation only, one shot at a time.
    counts = {0: 3, 2: 1, 5: 4}
    shots = [state for state, n in counts.items() for _ in range(n)]
    stream = hashlib.shake_256(b"osr-shot-order-v1:some-run").digest(8 * len(shots))
    words = [
        int.from_bytes(stream[8 * i : 8 * i + 8], "little") for i in range(len(shots))
    ]
    expected = [shots[i] for i in sorted(range(len(shots)), key=lambda i: words[i])]
    histogram = Histogram.from_counts(3, counts)
    assert as_integers(draw(histogram, "some-run", 0, 8)) == expected
    # Published results are replayed in this order: it can never change.
    assert expected == [5, 5, 5, 0, 0, 2, 5, 0]


def test_slices_partition_a_run():
    rng = random.Random(1)
    counts = {rng.getrandbits(70): rng.randint(1, 50) for _ in range(40)}
    histogram = Histogram.from_counts(70, counts)
    cuts = sorted(rng.sample(range(histogram.shots), 5))
    bounds = list(zip([0, *cuts], [*cuts, histogram.shots], strict=True))
    parts = [draw(histogram, "run", start, stop) for start, stop in bounds]
    assert [len(part) for part in parts] == [stop - start for start, stop in bounds]
    joined = np.concatenate(parts)
    assert (joined == draw(histogram, "run", 0, histogram.shots)).all()
    assert Histogram.from_shots(70, joined).to_counts() == dict(sorted(counts.items()))
    for start, stop in ((-1, 2), (3, 2), (0, histogram.shots + 1)):
        with pytest.raises(ValueError, match="not within"):
            draw(histogram, "run", start, stop)


def test_too_large_runs_are_refused_without_allocating():
    histogram = Histogram.from_counts(1, {0: MAX_RUN_SHOTS + 1})
    with pytest.raises(ValueError, match="not within"):
        draw(histogram, "run", 0, 1)


def test_slices_are_unbiased_draws_without_replacement():
    """The counts of a slice must follow the hypergeometric law, wherever it starts.

    For a state seen K times in N shots, a slice of n shots has a mean of nK/N and a
    variance of n(K/N)(1-K/N)(N-n)/(N-1). Over R independent runs, the error of the
    sample mean is normal with standard deviation s = sqrt(variance/R). There are 6
    comparisons of means: with a tolerance of 5s, a correct implementation fails with
    probability 6 * 5.7e-7 < 4e-6 over the choice of the run IDs, which are fixed here.
    The relative error of a sample variance is about sqrt(2/R) = 0.022: 0.11 is 5s too.
    """
    runs, size = 4000, 100
    counts = {0: 500, 1: 300, 6: 199, 7: 1}
    histogram = Histogram.from_counts(3, counts)
    total = histogram.shots
    for start in (0, 450, 900):
        seen = np.zeros((runs, 8))
        for i in range(runs):
            rows = draw(histogram, f"run {i}", start, start + size)
            seen[i] = np.bincount(rows[:, 0], minlength=8)
        for state in (0, 1):
            share = counts[state] / total
            mean = size * share
            variance = mean * (1 - share) * (total - size) / (total - 1)
            error = seen[:, state].mean() - mean
            assert abs(error) < 5 * math.sqrt(variance / runs)
            assert abs(seen[:, state].var(ddof=1) / variance - 1) < 0.11


def test_disjoint_slices_have_the_covariance_of_draws_without_replacement():
    """Two disjoint slices of a run share no shot, so that they are not duplicates.

    Without replacement, the counts of one state in two disjoint slices of n shots
    have the covariance -n^2 (K/N)(1-K/N)/(N-1). With N = 200, n = 100, K = 100 the
    slices are complementary, and the correlation is exactly -1.
    """
    histogram = Histogram.from_counts(1, {0: 100, 1: 100})
    first, second = [], []
    for i in range(50):
        rows = draw(histogram, f"run {i}", 0, 200)[:, 0]
        first.append(rows[:100].sum())
        second.append(rows[100:].sum())
    assert all(a + b == 100 for a, b in zip(first, second, strict=True))
    assert len(set(first)) > 5


def test_runs_with_equal_counts_are_ordered_independently():
    """Otherwise, the first slices of two equal runs would be copies of each other.

    The correlation of two independent series of R values has a standard deviation of
    1/sqrt(R) = 0.032 for R = 1000. The tolerance is 5 times that.
    """
    histogram = Histogram.from_counts(1, {0: 500, 1: 500})
    slices = [draw(histogram, f"run {i}", 0, 100)[:, 0].sum() for i in range(2000)]
    correlation = np.corrcoef(slices[:1000], slices[1000:])[0, 1]
    assert abs(correlation) < 5 / math.sqrt(1000)


def sliced(slices) -> list[tuple[str, int, int]]:
    return [(part.run.id, part.start, part.stop) for part in slices]


def test_a_request_prefers_a_whole_run_then_joins_the_oldest():
    a, b, c = StoredRun("a", 500, 1), StoredRun("b", 1000, 2), StoredRun("c", 50, 3)
    pools = {"x": [a, b, c]}

    def ask(shots, used=None):
        answer = plan(pools, [("x", shots)], used or {})
        return None if answer is None else sliced(answer[0])

    assert ask(400) == [("a", 0, 400)]
    assert ask(1000) == [("b", 0, 1000)]  # measured because `a` was not enough
    assert ask(1200) == [("a", 0, 500), ("b", 0, 700)]
    assert ask(1550) == [("a", 0, 500), ("b", 0, 1000), ("c", 0, 50)]
    assert ask(1551) is None
    assert ask(200, {"a": 400}) == [("b", 0, 200)]
    assert ask(200, {"a": 500, "b": 900}) is None
    assert ask(120, {"a": 500, "b": 900}) == [("b", 900, 1000), ("c", 0, 20)]


def test_a_call_is_answered_as_a_whole():
    a, b = StoredRun("a", 100, 1), StoredRun("b", 10, 1)
    used = {"a": 5}
    assert plan({"x": [a], "y": [b]}, [("x", 50), ("y", 11)], used) is None
    assert used == {"a": 5}
    answer = plan({"x": [a], "y": [b]}, [("x", 50), ("y", 10), ("x", 45)], used)
    assert answer is not None
    assert [sliced(part) for part in answer] == [
        [("a", 5, 55)],
        [("b", 0, 10)],
        [("a", 55, 100)],
    ]
    assert used == {"a": 5}
    assert plan({}, [], {}) == []


def test_overlapping_pools_do_not_share_shots():
    a, b = StoredRun("a", 100, 1), StoredRun("b", 100, 2)
    pools = {"x": [a, b], "y": [a]}
    # Each key alone could be answered with `a`, which is not enough for both.
    answer = plan(pools, [("y", 100), ("x", 100)], {})
    assert answer is not None
    assert [sliced(part) for part in answer] == [[("a", 0, 100)], [("b", 0, 100)]]
    assert plan({"x": [a], "y": [a]}, [("x", 60), ("y", 60)], {}) is None


Call = list[tuple[str, int]]
Received = list[tuple[str, int, int]]


class Script:
    """A series of calls, run against a list of runs by an object that starts anew."""

    def __init__(self, calls: list[Call]):
        self.calls = calls

    def execute(self, runs: list[tuple[str, StoredRun]]) -> list[list[Received]]:
        """Shots received for every request. Missing ones are measured and stored."""
        used: dict[str, int] = {}
        history = []
        for call in self.calls:
            pools: dict[str, list[StoredRun]] = {key: [] for key, _ in call}
            for key, run in runs:
                if key in pools:
                    pools[key].append(run)
            answer = plan(pools, call, used)
            if answer is None:
                batch = max((run.batch for _, run in runs), default=0) + 1
                received = []
                for key, shots in call:
                    run = StoredRun(f"run {len(runs)}", shots, batch)
                    runs.append((key, run))
                    used[run.id] = shots
                    received.append([(run.id, 0, shots)])
            else:
                received = [sliced(part) for part in answer]
                for part in received:
                    used.update({id: stop for id, _, stop in part})
            history.append(received)
        return history


@pytest.mark.parametrize("seed", range(200))
def test_replay_properties_on_random_scripts(seed):
    rng = random.Random(seed)
    sizes = [1, 10, 25, 100, 101]

    def random_script() -> Script:
        return Script(
            [
                [
                    (rng.choice("xyz"), rng.choice(sizes))
                    for _ in range(rng.randint(1, 4))
                ]
                for _ in range(rng.randint(1, 12))
            ]
        )

    runs: list[tuple[str, StoredRun]] = []
    recorded = []
    for _ in range(4):
        script = random_script()
        first = script.execute(runs)
        recorded.append((script, first))
        # Every script stored so far still receives the same shots, and measures none.
        for old, expected in recorded:
            count = len(runs)
            assert old.execute(runs) == expected
            assert len(runs) == count
        # No shot was received twice, and every request got what it asked for.
        received = [part for call in first for request in call for part in request]
        shots = [(id, i) for id, start, stop in received for i in range(start, stop)]
        assert len(shots) == len(set(shots))
        for call, answers in zip(script.calls, first, strict=True):
            for (key, size), parts in zip(call, answers, strict=True):
                assert sum(stop - start for _, start, stop in parts) == size
                owners = {run.id: owner for owner, run in runs}
                assert all(owners[id] == key for id, _, _ in parts)
