import random
from fractions import Fraction

import pytest

from openshots import OSRClient, StateMapping
from openshots.equivalence import parse_mapping

PATH = "http://localhost:8000/problems/one/equivalents"


def random_mapping(n: int, rng: random.Random) -> StateMapping:
    return StateMapping(
        variables=tuple(rng.sample(range(n), n)),
        flips=tuple(rng.random() < 0.5 for _ in range(n)),
        objective_scale=Fraction(rng.choice([-3, 1, 2]), rng.randint(1, 5)),
        objective_offset=Fraction(rng.randint(-5, 5), 3),
    )


def test_bit_order_and_flips():
    # Bit 0 goes to bit 2, bit 1 to bit 0 complemented, bit 2 to bit 1.
    mapping = StateMapping(variables=(2, 0, 1), flips=(False, True, False))
    assert mapping.apply("001") == "101"
    assert mapping.apply("010") == "000"
    assert mapping.apply("100") == "011"
    assert mapping.apply(0b001) == 0b101
    assert mapping.apply("000") == "001"


def test_wide_states():
    n = 256
    mapping = StateMapping(tuple(reversed(range(n))), (True,) + (False,) * (n - 1))
    assert mapping.apply(0) == 1 << 255
    assert mapping.apply(1 << 255) == (1 << 255) | 1
    assert mapping.apply("0" * n) == "1" + "0" * (n - 1)


def test_apply_inverse_and_composition():
    rng = random.Random(1)
    for n in range(1, 7):
        first, second = random_mapping(n, rng), random_mapping(n, rng)
        states = range(1 << n)
        assert sorted(first.apply(state) for state in states) == list(states)
        both, back = first.then(second), first.inverse()
        for state in states:
            assert back.apply(first.apply(state)) == state
            assert both.apply(state) == second.apply(first.apply(state))
            bits = format(state, f"0{n}b")
            assert first.apply(bits) == format(first.apply(state), f"0{n}b")
        for value in (Fraction(0), Fraction(7, 3)):
            assert back.objective(first.objective(value)) == value
            assert both.objective(value) == second.objective(first.objective(value))
        assert first.then(back) == StateMapping(tuple(range(n)), (False,) * n)


def test_objectives_are_exact():
    mapping = StateMapping((0,), (False,), Fraction(3), Fraction(1, 2))
    assert mapping.objective(0.1) == Fraction(8, 10)
    assert mapping.objective("1e-3") == Fraction(503, 1000)


def test_invalid_mappings_and_states():
    for variables, flips in [
        ((0, 0), (False, False)),
        ((1, 2), (False, False)),
        ((0, 1), (False,)),
    ]:
        with pytest.raises(ValueError):
            StateMapping(variables, flips)
    with pytest.raises(ValueError):
        StateMapping((0,), (False,), Fraction(0))
    mapping = StateMapping((1, 0), (False, False))
    for state in ("0", "012", "0 ", "-1", 4, -1):
        with pytest.raises(ValueError):
            mapping.apply(state)
    with pytest.raises(ValueError):
        mapping.then(StateMapping((0,), (False,)))


def page(items, *, status="canonical", complete=True, cursor=None):
    return {
        "problem_id": "one",
        "equivalence": {
            "scheme": "qubo-canon-v1",
            "status": status,
            "canonical_hash": "a" * 64 if status == "canonical" else None,
            "detail": None if status == "canonical" else "work limit reached",
        },
        "complete": complete,
        "items": items,
        "next_cursor": cursor,
    }


def item(problem_id: str):
    return {
        "problem": {"id": problem_id, "kind": "maxcut", "n_variables": 2},
        "mapping": {
            "variables": [1, 0],
            "flips": [True, False],
            "objective_scale": "-1/2",
            "objective_offset": "3",
        },
    }


def test_equivalent_problems_follow_pages(httpx_mock):
    two = item("two")
    httpx_mock.add_response(url=f"{PATH}?limit=1", json=page([two], cursor="two"))
    httpx_mock.add_response(url=f"{PATH}?limit=100", json=page([two], cursor="two"))
    httpx_mock.add_response(
        url=f"{PATH}?limit=100&cursor=two", json=page([item("three")])
    )
    with OSRClient() as client:
        found = client.equivalent_problems("one")
    assert found.canonical_hash == "a" * 64
    assert found.complete
    assert [p.problem["id"] for p in found.problems] == ["two", "three"]
    mapping = found.problems[0].mapping
    assert mapping == parse_mapping(two["mapping"])
    assert mapping.apply("01") == "00"
    assert mapping.objective(4) == 1


def test_missing_equivalents_are_not_hidden(httpx_mock):
    httpx_mock.add_response(url=f"{PATH}?limit=1", json=page([], complete=False))
    httpx_mock.add_response(url=f"{PATH}?limit=100", json=page([], complete=False))
    with OSRClient() as client:
        assert not client.equivalent_problems("one").complete
    httpx_mock.add_response(url=f"{PATH}?limit=1", json=page([item("two")]))
    httpx_mock.add_response(url=f"{PATH}?limit=1", json=page([item("two")]))
    with OSRClient() as client:
        assert not client.equivalent_problems("one", limit=1).complete


@pytest.mark.parametrize("status", ["unknown", "not_applicable"])
def test_undecided_problems_raise(httpx_mock, status):
    httpx_mock.add_response(
        url=f"{PATH}?limit=1", json=page([], status=status, complete=False)
    )
    with OSRClient() as client, pytest.raises(ValueError, match=status):
        client.equivalent_problems("one")
