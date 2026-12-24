"""Translation of states between equivalent optimisation problems.

The server decides which problems are equivalent and provides the mappings; see
"Problem equivalence" in the server's docs/api.md for the definition. Equivalence
relates ideal problems: measured counts of two equivalent problems come from
different qubits and different noise.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, overload


@dataclass(frozen=True)
class StateMapping:
    """Bijection from the states of a source problem to those of a target problem.

    Target bit ``variables[i]`` is source bit ``i``, complemented if ``flips[i]``.
    Bit ``i`` is variable ``i``: the least significant bit of an integer, and the
    last character of a string. For every state, the target objective is
    ``objective_scale * source objective + objective_offset``.
    """

    variables: tuple[int, ...]
    flips: tuple[bool, ...]
    objective_scale: Fraction = Fraction(1)
    objective_offset: Fraction = Fraction(0)

    def __post_init__(self):
        if sorted(self.variables) != list(range(len(self.variables))):
            raise ValueError("variables must be a permutation of 0..n-1")
        if len(self.flips) != len(self.variables):
            raise ValueError("variables and flips must have the same length")
        if self.objective_scale == 0:
            raise ValueError("objective_scale must not be zero")

    @overload
    def apply(self, state: int) -> int: ...
    @overload
    def apply(self, state: str) -> str: ...
    def apply(self, state: int | str) -> int | str:
        """Translate a source state, given as an integer or as a bitstring."""
        n = len(self.variables)
        if isinstance(state, str):
            if len(state) != n or not set(state) <= {"0", "1"}:
                raise ValueError(f"expected a string of {n} bits")
            return format(self.apply(int(state, 2)), f"0{n}b")
        if not 0 <= state < 1 << n:
            raise ValueError(f"expected a state of {n} bits")
        return sum(
            ((state >> i & 1) ^ flip) << variable
            for i, (variable, flip) in enumerate(
                zip(self.variables, self.flips, strict=True)
            )
        )

    def objective(self, value: int | str | Fraction | float) -> Fraction:
        """Translate the source objective of a state, exactly.

        A float stands for its shortest decimal form, as on the server: 0.1 is 1/10.
        """
        exact = Fraction(str(value))
        return self.objective_scale * exact + self.objective_offset

    def inverse(self) -> "StateMapping":
        """Mapping from the target back to the source."""
        sources = sorted(range(len(self.variables)), key=self.variables.__getitem__)
        return StateMapping(
            variables=tuple(sources),
            flips=tuple(self.flips[source] for source in sources),
            objective_scale=1 / self.objective_scale,
            objective_offset=-self.objective_offset / self.objective_scale,
        )

    def then(self, other: "StateMapping") -> "StateMapping":
        """Mapping that applies this one first, then ``other``."""
        if len(self.variables) != len(other.variables):
            raise ValueError("mappings have different numbers of variables")
        return StateMapping(
            variables=tuple(other.variables[variable] for variable in self.variables),
            flips=tuple(
                flip != other.flips[variable]
                for variable, flip in zip(self.variables, self.flips, strict=True)
            ),
            objective_scale=other.objective_scale * self.objective_scale,
            objective_offset=other.objective(self.objective_offset),
        )


@dataclass(frozen=True)
class EquivalentProblem:
    """A problem equivalent to the one asked about."""

    problem: dict[str, Any]
    mapping: StateMapping
    """From the states of the problem asked about to the states of this one."""


@dataclass(frozen=True)
class EquivalentProblems:
    """Problems found to be equivalent to the one asked about."""

    canonical_hash: str
    problems: list[EquivalentProblem]
    complete: bool
    """False if equivalent problems might be missing from the list, because problems of
    the same size are still undecided or because the requested limit was reached."""


def parse_mapping(data: dict[str, Any]) -> StateMapping:
    """Mapping from its JSON form in the HTTP API."""
    return StateMapping(
        variables=tuple(data["variables"]),
        flips=tuple(data["flips"]),
        objective_scale=Fraction(data["objective_scale"]),
        objective_offset=Fraction(data["objective_offset"]),
    )
