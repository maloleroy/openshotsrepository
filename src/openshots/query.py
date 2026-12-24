"""Query interface for the Open Shots Repository."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, cast, get_args, overload

from openshots.client import OSRClient, get_client
from openshots.fields import FieldDescriptor, project
from openshots.ideal import SearchReport
from openshots.models import Shot, circuit_to_hash
from openshots.runs import Match


@dataclass
class ResultsQuery[ResultT]:
    """A fluent query builder for shots.

    Supports chained filtering and aggregation operations.
    """

    _client: OSRClient | None = None
    _filters: dict[str, Any] = field(default_factory=dict)
    _as_int: bool = False
    _projections: tuple[FieldDescriptor, ...] = ()
    report: SearchReport | None = None
    """What the last search with `match="physical"` or `match="ideal"` compared, updated
    as its results are read."""

    def filter(
        self,
        condition: "FilterCondition | None" = None,
        *,
        backend: Any | None = None,
        circuit: Any | None = None,
        match: Match | None = None,
        circuit_hash: str | None = None,
        n_qubits: int | None = None,
        **metadata_filters: Any,
    ) -> "ResultsQuery[ResultT]":
        """Add filter conditions to the query.

        Can be called with keyword arguments or with a FilterCondition
        from the filters module.

        Args:
            condition: A FilterCondition object (e.g., from openshots.filters).
            backend: Filter by backend name. With `match="physical"`, give the Qiskit
                backend itself if gates that take no time, such as `rz`, may be ignored
                before measurements.
            circuit: Filter by circuit.
            match: How similar to `circuit` the circuits must be. `exact`, the default:
                identical. `physical`: the hardware is asked to do the same. `ideal`:
                the same results on a perfect machine. Counts are given in the classical
                bits of `circuit`. Results of circuits that cannot be compared are left
                out: read `report` after the search.
            circuit_hash: Filter by circuit hash.
            n_qubits: Filter by number of qubits.

        Returns:
            A new ResultsQuery with the filters applied.
        """
        allowed = {
            "result_kind",
            "circuit_association",
            "problem_id",
            "execution_id",
            "circuit_id",
            "supersedes_id",
            "qaoa_p",
            "calibration_id",
            "executed_after",
            "executed_before",
            "include_superseded",
        }
        if set(metadata_filters) - allowed:
            raise TypeError(
                f"unknown filter fields: {sorted(set(metadata_filters) - allowed)}"
            )
        new_filters = self._filters.copy()
        new_filters.update(metadata_filters)

        if match is not None and circuit is None:
            raise ValueError("match= compares with a circuit: give circuit= as well")
        if match is not None and match not in get_args(Match.__value__):
            raise ValueError(f"match must be one of {get_args(Match.__value__)}")

        # Handle FilterCondition
        conditions = {} if condition is None else condition.to_dict()
        new_circuit = circuit is not None or circuit_hash is not None
        if new_circuit or "circuit_hash" in conditions:
            # The last circuit given replaces the others.
            for name in ("circuit", "match", "circuit_hash"):
                new_filters.pop(name, None)
        new_filters.update(conditions)

        # Handle keyword arguments
        if backend is not None:
            new_filters["backend"] = backend

        if circuit is not None and match not in (None, "exact"):
            new_filters.pop("circuit_hash", None)  # from the condition
            new_filters.update(circuit=circuit, match=match)
        elif circuit is not None:
            new_filters["circuit_hash"] = circuit_to_hash(circuit)
        elif circuit_hash is not None:
            new_filters["circuit_hash"] = circuit_hash

        if n_qubits is not None:
            new_filters["n_qubits"] = n_qubits

        return ResultsQuery[ResultT](
            _client=self._client,
            _filters=new_filters,
            _as_int=self._as_int,
            _projections=self._projections,
        )

    @property
    def client(self) -> OSRClient:
        """Get the client, using the default if not set."""
        return get_client() if self._client is None else self._client

    def _arguments(self) -> dict[str, Any]:
        """Filters for the client. A search by similarity gets a new report to fill."""
        if "match" not in self._filters:
            return self._filters
        self.report = SearchReport()
        return {**self._filters, "report": self.report}

    def _execute(self) -> list[Shot]:
        """Execute the query and return results."""
        return self.client.query_shots(**self._arguments())

    def __iter__(self) -> Iterator[ResultT]:
        """Iterate over shot counts."""
        for shot in self.client.iter_shots(**self._arguments()):
            if self._projections:
                yield cast(
                    ResultT,
                    tuple(
                        project(descriptor, shot) for descriptor in self._projections
                    ),
                )
            elif self._as_int:
                yield cast(ResultT, shot.counts_int())
            else:
                yield cast(ResultT, shot.counts)

    def all(self) -> list[Shot] | list[ResultT]:
        """Return matching shots, or projected values when fields were selected."""
        return list(self) if self._projections else self._execute()

    def concat(self) -> dict[str, int] | dict[int, int]:
        """Concatenate all matching shot counts into a single dict.

        Returns:
            Combined counts from all matching shots.
        """
        if self._projections:
            raise TypeError("concat applies to count mappings, not field projections")
        shots = self.client.iter_shots(**self._arguments())

        if self._as_int:
            result: dict[int, int] = {}
            for shot in shots:
                for k, v in shot.counts_int().items():
                    result[k] = result.get(k, 0) + v
            return result
        else:
            result_str: dict[str, int] = {}
            for shot in shots:
                for k, v in shot.counts.items():
                    result_str[k] = result_str.get(k, 0) + v
            return result_str

    def count(self) -> int:
        """Return the number of matching shots."""
        found = self.client.iter_collections(**self._arguments())
        return sum(1 for c in found if not c.weighted)

    def first(self) -> Shot | ResultT | None:
        """Return the first shot or projection, or None if no matches."""
        shot = next(self.client.iter_shots(**{**self._arguments(), "limit": 1}), None)
        if shot is not None and self._projections:
            return cast(
                ResultT,
                tuple(project(descriptor, shot) for descriptor in self._projections),
            )
        return shot


@dataclass
class FilterCondition:
    """Represents a filter condition for queries."""

    _conditions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of filter parameters."""
        return self._conditions.copy()

    def __bool__(self) -> bool:
        raise TypeError(
            "combine conditions with &: (backend == name) & (n_qubits == width)"
        )

    def __and__(self, other: "FilterCondition") -> "FilterCondition":
        """Combine two conditions with AND."""
        combined = self._conditions.copy()
        combined.update(other._conditions)
        return FilterCondition(_conditions=combined)


@dataclass
class FilterField:
    """A field that can be used in filter expressions."""

    name: str

    # Query expressions deliberately return a condition instead of a bool.
    def __eq__(self, value: object) -> FilterCondition:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Create an equality condition."""
        if isinstance(value, _ComparisonLink):
            value.left_field = self.name
            return _ChainGuard()
        return FilterCondition(_conditions={self.name: value})

    def __rand__(self, value):
        # Compatibility with the chained comparison printed in the unchanged README.
        return _ComparisonLink(value, self.name)


class _ChainGuard(FilterCondition):
    def __bool__(self) -> bool:
        return True


@dataclass
class _ComparisonLink:
    left_value: Any
    right_field: str
    left_field: str | None = None

    # Complete Python's chained comparison as a filter condition.
    def __eq__(self, value):  # pyright: ignore[reportIncompatibleMethodOverride]
        if self.left_field is None:
            raise TypeError("use parenthesized filter expressions")
        return FilterCondition(
            {self.left_field: self.left_value, self.right_field: value}
        )


@overload
def results(
    client: list[FieldDescriptor] | tuple[FieldDescriptor, ...],
) -> ResultsQuery[tuple[Any, ...]]: ...


@overload
def results(client: OSRClient | None = None) -> ResultsQuery[dict[str, int]]: ...


def results(
    client: OSRClient
    | list[FieldDescriptor]
    | tuple[FieldDescriptor, ...]
    | None = None,
) -> ResultsQuery[dict[str, int]] | ResultsQuery[tuple[Any, ...]]:
    """Create a new query for shot results.

    Args:
        client: Optional OSRClient instance or field descriptors for projection.
            Uses the default client if not provided.

    Returns:
        A ResultsQuery that returns counts as dict[str, int].

    Example:
        >>> for counts in osr.results().filter(backend="ibm_aachen"):
        ...     print(counts)
    """
    if isinstance(client, (list, tuple)):
        if not all(isinstance(descriptor, FieldDescriptor) for descriptor in client):
            raise TypeError("projections must be FieldDescriptor objects")
        return ResultsQuery[tuple[Any, ...]](_projections=tuple(client))
    return ResultsQuery[dict[str, int]](_client=client, _as_int=False)


def results_int(client: OSRClient | None = None) -> ResultsQuery[dict[int, int]]:
    """Create a new query for shot results with integer keys.

    Args:
        client: Optional OSRClient instance. Uses the default client if not provided.

    Returns:
        A ResultsQuery that returns counts as dict[int, int].

    Example:
        >>> combined = osr.results_int().filter(backend="ibm_aachen").concat()
        >>> print(combined)  # {0: 100, 1: 50, ...}
    """
    return ResultsQuery[dict[int, int]](_client=client, _as_int=True)
