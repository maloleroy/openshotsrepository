"""Runs that a cache can reuse, and the interface of the places that hold them."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

from openshots.replay import Histogram

type Match = Literal["exact", "physical", "ideal"]
"""How similar two circuits must be:

- exact: identical, including the names of the registers;
- physical: the hardware is asked to do the same, see `openshots.circuits`;
- ideal: the same results on a perfect machine, see `openshots.ideal`.
"""

type Outputs = tuple[tuple[int, int] | None, ...]
"""For each classical bit, the measurement that sets it: a qubit, and the rank of the
measurement among those of the qubit. None for a bit that is never set."""


@dataclass(frozen=True)
class Run:
    """The shots of one circuit measured in one job. The counts are read separately."""

    id: str
    """UUID of the measurement. It stays the same in every copy of the run."""
    backend: str
    width: int
    """Number of classical bits."""
    options: str
    """Canonical text of the sampler options."""
    exact: str
    """Hash of the exact circuit."""
    physical: str | None
    """Hash of the physical form of the circuit, if it has one."""
    outputs: Outputs | None
    shots: int
    server: str | None = None
    """URL of the server that provided the run. None if it was measured here."""
    account: str | None = None
    """ID of the only account that can read the run on the server. None if the run was
    public, or was measured here."""
    executed_from: datetime | None = None
    executed_to: datetime | None = None
    """The run was executed between these times."""
    calibration_id: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)
    """Provenance, for people."""
    batch: int = 0
    """Order of addition to the local store. Runs added together share it."""


@dataclass(frozen=True)
class Query:
    """Conditions on a run, all required. The options must always be the same."""

    backend: str
    width: int
    options: str
    exact: str | None = None
    physical: str | None = None
    executed_after: datetime | None = None
    executed_before: datetime | None = None
    """A run whose execution time is not known never passes these two."""
    calibration_id: str | None = None

    def accepts(self, run: Run) -> bool:
        """Whether a run meets the conditions, whatever its source says."""
        return (
            run.backend == self.backend
            and run.width == self.width
            and run.options == self.options
            and self.exact in (None, run.exact)
            and self.physical in (None, run.physical)
            and self.calibration_id in (None, run.calibration_id)
            and (
                self.executed_after is None
                or run.executed_from is not None
                and run.executed_from >= self.executed_after
            )
            and (
                self.executed_before is None
                or run.executed_to is not None
                and run.executed_to <= self.executed_before
            )
        )


class RunSource(Protocol):
    """A place where runs can be looked up: the local store, or a server."""

    def find(self, query: Query) -> Iterable[Run]:
        """Runs accepted by the query, each listed once."""
        ...

    def histogram(self, run: Run) -> Histogram:
        """Counts of a run found here, after checking their integrity."""
        ...

    def form(self, run: Run) -> str | None:
        """Text of the physical form of the circuit, if it is known."""
        ...
