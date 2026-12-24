"""Open Shots Repository - Open data for Quantum Computing.

A shared dynamic database of quantum computing circuit shots on real hardware.
"""

from openshots.cache import SamplerCache
from openshots.client import OSRClient
from openshots.equivalence import EquivalentProblem, EquivalentProblems, StateMapping
from openshots.ideal import SearchReport
from openshots.local import LocalStore, LocalStoreError
from openshots.models import Collection, Shot, ShotMetadata
from openshots.query import ResultsQuery, results, results_int

__all__ = [
    "Collection",
    "EquivalentProblem",
    "EquivalentProblems",
    "LocalStore",
    "LocalStoreError",
    "OSRClient",
    "ResultsQuery",
    "SamplerCache",
    "SearchReport",
    "Shot",
    "ShotMetadata",
    "StateMapping",
    "results",
    "results_int",
]

__version__ = "0.2.0"
