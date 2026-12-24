"""Open Shots Repository - Open data for Quantum Computing.

A shared dynamic database of quantum computing circuit shots on real hardware.
"""

from openshots.cache import SamplerCache
from openshots.client import OSRClient
from openshots.equivalence import EquivalentProblem, EquivalentProblems, StateMapping
from openshots.errors import (
    AuthenticationError,
    NotAllowedError,
    OSRError,
    WithdrawnError,
)
from openshots.ideal import SearchReport
from openshots.local import LocalStore, LocalStoreError
from openshots.models import Collection, NewKey, Record, Shot, ShotMetadata
from openshots.publication import LICENCE, Preview, Publication, Review
from openshots.query import ResultsQuery, results, results_int

__all__ = [
    "LICENCE",
    "AuthenticationError",
    "Collection",
    "EquivalentProblem",
    "EquivalentProblems",
    "LocalStore",
    "LocalStoreError",
    "NewKey",
    "NotAllowedError",
    "OSRClient",
    "OSRError",
    "Preview",
    "Publication",
    "Record",
    "ResultsQuery",
    "Review",
    "SamplerCache",
    "SearchReport",
    "Shot",
    "ShotMetadata",
    "StateMapping",
    "WithdrawnError",
    "results",
    "results_int",
]

__version__ = "0.2.0"
