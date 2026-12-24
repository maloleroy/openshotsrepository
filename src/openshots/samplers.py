"""What can be known about a sampler: its backend, its options, and what it returns.

Results are only comparable if they were measured with the same options. This module
reads the options that can change the measured distribution into a canonical form. If
anything is not understood, there is no canonical form, and nothing can match.
"""

import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

from qiskit.primitives import StatevectorSampler
from qiskit.providers import BackendV2
from qiskit.transpiler import Target

OPTIONS_SCHEME = "sampler-options-v1"

# The options of qiskit-ibm-runtime, as dotted paths. The lists cover versions 0.43 to
# 0.53. A path in none of them comes from a version that this code does not know: it
# prevents any match, even if it is not set.

RELEVANT_OPTIONS = frozenset(
    {
        "_VERSION",  # of the option schema itself
        "dynamical_decoupling.enable",
        "dynamical_decoupling.sequence_type",
        "dynamical_decoupling.extra_slack_distribution",
        "dynamical_decoupling.scheduling_method",
        "dynamical_decoupling.skip_reset_qubits",
        "twirling.enable_gates",
        "twirling.enable_measure",
        "twirling.group",
        "twirling.num_randomizations",
        "twirling.shots_per_randomization",
        "twirling.strategy",
        "execution.init_qubits",
        "execution.rep_delay",
        "execution.meas_type",
    }
)
"""Options that can change the measured distribution: they must be the same."""

IGNORED_OPTIONS = frozenset(
    {
        "default_shots",  # SamplerCache always gives a number of shots
        "max_execution_time",  # a job that exceeds it fails, it returns no results
        "environment.max_execution_time",
        "environment.log_level",
        "environment.job_tags",
        "environment.private",  # retention by the provider
        "execution.scheduler_timing",  # adds metadata to the results
        "execution.stretch_values",  # adds metadata to the results
        "simulator.angle_decimals",  # only read by local simulations
        "simulator.warn_absent",  # only read by local simulations
    }
)
"""Options that cannot change the measured distribution."""

UNSUPPORTED_OPTIONS = frozenset(
    {
        "experimental",  # can hold any undocumented option
        "environment.image",  # another version of the provider's software
        "simulator.noise_model",
        "simulator.layer_noise_model",
        "simulator.seed_simulator",
        "simulator.coupling_map",
        "simulator.basis_gates",
    }
)
"""Options with effects that cannot be compared: setting one prevents any match."""

IBM_SERVER_SIDE = frozenset(
    {
        "qiskit_ibm_runtime.sampler.SamplerV2",
        "qiskit_ibm_runtime.server_side.sampler.SamplerV2",
    }
)
IBM_CLIENT_SIDE = frozenset({"qiskit_ibm_runtime.executor_sampler.sampler.Sampler"})
IBM_BACKEND = "qiskit_ibm_runtime.ibm_backend.IBMBackend"

SIMULATOR_MODULES = (
    "qiskit.providers.fake_provider",
    "qiskit.providers.basic_provider",
    "qiskit_ibm_runtime.fake_provider",
    "qiskit_aer",
)


@runtime_checkable
class HasBackend(Protocol):
    @property
    def backend(self) -> Any: ...


@runtime_checkable
class HasName(Protocol):
    @property
    def name(self) -> Any: ...


@runtime_checkable
class HasSimulatorFlag(Protocol):
    @property
    def simulator(self) -> Any: ...


@dataclass(frozen=True)
class Setup:
    """What a sampler does with the circuits that it receives now."""

    backend: str | None
    result_kind: str
    options: dict[str, Any] | None
    """Canonical options, or None if they are not known."""
    is_free: Callable[[str, int], bool]
    """Whether the backend says that a gate takes no time on a qubit."""
    problem: str | None
    """Why the results of this sampler cannot be reused, or None if they can."""


def class_path(value: object) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def canonical_text(options: Mapping[str, Any]) -> str:
    """Text that is equal for equal options only: `1`, `1.0` and `true` all differ."""
    return json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False)


def is_unset(value: object) -> bool:
    """The option is left to the provider, whose choice is not known here."""
    return value is None or type(value).__qualname__ == "UnsetType"


def is_plain(value: object) -> bool:
    return type(value) in (bool, int, str) or (
        type(value) is float and math.isfinite(value)
    )


def _leaves(options: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in options.items():
        path = f"{prefix}{name}"
        if isinstance(value, dict) and value and path not in UNSUPPORTED_OPTIONS:
            yield from _leaves(value, f"{path}.")
        else:
            yield path, value


def _ibm_options(options: Mapping[str, Any]) -> dict[str, Any] | str:
    """The relevant options that are set, or the reason why they are not known."""
    relevant: dict[str, Any] = {}
    for path, value in _leaves(options):
        if path in IGNORED_OPTIONS:
            continue
        if path in UNSUPPORTED_OPTIONS:
            if not is_unset(value) and value != {}:
                return f"the option {path} is set"
        elif path not in RELEVANT_OPTIONS:
            return f"the option {path} is unknown to this version of openshots"
        elif not is_unset(value):
            if not is_plain(value):
                return f"the option {path} has an unexpected value"
            relevant[path] = value
    return relevant


def _declared_options(options: Mapping[str, Any]) -> dict[str, Any]:
    if any(type(k) is not str or not is_plain(v) for k, v in options.items()):
        raise ValueError(
            "options must map names to booleans, numbers or strings; "
            "leave out the options that are not set"
        )
    return dict(options)


def read_options(
    sampler: object, declared: Mapping[str, Any] | None = None
) -> dict[str, Any] | str:
    """Canonical form of the options of a sampler, or the reason why there is none.

    Only the options that are set are listed: a missing one was left to the provider.
    `declared` states the options of a sampler that this module cannot read.
    """
    path = class_path(sampler)
    if path not in IBM_SERVER_SIDE | IBM_CLIENT_SIDE:
        if declared is None:
            return f"the options of {path} cannot be read; declare them with options="
        return {
            "scheme": OPTIONS_SCHEME,
            "sampler": "declared",
            "options": _declared_options(declared),
        }
    if declared is not None:
        raise ValueError(f"the options of {path} are read from it, not declared")
    ibm_sampler: Any = sampler
    if path in IBM_SERVER_SIDE:
        kind, values = "server-side", asdict(ibm_sampler.options)
    else:
        kind, values = "client-side", ibm_sampler.options.model_dump()
    options = _ibm_options(values)
    if isinstance(options, str):
        return options
    canonical = {
        "scheme": OPTIONS_SCHEME,
        "sampler": f"qiskit-ibm-runtime/{kind}",
        "options": options,
    }
    backend = ibm_sampler.backend()
    if class_path(backend) == IBM_BACKEND:
        # Settings of the loaded backend, which its jobs inherit.
        settings = {
            "calibration_id": backend.calibration_id,
            "use_fractional_gates": backend.options.use_fractional_gates,
        }
        canonical["backend"] = {k: v for k, v in settings.items() if v is not None}
    return canonical


def find_backend(sampler: object) -> Any | None:
    if not isinstance(sampler, HasBackend):
        return None
    return sampler.backend() if callable(sampler.backend) else sampler.backend


def name_of_backend(backend: object) -> str | None:
    """Name of a backend, which can be given as its name."""
    if isinstance(backend, str):
        return backend or None
    if not isinstance(backend, HasName):
        return None
    name = backend.name() if callable(backend.name) else backend.name
    return name if isinstance(name, str) and name else None


def _result_kind(sampler: object, backend: Any, name: str | None) -> str:
    """Kind of counts that a sampler returns, as far as it can be established."""
    if isinstance(sampler, StatevectorSampler) or type(backend).__module__.startswith(
        SIMULATOR_MODULES
    ):
        return "simulation_counts"
    if class_path(backend) == IBM_BACKEND:
        if backend.configuration().simulator:
            return "simulation_counts"
        # Mock devices return random numbers.
        mock = name is not None and name.startswith("mock_")
        return "generated_counts" if mock else "hardware_counts"
    if isinstance(backend, HasSimulatorFlag):
        if backend.simulator is True:
            return "simulation_counts"
        if backend.simulator is False:
            return "hardware_counts"
    return "unknown_counts"


def free_gates(backend: object) -> Callable[[str, int], bool]:
    """Test whether a gate takes no time on a qubit, according to a backend's target.

    A duration that is not given is not zero.
    """

    def is_free(name: str, qubit: int) -> bool:
        if not isinstance(backend, BackendV2):
            return False
        target: Target | None = backend.target
        if target is None or name not in target:
            return False
        properties = target[name].get((qubit,))
        return properties is not None and properties.duration == 0

    return is_free


def inspect_sampler(
    sampler: object,
    *,
    backend_name: str | None = None,
    result_kind: str | None = None,
    declared: Mapping[str, Any] | None = None,
) -> Setup:
    """Describe a sampler. The keywords state what cannot be read from it."""
    backend = find_backend(sampler)
    name = backend_name or name_of_backend(backend)
    kind = result_kind or _result_kind(sampler, backend, name)
    options = read_options(sampler, declared)
    problem = None
    if kind != "hardware_counts":
        problem = f"they are {kind}, not hardware_counts"
    elif name is None or name == "unknown":
        problem = "the name of the backend is unknown"
    elif isinstance(options, str):
        problem = options
    elif options["options"].get("execution.meas_type", "classified") != "classified":
        problem = "they are not classified measurements"
    return Setup(
        backend=name,
        result_kind=kind,
        options=None if isinstance(options, str) else options,
        is_free=free_gates(backend),
        problem=problem,
    )
