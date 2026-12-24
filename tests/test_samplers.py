import copy
from dataclasses import asdict, field
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic.dataclasses import dataclass as pydantic_dataclass
from qiskit.circuit.library import CZGate, RZGate
from qiskit.primitives import (
    BackendSamplerV2,
    BaseSamplerV1,
    BaseSamplerV2,
    StatevectorSampler,
)
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import InstructionProperties, Target
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_ibm_runtime.options import SamplerOptions

from openshots.samplers import (
    IBM_CLIENT_SIDE,
    IGNORED_OPTIONS,
    RELEVANT_OPTIONS,
    UNSUPPORTED_OPTIONS,
    _leaves,
    canonical_text,
    class_path,
    free_gates,
    inspect_sampler,
    read_options,
)

BACKEND = FakeManilaV2()
SENDS_DEFAULTS = class_path(SamplerV2(BACKEND)) in IBM_CLIENT_SIDE
"""Newer versions of the runtime replace the options that are not set by their own
defaults, and send them. There, leaving an option out is the same as giving this value."""
provider_defaults = pytest.mark.skipif(
    SENDS_DEFAULTS, reason="this version of qiskit-ibm-runtime sends its own defaults"
)


def values(sampler: Any) -> dict[str, Any]:
    options = sampler.options
    return options.model_dump() if SENDS_DEFAULTS else asdict(options)


def text(options: dict[str, Any] | None = None) -> str:
    """Canonical text of the options of a real sampler of qiskit-ibm-runtime."""
    canonical = read_options(SamplerV2(BACKEND, options=options))
    assert isinstance(canonical, dict), canonical
    return canonical_text(canonical)


@provider_defaults
def test_canonical_form_lists_the_options_that_are_set():
    options = {
        "dynamical_decoupling": {"enable": True, "sequence_type": "XY4"},
        "execution": {"rep_delay": 0.00025},
    }
    assert read_options(SamplerV2(BACKEND, options=options)) == {
        "scheme": "sampler-options-v1",
        "sampler": "qiskit-ibm-runtime/server-side",
        "options": {
            "_VERSION": 2,
            "dynamical_decoupling.enable": True,
            "dynamical_decoupling.sequence_type": "XY4",
            "execution.rep_delay": 0.00025,
        },
    }


def test_every_option_of_the_installed_runtime_is_classified():
    # If this fails after an upgrade of qiskit-ibm-runtime, decide for each new option
    # whether it can change the measured distribution, and add it to one of the lists.
    paths = {path for path, _ in _leaves(values(SamplerV2(BACKEND)))}
    assert paths <= RELEVANT_OPTIONS | IGNORED_OPTIONS | UNSUPPORTED_OPTIONS
    assert not RELEVANT_OPTIONS & IGNORED_OPTIONS
    assert not RELEVANT_OPTIONS & UNSUPPORTED_OPTIONS
    assert not IGNORED_OPTIONS & UNSUPPORTED_OPTIONS


@pytest.mark.parametrize(
    "section, name, choices",
    [
        ("dynamical_decoupling", "enable", (False, True)),
        ("dynamical_decoupling", "sequence_type", ("XX", "XpXm", "XY4")),
        ("dynamical_decoupling", "extra_slack_distribution", ("middle", "edges")),
        ("dynamical_decoupling", "scheduling_method", ("alap", "asap")),
        ("dynamical_decoupling", "skip_reset_qubits", (False, True)),
        ("twirling", "enable_gates", (False, True)),
        ("twirling", "enable_measure", (False, True)),
        ("twirling", "num_randomizations", ("auto", 1, 32)),
        ("twirling", "shots_per_randomization", ("auto", 1, 64)),
        ("twirling", "strategy", ("active", "active-accum", "active-circuit", "all")),
        ("execution", "init_qubits", (False, True)),
        ("execution", "rep_delay", (0.0001, 0.00025)),
        ("execution", "meas_type", ("classified", "kerneled", "avg_kerneled")),
    ],
)
def test_relevant_options_must_be_equal(section, name, choices):
    texts = [text({section: {name: value}}) for value in choices]
    assert len(set(texts)) == len(texts)
    assert texts == [text({section: {name: value}}) for value in choices]
    # Leaving an option out is not the same as giving any value, even the default one.
    assert SENDS_DEFAULTS or text() not in texts


@pytest.mark.parametrize(
    "options",
    [
        {"default_shots": 123},
        {"max_execution_time": 60},
        {"environment": {"log_level": "DEBUG", "job_tags": ["mine"], "private": True}},
    ],
)
def test_ignored_options_do_not_matter(options):
    assert text(options) == text()


@pytest.mark.parametrize(
    "options, path",
    [
        ({"experimental": {"image": "runtime:1"}}, "experimental"),
        ({"experimental": {"execution": {"fast": True}}}, "experimental"),
        ({"simulator": {"seed_simulator": 1}}, "simulator.seed_simulator"),
        pytest.param(
            {"simulator": {"noise_model": {"errors": []}}},
            "simulator.noise_model",
            marks=provider_defaults,
        ),
        pytest.param(
            {"simulator": {"basis_gates": ["cx"]}},
            "simulator.basis_gates",
            marks=provider_defaults,
        ),
    ],
)
def test_options_that_cannot_be_compared_prevent_reuse(options, path):
    sampler = SamplerV2(BACKEND, options=options)
    assert read_options(sampler) == f"the option {path} is set"
    setup = inspect_sampler(sampler, result_kind="hardware_counts")
    assert setup.options is None and setup.problem is not None


@provider_defaults
@pytest.mark.parametrize("value", [None, False, "new"])
def test_unknown_option_of_a_newer_runtime_prevents_reuse(value):
    @pydantic_dataclass
    class Section:
        turbo: Any = value

    @pydantic_dataclass
    class NewerOptions(SamplerOptions):
        future: Section = field(default_factory=Section)

    sampler = SamplerV2(BACKEND)
    sampler._options = NewerOptions()  # pyright: ignore[reportAbstractUsage]
    # Even if it is not set: what the provider does then may depend on the version.
    problem = read_options(sampler)
    assert isinstance(problem, str) and "future.turbo is unknown" in problem


@provider_defaults
def test_other_version_of_the_option_schema_does_not_match():
    sampler = SamplerV2(BACKEND)
    assert values(sampler)["_VERSION"] == 2
    options = read_options(sampler)
    assert isinstance(options, dict) and options["options"] == {"_VERSION": 2}


def test_client_side_sampler_of_newer_runtimes():
    # The locked version of qiskit-ibm-runtime does not have this class.
    dumped = {
        "default_shots": 4096,
        "dynamical_decoupling": {"enable": False, "sequence_type": "XX"},
        "twirling": {"enable_gates": None, "group": "pauli"},
        "execution": {"init_qubits": True, "rep_delay": None, "stretch_values": False},
        "simulator": {"angle_decimals": 5, "layer_noise_model": None},
        "experimental": {},
        "environment": {"image": None, "job_tags": []},
    }

    class Sampler:
        options = SimpleNamespace(model_dump=lambda: copy.deepcopy(dumped))

        def backend(self):
            return BACKEND

    Sampler.__module__ = "qiskit_ibm_runtime.executor_sampler.sampler"
    Sampler.__qualname__ = "Sampler"
    canonical = read_options(Sampler())
    assert isinstance(canonical, dict)
    assert canonical["sampler"] == "qiskit-ibm-runtime/client-side"
    assert canonical["options"] == {
        "dynamical_decoupling.enable": False,
        "dynamical_decoupling.sequence_type": "XX",
        "twirling.group": "pauli",
        "execution.init_qubits": True,
    }
    dumped["environment"]["image"] = "runtime:2"
    assert read_options(Sampler()) == "the option environment.image is set"


class V1Sampler(BaseSamplerV1):
    """Sampler of the older interface, for which Qiskit has no implementation left."""

    def _run(self, circuits, parameter_values, **run_options):
        raise AssertionError("not called")


class SubclassedSampler(SamplerV2):
    """Could do anything with the options and the results."""


@pytest.mark.parametrize(
    "sampler",
    [
        V1Sampler(options={"resilience_level": 1}),
        BackendSamplerV2(backend=GenericBackendV2(2)),
        StatevectorSampler(),
        SubclassedSampler(BACKEND),
        SimpleNamespace(options=SamplerOptions(), run=None),
        object(),
    ],
)
def test_unreadable_samplers_have_no_known_options(sampler):
    assert "cannot be read" in read_options(sampler)
    setup = inspect_sampler(
        sampler, backend_name="device", result_kind="hardware_counts"
    )
    assert setup.options is None
    assert setup.problem is not None and "cannot be read" in setup.problem


def test_declared_options():
    sampler = V1Sampler()
    declared = read_options(sampler, {"mitigation": 1})
    assert declared == {
        "scheme": "sampler-options-v1",
        "sampler": "declared",
        "options": {"mitigation": 1},
    }
    texts = set()
    for value in (1, 1.0, True, "1"):
        options = read_options(sampler, {"mitigation": value})
        assert isinstance(options, dict)
        texts.add(canonical_text(options))
    assert len(texts) == 4
    invalid_options: list[Any] = [
        {"a": None},
        {"a": float("nan")},
        {"a": [1]},
        {1: 1},
    ]
    for invalid in invalid_options:
        with pytest.raises(ValueError, match="options must map"):
            read_options(sampler, invalid)
    with pytest.raises(ValueError, match="read from it"):
        read_options(SamplerV2(BACKEND), {})


class IBMBackend:
    """Stand-in for a real device, which needs an account to be loaded."""

    def __init__(self, name="ibm_test", simulator=False, calibration=None, rzz=False):
        self.name = name
        self.calibration_id = calibration
        self.options = SimpleNamespace(use_fractional_gates=rzz)
        self.simulator_flag = simulator

    def configuration(self):
        return SimpleNamespace(simulator=self.simulator_flag)


IBMBackend.__module__ = "qiskit_ibm_runtime.ibm_backend"


def ibm_sampler(**settings) -> SamplerV2:
    sampler = SamplerV2(BACKEND)
    sampler._backend = IBMBackend(**settings)  # pyright: ignore[reportAttributeAccessIssue]
    return sampler


def test_settings_of_the_loaded_backend_must_be_equal():
    texts = set()
    for settings in ({}, {"calibration": "a"}, {"calibration": "b"}, {"rzz": True}):
        setup = inspect_sampler(ibm_sampler(**settings))
        assert setup.problem is None and setup.options is not None
        assert setup.backend == "ibm_test" and setup.result_kind == "hardware_counts"
        texts.add(canonical_text(setup.options))
    assert len(texts) == 4


@pytest.mark.parametrize(
    "sampler, kind",
    [
        (StatevectorSampler(), "simulation_counts"),
        (SamplerV2(BACKEND), "simulation_counts"),
        (BackendSamplerV2(backend=GenericBackendV2(2)), "simulation_counts"),
        (ibm_sampler(simulator=True), "simulation_counts"),
        # Mock devices of the provider answer with random numbers.
        (ibm_sampler(name="mock_test"), "generated_counts"),
        (ibm_sampler(), "hardware_counts"),
        (SimpleNamespace(), "unknown_counts"),
        (SimpleNamespace(backend=SimpleNamespace(name="x")), "unknown_counts"),
        (
            SimpleNamespace(backend=SimpleNamespace(name="x", simulator=True)),
            "simulation_counts",
        ),
        (
            SimpleNamespace(backend=lambda: SimpleNamespace(name="x", simulator=False)),
            "hardware_counts",
        ),
    ],
)
def test_only_hardware_is_called_hardware(sampler, kind):
    setup = inspect_sampler(sampler)
    assert setup.result_kind == kind
    if kind != "hardware_counts":
        assert setup.problem is not None and kind in setup.problem


def test_missing_backend_name_and_raw_measurements_prevent_reuse():
    class Sampler(BaseSamplerV2):
        def run(self, pubs, *, shots=None):
            raise AssertionError("not called")

    setup = inspect_sampler(Sampler(), result_kind="hardware_counts", declared={})
    assert setup.problem == "the name of the backend is unknown"
    sampler = ibm_sampler()
    sampler.options.execution.meas_type = "kerneled"  # pyright: ignore[reportAttributeAccessIssue]
    assert inspect_sampler(sampler).problem == "they are not classified measurements"


def test_free_gates_come_from_the_target():
    is_free = free_gates(BACKEND)
    assert is_free("rz", 0) and is_free("rz", 4)
    assert not is_free("sx", 0)
    assert not is_free("rz", 5)  # no such qubit
    assert not is_free("p", 0)  # not an instruction of the device
    assert not free_gates("ibm_test")("rz", 0)

    backend = GenericBackendV2(3)
    target = Target(num_qubits=3)
    target.add_instruction(
        RZGate(0.5),
        {
            (0,): InstructionProperties(duration=1e-9),
            (1,): InstructionProperties(),
            (2,): None,
        },
    )
    target.add_instruction(CZGate(), name="cz")
    backend._target = target
    # A duration that is unknown is not zero.
    assert not any(free_gates(backend)("rz", qubit) for qubit in range(3))
    assert not free_gates(backend)("cz", 0)
