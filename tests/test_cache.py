import logging
import multiprocessing
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import httpx
import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit.primitives import (
    BaseSamplerV1,
    BitArray,
    DataBin,
    SamplerPubResult,
    StatevectorSampler,
)
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.providers import JobStatus
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from openshots import AuthenticationError, OSRClient
from openshots.cache import CachedJob, CachedResult, SamplerCache, _joint_counts
from openshots.local import LocalStore, LocalStoreError
from tests.stand_ins import ACCOUNT, KEY, Device, FakeServer, cache, counts
from tests.test_samplers import IBMBackend


def circuit(angle: float = 1.0) -> QuantumCircuit:
    q = QuantumRegister(2, "q")
    a = ClassicalRegister(1, "alpha")
    b = ClassicalRegister(1, "beta")
    qc = QuantumCircuit(q, a, b)
    qc.rx(angle, 0)
    qc.cx(0, 1)
    qc.measure(0, a)
    qc.measure(1, b)
    return qc


def renamed(angle: float = 1.0) -> QuantumCircuit:
    """The same circuit with other registers, and results in another order."""
    qc = QuantumCircuit(QuantumRegister(2, "wires"), ClassicalRegister(2, "bits"))
    qc.rx(angle, 0)
    qc.cx(0, 1)
    qc.measure(1, 0)
    qc.measure(0, 1)
    return qc


def sweep(shape: tuple[int, ...] = (2, 3)) -> SamplerPub:
    theta = Parameter("theta")
    qc = QuantumCircuit(1, 1)
    qc.rx(theta, 0)
    qc.measure(0, 0)
    values = np.linspace(0.5, 2.5, int(np.prod(shape))).reshape(shape)
    return SamplerPub.coerce((qc, {theta: values}), 100)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record and refuse any request, whatever client sends it."""
    requests: list[str] = []

    def refuse(self, request: httpx.Request):
        requests.append(str(request.url))
        raise httpx.ConnectError("no network in this test")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setenv("OSR_SERVER_URL", "http://public.example")
    return requests


# The problems that this cache must not have.


def ibm_sampler(backend=None, **options) -> SamplerV2:
    """The real class with real options, but its jobs run on a stand-in.

    An account is needed to load a real device, so that it is replaced as well.
    """
    sampler = SamplerV2(FakeManilaV2(), options=options)
    sampler._backend = backend or IBMBackend()  # pyright: ignore[reportAttributeAccessIssue]
    sampler.run = Device().run  # pyright: ignore[reportAttributeAccessIssue]
    return sampler


def test_results_measured_with_other_options_are_not_reused():
    qc = transpile(circuit(), FakeManilaV2())
    decoupled = {"dynamical_decoupling": {"enable": True}}
    twirled = {"twirling": {"enable_gates": True, "enable_measure": True}}
    spaced = {"execution": {"rep_delay": 0.0005}}
    for reused in (False, True):
        for options in ({}, decoupled, twirled, spaced):
            job = SamplerCache(ibm_sampler(**options)).run(qc)
            job.result()
            assert job.from_cache == reused


def test_repeated_requests_do_not_return_the_same_shots():
    device = Device()
    first = cache(device)
    first.run(circuit(), shots=3000).result()
    again = cache(device)
    jobs = [again.run(circuit(), shots=1000) for _ in range(5)]
    assert [job.from_cache for job in jobs] == [True, True, True, False, False]
    assert len(device.calls) == 3
    # The first three are the whole stored run, each shot once.
    served = [job.result()[0].metadata["osr"]["runs"][0] for job in jobs[:3]]
    assert [[run["shots"] for run in runs] for runs in served] == [
        [[0, 1000]],
        [[1000, 2000]],
        [[2000, 3000]],
    ]
    total = Counter[int]()
    for job in jobs[:3]:
        total.update(counts(circuit(), job))
    assert total == counts(circuit(), cache(device).run(circuit(), shots=3000))


def test_data_of_a_server_is_only_used_if_the_server_is_given(no_network, tmp_path):
    server = FakeServer()
    private = LocalStore(tmp_path / "publisher.sqlite3")
    publisher = cache(Device(), server.client(), upload=True, store=private)
    publisher.run(circuit()).result()
    assert no_network == []  # the fake server answers in memory

    device = Device()
    sampler = cache(device)
    assert sampler.osr_client is None
    job = sampler.run(circuit())
    job.result()
    assert not job.from_cache and len(device.calls) == 1
    assert no_network == []


def test_nothing_is_uploaded_by_default():
    server = FakeServer()
    sampler = cache(Device(), server.client())
    for _ in range(3):
        sampler.run(circuit()).result()
    assert set(server.paths) == {"GET collections"}
    with pytest.raises(ValueError, match="needs a client with an API key"):
        cache(Device(), upload=True)


@pytest.mark.parametrize("private", [False, True])
def test_all_that_is_uploaded_is_public_or_private(private):
    server = FakeServer()
    sampler = cache(Device(), server.client(), upload=True, private=private)
    sampler.run([circuit(), renamed()]).result()
    server.client().store_shot(
        {"00": 1},
        backend="device",
        circuit=circuit(),
        n_qubits=2,
        private=private,
        idempotency_key="shot",
    )
    stored = [r for r in server.requests if r.method == "POST"]
    stored = [r for r in stored if not r.url.path.endswith("/finalize")]
    kinds = {request.url.path for request in stored}
    assert kinds == {"/artifacts", "/circuits", "/executions", "/uploads"}
    choices = {request.url.params.get("private") for request in stored}
    assert choices == {"true" if private else None}
    with pytest.raises(ValueError, match="what upload=True stores"):
        cache(Device(), server.client(), private=True)


def test_renaming_and_reordering_do_not_cause_a_miss():
    device = Device()
    original = cache(device).run(circuit(), shots=500)
    expected = counts(circuit(), original)
    job = cache(device).run(renamed(), shots=500)
    assert job.from_cache
    swapped = {0: 0, 1: 2, 2: 1, 3: 3}
    assert counts(renamed(), job) == {
        swapped[k]: n for k, n in sorted(expected.items(), key=lambda i: swapped[i[0]])
    }
    assert list(job.result()[0].data) == ["bits"]
    assert not cache(device, match="exact").run(renamed(), shots=500).from_cache


# Repeated requests and replays.


def script(sampler: SamplerCache) -> list[Any]:
    """Requests of all kinds. Returns whether they were reused, and their results."""
    one, two = circuit(), circuit(2.0)
    jobs = []
    for pubs, shots in (
        ([one], 100),
        ([one, two], 100),
        ([one, one, one], 60),
        ([renamed()], 100),
        ([sweep()], 1),
        ([sweep((3,)), two], 50),
        ([one], 400),
        ([one], 10),
    ):
        job = sampler.run(pubs, shots=shots)
        jobs.append((job.from_cache, [bits(result) for result in job.result()]))
    return jobs


def bits(result) -> dict[str, list]:
    return {name: histogram(data) for name, data in result.data.items()}


def histogram(data) -> list:
    """Counts of each point of a register, whatever the order of the shots."""
    return [sorted(data.get_int_counts(i).items()) for i in np.ndindex(data.shape)]


def test_a_script_that_is_run_again_replays_every_result():
    device = Device()
    first = script(cache(device))
    assert not any(reused for reused, _ in first)
    executions = len(device.calls)
    for _ in range(2):
        again = script(cache(device))
        assert all(reused for reused, _ in again)
        assert [result for _, result in again] == [result for _, result in first]
    assert len(device.calls) == executions

    # Results stored later by other scripts change nothing.
    other = cache(device)
    for shots in (1000, 50, 5000):
        while other.run([circuit(), circuit(2.0)], shots=shots).from_cache:
            pass
        other.run([circuit(), circuit(2.0)], shots=shots).result()
    executions = len(device.calls)
    again = script(cache(device))
    assert [result for _, result in again] == [result for _, result in first]
    assert len(device.calls) == executions


def test_batch_with_one_miss_runs_everything_and_uses_nothing():
    device = Device()
    cache(device).run(circuit(), shots=100).result()
    sampler = cache(device)
    expected = counts(circuit(), cache(device).run(circuit(), shots=100))
    batch = sampler.run([circuit(), circuit(2.0)], shots=100)
    assert not batch.from_cache and len(device.calls[-1]) == 2
    # The batch was not retrieved yet: its results are not stored.
    job = sampler.run(circuit(), shots=100)
    assert job.from_cache and counts(circuit(), job) == expected


def test_requests_for_the_same_circuit_in_one_call_are_disjoint():
    device = Device()
    cache(device).run(circuit(), shots=300).result()
    assert not cache(device).run([circuit()] * 4, shots=100).from_cache
    job = cache(device).run([circuit()] * 3, shots=100)
    assert job.from_cache
    runs = [r.metadata["osr"]["runs"][0][0]["shots"] for r in job.result()]
    assert runs == [[0, 100], [100, 200], [200, 300]]


def test_sweeps_keep_their_shape_and_reuse_each_point():
    device = Device()
    pub = sweep()
    first = cache(device).run([pub]).result()[0].data.c
    again = cache(device).run([pub])
    assert again.from_cache
    data = again.result()[0].data.c
    assert data.shape == (2, 3) and data.num_shots == 100
    assert histogram(data) == histogram(first)
    # One point of the sweep, as a circuit of its own.
    point = pub.circuit.assign_parameters([2.5])
    single = cache(device).run(point, shots=100)
    assert single.from_cache
    assert histogram(single.result()[0].data.c) == histogram(first)[-1:]


def test_origin_of_reused_results_is_stated():
    device = Device()
    cache(device).run(circuit(), shots=70).result()
    cache(device).run([circuit()] * 2, shots=50).result()
    result = cache(device).run(circuit(), shots=150).result()
    assert result.metadata == {"osr_cache": True}
    origin = result[0].metadata["osr"]
    assert origin["reused"] is True and origin["match"] == "physical"
    assert origin["shot_order"] == "reconstructed_from_counts"
    runs = origin["runs"][0]
    assert [(run["shots"], run["run_shots"]) for run in runs] == [
        ([0, 70], 70),
        ([0, 50], 50),
        ([0, 30], 50),
    ]
    for run in runs:
        assert run["server"] is None and run["match"] == "physical"
        assert UUID(run["run_id"]) and run["executed_from"] <= run["executed_to"]
    assert origin["collection_ids"] == [[run["run_id"] for run in runs]]


def test_threads_of_one_object_never_share_shots():
    device = Device()
    cache(device).run(circuit(), shots=2000).result()
    sampler = cache(device)
    with ThreadPoolExecutor(8) as pool:
        jobs = list(pool.map(lambda _: sampler.run(circuit(), shots=100), range(20)))
    ranges = [job.result()[0].metadata["osr"]["runs"][0][0]["shots"] for job in jobs]
    assert sorted(ranges) == [[i, i + 100] for i in range(0, 2000, 100)]


def measure_in_process(path: Path, seed: int) -> list[tuple[bool, dict[int, int]]]:
    sampler = cache(Device(seed=seed), store=LocalStore(path))
    jobs = [sampler.run(circuit(), shots=50) for _ in range(5)]
    return [(job.from_cache, counts(circuit(), job)) for job in jobs]


def test_processes_can_share_the_store(tmp_path):
    path = tmp_path / "shared.sqlite3"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=context) as pool:
        answers = list(pool.map(measure_in_process, [path] * 4, range(4)))
    measured = [n for answer in answers for reused, n in answer if not reused]
    assert LocalStore(path).count() == len(measured) >= 5
    stored = [tuple(n.items()) for n in measured]
    assert all(tuple(n.items()) in stored for answer in answers for _, n in answer)
    # From now on, every process replays the same results.
    replays = [measure_in_process(path, seed) for seed in (8, 9)]
    assert replays[0] == replays[1]
    assert all(reused for reused, _ in replays[0])


# Match levels.


def test_ideal_is_only_used_when_asked():
    device = Device()
    plain = QuantumCircuit(2, 2)
    plain.ry(1.0, 0)
    plain.cx(0, 1)
    folded = plain.copy()
    folded.cx(0, 1)
    folded.cx(0, 1)
    other = plain.copy()
    other.ry(0.1, 1)
    for each in (plain, folded, other):
        each.measure([0, 1], [0, 1])
    expected = counts(folded, cache(device).run(folded, shots=100))
    assert not cache(device).run(plain, shots=100).from_cache
    assert not cache(device, match="ideal").run(other, shots=100).from_cache
    sampler = cache(device, match="ideal")
    job = sampler.run(plain, shots=100)
    assert job.from_cache and counts(plain, job) == expected
    origin = job.result()[0].metadata["osr"]
    assert origin["match"] == "ideal" and origin["runs"][0][0]["match"] == "ideal"
    miss = sampler.run(plain, shots=100)
    assert not miss.from_cache
    miss.result()
    # The first run is still used first, then the one that has just been stored.
    sampler = cache(device, match="ideal")
    assert counts(plain, sampler.run(plain, shots=100)) == expected
    job = sampler.run(plain, shots=100)
    assert counts(plain, job) == counts(plain, miss)
    assert job.result()[0].metadata["osr"]["runs"][0][0]["match"] == "physical"


def test_ideal_keeps_the_place_of_results():
    device = Device()
    original = counts(circuit(), cache(device).run(circuit(), shots=200))
    job = cache(device, match="ideal").run(renamed(), shots=200)
    assert job.from_cache
    assert counts(renamed(), job) == original  # only 00 and 11 are possible
    lopsided = QuantumCircuit(2, 2)
    lopsided.x(0)
    lopsided.measure([0, 1], [0, 1])
    crossed = QuantumCircuit(2, 2)
    crossed.x(0)
    crossed.measure([0, 1], [1, 0])
    cache(device).run(lopsided, shots=10).result()
    job = cache(device, match="ideal").run(crossed, shots=10)
    assert job.from_cache and counts(crossed, job) == {2: 10}


def test_circuits_without_a_physical_form_are_matched_exactly():
    device = Device()
    qc = QuantumCircuit(1, 1)
    qc.append(circuit_gate(), [0])
    qc.measure(0, 0)
    cache(device).run(qc, shots=10).result()
    for match in ("exact", "physical", "ideal"):
        job = cache(device, match=match).run(qc.copy(), shots=10)
        assert job.from_cache
        assert job.result()[0].metadata["osr"]["runs"][0][0]["match"] == "exact"
    named = QuantumCircuit(QuantumRegister(1, "z"), ClassicalRegister(1, "c"))
    named.append(circuit_gate(), [0])
    named.measure(0, 0)
    assert not cache(device).run(named, shots=10).from_cache


def circuit_gate():
    inner = QuantumCircuit(1, name="custom")
    inner.h(0)
    return inner.to_gate()


# Conditions on what is reused.


def test_other_backends_and_widths_are_not_reused():
    cache(Device()).run(circuit()).result()
    assert cache(Device()).run(circuit()).from_cache
    assert not cache(Device(name="other")).run(circuit()).from_cache
    wide = circuit()
    wide.add_register(ClassicalRegister(1, "extra"))
    assert not cache(Device()).run(wide).from_cache


@pytest.mark.parametrize(
    "sampler, settings, reason",
    [
        (StatevectorSampler(seed=1), {"_backend_name": "sv"}, "simulation_counts"),
        (Device(simulator=True), {"options": {}}, "simulation_counts"),
        (Device(simulator=None), {"options": {}}, "unknown_counts"),
        (Device(), {}, "cannot be read"),
        (ibm_sampler(FakeManilaV2()), {}, "simulation_counts"),
    ],
)
def test_unsuitable_samplers_always_run(sampler, settings, reason, caplog):
    qc = transpile(circuit(), FakeManilaV2())
    wrapped = SamplerCache(sampler, **settings)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            job = wrapped.run(qc, shots=20)
            assert not job.from_cache
            assert sum(counts(qc, job).values()) == 20
    assert LocalStore().count() == 0
    messages = [r.message for r in caplog.records if r.name == "openshots.cache"]
    assert len(messages) == 1 and reason in messages[0]


def test_declared_kind_allows_reuse_of_an_unknown_device():
    device = Device(simulator=None)
    for reused in (False, True):
        job = cache(device, result_kind="hardware_counts").run(circuit())
        job.result()
        assert job.from_cache == reused
    assert not cache(device).run(circuit()).from_cache


def test_other_run_options_always_run_and_are_not_recorded(caplog):
    device = Device()
    cache(device).run(circuit()).result()
    server = FakeServer()
    sampler = cache(device, server.client(), upload=True)
    job = sampler.run(circuit(), dry_run=True)
    job.result()
    assert not job.from_cache and LocalStore().count() == 1
    assert server.requests == []
    assert "other run options (dry_run)" in caplog.text


def test_time_limits():
    device = Device()
    cache(device).run(circuit()).result()
    past, future = "2020-01-01T00:00:00Z", "2100-01-01T00:00:00Z"
    assert cache(device, executed_after=past).run(circuit()).from_cache
    assert cache(device, executed_before=future).run(circuit()).from_cache
    assert not cache(device, executed_after=future).run(circuit()).from_cache
    assert not cache(device, executed_before=past).run(circuit()).from_cache
    assert not cache(device, calibration_id=str(UUID(int=1))).run(circuit()).from_cache
    for invalid in ("2020-01-01T00:00:00", "yesterday"):
        with pytest.raises(ValueError):
            cache(device, executed_after=invalid)
    with pytest.raises(ValueError, match="match must be"):
        cache(device, match="close")


def test_storing_can_be_turned_off():
    device = Device()
    cache(device, auto_store=False).run(circuit()).result()
    assert LocalStore().count() == 0
    cache(device).run(circuit()).result()
    assert cache(device, auto_store=False).run(circuit()).from_cache


def test_damaged_store_is_an_error_but_never_loses_a_result(caplog):
    device = Device()
    sampler = cache(device)
    job = sampler.run(circuit(), shots=10)
    store = LocalStore()
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_bytes(b"damaged" * 1000)
    assert sum(counts(circuit(), job).values()) == 10
    assert "could not record this result" in caplog.text
    with pytest.raises(LocalStoreError, match="Delete this file"):
        sampler.run(circuit(), shots=10)


# Servers.


def published(server: FakeServer, tmp_path: Path, qc: QuantumCircuit, **settings):
    """Publish 100 shots from another machine."""
    store = LocalStore(tmp_path / "publisher.sqlite3")
    device = Device(seed=5)
    sampler = cache(device, server.client(), upload=True, store=store, **settings)
    return counts(qc, sampler.run(qc, shots=100))


@pytest.mark.parametrize("match", ["exact", "physical", "ideal"])
def test_published_runs_are_reused_and_replayed_without_the_server(match, tmp_path):
    server = FakeServer()
    expected = published(server, tmp_path, circuit())
    record = server.collections()[0]
    assert record["result_kind"] == "hardware_counts"
    assert record["sampler_options"]["sampler"] == "declared"
    device = Device()
    client = server.client()
    job = cache(device, client, match=match).run(circuit(), shots=100)
    assert job.from_cache and counts(circuit(), job) == expected
    origin = job.result()[0].metadata["osr"]
    assert origin["collection_ids"] == [[record["id"]]]
    assert origin["runs"][0][0]["server"] == "https://fake"
    server.requests.clear()
    job = cache(device, client, match=match).run(circuit(), shots=100)
    assert job.from_cache and counts(circuit(), job) == expected
    assert server.requests == []
    # Without the server, its data is not used, even if it was copied before.
    assert not cache(device, match=match).run(circuit(), shots=100).from_cache


def test_circuits_of_one_call_can_share_a_published_run(tmp_path):
    server = FakeServer()
    published(server, tmp_path, circuit())
    folded = circuit()
    folded.data.insert(1, folded.data[1])
    folded.data.insert(1, folded.data[1])
    sampler = cache(Device(), server.client(), match="ideal")
    assert not sampler.run([circuit(), folded], shots=51).from_cache
    job = sampler.run([circuit(), folded], shots=50)
    assert job.from_cache
    runs = [result.metadata["osr"]["runs"][0][0] for result in job.result()]
    assert runs[0]["run_id"] == runs[1]["run_id"]
    assert [run["shots"] for run in runs] == [[0, 50], [50, 100]]


def test_own_published_runs_are_not_counted_twice():
    server = FakeServer()
    device = Device()
    cache(device, server.client(), upload=True).run(circuit(), shots=100).result()
    assert len(server.collections()) == 1
    sampler = cache(device, server.client())
    assert not sampler.run(circuit(), shots=101).from_cache
    assert sampler.run(circuit(), shots=100).from_cache
    assert not sampler.run(circuit(), shots=1).from_cache


def test_published_runs_complete_the_local_ones(tmp_path):
    server = FakeServer()
    published(server, tmp_path, renamed())
    device = Device()
    cache(device).run(circuit(), shots=30).result()
    job = cache(device, server.client()).run(circuit(), shots=130)
    assert job.from_cache
    runs = job.result()[0].metadata["osr"]["runs"][0]
    assert [run["server"] for run in runs] == [None, "https://fake"]
    # Not enough runs: nothing is copied, and the sampler runs.
    assert not cache(device, server.client()).run(circuit(), shots=131).from_cache


def test_exact_and_ideal_matches_on_a_server(tmp_path):
    server = FakeServer()
    folded = circuit()
    folded.data.insert(1, folded.data[1])
    folded.data.insert(1, folded.data[1])
    published(server, tmp_path, folded)
    for match, reused in (("exact", False), ("physical", False), ("ideal", True)):
        sampler = cache(Device(), server.client(), match=match)
        assert sampler.run(circuit(), shots=100).from_cache == reused


def flip_hash(path, item):
    if path == "circuits":
        item["circuit_hash"] = "0" * 64


def other_claim(path, item):
    if path == "collections":
        item["circuit_hash"] = "0" * 64


def other_circuit(path, item):
    if path == "circuits":
        item["fingerprint_artifact_id"] = item["physical"]["artifact_id"]


def other_width(path, item):
    if path == "circuits":
        item["n_clbits"] = 3


def other_form(path, item):
    if path == "circuits":
        item["physical"]["hash"] = "0" * 64


def other_outputs(path, item):
    if path == "circuits":
        item["physical"]["outputs"] = [[0, 0], [0, 1]]


def other_options(path, item):
    if path == "collections":
        item["sampler_options"]["options"] = {"twirling": True}


def unknown_options(path, item):
    if path == "collections":
        item["sampler_options"] = None


def other_backend(path, item):
    if path == "collections":
        item["backend"] = "other"


def other_kind(path, item):
    if path == "collections":
        item["result_kind"] = "simulation_counts"


def too_many_shots(path, item):
    if path == "collections":
        item["shots"] = 10**15


def too_many_entries(path, item):
    if path == "collections":
        item["entries"] = 10**9


def other_total(path, item):
    if path == "collections":
        item["shots"] = 1000


def no_circuit(path, item):
    if path == "collections":
        item["circuit_id"] = None


@pytest.mark.parametrize(
    "tamper",
    [
        flip_hash,
        other_claim,
        other_circuit,
        other_width,
        other_form,
        other_outputs,
        other_options,
        unknown_options,
        other_backend,
        other_kind,
        too_many_shots,
        too_many_entries,
        other_total,
        no_circuit,
    ],
)
def test_inconsistent_data_of_a_server_is_not_used(tamper, tmp_path):
    server = FakeServer()
    published(server, tmp_path, circuit())
    assert (
        cache(Device(), server.client(), store=LocalStore(tmp_path / "x"))
        .run(circuit(), shots=100)
        .from_cache
    )
    server.tamper = tamper
    job = cache(Device(), server.client()).run(circuit(), shots=100)
    assert not job.from_cache
    assert LocalStore().count() == 0


def test_damaged_counts_of_a_server_are_not_used(tmp_path, caplog):
    server = FakeServer()
    published(server, tmp_path, circuit())
    upload = next(iter(server.uploads.values()))
    upload["chunks"][0] = upload["chunks"][0][:-2] + "ff"
    assert not cache(Device(), server.client()).run(circuit(), shots=100).from_cache
    assert "could not use the server https://fake" in caplog.text


def test_lookups_read_a_limited_amount_of_data(tmp_path, monkeypatch, caplog):
    server = FakeServer()
    for i in range(5):
        qc = circuit(0.1 * i)
        published(server, tmp_path / str(i), qc)
    monkeypatch.setattr("openshots.server.MAX_DOWNLOAD", 1)
    sampler = cache(Device(), server.client(), match="ideal")
    assert not sampler.run(circuit(2.0), shots=10).from_cache
    assert server.paths["GET circuits"] == 1
    assert "too much data" in caplog.text


def test_unreachable_server_only_warns(no_network, caplog):
    device = Device()
    sampler = cache(device, OSRClient("https://down.example", api_key=KEY), upload=True)
    job = sampler.run(circuit(), shots=16)
    assert not job.from_cache
    assert job.result() is job.result()
    assert "could not use the server https://down.example" in caplog.text
    assert "could not record this result" in caplog.text
    # The result is stored locally before it is uploaded.
    assert cache(device).run(circuit(), shots=16).from_cache


def test_simulator_results_are_labelled_when_uploaded():
    server = FakeServer()
    sampler = SamplerCache(
        StatevectorSampler(seed=1),
        server.client(),
        _backend_name="statevector",
        upload=True,
    )
    job = sampler.run(circuit(), shots=5)
    job.result()
    record = server.collections()[0]
    assert record["result_kind"] == "simulation_counts"
    assert record["sampler_options"] is None
    assert not sampler.run(circuit(), shots=5).from_cache


# The older sampler interface.


class V1Sampler(BaseSamplerV1):
    backend = Device().backend

    def _run(self, circuits, parameter_values, **run_options):
        result = CachedResult([{0: 0.25, 3: 0.75} for _ in circuits])
        return Mock(result=lambda: result)


def test_v1_samplers_reuse_the_shots_of_v2_samplers():
    theta = Parameter("theta")
    template = QuantumCircuit(2, 2)
    template.ry(theta, 0)
    template.cx(0, 1)
    template.measure([0, 1], [0, 1])
    job = cache(V1Sampler()).run([template], parameter_values=[[0.5]], shots=10)
    assert not job.from_cache
    assert job.result().quasi_dists == [{0: 0.25, 3: 0.75}]
    assert LocalStore().count() == 0  # quasi-probabilities are not shots
    bound = template.assign_parameters([0.5])
    expected = counts(bound, cache(Device()).run(bound, shots=10))
    job = cache(V1Sampler()).run([template], parameter_values=[[0.5]], shots=10)
    assert job.from_cache
    result = job.result()
    assert result.quasi_dists == [{k: n / 10 for k, n in expected.items()}]
    assert result.metadata[0]["reused"] and result.metadata[0]["match"] == "physical"
    assert not SamplerCache(V1Sampler()).run([bound], shots=10).from_cache


def test_v1_quasi_probabilities_are_only_uploaded_when_asked():
    server = FakeServer()
    cache(V1Sampler(), server.client()).run([circuit()]).result()
    assert server.collections() == []


# Jobs and results.


def test_normalization_rejects_wrong_shot_total():
    assert CachedResult.from_counts({"00": 5, "11": 5}).quasi_dists == [
        {0: 0.5, 3: 0.5}
    ]
    with pytest.raises(ValueError):
        CachedResult.from_counts({"00": 5, "11": 5}, 20)


def test_callback_and_job_methods():
    backend = Mock()
    backend.result.return_value = object()
    callback = Mock()
    job = CachedJob(_backend_job=backend, _on_result=callback)
    assert job.result() is job.result()
    callback.assert_called_once()
    with pytest.raises(RuntimeError):
        CachedJob().result()


def test_cached_job_status_and_id_are_stable():
    job = CachedJob(CachedResult.from_counts({"0": 1}), _from_cache=True)
    assert UUID(job.job_id()).version == 4
    assert job.job_id() == job.job_id()
    assert job.done() and job.status() == JobStatus.DONE
    assert not job.cancel()


def test_wide_registers_survive_the_store():
    rng = random.Random(1)
    qc = QuantumCircuit(QuantumRegister(100, "q"), ClassicalRegister(3, "a"))
    qc.add_register(ClassicalRegister(97, "b"))
    chosen = rng.sample(range(100), 40)
    qc.x(chosen)
    qc.measure(range(100), range(100))

    class Wide(Device):
        def run(self, pubs, *, shots: int, **kwargs):
            return Mock(result=lambda: [wide_result(chosen, shots)])

    first = cache(Wide()).run(qc, shots=9)
    first.result()
    again = cache(Wide()).run(qc, shots=9)
    assert again.from_cache
    assert _joint_counts(qc, again.result()[0].data, ()) == {
        sum(1 << i for i in chosen): 9
    }


def wide_result(ones: list[int], shots: int) -> SamplerPubResult:
    state = sum(1 << i for i in ones)
    full = BitArray.from_counts({state: shots}, num_bits=100)
    a, b = full.slice_bits(range(3)), full.slice_bits(range(3, 100))
    return SamplerPubResult(DataBin(a=a, b=b), {})


def test_results_do_not_show_the_order_of_measurement():
    """Reused shots are shuffled. Sorted ones would make a biased prefix."""
    device = Device()
    cache(device).run(circuit(), shots=400).result()
    data = cache(device).run(circuit(), shots=400).result()[0].data.alpha
    text = "".join(data.get_bitstrings())
    assert re.search("01+0", text) and text != "".join(sorted(text))


@pytest.mark.parametrize("state", ["private", "pending"])
def test_private_runs_are_only_reused_with_their_account(state, tmp_path):
    """The local file can be shared by several accounts, for example those of a test."""
    server = FakeServer(state=state)
    published(server, tmp_path, circuit())
    path = tmp_path / "shared.sqlite3"
    first, second = server.client(), server.client(KEY.replace("1", "4"))

    def reuses(client: OSRClient | None) -> bool:
        sampler = cache(Device(), client, store=LocalStore(path))
        return sampler.run(circuit(), shots=10).from_cache

    assert reuses(first)
    # The server lists nothing to the others: only the local copy could answer.
    server.records.clear()
    assert reuses(first)
    assert not reuses(second)
    assert not reuses(server.client(None))
    assert not reuses(None)
    source = cache(Device(), first, store=LocalStore(path)).run(circuit(), shots=10)
    ((run,),) = source.result()[0].metadata["osr"]["runs"]
    assert (run["state"], run["contributor"]) == (state, "someone")
    content = path.read_bytes()
    assert KEY.encode() not in content and KEY[-64:].encode() not in content
    assert ACCOUNT.encode() in content


def test_public_runs_are_reused_with_any_account(tmp_path):
    server = FakeServer()
    published(server, tmp_path, circuit())
    store = LocalStore(tmp_path / "shared.sqlite3")
    sampler = cache(Device(), server.client(), store=store)
    assert sampler.run(circuit(), shots=10).from_cache
    server.records.clear()
    for client in (server.client(KEY.replace("1", "4")), server.client(None)):
        sampler = cache(Device(), client, store=store)
        assert sampler.run(circuit(), shots=10).from_cache


@pytest.mark.parametrize("status", [404, 410])
def test_a_run_whose_circuit_is_gone_does_not_stop_the_lookup(status, tmp_path):
    server = FakeServer()
    published(server, tmp_path / "1", circuit())
    published(server, tmp_path / "2", renamed(), match="exact")
    assert len(server.collections()) == 2
    gone = server.collections()[-1]["circuit_id"]
    answer = server.answer

    def remove(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/circuits/{gone}":
            return httpx.Response(status, json={"error": "gone", "reason": "wrong"})
        return answer(request)

    http = httpx.Client(transport=httpx.MockTransport(remove), base_url="https://fake")
    client = OSRClient("https://fake", _client=http)
    store = LocalStore(tmp_path / "reader.sqlite3")
    sampler = cache(Device(), client, store=store)
    assert sampler.run(circuit(), shots=100).from_cache
    assert not sampler.run(circuit(), shots=1).from_cache


def test_a_wrong_key_stops_before_a_job_is_submitted(httpx_mock):
    httpx_mock.add_response(status_code=401, json={"error": "invalid API key"})
    device = Device()
    sampler = cache(device, OSRClient("https://server.example", api_key=KEY))
    with pytest.raises(AuthenticationError, match="invalid API key"):
        sampler.run(circuit(), shots=10)
    assert device.calls == []


def test_uploading_needs_a_key():
    for client in (None, OSRClient("https://server.example")):
        with pytest.raises(ValueError, match="needs a client with an API key"):
            cache(Device(), client, upload=True)
