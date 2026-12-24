"""A Qiskit sampler that reuses the shots already measured for a circuit."""

import inspect
import json
import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol, get_args, runtime_checkable
from uuid import uuid4

import httpx
import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.primitives import (
    BaseSamplerV2,
    BitArray,
    DataBin,
    PrimitiveResult,
    SamplerPubResult,
)
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.providers import JobStatus

from openshots.circuits import PhysicalForm, physical_form
from openshots.client import OSRClient
from openshots.errors import AuthenticationError
from openshots.ideal import Comparison, Memory, Verdict, ideal_form
from openshots.layouts import bit_order, move_shots, pack, unpack
from openshots.local import LocalStore, UnsavedRuns
from openshots.models import circuit_to_hash
from openshots.replay import Histogram, Slice, draw, plan
from openshots.runs import Match, Query, Run, RunSource
from openshots.samplers import Setup, canonical_text, inspect_sampler
from openshots.server import ServerRuns

log = logging.getLogger(__name__)

type Shots = NDArray[np.uint8]


class SamplerLike(Protocol):
    @property
    def run(self) -> Callable[..., Any]: ...


@runtime_checkable
class HasJobId(Protocol):
    def job_id(self) -> str: ...


@dataclass
class CachedJob:
    _result: Any | None = None
    _backend_job: Any | None = None
    _from_cache: bool = False
    _on_result: Callable | None = None
    _cache_job_id: str = field(default_factory=lambda: str(uuid4()))

    def result(self, *args, **kwargs) -> Any:
        if self._result is None:
            if self._backend_job is None:
                raise RuntimeError("No result available")
            self._result = self._backend_job.result(*args, **kwargs)
            callback, self._on_result = self._on_result, None
            if callback is not None:
                # The result was paid for: no failure to record it may lose it.
                try:
                    callback(self._result)
                except Exception as error:
                    log.warning("OSR could not record this result: %r", error)
        return self._result

    @property
    def from_cache(self) -> bool:
        return self._from_cache

    def __getattr__(self, name: str) -> Any:
        # Providers add their own methods to jobs, which only getattr can forward.
        if self._backend_job is not None:
            return getattr(self._backend_job, name)
        if name == "job_id":
            return lambda: self._cache_job_id
        if name == "status":
            return lambda: JobStatus.DONE
        if name in {"done", "in_final_state"}:
            return lambda: True
        if name in {"running", "cancelled", "cancel"}:
            return lambda: False
        raise AttributeError(name)


@dataclass
class CachedResult:
    quasi_dists: list[dict[int, float]]
    metadata: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_counts(cls, counts: Mapping[str, int], shots: int | None = None):
        total = sum(counts.values())
        if total <= 0 or (shots is not None and shots != total):
            raise ValueError("shots must equal the sum of positive counts")
        if any(type(v) is not int or v <= 0 for v in counts.values()):
            raise ValueError("counts must be positive integers")
        return cls(
            [{int(k, 2): v / total for k, v in counts.items()}],
            [{"shots": total, "shot_order": "reconstructed_from_counts"}],
        )


@dataclass(frozen=True)
class Point:
    """A circuit to run, with bound parameters, and what can answer it."""

    circuit: QuantumCircuit
    form: PhysicalForm | None
    exact: str | None
    """Hash of the exact circuit, for a circuit without a physical form."""
    query: Query
    key: str
    """Equal for the circuits that the same runs can answer."""

    def similarity(self, run: Run) -> Match | None:
        """Closest known relation between this circuit and that of a run."""
        if self.exact is not None and run.exact == self.exact:
            return "exact"
        if self.form is not None and run.physical == self.form.hash:
            return "physical"
        return None


@dataclass(frozen=True, eq=False)
class Answer:
    """Shots that answer a request, in the caller's order of classical bits."""

    shots: Shots
    slices: Sequence[Slice[Run]]
    point: Point

    @property
    def collection_ids(self) -> list[str]:
        """IDs of the runs, or of their collections for those that a server sent."""
        return [
            s.run.details.get("collection_id", s.run.id) if s.run.server else s.run.id
            for s in self.slices
        ]

    def sources(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": s.run.id,
                "server": s.run.server,
                # As they were when the run was copied from the server.
                "state": s.run.details.get("state"),
                "contributor": s.run.details.get("contributor"),
                "match": self.point.similarity(s.run) or "ideal",
                "shots": [s.start, s.stop],
                "run_shots": s.run.shots,
                "executed_from": s.run.executed_from
                and s.run.executed_from.isoformat(),
                "executed_to": s.run.executed_to and s.run.executed_to.isoformat(),
            }
            for s in self.slices
        ]


@dataclass
class SamplerCache:
    """Wrap a sampler, and reuse the shots that it already measured.

    Results are kept in a private file on this machine, and nothing is sent anywhere.
    With `client`, the runs of that server are used too, once they are checked: your
    own, if the client has an API key, and the public ones, which are as trustworthy as
    their contributors. With `upload` as well, new results are stored on the server. You
    can use them there at once, and everyone can once a moderator has approved them,
    unless `private` is set.

    An object never hands out a shot twice: asking again for the same circuit gives
    other shots, from the sampler once the stored ones are used up. A new object starts
    again from the first ones, so a script that is run again gets the same results.
    """

    sampler: SamplerLike
    client: OSRClient | None = None
    auto_store: bool = True
    """Keep new results, and copies of those of a server, in the local store."""
    _backend_name: str | None = None
    executed_after: str | None = None
    executed_before: str | None = None
    calibration_id: str | None = None
    """Only use runs linked to this calibration of the server."""
    result_kind: str | None = None
    """What the sampler returns, if it cannot tell. Only hardware_counts are reused."""
    _: KW_ONLY
    match: Match = "physical"
    """How similar two circuits must be to share their shots: `exact`, `physical`, or
    `ideal`. With `ideal`, results can come from a circuit with other noise, such as
    another compilation: they only estimate the same distribution on a perfect machine.
    """
    options: Mapping[str, Any] | None = None
    """Options of a sampler that openshots cannot read. List every one that can change
    the measured distribution."""
    upload: bool = False
    """Store new results on the server of `client`, which needs an API key. They will be
    public once they are approved, with their circuits and job IDs, under the licence
    CC-BY-4.0. You confirm that you have the right to publish them."""
    private: bool = False
    """Keep what `upload` stores private to your account."""
    store: LocalStore = field(default_factory=LocalStore)
    _runs: UnsavedRuns = field(init=False, repr=False)
    """The local store, with the runs that `auto_store=False` keeps out of it."""
    _server: ServerRuns | None = field(default=None, init=False, repr=False)
    _after: datetime | None = field(default=None, init=False, repr=False)
    _before: datetime | None = field(default=None, init=False, repr=False)
    _used: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    """Number of shots of each run that this object already handed out."""
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _memory: Memory = field(default_factory=Memory, init=False, repr=False)
    _explained: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.match not in get_args(Match.__value__):
            raise ValueError(f"match must be one of {get_args(Match.__value__)}")
        if self.upload and (self.client is None or self.client.api_key is None):
            raise ValueError("upload=True needs a client with an API key")
        if self.private and not self.upload:
            raise ValueError("private=True is about what upload=True stores")
        self._runs = UnsavedRuns(self.store)
        if self.client is not None:
            self._server = ServerRuns(self.client)
        # Reject invalid settings now rather than at the first call.
        self._after = _time(self.executed_after)
        self._before = _time(self.executed_before)
        self._setup()

    @property
    def osr_client(self) -> OSRClient | None:
        """The server given to this cache, if any."""
        return self.client

    def _setup(self) -> Setup:
        return inspect_sampler(
            self.sampler,
            backend_name=self._backend_name,
            result_kind=self.result_kind,
            declared=self.options,
        )

    def run(self, circuits, *, shots: int = 1024, **kwargs) -> CachedJob:
        """Run circuits like the wrapped sampler, or answer with stored shots.

        A call is answered as a whole: if the shots of one circuit are missing, the
        sampler runs them all, and no stored shot is used up. A call with other run
        options than `shots` always goes to the sampler and is not recorded.
        """
        items = [circuits] if isinstance(circuits, QuantumCircuit) else list(circuits)
        if not items:
            raise ValueError("at least one circuit is required")
        if type(shots) is not int or shots <= 0:
            raise ValueError("shots must be a positive integer")
        setup = self._setup()
        if (
            isinstance(self.sampler, BaseSamplerV2)
            or "pubs" in inspect.signature(self.sampler.run).parameters
        ):
            return self._run_v2(items, shots, kwargs, setup)
        return self._run_v1(items, shots, kwargs, setup)

    def _run_v1(self, items, shots: int, kwargs, setup: Setup) -> CachedJob:
        bound = [circuit.copy() for circuit in items]
        parameters = kwargs.get("parameter_values")
        if parameters is not None:
            if len(parameters) != len(items):
                raise ValueError("parameter_values must match circuits")
            bound = [
                circuit.assign_parameters(values)
                for circuit, values in zip(items, parameters, strict=True)
            ]
        known = self._known_call(set(kwargs) - {"parameter_values"})
        if known:
            answers = self._reuse([(circuit, shots) for circuit in bound], setup)
            if answers is not None:
                return CachedJob(self._v1_result(bound, answers), _from_cache=True)
        job = self.sampler.run(items, shots=shots, **kwargs)

        def upload(result) -> None:
            # V1 exposes quasi-probabilities instead of shots. They cannot be reused.
            if self.client is None:
                return
            for circuit, dist in zip(bound, result.quasi_dists, strict=True):
                record = self.client.store_circuit(circuit, private=self.private)
                self.client.store_collection(
                    dict(dist),
                    metadata={
                        "result_kind": "quasi_probabilities",
                        "n_qubits": circuit.num_clbits,
                        "backend": setup.backend,
                        "circuit_hash": record["circuit_hash"],
                        "circuit_id": record["id"],
                        "circuit_association": "confirmed",
                        "metadata": {"sampler": "V1", "requested_shots": shots},
                    },
                    private=self.private,
                )

        return CachedJob(
            _backend_job=job, _on_result=upload if self.upload and known else None
        )

    def _v1_result(
        self, circuits: Sequence[QuantumCircuit], answers: Sequence[Answer]
    ) -> CachedResult:
        results = CachedResult([])
        for circuit, answer in zip(circuits, answers, strict=True):
            histogram = Histogram.from_shots(circuit.num_clbits, answer.shots)
            total = histogram.shots
            results.quasi_dists.append(
                {state: n / total for state, n in histogram.to_counts().items()}
            )
            results.metadata.append(
                {
                    "shots": total,
                    "reused": True,
                    "match": self.match,
                    "shot_order": "reconstructed_from_counts",
                    "collection_ids": answer.collection_ids,
                    "runs": answer.sources(),
                }
            )
        return results

    def _run_v2(self, items, shots: int, kwargs, setup: Setup) -> CachedJob:
        pubs = [SamplerPub.coerce(item, shots) for item in items]
        points: list[tuple[QuantumCircuit, int]] = []
        for pub in pubs:
            bound: Any = pub.parameter_values.bind_all(pub.circuit)
            for index in np.ndindex(pub.shape):
                points.append((bound[index], pub.shots or shots))
        known = self._known_call(kwargs) and all(
            _register_bits(pub.circuit) for pub in pubs
        )
        if known:
            answers = self._reuse(points, setup)
            if answers is not None:
                return CachedJob(self._v2_result(pubs, answers), _from_cache=True)
        submitted = datetime.now(UTC)
        job = self.sampler.run(pubs, shots=shots, **kwargs)

        def record(result) -> None:
            if len(result) != len(pubs):
                raise ValueError("the sampler returned another number of results")
            measured = [
                (
                    Histogram.from_shots(
                        pub.circuit.num_clbits,
                        _joint_shots(pub.circuit, answer.data, index),
                    ),
                    {
                        "pub_shape": list(pub.shape),
                        "parameter_index": list(index),
                        "sampler_metadata": _jsonable(answer.metadata),
                    },
                )
                for pub, answer in zip(pubs, result, strict=True)
                for index in np.ndindex(pub.shape)
            ]
            job_id = str(job.job_id()) if isinstance(job, HasJobId) else None
            self._record(points, measured, setup, submitted, job_id)

        return CachedJob(_backend_job=job, _on_result=record if known else None)

    def _v2_result(
        self, pubs: Sequence[SamplerPub], answers: Sequence[Answer]
    ) -> PrimitiveResult:
        results = []
        remaining = iter(answers)
        for pub in pubs:
            width = pub.circuit.num_clbits
            parts = [next(remaining) for _ in np.ndindex(pub.shape)]
            rows = np.zeros(
                (*pub.shape, pub.shots or 0, (width + 7) // 8), dtype=np.uint8
            )
            for index, part in zip(np.ndindex(pub.shape), parts, strict=True):
                rows[index] = part.shots
            joint = BitArray(rows, width)
            registers = {
                register.name: joint.slice_bits(
                    [pub.circuit.find_bit(bit).index for bit in register]
                )
                for register in pub.circuit.cregs
            }
            provenance = {
                "reused": True,
                "match": self.match,
                "shot_order": "reconstructed_from_counts",
                "collection_ids": [part.collection_ids for part in parts],
                "runs": [part.sources() for part in parts],
            }
            results.append(
                SamplerPubResult(
                    DataBin(shape=pub.shape, **registers),
                    {"shots": joint.num_shots, "osr": provenance},
                )
            )
        return PrimitiveResult(results, metadata={"osr_cache": True})

    def _known_call(self, extra: Iterable[str]) -> bool:
        """Other run options can change the results in ways that are not known."""
        names = ", ".join(sorted(extra))
        if names:
            self._explain(f"it was called with other run options ({names})")
        return not names

    def _explain(self, problem: str) -> None:
        """Say once why the cache does nothing for this sampler."""
        if self._explained != problem:
            self._explained = problem
            log.warning("OSR does not reuse the results of this sampler: %s", problem)

    def _reuse(
        self, circuits: Sequence[tuple[QuantumCircuit, int]], setup: Setup
    ) -> list[Answer] | None:
        """Answer every request with stored shots, or none of them."""
        if setup.problem is not None:
            self._explain(setup.problem)
            return None
        points: dict[str, Point] = {}
        pools: dict[str, list[Run]] = {}
        needed = Counter[str]()
        requests: list[tuple[Point, int]] = []
        with self._lock:
            for circuit, shots in circuits:
                if not 1 <= circuit.num_clbits <= 256:
                    return None
                point = self._point(circuit, setup)
                key = point.key
                if key not in points:
                    points[key] = point
                    pools[key] = self._stored(point)
                requests.append((point, shots))
                needed[key] += shots
                if self._server is None and self._unused(pools[key]) < needed[key]:
                    return None
            wanted = [(point.key, shots) for point, shots in requests]
            slices = plan(pools, wanted, self._used)
            if slices is None and self._server is not None:
                if not self._fetch(self._server, points, pools, needed):
                    return None
                pools = {key: self._stored(point) for key, point in points.items()}
                slices = plan(pools, wanted, self._used)
            if slices is None:
                return None
            answers = [
                self._answer(point, chosen)
                for (point, _), chosen in zip(requests, slices, strict=True)
            ]
            for chosen in slices:
                self._used.update({part.run.id: part.stop for part in chosen})
        return answers

    def _unused(self, runs: Iterable[Run]) -> int:
        return sum(run.shots - self._used.get(run.id, 0) for run in runs)

    def _point(self, circuit: QuantumCircuit, setup: Setup) -> Point:
        form = None
        if self.match != "exact":
            form = physical_form(circuit, setup.is_free)
        # A circuit without a physical form can still be identical to another.
        exact = circuit_to_hash(circuit) if form is None else None
        broad = self.match == "ideal"
        query = Query(
            backend=setup.backend or "",
            width=circuit.num_clbits,
            options=canonical_text(setup.options or {}),
            exact=None if broad else exact,
            physical=None if broad or form is None else form.hash,
            executed_after=self._after,
            executed_before=self._before,
            calibration_id=self.calibration_id,
        )
        key = exact or ""
        if form is not None:
            key = f"{form.hash} {form.outputs}" if broad else form.hash
        return Point(circuit, form, exact, query, key)

    def _stored(self, point: Point) -> list[Run]:
        server = account = None
        if self._server is not None:
            server, account = self._server.url, self._server.account
        runs = self._runs.find(point.query, server, account)
        return list(self._matching(point, runs, self._runs))

    def _matching(
        self, point: Point, runs: Iterable[Run], source: RunSource
    ) -> Iterator[Run]:
        """Select the runs of similar circuits, among those that meet the query."""
        if self.match != "ideal":
            yield from runs
            return
        comparison = Comparison(point.form or ideal_form(point.circuit), self._memory)
        for run in runs:
            if comparison.full and source is not self._runs:
                return

            def load(run: Run = run) -> PhysicalForm | None:
                text = source.form(run)
                if text is None or run.outputs is None:
                    return None
                return PhysicalForm(text, run.outputs)

            # The first test needs no simulation: a run measured for this same circuit
            # is found again whatever the number of other circuits.
            if (
                point.similarity(run) is not None
                or run.physical is not None
                and comparison.check((run.physical, run.outputs), load) == Verdict.MATCH
            ):
                yield run

    def _listed(self, point: Point, server: ServerRuns) -> Iterator[Run]:
        """Runs of a server that can answer a request, the closest ones first."""
        physical = None if point.form is None else point.form.hash
        same = replace(point.query, exact=point.exact, physical=physical)
        yield from server.find(same)
        if same != point.query:
            yield from self._matching(point, server.find(point.query), server)

    def _fetch(
        self,
        server: ServerRuns,
        points: Mapping[str, Point],
        pools: Mapping[str, Sequence[Run]],
        needed: Mapping[str, int],
    ) -> bool:
        """Copy the missing runs from the server, if it has enough.

        The copies fix the order in which these runs are used. In the local store, they
        let a script be replayed whatever is added later, and without the server.
        """
        missing: dict[str, Run] = {}
        unused: dict[str, int] = {}
        # Without its server, the cache still works. With a wrong key, it does not: this
        # is a mistake to correct before a new job is paid for.
        try:
            for key, point in points.items():
                shortage = needed[key] - self._unused(pools[key])
                known = {run.id for run in pools[key]}
                if shortage <= 0:
                    continue
                for run in self._listed(point, server):
                    if run.id not in known:
                        missing.setdefault(run.id, run)
                        # Several circuits of the call can use the same run.
                        left = unused.setdefault(run.id, self._unused([run]))
                        unused[run.id] = max(0, left - shortage)
                        shortage -= left
                    if shortage <= 0:
                        break
                else:
                    return False
            histograms = [server.histogram(run) for run in missing.values()]
        except AuthenticationError:
            raise
        except (httpx.HTTPError, ValueError) as error:
            log.warning("OSR could not use the server %s: %s", server.url, error)
            return False
        forms = [server.form(run) for run in missing.values()]
        copies = self.store if self.auto_store else self._runs
        copies.add(
            list(zip(missing.values(), histograms, strict=True)),
            [form for form in forms if form is not None],
        )
        return True

    def _answer(self, point: Point, slices: Sequence[Slice[Run]]) -> Answer:
        parts = []
        for part in slices:
            histogram = self._runs.histogram(part.run)
            shots = draw(histogram, part.run.id, part.start, part.stop)
            if point.form is not None and part.run.physical == point.form.hash:
                order = bit_order(part.run.outputs or (), point.form.outputs)
                if order is None:
                    raise ValueError(f"the measurements of run {part.run.id} differ")
                shots = move_shots(shots, order)
            parts.append(shots)
        return Answer(np.concatenate(parts), slices, point)

    def _record(
        self,
        circuits: Sequence[tuple[QuantumCircuit, int]],
        measured: Sequence[tuple[Histogram, Mapping[str, Any]]],
        setup: Setup,
        submitted: datetime,
        job_id: str | None,
    ) -> None:
        """Store, and upload if asked, what the sampler has just measured."""
        reusable = setup.problem is None
        if not (self.upload or self.auto_store and reusable):
            return
        now = datetime.now(UTC)
        runs = []
        for (circuit, _), (histogram, _) in zip(circuits, measured, strict=True):
            form = physical_form(circuit, setup.is_free)
            run = Run(
                id=str(uuid4()),
                backend=setup.backend or "",
                width=circuit.num_clbits,
                options=canonical_text(setup.options or {}),
                exact=circuit_to_hash(circuit),
                physical=None if form is None else form.hash,
                outputs=None if form is None else form.outputs,
                shots=histogram.shots,
                executed_from=submitted,
                executed_to=now,
                details={"job_id": job_id},
            )
            runs.append((run, histogram, form))
        with self._lock:
            # The caller has just received these shots.
            self._used.update({run.id: run.shots for run, _, _ in runs})
        if self.auto_store and reusable:
            self.store.add(
                [(run, histogram) for run, histogram, _ in runs],
                [form.text for _, _, form in runs if form is not None],
            )
        if self.upload and self._server is not None:
            for (run, histogram, form), (circuit, shots), (_, execution) in zip(
                runs, circuits, measured, strict=True
            ):
                self._server.upload(
                    run,
                    histogram,
                    circuit,
                    form=form,
                    options=setup.options,
                    result_kind=setup.result_kind,
                    job_id=job_id,
                    execution=execution,
                    metadata={"sampler": "V2", "requested_shots": shots},
                    private=self.private,
                )


def _time(text: str | None) -> datetime | None:
    if text is None:
        return None
    time = datetime.fromisoformat(text)
    if time.tzinfo is None:
        raise ValueError(f"{text!r} needs a time zone, such as 2026-01-31T12:00:00Z")
    return time


def _register_bits(circuit: QuantumCircuit) -> bool:
    """Whether every classical bit belongs to a register, where its value is returned."""
    return bool(circuit.cregs) and set(circuit.clbits) == {
        bit for reg in circuit.cregs for bit in reg
    }


def _joint_shots(circuit: QuantumCircuit, data: Any, index: tuple[int, ...]) -> Shots:
    """Join the registers of a result, shot by shot, into the bits of the circuit."""
    registers = [(register, data[register.name]) for register in circuit.cregs]
    if any(not isinstance(bits, BitArray) for _, bits in registers):
        raise ValueError("the sampler did not return classified shots")
    count = registers[0][1].num_shots
    if any(
        bits.num_shots != count or bits.num_bits != len(register)
        for register, bits in registers
    ):
        raise ValueError("register data dimensions differ from circuit")
    joint = np.zeros((count, circuit.num_clbits), np.uint8)
    seen = set()
    for register, bits in registers:
        values = unpack(bits.array[index])
        for i, bit in enumerate(register):
            position = circuit.find_bit(bit).index
            if position in seen and (joint[:, position] != values[:, i]).any():
                raise ValueError("overlapping registers disagree")
            seen.add(position)
            joint[:, position] = values[:, i]
    return pack(joint)


def _joint_counts(circuit: QuantumCircuit, data: Any, loc: tuple[int, ...]):
    shots = _joint_shots(circuit, data, loc)
    return Histogram.from_shots(circuit.num_clbits, shots).to_counts()


@runtime_checkable
class HasToList(Protocol):
    def tolist(self) -> Any: ...


def _jsonable(value: Any) -> Any:
    def convert(item: Any) -> Any:
        return item.tolist() if isinstance(item, HasToList) else str(item)

    return json.loads(json.dumps(value, default=convert))
