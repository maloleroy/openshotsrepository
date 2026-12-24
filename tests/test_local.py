import hashlib
import json
import multiprocessing
import random
import sqlite3
import stat
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from openshots.local import (
    LocalStore,
    LocalStoreError,
    UnsavedRuns,
    _to_row,
    default_path,
)
from openshots.replay import Histogram
from openshots.runs import Query, Run

TIME = datetime(2026, 1, 1, tzinfo=UTC)
QUERY = Query(backend="device", width=3, options="{}")


def make_run(id: str, shots: int = 10, **fields) -> tuple[Run, Histogram]:
    values = {
        "backend": "device",
        "width": 3,
        "options": "{}",
        "exact": "e" * 64,
        "physical": hashlib.sha256(b"form").hexdigest(),
        "outputs": ((0, 0), None, (4, 1)),
        "executed_from": TIME,
        "executed_to": TIME + timedelta(hours=1),
        "details": {"job_id": "job"},
        **fields,
    }
    histogram = Histogram.from_counts(values["width"], {0: shots - 1, 5: 1})
    return Run(id=id, shots=shots, **values), histogram


def ids(runs: list[Run]) -> list[str]:
    return [run.id for run in runs]


def test_stored_runs_come_back_unchanged(tmp_path):
    store = LocalStore(tmp_path / "new" / "folder" / "runs.sqlite3")
    assert store.find(QUERY) == [] and store.count() == 0
    assert not store.path.exists()  # looking does not create anything
    first, second = make_run("a"), make_run("b", outputs=None, physical=None)
    store.add([first, second], forms=["form"])
    store.add([make_run("c", calibration_id="x", details={}, executed_to=None)])
    found = store.find(QUERY)
    assert ids(found) == ["a", "b", "c"]
    assert [run.batch for run in found] == [1, 1, 2]
    assert Run(**{**vars(found[0]), "batch": 0}) == first[0]
    assert Run(**{**vars(found[1]), "batch": 0}) == second[0]
    assert store.histogram(found[0]).to_counts() == {0: 9, 5: 1}
    assert store.form(found[0]) == "form"
    assert store.form(found[1]) is None
    assert store.count() == 3


def test_unsaved_runs_follow_those_of_the_file(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.add([make_run("a")], forms=["form"])
    before = store.path.read_bytes()
    runs = UnsavedRuns(store)
    runs.add([make_run("b", shots=20), make_run("c")], forms=["form"])
    runs.add([make_run("b", shots=30), make_run("d")])
    found = runs.find(QUERY)
    assert ids(found) == ["a", "b", "c", "d"]
    a, b, c, d = (run.batch for run in found)
    assert a < b == c < d
    # A run that is already known keeps its counts.
    assert [runs.histogram(run).shots for run in found] == [10, 20, 10, 10]
    assert [runs.form(run) for run in found] == ["form"] * 4
    store.path.unlink()
    assert runs.form(found[1]) == "form" and not store.path.exists()
    store.path.write_bytes(before)
    assert ids(store.find(QUERY)) == ["a"]


def test_every_condition_of_a_query_is_required(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.add([make_run("a", calibration_id="x")])
    store.add([make_run("unknown time", executed_from=None, executed_to=None)])
    hour = timedelta(hours=1)

    def found(**fields) -> list[str]:
        return ids(store.find(Query(**{**vars(QUERY), **fields})))

    both = ["a", "unknown time"]
    assert found() == found(exact="e" * 64) == both
    assert found(physical=hashlib.sha256(b"form").hexdigest()) == both
    assert found(calibration_id="x") == ["a"]
    assert found(executed_after=TIME, executed_before=TIME + hour) == ["a"]
    for other in (
        {"backend": "other"},
        {"width": 4},
        {"options": '{"a":1}'},
        {"exact": "f" * 64},
        {"physical": "f" * 64},
        {"calibration_id": "y"},
        {"executed_after": TIME + hour / 2},
        {"executed_before": TIME + hour / 2},
    ):
        assert found(**other) == []


def test_runs_of_a_server_are_only_listed_for_it(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.add([make_run("a", server="http://one"), make_run("b")])
    store.add([make_run("b", server="http://two"), make_run("c", server="http://two")])
    assert ids(store.find(QUERY)) == ["b"]
    assert ids(store.find(QUERY, "http://one")) == ["a", "b"]
    # `b` was measured here and published: it is one run, not two.
    assert ids(store.find(QUERY, "http://two")) == ["b", "c"]
    assert store.find(QUERY, "http://two")[0].server is None
    count = store.count()
    store.add([make_run("a", shots=99, server="http://one")])
    assert store.count() == count


def test_private_runs_are_only_listed_for_their_account(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    url = "https://one"
    store.add(
        [
            make_run("a", server=url, account="first"),
            make_run("b", server=url),
            make_run("a", shots=20, server=url, account="second"),
            make_run("c", server="https://two", account="first"),
        ]
    )
    assert ids(store.find(QUERY)) == []
    assert ids(store.find(QUERY, url)) == ["b"]
    assert ids(store.find(QUERY, url, "first")) == ["a", "b"]
    assert ids(store.find(QUERY, url, "second")) == ["b", "a"]
    assert ids(store.find(QUERY, None, "first")) == []
    shots = [store.histogram(run).shots for run in store.find(QUERY, url, "second")]
    assert shots == [10, 20]


VERSION_1 = """
CREATE TABLE runs (
    seq INTEGER PRIMARY KEY, batch INTEGER NOT NULL, id TEXT NOT NULL, server TEXT,
    backend TEXT NOT NULL, width INTEGER NOT NULL, options TEXT NOT NULL,
    exact TEXT NOT NULL, physical TEXT, outputs TEXT, shots INTEGER NOT NULL,
    executed_from TEXT, executed_to TEXT, calibration_id TEXT, details TEXT NOT NULL,
    histogram_sha256 TEXT NOT NULL, sha256 TEXT NOT NULL
);
CREATE TABLE histograms (
    seq INTEGER PRIMARY KEY REFERENCES runs(seq), states BLOB NOT NULL,
    counts BLOB NOT NULL
);
CREATE TABLE forms (sha256 TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE UNIQUE INDEX runs_id ON runs(id, COALESCE(server, ''));
CREATE INDEX runs_exact ON runs(exact, backend);
CREATE INDEX runs_physical ON runs(physical, backend);
PRAGMA application_id = 1330860593;
PRAGMA user_version = 1;
"""


def old_store(path: Path, runs: list[tuple[Run, Histogram]]) -> LocalStore:
    """A file as the version before accounts wrote it."""
    with sqlite3.connect(path) as database:
        database.executescript(VERSION_1)
        for seq, (run, histogram) in enumerate(runs, 1):
            states, counts = histogram.states.tobytes(), histogram.counts.tobytes()
            *row, _ = _to_row(run, hashlib.sha256(states + counts).hexdigest())
            sha256 = hashlib.sha256(json.dumps(row).encode()).hexdigest()
            values = (seq, *row, sha256)
            marks = ", ".join("?" * len(values))
            database.execute(f"INSERT INTO runs VALUES ({marks})", values)
            database.execute(
                "INSERT INTO histograms VALUES (?, ?, ?)", (seq, states, counts)
            )
    database.close()
    return LocalStore(path)


def test_files_of_the_version_before_accounts_are_upgraded(tmp_path):
    path = tmp_path / "runs.sqlite3"
    runs = [
        make_run("a"),
        make_run("b", server="https://one"),
        make_run("c", server="https://me:password@two"),
        make_run("d", server="https://me:password@one"),
        make_run("d", server="https://one"),
    ]
    store = old_store(path, runs)
    assert ids(store.find(QUERY)) == ["a"]
    assert ids(LocalStore(path).find(QUERY, "https://one", "x")) == ["a", "b", "d"]
    assert ids(store.find(QUERY, "https://two")) == ["a", "c"]
    for run in store.find(QUERY, "https://two"):
        assert store.histogram(run).to_counts() == {0: 9, 5: 1}
    # Only a copy that exists under both addresses keeps the old one.
    with sqlite3.connect(path) as database:
        servers = database.execute("SELECT server FROM runs ORDER BY seq").fetchall()
        assert database.execute("PRAGMA user_version").fetchone() == (2,)
    database.close()
    assert [server for (server,) in servers[:3]] == [None, "https://one", "https://two"]
    # It works like a new file.
    store.add([make_run("b", server="https://one", account="x")])
    assert store.count() == 6

    damaged = old_store(tmp_path / "damaged.sqlite3", runs)
    with sqlite3.connect(damaged.path) as database:
        database.execute("UPDATE runs SET shots = 11 WHERE id = 'c'")
    database.close()
    before = damaged.path.read_bytes()
    with pytest.raises(LocalStoreError, match="checksum"):
        damaged.find(QUERY)
    assert damaged.path.read_bytes() == before


def test_several_processes_can_upgrade_the_same_file(tmp_path):
    path = tmp_path / "runs.sqlite3"
    old_store(path, [make_run(str(i)) for i in range(200)])
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
        counted = list(pool.map(LocalStore.count, [LocalStore(path)] * 8))
    assert counted == [200] * 8
    assert len(LocalStore(path).find(QUERY)) == 200


def test_only_the_user_can_read_the_file(tmp_path):
    store = LocalStore(tmp_path / "caches" / "runs.sqlite3")
    store.add([make_run("a")])
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    store.path.chmod(0o644)
    assert ids(store.find(QUERY)) == ["a"]
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_location(tmp_path, monkeypatch, cache_path):
    assert LocalStore().path == cache_path
    monkeypatch.delenv("OSR_CACHE_PATH")
    monkeypatch.setattr("sys.platform", "linux")
    assert default_path() == tmp_path / "xdg" / "openshots" / "runs.sqlite3"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert default_path() == tmp_path / ".cache" / "openshots" / "runs.sqlite3"
    monkeypatch.setattr("sys.platform", "darwin")
    assert default_path().parts[-4:-2] == ("Library", "Caches")
    assert LocalStore(Path("~/runs")).path == tmp_path / "runs"


def test_clearing_removes_the_data_from_the_disk(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.clear()
    assert not store.path.exists()
    store.add([make_run("a", details={"job_id": "secret-job"})], forms=["form"])
    assert b"secret-job" in store.path.read_bytes()
    store.clear()
    assert store.count() == 0 and store.find(QUERY) == []
    assert b"secret-job" not in store.path.read_bytes()
    store.add([make_run("a")])
    assert ids(store.find(QUERY)) == ["a"]


def test_newer_and_foreign_files_are_refused_and_left_alone(tmp_path):
    newer = LocalStore(tmp_path / "newer.sqlite3")
    newer.add([make_run("a")])
    with sqlite3.connect(newer.path) as database:
        database.execute("PRAGMA user_version = 3")
    database.close()
    foreign = LocalStore(tmp_path / "foreign.sqlite3")
    with sqlite3.connect(foreign.path) as database:
        database.execute("CREATE TABLE notes (text)")
    database.close()
    text = LocalStore(tmp_path / "thesis.txt")
    text.path.write_text("not a database, but long enough to look like one " * 100)
    for store, message in (
        (newer, "version 3 of the cache format"),
        (foreign, "not an openshots cache"),
        (text, "is damaged"),
    ):
        before = store.path.read_bytes()
        for use in (
            lambda store: store.find(QUERY),
            lambda store: store.add([make_run("b")]),
            lambda store: store.clear(),
        ):
            with pytest.raises(LocalStoreError, match=message):
                use(store)
        assert store.path.read_bytes() == before


def test_failed_additions_leave_nothing(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.add([make_run("a")])
    broken = make_run("c", details={"not JSON": object()})
    with pytest.raises(TypeError):
        store.add([make_run("b"), broken])
    assert ids(store.find(QUERY)) == ["a"]
    store.add([make_run("b")])
    assert [run.batch for run in store.find(QUERY)] == [1, 2]


def test_damaged_files_are_never_served(tmp_path):
    """Overwrite random bytes: the answer is an error, or the true runs, all of them.

    Bytes can be changed without consequences where the file has unused space.
    """
    rng = random.Random(3)
    path = tmp_path / "runs.sqlite3"
    expected = {}
    for i in range(12):
        shots = rng.randint(2, 500)
        LocalStore(path).add([make_run(f"run {i}", shots=shots)], forms=["form"])
        expected[f"run {i}"] = {0: shots - 1, 5: 1}
    original = path.read_bytes()
    query = Query(**{**vars(QUERY), "exact": "e" * 64})
    errors = 0
    for _ in range(500):
        content = bytearray(original)
        position = rng.randrange(len(content))
        for i in range(position, min(len(content), position + rng.choice((1, 8, 600)))):
            content[i] = rng.randrange(256)
        path.write_bytes(content)
        store = LocalStore(path)
        answers = []
        with suppress(LocalStoreError):
            runs = store.find(query)
            counts = {run.id: store.histogram(run).to_counts() for run in runs}
            answers.append((counts, {store.form(run) for run in runs}))
        errors += not answers
        assert answers in ([], [(expected, {"form"})])
    assert 50 < errors < 450


def test_truncated_file_is_an_error(tmp_path):
    store = LocalStore(tmp_path / "runs.sqlite3")
    store.add([make_run("a")])
    store.path.write_bytes(store.path.read_bytes()[:-5000])
    with pytest.raises(LocalStoreError, match="Delete this file"):
        store.find(QUERY)


def add_many(path: Path, worker: int) -> None:
    store = LocalStore(path)
    for i in range(20):
        name = f"{worker}-{i}"
        store.add([make_run(f"{name}-a"), make_run(f"{name}-b")], forms=["form"])
        assert name + "-b" in ids(store.find(QUERY))


@pytest.mark.parametrize("processes", [True, False])
def test_concurrent_writers_keep_batches_whole_and_ordered(tmp_path, processes):
    path = tmp_path / "runs.sqlite3"
    context = multiprocessing.get_context("spawn")
    pool = (
        ProcessPoolExecutor(6, mp_context=context)
        if processes
        else ThreadPoolExecutor(6)
    )
    with pool:
        list(pool.map(add_many, [path] * 6, range(6)))
    runs = LocalStore(path).find(QUERY)
    assert len(runs) == 240
    assert [run.batch for run in runs] == [1 + i // 2 for i in range(240)]
    for a, b in zip(runs[::2], runs[1::2], strict=True):
        assert a.id[:-1] == b.id[:-1]
    for worker in range(6):
        own = [run.id for run in runs if run.id.startswith(f"{worker}-")]
        assert own == [f"{worker}-{i}-{x}" for i in range(20) for x in "ab"]
