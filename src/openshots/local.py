"""The local store: a private SQLite file with the runs measured on this machine."""

import hashlib
import json
import os
import sqlite3
import stat
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from openshots.keys import without_password
from openshots.replay import Histogram
from openshots.runs import Outputs, Query, Run

PATH_VARIABLE = "OSR_CACHE_PATH"
APPLICATION_ID = 0x4F535231  # "OSR1", stored in the header of the file
SCHEMA_VERSION = 2
BUSY_TIMEOUT = 60.0  # seconds to wait for other processes
FIRST_UNSAVED_BATCH = 1 << 62  # after all the batches of a file
_CREATION = threading.Lock()

SCHEMA = (
    """CREATE TABLE runs (
        seq INTEGER PRIMARY KEY,
        batch INTEGER NOT NULL,
        id TEXT NOT NULL,
        server TEXT,
        account TEXT,
        backend TEXT NOT NULL,
        width INTEGER NOT NULL,
        options TEXT NOT NULL,
        exact TEXT NOT NULL,
        physical TEXT,
        outputs TEXT,
        shots INTEGER NOT NULL,
        executed_from TEXT,
        executed_to TEXT,
        calibration_id TEXT,
        details TEXT NOT NULL,
        histogram_sha256 TEXT NOT NULL,
        sha256 TEXT NOT NULL
    )""",
    """CREATE TABLE histograms (
        seq INTEGER PRIMARY KEY REFERENCES runs(seq),
        states BLOB NOT NULL,
        counts BLOB NOT NULL
    )""",
    "CREATE TABLE forms (sha256 TEXT PRIMARY KEY, text TEXT NOT NULL)",
    "CREATE UNIQUE INDEX runs_id ON runs"
    "(id, COALESCE(server, ''), COALESCE(account, ''))",
    "CREATE INDEX runs_exact ON runs(exact, backend)",
    "CREATE INDEX runs_physical ON runs(physical, backend)",
)
OLD_COLUMNS = (
    "batch, id, server, backend, width, options, exact, physical, outputs, shots, "
    "executed_from, executed_to, calibration_id, details, histogram_sha256"
)
"""Those of version 1, from before accounts existed."""
COLUMNS = f"{OLD_COLUMNS}, account"


class LocalStoreError(RuntimeError):
    """The local store cannot be used safely. Nothing was read from it."""


def default_path() -> Path:
    """`$OSR_CACHE_PATH`, or a file in the user's cache directory."""
    if path := os.environ.get(PATH_VARIABLE):
        return Path(path)
    if sys.platform == "win32":
        caches = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        caches = Path.home() / "Library" / "Caches"
    else:
        caches = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(caches) / "openshots" / "runs.sqlite3"


@dataclass(frozen=True)
class LocalStore:
    """Runs kept in one SQLite file that only the user can read.

    Several objects, threads and processes can share the file. Runs are never changed;
    `clear` removes them all. The file must be on a file system with working locks.
    """

    path: Path = field(default_factory=default_path)
    _checked: list[bool] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    """Not empty once the whole file was checked, which is done once per object."""

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).expanduser().absolute())

    def count(self) -> int:
        """Number of stored runs."""
        if self._is_empty():
            return 0
        with self._open() as database:
            return database.execute("SELECT count(*) FROM runs").fetchone()[0]

    def clear(self) -> None:
        """Remove every run. The space on disk is freed."""
        if self._is_empty():
            return
        with self._open() as database:
            database.execute("BEGIN IMMEDIATE")
            for table in ("histograms", "forms", "runs"):
                database.execute(f"DELETE FROM {table}")
            database.execute("COMMIT")
            database.execute("VACUUM")

    def add(
        self,
        runs: Sequence[tuple[Run, Histogram]],
        forms: Sequence[str] = (),
    ) -> None:
        """Store runs as one batch, all or none. Copies of stored runs are ignored.

        `forms` are the texts of the physical forms of the circuits.
        """
        with self._open() as database:
            database.execute("BEGIN IMMEDIATE")
            seq, batch = database.execute(
                "SELECT COALESCE(max(seq), 0), COALESCE(max(batch), 0) FROM runs"
            ).fetchone()
            for form in set(forms):
                database.execute(
                    "INSERT OR IGNORE INTO forms VALUES (?, ?)", (_sha(form), form)
                )
            for run, histogram in runs:
                counts = histogram.counts.astype("<i8").tobytes()
                states = histogram.states.tobytes()
                row = _to_row(replace(run, batch=batch + 1), _sha(states + counts))
                added = database.execute(
                    f"INSERT OR IGNORE INTO runs(seq, {COLUMNS}, sha256) "
                    f"VALUES (?, {', '.join('?' * (len(row) + 1))})",
                    (seq + 1, *row, _row_sha(row)),
                )
                if added.rowcount:
                    seq += 1
                    database.execute(
                        "INSERT INTO histograms VALUES (?, ?, ?)", (seq, states, counts)
                    )
            database.execute("COMMIT")

    def find(
        self, query: Query, server: str | None = None, account: str | None = None
    ) -> list[Run]:
        """Runs accepted by a query, by order of addition.

        Those that came from a server are only listed if it is the given one, and if
        they were public or private to the given account.
        """
        sql = f"SELECT {COLUMNS}, sha256 FROM runs WHERE backend = ? AND width = ?"
        values: list[Any] = [query.backend, query.width]
        for column, value in (("exact", query.exact), ("physical", query.physical)):
            if value is not None:
                sql += f" AND {column} = ?"
                values.append(value)
        if self._is_empty():
            return []
        with self._open() as database:
            rows = database.execute(f"{sql} ORDER BY seq", values).fetchall()
        found: dict[str, Run] = {}
        for *row, sha256 in rows:
            if _row_sha(row) != sha256:
                raise self._damaged("a run does not have its checksum")
            run = _from_row(row)
            if (
                run.server in (None, server)
                and run.account in (None, account)
                and query.accepts(run)
            ):
                found.setdefault(run.id, run)
        return list(found.values())

    def histogram(self, run: Run) -> Histogram:
        with self._open() as database:
            row = database.execute(
                "SELECT states, counts, histogram_sha256 FROM runs JOIN histograms "
                "USING (seq) WHERE id = ? AND server IS ? AND account IS ?",
                (run.id, run.server, run.account),
            ).fetchone()
        if row is None:
            raise LocalStoreError(
                f"run {run.id} was removed from {self.path} while it was being read"
            )
        states, counts, sha256 = row
        if _sha(states + counts) != sha256:
            raise self._damaged("the counts of a run do not have their checksum")
        histogram = Histogram(
            run.width,
            np.frombuffer(states, np.uint8).reshape(-1, (run.width + 7) // 8),
            np.frombuffer(counts, "<i8").astype(np.int64),
        )
        if histogram.shots != run.shots:
            raise self._damaged("the counts of a run do not add up")
        return histogram

    def form(self, run: Run) -> str | None:
        with self._open() as database:
            row = database.execute(
                "SELECT text FROM forms WHERE sha256 = ?", (run.physical,)
            ).fetchone()
        if row is None:
            return None
        if _sha(row[0]) != run.physical:
            raise self._damaged("a circuit does not have its checksum")
        return row[0]

    def _is_empty(self) -> bool:
        """Whether there is nothing to read. Opening the file would then write to it."""
        return not self.path.exists() or self.path.stat().st_size == 0

    def _damaged(self, reason: str) -> LocalStoreError:
        return LocalStoreError(
            f"{self.path} is damaged ({reason}). Delete this file to start again "
            "with an empty cache, or restore a copy."
        )

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """Open the file for one operation, after creating it if needed."""
        self._secure()
        database = sqlite3.connect(
            self.path, timeout=BUSY_TIMEOUT, isolation_level=None
        )
        # Text that is not UTF-8 any more is left to the checksums.
        database.text_factory = lambda text: text.decode(errors="replace")
        # SQLite only reports a damaged file through exceptions. Its message can quote
        # the damaged text, which then cannot be decoded.
        try:
            self._check(database)
            yield database
        except UnicodeDecodeError as error:
            raise self._damaged("its text is not readable") from error
        except sqlite3.DatabaseError as error:
            if error.sqlite_errorcode & 0xFF in (
                sqlite3.SQLITE_CORRUPT,
                sqlite3.SQLITE_NOTADB,
                sqlite3.SQLITE_ERROR,  # the tables are not those of the schema
            ):
                raise self._damaged(str(error)) from error
            raise
        finally:
            database.close()

    def _secure(self) -> None:
        """Make sure that the file exists and that only the user can read it."""
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Closing a file cancels the locks that SQLite holds on it in other threads of
        # this process. No thread can open the new file before this one has closed it.
        with _CREATION:
            if not self.path.exists():
                os.close(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600))
        if os.name != "posix":
            return
        status = self.path.stat()
        if status.st_uid != os.getuid():
            raise LocalStoreError(f"{self.path} belongs to another user")
        if stat.S_IMODE(status.st_mode) & 0o077:
            self.path.chmod(0o600)

    def _check(self, database: sqlite3.Connection) -> None:
        """Create the tables of a new file, and refuse any other schema."""
        header = "SELECT * FROM pragma_application_id, pragma_user_version"
        if database.execute(header).fetchone() == (0, 0):
            database.execute("BEGIN IMMEDIATE")
            # Another process may have created the tables in the meantime.
            tables = "SELECT count(*) FROM sqlite_master"
            if database.execute(header).fetchone() == (0, 0):
                if database.execute(tables).fetchone()[0]:
                    raise LocalStoreError(f"{self.path} is not an openshots cache")
                for statement in SCHEMA:
                    database.execute(statement)
                database.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                database.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            database.execute("COMMIT")
        application, version = database.execute(header).fetchone()
        if application != APPLICATION_ID:
            raise LocalStoreError(f"{self.path} is not an openshots cache")
        if version not in (1, SCHEMA_VERSION):
            raise LocalStoreError(
                f"{self.path} has version {version} of the cache format, but this "
                f"version of openshots reads version {SCHEMA_VERSION}. Upgrade "
                f"openshots, or set {PATH_VARIABLE} to use another file."
            )
        if not self._checked:
            # Checksums protect what is read. This also finds what would be missing.
            report = database.execute("PRAGMA integrity_check(1)").fetchone()[0]
            if report != "ok":
                raise self._damaged(report)
            self._checked.append(True)
        if version == 1:
            self._upgrade(database)

    def _upgrade(self, database: sqlite3.Connection) -> None:
        """Add the accounts to a file of version 1. All its runs were public."""
        database.execute("BEGIN IMMEDIATE")
        version = database.execute("PRAGMA user_version").fetchone()[0]
        # Another process may have done it in the meantime.
        if version == 1:
            old = f"SELECT seq, {OLD_COLUMNS}, sha256 FROM runs"
            rows = database.execute(old).fetchall()
            database.execute("ALTER TABLE runs ADD COLUMN account TEXT")
            known = {(row[2], row[3]) for row in rows}
            for seq, *row, sha256 in rows:
                if _row_sha(row) != sha256:
                    raise self._damaged("a run does not have its checksum")
                # Version 1 kept the password that an address can have.
                address = row[2] and without_password(row[2])
                if (row[1], address) not in known:
                    known.add((row[1], address))
                    row[2] = address
                database.execute(
                    "UPDATE runs SET server = ?, sha256 = ? WHERE seq = ?",
                    (row[2], _row_sha([*row, None]), seq),
                )
            database.execute("DROP INDEX runs_id")
            database.execute(next(s for s in SCHEMA if "INDEX runs_id" in s))
            database.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        database.execute("COMMIT")


@dataclass
class UnsavedRuns:
    """A local store that is only read, and more runs that are kept in memory."""

    store: LocalStore
    _unsaved: dict[str, tuple[Run, Histogram]] = field(default_factory=dict)
    _forms: dict[str, str] = field(default_factory=dict)

    def add(
        self, runs: Sequence[tuple[Run, Histogram]], forms: Sequence[str] = ()
    ) -> None:
        """Keep runs as one batch, which comes after all those of the store."""
        batch = FIRST_UNSAVED_BATCH + len(self._unsaved)
        for run, histogram in runs:
            self._unsaved.setdefault(run.id, (replace(run, batch=batch), histogram))
        self._forms.update({_sha(form): form for form in forms})

    def find(
        self, query: Query, server: str | None = None, account: str | None = None
    ) -> list[Run]:
        found = {run.id: run for run in self.store.find(query, server, account)}
        for run, _ in self._unsaved.values():
            if query.accepts(run):
                found.setdefault(run.id, run)
        return list(found.values())

    def histogram(self, run: Run) -> Histogram:
        if run.batch >= FIRST_UNSAVED_BATCH:
            return self._unsaved[run.id][1]
        return self.store.histogram(run)

    def form(self, run: Run) -> str | None:
        if run.batch >= FIRST_UNSAVED_BATCH:
            return self._forms.get(run.physical or "")
        return self.store.form(run)


def _sha(content: bytes | str) -> str:
    data = content.encode() if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


def _row_sha(row: Sequence[Any]) -> str:
    return _sha(json.dumps(list(row)))


def _to_row(run: Run, histogram_sha256: str) -> tuple[Any, ...]:
    return (
        run.batch,
        run.id,
        run.server,
        run.backend,
        run.width,
        run.options,
        run.exact,
        run.physical,
        None if run.outputs is None else json.dumps(run.outputs),
        run.shots,
        None if run.executed_from is None else run.executed_from.isoformat(),
        None if run.executed_to is None else run.executed_to.isoformat(),
        run.calibration_id,
        json.dumps(run.details),
        histogram_sha256,
        run.account,
    )


def _from_row(row: Sequence[Any]) -> Run:
    batch, id, server, backend, width, options, exact, physical, outputs = row[:9]
    shots, executed_from, executed_to, calibration_id, details, _, account = row[9:]
    return Run(
        id=id,
        backend=backend,
        width=width,
        options=options,
        exact=exact,
        physical=physical,
        outputs=None if outputs is None else parse_outputs(json.loads(outputs)),
        shots=shots,
        server=server,
        account=account,
        executed_from=executed_from and datetime.fromisoformat(executed_from),
        executed_to=executed_to and datetime.fromisoformat(executed_to),
        calibration_id=calibration_id,
        details=json.loads(details),
        batch=batch,
    )


def parse_outputs(data: list[list[int] | None]) -> Outputs:
    return tuple(None if output is None else (output[0], output[1]) for output in data)
