"""Benchmark worklist: one SQLite file that holds what to run, what ran, and what it scored.

The unit of work is one check on one slice of one dataset (a run, a session, a subject
pair). "More subjects" means inserting rows; a runner claims the next pending unit,
fetches its inputs, runs reference and ffs, scores, prunes, and records everything here.
Rows are never deleted when files are pruned, so any result can be traced to the exact
inputs, versions and command that produced it, and regenerated from them.

Parallel workers (work -workers) each own their cores and thread budget, so timings stay
clean; they write a unit's rows between long tool runs, so SQLite's single writer is no limit.
Results from other machines arrive as host sets (hostset.py): separate databases registered
in ``hostsets``, never merged into these tables.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import stat
import time
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# A finished unit keeps smaller undeclared files (logs, JSON, .1D, stamps): see sweep.
SWEEP_MIN_BYTES = 1 << 20
BALANCE_STEP_S = 300.0  # checks within this much time of each other take turns by unit

SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
    id INTEGER PRIMARY KEY,
    check_name TEXT NOT NULL,
    dataset TEXT NOT NULL,
    unit_key TEXT NOT NULL,          -- canonical JSON: {"sub":..,"ses":..,"task":..,"run":..}
    inputs TEXT NOT NULL,            -- JSON list of dataset-relative paths
    status TEXT NOT NULL DEFAULT 'pending',
    -- pending | running | awaiting_ref | done | failed
    claimed_by TEXT,
    claimed_at REAL,
    finished_at REAL,
    error TEXT,
    added_at REAL NOT NULL,
    UNIQUE (check_name, dataset, unit_key)
);
CREATE TABLE IF NOT EXISTS provenance (
    unit_id INTEGER NOT NULL REFERENCES units(id),
    side TEXT NOT NULL,              -- ref | ffs | inputs | host
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (unit_id, side, key)
);
CREATE TABLE IF NOT EXISTS metrics (
    unit_id INTEGER NOT NULL REFERENCES units(id),
    judge TEXT NOT NULL,             -- reference | truth | heldout
    metric TEXT NOT NULL,
    value REAL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (unit_id, judge, metric)
);
CREATE TABLE IF NOT EXISTS timings (
    unit_id INTEGER NOT NULL REFERENCES units(id),
    side TEXT NOT NULL,              -- ref | ffs
    device TEXT NOT NULL,            -- cpu | cuda | mps ; the reference is cpu
    seconds REAL NOT NULL,
    threads INTEGER,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (unit_id, side, device)
);
-- Every score and time ever recorded, never overwritten (metrics/timings hold the latest):
-- a warm pass after a cold one, or a rerun on new code, keeps the earlier numbers to compare.
CREATE TABLE IF NOT EXISTS metrics_history (
    unit_id INTEGER NOT NULL,
    judge TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL,
    recorded_at REAL NOT NULL,
    run TEXT                         -- the run that wrote it: "<start epoch> <cold|warm>"
);
CREATE TABLE IF NOT EXISTS timings_history (
    unit_id INTEGER NOT NULL,
    side TEXT NOT NULL,
    device TEXT NOT NULL,
    seconds REAL NOT NULL,
    threads INTEGER,
    recorded_at REAL NOT NULL,
    run TEXT
);
CREATE INDEX IF NOT EXISTS metrics_history_unit ON metrics_history (unit_id);
CREATE INDEX IF NOT EXISTS timings_history_unit ON timings_history (unit_id);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,            -- a host set's identity: hostset (uuid), label, ...
    value TEXT
);
CREATE TABLE IF NOT EXISTS hostsets (
    uuid TEXT PRIMARY KEY,           -- one row per ingested host set; re-ingest replaces it
    label TEXT NOT NULL,
    path TEXT NOT NULL,
    hostname TEXT,
    cpu_model TEXT,
    n_done INTEGER,
    n_failed INTEGER,
    ingested_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    unit_id INTEGER NOT NULL REFERENCES units(id),
    path TEXT NOT NULL,
    bytes INTEGER,
    retention TEXT NOT NULL,         -- keep | host | judged | regenerable (see checks/base.py)
    pruned_at REAL,
    PRIMARY KEY (unit_id, path)
);
CREATE TABLE IF NOT EXISTS revalidations (
    check_name TEXT NOT NULL,        -- work -revalidate: a stored run rerun on newer code
    unit_id INTEGER NOT NULL,
    host TEXT NOT NULL,              -- whose stored run was compared ('local' or a host set)
    from_sha TEXT NOT NULL,          -- the stored run's code
    to_sha TEXT NOT NULL,            -- the rerun's code
    agree INTEGER NOT NULL,          -- 1: every ffs score within tolerance
    n_metrics INTEGER NOT NULL,
    worst TEXT,                      -- JSON: the scores that moved most, old -> new
    created_at REAL NOT NULL,
    PRIMARY KEY (check_name, unit_id, from_sha, to_sha)
);
"""


def canonical_key(key: dict[str, Any]) -> str:
    return json.dumps({k: key[k] for k in sorted(key) if key[k] not in (None, "")}, sort_keys=True)


def worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


class Worklist:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.run: str | None = None  # tags history rows; the runner sets it per unit

    def _migrate(self) -> None:
        """Columns added on 2026-12-16 to worklists made before."""

        def cols(table: str) -> set[str]:
            return {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}

        if "priority" not in cols("units"):
            # 0: no run on current code; 1: current runs all unverified; 2: new coverage
            self.db.execute("ALTER TABLE units ADD COLUMN priority INTEGER NOT NULL DEFAULT 2")
        if "calibrate" not in cols("units"):
            # 1: refit (and time) the references even when stored (export -calibrate)
            self.db.execute("ALTER TABLE units ADD COLUMN calibrate INTEGER NOT NULL DEFAULT 0")
        for t in ("timings", "timings_history"):
            if "protocol" not in cols(t):
                # how the time was taken; NULL: before gzip left the clock (19bf54ed)
                self.db.execute(f"ALTER TABLE {t} ADD COLUMN protocol TEXT")
        # History began 12-16; seed it once with what the tables held, so the first rerun
        # of a unit (a calibration refit above all) leaves the older numbers to compare.
        if self.meta("history_seeded") is None:
            with self._tx():
                self.db.execute(
                    "INSERT INTO timings_history (unit_id, side, device, seconds, threads,"
                    " recorded_at, run, protocol) SELECT unit_id, side, device, seconds,"
                    " threads, recorded_at, 'seeded', protocol FROM timings WHERE recorded_at <"
                    " (SELECT COALESCE(MIN(recorded_at), 1e18) FROM timings_history)"
                )
                self.db.execute(
                    "INSERT INTO metrics_history SELECT unit_id, judge, metric, value,"
                    " recorded_at, 'seeded' FROM metrics WHERE recorded_at <"
                    " (SELECT COALESCE(MIN(recorded_at), 1e18) FROM metrics_history)"
                )
                self.db.execute(
                    "INSERT OR REPLACE INTO meta VALUES ('history_seeded', ?)", (str(time.time()),)
                )

    def close(self) -> None:
        self.db.close()

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row["value"]

    def set_meta(self, **values: str) -> None:
        with self._tx():
            for k, v in values.items():
                self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, v))

    @contextmanager
    def _tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    # -- planning ----------------------------------------------------------

    def add_units(
        self, check: str, dataset: str, units: Iterable[tuple[dict[str, Any], list[str]]]
    ) -> int:
        """Insert (key, inputs) units; existing ones are left untouched. Returns # new."""
        now = time.time()
        n = 0
        with self._tx():
            for key, inputs in units:
                cur = self.db.execute(
                    "INSERT OR IGNORE INTO units (check_name, dataset, unit_key, inputs, added_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (check, dataset, canonical_key(key), json.dumps(inputs), now),
                )
                n += cur.rowcount
        return n

    # -- running -----------------------------------------------------------

    def claim_next(
        self,
        check: str | None = None,
        dataset: str | None = None,
        known_checks: Iterable[str] | None = None,
        rerun_only: bool = False,
        prefer: Iterable[int] = (),
        datasets: Iterable[str] = (),
        ids: Iterable[int] = (),
        balance: bool = False,
    ) -> sqlite3.Row | None:
        """Atomically take the next pending unit (optionally of one check / dataset).

        Round-robin over (check, dataset): every pair's first pending unit goes before any
        pair's second, so a night cut off at its stop time still covers every dataset and
        check instead of finishing one and never reaching the rest. ``known_checks`` leaves
        units of checks this runner cannot load (planned by newer code) pending. ``rerun_only``
        takes only units that finished before (sent back by ``-redo`` or ``-retry_failed``),
        leaving never-run ones, such as those exported to other hosts, for later.
        ``prefer`` (unit ids: those whose inputs are already downloaded) go before the rest,
        after a new check's first unit: one download then serves every check of that run.
        ``balance`` puts the check this worklist has spent the least time on first."""
        with self._tx():
            rows = self._pending(1, check, dataset, known_checks, rerun_only, prefer, datasets, ids,
                                 balance)  # fmt: skip
            if not rows:
                return None
            row = rows[0]
            self.db.execute(
                "UPDATE units SET status='running', claimed_by=?, claimed_at=?, error=NULL"
                " WHERE id=?",
                (worker_id(), time.time(), row["id"]),
            )
        return self.db.execute("SELECT * FROM units WHERE id=?", (row["id"],)).fetchone()

    def peek_next(self, n: int = 1, **selection: Any) -> list[sqlite3.Row]:
        """The next ``n`` units :meth:`claim_next` would take, left pending."""
        with self._tx():
            return self._pending(n, **selection)

    def _pending(
        self,
        n: int,
        check: str | None = None,
        dataset: str | None = None,
        known_checks: Iterable[str] | None = None,
        rerun_only: bool = False,
        prefer: Iterable[int] = (),
        datasets: Iterable[str] = (),
        ids: Iterable[int] = (),
        balance: bool = False,
    ) -> list[sqlite3.Row]:
        """Pending units in claim order. Call inside a transaction."""
        where, args = ["status = 'pending'"], []
        if check:
            where.append("check_name = ?")
            args.append(check)
        if dataset:
            where.append("dataset = ?")
            args.append(dataset)
        if names_ds := list(datasets):  # e.g. the local-only datasets no other host has
            where.append(f"dataset IN ({','.join('?' * len(names_ds))})")
            args += names_ds
        if only := list(ids):  # the pool's units to rerun alone after a memory stop
            where.append(f"id IN ({','.join('?' * len(only))})")
            args += only
        if rerun_only:
            where.append("finished_at IS NOT NULL")
        if known_checks is not None:
            names = list(known_checks)
            where.append(f"check_name IN ({','.join('?' * len(names))})")
            args += names
        self.db.execute("CREATE TEMP TABLE IF NOT EXISTS prefer (id INTEGER PRIMARY KEY)")
        self.db.execute("DELETE FROM prefer")
        self.db.executemany("INSERT OR IGNORE INTO prefer VALUES (?)", [(i,) for i in prefer])
        self.db.execute("CREATE TEMP TABLE IF NOT EXISTS turn (name TEXT PRIMARY KEY, n INTEGER)")
        self.db.execute("DELETE FROM turn")
        if balance:
            # In steps, so that among checks about level a unit already downloaded goes first
            self.db.executemany(
                "INSERT INTO turn VALUES (?, ?)",
                [(c, int(s // BALANCE_STEP_S)) for c, s in self.time_spent().items()],
            )
        return self.db.execute(
            # Rank over all of a pair's units, not just the pending ones, or the rank
            # restarts at 1 after every claim and the order collapses back to by-id.
            # A check's very first unit goes ahead of everything: a newly added check
            # is smoke-tested at the next unit boundary, not hours into the night.
            "SELECT * FROM (SELECT *,"
            " ROW_NUMBER() OVER (PARTITION BY check_name, dataset ORDER BY id) AS rr,"
            " ROW_NUMBER() OVER (PARTITION BY check_name ORDER BY id) AS cr FROM units)"
            f" WHERE {' AND '.join(where)}"
            " ORDER BY priority, cr > 1,"
            " COALESCE((SELECT n FROM turn WHERE name = check_name), 0),"
            " id NOT IN (SELECT id FROM prefer), rr, id LIMIT ?",
            [*args, n],
        ).fetchall()

    def time_spent(self) -> dict[str, float]:
        """Seconds each check has taken here: finished units at their wall time, running ones
        at their check's mean so far. Where no unit of a check has finished, a running one
        counts as an average unit of any check, or, before anything has finished, as one
        step each, which shares by number of units."""
        rows = self.db.execute(
            "SELECT check_name, SUM(status='running'), SUM(finished_at IS NOT NULL AND"
            " status!='running' AND claimed_at IS NOT NULL), SUM(CASE WHEN finished_at IS NOT NULL"
            " AND status!='running' THEN MAX(finished_at - claimed_at, 0) END)"
            " FROM units GROUP BY check_name"
        ).fetchall()
        n_all = sum(r[2] or 0 for r in rows)
        any_unit = sum(r[3] or 0.0 for r in rows) / n_all if n_all else BALANCE_STEP_S
        return {
            name: (wall or 0.0) + (run or 0) * ((wall or 0.0) / n if n else any_unit)
            for name, run, n, wall in rows
        }

    def failing_checks(self, since: float, in_a_row: int) -> set[str]:
        """Checks whose last ``in_a_row`` units finished after ``since`` all failed."""
        out = set()
        for (name,) in self.db.execute("SELECT DISTINCT check_name FROM units").fetchall():
            last = self.db.execute(
                "SELECT status FROM units WHERE check_name=? AND finished_at>=? AND status IN"
                " ('done', 'failed') ORDER BY finished_at DESC LIMIT ?",
                (name, since, in_a_row),
            ).fetchall()
            if len(last) == in_a_row and all(r[0] == "failed" for r in last):
                out.add(name)
        return out

    def finish(self, unit_id: int, status: str = "done", error: str | None = None) -> None:
        self.db.execute(
            "UPDATE units SET status=?, finished_at=?, error=? WHERE id=?",
            (status, time.time(), error, unit_id),
        )

    def reset(
        self, status: str = "failed", check: str | None = None, ids: Iterable[int] | None = None
    ) -> int:
        """Return units in ``status`` (e.g. failed, or running after a crash) to pending."""
        q, args = "UPDATE units SET status='pending', claimed_by=NULL WHERE status=?", [status]
        if check:
            q += " AND check_name=?"
            args.append(check)
        if ids is not None:
            only = list(ids)
            q += f" AND id IN ({','.join('?' * len(only))})"
            args.extend(only)
        return self.db.execute(q, args).rowcount

    # -- recording ---------------------------------------------------------

    def record_provenance(self, unit_id: int, side: str, values: dict[str, Any]) -> None:
        with self._tx():
            for k, v in values.items():
                self.db.execute(
                    "INSERT OR REPLACE INTO provenance VALUES (?, ?, ?, ?)",
                    (unit_id, side, k, v if isinstance(v, str) else json.dumps(v)),
                )

    def record_metrics(self, unit_id: int, judge: str, values: dict[str, float | None]) -> None:
        now = time.time()
        with self._tx():
            for k, v in values.items():
                row = (unit_id, judge, k, None if v is None else float(v), now)
                self.db.execute("INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?, ?)", row)
                self.db.execute(
                    "INSERT INTO metrics_history VALUES (?, ?, ?, ?, ?, ?)", (*row, self.run)
                )

    def drop_metrics_before(
        self, unit_id: int, since: float, keep_suffixes: tuple[str, ...] = ()
    ) -> int:
        """Delete the unit's scores recorded before ``since`` (the run that just finished did
        not re-record them), except reference-only metrics (``report_spec.is_reference_metric``
        with ``keep_suffixes``).

        A rerun overwrites only what it scores again. An ffs-only run (``-sides ffs``) skips
        the reference, and so every comparison against it; without this, the old comparison
        stayed on a unit now marked as run on current code, and the report showed the old
        score as current (moco, slicetime, reml on 2026-12-02). Reference-side scores
        (``keep_suffixes`` = the spec's references) do not age with our code and stay."""
        rows = self.db.execute(
            "SELECT judge, metric FROM metrics WHERE unit_id=? AND recorded_at<?", (unit_id, since)
        ).fetchall()
        from .report_spec import is_reference_metric

        drop = [
            (r["judge"], r["metric"])
            for r in rows
            if not is_reference_metric(r["metric"], keep_suffixes)
        ]
        with self._tx():
            for judge, metric in drop:
                self.db.execute(
                    "DELETE FROM metrics WHERE unit_id=? AND judge=? AND metric=?",
                    (unit_id, judge, metric),
                )
        return len(drop)

    def record_timing(
        self,
        unit_id: int,
        side: str,
        device: str,
        seconds: float,
        threads: int | None = None,
        protocol: str | None = None,
    ) -> None:
        row = (unit_id, side, device, seconds, threads, time.time())
        self.db.execute(
            "INSERT OR REPLACE INTO timings (unit_id, side, device, seconds, threads,"
            " recorded_at, protocol) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (*row, protocol),
        )
        self.db.execute(
            "INSERT INTO timings_history (unit_id, side, device, seconds, threads, recorded_at,"
            " run, protocol) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (*row, self.run, protocol),
        )

    def record_artifact(self, unit_id: int, path: Path, retention: str) -> None:
        p = Path(path)
        size = p.stat().st_size if p.exists() else None
        self.db.execute(
            "INSERT OR REPLACE INTO artifacts (unit_id, path, bytes, retention) VALUES (?, ?, ?, ?)",
            (unit_id, str(p), size, retention),
        )

    def inputs_of(self, statuses: tuple[str, ...] = ("pending", "running")) -> set:
        """``(dataset, input)`` of every unit in ``statuses``."""
        q = f"SELECT dataset, inputs FROM units WHERE status IN ({','.join('?' * len(statuses))})"
        return {
            (u["dataset"], rel)
            for u in self.db.execute(q, statuses)
            for rel in json.loads(u["inputs"])
        }

    def prune(
        self,
        unit_id: int | None = None,
        under: Path | None = None,
        keep_pending_inputs: bool = False,
        skip_under: Path | None = None,
    ) -> int:
        """Delete regenerable files (rows stay, stamped), only those below ``under`` if
        given (a host set keeps its outputs and drops just the input cache). Returns bytes
        freed. ``keep_pending_inputs`` also keeps an input a pending unit will read (another
        check of the same run): the size cap is :func:`work.trim_cache`'s job.
        ``skip_under`` leaves files below it alone (the input cache, which the cap bounds)."""
        q = "SELECT unit_id, path, bytes FROM artifacts WHERE retention='regenerable' AND pruned_at IS NULL"
        args: list[Any] = []
        if unit_id is not None:
            q += " AND unit_id=?"
            args.append(unit_id)
        # Parallel workers share the input cache: a file another running unit reads stays
        # until the last unit using it is pruned.
        busy = {
            (u["dataset"], rel)
            for u in self.db.execute(
                "SELECT dataset, inputs FROM units WHERE status='running' AND id IS NOT ?",
                (unit_id,),
            )
            for rel in json.loads(u["inputs"])
        }
        if keep_pending_inputs:
            busy |= self.inputs_of(("pending",))
        freed = 0
        for row in self.db.execute(q, args).fetchall():
            p = Path(row["path"])
            if any(p.as_posix().endswith(f"/{ds}/{rel}") for ds, rel in busy):
                continue
            if under is not None and Path(under) not in p.parents:
                continue
            if skip_under is not None and Path(skip_under) in p.parents:
                continue
            if p.is_file():
                p.unlink()
                freed += row["bytes"] or 0
            self.db.execute(
                "UPDATE artifacts SET pruned_at=? WHERE unit_id=? AND path=?",
                (time.time(), row["unit_id"], row["path"]),
            )
        return freed

    def sweep(self, unit_id: int, work: Path, judged: set[Path]) -> int:
        """Delete every file of at least ``SWEEP_MIN_BYTES`` in a finished unit's work dir
        that no rule keeps: not a keep/host artifact of any run, nor read by this run's
        judges (``judged``). A check that never declared a big scratch file no longer
        leaks it (246 GB on 2026-12-16); small files (logs, JSON, .1D, reuse stamps) stay.
        A judged file of an earlier run that this run did not read is superseded and
        goes too. Returns bytes freed."""
        work = Path(work)
        if not work.is_dir():
            return 0
        keep = {
            Path(r["path"]).resolve()
            for r in self.db.execute(
                "SELECT path FROM artifacts WHERE unit_id=? AND retention IN ('keep', 'host')",
                (unit_id,),
            )
        } | {Path(p).resolve() for p in judged}
        freed, gone = 0, []
        for dirpath, _, files in os.walk(work):
            for name in files:
                p = Path(dirpath) / name
                try:
                    st = p.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_size < SWEEP_MIN_BYTES:
                    continue
                if p.resolve() in keep:
                    continue
                p.unlink()
                freed += st.st_size if st.st_nlink == 1 else 0  # a refstore link frees nothing
                gone.append(str(p))
        with self._tx():
            now = time.time()
            for path in gone:
                self.db.execute(
                    "UPDATE artifacts SET pruned_at=? WHERE unit_id=? AND path=?",
                    (now, unit_id, path),
                )
        return freed

    # -- reading -----------------------------------------------------------

    def status(self) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT check_name, dataset, status, COUNT(*) AS n FROM units"
            " GROUP BY check_name, dataset, status ORDER BY check_name, dataset, status"
        ).fetchall()

    def progress(self, now: float | None = None) -> list[dict[str, Any]]:
        return progress_of(self.db, now)

    def results(self, check: str) -> list[dict[str, Any]]:
        """One dict per finished unit: key, metrics (judge.metric), timings (side.device)."""
        out = []
        for u in self.db.execute(
            "SELECT * FROM units WHERE check_name=? AND status='done' ORDER BY id", (check,)
        ):
            row: dict[str, Any] = {
                "unit_id": u["id"],
                "dataset": u["dataset"],
                **json.loads(u["unit_key"]),
            }
            for m in self.db.execute("SELECT * FROM metrics WHERE unit_id=?", (u["id"],)):
                row[f"{m['judge']}.{m['metric']}"] = m["value"]
            for t in self.db.execute("SELECT * FROM timings WHERE unit_id=?", (u["id"],)):
                row[f"seconds.{t['side']}.{t['device']}"] = t["seconds"]
            out.append(row)
        return out


def progress_of(db: sqlite3.Connection, now: float | None = None) -> list[dict[str, Any]]:
    """Per check: unit counts by status, median wall time of a finished unit, and the
    age of its oldest running unit, the number that shows a hung tool."""
    import statistics

    now = time.time() if now is None else now
    out: dict[str, dict[str, Any]] = {}
    walls: dict[str, list[float]] = {}
    for r in db.execute(
        "SELECT check_name, status, claimed_at, finished_at FROM units ORDER BY check_name"
    ):
        d = out.setdefault(
            r["check_name"],
            {
                "check": r["check_name"],
                "pending": 0,
                "running": 0,
                "done": 0,
                "failed": 0,
                "excluded": 0,
                "oldest_running_s": None,
            },  # fmt: skip
        )
        d[r["status"]] = d.get(r["status"], 0) + 1
        if r["status"] == "done" and None not in (r["claimed_at"], r["finished_at"]):
            walls.setdefault(r["check_name"], []).append(r["finished_at"] - r["claimed_at"])
        if r["status"] == "running" and r["claimed_at"] is not None:
            age = now - r["claimed_at"]
            d["oldest_running_s"] = max(d["oldest_running_s"] or 0.0, age)
    for name, d in out.items():
        d["median_s"] = statistics.median(walls[name]) if name in walls else None
    return list(out.values())
