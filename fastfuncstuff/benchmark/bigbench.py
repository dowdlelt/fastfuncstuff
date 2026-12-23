"""Ordered host-set launcher. The existing work CLI owns all claims and worker pools."""

from __future__ import annotations

import datetime as dt
import json
import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, closing, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from ..site_config import configured
from .watch import WORKLIST, _connect
from .work import _hms, deadline_from, disk_low, stop_requested
from .worklist import progress_of


def snapshot(root: Path):
    with closing(_connect(root / WORKLIST)) as db:
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if not meta.get("hostset"):
            raise ValueError(f"{root} is not an exported host set")
        return meta, {r["check"]: r for r in progress_of(db)}


def queue(folders, checks):
    jobs = {}
    seen = set()
    for path in folders:
        root = path.resolve()
        if (
            not (root / WORKLIST).is_file()
            or not (root / "manifests").is_dir()
            or "-submit-" in root.name
        ):
            raise ValueError(f"Expected an exported host set with manifests at {root}")
        meta, rows = snapshot(root)
        if meta["hostset"] in seen:
            raise ValueError(f"Duplicate host set at {root}")
        seen.add(meta["hostset"])
        order = checks or [*json.loads(meta.get("checks", "[]")), *rows]
        jobs[root] = {c: rows[c] for c in order if c in rows}
    missing = set(checks or ()) - {c for rows in jobs.values() for c in rows}
    if missing or not any(jobs.values()):
        raise ValueError(f"No units for {', '.join(sorted(missing)) or 'this selection'}")
    return jobs


def settings(args):
    from ..cli_utils import setup_device
    from ..utils import get_device, resolve_cpu_threads

    device = setup_device(args.device)
    if not args.plan:
        get_device(device.type)
        if device.type == "cuda" and device.index is not None:
            import torch

            if device.index >= torch.cuda.device_count():
                raise ValueError(f"No CUDA device {device.index}")
    cpu = device.type == "cpu"
    spec = str(device).replace(":", ",")
    if cpu and args.device and "," in args.device:
        n = int(args.device.split(",")[1])
        if args.threads is not None and args.threads != n:
            raise ValueError("Conflicting -threads and -device cpu,N")
        args.threads = n
    available = resolve_cpu_threads()[0]
    threads = args.threads if args.threads is not None else min(4, available) if cpu else available
    # The pool divides a limit by rounding up per worker. A bounded smoke must be exact.
    workers = (
        args.workers if args.workers is not None else (0 if cpu and args.max_units is None else 1)
    )
    if workers < 0 or threads < 1 or (args.max_units is not None and args.max_units < 1):
        raise ValueError("Use positive threads and unit counts, and nonnegative workers")
    if workers != 1 and (not cpu or args.max_units is not None):
        raise ValueError("GPU runs and -max_units require -workers 1")
    return [
        "-device",
        spec,
        "-workers",
        str(workers),
        "-threads",
        str(threads),
        "-sides",
        args.sides,
        *([] if getattr(args, "warm", True) else ["-cold"]),
    ]


def _submit(root: Path, out: Path) -> None:
    from .hostset import submit

    out.mkdir(exist_ok=True)
    submit(root, out)


def current_unit(root, check):
    """Show the oldest active unit, including its tool even when the worker is quiet."""
    with closing(_connect(root / WORKLIST)) as db:
        row = db.execute(
            "SELECT id,dataset,claimed_at FROM units WHERE check_name=? AND status='running' ORDER BY claimed_at LIMIT 1",
            (check,),
        ).fetchone()
    if not row:
        return ""
    unit, dataset, start = row
    log = root / "units" / check / dataset / f"unit{unit:06d}" / "commands.log"
    stage = ""
    with suppress(FileNotFoundError):
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 65536))
            for line in reversed(f.read().decode(errors="replace").splitlines()):
                if line.startswith("$ "):
                    parts = line[2:].split()
                    if parts:
                        stage = Path(parts[0]).name
                        if parts[1:2] == ["-m"] and len(parts) > 2:
                            stage = parts[2].split(".")[-1]
                    break
    return f"  {dataset}  ·  unit {unit}  ·  {_hms(time.time() - start) if start else '?'}  {stage}"


def render(jobs, active=None, *, live=False):
    width = min(100, max(20, shutil.get_terminal_size().columns - 2))

    def style(text, code):
        text = "".join(ch for ch in text if ch.isprintable())[:width]
        return f"\033[{code}m{text}\033[0m" if live and "NO_COLOR" not in os.environ else text

    lines = []
    totals = [0] * 5
    for root, rows in jobs.items():
        if not rows:
            continue
        lines.append(
            style(f"  {root.name}    ·    {shutil.disk_usage(root).free / 1e9:.0f} GB free", "1;36")
        )
        for check, r in rows.items():
            counts = [r[k] for k in ("done", "running", "pending", "failed", "excluded")]
            totals = [a + b for a, b in zip(totals, counts, strict=True)]
            done, run, left, fail, skip = counts
            total = sum(counts)
            n = int(12 * (done + fail + skip) / total)
            running = (active == (root, check) and left) or run
            prefix = "▶" if running else "!" if fail else "✓" if not left else "·"
            eta = _hms(left * r["median_s"] / run) if run and left and r["median_s"] else "-"
            line = f"{prefix} {check:<14} {'█' * n}{'░' * (12 - n)} {done:4}/{total:<4} {run:4} {left:5} {fail:5} {skip:5} {eta:>8}"
            lines.append(
                style(line, "1;33" if running else "31" if fail else "32" if not left else "0")
            )
            if run and live:
                lines.append(style(current_unit(root, check), "36"))
    done, run, left, fail, skip = totals
    total = sum(totals)
    pct = (done + fail + skip) / total
    slots = max(1, width - 24)
    n = int(slots * pct)
    return "\n".join(
        [
            style(f"  BIGBENCH   {'━' * n}{'─' * (slots - n)}   {pct:5.1%}", "1;36"),
            style(
                f"  {done}/{total} done    {run} active    {left} queued    {fail} failed    {skip} excluded",
                "1",
            ),
            style(
                "  Check            Progress      Done/All   Run  Left  Fail  Skip      ETA", "2"
            ),
            *lines,
        ]
    )


class Display:
    def __init__(self):
        self.live = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.lines = 0
        self.previous = ""

    def update(self, jobs, active=None, detail=""):
        view = render(jobs, active, live=self.live)
        width, height = shutil.get_terminal_size()
        if detail:
            view += "\n  " + "".join(c for c in detail if c.isprintable())[: max(1, width - 4)]
        if view == self.previous:
            return
        if self.live and 0 < self.lines < height:
            print(f"\033[{self.lines}A\033[J", end="")
        print(view, flush=True)
        self.lines = len(view.splitlines())
        self.previous = view


def refresh(jobs):
    for root, rows in jobs.items():
        if rows:
            _, current = snapshot(root)
            for check in rows:
                rows[check] = current[check]


def worker_env(root):
    env = {"FFS_BENCH_ROOT": str(root)}
    if configured("tpm") is None and (root.parent / "TPM.nii").is_file():
        env.setdefault("FFS_TPM", str(root.parent / "TPM.nii"))
    return env


def command_line(root, cmd):
    assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in worker_env(root).items())
    return f"{assignments} {shlex.join(cmd)}"


def launch(cmd, root, log, jobs, check, every=None):
    """``every``: (seconds, function) to call that often while the workers run."""
    if "-run" in cmd:
        print(f"\n▶ {root.name} / {check}   log {log}", flush=True)
    with log.open("ab") as out:
        out.write((command_line(root, cmd) + "\n").encode())
        out.flush()
        child = subprocess.Popen(
            cmd,
            env={**os.environ, **worker_env(root)},
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        display = Display()
        called = time.time()
        try:
            while child.poll() is None:
                if every is not None and time.time() - called >= every[0]:
                    every[1]()
                    called = time.time()
                # A temporary read lock on a reporting connection must never kill a fit.
                with suppress(sqlite3.OperationalError):
                    refresh(jobs)
                with log.open("rb") as f:
                    f.seek(max(0, os.fstat(f.fileno()).st_size - 2048))
                    tail = f.read().decode(errors="replace").strip().splitlines()
                detail = (
                    tail[-1]
                    if tail and not tail[-1].startswith("FFS_BENCH_ROOT=")
                    else "Starting workers…"
                )
                if stop_requested():
                    detail = "Stop requested. Finishing active units before packaging. Ctrl-C again forces exit."
                with suppress(sqlite3.OperationalError):
                    display.update(jobs, (root, check), detail)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                from .workers import stop_tree

                stop_tree(child.pid)
                child.wait()
    if child.returncode:
        raise RuntimeError(f"Worker exited {child.returncode}. See {log}")
    refresh(jobs)
    if "-run" in cmd:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 8192))
            last = next(
                (
                    line
                    for line in reversed(f.read().decode(errors="replace").splitlines())
                    if "done: wall " in line or "FAILED:" in line
                ),
                "",
            )
        if last:
            print(last.strip(), flush=True)


def compact_store(root):
    """Gzip the references the last check stored, now that no worker is being timed."""
    from .refstore import compact, store_root

    store = store_root(root / "units")
    if store is None or not store.is_dir():
        return
    try:
        freed = compact(store)
    except (OSError, subprocess.CalledProcessError) as exc:  # saves space only: never ends a run
        print(f"Reference store not compressed: {exc}", flush=True)
        return
    if freed > 1e8:
        print(f"Reference store gzipped, {freed / 1e9:.1f} GB freed", flush=True)


def locked(root):
    """The launcher holds the queue locks across checks, including during submit."""
    import fcntl

    try:
        with (root / ".bigbench.lock").open() as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


@contextmanager
def drain_on_interrupt():
    """Workers live in separate sessions. A run-specific file reaches pool children
    even when the signal arrives between worker launches."""
    with TemporaryDirectory(prefix="ffs-bigbench-") as directory:
        marker = Path(directory) / "stop"
        previous = os.environ.get("FFS_BENCH_STOP_FILE")
        os.environ["FFS_BENCH_STOP_FILE"] = str(marker)

        def request_stop(signum, frame):
            if marker.exists():
                raise KeyboardInterrupt
            marker.touch()

        handlers = {
            sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            yield
        finally:
            for sig, old in handlers.items():
                signal.signal(sig, old)
            if previous is None:
                os.environ.pop("FFS_BENCH_STOP_FILE", None)
            else:
                os.environ["FFS_BENCH_STOP_FILE"] = previous


def execute(args):
    jobs = queue(args.folders, args.checks)
    display = Display()
    display.update(jobs)
    if args.watch:
        # A stopped one-unit job can leave six pending. A killed job may also leave a
        # running claim. The queue lock tells us when the owning launcher actually left.
        while any(locked(root) for root in jobs):
            time.sleep(3)
            refresh(jobs)
            display.update(jobs)
        if any(r["running"] for rows in jobs.values() for r in rows.values()):
            print(
                "No BigBench launcher holds the queue. Check for independent workers or interrupted claims."
            )
        return 0
    flags = settings(args)
    stop = deadline_from(args.until)
    if stop is not None:
        flags += ["-until", dt.datetime.fromtimestamp(stop).isoformat(timespec="seconds")]
    device, workers, threads, sides = flags[1:8:2]
    pool = "auto" if workers == "0" else workers
    worker = "worker" if pool == "1" else "workers"
    thread = "thread" if threads == "1" else "threads"
    budget = "all pending" if args.max_units is None else f"limit {args.max_units}"
    budget += "    ·    cold start" if "-cold" in flags else "    ·    warm start (ffs_daemon)"
    print(
        f"  {device.upper()}    ·    {pool} {worker} × {threads} {thread}    ·    {sides} sides    ·    {budget}",
        flush=True,
    )
    if stop is not None:
        print(f"  Stop claiming at {flags[-1]} local time")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with ExitStack() as locks:
        if not args.plan:
            import fcntl

            locks.enter_context(drain_on_interrupt())
            for root in jobs:
                handle = locks.enter_context((root / ".bigbench.lock").open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"{root} is already in a running queue. Use -watch.") from exc
            refresh(jobs)
            for root in jobs:
                if any(
                    r["running"] and not (args.reset_running and check in jobs[root])
                    for check, r in snapshot(root)[1].items()
                ):
                    raise ValueError(
                        f"{root} has running units. Verify all workers exited before using -reset_running."
                    )
        run = run_endless if args.endless else run_queue
        return run(jobs, args, flags, stop, stamp)


SUBMIT_EVERY_S = 1800.0
ENDLESS_CACHE_GB = 60.0


def run_endless(jobs, args, flags, stop, stamp):
    """One pool over every check of a folder at once, sharing the time between them, and a
    disk that stays level: no reference store (new units never meet a stored reference), a
    cache of the folder's own that drops each input after its last use, and unit files
    deleted once scored. The submit folder is refreshed as it goes."""
    from .worklist import Worklist

    os.environ["FFS_BENCH_REFSTORE"] = "off"
    os.environ.setdefault("FFS_BENCH_CACHE_GB", f"{ENDLESS_CACHE_GB:g}")
    failed = False
    remaining = args.max_units
    for root, rows in jobs.items():
        base = [sys.executable, "-u", "-m", "fastfuncstuff.benchmark.work", "-root", str(root)]
        cmds = []
        if args.reset_running and any(r["running"] for r in rows.values()):
            cmds += [
                [*base, "-reset_running", "-check", c] for c, r in rows.items() if r["running"]
            ]
        if args.retry_failed:
            cmds += [[*base, "-retry_failed", "-check", c] for c, r in rows.items() if r["failed"]]
        cmd = [*base, "-run", "-balance", *flags]
        cmd += ["-checks", *args.checks] if args.checks else []
        cmd += ["-max_units", str(remaining)] if remaining is not None else []
        cmds.append(cmd)
        if args.plan:
            for c in cmds:
                print(command_line(root, c))
            continue
        if stop_requested(stop) or remaining == 0:
            break
        (root / "cache").mkdir(exist_ok=True)
        wl = Worklist(root / WORKLIST)
        wl.set_meta(keep="scores")
        wl.close()
        out = root.with_name(f"{root.name}-submit-{stamp}")

        def refresh_submit(root=root, out=out):
            try:  # a busy database, or a unit's file deleted under it: next time
                _submit(root, out)
            except (sqlite3.OperationalError, OSError) as exc:
                print(f"Submit folder not refreshed: {exc}", flush=True)

        before = {c: dict(r) for c, r in rows.items()}
        for c in cmds:
            launch(c, root, root / f"bigbench-{stamp}-endless.log", jobs, "every check",
                   every=None if args.no_submit else (SUBMIT_EVERY_S, refresh_submit))  # fmt: skip
        if not args.no_submit:
            _submit(root, out)
        ran = {c: sum(r[k] - before[c][k] for k in ("done", "failed", "excluded")) for c, r in rows.items()}  # fmt: skip
        if remaining is not None:
            remaining = max(0, remaining - sum(ran.values()))
        for c, r in rows.items():
            if (n := r["failed"] - before[c]["failed"]) > 0:
                print(f"{n} failed in {c}")
                failed = True
        if not args.no_submit:
            print(f"SYNC {out}", flush=True)
        if low := disk_low(root):
            raise RuntimeError(f"{root} disk low ({low}). Remaining work stays pending.")
        left = sum(r["pending"] for r in rows.values())
        print(f"{root.name}: {sum(ran.values())} units run, {left} still queued")
    return int(failed)


def run_queue(jobs, args, flags, stop, stamp):
    remaining = args.max_units
    failed = False
    low = None
    for root, rows in jobs.items():
        base = [sys.executable, "-u", "-m", "fastfuncstuff.benchmark.work", "-root", str(root)]
        ran = False
        for check, r in rows.items():
            recover = r["running"] if args.reset_running else 0
            count = r["pending"] + (r["failed"] if args.retry_failed else 0) + recover
            if stop_requested(stop) or remaining == 0:
                break
            if not count:
                continue
            if not args.plan and (low := disk_low(root)):
                break
            if Path(check).name != check:
                raise ValueError(f"Invalid check name {check!r}")
            log = root / f"bigbench-{stamp}-{check}.log"
            cmds = []
            if recover:
                cmds.append([*base, "-reset_running", "-check", check])
            if args.retry_failed and r["failed"]:
                cmds.append([*base, "-retry_failed", "-check", check])
            cmd = [*base, "-run", "-check", check, *flags]
            if remaining is not None:
                # Curation can skip a claim before work increments its completion counter.
                # Bound the eligible IDs too, so a smoke never touches extra subjects.
                limit = min(count, remaining)
                if limit < count:
                    with closing(_connect(root / WORKLIST)) as db:
                        ids = db.execute(
                            "SELECT id FROM units WHERE check_name=? AND (status='pending' OR (? AND status='failed') OR (? AND status='running')) ORDER BY id LIMIT ?",
                            (check, args.retry_failed, args.reset_running, limit),
                        )
                        subset = ["-unit_ids", *(str(row[0]) for row in ids)]
                        if len(subset) == 1:
                            raise RuntimeError(f"Queue changed while selecting {check}")
                        for reset in cmds:
                            reset.extend(subset)
                        cmd.extend(subset)
                cmd += ["-max_units", str(limit)]
                remaining -= limit
            cmds.append(cmd)
            before_run = r
            for cmd in cmds:
                if args.plan:
                    print(command_line(root, cmd))
                else:
                    # Resets refresh the rows. A bounded retry can leave old failures
                    # and interrupted claims outside the selected IDs.
                    before_run = rows[check]
                    launch(cmd, root, log, jobs, check)
            ran = True
            if not args.plan:
                compact_store(root)
            if not args.plan and not args.no_submit:
                # after every check, into this run's one folder: a four-day run can be
                # synced (and ingested) at any point, not only when it ends
                _submit(root, root.with_name(f"{root.name}-submit-{stamp}"))
            if not args.plan:
                after = rows[check]
                new_failures = after["failed"] - before_run["failed"]
                if new_failures > 0:
                    print(f"{new_failures} failed in {check}. See {log}")
                    failed = True
                if stop_requested(stop) or (after["pending"] and (low := disk_low(root))):
                    break
                if after["pending"] and after["pending"] >= before_run["pending"]:
                    raise RuntimeError(f"No progress on {check}. See {log}")
                if after["running"] > before_run["running"] or (
                    after["pending"] and remaining != 0
                ):
                    raise RuntimeError(f"Unfinished {check}. See {log}")
        if ran and not args.no_submit:
            out = root.with_name(f"{root.name}-submit-{stamp}")
            if args.plan:
                print(shlex.join([*base, "-submit", str(out)]))
            else:
                _submit(root, out)
                print(f"SYNC {out}", flush=True)
        if low:
            raise RuntimeError(f"{root} disk low ({low}). Remaining work stays pending.")
    if not args.plan:
        Display().update(jobs)
        if stop_requested():
            print("Stopped after active units. Remaining work stays pending.")
            return 130
        if not any(r["pending"] or r["running"] for rows in jobs.values() for r in rows.values()):
            outstanding = sum(r["failed"] for rows in jobs.values() for r in rows.values())
            if outstanding:
                print(f"No pending units. {outstanding} failed earlier or during this run.")
            else:
                print("Queue finished.")
        elif remaining == 0:
            print("Unit limit reached. Remaining work is unchanged.")
        elif stop is not None and time.time() >= stop:
            print("Deadline reached. Remaining work stays pending.")
    return int(failed)
