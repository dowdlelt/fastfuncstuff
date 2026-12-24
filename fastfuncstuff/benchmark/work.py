"""Benchmark runner: plan units into the worklist, then work through them.

    python -m fastfuncstuff.benchmark.work -plan moco -datasets ds002603 -n 2
    python -m fastfuncstuff.benchmark.work -run [-check moco] [-max_units 5]
    python -m fastfuncstuff.benchmark.work -run -device cpu -workers 0 -threads 6
    python -m fastfuncstuff.benchmark.work -status
    python -m fastfuncstuff.benchmark.work -results moco

Each unit: fetch inputs (S3 into R/cache, local trees in place) -> reference -> ffs ->
score -> record -> prune regenerable outputs and downloaded inputs. ``-keep`` skips pruning.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from fastfuncstuff._paths import get_bench_root
from fastfuncstuff.cli_help import FfsArgumentParser

from ..site_config import apply_environment


def worker_info() -> dict:
    """Which worker ran the unit, on which CPUs, with how many threads."""
    import os
    import socket

    from .workers import allowed_cpus, full_cpu_cores, l3_domains, straddles

    cpus = os.environ.get("FFS_BENCH_CPUS")
    try:  # the report drops timings from a worker split across L3 caches
        split = bool(cpus) and straddles(
            [int(c) for c in cpus.split(",")], l3_domains(full_cpu_cores())
        )
    except (OSError, ValueError):
        split = None
    return {
        "hostname": socket.gethostname(),
        "worker": os.environ.get("FFS_BENCH_WORKER", "0/1"),
        "cpus": cpus or ",".join(map(str, sorted(allowed_cpus()))),
        "threads": int(os.environ.get("OMP_NUM_THREADS") or 0) or None,
        "l3_split": split,
    }


def _manifest(manifests: Path, dataset: str) -> dict:
    from .census import apply_curation, load_manifests

    for m in load_manifests(manifests, curated=False):
        if m["dataset_id"] == dataset:
            return apply_curation(m)
    raise KeyError(f"no manifest for {dataset} in {manifests}")


def plan(wl, manifests: Path, check_name: str, datasets: list[str], n: int) -> None:
    from .census import Index
    from .checks import CHECKS
    from .fetch import source_from_manifest

    check = CHECKS[check_name]()
    for ds in datasets:
        m = _manifest(manifests, ds)
        if m.get("excluded") and check_name not in m.get("exclude_except_checks", []):
            print(f"{ds}: excluded ({m['excluded']}), skipped")
            continue
        index = Index(source_from_manifest(m).list_files())
        from .census import unit_exclusion

        units = [u for u in check.plan(m, index, n) if not unit_exclusion(m, check.name, u[0])]
        added = wl.add_units(check.name, ds, units)
        print(f"{ds}: {len(units)} units planned for {check.name}, {added} new")


def deadline_from(hhmm: str | None) -> float | None:
    """Next occurrence of HH:MM local time, as a timestamp (tomorrow if already past); or
    an ISO date and time (2026-11-30T07:00) for a run that spans more than one night."""
    if not hhmm:
        return None
    import datetime as dt

    if "-" in hhmm:
        return dt.datetime.fromisoformat(hhmm).timestamp()
    h, m = (int(x) for x in hhmm.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    return t.timestamp()


def gpu_busy(device: str, min_free_gb: float = 6.0, util_pct: float = 20.0) -> str | None:
    """Why the card should be left alone right now, or None.

    Called between units, when this runner has nothing on the card, so any sustained
    utilization belongs to someone else's fit. Idle contexts (a viewer, a notebook kernel)
    hold a few hundred MB at 0 % and must not block a night's run."""
    import subprocess

    if not device.startswith("cuda"):
        return None
    if os.environ.get("FFS_BENCH_SHARE_GPU"):
        # Parallel lanes of one study share the card on purpose: the other lane's unit is
        # not someone else's fit (a melodic lane would otherwise wait out a physio lane).
        return None
    idx = device.split(",")[1] if "," in device else "0"
    q = ["nvidia-smi", f"--id={idx}", "--query-gpu=utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"]  # fmt: skip
    samples = []
    for _ in range(5):
        try:
            out = subprocess.run(q, capture_output=True, text=True, timeout=30).stdout
            u, used, total = (float(x) for x in out.strip().split(","))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
        samples.append((u, used, total))
        # Any idle look ends it (busy means every sample busy): the 10 s confirmation is for
        # a busy-looking card, and right after our own unit exits the first sample often
        # still reads busy; paying all 10 s before every unit cost ~40 min a night.
        if u < util_pct and (total - used) / 1024 >= min_free_gb:
            return None
        time.sleep(2)
    util = min(s[0] for s in samples)
    free_gb = (samples[-1][2] - samples[-1][1]) / 1024
    if util >= util_pct:
        return f"utilization {util:.0f}% sustained over 10 s"
    if free_gb < min_free_gb:
        return f"only {free_gb:.1f} GB free"
    return None


def _load_checks(previous: dict) -> dict:
    """The checks registry, re-imported from disk between units.

    A night's runner then picks up checks written (and committed) while it runs, and
    their planned units join the queue. A broken edit mid-night keeps the last good set
    rather than stopping the loop."""
    import importlib
    import sys

    names = sorted(n for n in sys.modules if n.startswith(f"{__package__}.checks."))
    try:
        if names:
            # report_spec first: a check that adds a ReportSpec field would otherwise be
            # built against the class the runner started with, and the reload would fail.
            spec = (
                [f"{__package__}.report_spec"]
                if f"{__package__}.report_spec" in sys.modules
                else []
            )
            base = f"{__package__}.checks.base"
            for n in spec + [base] + [n for n in names if n != base]:
                importlib.reload(sys.modules[n])
            pkg = importlib.reload(sys.modules[f"{__package__}.checks"])
        else:
            pkg = importlib.import_module(f"{__package__}.checks")
        return dict(pkg.CHECKS)
    except Exception as e:
        if not previous:
            raise
        print(f"    checks reload failed ({type(e).__name__}: {e}); keeping the last set")
        return previous


CACHE_CAP_GB = 150.0  # FFS_BENCH_CACHE_GB; atlas01 had 749 GB free on 2026-12-02
FAILS_TO_PAUSE = 8  # with -balance: failures in a row before a check is left alone
SAMPLE_UNITS = 3  # units per check whose files stay when only scores are kept


def cache_cap_bytes() -> float:
    return float(os.environ.get("FFS_BENCH_CACHE_GB") or CACHE_CAP_GB) * 1e9


def keep_scores_only(wl, unit_id: int, check: str, work: Path) -> int:
    """Delete a finished unit's files: its scores, times and versions are in the worklist. The
    check's first SAMPLE_UNITS keep what any host set keeps, to look at or rescore; a failed
    unit keeps its logs. Returns bytes freed."""
    import shutil

    status = wl.db.execute("SELECT status FROM units WHERE id=?", (unit_id,)).fetchone()[0]
    if not work.is_dir():
        return 0
    if status == "pending":  # sent back after running out of space
        return wl.sweep(unit_id, work, set())
    done = "SELECT COUNT(*) FROM units WHERE check_name=? AND status='done' AND id!=?"
    n_before = wl.db.execute(done, (check, unit_id)).fetchone()[0]
    if status == "failed" or (status == "done" and n_before < SAMPLE_UNITS):
        freed = wl.prune(unit_id, under=work)
        return freed + wl.sweep(unit_id, work, set())
    freed = sum(p.lstat().st_size for p in work.rglob("*") if p.is_file())
    shutil.rmtree(work)
    with wl._tx():
        wl.db.execute("DELETE FROM artifacts WHERE unit_id=?", (unit_id,))
    return freed


def disk_reserve_bytes(path: Path) -> float:
    """Free space a run leaves on the filesystem: FFS_BENCH_DISK_RESERVE_GB, else the larger
    of 10 GB and 2% of the disk (a policy, not a measurement: the 12-03 EPYC run filled its
    1.5 TB disk and died in sqlite mid-write; 50 GB / 5% stopped a Mac with 23 GB free)."""
    import shutil

    if env := os.environ.get("FFS_BENCH_DISK_RESERVE_GB"):
        return float(env) * 1e9
    return max(10e9, 0.02 * shutil.disk_usage(path).total)


def disk_low(path: Path) -> str | None:
    """Why the run should stop for disk space, or None."""
    import shutil

    free, reserve = shutil.disk_usage(path).free, disk_reserve_bytes(path)
    if free < reserve:
        return f"{free / 1e9:.0f} GB free, under the {reserve / 1e9:.0f} GB reserve"
    return None


_NO_SPACE = ("No space left on device", "Disk quota exceeded")


def out_of_space(e: BaseException) -> bool:
    """The unit failed because the disk or the quota filled, not because of the unit: a
    quota is invisible to statvfs (disk_low), and epyc9 failed 174 units on it (12-03) where
    it should have stopped. A tool's error arrives as its log tail, so the text counts."""
    import errno

    seen: set[int] = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        if any(msg in str(e) for msg in _NO_SPACE):
            return True
        e = e.__cause__ or e.__context__  # type: ignore[assignment]
    return False


def cached_inputs(cache: Path) -> set[tuple[str, str]]:
    """``(dataset, input)`` of every complete download under ``cache`` (``<ds>/<rel>``)."""
    out = set()
    for dirpath, _, names in os.walk(cache):
        for n in names:
            if ".part" not in n:
                rel = (Path(dirpath) / n).relative_to(cache).as_posix()
                ds, _, rest = rel.partition("/")
                out.add((ds, rest))
    return out


def cached_units(wl, cache: Path) -> list[int]:
    """Pending units whose every input is already downloaded."""
    have = cached_inputs(cache)
    if not have:
        return []
    rows = wl.db.execute("SELECT id, dataset, inputs FROM units WHERE status='pending'")
    return [
        u["id"]
        for u in rows
        if (rels := json.loads(u["inputs"])) and all((u["dataset"], r) in have for r in rels)
    ]


def trim_cache(
    cache: Path,
    cap_bytes: float,
    needed: set[tuple[str, str]],
    reserve_bytes: float = 0.0,
    unneeded: bool = False,
    in_use: set[tuple[str, str]] = frozenset(),  # type: ignore[assignment]
) -> int:
    """Delete downloads until ``cache`` is under ``cap_bytes``: first those no unit still
    needs, then the least recently used. Returns bytes freed. With ``reserve_bytes`` the cap
    also shrinks so the filesystem keeps that much free (other files grow on the same disk).
    ``unneeded`` deletes every download no unit still needs, cap or not. ``in_use`` (inputs
    of units running now, in any worker) always stays, over the cap if need be."""
    files = []
    for dirpath, _, names in os.walk(cache):
        for n in names:
            if ".part" in n:  # a download in progress (the prefetch thread's)
                continue
            p = Path(dirpath) / n
            try:
                st = p.stat()
            except OSError:
                continue
            ds, _, rel = p.relative_to(cache).as_posix().partition("/")
            files.append(((ds, rel) in needed, st.st_atime, st.st_size, p))
    total = sum(f[2] for f in files)
    if reserve_bytes:
        import shutil

        cap_bytes = min(cap_bytes, total + shutil.disk_usage(cache).free - reserve_bytes)
    freed = 0
    for wanted, _, size, p in sorted(files, key=lambda f: (f[0], f[1])):
        ds, _, rel = p.relative_to(cache).as_posix().partition("/")
        if (ds, rel) in in_use:
            continue
        if total - freed <= cap_bytes and (wanted or not unneeded):
            break
        try:
            p.unlink()
            freed += size
        except OSError:
            pass
    return freed


AHEAD = 8  # units kept downloaded ahead of the running one; FFS_BENCH_AHEAD


def upcoming(wl, manifests: Path, cache: Path, n: int, **selection):
    """``(id, manifest, inputs)`` of the ``n`` units to run next, for the downloader.

    Nothing when the disk is short or the cache is near its cap: downloads made early are
    the first thing a trim would throw away again."""
    cap = cache_cap_bytes()
    needed = wl.inputs_of()
    held = sum(
        (cache / ds / rel).stat().st_size
        for ds, rel in cached_inputs(cache)
        if (ds, rel) in needed and (cache / ds / rel).exists()
    )
    if n < 1 or held > 0.8 * cap or disk_low(cache):
        return []
    out = []
    for u in wl.peek_next(n, **selection):
        try:
            out.append((u["id"], _manifest(manifests, u["dataset"]), json.loads(u["inputs"])))
        except Exception:  # noqa: BLE001 - its own claim reports a broken manifest
            continue
    return out


def stop_requested(until: float | None = None) -> bool:
    """BigBench gives all descendants one run-specific stop file, including pool retries."""
    path = os.environ.get("FFS_BENCH_STOP_FILE")
    return (until is not None and time.time() >= until) or bool(path and Path(path).exists())


def timing_summary(timings, elapsed: float) -> str:
    """Each recorded side is a separate measurement. Several may share a fit."""
    parts = [f"wall {elapsed:.1f} s"]
    for side, device, seconds, _ in timings:
        parts.append(f"{side} ({device}) {seconds:.1f} s")
    return " | ".join(parts)


class _BenchDaemon:
    """A private ffs_daemon for one bench worker (``-run -warm``).

    Its own socket, never the user's: that one may be serving their processing, and it is
    not pinned to this worker's cores or thread budget. Started after the worker pins
    itself, so the daemon and its workers inherit the pin."""

    def __init__(self) -> None:
        from ..daemon import default_socket_path

        self.sock = os.path.join(
            os.path.dirname(default_socket_path()), f"bench-{os.getpid()}.sock"
        )

    def ensure(self) -> int:
        """Start the daemon if it is not up (it idles out during a long reference run);
        return how many requests it has served."""
        from ..daemon import query_daemon, start_background

        st = query_daemon("status", sock_path=self.sock) or start_background(
            self.sock, idle_timeout=7200.0
        )
        self.backend = st.get("backend", "fork")
        return int(st.get("requests", 0))

    def served(self) -> int:
        from ..daemon import query_daemon

        return int((query_daemon("status", sock_path=self.sock) or {}).get("requests", 0))

    def stop(self) -> None:
        from ..daemon import stop_daemon

        stop_daemon(self.sock)


def run(*args, warm: bool = True, **kwargs) -> int:
    """Run units with every ffs tool started through a private ffs_daemon (``warm``,
    timings recorded as ``<side>_warm``: the intended usage), or cold. Either way the bench
    decides, not the shell: a user's FFS_DAEMON would otherwise pick for it."""
    saved = {k: os.environ.get(k) for k in ("FFS_DAEMON", "FFS_DAEMON_SOCK", "FFS_BENCH_REFIT")}
    os.environ.pop("FFS_DAEMON_SOCK", None)
    os.environ["FFS_DAEMON"] = "0"
    daemon = _BenchDaemon() if warm else None
    if daemon is not None:
        os.environ["FFS_DAEMON"] = "1"
        os.environ["FFS_DAEMON_SOCK"] = daemon.sock
        daemon.ensure()
    try:
        return _run_units(*args, daemon=daemon, **kwargs)
    finally:
        if daemon is not None:
            daemon.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_units(
    wl,
    root: Path,
    manifests: Path,
    check: str | None,
    max_units: int,
    device: str,
    keep: bool,
    until: float | None = None,
    gpu_wait_s: float = 300.0,
    ffs_only: bool = False,
    rerun_only: bool = False,
    datasets: tuple[str, ...] = (),
    ids: tuple[int, ...] = (),
    daemon: _BenchDaemon | None = None,
    balance: bool = False,
    only_checks: tuple[str, ...] = (),
) -> int:

    from .fetch import Downloader, fetch, sha256

    checks: dict = {}
    n_done = 0
    run_start = time.time()
    paused: set[str] = set()
    scores_only = wl.meta("keep") == "scores"  # ffs_bigbench -endless
    ahead = int(os.environ.get("FFS_BENCH_AHEAD") or AHEAD)
    downloads: Downloader | None = None
    while n_done < max_units:
        checks = _load_checks(checks)
        if low := disk_low(root):
            print(f"disk low ({low}); leaving the rest pending", flush=True)
            break
        if stop_requested(until):
            print("Stopping before the next claim. Remaining work stays pending.", flush=True)
            break
        from .refstore import cache_dir

        cache = cache_dir(root)
        known = [c for c in checks if not only_checks or c in only_checks]
        if balance:
            # A check that fails at once (no MATLAB here) looks cheap, so time-sharing would
            # hand it unit after unit.
            for c in sorted(wl.failing_checks(run_start, FAILS_TO_PAUSE) - paused):
                print(f"{c}: {FAILS_TO_PAUSE} failures in a row, left alone from here", flush=True)
                paused.add(c)
            known = [c for c in known if c not in paused]
        selection = dict(
            check=check,
            known_checks=known,
            balance=balance,
            rerun_only=rerun_only,
            prefer=cached_units(wl, cache),
            datasets=datasets,
            ids=ids,
        )
        # A busy GPU should never hold up a completed queue. Recheck the deadline
        # after sampling utilization because the busy probe itself can take 10 seconds.
        if device.startswith("cuda"):
            if not wl.peek_next(**selection):
                break
            busy = gpu_busy(device)
            if busy:
                end = time.time() + gpu_wait_s
                if until is not None:
                    end = min(end, until)
                print(
                    f"GPU busy ({busy}). Waiting up to {max(0, end - time.time()):.0f} s.",
                    flush=True,
                )
                while not stop_requested(until) and (delay := end - time.time()) > 0:
                    time.sleep(min(delay, 1.0))
                continue
        if stop_requested(until):
            break
        u = wl.claim_next(**selection)
        if u is None:
            break
        started = time.time()
        n_done += 1
        sweep: set[Path] | None = None  # judged files to keep when the unit ends, or no sweep
        full = False
        try:
            key = json.loads(u["unit_key"])
            label = f"[{u['id']}] {u['check_name']} {u['dataset']} {' '.join(f'{k}-{v}' for k, v in key.items())}"
            print(label, flush=True)
            work = root / "units" / u["check_name"] / u["dataset"] / f"unit{u['id']:06d}"
            from .census import unit_exclusion

            m = _manifest(manifests, u["dataset"])
            if why := unit_exclusion(m, u["check_name"], key):
                wl.finish(u["id"], "excluded", why)
                print(f"    excluded: {why}", flush=True)
                continue
            rels = json.loads(u["inputs"])
            if downloads is None:
                cache.mkdir(parents=True, exist_ok=True)
                downloads = Downloader(cache, lambda: stop_requested(until))
            # This unit's own inputs first, then the ones after it.
            waited = time.monotonic()
            downloads.want([])
            paths, _ = fetch(m, rels, cache)
            if (waited := time.monotonic() - waited) > 1.0:
                print(f"    waited {waited:.0f} s for its inputs", flush=True)
            downloads.want(
                upcoming(wl, manifests, cache, min(ahead, max_units - n_done), **selection)
            )
            # Every cached input, not only the ones this unit downloaded: with parallel
            # workers another unit may have fetched it, and the last user prunes it.
            cached = [p for p in paths.values() if cache in p.parents]
            wl.record_provenance(
                u["id"],
                "inputs",
                {rel: sha256(p) for rel, p in paths.items()} | {"source": m["source"]["uri"]},
            )
            from .census import unit_curation

            chk = checks[u["check_name"]]()
            chk.with_reference = not (ffs_only and chk.ffs_only_ok)
            chk.curation = unit_curation(m, key.get("acq"))
            if chk.curation["sidecar"] or chk.curation["noise_volumes"] is not None or chk.curation["events_columns"]:  # fmt: skip
                wl.record_provenance(u["id"], "curation", chk.curation)
            served0 = daemon.ensure() if daemon is not None else 0
            # a calibration unit times its references even when stored (export -calibrate)
            os.environ.pop("FFS_BENCH_REFIT", None)
            if u["calibrate"]:
                os.environ["FFS_BENCH_REFIT"] = "1"
            from .checks import base  # after the reload above, so this is the live module
            from .readtrace import trace_reads

            base.USAGE.clear()
            with trace_reads(work) as judged:
                res = chk.run(key, paths, work, device)
            # Warm only if the daemon really served this unit: a client that cannot reach
            # it falls back to a cold start without a word.
            warm = daemon is not None and daemon.served() > served0
            wl.run = f"{started:.0f} {'warm' if warm else 'cold'}"
            for judge, vals in res.metrics.items():
                wl.record_metrics(u["id"], judge, vals)
            spec = getattr(chk, "report", None)
            refs = tuple(spec.references) if spec is not None and not chk.with_reference else ()
            n_old = wl.drop_metrics_before(u["id"], started, keep_suffixes=refs)
            if n_old:
                print(f"    dropped {n_old} scores this run did not re-record", flush=True)
            all_refs = set(spec.references) if spec is not None else set()
            for side, dev, sec, thr in res.timings:
                if warm and side not in all_refs:
                    from .report_spec import WARM  # not .report: that needs pandas

                    side += WARM
                from .refstore import UNZIPPED

                mark = dict(spec.timing_marks).get(side) if spec is not None else None
                proto = f"{UNZIPPED} {mark}" if mark else UNZIPPED
                wl.record_timing(u["id"], side, dev, sec, thr, proto)
            for path, retention in res.artifacts:
                wl.record_artifact(u["id"], path, retention)
            # What the judges read, kept for a rescore. A check's own word wins: an input
            # copy it calls regenerable is still pruned.
            declared = {Path(p).resolve() for p, _ in res.artifacts}
            for path in sorted(judged - declared):
                wl.record_artifact(u["id"], path, "judged")
            for path in cached:
                wl.record_artifact(u["id"], path, "regenerable")
            for side, vals in res.provenance.items():
                wl.record_provenance(u["id"], side, vals)
            from .checks.base import scorer_version
            from .refstore import UNZIPPED

            wl.record_provenance(u["id"], "scorer", scorer_version(chk))
            if base.USAGE:  # cores and memory each command really used, for packing jobs
                wl.record_provenance(u["id"], "usage", {"commands": list(base.USAGE)})
            if spec is not None:  # the results version of each ffs tool the check runs
                from ..tool_versions import tool_version, tools_of

                if tools := tools_of(spec.code):
                    wl.record_provenance(u["id"], "versions", {t: tool_version(t) for t in tools})
            wl.record_provenance(
                u["id"],
                "run",
                {
                    "sides": "all" if chk.with_reference else "ffs",
                    "start": "warm" if warm else "cold",
                    **({"daemon_backend": daemon.backend} if warm and daemon is not None else {}),
                    # outputs written plain and gzipped after the clock (base.plain_outputs);
                    # runs without this key timed some compression
                    "timing": UNZIPPED,
                },
            )
            from ..benchmark.arch import get_hardware_info

            wl.record_provenance(u["id"], "host", get_hardware_info(device))
            wl.record_provenance(u["id"], "worker", worker_info())
            wl.finish(u["id"], "done")
            sweep = judged
            summary = timing_summary(res.timings, time.time() - started)
            ref_m = res.metrics.get("reference", {})
            if not ref_m and (th := res.metrics.get("threads")):
                keys = ("bit_identical", "max_rel_diff", "threads_pack", "speedup_best")
                ref_m = {k: th.get(k) for k in keys}
            brief = ", ".join(f"{k}={v:.4g}" for k, v in list(ref_m.items())[:4] if v is not None)
            print(f"    done: {summary}" + (f" | {brief}" if brief else ""), flush=True)
        except Exception as e:  # a bad unit is recorded, the loop goes on
            # By name: _load_checks reloads checks.base between units, so the class a check
            # raises is not the one imported when the runner started.
            if out_of_space(e):
                wl.reset("running", ids=[u["id"]])
                print(f"    OUT OF SPACE: {str(e).rstrip()[-200:]}\n    unit left pending; "
                      "stopping (free space or raise the quota, then start again)", flush=True)  # fmt: skip
                sweep, full = set(), True  # its partial outputs only fill the disk further
            elif any(c.__name__ == "NotApplicableError" for c in type(e).__mro__):
                wl.finish(u["id"], "excluded", f"not applicable: {e}")
                print(f"    excluded: {e}", flush=True)
                sweep = set()  # a failed unit keeps its files for debugging
            else:
                wl.finish(
                    u["id"], "failed", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}"
                )
                print(f"    FAILED: {type(e).__name__}: {str(e).rstrip()[-300:]}", flush=True)
        if scores_only:
            freed = keep_scores_only(wl, u["id"], u["check_name"], work)
            freed += trim_cache(
                cache,
                cache_cap_bytes(),
                wl.inputs_of(),
                disk_reserve_bytes(cache),
                unneeded=True,
                in_use=wl.inputs_of(("running",)),
            )
            print(f"    freed {freed / 1e6:.0f} MB", flush=True)
        elif not keep:
            # A host set prunes like this machine (regenerable outputs go once scored) unless
            # exported with -keep_outputs; keep and host files always stay.
            # Downloaded inputs stay for the next check, a -redo or the next night: the cap
            # (and the disk reserve) bounds them, evicting unneeded then least recently used.
            keep_out = wl.meta("hostset") and wl.meta("prune_outputs") == "no"
            freed = 0 if keep_out else wl.prune(u["id"], skip_under=cache)
            if sweep is not None and not keep_out:
                freed += wl.sweep(u["id"], work, sweep)
            if cache.is_dir():
                freed += trim_cache(
                    cache,
                    cache_cap_bytes(),
                    wl.inputs_of(),
                    disk_reserve_bytes(cache),
                    in_use=wl.inputs_of(("running",)),
                )
            if freed:
                print(f"    pruned {freed / 1e6:.0f} MB", flush=True)
        if full:
            break
    if downloads is not None:
        downloads.close()
    return n_done


def _hms(s: float | None) -> str:
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def format_progress(rows: list[dict]) -> str:
    """The -progress table. The ETA divides each check's pending units, at its median wall
    time on this worklist, by the number of units running now: a pool works through one
    check after another, so every worker counts toward whichever check is next. A check
    with nothing finished here has no median and adds '?' (its ETA is a lower bound)."""
    running = sum(r["running"] for r in rows)
    workers = max(1, running)
    head = f"{'check':<12} {'pending':>7} {'run':>4} {'done':>5} {'fail':>5} {'excl':>5}  {'median':>8} {'oldest run':>10}  {'eta':>8}"  # fmt: skip
    lines, total, unknown = [head], 0.0, False
    for r in rows:
        eta = None if r["median_s"] is None else r["pending"] * r["median_s"] / workers
        if r["pending"] and eta is None:
            unknown = True
        total += eta or 0.0
        old = r["oldest_running_s"]
        flag = "  <- slow" if old and r["median_s"] and old > 5 * r["median_s"] else ""
        lines.append(
            f"{r['check']:<12} {r['pending']:>7} {r['running']:>4} {r['done']:>5} "
            f"{r['failed']:>5} {r['excluded']:>5}  {_hms(r['median_s']):>8} "
            f"{_hms(old) if old else '-':>10}  {_hms(eta) if r['pending'] else '-':>8}{flag}"
        )
    left = sum(r["pending"] + r["running"] for r in rows)
    lines.append(
        f"{left} units left, {running} running; ETA {'>' if unknown else ''}{_hms(total)}"
        + (" ('?' = no finished unit of that check yet)" if unknown else "")
    )
    return "\n".join(lines)


def redo(wl, root: Path, check: str, tools: list[str], ids: tuple[int, ...] = ()) -> int:
    """Send finished units of ``check`` back to pending with ``tools`` marked stale.

    For a tool whose code changed while its command line did not: ``timed_cached`` keys on
    the command, so a rerun would reuse the old fit. Removing just that tool's stamp makes
    it refit, while the reference fits (hours of @SSwarper or 3dQwarp) are reused, as long
    as their outputs are still on disk. A tool is its unit subfolder, ``ffs_<tool>`` or
    ``<tool>``. A check that keeps no per-tool folders (slicetime, moco, ...) caches no
    fits either, so its units simply rerun whole. Returns the number of units sent back."""
    rows = wl.db.execute(
        "SELECT id, dataset FROM units WHERE check_name=? AND status IN ('done', 'failed')",
        (check,),
    ).fetchall()
    if ids:  # a redo of one unit once sent all 67 allineate units back (12-15)
        rows = [r for r in rows if r["id"] in set(ids)]
    seen: set[str] = set()
    tool_dirs = False
    for r in rows:
        work = root / "units" / check / r["dataset"] / f"unit{r['id']:06d}"
        tool_dirs = tool_dirs or any(d.is_dir() for d in work.glob("ffs_*"))
        for t in tools:
            for d in (work / f"ffs_{t}", work / t):
                if d.is_dir():
                    seen.add(t)
                    for stamp in ("fit.timing.json", "stamp.json"):  # timed_cached stamps
                        (d / stamp).unlink(missing_ok=True)
                    break
    if tool_dirs and (missing := [t for t in tools if t not in seen]):
        raise ValueError(f"no unit of {check} has a folder for {missing} (ffs_<tool> or <tool>)")
    with wl._tx():
        wl.db.executemany(
            "UPDATE units SET status='pending', claimed_by=NULL, error=NULL WHERE id=?",
            [(r["id"],) for r in rows],
        )
    return len(rows)


_SERVICE_ENV = ("PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")
_SERVICE_ENV_PREFIXES = ("FFS_", "FSL", "AFNI", "ANTS", "FREESURFER", "SUBJECTS_DIR", "MATLAB")


def service_env(env: dict[str, str]) -> dict[str, str]:
    """The environment a benchmark service needs from the launching shell."""
    return {
        k: v for k, v in env.items()
        if k in _SERVICE_ENV or k.startswith(_SERVICE_ENV_PREFIXES)
    }  # fmt: skip


def _drop_flag(argv: list[str], flag: str) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a.replace("-", "_").lstrip("_") == flag:
            skip = True
        else:
            out.append(a)
    return out


def start_service(name: str, memory_max: str, argv: list[str]) -> int:
    """Re-launch this ``-run`` as a systemd user service with the shell's environment."""
    import subprocess

    child = _drop_flag(_drop_flag(argv, "service"), "memory_max")
    cmd = ["systemd-run", "--user", "--unit", name, "-p", f"MemoryMax={memory_max}",
           f"--working-directory={Path.cwd()}"]  # fmt: skip
    for k, v in service_env(dict(os.environ)).items():
        cmd += ["-E", f"{k}={v}"]
    cmd += [sys.executable, "-u", "-m", "fastfuncstuff.benchmark.work", *child]
    rc = subprocess.run(cmd).returncode
    if rc == 0:
        print(f"started {name}: journalctl --user -u {name} -f")
    return rc


def main(argv: list[str] | None = None) -> int:
    p = FfsArgumentParser(prog="python -m fastfuncstuff.benchmark.work", description=__doc__)
    p.add_argument(
        "-root",
        type=Path,
        default=get_bench_root(),
        help="Benchmark root (worklist.sqlite, cache/, units/). Default: FFS_BENCH_ROOT, "
        "else bench/ beside FFS_BENCHMARK_DATA_DIR.",
    )
    p.add_argument(
        "-manifests", type=Path, help="Directory of census manifests (default ROOT/manifests)."
    )
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("-plan", metavar="CHECK", help="Add units of CHECK for -datasets.")
    act.add_argument("-run", action="store_true", help="Work through pending units.")
    act.add_argument("-status", action="store_true", help="Unit counts by check, dataset, status.")
    act.add_argument(
        "-progress",
        action="store_true",
        help="One line per check: units left, median unit wall time, the oldest running "
        "unit's age (a hung tool shows here), and an ETA at the current number of workers. "
        "Read-only; safe beside a running -run.",
    )
    act.add_argument(
        "-watch",
        nargs="*",
        type=Path,
        metavar="DIR",
        help="Progress bars until the work is done: the -progress table of each worklist, "
        "a bar per check with work left, a summary line as each finishes. DIR is a bench "
        "root or a folder of them (a hostsets folder); default -root. Read-only; run it "
        "beside the scripts that do the running.",
    )
    p.add_argument("-interval", type=float, default=10.0, help="Seconds between -watch polls.")
    act.add_argument("-results", metavar="CHECK", help="Print finished units of CHECK as TSV.")
    act.add_argument("-retry_failed", action="store_true", help="Return failed units to pending.")
    act.add_argument(
        "-revalidate",
        metavar="CHECK",
        help="Rerun up to -n (default 3) units per code version among CHECK's unverified "
        "runs (tool code changed, MAJOR version not bumped) in their own host set under "
        "ROOT/hostsets/, compare every ffs score with the stored run, record the outcome "
        "(agreement makes every run on that code fresh in the report) and ingest the "
        "reruns. Each unit reruns on the device its stored run used: -device cpu limits it to "
        "CPU runs, otherwise this machine's GPU runs join. Resumes unfinished sets. Uses "
        "-threads, -until, -sides.",
    )
    act.add_argument(
        "-reset_running",
        action="store_true",
        help="Return units left 'running' by a killed run to pending. Only when no -run is "
        "active on this root.",
    )
    act.add_argument(
        "-redo",
        metavar="CHECK",
        help="Return finished units of CHECK to pending and refit -tools on the next -run "
        "(their code changed, their command line did not); other fits are reused. "
        "Without -tools nothing refits: only tools the units have not run yet (a tool "
        "newly added to the check) run on the next -run.",
    )
    p.add_argument(
        "-include_stale",
        action="store_true",
        help="-report: also show runs on tool code that has changed since (hollow) and "
        "timings from workers split across L3 caches. Default: current code only.",
    )
    act.add_argument(
        "-report",
        metavar="DIR",
        help="Write the accuracy and timing report (index.html, SVG/PDF figures, CSVs) to DIR, "
        "from this worklist and every ingested host set; -checks limits it.",
    )
    act.add_argument(
        "-paper",
        metavar="DIR",
        help="Write the short report to DIR: three figures (data variety and units tested, "
        "agreement, speed-up per hardware class) and a table of where ffs still struggles, "
        "from current tool code only.",
    )
    p.add_argument(
        "-font_scale",
        type=float,
        default=1.0,
        help="With -paper: multiply every font size by this (the canvas grows by its 0.7 "
        "power), for figures cut up into slides or posters.",
    )
    p.add_argument(
        "-stale_scope",
        choices=("imports", "entry"),
        default="imports",
        help="-report: what ages a run. imports (default) = any file the tool imports "
        "changed; entry = only the tool's own modules (the spec's code), for reading "
        "coverage gaps without utility edits wiping out whole checks.",
    )
    act.add_argument(
        "-export_hostset",
        metavar="DIR",
        type=Path,
        help="Write a host set to DIR: -n finished units of each of -checks (default 2), from "
        "public datasets, plus their manifests. Run it elsewhere with FFS_BENCH_ROOT=DIR. "
        "With -stale, -unverified or -from_host, the units those select instead (every one "
        "unless -n caps it per check; all checks unless -checks narrows them).",
    )
    act.add_argument(
        "-ingest", metavar="DIR", type=Path, help="Register a synced host set (re-ingest replaces)."
    )
    act.add_argument(
        "-harvest_refstore",
        metavar="DIR",
        type=Path,
        nargs="+",
        help="File the finished reference fits under DIRs (bench roots, host sets) into the "
        "reference store (FFS_BENCH_REFSTORE, else ROOT/refstore), so later runs reuse them. "
        "Run it where the fits were made.",
    )
    act.add_argument(
        "-submit",
        metavar="DIR",
        type=Path,
        help="On a host: write what to sync back into DIR (worklist + keep files; warp "
        "fields and other host-only outputs stay). Ingest DIR here.",
    )
    act.add_argument("-hosts", action="store_true", help="List ingested host sets.")
    p.add_argument(
        "-exclude_hosts",
        nargs="+",
        metavar="LABEL",
        help="-cohort: leave out units from these ingested host sets (labels as -hosts lists).",
    )
    act.add_argument(
        "-rescore",
        metavar="CHECK",
        help="Add scores introduced after units ran, from the files they kept (moco: distance "
        "over the brain; warp_pair: image agreement). Written beside the worklists, which "
        "are not changed.",
    )
    act.add_argument(
        "-cohort",
        metavar="CHECK",
        help="Score a cohort check across its finished units (warp_mni: pairwise label Dice "
        "in template space) for each of -datasets; writes cohort_*.json beside the units.",
    )
    p.add_argument(
        "-datasets",
        nargs="+",
        default=[],
        help="Dataset ids: what -plan adds units for; with -run, only units of these.",
    )
    p.add_argument(
        "-n",
        type=int,
        help="Units per acquisition with -plan (default 1); per check with "
        "-export_hostset (default 2).",
    )
    p.add_argument(
        "-checks",
        nargs="+",
        default=[],
        help="Checks for -export_hostset or -report; with -submit, send only their files; with "
        "-run, only these.",
    )
    p.add_argument(
        "-tools",
        nargs="+",
        default=[],
        help="Tools to refit with -redo, by unit subfolder: formwarp for ffs_formwarp, ants.",
    )
    p.add_argument("-label", default="host", help="Name of the host set (-export_hostset).")
    p.add_argument(
        "-include_pending",
        action="store_true",
        help="-export_hostset: also take units not yet run here (default: finished only). "
        "With -stale / -unverified, adds units no host has run, after the selected ones: "
        "claims go no-current-run first, then unverified, then new coverage.",
    )
    p.add_argument(
        "-bundle_local",
        action="store_true",
        help="-export_hostset: copy inputs of local-tree datasets (NIREP16, Mindboggle101, "
        "private sets) into the host set instead of skipping them.",
    )
    p.add_argument(
        "-keep_outputs",
        action="store_true",
        help="-export_hostset: the other host keeps its regenerable outputs for inspection "
        "(default prunes them once scored, as here).",
    )
    p.add_argument(
        "-calibrate",
        type=int,
        default=0,
        metavar="N",
        help="-export_hostset: N units per check (spread over datasets, so over sizes) whose "
        "references are refit and timed even when stored: the units that measure what the "
        "old timings' gzip cost, per machine, so the rest can be corrected.",
    )
    p.add_argument(
        "-stale",
        action="store_true",
        help="-export_hostset: units with no run on current code (aged by a MAJOR bump).",
    )
    p.add_argument(
        "-unverified",
        action="store_true",
        help="-export_hostset: units whose current runs are all unverified.",
    )
    p.add_argument(
        "-from_host",
        nargs="+",
        default=[],
        metavar="LABEL",
        help="-export_hostset: units these ingested hosts ran (labels as -hosts lists them); "
        "rebuilds a lost set. With -stale / -unverified, only those of these hosts' units.",
    )
    p.add_argument(
        "-refs_on",
        metavar="CPU",
        help="-export_hostset: for checks that store references, only units whose "
        "references the machine whose CPU model contains CPU (e.g. EPYC, Xeon; 'here' for "
        "this one) has already stored, so the set never refits a slow reference there.",
    )
    p.add_argument(
        "-repeat_elsewhere",
        action="store_true",
        help="-export_hostset: keep units another ingested host already finished (default "
        "leaves them out). For a new architecture, where re-timing the same units is the point.",
    )
    p.add_argument(
        "-service",
        metavar="NAME",
        help="With -run: start the run as the systemd user service NAME, carrying this "
        "shell's PATH, HOME, FFS_*, FSL and AFNI settings (a bare service has none of them).",
    )
    p.add_argument(
        "-memory_max",
        default="40G",
        help="MemoryMax of the -service (default 40G).",
    )
    p.add_argument(
        "-paper_after",
        metavar="DIR",
        help="With -run: rebuild the short report and explorer in DIR when the run ends.",
    )
    p.add_argument("-check", help="Only run units of this check (with -run).")
    p.add_argument(
        "-balance",
        action="store_true",
        help="-run: next is the check that has had the least time so far, so a long queue "
        "covers every tool evenly (by number of units until times are known).",
    )
    p.add_argument("-max_units", type=int, default=10**9, help="Stop after this many units.")
    # The pool's own: a worker that reruns, alone, the units it stopped for memory.
    p.add_argument("-unit_ids", type=int, nargs="+", help=argparse.SUPPRESS)
    p.add_argument("-device", default="cuda", help="ffs device for -run (cpu, cuda, cuda,N, mps).")
    p.add_argument("-keep", action="store_true", help="Do not prune regenerable outputs.")
    p.add_argument(
        "-rerun_only",
        action="store_true",
        help="-run: only units that finished before (sent back by -redo / -retry_failed). "
        "Re-times current code without starting never-run units, such as the ones a root "
        "exported to other hosts.",
    )
    p.add_argument(
        "-cold",
        dest="warm",
        action="store_false",
        help="-run: start every ffs tool cold (a fresh Python), recorded as <side>. By default "
        "each worker runs its ffs tools through a private ffs_daemon, the intended usage, "
        "recorded as <side>_warm; the report takes a unit's warm time where it has one and "
        "its cold time otherwise. FFS_DAEMON in the shell changes neither.",
    )
    # the default since 2026-12-16; still accepted from older scripts
    p.add_argument("-warm", dest="warm", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(warm=True)
    p.add_argument(
        "-sides",
        choices=("all", "ffs"),
        default="all",
        help="-run: ffs = skip slow references (warp_mni, warp_pair, locomoco) on a machine "
        "that is here to time ffs; the report estimates its reference time from calibration "
        "units and takes accuracy from a complete run elsewhere. Other checks run whole.",
    )
    p.add_argument(
        "-workers",
        type=int,
        default=1,
        help="Parallel workers for -run, each pinned to its own -threads cores; 0 = as many as "
        "fit the cores and the CPU quota. More than 1 needs -device cpu.",
    )
    p.add_argument(
        "-threads",
        type=int,
        help="Threads (and physical cores) per worker, given to every tool it runs: AFNI, "
        "ffs, MATLAB, FSL. Default: whatever the environment says.",
    )
    p.add_argument(
        "-until",
        metavar="HH:MM",
        help="Claim no new unit after this local time (next occurrence), e.g. 07:00, or "
        "after an ISO date and time, e.g. 2026-11-30T07:00 (a weekend run).",
    )
    args = p.parse_args(argv)
    apply_environment()
    if args.root is None:
        p.error("-root is required (or set FFS_BENCH_ROOT / FFS_BENCHMARK_DATA_DIR)")
    # A service starts in another folder, so a relative root names nothing there.
    args.root = args.root.expanduser().resolve()
    if args.manifests is None:
        args.manifests = args.root / "manifests"
    args.manifests = args.manifests.expanduser().resolve()

    if args.harvest_refstore:  # needs no worklist: it only reads unit dirs
        import os

        from .checks.base import cpu_threads
        from .refstore import ENV, harvest

        store = Path(os.environ[ENV]) if os.environ.get(ENV) else args.root / "refstore"
        counts = harvest(args.harvest_refstore, store, threads=cpu_threads())
        print(f"reference store {store}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        return 0

    if args.watch is not None:  # read-only, and may name several roots
        from .watch import watch

        return watch(args.watch or [args.root], args.interval)

    from .worklist import Worklist

    # Only -plan starts a worklist; anything else on a missing one is a mistyped root, and
    # opening it would leave an empty database there that reports nothing.
    if not args.plan and not (args.root / "worklist.sqlite").exists():
        p.error(f"no worklist at {args.root} (wrong -root / FFS_BENCH_ROOT?)")
    wl = Worklist(args.root / "worklist.sqlite")
    if args.plan:
        if not args.datasets:
            p.error("-plan needs -datasets")
        plan(wl, args.manifests, args.plan, args.datasets, args.n or 1)
    elif args.export_hostset:
        from .hostset import export_hostset

        only = None
        checks = list(args.checks)
        if args.stale or args.unverified or args.from_host:
            from .checks import CHECKS
            from .hostset import query_units

            names, hosts = checks or sorted(CHECKS), tuple(args.from_host)
            prio: dict[int, int] = {}
            found: dict[str, set[int]] = {}
            # one query per selector: the priority says which one picked the unit
            for p_, (st, uv) in ((0, (True, False)), (1, (False, True))):
                if (args.stale, args.unverified)[p_]:
                    for c, ids in query_units(args.root, names, st, uv, hosts).items():
                        found.setdefault(c, set()).update(ids)
                        prio.update({i: min(prio.get(i, 2), p_) for i in ids})
            if not (args.stale or args.unverified):
                found = query_units(args.root, names, False, False, hosts)
            for c, ids in found.items():
                print(f"{c}: {len(ids)} units selected")
            checks = sorted(set(found) | (set(names) if args.include_pending else set()))
            only = set().union(*found.values()) if found else set()
        if not checks:
            p.error("-export_hostset needs -checks (or a selector that finds units)")
        refs = None
        if args.refs_on:
            from .hostset import units_with_refs

            refs = units_with_refs(wl, args.refs_on)
            print(f"-refs_on {args.refs_on}: {len(refs[0])} units have references stored there")
        export_hostset(wl, args.manifests, args.export_hostset, checks,
                       args.n or (2 if only is None else 10**9), args.label, args.datasets,
                       args.include_pending, args.bundle_local, not args.keep_outputs,
                       args.repeat_elsewhere, only, prio if only is not None else None,
                       args.calibrate, refs)  # fmt: skip
    elif args.submit:
        from .hostset import submit

        submit(args.root, args.submit, tuple(args.checks))
    elif args.ingest:
        from .hostset import ingest

        ingest(wl, args.root, args.ingest)
    elif args.rescore:
        from .rescore import SCORERS, rescore

        if args.rescore not in SCORERS:
            p.error(f"-rescore knows {', '.join(SCORERS)}")
        rescore(args.root, args.rescore)
    elif args.cohort:
        if args.cohort != "warp_mni":
            p.error("-cohort knows warp_mni only")
        from .checks.warp_mni import cohort_units, write_cohort

        for ds in args.datasets or ["Mindboggle101"]:
            units = cohort_units(wl, args.root, ds, tuple(args.exclude_hosts or ()))
            print(f"{ds}: {len(units)} finished units")
            out = write_cohort(args.root, ds, units)
            print(json.dumps({t: {k: v for k, v in d.items() if not isinstance(v, dict)}
                              for t, d in json.loads(out.read_text())["scores"].items()}, indent=1))  # fmt: skip
            print(out)
    elif args.hosts:
        from .hostset import hostsets

        for h in hostsets(wl):
            print(f"{h['label']:<12} {h['uuid'][:8]}  {h['hostname'] or '?':<16} "
                  f"{h['cpu_model'] or '?':<40} done {h['n_done']} failed {h['n_failed']}  {h['path']}")  # fmt: skip
    elif args.run and args.service:
        wl.close()
        return start_service(
            args.service, args.memory_max, argv if argv is not None else sys.argv[1:]
        )
    elif args.run and args.workers != 1:
        from .workers import launch

        if not args.threads:
            p.error("-workers needs -threads")
        child = ["-run", "-root", str(args.root), "-manifests", str(args.manifests),
                 "-device", args.device]  # fmt: skip
        child += ["-check", args.check] if args.check else []
        child += ["-until", args.until] if args.until else []
        child += ["-keep"] if args.keep else []
        child += ["-sides", args.sides]
        child += [] if args.warm else ["-cold"]
        child += ["-rerun_only"] if args.rerun_only else []
        child += ["-datasets", *args.datasets] if args.datasets else []
        child += ["-balance"] if args.balance else []
        child += ["-checks", *args.checks] if args.checks else []
        wl.close()
        return launch(
            child, args.workers or None, args.threads, args.device, args.max_units,
            worklist=args.root / "worklist.sqlite",
        )  # fmt: skip
    elif args.run:
        import os

        # bundled host-set manifests name their data as ${FFS_BENCH_ROOT}/data/<ds>
        os.environ.setdefault("FFS_BENCH_ROOT", str(args.root))
        # A bare service has no conda env on PATH, and every ffs_* tool fails to start.
        bindir = str(Path(sys.executable).parent)
        if bindir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        if os.environ.get("FFS_BENCH_CPUS"):  # a pool worker: its own cores, inherited by tools
            from .workers import pin_to

            pin_to([int(c) for c in os.environ["FFS_BENCH_CPUS"].split(",")])
        if args.threads:
            from .workers import thread_env

            os.environ.update(thread_env(args.threads))
        run(
            wl,
            args.root,
            args.manifests,
            args.check,
            args.max_units,
            args.device,
            args.keep,
            until=deadline_from(args.until),
            ffs_only=args.sides == "ffs",
            rerun_only=args.rerun_only,
            datasets=tuple(args.datasets),
            ids=tuple(args.unit_ids or ()),
            warm=args.warm,
            balance=args.balance,
            only_checks=tuple(args.checks),
        )
        if args.paper_after:
            from .paper import build_paper

            print(build_paper(args.root, Path(args.paper_after), args.font_scale))
    elif args.revalidate:
        import os

        from .revalidate import revalidate

        if args.threads:
            from .workers import thread_env

            os.environ.update(thread_env(args.threads))
        import torch

        kw = {
            "keep": args.keep,
            "until": deadline_from(args.until),
            "ffs_only": args.sides == "ffs",
        }
        devs = ("cpu", "cuda") if args.device != "cpu" and torch.cuda.is_available() else ("cpu",)
        if args.device != "cpu" and torch.backends.mps.is_available():
            devs = ("cpu", "mps")
        bad = revalidate(wl, args.root, args.manifests, args.revalidate, args.n or 3, kw, devs)
        return 1 if bad else 0
    elif args.status:
        for r in wl.status():
            print(f"{r['check_name']:<12} {r['dataset']:<24} {r['status']:<10} {r['n']}")
    elif args.progress:
        print(format_progress(wl.progress()))
    elif args.retry_failed:
        print(f"{wl.reset('failed', args.check, args.unit_ids)} units back to pending")
    elif args.reset_running:
        print(f"{wl.reset('running', args.check, args.unit_ids)} units back to pending")
    elif args.redo:
        n = redo(wl, args.root, args.redo, args.tools, tuple(args.unit_ids or ()))
        what = (
            f"{' '.join(args.tools)} will refit"
            if args.tools
            else "only tools not yet run will fit"
        )
        print(f"{n} {args.redo} units back to pending; {what}")
    elif args.report:
        from .report import build_report

        print(
            build_report(
                args.root,
                Path(args.report),
                args.checks or None,
                args.include_stale,
                args.stale_scope,
            )
        )
    elif args.paper:
        from .paper import build_paper

        print(build_paper(args.root, Path(args.paper), args.font_scale))
    elif args.results:
        from .hostset import hostsets

        rows = [{"host": "local", **r} for r in wl.results(args.results)]
        for h in hostsets(wl):
            hs = Worklist(Path(h["path"]) / "worklist.sqlite")
            rows += [{"host": h["label"], **r} for r in hs.results(args.results)]
            hs.close()
        cols = sorted({k for r in rows for k in r}, key=lambda c: (c.count("."), c))
        print("\t".join(cols))
        for r in rows:
            print(
                "\t".join(
                    ""
                    if r.get(c) is None
                    else (f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]))
                    for c in cols
                )
            )
    wl.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
