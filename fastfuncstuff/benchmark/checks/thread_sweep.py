"""Thread sweep: one check's ffs side run on the same unit at each CPU thread count.

Two questions, both from GitHub issue #3 (the REML T map and allineate matrix moved with
the thread count on identical input):

1. Does the thread count change the result? Every output the check keeps is compared with
   the 1-thread run, and one count is run twice so a tool that differs run to run (GPU
   atomics, a seeded search) is not blamed on threads.
2. Where does thread scaling stop paying, and when should the cores run several jobs
   instead? Each count runs *packed*: as many copies of the unit side by side as the
   sweep's cores hold (32 one-thread copies, 16 two-thread, ... one 32-thread), each
   pinned to its own cores, L3-aligned where they fit. The box is full at every count, so
   the timings carry the memory-bandwidth and cache contention a real night has, and
   jobs per hour per count says directly which split of the cores gets the most done.
   The copies at one count are also the run-to-run repeat. One solo 1-thread run comes
   first: the outputs every count is compared with, a clean single-job time, and the
   memory per copy that bounds how many copies fit.

A sweep is a check in its own right, ``<check>_threads``, planned and run like any other
(``work -plan reml_threads -datasets ...``), so a host set can sweep on a big machine.
Only the ffs side runs (``with_reference = False``); accuracy against the reference is the
plain check's job. Prep tools keep the worker's thread budget: the count under test reaches
ffs alone, through ``-device cpu,N`` and ``FFS_NUM_THREADS``.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .base import Check, UnitResult

PACK_ENV = "FFS_BENCH_THREAD_PACK"
"""``0``: a reproducibility-only sweep. The solo 1-thread run is the baseline, each higher
count runs one copy, and the first count where two fit runs two (the run-to-run repeat).
No throughput numbers; about half the wall time of a packed ladder, without contention."""
LADDER = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)  # 3: odd splits differ from even ones
# Highest count swept by default: the 11-30 EPYC blipflip timings were flat from 16 to 32
# threads and twice as slow at 64 (quota-throttled besides). FFS_BENCH_THREAD_MAX lifts it.
THREAD_MAX = 32
PLATEAU_TOL = 1.10  # "as fast as it gets" = within 10% of the best wall time
RAM_MARGIN = 1.3  # copies fit in RAM at this multiple of the solo run's peak
CHANGED_REL = 1e-6  # an element "changed" when |delta| exceeds this fraction of the scale
# Checks with nothing of ffs's that threads: none so far. Every check's run honours
# with_reference, so a sweep never refits a reference (MATLAB for nordic).
NOT_SWEEPABLE: frozenset[str] = frozenset()
_NUMERIC_TEXT = (".1D", ".1d", ".txt", ".tsv", ".csv", ".aff12")


def sweep_cores(n_cores: int | None = None, quota: float | None = None) -> int:
    """Cores a sweep may fill: this worker's physical cores, held to the container's CPU
    quota (at the workers' QUOTA_SHARE: affinity shows the whole node, and threads past
    the quota freeze the process) and to THREAD_MAX."""
    from ..workers import QUOTA_SHARE, allowed_cpus, full_cpu_cores

    if n_cores is None:
        n_cores = len(full_cpu_cores(allowed_cpus())) or 1
        from ...utils import cgroup_cpu_quota

        quota = cgroup_cpu_quota()
    if quota is not None:
        n_cores = min(n_cores, max(1, int(quota * QUOTA_SHARE)))
    return max(1, min(n_cores, int(os.environ.get("FFS_BENCH_THREAD_MAX") or THREAD_MAX)))


def thread_ladder(n_cores: int | None = None, quota: float | None = None) -> list[int]:
    """Counts to sweep: ``FFS_BENCH_THREAD_LADDER`` (``1,2,4``) or LADDER up to
    :func:`sweep_cores`, which is always the last count."""
    cap = sweep_cores(n_cores, quota)
    env = os.environ.get("FFS_BENCH_THREAD_LADDER")
    if env:
        return sorted({min(int(x), cap) for x in env.split(",") if x.strip()})
    ladder = [n for n in LADDER if n <= cap]
    if cap not in ladder:
        ladder.append(cap)
    return ladder


@contextmanager
def _rung_env(n: int, ram_gb: float | None):
    """Every thread knob at ``n`` (each copy has only ``n`` cores, so prep tools get them
    too) and ffs's chunk budget at this copy's share of the RAM."""
    from ..workers import thread_env

    new = thread_env(n)
    if ram_gb is not None:
        new["FFS_MAX_RAM_GB"] = f"{ram_gb:.1f}"
    old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def _parent_torch_one_thread():
    """In-process scoring must not spill onto the copies' cores while they are timed."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        yield
        return
    t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(t)


def load_numeric(path: Path) -> np.ndarray | None:
    """An output as numbers, or None when it is not something to compare (json, logs)."""
    name = path.name
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        return np.asarray(nib.load(str(path)).dataobj, dtype=np.float64)
    if name.endswith((".nii.zst", ".HEAD", ".BRIK")):
        from ...processing.io import load_image

        return load_image(path)[0].cpu().double().numpy()
    if any(name.endswith(s) or s + "." in name for s in _NUMERIC_TEXT):
        for skip in (0, 1):  # 1: a TSV with a header row
            try:
                with warnings.catch_warnings():  # "no data": a log, or a header alone
                    warnings.simplefilter("ignore", UserWarning)
                    arr = np.loadtxt(path, comments="#", ndmin=1, skiprows=skip, dtype=np.float64)
            except ValueError:
                continue
            return arr if arr.size else None
    return None


def compare_arrays(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Distance of ``b`` from ``a``: max |delta|, that over the scale of ``a`` (its largest
    finite magnitude), and the fraction of elements moved by more than CHANGED_REL of it.
    Non-finite elements count as changed unless both sides agree on them."""
    if a.shape != b.shape:
        return {"max_abs": float("inf"), "max_rel": float("inf"), "frac_changed": 1.0}
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    nonfinite_moved = float(np.count_nonzero(fa != fb))
    if not both.any():
        return {"max_abs": 0.0, "max_rel": 0.0, "frac_changed": nonfinite_moved / max(a.size, 1)}
    d = np.abs(a[both] - b[both])
    scale = float(np.max(np.abs(a[both]))) or 1.0
    moved = float(np.count_nonzero(d > CHANGED_REL * scale)) + nonfinite_moved
    return {
        "max_abs": float(d.max()),
        "max_rel": float(d.max()) / scale,
        "frac_changed": moved / a.size,
    }


def _digest(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


_FILE_SHA1: dict[tuple, str] = {}


def _file_sha1(path: Path) -> str:
    """Remembered per inode, so a prepared input hardlinked into every copy hashes once."""
    st = path.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in _FILE_SHA1:
        _FILE_SHA1[key] = _hash_file(path)
    return _FILE_SHA1[key]


def _hash_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


_ARRAY_DIGESTS: dict[str, str | None] = {}


def _array_digest(path: Path, file_sha1: str) -> str | None:
    """The decoded array's digest, remembered per file content: decoded once a sweep."""
    if file_sha1 not in _ARRAY_DIGESTS:
        arr = load_numeric(path)
        _ARRAY_DIGESTS[file_sha1] = None if arr is None else _digest(arr)
    return _ARRAY_DIGESTS[file_sha1]


def compare_runs(base_dir: Path, other_dir: Path, rels: list[str]) -> dict[str, dict]:
    """Per output (relative to the run directory): distance and the two digests.

    Byte-identical files are not decoded: a unit's kept artifacts include its prepared
    inputs (deconvolve's scaled 1769-volume run), and decoding them for every copy at
    every count kept EPYC busy in one Python thread for most of a sweep (12-04)."""
    out = {}
    for rel in rels:
        pa, pb = base_dir / rel, other_dir / rel
        if not pb.exists():
            out[rel] = {"max_abs": float("inf"), "max_rel": float("inf"), "frac_changed": 1.0,
                        "missing": True}  # fmt: skip
            continue
        if pa.stat().st_size == pb.stat().st_size and (sha := _file_sha1(pa)) == _file_sha1(pb):
            d = _array_digest(pa, sha)
            if d is not None:
                out[rel] = {"max_abs": 0.0, "max_rel": 0.0, "frac_changed": 0.0,
                            "digest": d, "digest_base": d}  # fmt: skip
            continue
        a = load_numeric(pa)
        if a is None:
            continue
        b = load_numeric(pb)
        if b is None:
            continue
        out[rel] = {**compare_arrays(a, b), "digest": _digest(b), "digest_base": _digest(a)}
    return out


def scaling_summary(seconds: dict[int, float]) -> dict[str, float]:
    """Speed-up of the fastest count over 1 thread, that count, and the plateau: the
    fewest threads within PLATEAU_TOL of the fastest."""
    if not seconds:
        return {}
    best_n = min(seconds, key=lambda n: seconds[n])
    best = seconds[best_n]
    plateau = min(n for n, s in seconds.items() if s <= PLATEAU_TOL * best)
    first = seconds[min(seconds)]
    return {
        "speedup_best": first / best if best > 0 else float("nan"),
        "threads_best": float(best_n),
        "plateau_threads": float(plateau),
    }


def packing_summary(seconds: dict[int, float], budget: int) -> dict[str, float]:
    """Jobs per hour if all ``budget`` cores ran ``n``-thread copies, from the packed
    seconds per count; the best count, and ``threads_pack``: the most threads per job whose
    jobs per hour stay within PLATEAU_TOL of the best -- the worker width to run at (wider
    = lower latency and fewer copies' RAM for the same work done)."""
    jph = {n: budget / n * 3600.0 / sec for n, sec in seconds.items() if sec > 0}
    if not jph:
        return {}
    best_n = max(jph, key=lambda n: jph[n])
    out = {f"jobs_per_hour_t{n}": v for n, v in jph.items()}
    out["threads_best_throughput"] = float(best_n)
    out["threads_pack"] = float(max(n for n, v in jph.items() if v * PLATEAU_TOL >= jph[best_n]))
    if 1 in jph:
        out.update({f"pack_efficiency_t{n}": v / jph[1] for n, v in jph.items()})
    return out


def _peak_child_gb() -> float:
    """Largest resident set of any finished child so far (an upper bound per copy)."""
    import resource
    import sys

    kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return kb / (1024**3 if sys.platform == "darwin" else 1024**2)


def _copy_slots(n: int, k: int) -> list[list[int]] | None:
    """``k`` disjoint ``n``-core CPU sets inside this worker, L3-aligned where they fit;
    None where the OS has no affinity (macOS: the thread variables alone bound a copy)."""
    if not hasattr(os, "sched_setaffinity"):
        return None
    from ..workers import allowed_cpus, core_slots, full_cpu_cores, l3_domains

    cores = full_cpu_cores(allowed_cpus())
    return core_slots(cores, k, n, l3_domains(cores))


def _private_gb(proc) -> float:
    """This process's share of resident memory, so a tree's sum counts each page once.

    PSS on Linux: rss minus file-backed pages still counted a forked pool's copy-on-write
    pages once per worker, and a 1-thread group run summed to 920 GB on a 196 GB budget
    (2026-12-05). USS on macOS (no PSS), else that old rss - shared."""
    import psutil

    try:
        fi = proc.memory_full_info()
        b = getattr(fi, "pss", None)
        if b is None:
            b = fi.uss
        return b / 1024**3
    except (AttributeError, OSError, psutil.AccessDenied):
        mi = proc.memory_info()
        return max(mi.rss - getattr(mi, "shared", 0), 0) / 1024**3


def _ram_guard(stop, limit_gb: float, killed: list) -> None:
    """Kill the largest tool process whenever this worker's tree passes ``limit_gb``.

    The copy count is a forecast from the solo run's peak; a copy that outgrows it would
    otherwise take the whole host (a pod's OOM kill takes every job with it). The killed
    copy fails like any other and the sweep records it."""
    import psutil

    me = psutil.Process()
    while not stop.wait(1.0):
        try:
            sizes = {}
            for p in me.children(recursive=True):
                try:
                    sizes[p] = _private_gb(p)
                except psutil.Error:
                    pass
            total = sum(sizes.values()) + _private_gb(me)
            if total <= limit_gb or not sizes:
                continue
            big = max(sizes, key=lambda p: sizes[p])
            victims = [big, *big.children(recursive=True)]
            for q in victims:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            killed.append(
                {"name": big.name(), "gb": round(sizes[big], 2), "total_gb": round(total, 2)}
            )
        except psutil.Error:
            continue


def _run_packed(
    inner_run,
    key,
    inputs,
    dirs: list[Path],
    n: int,
    slots,
    ram_gb: float | None = None,
    killed: list | None = None,
) -> list:
    """Run one copy per directory at ``n`` threads, concurrently, each pinned to its slot,
    under :func:`_ram_guard` when ``ram_gb`` is given (kills appended to ``killed``).
    Returns a UnitResult or the exception per copy."""
    import threading

    out: list = [None] * len(dirs)
    stop = threading.Event()
    guard = None
    if ram_gb is not None:
        guard = threading.Thread(
            target=_ram_guard, args=(stop, ram_gb, killed if killed is not None else []),
            daemon=True,
        )  # fmt: skip
        guard.start()

    def go(i: int) -> None:
        if slots is not None:  # this thread only; the tools it starts inherit the mask
            os.sched_setaffinity(0, slots[i])
        try:
            out[i] = inner_run(key, inputs, dirs[i], f"cpu,{n}")
        except Exception as e:  # noqa: BLE001 -- recorded per count, the sweep goes on
            out[i] = e

    ts = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(len(dirs))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    if guard is not None:
        guard.join()
    return out


def _ffs_seconds(r: UnitResult) -> dict[str, float]:
    return {side: sec for side, _, sec, _ in r.timings if side.startswith("ffs")}


def run_sweep(chk: Check, inner_run, key: dict, inputs: dict[str, Path], work: Path) -> UnitResult:
    """Solo 1-thread run, then each ladder count packed (see the module docstring)."""
    import shutil

    from ..workers import ram_budget_gb

    ladder = thread_ladder()
    budget = ladder[-1]
    packed = os.environ.get(PACK_ENV, "1").strip() != "0"
    repeat_due = not packed
    chk.with_reference = False
    ram_env = os.environ.get("FFS_MAX_RAM_GB")
    ram_gb = float(ram_env) if ram_env else ram_budget_gb()

    res = UnitResult()
    m: dict[str, float | None] = {}
    base_dir = work / "t001"
    chk.prep_from = None  # the solo run prepares its own inputs; never a previous unit's
    pin1 = _copy_slots(1, 1)
    with _parent_torch_one_thread():
        with _rung_env(1, ram_gb):
            killed: list = []
            base_res = _run_packed(inner_run, key, inputs, [base_dir], 1, pin1, ram_gb, killed)[0]
        if isinstance(base_res, Exception):
            if killed:
                raise RuntimeError(f"solo run passed the RAM budget {ram_gb:.0f} GB: {killed}")
            raise base_res
        per_copy_gb = max(_peak_child_gb(), 0.5)
        rels = sorted(
            {str(p.relative_to(base_dir)) for p, _ in base_res.artifacts if base_dir in p.parents}
        )
        res.artifacts += base_res.artifacts
        for side, sec in _ffs_seconds(base_res).items():
            res.timings.append((f"{side}@solo", "cpu", sec, 1))
        m["solo_seconds_t1"] = sum(_ffs_seconds(base_res).values())

        seconds: dict[int, float] = {}
        side_seconds: dict[str, dict[int, float]] = {}
        per_run: dict[str, dict] = {}
        digests: dict[str, set[str]] = {}
        repeat = 0.0
        chk.prep_from = base_dir  # copies hardlink the solo run's prepared inputs
        for n in ladder:
            k_cores = budget // n
            k = max(1, min(k_cores, int(ram_gb // (per_copy_gb * RAM_MARGIN))))
            if not packed:
                if n == 1:  # the solo run is the 1-thread result
                    continue
                k_cores = 2 if repeat_due and 2 * n <= budget else 1
                k = min(k, k_cores)
                repeat_due = repeat_due and k < 2
            m[f"copies_t{n}"] = float(k)
            if k < k_cores:
                m[f"ram_limited_t{n}"] = 1.0
            dirs = [work / f"t{n:03d}_c{i:02d}" for i in range(k)]
            with _rung_env(n, ram_gb / k):
                killed = []
                rs = _run_packed(inner_run, key, inputs, dirs, n, _copy_slots(n, k), ram_gb, killed)
            if killed:  # the forecast was low: record it, and pack the next counts by it
                m[f"ram_killed_t{n}"] = float(len(killed))
                res.provenance.setdefault("threads_ram_killed", {})[f"t{n}"] = killed
                per_copy_gb = max(per_copy_gb, max(x["gb"] for x in killed))
            ok = [(d, r) for d, r in zip(dirs, rs, strict=True) if not isinstance(r, Exception)]
            if len(ok) < k:
                m[f"failed_copies_t{n}"] = float(k - len(ok))
                bad = next(r for r in rs if isinstance(r, Exception))
                res.provenance.setdefault("threads_errors", {})[f"t{n}"] = repr(bad)[:500]
            if ok:
                secs = [sum(_ffs_seconds(r).values()) for _, r in ok]
                seconds[n] = float(np.median(secs))
                m[f"seconds_t{n}"] = seconds[n]
                m[f"seconds_spread_t{n}"] = float(max(secs) / max(min(secs), 1e-9))
                for side in _ffs_seconds(ok[0][1]):
                    side_seconds.setdefault(side, {})[n] = float(
                        np.median([_ffs_seconds(r).get(side, np.nan) for _, r in ok])
                    )
                    res.timings.append((f"{side}@t{n:03d}", "cpu", side_seconds[side][n], n))
                d0 = ok[0][0]
                cmp = compare_runs(base_dir, d0, rels)
                per_run[f"t{n:03d}"] = cmp
                for rel, c in cmp.items():
                    digests.setdefault(rel, {c.get("digest_base", "")}).add(c.get("digest", ""))
                if cmp:
                    m[f"max_rel_diff_t{n}"] = max(c["max_rel"] for c in cmp.values())
                    m[f"frac_changed_t{n}"] = max(c["frac_changed"] for c in cmp.values())
                for d, _ in ok[1:]:  # same count, same input: run-to-run noise only
                    rep = compare_runs(d0, d, rels)
                    repeat = max([repeat] + [c["max_rel"] for c in rep.values()])
                if n == 1:  # packed 1-thread copy against the solo one
                    repeat = max([repeat] + [c["max_rel"] for c in cmp.values()])
            for d in dirs:  # scored; up to `budget` copies of every output would pile up
                shutil.rmtree(d, ignore_errors=True)

    chk.prep_from = None
    thread_diffs = [
        v for k_, v in m.items() if k_.startswith("max_rel_diff_t") and k_ != "max_rel_diff_t1"
    ]
    m["max_rel_diff"] = max(thread_diffs, default=0.0)
    m["repeat_max_rel_diff"] = repeat
    m["n_distinct"] = float(max((len(d) for d in digests.values()), default=1))
    m["bit_identical"] = float(m["max_rel_diff"] == 0.0)
    m["n_threads_max"] = float(budget)
    m["gb_per_copy"] = per_copy_gb
    if not packed:
        m["seconds_t1"] = m["solo_seconds_t1"]
        seconds = {1: m["solo_seconds_t1"], **seconds}
        side_seconds = {s_: {1: sec, **side_seconds.get(s_, {})} for s_, sec in
                        _ffs_seconds(base_res).items()}  # fmt: skip
    m.update(scaling_summary(seconds))
    if packed:
        m.update(packing_summary(seconds, budget))
    if len(side_seconds) > 1:  # a check timing two ffs tools: each has its own curve
        for side, per in sorted(side_seconds.items()):
            m.update({f"{side}_{k_}": v for k_, v in scaling_summary(per).items()})
            if packed:
                pk = packing_summary(per, budget)
                m.update({f"{side}_{k_}": v for k_, v in pk.items() if not k_.startswith("jobs_")})
    res.metrics["threads"] = m

    report = work / "thread_sweep.json"
    report.write_text(
        json.dumps(
            {"ladder": ladder, "budget": budget, "seconds": seconds, "metrics": m,
             "base": "t001", "outputs": per_run},
            indent=1, default=float,
        )
    )  # fmt: skip
    res.artifacts.append((report, "keep"))
    worst_rel = max(
        ((rel, c["max_rel"]) for cmp in per_run.values() for rel, c in cmp.items()),
        key=lambda x: x[1],
        default=(None, 0.0),
    )
    res.provenance["threads"] = {
        "ladder": ladder,
        "budget": budget,
        "packed": packed,
        "worst_output": worst_rel[0],
        "changed_rel": CHANGED_REL,
    }
    res.provenance.update({k_: v for k_, v in base_res.provenance.items() if k_ != "threads"})
    return res


def sweep_check(inner: type[Check]) -> type[Check]:
    """``<inner>_threads``: the inner check's planning and inputs, swept over threads."""

    class ThreadSweep(inner):  # ty: ignore[unsupported-base]
        name = f"{inner.name}_threads"
        description = f"thread sweep of {inner.name}: ffs side at each CPU thread count"
        report = None  # summarised by summarise(), not the per-check report pages
        ffs_only_ok = True

        def run(self, key, inputs, work, device):
            return run_sweep(self, super().run, key, inputs, work)

    ThreadSweep.__name__ = ThreadSweep.__qualname__ = f"{inner.__name__}ThreadSweep"
    return ThreadSweep


def summarise(rows: list[dict]) -> str:
    """One TSV line per swept unit: reproducibility then scaling."""
    cols = ["check", "dataset", "unit_id", "bit_identical", "max_rel_diff", "n_distinct",
            "repeat_max_rel_diff", "speedup_best", "threads_best", "plateau_threads",
            "threads_best_throughput", "threads_pack"]  # fmt: skip
    lines = ["\t".join(cols + ["seconds_by_threads"])]
    for r in rows:
        secs = sorted(
            (int(k.split("_t")[-1]), v)
            for k, v in r.items()
            if k.startswith("threads.seconds_t") and v is not None
        )
        vals = [str(r.get(c, r.get(f"threads.{c}", ""))) for c in cols]
        lines.append("\t".join(vals + [" ".join(f"{n}:{s:.1f}" for n, s in secs)]))
    return "\n".join(lines)
