"""Thread sweep: one check's ffs side run on the same unit at each CPU thread count.

Two questions, both from GitHub issue #3 (the REML T map and allineate matrix moved with
the thread count on identical input):

1. Does the thread count change the result? Every output the check keeps is compared with
   the 1-thread run, and one count is run twice so a tool that differs run to run (GPU
   atomics, a seeded search) is not blamed on threads.
2. Where does thread scaling stop paying? Wall seconds per count give the speed-up curve
   and the smallest count within PLATEAU_TOL of the best.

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

LADDER = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)  # 3: odd splits differ from even ones
PLATEAU_TOL = 1.10  # "as fast as it gets" = within 10% of the best wall time
CHANGED_REL = 1e-6  # an element "changed" when |delta| exceeds this fraction of the scale
# Checks with nothing of ffs's that threads: none so far. Every check's run honours
# with_reference, so a sweep never refits a reference (MATLAB for nordic).
NOT_SWEEPABLE: frozenset[str] = frozenset()
_NUMERIC_TEXT = (".1D", ".1d", ".txt", ".tsv", ".csv", ".aff12")


def thread_ladder(n_cores: int | None = None) -> list[int]:
    """Counts to sweep: ``FFS_BENCH_THREAD_LADDER`` (``1,2,4``) or LADDER up to the
    physical cores this worker may use."""
    env = os.environ.get("FFS_BENCH_THREAD_LADDER")
    if env:
        return sorted({int(x) for x in env.split(",") if x.strip()})
    if n_cores is None:
        from ..workers import allowed_cpus, full_cpu_cores

        n_cores = len(full_cpu_cores(allowed_cpus())) or 1
    ladder = [n for n in LADDER if n <= n_cores]
    if n_cores not in ladder:
        ladder.append(n_cores)
    return ladder


@contextmanager
def _ffs_threads(n: int):
    old = os.environ.get("FFS_NUM_THREADS")
    os.environ["FFS_NUM_THREADS"] = str(n)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("FFS_NUM_THREADS", None)
        else:
            os.environ["FFS_NUM_THREADS"] = old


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


def compare_runs(base_dir: Path, other_dir: Path, rels: list[str]) -> dict[str, dict]:
    """Per output (relative to the run directory): distance and the two digests."""
    out = {}
    for rel in rels:
        pa, pb = base_dir / rel, other_dir / rel
        if not pb.exists():
            out[rel] = {"max_abs": float("inf"), "max_rel": float("inf"), "frac_changed": 1.0,
                        "missing": True}  # fmt: skip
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


def run_sweep(chk: Check, inner_run, key: dict, inputs: dict[str, Path], work: Path) -> UnitResult:
    """Run ``inner_run`` at each ladder count (the last twice) and score the outputs."""
    ladder = thread_ladder()
    repeat_n = ladder[-1]
    chk.with_reference = False
    runs: list[tuple[str, int, Path, UnitResult]] = []
    for tag, n in [(f"t{n:03d}", n) for n in ladder] + [(f"t{repeat_n:03d}_repeat", repeat_n)]:
        wd = work / tag
        with _ffs_threads(n):
            r = inner_run(key, inputs, wd, f"cpu,{n}")
        runs.append((tag, n, wd, r))

    res = UnitResult()
    base_tag, _, base_dir, base_res = runs[0]
    rels = sorted(
        {str(p.relative_to(base_dir)) for p, _ in base_res.artifacts if base_dir in p.parents}
    )
    m: dict[str, float | None] = {}
    seconds: dict[int, float] = {}
    per_run: dict[str, dict] = {}
    digests: dict[str, set[str]] = {}
    for tag, n, wd, r in runs:
        ffs_s = {s: sec for s, _, sec, _ in r.timings if s.startswith("ffs")}
        for side, sec in ffs_s.items():
            res.timings.append((f"{side}@{tag}", "cpu", sec, n))
        if not tag.endswith("_repeat"):
            seconds[n] = sum(ffs_s.values())
            m[f"seconds_t{n}"] = seconds[n]
        if tag.endswith("_repeat"):  # against the first run at the same count
            same = next(w for t, nn, w, _ in runs if nn == n and not t.endswith("_repeat"))
            rep = compare_runs(same, wd, rels)
            m["repeat_max_rel_diff"] = max((c["max_rel"] for c in rep.values()), default=0.0)
            per_run[tag] = rep
        elif wd != base_dir:
            cmp = compare_runs(base_dir, wd, rels)
            per_run[tag] = cmp
            for rel, c in cmp.items():
                digests.setdefault(rel, {c.get("digest_base", "")}).add(c.get("digest", ""))
            if cmp:
                m[f"max_rel_diff_t{n}"] = max(c["max_rel"] for c in cmp.values())
                m[f"frac_changed_t{n}"] = max(c["frac_changed"] for c in cmp.values())
        # The base run's outputs are the record; the others are scored now and pruned.
        keep_as = None if wd == base_dir else "regenerable"
        res.artifacts += [(p, keep_as or ret) for p, ret in r.artifacts]

    thread_diffs = [v for k, v in m.items() if k.startswith("max_rel_diff_t") and v is not None]
    m["max_rel_diff"] = max(thread_diffs, default=0.0)
    m["n_distinct"] = float(max((len(d) for d in digests.values()), default=1))
    m["bit_identical"] = float(m["max_rel_diff"] == 0.0)
    m["n_threads_max"] = float(ladder[-1])
    m.update(scaling_summary(seconds))
    sides = {s.split("@")[0] for s, *_ in res.timings}
    if len(sides) > 1:  # a check timing two ffs tools: each has its own curve
        for side in sorted(sides):
            per = {thr: sec for s, _, sec, thr in res.timings
                   if s.startswith(side + "@") and not s.endswith("_repeat") and thr}  # fmt: skip
            m.update({f"{side}_{k}": v for k, v in scaling_summary(per).items()})
    res.metrics["threads"] = m

    report = work / "thread_sweep.json"
    report.write_text(
        json.dumps(
            {"ladder": ladder, "seconds": seconds, "base": base_tag, "outputs": per_run,
             "mkl_cbwr": os.environ.get("MKL_CBWR")},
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
        "repeat": repeat_n,
        "worst_output": worst_rel[0],
        "mkl_cbwr": os.environ.get("MKL_CBWR"),
        "changed_rel": CHANGED_REL,
    }
    res.provenance.update({k: v for k, v in base_res.provenance.items() if k != "threads"})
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
            "repeat_max_rel_diff", "speedup_best", "threads_best", "plateau_threads"]  # fmt: skip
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
