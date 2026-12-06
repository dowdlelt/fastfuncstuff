"""Benchmark report: accuracy and timing figures, rebuilt from the worklist on every call.

``work -report DIR`` writes ``DIR/index.html`` with one collapsible section per check,
and, per figure, a vector SVG (for the page), a PDF (for a paper) and the CSV it was drawn
from. Everything is derived from the main worklist plus every ingested host set: new
units, datasets, hosts and architectures appear without a change here. A check opts in
with a ``report`` spec (``report_spec.ReportSpec``) that names its headline metrics.

Accuracy reads one row per unit: when a unit ran on several hosts, the latest finished run
counts (latest code), and the code versions behind each section are printed with it, so a
section mixing old and new code says so. Timing reads every run, since each host is its own
architecture.
"""

from __future__ import annotations

import ast
import html
import re
import sqlite3
import subprocess
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .report_spec import Metric, ReportSpec

PROV_KEYS = {
    "host": ("cpu_model", "gpu", "n_physical_cores"),
    "worker": ("threads", "hostname", "cpus", "l3_split"),
    "ffs": ("ffs_sha",),
    "scorer": ("check_hash",),  # recorded from 2026-11-28; older units show "?"
    "run": ("sides",),  # "ffs" for an ffs-only run (work -run -sides ffs)
    "versions": (),  # every key: tool -> results version (tool_versions.py), from 2026-12-06
}


# ---------------------------------------------------------------- loading


def short_cpu(model: str | None) -> str:
    if not model:
        return "CPU"
    s = re.sub(r"\((R|TM)\)", "", model)
    s = re.sub(r"\s+CPU\s*@.*$|\s+\d+-Core Processor.*$|^(Intel|AMD)\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def short_gpu(name: str | None) -> str:
    if not name:
        return "GPU"
    return re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", name).strip()


def arch_label(device: str, cpu_model: str | None, gpu: str | None) -> str:
    if device == "cuda":
        return f"{short_gpu(gpu)} (CUDA)"
    if device == "mps":
        return f"{short_gpu(gpu) if gpu else 'Apple GPU'} (MPS)"
    return f"{short_cpu(cpu_model)} (CPU)"


def _read_db(path: Path, check: str, host: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one wide row per finished unit, timings long) from one worklist file."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        units = pd.read_sql(
            "SELECT id AS unit_id, dataset, unit_key, finished_at FROM units"
            " WHERE check_name=? AND status='done'",
            db,
            params=(check,),
        )
        if units.empty:
            return pd.DataFrame(), pd.DataFrame()
        q = "SELECT unit_id, {cols} FROM {t} WHERE unit_id IN (SELECT id FROM units WHERE check_name=? AND status='done')"
        met = pd.read_sql(
            q.format(cols="judge || '.' || metric AS key, value", t="metrics"), db, params=(check,)
        )
        tim = pd.read_sql(
            q.format(cols="side, device, seconds, threads", t="timings"), db, params=(check,)
        )
        prov = pd.read_sql(q.format(cols="side, key, value", t="provenance"), db, params=(check,))
    finally:
        db.close()
    keep = [(s, k) for s, ks in PROV_KEYS.items() for k in ks]
    prov = prov[
        [(s, k) in keep or s == "versions" for s, k in zip(prov.side, prov.key, strict=False)]
    ]
    prov = prov.assign(col=prov.side + "." + prov.key).pivot_table(
        index="unit_id", columns="col", values="value", aggfunc="first"
    )
    wide = met.pivot_table(index="unit_id", columns="key", values="value", aggfunc="first")
    units = units.set_index("unit_id").join(prov).join(wide).reset_index()
    units.insert(0, "host", host)
    for c in (
        "host.cpu_model",
        "host.gpu",
        "host.n_physical_cores",
        "ffs.ffs_sha",
        "worker.threads",
        "worker.cpus",
        "worker.l3_split",
        "scorer.check_hash",
    ):
        if c not in units:
            units[c] = None
    tim = tim.merge(
        units[["unit_id", "dataset", "host.cpu_model", "host.gpu", "worker.threads"]],
        on="unit_id",
    )
    tim.insert(0, "host", host)
    tim["arch"] = [
        arch_label(d, c, g)
        for d, c, g in zip(tim.device, tim["host.cpu_model"], tim["host.gpu"], strict=False)
    ]
    return units, tim


def worklist_files(root: Path) -> list[tuple[str, Path]]:
    """('local', main worklist) then every ingested host set, by its label."""
    root = Path(root)
    out = [("local", root / "worklist.sqlite")]
    db = sqlite3.connect(f"file:{root / 'worklist.sqlite'}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT label, path FROM hostsets ORDER BY ingested_at").fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        db.close()
    out += [(label, Path(p) / "worklist.sqlite") for label, p in rows]
    return [(h, p) for h, p in out if p.exists()]


REPO = Path(__file__).resolve().parents[2]


def _module_file(mod: str) -> Path | None:
    p = REPO / Path(*mod.split("."))
    for f in (p.with_suffix(".py"), p / "__init__.py"):
        if f.is_file():
            return f
    return None


def tool_code(code: tuple[str, ...]) -> tuple[str, ...]:
    """Restrict ``ReportSpec.code`` to the tool's own modules.

    Benchmark check/scorer modules are tracked separately by ``scorer.check_hash``;
    including them here would mark every unit stale whenever a report spec or scorer
    is edited even though no tool code changed.
    """
    return tuple(m for m in code if not m.startswith("fastfuncstuff.benchmark."))


@cache
def code_files(entries: tuple[str, ...]) -> tuple[str, ...]:
    """Repo files the entry modules import. Every import of an entry module counts (CLIs
    import lazily inside main() to start fast); below them only module-level imports, since
    following every lazy import reaches half the package and flags every unrelated commit."""
    seen: set[Path] = set()
    stack = [(m, True) for m in entries]
    while stack:
        mod, entry = stack.pop()
        f = _module_file(mod)
        if f is None or f in seen:
            continue
        seen.add(f)
        pkg = mod if f.name == "__init__.py" else mod.rsplit(".", 1)[0]
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree) if entry else tree.body:
            if isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    parts = pkg.split(".")[: len(pkg.split(".")) - (n.level - 1)]
                    base = ".".join([*parts, base] if base else parts)
                if base.startswith("fastfuncstuff"):
                    stack += [(base, False)] + [(f"{base}.{a.name}", False) for a in n.names]
            elif isinstance(n, ast.Import):
                stack += [(a.name, False) for a in n.names if a.name.startswith("fastfuncstuff")]
    return tuple(sorted(str(p.relative_to(REPO)) for p in seen))


def entry_files(entries: tuple[str, ...]) -> tuple[str, ...]:
    """Only the files of the entry modules themselves: the tool's CLI and core modules
    named in ``ReportSpec.code``, none of what they import."""
    files = (_module_file(m) for m in entries)
    return tuple(sorted(str(f.relative_to(REPO)) for f in files if f is not None))


@cache
def commit_time(sha: str) -> float:
    """Commit date, so the newest code wins, not the last run to finish (hosts lag)."""
    r = subprocess.run(
        ["git", "-C", str(REPO), "log", "-1", "--format=%ct", sha], capture_output=True, text=True
    )
    return float(r.stdout.strip() or 0)


@cache
def code_changed(old: str | None, new: str | None, files: tuple[str, ...]) -> bool:
    """Whether any of ``files`` differs between two commits; unknown commits count as changed."""
    if old == new:
        return False
    if not old or not new or not files or not (REPO / ".git").exists():
        return True
    r = subprocess.run(
        ["git", "-C", str(REPO), "diff", "--quiet", old, new, "--", *files],
        capture_output=True,
    )
    return r.returncode != 0


@cache
def contains(sha: str | None, since: str) -> bool:
    """Whether commit ``sha`` includes ``since``; an unknown commit does not."""
    if not sha or not (REPO / ".git").exists():
        return False
    r = subprocess.run(
        ["git", "-C", str(REPO), "merge-base", "--is-ancestor", since, sha], capture_output=True
    )
    return r.returncode == 0


# Cores per L3 cache, for runs recorded before workers logged ``l3_split`` themselves.
L3_CORES = {"AMD EPYC 9555": 8}


def l3_split(cpus: object, cpu_model: object, n_physical: object, recorded: object = None) -> bool:
    """Whether a pinned worker's cores spanned more than one L3 cache domain.

    ffs timed 10-25x slow on such workers (epyc4-6 blipflip, allineate) while the
    references barely changed, so their timings measure placement, not the code. Runs
    from 2026-11-30 record it (``worker.l3_split``); older EPYC runs are judged from the
    CPU list: physical cores number below ``n_physical`` (SMT siblings sit above)."""
    if recorded is not None and not (isinstance(recorded, float) and np.isnan(recorded)):
        return str(recorded).lower() in ("true", "1")
    size = next((n for k, n in L3_CORES.items() if k in str(cpu_model)), None)
    if size is None or not isinstance(cpus, str) or not cpus:
        return False
    try:
        nphys = int(float(n_physical))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        nphys = 10**9
    phys = {int(c) for c in cpus.split(",") if c.strip()}
    phys = {c for c in phys if c < nphys} or phys
    return len({c // size for c in phys}) > 1


@cache
def repo_head() -> str | None:
    if not (REPO / ".git").exists():
        return None
    r = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() or None


def revalidated_pairs(root: Path, check: str) -> list[tuple[str, str]]:
    """(from_sha, to_sha) of every revalidation of ``check`` whose units all agreed: runs on
    code like from_sha were rerun on code like to_sha and gave the same numbers."""
    try:
        db = sqlite3.connect(f"file:{Path(root) / 'worklist.sqlite'}?mode=ro", uri=True)
        rows = db.execute(
            "SELECT from_sha, to_sha, MIN(agree), COUNT(*) FROM revalidations WHERE check_name=?"
            " GROUP BY from_sha, to_sha",
            (check,),
        ).fetchall()
        db.close()
    except sqlite3.Error:
        return []
    return [(f, t) for f, t, ok, n in rows if ok and n]


def version_state(
    sha: str | None,
    recorded: dict[str, str],
    tools: tuple[str, ...],
    files: tuple[str, ...],
    head: str | None,
    verified: list[tuple[str, str]],
) -> tuple[bool, bool]:
    """(stale, unverified) for one run.

    A run of a different MAJOR results version than its tools' current one is stale
    (tool_versions.py; a run recorded before versions existed counts as 1.0.0, and
    ``ReportSpec.since`` still ages runs before a known change). Otherwise it counts, and
    is fresh when its tool code is the current code or a revalidation showed code like its
    own reproduces the current code; changed code without a bump is *unverified*, which
    ``work -revalidate`` confirms or exposes."""
    from ..tool_versions import LEGACY_VERSION, major, tool_version

    if any(major(recorded.get(t) or LEGACY_VERSION) != major(tool_version(t)) for t in tools):
        return True, False
    if not code_changed(sha, head, files):
        return False, False
    reproduced = any(
        not code_changed(sha, f, files) and not code_changed(t, head, files) for f, t in verified
    )
    return False, not reproduced


def load_check(
    root: Path,
    check: str,
    code: tuple[str, ...] = (),
    include_stale: bool = False,
    ref_tools: tuple[str, ...] = (),
    since: str | None = None,
    stale_scope: str = "imports",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(all runs wide, one row per unit (latest run), timings long over the runs kept).

    By default the report shows the code as it is: runs of an older MAJOR tool version
    (tool_versions.py, :func:`version_state`) are dropped from accuracy and timing alike
    (a unit with only such runs drops out until it is rerun), and so are timings from
    workers that straddled an L3 domain. Runs on changed code of the current major stay,
    flagged ``unverified`` until a revalidation covers them.
    ``include_stale`` keeps every run, old ones flagged ``stale`` (drawn hollow).

    A reference tool's results do not age with our code, so ``ref_tools`` (the spec's
    references) carry over: an ffs-only run (``-sides ffs``) takes its reference columns
    (``*_<ref>``) from the unit's latest complete run, and reference-side timings of
    stale runs stay. Pair metrics (ffs against the reference) come from fresh runs only.

    ``stale_scope``: which files count as the tool's code: ``imports`` (default) every file
    its tool imports; ``entry`` only the tool's own modules. A one-line cleanup in
    a shared module (design/matrices.py, qc/render.py) otherwise ages nine checks at once,
    which hides how much of the bench has really been run (12-02).

    ``since`` (``ReportSpec.since``) also ages runs on commits without it, for changes to
    the check's own arguments, which the tool-code comparison cannot see."""
    runs, tims = [], []
    for host, path in worklist_files(root):
        u, t = _read_db(path, check, host)
        if not u.empty:
            runs.append(u)
            tims.append(t)
    if not runs:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    allruns = pd.concat(runs, ignore_index=True).copy()
    tim = pd.concat(tims, ignore_index=True)
    if "run.sides" not in allruns:
        allruns = allruns.assign(**{"run.sides": None})
    # Stale: the run's tool code differs from the newest code any run used (commit date
    # first; a commit git does not know falls back to when its runs finished).
    shas = [s for s in allruns["ffs.ffs_sha"].dropna().unique() if isinstance(s, str)]
    last = allruns.groupby("ffs.ffs_sha").finished_at.max()
    head = max(shas, key=lambda s: (commit_time(s), last[s])) if shas else None
    tool_entries = tool_code(tuple(code))
    if not tool_entries:
        files: tuple[str, ...] = ()
    elif stale_scope == "entry":
        files = entry_files(tool_entries)
    else:
        files = code_files(tool_entries)
    from ..tool_versions import tools_of

    tools = tools_of(tuple(code))
    if tools and files:
        cur = repo_head() or head
        verified = revalidated_pairs(root, check)
        vcols = [f"versions.{t}" for t in tools]
        states = [
            version_state(
                s if isinstance(s, str) else None,
                {
                    t: r[c]
                    for t, c in zip(tools, vcols, strict=True)
                    if c in r and isinstance(r[c], str)
                },
                tools,
                files,
                cur,
                verified,
            )
            for s, (_, r) in zip(allruns["ffs.ffs_sha"], allruns.iterrows(), strict=True)
        ]
        allruns["stale"] = [st for st, _ in states]
        allruns["unverified"] = [uv for _, uv in states]
    else:
        allruns["stale"] = [
            code_changed(s if isinstance(s, str) else None, head, files) if files else s != head
            for s in allruns["ffs.ffs_sha"]
        ]
        allruns["unverified"] = False
    if since:
        old = [
            not contains(s if isinstance(s, str) else None, since) for s in allruns["ffs.ffs_sha"]
        ]
        allruns["stale"] |= np.array(old, bool)
    allruns["unverified"] = allruns["unverified"].astype(bool) & ~allruns["stale"].astype(bool)
    everything = allruns
    if not include_stale:
        fresh = allruns.loc[~allruns.stale, ["host", "unit_id"]]
        split = allruns[[l3_split(c, m, n, r) for c, m, n, r in zip(
            allruns["worker.cpus"], allruns["host.cpu_model"],
            allruns["host.n_physical_cores"], allruns["worker.l3_split"], strict=False)]]  # fmt: skip
        unsplit = allruns[["host", "unit_id"]].merge(
            split[["host", "unit_id"]], how="left", indicator=True
        )
        unsplit = unsplit[unsplit._merge == "left_only"].drop(columns="_merge")
        keep = fresh.merge(unsplit)
        is_ref = tim.side.isin(ref_tools)
        tim = pd.concat(
            [tim[~is_ref].merge(keep, on=["host", "unit_id"]),
             tim[is_ref].merge(unsplit, on=["host", "unit_id"])],
            ignore_index=True,
        )  # fmt: skip
        allruns = allruns[~allruns.stale].copy()
        if allruns.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    # Accuracy comes from the latest complete run; an ffs-only run (no reference judges)
    # counts only when nothing complete exists. Every kept run still feeds the timings.
    complete = allruns["run.sides"].fillna("all").eq("all")
    latest = (
        allruns.assign(_c=complete)
        .sort_values(["_c", "finished_at"])
        .drop_duplicates("unit_id", keep="last")
        .drop(columns="_c")
        .copy()
    )
    if not include_stale and ref_tools:
        latest = _fill_reference_columns(latest, everything, ref_tools)
    return allruns, latest.sort_values("unit_id").reset_index(drop=True), tim


def _fill_reference_columns(
    latest: pd.DataFrame, everything: pd.DataFrame, ref_tools: tuple[str, ...]
) -> pd.DataFrame:
    """Reference-tool columns of ffs-only rows, from each unit's latest complete run."""
    from .report_spec import is_reference_metric

    cols = [
        c for c in everything.columns
        if "." in c and is_reference_metric(c.split(".", 1)[1], ref_tools)
    ]  # fmt: skip
    ffs_only = latest["run.sides"].eq("ffs")
    if not cols or not ffs_only.any():
        return latest
    complete = everything[everything["run.sides"].fillna("all").eq("all")]
    donor = complete.sort_values("finished_at").drop_duplicates("unit_id", keep="last")
    donor = donor.set_index("unit_id")[cols]
    latest = latest.copy()
    for c in cols:
        if c not in latest:
            latest[c] = np.nan
    rows = latest.index[ffs_only & latest.unit_id.isin(donor.index)]
    vals = donor.loc[latest.loc[rows, "unit_id"], cols].to_numpy()
    latest.loc[rows, cols] = latest.loc[rows, cols].where(latest.loc[rows, cols].notna(), vals)
    return latest


def metric_long(df: pd.DataFrame, m: Metric, spec: ReportSpec) -> pd.DataFrame:
    """unit_id, dataset, tool, value for one headline metric (tool '' for a pair metric)."""
    if "{tool}" not in m.key:
        if m.key not in df:
            return pd.DataFrame(columns=["unit_id", "dataset", "tool", "value", "suffix"])
        d = df[["unit_id", "dataset", "stale"]].assign(tool="", suffix="", value=df[m.key])
        return d.dropna(subset=["value"])
    parts = [
        df[["unit_id", "dataset", "stale"]].assign(
            tool=name, suffix=suf, value=df[m.key.format(tool=suf)]
        )
        for suf, name in spec.tools.items()
        if m.key.format(tool=suf) in df
    ]
    if not parts:
        return pd.DataFrame(columns=["unit_id", "dataset", "tool", "value", "suffix"])
    return pd.concat(parts, ignore_index=True).dropna(subset=["value"])


def failures(d: pd.DataFrame, m: Metric) -> pd.DataFrame:
    if m.kind == "rate":
        return d[d.value < 0.5]
    if m.line is None or m.better == "none":
        return d.iloc[:0]
    return d[d.value > m.line] if m.better == "lower" else d[d.value < m.line]


def speedups(tim: pd.DataFrame, spec: ReportSpec) -> pd.DataFrame:
    """Per unit and host: reference seconds / ffs seconds, for each spec pair and ffs device."""
    rows = []
    for ffs_sides, ref_sides in spec.speedup:
        fs, rs = ffs_sides.split("+"), ref_sides.split("+")
        for (host, uid), g in tim.groupby(["host", "unit_id"]):  # ty: ignore[not-iterable]
            ref = g[g.side.isin(rs)]
            if set(ref.side) != set(rs):
                continue
            ref_s = ref.groupby("side").seconds.min().sum()
            for _dev, gd in g[g.side.isin(fs)].groupby("device"):
                if set(gd.side) != set(fs):
                    continue
                rows.append({
                    "host": host, "unit_id": uid, "dataset": g.dataset.iloc[0],
                    "pair": f"{' + '.join(spec.timing.get(s, s) for s in fs)} vs "
                            f"{' + '.join(spec.timing.get(s, s) for s in rs)}",
                    "ffs_arch": gd.arch.iloc[0], "ref_arch": ref.arch.iloc[0],
                    "ffs_s": gd.seconds.sum(), "ref_s": ref_s,
                    "speedup": ref_s / gd.seconds.sum(),
                })  # fmt: skip
    meas = pd.DataFrame(rows)
    est = estimated_speedups(tim, spec)
    if len(meas):
        meas["estimated"] = False
    return pd.concat([meas, est], ignore_index=True) if len(est) else meas


MIN_CALIBRATION = 3


def estimated_speedups(tim: pd.DataFrame, spec: ReportSpec) -> pd.DataFrame:
    """Speed-ups on a machine that ran ffs on a unit but not the reference.

    The reference time there is estimated from another machine that did run it: that
    machine's time on the unit x the median ratio of the two machines' reference times
    over the units both ran (the calibration units, at least MIN_CALIBRATION). This is
    what lets the slow references run on the server alone while Chronos and the Mac still
    report reference CPU -> ffs CPU -> ffs GPU on their own hardware. The spread of the
    ratio is kept, so the figure can say how far to trust it."""
    if tim.empty:
        return pd.DataFrame()
    t = tim.assign(machine=tim["host.cpu_model"].fillna(tim.host))
    rows = []
    for ffs_sides, ref_sides in spec.speedup:
        fs, rs = ffs_sides.split("+"), ref_sides.split("+")
        r = t[t.side.isin(rs)]
        # per (machine, unit): the reference sides' total, only where all of them ran
        ok = r.groupby(["machine", "unit_id"]).side.nunique() == len(rs)
        ref = (r.groupby(["machine", "unit_id", "side"]).seconds.min()
               .groupby(["machine", "unit_id"]).sum()[ok])  # fmt: skip
        if ref.empty:
            continue
        ref_arch = r.groupby("machine").arch.first()
        by_m = ref.unstack("machine")
        f = t[t.side.isin(fs)]
        for (m, uid, _dev), g in f.groupby(["machine", "unit_id", "device"]):
            if set(g.side) != set(fs) or (
                m in by_m and uid in by_m.index and by_m.at[uid, m] == by_m.at[uid, m]
            ):
                continue  # measured, or incomplete
            if m not in by_m or uid not in by_m.index:
                continue
            best = None
            for other in by_m.columns:
                if other == m or by_m.at[uid, other] != by_m.at[uid, other]:
                    continue
                both = by_m[[m, other]].dropna()
                if len(both) < MIN_CALIBRATION:
                    continue
                q = both[m] / both[other]
                if best is None or len(both) > best[1]:
                    best = (other, len(both), q.median(), q.quantile(0.25), q.quantile(0.75))
            if best is None:
                continue
            other, n, ratio, q1, q3 = best
            ref_s = by_m.at[uid, other] * ratio
            ffs_s = g.seconds.sum()
            rows.append({
                "host": g.host.iloc[0], "unit_id": uid, "dataset": g.dataset.iloc[0],
                "pair": f"{' + '.join(spec.timing.get(s, s) for s in fs)} vs "
                        f"{' + '.join(spec.timing.get(s, s) for s in rs)}",
                "ffs_arch": g.arch.iloc[0], "ref_arch": ref_arch.get(m, m),
                "ffs_s": ffs_s, "ref_s": ref_s, "speedup": ref_s / ffs_s, "estimated": True,
                "calib_from": ref_arch.get(other, other), "calib_n": n,
                "calib_ratio": ratio, "calib_q1": q1, "calib_q3": q3,
            })  # fmt: skip
    return pd.DataFrame(rows)


def agreement(allruns: pd.DataFrame, spec: ReportSpec) -> pd.DataFrame:
    """Units run on more than one host: how far their headline metrics differ."""
    multi = allruns[allruns.unit_id.duplicated(keep=False)]
    if multi.empty:
        return pd.DataFrame()
    rows = []
    for m in spec.metrics:
        keys = [m.key.format(tool=s) for s in spec.tools] if "{tool}" in m.key else [m.key]
        for k in keys:
            if k not in multi:
                continue
            g = multi.groupby("unit_id")
            spread = (g[k].max() - g[k].min()).dropna()
            shas = g["ffs.ffs_sha"].nunique()
            if spread.empty:
                continue
            rows.append({
                "metric": k, "units": len(spread),
                "median |diff|": spread.median(), "max |diff|": spread.max(),
                "worst unit": int(spread.idxmax()),
                "units on different code": int((shas.loc[spread.index] > 1).sum()),
            })  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import seaborn as sns

    sns.set_theme(context="paper", style="ticks", font_scale=1.0)
    matplotlib.rcParams.update({
        "svg.fonttype": "none", "pdf.fonttype": 42,  # text stays text, for editing in a paper
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150,
    })  # fmt: skip


def _save(fig, out: Path, stem: str, data: pd.DataFrame) -> str:
    import matplotlib.pyplot as plt

    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    data.to_csv(out / f"{stem}.csv", index=False)
    return stem


def _palette(datasets) -> dict[str, tuple]:
    import seaborn as sns

    ds = sorted(set(datasets))
    base = sns.color_palette("tab10" if len(ds) <= 10 else "husl", len(ds))
    return dict(zip(ds, base, strict=False))


def _wrap(label: str, width: int = 34) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(label, width))


def _arch_style(arch: str) -> tuple[str, str]:
    """Colorblind-safe (color, marker) per hardware architecture label."""
    if "CUDA" in arch:
        return ("#1f5a9e", "o")
    if "MPS" in arch:
        return ("#0f8b8d", "D")
    if "EPYC" in arch:
        return ("#d95f02", "s")
    if "Xeon" in arch:
        return ("#6c757d", "^")
    if "CPU" in arch:
        return ("#8c564b", "v")
    return ("#495057", "P")


def _arch_display(arch: str) -> str:
    return arch.replace("arm (MPS)", "Apple GPU (MPS)").replace("arm (CPU)", "Apple Silicon (CPU)")


def _grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, which="major", ls=":", lw=0.6, alpha=0.35, color="0.65", zorder=0)


def _repel_annotations(fig, ax, anns: list, pad_px: float = 3.0) -> None:
    """Nudge overlapping point annotations in display space so labels never collide."""
    if len(anns) < 2:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    pts_to_px = fig.dpi / 72.0
    for _ in range(45):
        moved = False
        bbs = [a.get_window_extent(renderer) for a in anns]
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                b1, b2 = bbs[i], bbs[j]
                dx_ov = min(b1.x1, b2.x1) - max(b1.x0, b2.x0) + pad_px
                dy_ov = min(b1.y1, b2.y1) - max(b1.y0, b2.y0) + pad_px
                if dx_ov > 0 and dy_ov > 0:
                    cy1 = (b1.y0 + b1.y1) / 2
                    cy2 = (b2.y0 + b2.y1) / 2
                    shift_y = (dy_ov / 2.0 + 1.5) / pts_to_px
                    sgn = 1.0 if cy1 >= cy2 else -1.0
                    # If stacked closely, separate vertically (and slightly horizontally if needed)
                    x1, y1 = anns[i].xyann
                    x2, y2 = anns[j].xyann
                    anns[i].xyann = (x1, y1 + sgn * shift_y)
                    anns[j].xyann = (x2, y2 - sgn * shift_y)
                    moved = True
            # Keep inside axes vertically
            bb = anns[i].get_window_extent(renderer)
            x, y = anns[i].xyann
            if bb.y1 > ax_bb.y1 - 2:
                anns[i].xyann = (x, y - (bb.y1 - ax_bb.y1 + 3) / pts_to_px)
                moved = True
            elif bb.y0 < ax_bb.y0 + 2:
                anns[i].xyann = (x, y + (ax_bb.y0 - bb.y0 + 3) / pts_to_px)
                moved = True
        if not moved:
            break
        fig.canvas.draw()


def _tool_timing_pairs(spec: ReportSpec) -> list[tuple[str, str]]:
    """Map metric tool suffixes in ``spec.tools`` to timing sides in ``spec.timing``."""
    out: list[tuple[str, str]] = []
    for tkey, tname in spec.tools.items():
        if tkey in spec.timing:
            out.append((tkey, tkey))
        elif f"ffs_{tkey}" in spec.timing:
            out.append((tkey, f"ffs_{tkey}"))
        elif f"ref_{tkey}" in spec.timing:
            out.append((tkey, f"ref_{tkey}"))
        else:
            matches = [side for side, sname in spec.timing.items() if sname == tname]
            if matches:
                out.append((tkey, matches[0]))
    return out


def _dots(ax, d: pd.DataFrame, x: str, order, pal, by_dataset: bool = False) -> None:
    """One dot per unit, jittered by a fixed seed (figures do not change between builds);
    units whose latest run predates a change to the code under test are hollow. On a
    per-dataset axis the colour would repeat the axis, so ``by_dataset`` drops it."""
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(0)
    pos = d[x].map({k: i for i, k in enumerate(order)}).to_numpy(float)
    xs = pos + rng.uniform(-0.22, 0.22, len(d))
    cols = ["#3b6ea8" if by_dataset else pal[k] for k in d.dataset]
    stale = d["stale"].fillna(False).to_numpy(bool) if "stale" in d else np.zeros(len(d), bool)
    ax.scatter(xs[~stale], d.value.to_numpy()[~stale], s=11, c=[c for c, st in zip(cols, stale, strict=False) if not st],
               lw=0, alpha=0.85, zorder=3)  # fmt: skip
    if stale.any():
        ax.scatter(xs[stale], d.value.to_numpy()[stale], s=11, facecolors="none",
                   edgecolors=[c for c, st in zip(cols, stale, strict=False) if st], lw=0.8, zorder=3)  # fmt: skip
    handles = [] if by_dataset else [
        Line2D([], [], ls="", marker="o", ms=3.5, color=pal[k], label=k)
        for k in sorted(d.dataset.unique())
    ]  # fmt: skip
    if stale.any():
        handles.append(Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", color="0.3",
                              label="run before a code change"))  # fmt: skip
    if by_dataset and handles:  # one entry: inside the axes, clear of the threshold label
        ax.legend(handles=handles, loc="lower right", fontsize=6, handletextpad=0.2)
    elif len(handles) > 1:
        ax.legend(handles=handles, title="dataset", bbox_to_anchor=(1.01, 1), loc="upper left",
                  fontsize=6, title_fontsize=7, ncol=2 if len(handles) > 14 else 1,
                  handletextpad=0.2)  # fmt: skip


def _dataset_legend(ax, n):
    if not ax.get_legend_handles_labels()[0] or n < 2:
        return
    ax.legend(
        title="dataset", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=6,
        title_fontsize=7, ncol=2 if n > 14 else 1, markerscale=0.8, handletextpad=0.2,
    )  # fmt: skip


def _threshold(ax, m: Metric, horizontal=True):
    if m.line is None:
        return
    (ax.axhline if horizontal else ax.axvline)(m.line, ls="--", lw=0.8, c="0.45", zorder=0)
    if m.line_label and horizontal:
        ax.annotate(
            m.line_label, (1, m.line), xycoords=("axes fraction", "data"), xytext=(2, 0),
            textcoords="offset points", fontsize=6, color="0.35", va="center",
        )  # fmt: skip


def _fig_metric_ecdf(d: pd.DataFrame, m: Metric, out: Path, stem: str) -> str:
    """Two-panel ECDF + worst-datasets caterpillar for high-dataset-count pair metrics."""
    import matplotlib.pyplot as plt

    vals = np.sort(d.value.to_numpy(float))
    n = len(vals)
    cdf = np.arange(1, n + 1, dtype=float) / n

    fig, (ax_ecdf, ax_cat) = plt.subplots(
        1, 2, figsize=(7.8, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.42}
    )
    ax_ecdf.step(vals, cdf, where="post", color="#1f5a9e", lw=1.6, zorder=3)
    if m.log:
        ax_ecdf.set_xscale("log")
    _grid(ax_ecdf)

    if m.line is not None:
        ax_ecdf.axvline(m.line, ls="--", lw=0.9, c="0.35", zorder=2)
        if m.better == "higher":
            ax_ecdf.axvspan(
                m.line, max(vals[-1], m.line) * 1.1, color="#e8f5e9", alpha=0.45, zorder=0
            )
            pass_pct = float((vals >= m.line).mean() * 100)
        elif m.better == "lower":
            lo_x = min(vals[0], m.line) * (0.7 if m.log else 0.95)
            ax_ecdf.axvspan(lo_x, m.line, color="#e8f5e9", alpha=0.45, zorder=0)
            pass_pct = float((vals <= m.line).mean() * 100)
        else:
            pass_pct = np.nan
    else:
        pass_pct = np.nan

    p50 = float(np.median(vals))
    tail_q, tail_lbl = (10, "p10") if m.better == "higher" else (90, "p90")
    ptail = float(np.percentile(vals, tail_q))
    ax_ecdf.axvline(p50, ls=":", lw=1.0, c="#d95f02", zorder=2)
    ax_ecdf.axvline(ptail, ls=":", lw=0.9, c="0.5", zorder=2)

    lines = [
        f"n = {n} ({d.dataset.nunique()} ds)",
        f"median = {p50:.3g}",
        f"{tail_lbl} = {ptail:.3g}",
    ]
    if pass_pct == pass_pct:
        lines.append(f"pass ({m.line:g}) = {pass_pct:.1f}%")
    ax_ecdf.text(
        0.04 if m.better == "higher" else 0.96,
        0.95 if m.better == "higher" else 0.08,
        "\n".join(lines),
        transform=ax_ecdf.transAxes,
        ha="left" if m.better == "higher" else "right",
        va="top" if m.better == "higher" else "bottom",
        fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.85", "alpha": 0.9},
        zorder=4,
    )
    ax_ecdf.set(xlabel=_wrap(m.label, 40), ylabel="cumulative share of units", ylim=(0, 1.03))
    ax_ecdf.set_title("Distribution across all units", fontsize=8.5, pad=6)

    # Right panel: worst 12 datasets by median (or largest IQR when direction is "none")
    agg = d.groupby("dataset").agg(
        q25=("value", lambda s: s.quantile(0.25)),
        med=("value", "median"),
        q75=("value", lambda s: s.quantile(0.75)),
        n=("value", "count"),
        stale=("stale", lambda s: float(s.fillna(False).mean()) if "stale" in d else 0.0),
    )
    if m.better == "higher":
        worst_ds = agg.sort_values("med", ascending=True).head(12)
        title_r = "Lowest-scoring datasets"
    elif m.better == "lower":
        worst_ds = agg.sort_values("med", ascending=False).head(12)
        title_r = "Highest-error datasets"
    else:
        worst_ds = agg.assign(_iqr=agg.q75 - agg.q25).sort_values("_iqr", ascending=False).head(12)
        title_r = "Widest-spread datasets"

    worst_ds = worst_ds.iloc[::-1]  # worst at top
    ys = np.arange(len(worst_ds))
    ax_cat.axvline(p50, ls=":", lw=1.0, c="#d95f02", zorder=1)
    if m.line is not None:
        ax_cat.axvline(m.line, ls="--", lw=0.9, c="0.35", zorder=1)
    for y, (_ds_name, r) in zip(ys, worst_ds.iterrows(), strict=False):
        ax_cat.plot([r.q25, r.q75], [y, y], color="0.45", lw=1.2, zorder=2)
        is_stale = r.stale > 0.5
        ax_cat.scatter(
            [r.med],
            [y],
            s=24,
            facecolors="white" if is_stale else "#1f5a9e",
            edgecolors="#1f5a9e",
            linewidths=1.1,
            zorder=3,
        )
    if m.log:
        ax_cat.set_xscale("log")
    _grid(ax_cat, axis="x")
    ax_cat.set_yticks(ys)
    ax_cat.set_yticklabels([f"{ds} ({int(r.n)})" for ds, r in worst_ds.iterrows()], fontsize=6.5)
    ax_cat.set_xlabel(_wrap(m.label, 34))
    ax_cat.set_title(title_r, fontsize=8.5, pad=6)
    return _save(fig, out, stem, d)


def fig_metric(d: pd.DataFrame, m: Metric, spec: ReportSpec, pal, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt
    import seaborn as sns

    if m.log:
        d = d[d.value > 0]
    pair = (d.tool == "").all()
    x = "dataset" if pair else "tool"
    order = (
        sorted(d.dataset.unique()) if pair else [t for t in spec.tools.values() if t in set(d.tool)]
    )
    if pair and m.kind != "rate" and len(order) > 12:
        return _fig_metric_ecdf(d, m, out, stem)
    if m.kind == "rate":
        share = d.groupby(x).value.agg(["mean", "sum", "count"]).reindex(order).reset_index()
        fig, ax = plt.subplots(figsize=(max(2.6, 0.75 * len(order) + 1), 2.8))
        sns.barplot(data=share, x=x, y="mean", order=order, color="0.75", ax=ax)
        for i, r in share.iterrows():
            ax.text(
                i, r["mean"] + 0.02, f"{int(r['sum'])}/{int(r['count'])}", ha="center", fontsize=7
            )
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(_wrap(f"{m.label} (share of units)"))
        _shade_refs(ax, order, spec)
        _grid(ax, axis="y")
    else:
        w = min(7.2, 0.32 * len(order) + 1.5) if pair else max(3.0, 0.8 * len(order) + 1.2)
        fig, ax = plt.subplots(figsize=(max(3.0, w), 3.0))
        sns.boxplot(data=d, x=x, y="value", order=order, color="white", showfliers=False,
                    width=0.55, linecolor="0.3", linewidth=0.9, ax=ax)  # fmt: skip
        _dots(ax, d, x, order, pal, by_dataset=pair)
        if m.log:
            ax.set_yscale("log")
        _grid(ax, axis="y")
        _threshold(ax, m)
        bad = failures(d, m)
        if not bad.empty:  # name the worst units, so a failure leads straight to its folder
            worst = bad.sort_values("value", ascending=m.better == "higher")
            pos = {k: i for i, k in enumerate(order)}
            for _, r in worst.groupby(x).head(4).iterrows():
                ax.annotate(str(int(r.unit_id)), (pos[r[x]] + 0.28, r.value), fontsize=5.5,
                            color="0.25", va="center")  # fmt: skip
        ax.set_ylabel(_wrap(m.label))
        if not pair:
            _shade_refs(ax, order, spec)
    ax.set_xlabel("")
    if pair or max(len(str(o)) for o in order) > 10:
        ax.tick_params(axis="x", rotation=40)
        for t in ax.get_xticklabels():
            t.set_ha("right")
    return _save(fig, out, stem, d)


def _shade_refs(ax, order, spec: ReportSpec):
    refs = {spec.tools.get(s, spec.timing.get(s)) for s in spec.references}
    for i, t in enumerate(order):
        if t in refs:
            ax.axvspan(i - 0.5, i + 0.5, color="0.93", zorder=-1, lw=0)


def fig_difficulty(df, m: Metric, spec, pal, out: Path, stem: str) -> str | None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    key, xlabel = spec.difficulty  # type: ignore[misc]
    d = metric_long(df, m, spec)
    if d.empty or key not in df:
        return None
    d = d.merge(df[["unit_id", key]], on="unit_id").rename(columns={key: "difficulty"})
    if m.log:
        d = d[d.value > 0]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    pair = (d.tool == "").all()
    hue_order = (
        sorted(d.dataset.unique()) if pair else [t for t in spec.tools.values() if t in set(d.tool)]
    )
    sns.scatterplot(data=d, x="difficulty", y="value", hue="dataset" if pair else "tool",
                    hue_order=hue_order,
                    palette=pal if pair else "dark", style=None if pair else "tool",
                    s=16, alpha=0.85, linewidth=0, ax=ax)  # fmt: skip
    if m.log:
        ax.set_yscale("log")
    _threshold(ax, m)
    ax.set(xlabel=xlabel, ylabel=_wrap(m.label))
    if pair:
        _dataset_legend(ax, d.dataset.nunique())
    else:
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
    return _save(fig, out, stem, d)


def fig_tradeoff(df, ykey: str, xkey: str, spec: ReportSpec, out: Path, stem: str) -> str | None:
    """Each tool's median y against its median x (interquartile bars), units faint behind."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    by_key = {m.key: m for m in spec.metrics}
    ym = by_key.get(ykey, Metric(ykey, ykey))
    xm = by_key.get(xkey, Metric(xkey, xkey))
    d = metric_long(df, ym, spec).merge(
        metric_long(df, xm, spec)[["unit_id", "tool", "value"]].rename(columns={"value": "x"}),
        on=["unit_id", "tool"],
    )
    if d.empty or d.tool.nunique() < 2:
        return None
    order = [t for t in spec.tools.values() if t in set(d.tool)]
    pal = dict(zip(order, sns.color_palette("dark", len(order)), strict=False))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for t in order:
        g = d[d.tool == t]
        ax.scatter(g.x, g.value, s=6, color=pal[t], alpha=0.18, lw=0)
        qx, qy = g.x.quantile([0.25, 0.5, 0.75]), g.value.quantile([0.25, 0.5, 0.75])
        ax.errorbar(qx[0.5], qy[0.5], xerr=[[qx[0.5] - qx[0.25]], [qx[0.75] - qx[0.5]]],
                    yerr=[[qy[0.5] - qy[0.25]], [qy[0.75] - qy[0.5]]], fmt="o", ms=6,
                    color=pal[t], capsize=2, lw=1, label=t)  # fmt: skip
    ax.set(xlabel=_wrap(xm.label, 44), ylabel=_wrap(ym.label))
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
    return _save(fig, out, stem, d)


def fig_timing(tim: pd.DataFrame, spec: ReportSpec, out: Path, stem: str) -> str | None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    t = tim[tim.side.isin(spec.timing)].copy()
    if t.empty:
        return None
    t["tool"] = t.side.map(spec.timing)
    order = [v for k, v in spec.timing.items() if k in set(t.side)]
    archs = sorted(t.arch.unique(), key=lambda a: ("CPU" not in a, a))
    fig, ax = plt.subplots(figsize=(max(3.2, 0.9 * len(order) + 1.6), 3.0))
    sns.boxplot(data=t, x="tool", y="seconds", hue="arch", hue_order=archs, order=order,
                showfliers=False, width=0.7, linewidth=0.8, fill=False, legend=False,
                palette="dark", ax=ax)  # fmt: skip
    sns.stripplot(data=t, x="tool", y="seconds", hue="arch", hue_order=archs, order=order,
                  dodge=True, size=2.6, alpha=0.7, jitter=0.15, palette="dark", ax=ax)  # fmt: skip
    ax.set_yscale("log")
    ax.set(xlabel="", ylabel="wall time per unit (s)")
    _shade_refs(ax, order, spec)
    ax.legend(title="architecture", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
    if max(len(o) for o in order) > 10:
        ax.tick_params(axis="x", rotation=30)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
    return _save(fig, out, stem, t.drop(columns=["host.cpu_model", "host.gpu"]))


def fig_speedup(sp: pd.DataFrame, out: Path, stem: str) -> str | None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    if sp.empty:
        return None
    est = sp["estimated"].fillna(False).astype(bool) if "estimated" in sp else False
    sp = sp.assign(
        row=sp.pair + "\n" + sp.ffs_arch + " vs " + sp.ref_arch + np.where(est, " (est.)", "")
    )
    pairs = list(dict.fromkeys(sp.pair))  # the spec's order: its first pair is the headline
    sp = sp.assign(_k=sp.pair.map(pairs.index))
    rows = list(dict.fromkeys(sp.sort_values(["_k", "ffs_arch"], kind="stable").row))
    fig, ax = plt.subplots(figsize=(5.2, 0.55 * len(rows) + 0.9))
    sns.stripplot(data=sp, y="row", x="speedup", order=rows, color="0.6", size=2.5,
                  alpha=0.6, jitter=0.18, ax=ax)  # fmt: skip
    sns.pointplot(data=sp, y="row", x="speedup", order=rows, estimator=np.median,
                  errorbar=("ci", 95), linestyle="none", color="k", markersize=4,
                  err_kws={"linewidth": 1.2}, ax=ax)  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.axvline(1, ls="--", lw=0.8, c="0.45", zorder=0)
    for i, r in enumerate(rows):
        med = sp.loc[sp.row == r, "speedup"].median()
        ax.annotate(f"{med:.1f}×", (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", fontsize=7, va="center")  # fmt: skip
    ax.set(xlabel="speed-up (reference time / ffs time, per unit)", ylabel="")
    ax.tick_params(axis="y", labelsize=6.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    return _save(fig, out, stem, sp.drop(columns=["row", "_k"]))


def headline_pairs(sp_all: pd.DataFrame) -> pd.Series:
    """Rows of each check's headline comparison: the pair whose reference takes longest
    (median seconds). A speed-up only matters where the time is; group's plain t-test
    (1 s) had headlined over its -clustsim (850 s), reading 0.7x for a 10x win."""
    longest = sp_all.groupby(["check", "pair"]).ref_s.median().reset_index()
    longest = longest.loc[longest.groupby("check").ref_s.idxmax(), ["check", "pair"]]
    key = sp_all.check + "\0" + sp_all.pair
    return key.isin(set(longest.check + "\0" + longest.pair))


def fig_overview(sp_all: pd.DataFrame, out: Path, stem: str) -> str | None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    if sp_all.empty:
        return None
    first = headline_pairs(sp_all)
    est = sp_all.get("estimated", pd.Series(False, index=sp_all.index)).fillna(False).astype(bool)

    def med_of(sel):
        return sp_all[first & sel].groupby(["check", "ffs_arch"]).speedup.median().unstack()

    meas, guess = med_of(~est), med_of(est)
    # a cell with no measured reference on that machine shows the calibrated estimate, "~"
    med = meas.combine_first(guess) if len(guess) else meas
    is_est = med.isna() if not len(guess) else meas.reindex_like(med).isna() & med.notna()
    labels = med.map(lambda v: f"{v:.1f}×" if v == v else "")
    labels = labels.where(~is_est, "~" + labels)
    fig, ax = plt.subplots(figsize=(1.3 * med.shape[1] + 2.2, 0.45 * med.shape[0] + 1.0))
    sns.heatmap(np.log2(med), annot=labels,
                fmt="", cmap="RdBu", center=0, vmin=-4, vmax=4, cbar=False,
                linewidths=0.6, linecolor="white", ax=ax)  # fmt: skip
    ax.set(xlabel="ffs runs on", ylabel="")
    ax.tick_params(axis="x", rotation=0)
    return _save(fig, out, stem, med.reset_index())


def fig_overview_dashboard(
    sections: list[dict], sp_all: pd.DataFrame, out: Path, stem: str
) -> str | None:
    """Two-panel master synthesis: unclipped speed-up across architectures + accuracy & freshness."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not sections:
        return None

    # Headline speed-up stats per (check, ffs_arch, estimated) on each check's longest pair
    sp_stats = pd.DataFrame()
    if not sp_all.empty:
        first = headline_pairs(sp_all)
        est = (
            sp_all.get("estimated", pd.Series(False, index=sp_all.index)).fillna(False).astype(bool)
        )
        sub = sp_all[first].assign(est=est[first])
        # Prefer measured over estimated for the same (check, ffs_arch)
        sp_stats = (
            sub.groupby(["check", "ffs_arch", "est"], as_index=False)
            .agg(
                q25=("speedup", lambda s: s.quantile(0.25)),
                med=("speedup", "median"),
                q75=("speedup", lambda s: s.quantile(0.75)),
                n=("speedup", "count"),
            )
            .sort_values(["check", "ffs_arch", "est"])
            .drop_duplicates(["check", "ffs_arch"], keep="first")
        )

    best_sp = sp_stats.groupby("check").med.max().to_dict() if not sp_stats.empty else {}
    ordered = sorted(sections, key=lambda s: best_sp.get(s["name"], -1.0), reverse=True)
    names = [s["name"] for s in ordered]
    n_rows = len(names)

    fig, (ax_sp, ax_acc) = plt.subplots(
        1,
        2,
        figsize=(9.6, max(3.6, 0.50 * n_rows + 1.25)),
        gridspec_kw={"width_ratios": [1.85, 1.25], "wspace": 0.06},
    )

    ys = np.arange(n_rows)[::-1]
    row_y = {name: float(y) for name, y in zip(names, ys, strict=False)}

    # Left panel: horizontal speed-ups (log scale, unclipped)
    all_vals = []
    if not sp_stats.empty:
        archs = sorted(
            sp_stats.ffs_arch.unique(),
            key=lambda a: ("CUDA" not in a, "MPS" not in a, a),
        )
        n_a = max(len(archs), 1)
        offsets = np.linspace(-0.22, 0.22, n_a) if n_a > 1 else np.array([0.0])
        arch_off = dict(zip(archs, offsets, strict=False))
        for _, r in sp_stats.iterrows():
            if r.check not in row_y:
                continue
            y = row_y[r.check] + arch_off[r.ffs_arch]
            col, mk = _arch_style(r.ffs_arch)
            ax_sp.plot([r.q25, r.q75], [y, y], color=col, lw=1.4, alpha=0.8, zorder=3)
            ax_sp.scatter(
                [r.med],
                [y],
                marker=mk,
                s=34,
                facecolors="white" if r.est else col,
                edgecolors=col,
                linewidths=1.2,
                zorder=4,
            )
            all_vals.extend([r.q25, r.q75])
        for name in names:
            sub_c = sp_stats[sp_stats.check == name]
            if not sub_c.empty:
                top_r = sub_c.loc[sub_c.med.idxmax()]
                prefix = "~" if top_r.est else ""
                ax_sp.annotate(
                    f"{prefix}{top_r.med:.1f}×",
                    (max(top_r.q75, top_r.med), row_y[name]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    fontsize=6.5,
                    color="0.2",
                    va="center",
                    fontweight="bold",
                )
    else:
        archs = []

    lo_x = min([0.35, *(v * 0.75 for v in all_vals)]) if all_vals else 0.35
    hi_x = max([8.0, *(v * 1.85 for v in all_vals)]) if all_vals else 8.0
    ax_sp.set_xscale("log")
    ax_sp.set_xlim(lo_x, hi_x)
    ax_sp.axvspan(lo_x, 1.0, color="#fdecea", alpha=0.55, zorder=0)
    ax_sp.axvline(1.0, ls="--", lw=1.0, c="0.35", zorder=2)
    ticks = [
        t for t in (0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500) if lo_x * 0.9 <= t <= hi_x * 1.05
    ]
    if ticks:
        ax_sp.set_xticks(ticks)
        ax_sp.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_sp.xaxis.set_minor_formatter(plt.NullFormatter())
    _grid(ax_sp, axis="x")

    for i in range(n_rows):
        if i % 2 == 1:
            ax_sp.axhspan(ys[i] - 0.45, ys[i] + 0.45, color="0.96", zorder=-1)
            ax_acc.axhspan(ys[i] - 0.45, ys[i] + 0.45, color="0.96", zorder=-1)

    ax_sp.set_yticks(ys)
    ax_sp.set_yticklabels(
        [f"{s['name']}  ({s['row']['units']}u · {s['row']['datasets']}d)" for s in ordered],
        fontsize=7.5,
    )
    ax_sp.set_ylim(-0.6, n_rows - 0.4)
    ax_sp.set_xlabel("speed-up (reference time / ffs time, log scale)")
    ax_sp.set_title("Speed-up across architectures (median & IQR)", fontsize=9, pad=8)

    if archs:
        handles = [
            Line2D(
                [],
                [],
                ls="",
                marker=_arch_style(a)[1],
                ms=5,
                color=_arch_style(a)[0],
                label=_arch_display(a),
            )
            for a in archs
        ]
        if not sp_stats.empty and sp_stats.est.any():
            handles.append(
                Line2D(
                    [], [], ls="", marker="o", ms=5, mfc="white", color="0.35", label="calibrated ~"
                )
            )
        ax_sp.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.09),
            ncol=min(len(handles), 3),
            fontsize=6.5,
            handletextpad=0.25,
            columnspacing=0.9,
        )

    # Right panel: headline accuracy summary + code freshness bar
    ax_acc.set_xlim(0, 1)
    ax_acc.set_ylim(-0.6, n_rows - 0.4)
    ax_acc.set_yticks([])
    ax_acc.set_xticks([])
    for sp_name in ("left", "bottom"):
        ax_acc.spines[sp_name].set_visible(False)
    ax_acc.set_title("Headline accuracy & code freshness", fontsize=9, pad=8)

    csv_rows = []
    for s in ordered:
        y = row_y[s["name"]]
        hs = s.get("headline", {})
        txt = hs.get("text", "—")
        fresh_pct = float(s.get("fresh_pct", 0.0))
        ax_acc.text(0.02, y + 0.10, txt, fontsize=6.8, va="center", ha="left", color="0.15")
        if hs.get("sub"):
            ax_acc.text(
                0.02, y - 0.18, hs["sub"], fontsize=5.8, va="center", ha="left", color="0.45"
            )
        # Freshness bar at right [0.74 .. 0.92]
        bar_x0, bar_w = 0.74, 0.16
        fcol = "#2a9d8f" if fresh_pct >= 99.5 else ("#d9822b" if fresh_pct >= 50.0 else "#c44536")
        ax_acc.barh(y, bar_w, left=bar_x0, height=0.26, color="0.88", zorder=1)
        ax_acc.barh(y, bar_w * (fresh_pct / 100.0), left=bar_x0, height=0.26, color=fcol, zorder=2)
        ax_acc.text(
            bar_x0 + bar_w + 0.015,
            y,
            f"{fresh_pct:.0f}%",
            fontsize=6.5,
            va="center",
            ha="left",
            color=fcol,
            fontweight="bold",
        )
        csv_rows.append(
            {
                "check": s["name"],
                "units": s["row"]["units"],
                "datasets": s["row"]["datasets"],
                "fresh_pct": round(fresh_pct, 1),
                "headline": txt,
                "best_speedup": best_sp.get(s["name"]),
            }
        )

    if not sp_stats.empty:
        sp_out = sp_stats.merge(pd.DataFrame(csv_rows), on="check", how="right")
    else:
        sp_out = pd.DataFrame(csv_rows)
    return _save(fig, out, stem, sp_out)


def fig_dataset_landscape(
    root: Path, all_datasets: set[str], unit_counts: dict[str, int], out: Path, stem: str
) -> str | None:
    """Acquisition diversity across benchmarked datasets: TR vs voxel size + structural cohorts."""
    import matplotlib.pyplot as plt
    import yaml
    from matplotlib.lines import Line2D

    mdir = Path(root) / "manifests"
    if not mdir.is_dir() or not all_datasets:
        return None

    rows = []
    for ds in sorted(all_datasets):
        mp = mdir / f"{ds}.yaml"
        if not mp.is_file():
            continue
        m = yaml.safe_load(mp.read_text()) or {}
        acqs = m.get("acquisitions") or []
        trs = [float(a["tr_s"]) for a in acqs if a.get("tr_s")]
        voxs = [float(min(a["voxel_mm"])) for a in acqs if a.get("voxel_mm")]
        fields = [float(a["field_T"]) for a in acqs if a.get("field_T")]
        if not fields and "10.5 Tesla" in str(m.get("name", "")):
            fields = [10.5]
        offers = set(m.get("offers") or [])
        if "vaso" in offers:
            mod = "VASO"
        elif "multi_echo" in offers:
            mod = "Multi-echo"
        elif "epi_3d" in offers or (voxs and min(voxs) <= 1.1):
            mod = "Sub-mm / 3D EPI"
        elif not trs:
            mod = "Structural T1w"
        else:
            mod = "2D EPI"
        b_val = float(np.median(fields)) if fields else np.nan
        if b_val != b_val:
            b_bin = "unspecified"
        elif b_val >= 8.5:
            b_bin = "9.4–10.5 T"
        elif b_val >= 6.0:
            b_bin = "7 T"
        else:
            b_bin = "3 T"
        rows.append(
            {
                "dataset": ds,
                "units": unit_counts.get(ds, 1),
                "tr_s": float(np.median(trs)) if trs else np.nan,
                "vox_min_mm": float(np.min(voxs)) if voxs else np.nan,
                "field_T": b_val,
                "field_bin": b_bin,
                "modality": mod,
            }
        )
    if not rows:
        return None

    df_ds = pd.DataFrame(rows)
    func = df_ds.dropna(subset=["tr_s", "vox_min_mm"]).copy()
    anat = df_ds[df_ds["tr_s"].isna() | df_ds["vox_min_mm"].isna()].copy()
    if func.empty and anat.empty:
        return None

    b_pal = {"3 T": "#2b6cb0", "7 T": "#d95f02", "9.4–10.5 T": "#9b2226", "unspecified": "#6c757d"}
    m_mk = {
        "2D EPI": "o",
        "Multi-echo": "s",
        "VASO": "D",
        "Sub-mm / 3D EPI": "^",
        "Structural T1w": "P",
    }

    if not anat.empty:
        fig, (ax, ax_a) = plt.subplots(
            1, 2, figsize=(8.8, 3.8), gridspec_kw={"width_ratios": [2.8, 1.0], "wspace": 0.34}
        )
    else:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        ax_a = None

    if not func.empty:
        for _, r in func.iterrows():
            sz = 26.0 + 4.5 * np.sqrt(max(r.units, 1))
            ax.scatter(
                [r.vox_min_mm],
                [r.tr_s],
                s=sz,
                c=b_pal.get(r.field_bin, "#6c757d"),
                marker=m_mk.get(r.modality, "o"),
                alpha=0.86,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
        ax.set_yscale("log")
        _grid(ax)
        ax.set(xlabel="minimum voxel size (mm)", ylabel="TR (s, log scale)")
        ax.set_title(f"Functional datasets (n = {len(func)})", fontsize=9, pad=6)

        callouts = {
            "MassedEvents9pt4T": (5, 3),
            "ds004645": (5, -4),
            "ds003357": (5, 3),
            "ds002295": (5, 3),
            "ds003427": (5, 4),
            "ds006206": (5, 4),
            "ds004539": (5, -6),
            "ds003540": (5, 6),
            "ds001555": (5, -8),
            "ds000224": (-6, 5),
        }
        anns = []
        for _, r in func.iterrows():
            if r.dataset in callouts:
                dx, dy = callouts[r.dataset]
                anns.append(
                    ax.annotate(
                        r.dataset,
                        (r.vox_min_mm, r.tr_s),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=6,
                        color="0.2",
                        ha="right" if dx < 0 else "left",
                    )
                )
        _repel_annotations(fig, ax, anns)

        b_handles = [
            Line2D([], [], ls="", marker="o", ms=5, color=c, label=k)
            for k, c in b_pal.items()
            if k in set(func.field_bin)
        ]
        m_handles = [
            Line2D([], [], ls="", marker=mk, ms=5, color="0.3", label=k)
            for k, mk in m_mk.items()
            if k in set(func.modality)
        ]
        leg1 = ax.legend(
            handles=b_handles,
            title="field",
            loc="lower right",
            bbox_to_anchor=(0.74, 0.02),
            fontsize=6,
            title_fontsize=6.5,
        )
        ax.add_artist(leg1)
        ax.legend(
            handles=m_handles,
            title="acquisition",
            loc="lower right",
            bbox_to_anchor=(0.99, 0.02),
            fontsize=6,
            title_fontsize=6.5,
        )

    if ax_a is not None and not anat.empty:
        anat = anat.sort_values("units", ascending=True)
        ys = np.arange(len(anat))
        ax_a.barh(ys, anat.units, color="#457b9d", height=0.55, zorder=2)
        for y, (_, r) in zip(ys, anat.iterrows(), strict=False):
            ax_a.text(r.units + 1.5, y, str(int(r.units)), va="center", fontsize=6.5, color="0.2")
        ax_a.set_yticks(ys)
        ax_a.set_yticklabels(anat.dataset, fontsize=7)
        ax_a.set_xlim(0, anat.units.max() * 1.25)
        _grid(ax_a, axis="x")
        ax_a.set_xlabel("benchmarked units")
        ax_a.set_title("Anatomical cohorts", fontsize=9, pad=6)

    return _save(fig, out, stem, df_ds)


def fig_paired(
    df: pd.DataFrame, spec: ReportSpec, pal: dict[str, tuple], out: Path, stem: str
) -> dict | None:
    """Paired unit-by-unit scatter: ffs tool(s) against the primary reference tool."""
    import matplotlib.pyplot as plt

    refs = [s for s in spec.references if s in spec.tools]
    ffs_tools = [s for s in spec.tools if s not in spec.references]
    if not refs or not ffs_tools:
        return None
    m = next((mm for mm in spec.metrics if "{tool}" in mm.key and mm.kind != "rate"), None)
    if m is None:
        return None

    ref_s = refs[-1] if "ref_repeat" in refs else refs[0]
    ref_col = m.key.format(tool=ref_s)
    if ref_col not in df:
        return None

    pairs = []
    for fk in ffs_tools:
        fc = m.key.format(tool=fk)
        if fc in df:
            sub = df[["unit_id", "dataset", "stale", ref_col, fc]].dropna(subset=[ref_col, fc])
            if len(sub) >= 3:
                pairs.append((fk, spec.tools[fk], fc, sub))
    if not pairs:
        return None

    pairs = pairs[:3]  # keep figure compact when a check tests many variants
    ncols = len(pairs)
    fig, axes = plt.subplots(1, ncols, figsize=(3.3 * ncols + 0.5, 3.2), squeeze=False)
    axes_1d = axes[0]
    all_rows = []

    for ax, (_fk, fname, fc, sub) in zip(axes_1d, pairs, strict=False):
        xv = sub[ref_col].to_numpy(float)
        yv = sub[fc].to_numpy(float)
        if m.log:
            keep = (xv > 0) & (yv > 0)
            sub, xv, yv = sub[keep], xv[keep], yv[keep]
        if len(sub) == 0:
            continue
        stale = sub["stale"].fillna(False).to_numpy(bool)
        cols = [pal.get(ds, "#3b6ea8") for ds in sub.dataset]
        ax.scatter(
            xv[~stale],
            yv[~stale],
            s=14,
            c=[c for c, st in zip(cols, stale, strict=False) if not st],
            alpha=0.8,
            lw=0,
            zorder=3,
        )
        if stale.any():
            ax.scatter(
                xv[stale],
                yv[stale],
                s=14,
                facecolors="none",
                edgecolors=[c for c, st in zip(cols, stale, strict=False) if st],
                lw=0.8,
                zorder=3,
            )
        lo = float(min(xv.min(), yv.min()))
        hi = float(max(xv.max(), yv.max()))
        pad = 0.04 * (hi - lo) if hi > lo else 0.05
        lo_p, hi_p = (lo * 0.85, hi * 1.15) if m.log else (lo - pad, hi + pad)
        ax.plot([lo_p, hi_p], [lo_p, hi_p], ls="--", lw=0.9, c="0.4", zorder=1)
        ax.set_xlim(lo_p, hi_p)
        ax.set_ylim(lo_p, hi_p)
        if m.log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        _grid(ax)

        diff = yv - xv
        med_d = float(np.median(diff))
        if m.better == "higher":
            win = float((yv >= xv).mean() * 100)
            win_lbl = f"ffs ≥ ref: {win:.0f}%"
        elif m.better == "lower":
            win = float((yv <= xv).mean() * 100)
            win_lbl = f"ffs ≤ ref: {win:.0f}%"
        else:
            win_lbl = f"r = {np.corrcoef(xv, yv)[0, 1]:.2f}" if len(xv) > 2 else ""
        ax.text(
            0.04,
            0.96,
            f"n = {len(sub)}\nmed Δ = {med_d:+.3g}\n{win_lbl}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.5,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.85", "alpha": 0.9},
            zorder=4,
        )
        ax.set(xlabel=spec.tools[ref_s], ylabel=fname, title=_wrap(m.label, 34))
        ax.title.set_fontsize(8)
        all_rows.append(
            sub.rename(columns={ref_col: "ref_value", fc: "ffs_value"}).assign(ffs_tool=fname)
        )

    if not all_rows:
        plt.close(fig)
        return None
    _save(fig, out, stem, pd.concat(all_rows, ignore_index=True))
    return {
        "stem": stem,
        "alt": f"{m.label} paired",
        "caption": f"<b>Paired comparison: {_wrap(m.label, 60)}.</b> Each dot is one unit "
                   f"({spec.tools[ref_s]} on x, ffs on y; dashed diagonal is parity). "
                   f"Hollow dots predate a code change.",
    }  # fmt: skip


def fig_pareto(
    df: pd.DataFrame, tim: pd.DataFrame, spec: ReportSpec, out: Path, stem: str
) -> dict | None:
    """Speed vs accuracy frontier (median + IQR) across tools and architectures."""
    import matplotlib.pyplot as plt

    pairs = _tool_timing_pairs(spec)
    m = next((mm for mm in spec.metrics if "{tool}" in mm.key and mm.kind != "rate"), None)
    if m is None or len(pairs) < 2 or tim.empty:
        return None

    rows = []
    has_epyc = tim["arch"].str.contains("EPYC", na=False).any()
    for tkey, tside in pairs:
        col = m.key.format(tool=tkey)
        if col not in df:
            continue
        tsub = tim[tim.side == tside]
        if tsub.empty:
            continue
        # Accuracy comes from the full cohort/set for that tool so partial hardware subsets
        # (e.g. 4 Mac units vs 48 full units) do not distort the y-position.
        y_all = df[col].dropna()
        if y_all.empty:
            continue
        yq25, ymed, yq75 = (
            float(y_all.quantile(0.25)),
            float(y_all.median()),
            float(y_all.quantile(0.75)),
        )
        max_n = int(tsub.groupby("arch").seconds.count().max())
        for arch, g in tsub.groupby("arch"):
            if has_epyc and "CPU" in arch and "EPYC" not in arch:
                continue
            if len(g) < max(2, int(0.15 * max_n)) and max_n >= 10:
                continue
            rows.append(
                {
                    "tool": spec.tools[tkey],
                    "tkey": tkey,
                    "arch": arch,
                    "is_ref": tkey in spec.references or tside in spec.references,
                    "n": len(g),
                    "t_q25": g.seconds.quantile(0.25),
                    "t_med": g.seconds.median(),
                    "t_q75": g.seconds.quantile(0.75),
                    "y_q25": yq25,
                    "y_med": ymed,
                    "y_q75": yq75,
                }
            )
    if len(rows) < 2:
        return None

    pts = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    anns = []
    for i, (_, r) in enumerate(pts.iterrows()):
        col, mk = _arch_style(r.arch)
        ax.plot([r.t_q25, r.t_q75], [r.y_med, r.y_med], color=col, lw=1.1, alpha=0.65, zorder=2)
        ax.plot([r.t_med, r.t_med], [r.y_q25, r.y_q75], color=col, lw=1.1, alpha=0.65, zorder=2)
        ax.scatter(
            [r.t_med],
            [r.y_med],
            marker=mk,
            s=46,
            facecolors="white" if r.is_ref else col,
            edgecolors=col,
            linewidths=1.4,
            zorder=4,
        )
        short_arch = "CUDA" if "CUDA" in r.arch else ("MPS" if "MPS" in r.arch else "CPU")
        dy = 5 if i % 2 == 0 else -9
        anns.append(
            ax.annotate(
                f"{r.tool} ({short_arch})",
                (r.t_med, r.y_med),
                xytext=(5, dy),
                textcoords="offset points",
                fontsize=6.2,
                color="0.2",
            )
        )

    ax.set_xscale("log")
    if m.log:
        ax.set_yscale("log")
    _grid(ax)
    _threshold(ax, m)
    ax.set(xlabel="wall time per unit (s, log scale)", ylabel=_wrap(m.label, 38))
    arrow_hint = "top-left is better" if m.better == "higher" else "bottom-left is better"
    ax.set_title(f"Speed–accuracy frontier ({arrow_hint})", fontsize=8.5, pad=6)
    ax.set_xlim(float(pts.t_q25.min()) * 0.7, float(pts.t_q75.max()) * 2.2)
    _repel_annotations(fig, ax, anns)
    _save(fig, out, stem, pts)
    return {
        "stem": stem,
        "alt": "speed-accuracy frontier",
        "caption": f"<b>Speed–accuracy frontier.</b> Median wall time (log s) vs {_wrap(m.label, 50)}, "
                   f"with interquartile bars per tool and architecture. Hollow markers are reference tools; "
                   f"filled markers are ffs.",
    }  # fmt: skip


def fig_warp_mni_cohort(
    root: Path, tim: pd.DataFrame, spec: ReportSpec, out: Path, stem: str
) -> dict | None:
    """Mindboggle101 cohort pairwise DKT31 Dice & HD95 vs wall time and volume consistency."""
    import json

    import matplotlib.pyplot as plt

    cohs = sorted((Path(root) / "units/warp_mni/Mindboggle101").glob("cohort_*.json"))
    if not cohs:
        return None
    coh = json.loads(cohs[-1].read_text())
    scores = coh.get("scores") or {}
    if not scores:
        return None

    # Map cohort tool keys -> timing side
    tside_map = {
        "sswarper": "ref",
        "ants": "ref_ants",
        "fireants": "ref_fireants",
        "qwarp": "ffs_qwarp",
        "optiwarp_hs": "ffs_optiwarp_hs",
        "formwarp": "ffs_formwarp",
    }
    rows = []
    for tool, sc in scores.items():
        tside = tside_map.get(tool)
        tsub = tim[tim.side == tside] if tside else pd.DataFrame()
        if tsub.empty:
            continue
        for arch, g in tsub.groupby("arch"):
            # Only show representative CPU (EPYC) or CUDA timings to avoid clutter
            if "Xeon" in arch and "CPU" in arch:
                continue
            rows.append(
                {
                    "tool": spec.tools.get(tool, tool),
                    "tool_key": tool,
                    "arch": arch,
                    "is_ref": tool in ("sswarper", "ants", "fireants"),
                    "n_subjects": sc.get("n_subjects"),
                    "pair_dice_med": sc["pair_dice_median"],
                    "pair_dice_p05": sc["pair_dice_p05"],
                    "pair_hd95_med": sc.get("pair_hd95_median"),
                    "pair_hd95_p95": sc.get("pair_hd95_p95"),
                    "pair_msd_med": sc.get("pair_msd_median"),
                    "label_vol_cv_med": sc["label_vol_cv_median"],
                    "t_med": float(g.seconds.median()),
                }
            )
    if not rows:
        return None

    df_c = pd.DataFrame(rows)
    has_hd95 = bool(df_c["pair_hd95_med"].notna().any())
    if has_hd95:
        fig, (ax_l, ax_m, ax_r) = plt.subplots(
            1, 3, figsize=(11.4, 3.5), gridspec_kw={"wspace": 0.30}
        )
    else:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(8.2, 3.4), gridspec_kw={"wspace": 0.30})
        ax_m = None

    anns_l = []
    for i, (_, r) in enumerate(df_c.iterrows()):
        col, mk = _arch_style(r.arch)
        ax_l.plot(
            [r.t_med, r.t_med],
            [r.pair_dice_p05, r.pair_dice_med],
            color=col,
            lw=1.2,
            alpha=0.65,
            zorder=2,
        )
        ax_l.scatter(
            [r.t_med],
            [r.pair_dice_med],
            marker=mk,
            s=50,
            facecolors="white" if r.is_ref else col,
            edgecolors=col,
            linewidths=1.4,
            zorder=4,
        )
        short_a = "CUDA" if "CUDA" in r.arch else "CPU"
        anns_l.append(
            ax_l.annotate(
                f"{r.tool} ({short_a})",
                (r.t_med, r.pair_dice_med),
                xytext=(5, 4 if i % 2 == 0 else -8),
                textcoords="offset points",
                fontsize=6,
                color="0.2",
            )
        )
    ax_l.set_xscale("log")
    _grid(ax_l)
    ax_l.set(
        xlabel="median wall time per subject (s, incl. affine)",
        ylabel="Mindboggle101 pairwise DKT31 Dice",
        title="Cohort label agreement vs wall time (med & p05)",
    )
    ax_l.title.set_fontsize(8.5)
    ax_l.set_xlim(float(df_c.t_med.min()) * 0.7, float(df_c.t_med.max()) * 2.3)
    ax_l.set_ylim(float(df_c.pair_dice_p05.min()) - 0.008, float(df_c.pair_dice_med.max()) + 0.014)
    _repel_annotations(fig, ax_l, anns_l)

    if ax_m is not None:
        anns_m = []
        hd_rows = df_c[df_c["pair_hd95_med"].notna()]
        for i, (_, r) in enumerate(hd_rows.iterrows()):
            col, mk = _arch_style(r.arch)
            h_med = float(r.pair_hd95_med)
            h_p95 = float(r.pair_hd95_p95) if pd.notna(r.pair_hd95_p95) else np.nan
            if np.isfinite(h_p95):
                ax_m.plot(
                    [r.t_med, r.t_med],
                    [h_med, h_p95],
                    color=col,
                    lw=1.2,
                    alpha=0.65,
                    zorder=2,
                )
            ax_m.scatter(
                [r.t_med],
                [h_med],
                marker=mk,
                s=50,
                facecolors="white" if r.is_ref else col,
                edgecolors=col,
                linewidths=1.4,
                zorder=4,
            )
            short_a = "CUDA" if "CUDA" in r.arch else "CPU"
            anns_m.append(
                ax_m.annotate(
                    f"{r.tool} ({short_a})",
                    (r.t_med, h_med),
                    xytext=(5, 4 if i % 2 == 0 else -8),
                    textcoords="offset points",
                    fontsize=6,
                    color="0.2",
                )
            )
        ax_m.set_xscale("log")
        _grid(ax_m)
        ax_m.set(
            xlabel="median wall time per subject (s, incl. affine)",
            ylabel="Mindboggle101 pairwise DKT31 HD95 (mm)",
            title="Cohort boundary error vs wall time (med & p95, lower = better)",
        )
        ax_m.title.set_fontsize(8.5)
        ax_m.set_xlim(float(df_c.t_med.min()) * 0.7, float(df_c.t_med.max()) * 2.3)
        h_vals = (
            pd.concat([hd_rows["pair_hd95_med"], hd_rows["pair_hd95_p95"]]).dropna().astype(float)
        )
        if not h_vals.empty:
            h_lo, h_hi = float(h_vals.min()), float(h_vals.max())
            pad_h = max(0.15, 0.08 * (h_hi - h_lo))
            ax_m.set_ylim(max(0.0, h_lo - pad_h), h_hi + pad_h)
        _repel_annotations(fig, ax_m, anns_m)

    # Right panel: one point per engine (Dice vs Label-volume CV)
    uniq = df_c.drop_duplicates("tool_key")
    anns_r = []
    for i, (_, r) in enumerate(uniq.iterrows()):
        col = "#6c757d" if r.is_ref else "#1f5a9e"
        ax_r.scatter(
            [r.label_vol_cv_med],
            [r.pair_dice_med],
            marker="o",
            s=52,
            facecolors="white" if r.is_ref else col,
            edgecolors=col,
            linewidths=1.5,
            zorder=4,
        )
        anns_r.append(
            ax_r.annotate(
                r.tool,
                (r.label_vol_cv_med, r.pair_dice_med),
                xytext=(5, 3 if i % 2 == 0 else -6),
                textcoords="offset points",
                fontsize=6.5,
                color="0.2",
            )
        )
    _grid(ax_r)
    ax_r.set(
        xlabel="label volume CV across subjects (lower = steadier)",
        ylabel="pairwise DKT31 Dice (median)",
        title="Label overlap vs volume consistency",
    )
    ax_r.title.set_fontsize(8.5)
    x_span = float(uniq.label_vol_cv_med.max() - uniq.label_vol_cv_med.min()) or 0.02
    ax_r.set_xlim(
        float(uniq.label_vol_cv_med.min()) - 0.1 * x_span,
        float(uniq.label_vol_cv_med.max()) + 0.35 * x_span,
    )
    _repel_annotations(fig, ax_r, anns_r)

    _save(fig, out, stem, df_c)
    if has_hd95:
        return {
            "stem": stem,
            "alt": "Mindboggle101 cohort pairwise Dice and HD95",
            "caption": f"<b>Mindboggle101 cohort evaluation ({cohs[-1].name}).</b> Pairwise DKT31 Dice "
                       f"(left: median & 5th percentile) and boundary HD95 in mm (middle: median & "
                       f"95th percentile, lower = better) against wall time (incl. shared affine), "
                       f"and cross-subject label-volume CV (right). Hollow markers are reference "
                       f"tools (@SSwarper, ANTs SyN, FireANTs SyN).",
        }  # fmt: skip
    return {
        "stem": stem,
        "alt": "Mindboggle101 cohort pairwise Dice",
        "caption": f"<b>Mindboggle101 cohort evaluation ({cohs[-1].name}).</b> Pairwise DKT31 label Dice "
                   f"across all subjects (median marker, lower bar to 5th percentile) against wall time "
                   f"(left, incl. shared affine) and cross-subject label-volume CV (right). Hollow markers "
                   f"are reference tools (@SSwarper, ANTs SyN, FireANTs SyN).",
    }  # fmt: skip


def fig_scaling(
    root: Path, df: pd.DataFrame, tim: pd.DataFrame, spec: ReportSpec, out: Path, stem: str
) -> dict | None:
    """Wall time vs problem size (log-log) separating startup cost from throughput."""
    import json

    import matplotlib.pyplot as plt
    import yaml

    if tim.empty:
        return None
    size_col = None
    xlabel = ""
    work = df[["unit_id", "dataset", "unit_key"]].copy()
    if "intrinsic.mask_voxels" in df and "intrinsic.n_volumes" in df:
        work["_sz"] = df["intrinsic.mask_voxels"] * df["intrinsic.n_volumes"]
        size_col = "_sz"
        xlabel = "masked voxels × volumes"
    elif "reference.mask_voxels" in df:
        work["_sz"] = df["reference.mask_voxels"]
        size_col = "_sz"
        xlabel = "masked voxels"
    elif (Path(root) / "manifests").is_dir():
        acq_size: dict[tuple[str, str], float] = {}
        for ds in work.dataset.unique():
            mp = Path(root) / "manifests" / f"{ds}.yaml"
            if not mp.is_file():
                continue
            m = yaml.safe_load(mp.read_text()) or {}
            for a in m.get("acquisitions") or []:
                if a.get("matrix") and a.get("n_vols"):
                    acq_size[(ds, a["id"])] = float(np.prod(a["matrix"]) * a["n_vols"])
        if acq_size:
            szs = []
            for ds, uk in zip(work.dataset, work.unit_key, strict=False):
                try:
                    acq = json.loads(uk).get("acq", "")
                except Exception:
                    acq = ""
                szs.append(acq_size.get((ds, acq), np.nan))
            work["_sz"] = szs
            if work["_sz"].notna().sum() >= 15:
                size_col = "_sz"
                xlabel = "image voxels × volumes"

    if size_col is None:
        return None
    t = tim[tim.side.isin(spec.timing)].merge(work[["unit_id", "_sz"]], on="unit_id")
    t = t.dropna(subset=["_sz", "seconds"])
    t = t[(t["_sz"] > 0) & (t["seconds"] > 0)]
    if len(t) < 12 or t["_sz"].nunique() < 4:
        return None

    # Keep primary ref + primary ffs sides so the scaling lines stay readable
    keep_sides = [s for s in ("ref", "ffs") if s in set(t.side)]
    if len(keep_sides) < 2:
        keep_sides = list(dict.fromkeys(t.side))[:3]
    t = t[t.side.isin(keep_sides)].copy()

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for (side, arch), g in t.groupby(["side", "arch"]):
        if len(g) < 4:
            continue
        is_ref = side in spec.references
        col, mk = ("0.45", "x") if is_ref else _arch_style(arch)
        lbl = f"{spec.timing.get(side, side)} [{_arch_display(arch)}]"
        ax.scatter(
            g["_sz"],
            g["seconds"],
            s=11,
            color=col,
            marker=mk,
            alpha=0.55,
            lw=0.7 if is_ref else 0,
            label=lbl,
            zorder=3,
        )

    # Slope-1 reference lines
    x0, x1 = float(t["_sz"].min()), float(t["_sz"].max())
    y_med = float(t["seconds"].median())
    x_med = float(t["_sz"].median())
    for mult in (0.1, 1.0, 10.0):
        ax.plot(
            [x0, x1],
            [y_med * mult * (x0 / x_med), y_med * mult * (x1 / x_med)],
            ls=":",
            lw=0.7,
            c="0.75",
            zorder=0,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    _grid(ax)
    ax.set(xlabel=f"{xlabel} (log scale)", ylabel="wall time (s, log scale)")
    ax.set_title(
        "Wall time scaling with problem size (dotted: linear slope 1)", fontsize=8.5, pad=6
    )
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=6)
    _save(fig, out, stem, t[["unit_id", "dataset", "side", "arch", "_sz", "seconds"]])
    return {
        "stem": stem,
        "alt": "wall time scaling",
        "caption": "<b>Wall time vs problem size.</b> Dotted diagonals have slope 1 (linear scaling): "
                   "a flat left tail shows fixed start-up overhead, while vertical separation at the right "
                   "shows compute throughput.",
    }  # fmt: skip


# ---------------------------------------------------------------- captions and page


def _code_line(df: pd.DataFrame) -> tuple[str, bool]:
    shas = df["ffs.ffs_sha"].fillna("?").str[:8].value_counts()
    text = ", ".join(f"{s} ({n})" for s, n in shas.items())
    # Hosts score on site, so the judges can differ as well as the code they judge.
    sc = df["scorer.check_hash"].fillna("?").str[:8].value_counts()
    scored = ", ".join(f"{s} ({n})" for s, n in sc.items())
    n_uv = int(df["unverified"].fillna(False).astype(bool).sum()) if "unverified" in df else 0
    if n_uv:
        scored += f"; {n_uv} unit{'s' * (n_uv != 1)} on changed tool code not yet revalidated"
    return f"ffs code: {text}; scorer: {scored}", len(shas) > 1 or len(
        sc.drop("?", errors="ignore")
    ) > 1


def _who(df: pd.DataFrame) -> str:
    n, k = len(df), df.dataset.nunique()
    return f"{n} unit{'s' * (n != 1)} from {k} dataset{'s' * (k != 1)}"


def _arch_caption(t: pd.DataFrame) -> str:
    parts = []
    for a, g in t.groupby("arch"):
        th = pd.to_numeric(g.threads, errors="coerce").dropna()
        thr = f", {int(th.mode().iloc[0])} threads" if len(th) and "CPU" in a else ""
        hosts = "/".join(sorted(g.host.unique()))
        parts.append(f"{a}{thr} [{hosts}]")
    return "; ".join(parts)


def caption_metric(m: Metric, d: pd.DataFrame, df: pd.DataFrame, spec: ReportSpec) -> str:
    pair = (d.tool == "").all()
    s = [f"<b>{html.escape(m.label)}.</b>"]
    if m.note:
        s.append(html.escape(m.note))
    s.append(f"{_who(df)}; one dot per unit, coloured by dataset." if m.kind != "rate"
             else f"{_who(df)}; bars are the share of units, counts above.")  # fmt: skip
    if "stale" in d and d["stale"].fillna(False).any():
        s.append(
            f"Hollow dots are the {d.loc[d['stale'].fillna(False), 'unit_id'].nunique()} units "
            "whose latest run predates a change to the code under test."
        )
    if pair:
        s.append("Drawn per dataset (the metric already compares ffs with the reference).")
    elif spec.references:
        s.append("Shaded columns are reference tools.")
    if m.better != "none":
        s.append(f"{m.better.capitalize()} is better.")
    if m.line is not None:
        s.append(
            f"Dashed line: {m.line:g}{' (' + html.escape(m.line_label) + ')' if m.line_label else ''}."
        )
    bad = failures(d, m)
    if len(bad) and m.kind != "rate":
        s.append(
            f"{len(bad)} point{'s' * (len(bad) != 1)} past the line, worst labelled by unit id."
        )
    return " ".join(s)


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ffs benchmark</title><style>
:root{--fg:#1d1d1f;--mut:#666;--bg:#fff;--line:#e3e3e3;--warn:#a15c00;--card:#fafafa}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--fg:#e8e8e8;--mut:#a0a0a0;--bg:#16161a;--line:#33333a;--warn:#f0a040;--card:#1e1e24}
 :root:not([data-theme="light"]) img{background:#fff;border-radius:4px}}
body{font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:1.6em;margin:.2em 0}h2{display:inline;font-size:1.25em}h3{font-size:1.05em;margin:1.2em 0 .3em}
details{border-top:1px solid var(--line);padding:.6em 0}summary{cursor:pointer}
.mut{color:var(--mut)}.warn{color:var(--warn)}
figure{margin:.8em 0 1.4em;background:var(--card);padding:10px;border-radius:6px}
figure img{max-width:100%;height:auto}figcaption{font-size:.88em;color:var(--mut);margin-top:.4em}
figcaption a{color:inherit}table{border-collapse:collapse;font-size:.82em;margin:.5em 0;display:block;overflow-x:auto}
td,th{border-bottom:1px solid var(--line);padding:2px 8px;text-align:right}td:first-child,th:first-child{text-align:left}
</style></head><body>
<h1>ffs benchmark</h1>
<p class="mut">Built {{ built }} from {{ sources }}. Every figure links its PDF and the CSV it was drawn from.</p>
{% if dashboard %}<figure><img src="{{ dashboard }}.svg" alt="benchmark overview dashboard">
<figcaption><b>Benchmark overview.</b> Left: median speed-up (reference / ffs) and IQR across architectures on each check's headline comparison (log scale, unclipped; hollow markers with "~" are calibrated estimates). Right: headline accuracy metric and share of units on current tool code.
<a href="{{ dashboard }}.pdf">pdf</a> · <a href="{{ dashboard }}.csv">csv</a></figcaption></figure>{% endif %}
{% if datasets_fig %}<figure><img src="{{ datasets_fig }}.svg" alt="dataset breadth landscape">
<figcaption><b>Dataset breadth.</b> Functional datasets mapped by TR and minimum voxel size, coloured by field strength and shaped by acquisition type (marker area scales with benchmarked units); structural cohorts on the right.
<a href="{{ datasets_fig }}.pdf">pdf</a> · <a href="{{ datasets_fig }}.csv">csv</a></figcaption></figure>{% endif %}
{% if overview %}<details><summary class="mut">Speed-up matrix (legacy heatmap)</summary><figure><img src="{{ overview }}.svg" alt="speed-up overview">
<figcaption><b>Speed-up overview.</b> Median reference time / ffs time per unit, for each check's
comparison whose reference takes longest, by the architecture ffs ran on (the reference runs on that host's CPU).
"~" marks a cell estimated from calibration units: that machine ran ffs but not the reference.
<a href="{{ overview }}.pdf">pdf</a> · <a href="{{ overview }}.csv">csv</a></figcaption></figure></details>{% endif %}
{{ summary_table }}
{% for s in sections %}
<details {% if loop.first %}open{% endif %}><summary><h2>{{ s.name }}</h2>
<span class="mut"> — {{ s.who }}</span></summary>
<p>{{ s.summary }}</p>
<p class="{{ 'warn' if s.mixed else 'mut' }}">{{ s.code }}{% if s.mixed %} — mixed code versions: accuracy counts each unit's latest run{% endif %}</p>
<details open><summary><h3 style="display:inline">Accuracy</h3></summary>
{% for f in s.acc %}<figure><img src="{{ f.stem }}.svg" alt="{{ f.alt }}">
<figcaption>{{ f.caption }} <a href="{{ f.stem }}.pdf">pdf</a> · <a href="{{ f.stem }}.csv">csv</a></figcaption>
{% if f.fail %}<details><summary class="mut">units past the line ({{ f.nfail }})</summary>{{ f.fail }}</details>{% endif %}
</figure>{% endfor %}
</details>
<details open><summary><h3 style="display:inline">Timing</h3></summary>
{% for f in s.tim %}<figure><img src="{{ f.stem }}.svg" alt="{{ f.alt }}">
<figcaption>{{ f.caption }} <a href="{{ f.stem }}.pdf">pdf</a> · <a href="{{ f.stem }}.csv">csv</a></figcaption></figure>{% endfor %}
</details>
{% if s.extra_figs %}<details open><summary><h3 style="display:inline">Comparisons &amp; scaling</h3></summary>
{% for f in s.extra_figs %}<figure><img src="{{ f.stem }}.svg" alt="{{ f.alt }}">
<figcaption>{{ f.caption }} <a href="{{ f.stem }}.pdf">pdf</a> · <a href="{{ f.stem }}.csv">csv</a></figcaption></figure>{% endfor %}
</details>{% endif %}
{% if s.agree %}<details><summary><h3 style="display:inline">Agreement across hosts</h3></summary>
<p class="mut">Units run on more than one host; differences on different code are code changes, not hosts.</p>{{ s.agree }}</details>{% endif %}
<details><summary><h3 style="display:inline">All metrics</h3></summary>{{ s.all }}</details>
</details>
{% endfor %}
</body></html>"""


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}", na_rep="")


def _headline_summary(df: pd.DataFrame, spec: ReportSpec) -> dict[str, str]:
    """One-line accuracy summary for the master overview dashboard."""
    if not spec.metrics:
        return {}
    m = next((mm for mm in spec.metrics if mm.better != "none"), spec.metrics[0])
    d = metric_long(df, m, spec)
    if d.empty:
        return {}
    short_lbl = m.label.split("(")[0].split(",")[0].strip()[:36]
    if (d.tool == "").all():
        vals = d.value
        if m.kind == "rate":
            return {
                "text": f"{vals.mean() * 100:.0f}% ({int(vals.sum())}/{len(vals)})",
                "sub": short_lbl,
            }
        return {
            "text": f"{vals.median():.3g} [{vals.quantile(0.25):.3g}, {vals.quantile(0.75):.3g}]",
            "sub": short_lbl,
        }
    ffs_names = [t for k, t in spec.tools.items() if k not in spec.references and t in set(d.tool)]
    ref_names = [t for k, t in spec.tools.items() if k in spec.references and t in set(d.tool)]
    ft = ffs_names[0] if ffs_names else d.tool.iloc[0]
    fv = d.loc[d.tool == ft, "value"]
    if m.kind == "rate":
        main = f"{ft}: {fv.mean() * 100:.0f}%"
        if ref_names:
            rv = d.loc[d.tool == ref_names[-1], "value"]
            main += f" vs {rv.mean() * 100:.0f}%"
    else:
        main = f"{ft}: {fv.median():.3g}"
        if ref_names:
            rv = d.loc[d.tool == ref_names[-1], "value"]
            main += f" vs {rv.median():.3g}"
    return {"text": main, "sub": short_lbl}


def build_section(
    root: Path,
    check: str,
    spec: ReportSpec,
    out: Path,
    include_stale: bool = False,
    stale_scope: str = "imports",
) -> dict | None:
    allruns, df, tim = load_check(
        root, check, spec.code, include_stale, tuple(spec.references), spec.since, stale_scope
    )
    if df.empty:
        return None
    pal = _palette(df.dataset)
    code, mixed = _code_line(df)
    acc = []
    for i, m in enumerate(spec.metrics):
        d = metric_long(df, m, spec)
        if d.empty:
            continue
        stem = f"{check}_acc{i:02d}_{re.sub(r'[^a-z0-9]+', '_', m.key.replace('{tool}', '').lower()).strip('_')}"
        fig_metric(d, m, spec, pal, out, stem)
        bad = failures(d, m)
        acc.append({
            "stem": stem, "alt": m.label, "caption": caption_metric(m, d, df, spec),
            "fail": _table(bad.sort_values(["tool", "value"])[["tool", "unit_id", "dataset", "value"]])
            if len(bad) else "", "nfail": len(bad),
        })  # fmt: skip
    if spec.difficulty:
        first = next((m for m in spec.metrics if m.kind != "rate"), None)
        if first is not None:
            stem = f"{check}_difficulty"
            if fig_difficulty(df, first, spec, pal, out, stem):
                acc.append({
                    "stem": stem, "alt": "difficulty", "fail": "", "nfail": 0,
                    "caption": f"<b>{html.escape(first.label)} against {html.escape(spec.difficulty[1])}.</b> "
                               f"{_who(df)}. Read failures against how hard the data was.",
                })  # fmt: skip
    for i, (ykey, xkey) in enumerate(spec.tradeoff):
        stem = f"{check}_tradeoff{i:02d}"
        if fig_tradeoff(df, ykey, xkey, spec, out, stem):
            better = next((m.better for m in spec.metrics if m.key == ykey), "none")
            acc.append({
                "stem": stem, "alt": "trade-off", "fail": "", "nfail": 0,
                "caption": f"<b>Trade-off.</b> {_who(df)}. Each tool's median (interquartile "
                           f"bars; units faint) of the score ({better} is better) against how hard "
                           "its warp deforms. A tool that wins only by moving right bought the "
                           "score with deformation; a fair win is up/down at the same x.",
            })  # fmt: skip
    tims = []
    if fig_timing(tim, spec, out, f"{check}_timing"):
        tims.append({
            "stem": f"{check}_timing", "alt": "timing",
            "caption": f"<b>Wall time per unit.</b> Every run on every host (log scale); "
                       f"architectures: {html.escape(_arch_caption(tim[tim.side.isin(spec.timing)]))}. "
                       "Shaded columns are reference tools, which run on the CPU.",
        })  # fmt: skip
    sp = speedups(tim, spec)
    if fig_speedup(sp, out, f"{check}_speedup"):
        tims.append({
            "stem": f"{check}_speedup", "alt": "speed-up",
            "caption": "<b>Speed-up.</b> Reference time / ffs time on the same unit and host; grey "
                       "dots are units, black the median with its 95% bootstrap interval, the median "
                       "printed at the right. Right of the dashed line, ffs is faster. A chain "
                       "(a + b) is timed in full against the reference that does the same job. "
                       "Rows marked (est.): that machine did not run the reference on these units; "
                       "its time is another machine's x the median ratio of the two over the "
                       "units both ran (the csv has the ratio, its quartiles and n).",
        })  # fmt: skip

    extra_figs = []
    if check == "warp_mni":
        coh_fig = fig_warp_mni_cohort(root, tim, spec, out, f"{check}_cohort")
        if coh_fig is not None:
            extra_figs.append(coh_fig)
    for fig_info in (
        fig_paired(df, spec, pal, out, f"{check}_paired"),
        fig_pareto(df, tim, spec, out, f"{check}_pareto"),
        fig_scaling(root, df, tim, spec, out, f"{check}_scaling"),
    ):
        if fig_info is not None:
            extra_figs.append(fig_info)

    ag = agreement(allruns, spec)
    metric_cols = [c for c in df.columns if "." in c and c.split(".")[0] not in PROV_KEYS]
    allm = (
        df[metric_cols].apply(pd.to_numeric, errors="coerce").describe(percentiles=[0.1, 0.5, 0.9])
    )
    allm = allm.T[["count", "10%", "50%", "90%"]].reset_index().rename(columns={"index": "metric"})
    fresh_pct = float((~df["stale"].fillna(False)).mean() * 100)
    archs = ", ".join(
        sorted({_arch_display(a) for a in tim.loc[tim.side.isin(spec.timing), "arch"].unique()})
    )
    return {
        "name": check, "who": _who(df) + f", hosts: {', '.join(sorted(allruns.host.unique()))}",
        "summary": html.escape(spec.summary), "code": code, "mixed": mixed,
        "acc": acc, "tim": tims, "extra_figs": extra_figs,
        "agree": _table(ag) if len(ag) else "", "all": _table(allm),
        "speedups": sp.assign(check=check) if len(sp) else sp,
        "fresh_pct": fresh_pct,
        "headline": _headline_summary(df, spec),
        "datasets": df.dataset.value_counts().to_dict(),
        "row": {"check": check, "units": len(df), "datasets": df.dataset.nunique(),
                "fresh": f"{fresh_pct:.0f}%",
                "archs": archs,
                "hosts": ", ".join(sorted(allruns.host.unique())),
                "ffs code versions": df["ffs.ffs_sha"].nunique(),
                "scorer versions": df["scorer.check_hash"].fillna("?").nunique()},
    }  # fmt: skip


def build_report(
    root: Path,
    out: Path,
    checks: list[str] | None = None,
    include_stale: bool = False,
    stale_scope: str = "imports",
) -> Path:
    import jinja2

    from .checks import CHECKS

    _style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if checks is None:  # a full build replaces the last one; figures of dropped runs go too
        for f in out.iterdir():
            if f.is_file() and f.suffix in (".csv", ".pdf", ".svg", ".png", ".html"):
                f.unlink()
    names = checks or [n for n, c in CHECKS.items() if getattr(c, "report", None)]
    sections = []
    for n in names:
        spec = getattr(CHECKS[n], "report", None)
        if spec is None:
            print(f"{n}: no report spec, skipped")
            continue
        s = build_section(root, n, spec, out, include_stale, stale_scope)
        if s is None:
            print(f"{n}: no finished units")
            continue
        print(
            f"{n}: {len(s['acc'])} accuracy + {len(s['tim'])} timing + {len(s['extra_figs'])} synthesis figures"
        )
        sections.append(s)
    sp = [s["speedups"] for s in sections if len(s["speedups"])]
    sp_all = pd.concat(sp, ignore_index=True) if sp else pd.DataFrame()
    dashboard = (
        fig_overview_dashboard(sections, sp_all, out, "overview_dashboard") if sections else None
    )
    all_ds: set[str] = set()
    ds_counts: dict[str, int] = {}
    for s in sections:
        for ds, cnt in s.get("datasets", {}).items():
            all_ds.add(ds)
            ds_counts[ds] = ds_counts.get(ds, 0) + int(cnt)
    datasets_fig = (
        fig_dataset_landscape(root, all_ds, ds_counts, out, "overview_datasets") if all_ds else None
    )
    overview = fig_overview(sp_all, out, "overview_speedup") if not sp_all.empty else None
    page = jinja2.Template(PAGE).render(
        built=time.strftime("%Y-%m-%d %H:%M"),
        sources=html.escape(", ".join(h for h, _ in worklist_files(root))),
        dashboard=dashboard,
        datasets_fig=datasets_fig,
        overview=overview,
        summary_table=_table(pd.DataFrame([s["row"] for s in sections])) if sections else "",
        sections=sections,
    )
    (out / "index.html").write_text(page)
    return out / "index.html"
