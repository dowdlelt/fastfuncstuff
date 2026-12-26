"""Revalidation: do stored runs on older tool code still hold on the current code?

A run whose tool code changed without a MAJOR version bump counts in the report but is
*unverified* (report.version_state). ``work -revalidate CHECK`` settles it by sampling:

1. group the unverified runs by code version (shas whose tool code is identical are one
   group) and pick up to ``n`` units of each, distinct datasets first;
2. rerun them in a host set of their own under ``ROOT/hostsets/`` (the stored runs stay
   untouched; reference fits come from the refstore, so mostly only ffs reruns);
3. compare every ffs score with the stored run and record the outcome per unit in the
   main worklist's ``revalidations`` table;
4. ingest the set, so the reruns count as current runs.

A group whose units all agree makes every run on that code fresh. A disagreement lists
the scores that moved: the code changed the numbers, so the tool needed a MAJOR bump
(wiki: Tool versions).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

# A score agrees when |new - old| <= RTOL * max(|old|, |new|) + ATOL. Thread-count and
# summation-order changes move scores ~1e-7 relative; 1e-3 is far above that and far
# below any change a reader of the report would act on. 0/1 verdicts must match exactly.
RTOL = 1e-3
ATOL = 1e-6
# A score with a pass line also agrees within 1% of that line: a difference metric
# (ffs minus reference, ~1e-4 against a 0.05 line) has no meaningful relative scale.
LINE_FRAC = 0.01


def spec_lines(spec) -> dict[str, float]:
    """Score key -> its pass line, ``{tool}`` keys expanded over the spec's tools."""
    out = {}
    for m in spec.metrics:
        if m.line is None:
            continue
        for k in [m.key.format(tool=t) for t in spec.tools] if "{tool}" in m.key else [m.key]:
            out[k] = abs(float(m.line))
    return out


def scores_agree(
    old: dict[str, float], new: dict[str, float], lines: dict[str, float] | None = None
) -> tuple[bool, int, dict]:
    """(all agree, number compared, the five largest moves {score: [old, new]})."""
    lines = lines or {}
    moves = []
    for k in sorted(old.keys() & new.keys()):
        a, b = old[k], new[k]
        if a is None or b is None:
            continue
        a, b = float(a), float(b)
        if math.isnan(a) and math.isnan(b):
            continue
        if math.isnan(a) or math.isnan(b):
            moves.append((math.inf, k, a, b))
            continue
        tol = max(RTOL * max(abs(a), abs(b)) + ATOL, LINE_FRAC * lines.get(k, 0.0))
        moves.append(((abs(a - b) / tol) if tol else math.inf, k, a, b))
    moves.sort(reverse=True)
    worst = {k: [a, b] for r, k, a, b in moves[:5] if r > 0}
    return all(r <= 1.0 for r, *_ in moves), len(moves), worst


def _ffs_scores(db_path: Path, unit_id: int, references: tuple[str, ...]) -> dict[str, float]:
    from .report_spec import is_reference_metric

    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT judge, metric, value FROM metrics WHERE unit_id=?", (unit_id,)
        ).fetchall()
    finally:
        db.close()
    return {
        f"{j}.{m}": v
        for j, m, v in rows
        if not is_reference_metric(m, references) and j not in ("timing", "threads")
    }


def pick_units(root: Path, check: str, spec, n: int, devices: tuple[str, ...]) -> list[dict]:
    """Up to ``n`` unverified units per (code version, device):
    [{unit_id, host, from_sha, dataset, device}]. A rerun is compared on the device the
    stored run used (CPU and CUDA differ in the last bits), so only ``devices`` qualify."""
    from . import report as R

    allruns, _, tim = R.load_check(
        root,
        check,
        spec.code,
        True,
        tuple(spec.references),
        spec.since,
        since_device=spec.since_device,
        since_arm=spec.since_arm,
    )
    if allruns.empty or "unverified" not in allruns:
        return []
    ffs_dev = (
        tim[tim.side.str.startswith("ffs")]
        .groupby(["host", "unit_id"])
        .device.agg(lambda d: d.mode().iloc[0])
        .rename("device")
        .reset_index()
    )
    allruns = allruns.merge(ffs_dev, on=["host", "unit_id"], how="left")
    allruns = allruns[allruns.device.isin(devices)]
    files = R.code_files(R.tool_code(tuple(spec.code)))
    cand = allruns[allruns.unverified.astype(bool)].sort_values("finished_at", ascending=False)
    cand = cand.drop_duplicates("unit_id")  # a unit's newest unverified run
    reps: list[str] = []
    group: dict[str, str] = {}
    for sha in cand["ffs.ffs_sha"].dropna().unique():
        rep = next((r for r in reps if not R.code_changed(sha, r, files)), None)
        if rep is None:
            reps.append(sha)
            rep = sha
        group[sha] = rep
    picked: list[dict] = []
    for rep, dev in [(r, d) for r in reps for d in devices]:
        in_group = np.array([group.get(s) == rep for s in cand["ffs.ffs_sha"]], bool)
        rows = cand[in_group & (cand.device == dev).to_numpy()]
        by_ds = {ds: g for ds, g in rows.groupby("dataset")}
        depth, chosen = 0, []
        while len(chosen) < n and any(len(g) > depth for g in by_ds.values()):
            for ds in sorted(by_ds):
                if len(chosen) < n and len(by_ds[ds]) > depth:
                    chosen.append(by_ds[ds].iloc[depth])
            depth += 1
        picked += [
            {"unit_id": int(r.unit_id), "host": r.host, "from_sha": r["ffs.ffs_sha"],
             "dataset": r.dataset, "device": dev}
            for r in chosen
        ]  # fmt: skip
    paths = dict(R.worklist_files(root))
    for p in picked:
        p["sides"] = _stored_sides(paths.get(p["host"]), p["unit_id"])
    return picked


def _stored_sides(db_path: Path | None, unit_id: int) -> str:
    """'ffs' when the stored run skipped the reference, else 'all'. A rerun has to match:
    some judges change with the reference (blipflip's mask is reference AND ffs), so an
    ffs-only run compared with a full rerun differs without any code change."""
    if db_path is None:
        return "all"
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = db.execute(
            "SELECT value FROM provenance WHERE unit_id=? AND side='run' AND key='sides'",
            (unit_id,),
        ).fetchone()
    finally:
        db.close()
    return "ffs" if row and row[0] == "ffs" else "all"


def export_set(
    wl,
    root: Path,
    manifests: Path,
    check: str,
    picked: list[dict],
    device: str = "cpu",
    sides: str = "all",
) -> Path:
    from .worklist import Worklist

    tag = device if sides == "all" else f"{device}-ffsonly"
    out = root / "hostsets" / f"reval-{check}-{tag}-{time.strftime('%Y%m%d-%H%M')}"
    (out / "manifests").mkdir(parents=True)
    hs = Worklist(out / "worklist.sqlite")
    with hs._tx():
        for p in picked:
            u = wl.db.execute("SELECT * FROM units WHERE id=?", (p["unit_id"],)).fetchone()
            hs.db.execute(
                "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (u["id"], u["check_name"], u["dataset"], u["unit_key"], u["inputs"], time.time()),
            )
    for ds in {p["dataset"] for p in picked}:
        shutil.copy2(manifests / f"{ds}.yaml", out / "manifests" / f"{ds}.yaml")
    hs.set_meta(
        hostset=uuid.uuid4().hex,
        label=f"reval-{check}",
        revalidates=check,
        device=device,
        sides=sides,
        picked=json.dumps(picked),
        exported_at=time.strftime("%Y-%m-%d %H:%M"),
    )
    hs.close()
    return out


def open_sets(root: Path, check: str) -> list[Path]:
    """Revalidation sets of ``check`` not yet compared, to resume."""
    from .worklist import Worklist

    out = []
    for d in sorted((root / "hostsets").glob(f"reval-{check}-*")):
        hs = Worklist(d / "worklist.sqlite")
        done = hs.meta("compared_at")
        hs.close()
        if not done:
            out.append(d)
    return out


def compare_and_record(wl, root: Path, out: Path, check: str, spec) -> list[dict]:
    """Compare each rerun with its stored run; write ``revalidations`` rows."""
    from .report import contains, is_arm_score, worklist_files
    from .worklist import Worklist

    hs = Worklist(out / "worklist.sqlite")
    picked = json.loads(hs.meta("picked") or "[]")
    status = dict(hs.db.execute("SELECT id, status FROM units").fetchall())
    to_sha = dict(
        hs.db.execute(
            "SELECT unit_id, value FROM provenance WHERE side='ffs' AND key='ffs_sha'"
        ).fetchall()
    )
    hs.close()
    paths = dict(worklist_files(root))
    refs = tuple(spec.references)
    rows = []
    for p in picked:
        uid = p["unit_id"]
        if status.get(uid) != "done" or p["host"] not in paths:
            continue
        old = _ffs_scores(paths[p["host"]], uid, refs)
        new = _ffs_scores(out / "worklist.sqlite", uid, refs)
        for side, sha in spec.since_arm:  # changed on purpose since the stored run
            if not contains(p["from_sha"], sha):
                old = {k: v for k, v in old.items() if not is_arm_score(k, side)}
        ok, n, worst = scores_agree(old, new, spec_lines(spec))
        rows.append({**p, "to_sha": to_sha.get(uid), "agree": ok, "n": n, "worst": worst})
    with wl._tx():
        wl.db.executemany(
            "INSERT OR REPLACE INTO revalidations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (check, r["unit_id"], r["host"], r["from_sha"], r["to_sha"], int(r["agree"]),
                 r["n"], json.dumps(r["worst"]), time.time())
                for r in rows if r["to_sha"] and r["n"]
            ],
        )  # fmt: skip
    return rows


def revalidate(
    wl, root: Path, manifests: Path, check: str, n: int, run_kwargs: dict, devices: tuple[str, ...]
) -> int:
    """Pick (or resume), rerun on the stored runs' devices, compare, record, ingest.
    Returns the number of units that disagreed with their stored run."""
    from .checks import CHECKS
    from .hostset import ingest
    from .work import run
    from .worklist import Worklist

    spec = CHECKS[check].report
    sets = open_sets(root, check)
    if sets:
        print(f"{check}: resuming {' '.join(str(d) for d in sets)}")
    else:
        picked = pick_units(root, check, spec, n, devices)
        if not picked:
            print(f"{check}: no unverified runs on {'/'.join(devices)}; nothing to revalidate")
            return 0
        for dev, sides in sorted({(p["device"], p.get("sides", "all")) for p in picked}):
            mine = [p for p in picked if p["device"] == dev and p.get("sides", "all") == sides]
            sets.append(export_set(wl, root, manifests, check, mine, dev, sides))
            groups = len({p["from_sha"] for p in mine})
            what = f"{dev}{' ffs-only' if sides == 'ffs' else ''}"
            print(f"{check}: {len(mine)} {what} units over {groups} code versions -> {sets[-1]}")
    os.environ.setdefault("FFS_BENCH_REFSTORE", str(root / "refstore"))
    n_bad = 0
    for out in sets:
        hs = Worklist(out / "worklist.sqlite")
        dev = hs.meta("device") or "cpu"
        kw = dict(run_kwargs)
        kw["ffs_only"] = kw.get("ffs_only", False) or hs.meta("sides") == "ffs"
        hs.reset("running", check)
        run(hs, out, out / "manifests", check, 10**9, device=dev, **kw)
        left = hs.db.execute("SELECT COUNT(*) FROM units WHERE status='pending'").fetchone()[0]
        hs.close()
        if left:
            print(f"{out}: {left} units still pending (stop time?); run -revalidate {check} again")
            continue
        rows = compare_and_record(wl, root, out, check, spec)
        hs = Worklist(out / "worklist.sqlite")
        hs.set_meta(compared_at=time.strftime("%Y-%m-%d %H:%M"))
        hs.close()
        ingest(wl, root, out)
        bad = [r for r in rows if not r["agree"]]
        n_bad += len(bad)
        for r in rows:
            mark = "agree " if r["agree"] else "DIFFER"
            moved = "  ".join(f"{k} {a:.4g}->{b:.4g}" for k, (a, b) in list(r["worst"].items())[:3])
            print(f"  {mark} [{r['unit_id']}] {r['dataset']} {r['host']} {str(r['from_sha'])[:8]} {dev}"
                  f" ({r['n']} scores){'  ' + moved if moved and not r['agree'] else ''}")  # fmt: skip
        print(
            f"{check} {dev}: {len(rows) - len(bad)}/{len(rows)} reruns agree with their stored runs"
        )
    return n_bad
