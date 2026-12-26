"""Scores added after a unit ran, computed from the files it kept (``work -rescore CHECK``).

A new measure of an old run needs no rerun when the run kept what it reads: moco keeps both
tools' matrices and mean images, warp_pair the warped images on the machine that made them.
The scores go to ``<root>/analysis/rescore_<check>.csv``, never into a worklist, so a unit's
recorded results stay as its run wrote them; :func:`merge` fills them in for the report where
the run did not record its own.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

KEYS = ["host", "unit_id", "finished_at"]


def _image(p: Path) -> Path:
    gz = p.with_name(p.name + ".gz")
    return gz if gz.exists() else p


def _moco(work: Path) -> dict[str, float]:
    from .checks.moco import DISPLACEMENT
    from .validation import brain_displacement

    ref, ffs = work / "ref", work / "ffs"
    if (ref / "bold_moco.aff12.1D").exists():  # VASO: two contrasts, the worse one counts
        both = [
            brain_displacement(
                ref / f"{r}_moco.aff12.1D",
                ffs / f"moco_{f}.aff12.1D",
                _image(ref / f"{r}_mean.nii"),
            )
            for r, f in (("nulled", "null"), ("bold", "bold"))
        ]
        d = {k: max(b[k] for b in both) for k in DISPLACEMENT}
    else:
        d = brain_displacement(
            ref / "moco.aff12.1D", ffs / "moco.aff12.1D", _image(ref / "mean.nii")
        )
    return {f"reference.{k}": v for k, v in d.items()}


def _warp_pair(work: Path) -> dict[str, float]:
    from .checks.warp_pair import SAME_METHOD
    from .validation import image_agreement

    return {
        key: image_agreement(work / ref, work / ffs)
        for key, ffs, ref in SAME_METHOD
        if (work / ref).exists() and (work / ffs).exists()
    }


SCORERS = {"moco": _moco, "warp_pair": _warp_pair}


def table_path(root: Path, check: str) -> Path:
    return Path(root) / "analysis" / f"rescore_{check}.csv"


def _score(job: tuple[str, str, int, float, str]) -> dict:
    check, host, uid, finished, work = job
    row: dict = {"host": host, "unit_id": uid, "finished_at": finished}
    try:
        return {**row, **SCORERS[check](Path(work))}
    except (OSError, ValueError, IndexError) as e:
        return {**row, "error": f"{type(e).__name__}: {e}"[:120]}


def rescore(root: Path, check: str, workers: int = 4) -> Path:
    """Score every run of ``check`` whose files are still here; rows already scored stay."""
    from . import report as R
    from .checks import CHECKS

    spec = CHECKS[check].report  # ty: ignore[missing-attribute]
    runs, _, _ = R.load_check(root, check, spec.code, True, tuple(spec.references), spec.since,
                              since_device=spec.since_device, since_arm=spec.since_arm)  # fmt: skip
    where = {h: p.parent for h, p in R.worklist_files(root)}
    out = table_path(root, check)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=KEYS)
    have = set(zip(old.host, old.unit_id, old.finished_at.round(3), strict=True))
    jobs = []
    for h, u, t, ds in zip(runs.host, runs.unit_id, runs.finished_at, runs.dataset, strict=True):
        work = where[h] / "units" / check / ds / f"unit{int(u):06d}"
        if (h, u, round(t, 3)) not in have and work.is_dir():
            jobs.append((check, h, int(u), float(t), str(work)))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_score, jobs, chunksize=4))
    new = pd.DataFrame(rows)
    if "error" in new:
        print(f"{int(new.error.notna().sum())} runs could not be scored (files pruned): not kept")
        new = new[new.error.isna()].drop(columns="error")
    new = new.dropna(subset=[c for c in new if c not in KEYS], how="all")
    table = pd.concat([t for t in (old, new) if len(t)], ignore_index=True) if len(new) else old
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{check}: {len(new)} runs scored, {len(table)} in {out}")
    return out


def merge(root: Path, check: str, df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """``df`` (one row per unit) with the side file's scores where the unit has none.

    The unit's own run is preferred; when its files were not kept (a host's warp images stay
    on the host), its newest scored run on results that still stand is used."""
    p = table_path(root, check)
    if not p.exists():
        return df
    t = pd.read_csv(p)
    t["finished_at"] = t.finished_at.round(3)
    ok = runs.loc[~runs.stale.astype(bool), KEYS].assign(
        finished_at=lambda d: d.finished_at.round(3)
    )
    mine = df[KEYS].assign(finished_at=df.finished_at.round(3))
    t = t.merge(pd.concat([ok, mine]).drop_duplicates(), on=KEYS)
    t = t.merge(mine.assign(own=True), on=KEYS, how="left")
    t = t.assign(own=t.own.eq(True)).sort_values(["own", "finished_at"])
    df = df.copy()
    for col in (c for c in t.columns if c not in (*KEYS, "own")):
        best = t.dropna(subset=[col]).drop_duplicates("unit_id", keep="last").set_index("unit_id")
        fill = df.unit_id.map(best[col])
        df[col] = df[col].fillna(fill) if col in df else fill
    return df
