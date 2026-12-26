"""The short benchmark report: three figures and a table that tell the paper's story.

``work -report`` draws every metric of every check (the dev view). This draws the
argument from the same current-code runs (:func:`report.load_check`) and the same specs:

1. data variety and how much was tested;
2. agreement: each check's ``headline`` metric against its ``line``, and the spec's
   ``judged`` pairs tallied better / tied / worse;
3. speed: every comparison of every check, per hardware class (each check's headline is
   :func:`report.headline_pairs`, the slowest reference), and how the niimath race moves
   with run size;

plus a table of the units behind every shortfall.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import report as R
from . import rescore

# One hue per device kind (blue CPU, orange CUDA, aqua Metal): three hues validate
# all-pairs for colour-blind readers, a fourth does not; the two CPUs differ by fill.
ARCH = {
    "EPYC 9555 (CPU)": ("server CPU (EPYC 9555)", "#257de0", "s", True),
    "Xeon W-2133 (CPU)": ("desktop CPU (Xeon W-2133)", "#257de0", "^", False),
    "RTX 5070 Ti (CUDA)": ("consumer GPU (RTX 5070 Ti)", "#f47230", "o", True),
    "Apple M4 Max (MPS)": ("laptop GPU (Apple M4 Max)", "#00b894", "D", True),
}
WIN, TIE, LOSS = "#2370cd", "#c9c9c9", "#ec4647"  # diverging pair, neutral midpoint
INK, INK2 = "#191919", "#666666"
FIELD = {"3 T": "#84b9f3", "7 T": "#2370cd", "≥ 9.4 T": "#0e3d7e"}  # ordinal blue
FAST_TOOLS = ("niimath", "ANTs")
WHERE = {"warp_mni": "  (to MNI)", "warp_pair": "  (brain to brain)"}  # same pair, two checks
FAMILIES = {  # panel c, by kind of tool
    "Preprocessing and registration": ("moco", "slicetime", "blipflip", "crossrun", "allineate", "crossrun_warp", "nwarp",
                                       "warp_pair", "warp_mni", "locomoco"),
    "GLM and statistics": ("reml", "deconvolve", "fc", "group", "group_clustsim", "fwhm", "clustsim", "localacf", "tproject", "outcount"),
    "Models, segmentation and denoising": ("pyrf", "melodic", "micare", "nordic", "nordic_mag", "glmsingle", "segment"),
}  # fmt: skip
# Categorical slots in their validated order; at most eight tools a panel (FAMILIES)
TOOL_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
    "#8c5a3c",
    "#13a8c4",
    "#8a8a8a",
    "#a3a300",
)


def _bold(ax, letter: str, title: str, **kw) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=11.5, fontweight="bold", **kw)


def _short(name: str | None) -> str:
    return (name or "").replace(" (parity)", "").replace(" (TENT)", "").replace(" (4D wsinc5)", "")


def _pair_labels(sp: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(check, pair) -> display label: shortened unless that merges two of a check's pairs
    (reml and nordic time a parity and a default ffs run against the same reference)."""
    out = {}
    for check, g in sp.groupby("check"):
        pairs = list(dict.fromkeys(g.pair))
        short = [_short(p) for p in pairs]
        for p, sh in zip(pairs, short, strict=True):
            out[(check, p)] = sh if short.count(sh) == 1 else p
    return out


def load_all(root: Path) -> dict:
    from .checks import CHECKS

    out = {}
    for name, c in CHECKS.items():
        spec = getattr(c, "report", None)
        if spec is not None:
            runs, df, tim = R.load_check(
                root,
                name,
                spec.code,
                True,  # old results count until their rerun replaces them (12-14)
                tuple(spec.references),
                spec.since,
                since_device=spec.since_device,
                since_arm=spec.since_arm,
                timing_marks=spec.timing_marks,
                judged_brains=spec.judged_brains,
            )
            if len(df):
                # Old timings stay only where that machine never reran the unit: drawn beside
                # their reruns, November's 6-thread runs put ffs_formwarp at 4x and at 30x.
                tim = R.newest_timings(tim)
                out[name] = (spec, rescore.merge(root, name, df, runs), tim)
    return out


def parity_table(data: dict) -> pd.DataFrame:
    rows = []
    for check, (spec, df, _) in data.items():
        for m in (m for m in spec.metrics if m.headline):
            d = R.metric_long(df, m, spec)
            if d.empty:
                continue
            bad = R.failures(d, m)
            # a check may name its sides by arm (ref_clustsim, ffs_clustsim)
            side = {p: spec.timing.get(p) or next(
                (v for k, v in spec.timing.items() if k.startswith(p + "_")), None)
                for p in ("ffs", "ref")}  # fmt: skip
            who = _short(side["ffs"]) or check
            if side["ref"]:
                who += f" vs {_short(side['ref'])}"
            rule = "" if m.kind == "rate" else f" {'≤' if m.better == 'lower' else '≥'} {m.line:g}"
            rows.append({
                "check": check, "label": f"{who}: {m.label}{rule}", "n": len(d),
                "share": 1 - len(bad) / len(d), "unverified": float(df.unverified.mean()),
                "bad": bad.sort_values("value", ascending=m.better != "lower"),
            })  # fmt: skip
    return pd.DataFrame(rows)


def judged_table(data: dict) -> pd.DataFrame:
    rows = []
    for check, (spec, df, _) in data.items():
        better = {m.key: m.better for m in spec.metrics}
        for key, f, r, tie in spec.judged:
            cols = key.format(tool=f), key.format(tool=r)
            if not all(c in df for c in cols):
                continue
            a, b = (pd.to_numeric(df[c], errors="coerce") for c in cols)
            ok = a.notna() & b.notna()
            diff = (a - b)[ok] * (1 if better.get(key, "higher") == "higher" else -1)
            label = next(m.label for m in spec.metrics if m.key == key)
            rows.append({
                "check": check, "n": int(ok.sum()),
                "label": f"{_short(spec.tools.get(f, f))} vs {_short(spec.tools.get(r, r))}: {label}",
                "win": float((diff > tie).mean()), "tie": float((diff.abs() <= tie).mean()),
                "loss": float((diff < -tie).mean()),
                "losers": df.loc[diff.index[diff < -tie], ["unit_id", "dataset"]],
            })  # fmt: skip
    return pd.DataFrame(rows)


def speed_table(data: dict) -> pd.DataFrame:
    sp = []
    for check, (spec, _, tim) in data.items():
        s = R.speedups(tim, spec)
        if len(s):
            sp.append(s[~s.estimated.fillna(False).astype(bool)].assign(check=check))
    sp = pd.concat(sp, ignore_index=True)
    fast = sp.pair.str.split(" vs ").str[1].str.contains("|".join(FAST_TOOLS))
    # Every comparison is drawn; headline marks the one per check where the time is.
    sp = sp.assign(fast=fast)
    # fig 3b's headline: computed over the drawn machines, stored so the figure data stands alone
    on = sp[sp.ffs_arch.isin(ARCH)]
    return sp.assign(headline=R.headline_pairs(on).reindex(sp.index, fill_value=False))


def _manifests(root: Path, datasets) -> dict[str, list[dict]]:
    import yaml

    out = {}
    for ds in sorted(set(datasets)):
        mp = Path(root) / "manifests" / f"{ds}.yaml"
        out[ds] = ((yaml.safe_load(mp.read_text()) if mp.is_file() else None) or {}).get(
            "acquisitions"
        ) or []
    return out


def run_sizes(root: Path, data: dict) -> pd.Series:
    """Voxels x volumes of each unit's run, from its acquisition in the census manifest."""
    man = _manifests(root, (d for _, df, _ in data.values() for d in df.dataset))
    size = {
        (ds, a["id"]): float(a["n_vols"]) * float(np.prod(a["matrix"]))
        for ds, acqs in man.items()
        for a in acqs
        if a.get("n_vols") and a.get("matrix")
    }
    out = {}
    for check, (_, df, _) in data.items():
        for u, ds, key in zip(df.unit_id, df.dataset, df.unit_key, strict=True):
            acq = json.loads(key).get("acq") if isinstance(key, str) else None
            out[(check, u)] = size.get((ds, acq), np.nan)
    return pd.Series(out)


def acquisitions(root: Path, datasets) -> pd.DataFrame:
    rows = []
    for ds, acqs in _manifests(root, datasets).items():
        for a in acqs:
            vox, mat = a.get("voxel_mm") or [], a.get("matrix") or []
            if not a.get("tr_s") or len(vox) != 3:
                continue
            t = float(a.get("field_T") or np.nan)
            rows.append({
                "dataset": ds, "tr_s": float(a["tr_s"]), "voxel_mm3": float(np.prod(vox)),
                "field": None if t != t else "≥ 9.4 T" if t >= 9 else "7 T" if t >= 6 else "3 T",
                "vendor": a.get("manufacturer"), "n_vols": float(a.get("n_vols") or np.nan),
                "n_vox": float(np.prod(mat)) if len(mat) == 3 else np.nan,
                "kind": "multi-echo" if len(a.get("te_ms") or [1]) > 1
                else "3D EPI" if a.get("acq_type") == "3D" else "2D EPI",
            })  # fmt: skip
    return pd.DataFrame(rows).drop_duplicates(["dataset", "tr_s", "voxel_mm3"])


GRADE = {"pass": "#2370cd", "marginal": "#f0b400", "fail": "#c62828"}
GRADE_LABEL = {"pass": "matches", "marginal": "just misses", "fail": "fails"}
UNSCORED = "#c8c8c8"
XMIN_C = 8


def _margin_grade(v: float, line: float, better: str) -> str:
    """pass on the right side of line; marginal within twice the allowed error (a lower-is-
    better limit doubled, or a higher-is-better correlation's distance from 1 doubled)."""
    if better == "lower":
        return "pass" if v <= line else "marginal" if v <= 2 * line else "fail"
    if v >= line:
        return "pass"
    room = 1 - line if line < 1 else abs(line) * 0.1
    return "marginal" if v >= line - room else "fail"


def unit_grades(data: dict) -> pd.DataFrame:
    """check, unit_id, grade: the worst over the check's headline metrics and judged pairs.
    A judged pair grades a loss to the reference within three ties as marginal."""
    rows = []
    for check, (spec, df, _) in data.items():
        for m in (m for m in spec.metrics if m.headline):
            d = R.metric_long(df, m, spec)
            for uid, v in zip(d.unit_id, d.value, strict=True):
                if m.kind == "rate":
                    bad = (v >= 0.5) if m.better == "lower" else (v < 0.5)
                    rows.append((check, uid, "fail" if bad else "pass"))
                elif m.line is not None and m.better != "none":
                    rows.append((check, uid, _margin_grade(float(v), m.line, m.better)))
        better = {m.key: m.better for m in spec.metrics}
        for key, f, r, tie in spec.judged:
            cols = key.format(tool=f), key.format(tool=r)
            if not all(c in df for c in cols):
                continue
            a, b = (pd.to_numeric(df[c], errors="coerce") for c in cols)
            diff = (a - b) * (1 if better.get(key, "higher") == "higher" else -1)
            ok = diff.notna()
            for uid, dv in zip(df.unit_id[ok], diff[ok], strict=True):
                g = "pass" if dv >= -tie else "marginal" if tie > 0 and dv >= -3 * tie else "fail"
                rows.append((check, uid, g))
    g = pd.DataFrame(rows, columns=["check", "unit_id", "grade"])
    g["o"] = g.grade.map({"pass": 0, "marginal": 1, "fail": 2})
    return g.sort_values("o").drop_duplicates(["check", "unit_id"], keep="last").drop(columns="o")


def variety_tables(root: Path, data: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """fig 1's inputs: acquisitions (a, b), units per check by grade (c), and the tile counts."""
    per_ds = pd.concat([df.dataset for _, df, _ in data.values()]).value_counts()
    acq = acquisitions(root, per_ds.index)
    acq["units"] = acq.dataset.map(per_ds)
    grade = unit_grades(data)
    cnt = pd.DataFrame(
        [(c, len(df), df.dataset.nunique()) for c, (_, df, _) in data.items()],
        columns=["check", "units", "datasets"],
    ).sort_values("units")
    tally = grade.groupby(["check", "grade"]).size().unstack(fill_value=0)
    cnt = cnt.join(tally.reindex(columns=list(GRADE), fill_value=0), on="check").fillna(0)
    cnt["unscored"] = cnt.units - cnt[list(GRADE)].sum(axis=1)
    subjects = {
        (ds, json.loads(k).get("sub") if isinstance(k, str) else k)
        for _, df, _ in data.values()
        for ds, k in zip(df.dataset, df.unit_key, strict=True)
    }
    stats = {"acq": acq, "units": int(cnt.units.sum()), "checks": len(cnt),
             "datasets": len(per_ds), "subjects": len(subjects)}  # fmt: skip
    return acq, cnt, stats


def fig_variety(acq: pd.DataFrame, cnt: pd.DataFrame, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(10.4, max(3.5, 0.2 * len(cnt) + 0.6)),
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.05], "wspace": 0.42},
    )
    marks = {"2D EPI": "o", "multi-echo": "s", "3D EPI": "^"}
    for (field, kind), g in acq.groupby([acq.field.fillna("?"), "kind"]):  # ty: ignore[not-iterable]
        kw = dict(c=FIELD.get(field, "#9c9c9c"), marker=marks[kind], s=14 + 3.5 * np.sqrt(g.units),
                  edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)  # fmt: skip
        ax_a.scatter(g.voxel_mm3, g.tr_s, **kw)
        ax_b.scatter(g.n_vox, g.n_vols, **kw)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax_a.set(xscale="log", yscale="log", xlabel="voxel volume (mm³)", ylabel="TR (s)")
    ax_a.xaxis.set_major_formatter(plain)
    ax_a.yaxis.set_major_formatter(plain)
    ax_b.set(xscale="log", yscale="log", xlabel="voxels per volume", ylabel="volumes per run")
    for ax in (ax_a, ax_b):
        R._grid(ax)
    dot = dict(ls="", ms=5)
    fields = [Line2D([], [], marker="o", color=c, label=k, **dot) for k, c in FIELD.items()]
    fields += [Line2D([], [], marker="o", color="#9c9c9c", label="not recorded", **dot)]
    small = dict(fontsize=9.5, title_fontsize=9.5, handletextpad=0.2, loc="lower left")
    ax_a.legend(handles=fields, title="field", **small)
    kinds = [Line2D([], [], marker=mk, color=INK2, label=k, **dot) for k, mk in marks.items()]
    ax_b.legend(handles=kinds, title="acquisition", **small)
    _bold(ax_a, "a", "Acquisition space")
    _bold(ax_b, "b", "Run size")

    y = np.arange(len(cnt))
    # stacked on a log axis: each segment spans its share of the bar's log length, so a
    # single red unit in 1600 still shows as a sliver instead of vanishing at the left
    lo = np.log10(XMIN_C)
    left = np.zeros(len(cnt))
    span = np.log10(cnt.units.to_numpy(float)) - lo
    for g, col in {**GRADE, "unscored": UNSCORED}.items():
        w = span * cnt[g].to_numpy(float) / cnt.units.to_numpy(float)
        x0, x1 = 10 ** (lo + left), 10 ** (lo + left + w)
        ax_c.barh(y, x1 - x0, left=x0, color=col, height=0.62, zorder=2, lw=0)
        left += w
    for yi, (_, r) in zip(y, cnt.iterrows(), strict=True):
        ax_c.text(
            r.units * 1.08,
            yi,
            f"{r.units}  ·  {r.datasets} ds",
            va="center",
            fontsize=8.5,
            color=INK2,
        )
    ax_c.set_yticks(y, cnt.check, fontsize=9.5)
    ax_c.set(xscale="log", xlim=(XMIN_C, cnt.units.max() * 6), xlabel="units scored")
    ax_c.legend(handles=[Patch(color=c, label=GRADE_LABEL[g]) for g, c in GRADE.items()]
                + ([Patch(color=UNSCORED, label="no pass line")] if cnt.unscored.any() else []),
                loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, handlelength=1.0)  # fmt: skip
    R._grid(ax_c, "x")
    _bold(ax_c, "c", "Units tested, per check")
    R._save(fig, out, stem, acq)
    cnt.to_csv(out / f"{stem}_grades.csv", index=False)
    return stem


def fig_agreement(par: pd.DataFrame, jud: pd.DataFrame, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    par = par.sort_values("share")
    jud = jud.assign(score=jud.win - jud.loss).sort_values("score")
    lab_a = [R._wrap(s, 52) for s in par.label]
    lab_b = [R._wrap(s, 38) for s in jud.label]
    # a row is as tall as its panel's tallest label (9 pt lines), or neighbours overprint
    rows = max((max(s.count("\n") + 1 for s in t) * 0.16 + 0.1) * len(t) for t in (lab_a, lab_b))
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.6, rows + 1.2),
        gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 1.3},
    )  # fmt: skip
    y = np.arange(len(par))
    ax_a.hlines(y, 0, par.share * 100, color="#9dc8f7", lw=2.2, zorder=2)
    ax_a.scatter(par.share * 100, y, s=34, color="#2370cd", zorder=3, edgecolors="white", lw=0.6)
    for yi, (_, r) in zip(y, par.iterrows(), strict=True):
        ax_a.text(103, yi, f"{r.share:.0%}  n={r.n}{' †' if r.unverified > 0.5 else ''}",
                  va="center", fontsize=9, color=INK if r.share >= 0.95 else "#b3261e")  # fmt: skip
    ax_a.set_yticks(y, lab_a, fontsize=9)
    ax_a.axvline(95, color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax_a.set(xlim=(0, 100), xlabel="units within the reference's tolerance (%)")
    R._grid(ax_a, "x")
    _bold(ax_a, "a", "Parity with the reference tool")

    y = np.arange(len(jud))
    for col, start, width in ((LOSS, -jud.loss - jud.tie / 2, jud.loss),
                              (TIE, -jud.tie / 2, jud.tie), (WIN, jud.tie / 2, jud.win)):  # fmt: skip
        ax_b.barh(y, width * 100, left=start * 100, color=col, height=0.62, edgecolor="white", lw=1)
    for yi, (_, r) in zip(y, jud.iterrows(), strict=True):
        ax_b.text(102, yi, f"n={r.n}", va="center", fontsize=9, color=INK2)
        for val, x in ((r.loss, -(r.tie + r.loss) / 2), (r.win, (r.tie + r.win) / 2)):
            if val >= 0.12:
                ax_b.text(
                    x * 100, yi, f"{val:.0%}", ha="center", va="center", fontsize=8.5, color="white"
                )
    ax_b.axvline(0, color=INK, lw=0.6)
    ax_b.set_yticks(y, lab_b, fontsize=9)
    ax_b.set_xlim(-100, 100)
    ax_b.set_xticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
    ax_b.set_xlabel("units (%):  ← reference better    ffs better →")
    R._grid(ax_b, "x")
    ax_b.legend(handles=[Patch(color=c, label=k) for c, k in
                         ((LOSS, "reference better"), (TIE, "tie"), (WIN, "ffs better"))],
                loc="upper center", bbox_to_anchor=(0.5, -0.6 / rows), ncol=3, fontsize=9.5)  # fmt: skip
    _bold(ax_b, "b", "Judged independently of both tools")
    keep = ["check", "label", "n"]
    R._save(fig, out, stem, pd.concat([par[keep + ["share"]], jud[keep + ["win", "tie", "loss"]]]))
    return stem


OTHER = "other machine"  # a unit is drawn even when its machine is not one of ARCH


def accuracy_table(data: dict) -> pd.DataFrame:
    """One row per unit per core comparison with the reference: each check's gated headline
    measure, then its ungated ``info`` measures. ``value`` is the measure itself, or ffs minus
    the reference where a judge scores the two separately (``paired``)."""
    rows = []
    for check, (spec, df, tim) in data.items():
        ffs = tim[tim.side.str.startswith("ffs")]  # warm-daemon sides included (ffs_x_warm)
        arch = dict(zip(zip(ffs.host, ffs.unit_id, strict=True), ffs.arch, strict=True))
        where = pd.Series(
            [arch.get(k, OTHER) for k in zip(df.host, df.unit_id, strict=True)], index=df.index
        )
        by_key = {m.key: m for m in spec.metrics}
        picks = [(m, "", "") for m in spec.metrics if m.headline and m.kind != "rate"]
        picks += [(by_key[k], f, r) for k, f, r in spec.info]
        for m, f, r in picks:
            cols = [m.key.format(tool=t) for t in (f, r)] if f else [m.key]
            if not all(c in df for c in cols):
                continue
            v = pd.to_numeric(df[cols[0]], errors="coerce")
            label = m.label
            if f:
                v = v - pd.to_numeric(df[cols[1]], errors="coerce")
                label = f"{m.label}: {_short(spec.tools[f])} minus {_short(spec.tools[r])}"
            ok = v.notna()
            rows.append(pd.DataFrame({
                "check": check, "label": label, "key": m.key, "paired": bool(f),
                "gate": m.line if m.headline and not f else None, "better": m.better,
                "unit_id": df.unit_id[ok], "dataset": df.dataset[ok], "ffs_arch": where[ok],
                "value": v[ok].astype(float),
            }))  # fmt: skip
    t = pd.concat([r for r in rows if len(r)], ignore_index=True)
    return t.astype({"gate": float})


def gate_table(acc: pd.DataFrame) -> pd.DataFrame:
    """Per comparison: the gate as it stands and where the units sit. ``p95`` is the level 95%
    of units reach or better, so it reads as the gate that would pass 95% of them."""
    out = []
    for (check, label), g in acc.groupby(["check", "label"], sort=False):
        first, v = g.iloc[0], g.value
        row = {"check": check, "measure": label, "n": len(g), "median": v.median()}
        if first.paired:  # signed: no better side, so both ends
            row |= {
                "p95": np.nan,
                "worst": np.nan,
                "low5": v.quantile(0.05),
                "high5": v.quantile(0.95),
            }
        else:
            low = first.better == "lower"
            row |= {"p95": v.quantile(0.95 if low else 0.05), "worst": v.max() if low else v.min()}
        if np.isfinite(first.gate):
            ok = v <= first.gate if first.better == "lower" else v >= first.gate
            row |= {"gate": first.gate, "inside": float(ok.mean())}
        out.append(row)
    cols = ["check", "measure", "n", "gate", "inside", "median", "p95", "worst", "low5", "high5"]
    return pd.DataFrame(out).reindex(columns=cols)


def fig_accuracy(acc: pd.DataFrame, out: Path, stem: str, ncol: int = 4) -> str:
    """Every unit's distance from the reference, a panel per comparison, with the gate drawn
    where there is one: how close, not only whether it passed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

    look = {**ARCH, OTHER: ("other machine", "#8a8a8a", "x", True)}
    acc = acc.assign(ffs_arch=acc.ffs_arch.where(acc.ffs_arch.isin(ARCH), OTHER))
    fam = {c: i for i, c in enumerate(c for cs in FAMILIES.values() for c in cs)}
    panels = acc.groupby(["check", "label"], sort=False).size().reset_index()
    panels = panels.assign(o=panels.check.map(fam).fillna(99)).sort_values("o", kind="stable")
    nrow = -(-len(panels) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.2, 2.3 * nrow + 0.7), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, p in zip(axs.flat, panels.itertuples(), strict=False):
        g = acc[(acc.check == p.check) & (acc.label == p.label)]
        first, v = g.iloc[0], g.value.to_numpy()
        gate = first.gate if np.isfinite(first.gate) else None
        # a correlation or Dice near 1 is read by what it lacks: 0.99 and 0.999 a decade apart
        near1 = not first.paired and first.better == "higher"
        # A gate of exactly 0 counts mistakes: a log axis has no 0, and drew the runs with
        # none at the smallest count that was not (78 of 79 tedana runs at "7").
        log = not first.paired and v.min() >= 0 and gate != 0
        near1 = near1 and log
        x = 1 - v if near1 else v
        if log:
            floor = max(x[x > 0].min() if (x > 0).any() else 1e-9, 1e-9)
            x = np.maximum(x, floor)
        g = g.assign(x=x)
        lanes = [a for a in look if a in set(g.ffs_arch)]
        for k, a in enumerate(lanes):
            _, col, _, filled = look[a]
            _dist(ax, g.x[g.ffs_arch == a].to_numpy(), -k, col, filled, 0.8, rng)
        ends = [x.min(), x.max()]
        if gate is not None:
            gx = 1 - gate if near1 else gate
            ends = [min(ends[0], gx), max(ends[1], gx)]
        if log:
            ax.set_xscale("log")
            lim = (ends[0] / 1.5, ends[1] * 1.8)
            ax.xaxis.set_major_locator(LogLocator(numticks=5))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda t, _, n1=near1: f"{1 - t:.10g}" if n1 else f"{t:g}")
            )
        else:
            pad = 0.08 * (ends[1] - ends[0] or 1)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            lim = (min(ends[0], 0) - pad, max(ends[1], 0) + pad)
            ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_xlim(*lim)
        if gate is not None:
            edge = 2 * gate if first.better == "lower" else gate - (1 - gate)
            ex = 1 - edge if near1 else edge  # where grade() turns from just misses to fails
            ax.axvspan(gx, min(ex, lim[1]), color="#fdf1cc", lw=0, zorder=0)
            if ex < lim[1]:
                ax.axvspan(ex, lim[1], color="#fbe3e1", lw=0, zorder=0)
            ax.axvline(gx, color="#b3261e", lw=1.1, ls=(0, (4, 2)), zorder=5)
            ok = v <= gate if first.better == "lower" else v >= gate
            note = f"gate {gate:g}: {ok.mean():.1%} inside"
        else:
            note = "difference, no gate" if first.paired else "no gate"
        ax.set_ylim(-len(lanes) + 0.45, 0.75)
        ax.set_yticks([])
        ax.tick_params(labelsize=8.5)
        R._grid(ax, "x")
        ax.set_title(f"{p.check}\n{R._wrap(p.label, 42)}", fontsize=8.8, loc="left")
        ax.set_xlabel(f"median {_sig(np.median(v))} · n={len(v)} · {note}", fontsize=8,
                      color="#b3261e" if gate is not None and ok.mean() < 0.95 else INK2)  # fmt: skip
    for ax in axs.flat[len(panels) :]:
        ax.set_visible(False)
    fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=6, color=c, markerfacecolor=c if f else "white",
                               label=n) for k, (n, c, _, f) in look.items() if (acc.ffs_arch == k).any()],
               loc="upper center", ncol=5, fontsize=10, frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()), h_pad=1.4)
    R._save(fig, out, stem, acc)
    return stem


def _arch_mark(ax, x, y, arch, s=26):
    _, col, mk, filled = ARCH[arch]
    ax.scatter(x, y, marker=mk, s=s, facecolors=col if filled else "white", edgecolors=col,
               linewidths=0.6 if filled else 1.2, zorder=3)  # fmt: skip


def _dist(ax, v, yy, col, filled, step, rng, pcol=None, band=None, pt=10.0) -> None:
    """Points (at most 400, jittered; pcol colours each) and a box: IQR, median tick,
    5th-95th whiskers. ``band`` (a label per point) gives each label its own strip of the
    row, in sorted order, so one dataset's points sit together."""
    import matplotlib.pyplot as plt

    keep = rng.choice(len(v), 400, replace=False) if len(v) > 400 else np.arange(len(v))
    if band is None:
        jit = rng.uniform(-0.32, 0.32, len(keep))
    else:
        lab = np.asarray(band, dtype=str)[keep]
        u, idx = np.unique(lab, return_inverse=True)
        w = 0.72 / len(u)
        jit = -0.36 + w * (idx + rng.uniform(0.1, 0.9, len(keep)))
    ax.scatter(v[keep], yy + jit * step, s=3 if pcol is None else pt,
               lw=0, alpha=0.35 if pcol is None else 0.7, rasterized=True, zorder=2,
               color=col if pcol is None else np.asarray(pcol)[keep])  # fmt: skip
    q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
    h = min(0.5 * step, 0.16)
    ax.hlines(yy, q5, q25, color=col, lw=0.9, zorder=3)
    ax.hlines(yy, q75, q95, color=col, lw=0.9, zorder=3)
    ax.add_patch(plt.Rectangle((q25, yy - h / 2), q75 - q25, h, facecolor=col if filled else "white" if pcol is None else "none",
                               edgecolor=col, alpha=0.55 if filled else 1, lw=1, zorder=3))  # fmt: skip
    ax.vlines(q50, yy - h / 2, yy + h / 2, color=INK, lw=1.3, zorder=4)


def fig_speed(sp: pd.DataFrame, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    sp = sp[sp.ffs_arch.isin(ARCH)]
    med = (sp.groupby(["check", "pair", "fast", "ffs_arch"]).speedup
           .agg(n="size", med="median", lo=lambda s: s.quantile(0.25), hi=lambda s: s.quantile(0.75))
           .reset_index())  # fmt: skip
    med = med[med.n >= 3]
    rows = med.groupby(["check", "pair", "fast"]).med.max().reset_index()
    rows = rows.sort_values(["fast", "med"], ascending=[False, False]).reset_index(drop=True)
    top_h = 0.42 * len(rows) + 1.2
    fig = plt.figure(figsize=(11.0, top_h + 4.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[top_h, 3.6], hspace=0.2)
    ax = fig.add_subplot(outer[0].subgridspec(1, 3, width_ratios=[0.15, 1, 0.15])[0, 1])
    bottom = outer[1].subgridspec(1, len(FAMILIES), wspace=0.3)
    y = {(r.check, r.pair): i + (0 if r.fast else 1) for i, r in rows.iterrows()}
    for i, k in enumerate(y.values()):  # alternate shading, to follow a row across
        if i % 2 == 0:
            ax.axhspan(k - 0.5, k + 0.5, color="#f1f1f1", lw=0, zorder=0)
    rng = np.random.default_rng(0)
    for (check, pair), g in med.groupby(["check", "pair"]):
        lanes = [a for a in ARCH if a in set(g.ffs_arch)]  # the row's machines share its height
        step = 0.8 / len(lanes)
        for k, arch in enumerate(lanes):
            yy = y[(check, pair)] - 0.4 + step * (k + 0.5)
            v = sp.loc[
                (sp.check == check) & (sp.pair == pair) & (sp.ffs_arch == arch), "speedup"
            ].to_numpy()
            _dist(ax, v, yy, ARCH[arch][1], ARCH[arch][3], step, rng)
    names = _pair_labels(rows)
    labels = [names[(c, p)] + WHERE.get(c, "") for c, p in y]
    ax.set_yticks(list(y.values()), labels, fontsize=9.5)
    for t, fast in zip(ax.get_yticklabels(), rows.fast, strict=True):
        t.set_fontweight("bold" if fast else "normal")
    ax.set_ylim(len(rows) + 0.5, -0.6)
    ax.axvline(1, color=INK, lw=0.7, zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_xlabel("speed-up: reference time / ffs time, same unit and host")
    R._grid(ax, "x")
    _bold(ax, "a", "Speed-up per comparison (bold: niimath, ANTs)", pad=48)
    ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=6, color=c, markerfacecolor=c if f else "white",
                              label=n) for n, c, mk, f in ARCH.values()],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9.5)  # fmt: skip

    # b: what a speed-up is worth: each check's headline comparison by time per unit;
    # colour is the tool, shape the machine
    tt = sp[sp.headline].groupby(["check", "pair", "ffs_arch"]).agg(
        n=("speedup", "size"), ref_s=("ref_s", "median"), ffs_s=("ffs_s", "median")).reset_index()  # fmt: skip
    tt = tt[tt.n >= 3]
    lim = (0.3, max(tt.ref_s.max(), tt.ffs_s.max()) * 2)
    for k, (family, checks) in enumerate(FAMILIES.items()):
        axc = fig.add_subplot(bottom[0, k])
        for f in (1, 10, 100):
            axc.plot(
                lim, (lim[0] / f, lim[1] / f), color=INK2 if f == 1 else "#cccccc", lw=0.7, zorder=1
            )
            axc.text(
                lim[1] / 1.15,
                lim[1] / f / 1.1,
                f"{f}×",
                fontsize=8.5,
                color=INK2,
                ha="right",
                va="top",
            )
        sub = tt[tt.check.isin(checks)]
        order = [c for c in checks if c in set(sub.check)]
        for _, r in sub.iterrows():
            axc.scatter(r.ref_s, r.ffs_s, marker=ARCH[r.ffs_arch][2], s=80, zorder=3, lw=0.8,
                        color=TOOL_COLORS[order.index(r.check) % len(TOOL_COLORS)], edgecolors="white")  # fmt: skip
        names = sub.drop_duplicates("check").set_index("check").pair.map(_short)
        axc.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, color=TOOL_COLORS[i % len(TOOL_COLORS)], label=names[c])
                            for i, c in enumerate(order)],
                   loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8.5)  # fmt: skip
        axc.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="reference time per unit (s)",
                ylabel="ffs time per unit (s)" if k == 0 else "")  # fmt: skip
        axc.set_box_aspect(1)
        R._grid(axc)
        _bold(axc, f"b{k + 1}", R._wrap(family, 26))
        if k == len(FAMILIES) - 1:  # machines, by shape, once for the row, clear of the data
            leg = axc.legend(handles=[Line2D([], [], ls="", marker=mk, ms=8, color=INK2, label=n)
                                      for n, _, mk, _ in ARCH.values()],
                             loc="upper left", fontsize=8.5,
                             title="machine", title_fontsize=9)  # fmt: skip
            axc.add_artist(leg)
            axc.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, color=TOOL_COLORS[i % len(TOOL_COLORS)], label=names[c])
                                for i, c in enumerate(order)],
                       loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8.5)  # fmt: skip
    R._save(fig, out, stem, med)
    return stem


# Measured 2026-12-10 on the desktop CPU (Xeon W-2133, 6 cores): eight 64x64x32x60 runs as
# eight ffs_moco calls 40.4 s, as one -batch call 16.5-17.2 s (two reps each).
BATCH_DEMO = {
    "runs": 8,
    "separate_s": 40.4,
    "batch_s": 16.8,
    "machine": "desktop CPU (Xeon W-2133)",
}


def fig_startup(sp: pd.DataFrame, size: pd.Series, out: Path, stem: str) -> dict:
    """ffs_moco against niimath -moco by run size: a: the speed-up, b: each tool's time.
    ffs pays a fixed start-up per process that niimath (a small C binary) does not."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    sp = sp[sp.ffs_arch.isin(ARCH)]
    fig, (ax_b, ax_t) = plt.subplots(1, 2, figsize=(10.0, 4.4), gridspec_kw={"wspace": 0.35})
    nm = sp[(sp.check == "moco") & sp.pair.str.contains("niimath")].copy()
    nm["size"] = [size.get(("moco", u), np.nan) for u in nm.unit_id]
    nm = nm.dropna(subset=["size"])
    fixed, rows = {}, []
    for arch, g in nm.groupby("ffs_arch"):
        if len(g) < 20:
            continue
        g = g.assign(bin=pd.qcut(np.log(g["size"]), 5, labels=False))
        b = g.groupby("bin").agg(x=("size", "median"), m=("speedup", "median"),
                                 f=("ffs_s", "median"), r=("ref_s", "median"))  # fmt: skip
        col = ARCH[str(arch)][1]
        ax_b.plot(b.x, b.m, color=col, lw=1.2, zorder=2)
        _arch_mark(ax_b, b.x, b.m, arch, s=22)
        ax_t.plot(b.x, b.f, color=col, lw=1.2, zorder=2)
        _arch_mark(ax_t, b.x, b.f, arch, s=22)
        ax_t.plot(b.x, b.r, color=col, lw=1.0, ls="--", zorder=2)
        fixed[arch] = float(np.polyfit(g["size"], g.ffs_s, 1)[1])
        rows.append(b.assign(arch=arch))
    ax_b.axhline(1, color=INK, lw=0.7)
    for a in (ax_b, ax_t):
        a.set_box_aspect(1)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("run size (voxels × volumes)")
        a.xaxis.set_minor_formatter(NullFormatter())
        a.yaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([2e7, 5e7, 1e8, 2e8, 5e8], ["20M", "50M", "100M", "200M", "500M"])
        R._grid(a)
    ax_b.set_ylabel("speed-up over niimath -moco")
    ax_b.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25×", "0.5×", "1×", "2×", "4×"])
    ax_t.set_ylabel("seconds per run (solid ffs, dashed niimath)")
    _bold(ax_b, "a", "Speed-up by run size")
    _bold(ax_t, "b", "Time per run")
    shown = set(fixed)
    fig.legend(handles=[Line2D([], [], ls="-", marker=mk, ms=5, color=c, label=n)
                        for k, (n, c, mk, _) in ARCH.items() if k in shown],
               loc="upper center", ncol=4, fontsize=10, frameon=False)  # fmt: skip
    fig.subplots_adjust(top=0.82)
    R._save(fig, out, stem, pd.concat(rows) if rows else pd.DataFrame())
    return {"stem": stem, "fixed": fixed}


def fig_per_tool(sp: pd.DataFrame, out: Path, stem: str, ncol: int = 4) -> str:
    """Every unit's ffs time against its reference time, a panel per comparison: fig 3c
    unpooled, so where a tool's speed-up grows or shrinks with the size of the job shows."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    sp = sp[sp.ffs_arch.isin(ARCH)]
    fam = [c for cs in FAMILIES.values() for c in cs]
    panels = (sp.groupby(["check", "pair", "fast"]).size().reset_index()
              .assign(o=lambda d: d.check.map({c: i for i, c in enumerate(fam)}).fillna(99))
              .sort_values(["o", "fast"]))  # fmt: skip
    names = _pair_labels(panels)
    nrow = -(-len(panels) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(11.0, 2.95 * nrow + 0.6), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (_, p) in zip(axs.flat, panels.iterrows(), strict=False):
        g = sp[(sp.check == p.check) & (sp.pair == p.pair)]
        t = np.concatenate([g.ref_s, g.ffs_s])
        lo, hi = t[t > 0].min() / 1.6, t.max() * 1.6
        pad = max(1.0, 30 / (hi / lo)) ** 0.5  # at least 1.5 decades, so major ticks show
        lim = (lo / pad, hi * pad)
        for f in (1, 10, 100):
            ax.plot(
                lim, (lim[0] / f, lim[1] / f), color=INK2 if f == 1 else "#cccccc", lw=0.7, zorder=1
            )
            if lim[1] / lim[0] > f * 3:  # only diagonals that cross the panel visibly
                ax.text(lim[1] / 1.15, lim[1] / f / 1.15, f"{f}×", fontsize=8, color=INK2,
                        ha="right", va="top")  # fmt: skip
        for arch in (a for a in ARCH if a in set(g.ffs_arch)):
            h = g[g.ffs_arch == arch]
            h = h.iloc[rng.choice(len(h), 500, replace=False)] if len(h) > 500 else h
            _, col, mk, filled = ARCH[arch]
            ax.scatter(h.ref_s, h.ffs_s, marker=mk, s=9, alpha=0.6, rasterized=True, zorder=2,
                       facecolors=col if filled else "none", edgecolors=col if not filled else "none",
                       linewidths=0.7)  # fmt: skip
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
        ax.set_box_aspect(1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(numticks=4))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=8.5)
        R._grid(ax)
        ax.set_title(R._wrap(names[(p.check, p.pair)] + WHERE.get(p.check, ""), 31), fontsize=9.5, loc="left",
                     fontweight="bold" if p.fast else "normal")  # fmt: skip
    for ax in axs.flat[len(panels) :]:
        ax.set_visible(False)
    fig.supxlabel("reference time per unit (s)", fontsize=10.5, y=0.01)
    fig.supylabel("ffs time per unit (s)", fontsize=10.5, x=0.01)
    fig.legend(handles=[Line2D([], [], ls="", marker=mk, ms=5, color=c, markerfacecolor=c if f else "white",
                               label=n) for n, c, mk, f in ARCH.values()],
               loc="upper center", ncol=4, fontsize=10, frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0.02, 0.02, 1, 1 - 0.35 / fig.get_figheight()))
    R._save(
        fig,
        out,
        stem,
        sp[["check", "pair", "ffs_arch", "unit_id", "dataset", "ref_s", "ffs_s", "speedup"]],
    )
    return stem


# Thread sweeps (``<check>_threads`` units) are CPU-only; a machine is its CPU model.
SWEEP_CPU = {"EPYC 9555": "server CPU (EPYC 9555)", "W-2133": "desktop CPU (Xeon W-2133)",
             "Apple M4 Max": "laptop CPU (Apple M4 Max)"}  # fmt: skip


def thread_table(root: Path) -> pd.DataFrame:
    """One row per (machine, check, unit, threads): run time of one job, and the throughput
    of cores/threads copies run side by side (jobs/h), from every worklist's sweep units.
    A unit swept on two host sets of the same machine keeps the later one."""
    import re
    import sqlite3

    q = """SELECT u.check_name, u.dataset, u.unit_key, u.finished_at, m.metric, m.value,
                  (SELECT value FROM provenance p WHERE p.unit_id = u.id AND p.side = 'host'
                   AND p.key = 'cpu_model') FROM units u JOIN metrics m ON m.unit_id = u.id
           WHERE u.status = 'done' AND u.check_name LIKE '%!_threads' ESCAPE '!'
             AND (m.metric LIKE 'seconds!_t%' ESCAPE '!' OR m.metric LIKE 'jobs!_per!_hour!_t%' ESCAPE '!')"""
    rows = []
    for host, path in R.worklist_files(root):
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            got = db.execute(q).fetchall()
        except sqlite3.OperationalError:
            got = []
        finally:
            db.close()
        for check, ds, key, fin, metric, value, cpu in got:
            mach = next((v for k, v in SWEEP_CPU.items() if k in (cpu or "")), None)
            mm = re.fullmatch(r"(seconds|jobs_per_hour)_t(\d+)", metric)
            if mach and mm and value is not None:
                rows.append(
                    (
                        mach,
                        check.removesuffix("_threads"),
                        ds,
                        key,
                        fin,
                        host,
                        mm[1],
                        int(mm[2]),
                        value,
                    )
                )
    d = pd.DataFrame(rows, columns=["machine", "check", "dataset", "unit_key", "finished_at", "host", "kind",
                                    "threads", "value"])  # fmt: skip
    if d.empty:
        return d
    last = d.groupby(["machine", "check", "dataset", "unit_key"]).finished_at.transform("max")
    return d[d.finished_at == last].drop_duplicates(
        ["machine", "check", "dataset", "unit_key", "kind", "threads"]
    )


def _spread_labels(ys: list[float], gap: float) -> list[float]:
    """Nudge sorted label positions (in axis units) apart by at least ``gap``, keeping their
    centre of mass: end-of-line labels that would collide fan out instead."""
    order = np.argsort(ys)
    y = np.asarray(ys, float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < gap:
                push = (gap - (y[i] - y[i - 1])) / 2
                y[i - 1] -= push
                y[i] += push
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return list(out)


def fig_threads(tab: pd.DataFrame, out: Path, stem: str) -> str | None:
    """a: speed-up of one job over its 1-thread time, a panel per tool family and machine,
    against the linear ideal; b: what a cohort gets when the machine's cores are split into
    jobs of that many threads, against 1-thread jobs side by side."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if tab.empty:
        return None
    fam_of = {c: f for f, cs in FAMILIES.items() for c in cs} | {
        "bbr": "Preprocessing and registration", "qwarp": "Preprocessing and registration",
        "physio": "Models, segmentation and denoising"}  # fmt: skip
    tab = tab.assign(family=tab.check.map(fam_of)).dropna(subset=["family"])
    machines = [m for m in SWEEP_CPU.values() if m in set(tab.machine)]
    fams = [f for f in FAMILIES if f in set(tab.family)]
    sec = tab[tab.kind == "seconds"].pivot_table(index=["machine", "family", "check", "dataset", "unit_key"],
                                                 columns="threads", values="value")  # fmt: skip
    spd = sec.rdiv(sec[1], axis=0).groupby(level=["machine", "family", "check"]).median()
    jph = tab[tab.kind == "jobs_per_hour"].pivot_table(index=["machine", "check", "dataset", "unit_key"],
                                                       columns="threads", values="value")  # fmt: skip
    thr = jph.div(jph[1], axis=0).groupby(level=["machine", "check"]).median()
    # one colour (and marker, past the eighth) per tool, the same in every panel
    tools = {
        f: sorted(set(spd.xs(f, level="family").index.get_level_values("check"))) for f in fams
    }
    style = {c: (TOOL_COLORS[i % 8], "osD^v"[i // 8]) for f in fams for i, c in enumerate(tools[f])}

    nr, nc = len(fams) + 1, len(machines)
    fig, axs = plt.subplots(nr, nc, figsize=(11.0, 2.9 * len(fams) + 2.9), squeeze=False,
                            gridspec_kw={"hspace": 0.45, "wspace": 0.42})  # fmt: skip
    ymax = float(np.nanmax(spd.to_numpy())) * 1.25
    ymin = min(0.8, float(np.nanmin(spd.to_numpy())) * 0.9)
    for j, mach in enumerate(machines):
        ladder = sorted(c for c in spd.columns if spd.loc[mach][c].notna().any())
        tmax = ladder[-1]
        for i, fam in enumerate(fams):
            ax = axs[i, j]
            ax.plot([1, tmax], [1, tmax], ls="--", lw=0.8, color=INK2, zorder=1)
            ends = []
            try:
                block = spd.loc[(mach, fam)]
            except KeyError:
                block = pd.DataFrame()
            for check, r in block.iterrows():
                r = r.dropna()
                col, mk = style[check]
                ax.plot(r.index, r.values, color=col, marker=mk, ms=3.2, lw=1.3, zorder=3)
                ends.append((check, r.index[-1], float(r.values[-1]), col))
            if ends:  # labels in log space, fanned out at the right edge with leader lines
                ly = _spread_labels([np.log2(e[2]) for e in ends], gap=np.log2(ymax) * 0.075)
                for (check, x, y, col), yl in zip(ends, ly, strict=True):
                    ax.annotate(check, (x, y), xytext=(tmax * 1.55, 2 ** yl), fontsize=9, color=col,
                                va="center", ha="left", annotation_clip=False,
                                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.5, "alpha": 0.6,
                                            "shrinkA": 0, "shrinkB": 1})  # fmt: skip
            ax.set(xscale="log", yscale="log", xlim=(0.85, tmax * 1.25), ylim=(ymin, ymax))
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_xticks(ladder, [str(t) for t in ladder])
            yt = [v for v in (1, 2, 4, 8, 16, 32) if v <= ymax]
            ax.set_yticks(yt, [f"{v}×" for v in yt])
            ax.minorticks_off()
            ax.tick_params(labelsize=9.5)
            R._grid(ax)
            if i == 0:
                ax.set_title(mach, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{fam}\nspeed-up over 1 thread", fontsize=10)
        ax = axs[-1, j]
        tj = thr.loc[mach] if mach in thr.index.get_level_values(0) else pd.DataFrame()
        tladder = sorted(c for c in tj.columns if tj[c].notna().any())
        for _check, r in tj.iterrows():
            r = r.dropna()
            ax.plot(r.index, r.values, color="#bdbdbd", lw=0.8, zorder=2)
        med = tj.median().dropna()
        ax.plot(med.index, med.values, color=INK, lw=2.2, marker="o", ms=3.5, zorder=3)
        for t, v in med.items():
            ax.annotate(f"{v:.0%}", (t, v), xytext=(0, 6), textcoords="offset points", fontsize=8.5,
                        ha="center", color=INK)  # fmt: skip
        ax.axhline(1, ls="--", lw=0.8, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(tladder, [str(t) for t in tladder])
        ax.minorticks_off()
        ax.set(xlim=(0.85, max(tladder) * 1.25), ylim=(0, 1.15))
        ax.tick_params(labelsize=9.5)
        R._grid(ax)
        ax.set_xlabel("threads per job", fontsize=10)
        if j == 0:
            ax.set_ylabel("cohort throughput\nvs. 1-thread jobs", fontsize=10)
    for ax, letter in ((axs[0, 0], "a"), (axs[-1, 0], "b")):  # the titles carry the machine
        ax.text(-0.42, 1.12, letter, transform=ax.transAxes, fontsize=13, fontweight="bold")
    fig.legend(handles=[Line2D([], [], ls="--", color=INK2, label="linear (ideal / parity)"),
                        Line2D([], [], color=INK, lw=2.2, label="median over tools"),
                        Line2D([], [], color="#bdbdbd", lw=0.8, label="one tool")],
               loc="upper center", ncol=3, fontsize=10, frameon=False)  # fmt: skip
    fig.subplots_adjust(left=0.09, right=0.93, top=1 - 0.45 / fig.get_figheight(), bottom=0.06)
    R._save(fig, out, stem, tab.drop(columns=["finished_at"]))
    return stem


# Scores from a judge applied the same way to every tool: (check, metric keys, title, x label). A
# key without {tool} is the ffs tool's alone (physio has no reference tool, the recording is
# the judge); "cohort:<score>" reads warp_mni's cohort file, which keeps no per-pair scores.
ORACLE = (
    ("warp_pair", ("truth.dice_mean_{tool}",), "Brain to brain (NIREP16)", "label Dice, manual labels"),
    ("warp_pair", ("truth.hd95_mean_{tool}",), "Brain to brain, boundaries", "label HD95 (mm), mean over labels"),
    ("warp_mni", ("cohort:dice",), "Brain to MNI (Mindboggle101)", "pairwise DKT31 Dice in MNI"),
    ("warp_mni", ("cohort:hd95",), "Brain to MNI, boundaries", "pairwise DKT31 HD95 in MNI (mm)"),
    ("segment", ("truth.gm_dice_{tool}", "truth.wm_dice_{tool}"), "Segmentation", "Dice with manual labels"),
    ("physio", ("truth.card_plv",), "Cardiac phase, from BOLD alone", "phase locking with the pulse recording"),
    ("physio", ("truth.resp_plv",), "Respiratory phase, from BOLD alone", "phase locking with the belt"),
    ("blipflip", ("consistency.updown_nrms_{tool}",), "Distortion correction", "corrected up vs down, nRMS"),
    ("moco", ("realdata.motion_r2_{tool}",), "Motion correction", "motion-locked variance left (R²)"),
    ("crossrun", ("consistency.nrms_{tool}",), "Run to run, rigid", "aligned run vs base run, nRMS"),
    ("crossrun_warp", ("consistency.nrms_{tool}",), "Run to run, nonlinear", "warped run vs base run, nRMS"),
    ("crossrun_warp", ("null.disp_rms_{tool}",), "Movement invented where there is none", "mm, two halves of one run"),
    ("locomoco", ("intrinsic.tsnr_median_{tool}",), "Slice-wise motion (locomoco)", "tSNR, brain median"),
    ("allineate", ("truth.edge_r_{tool}",), "EPI to T1", "edge agreement with the T1 (r)"),
    ("melodic", ("reference.matched_r_median_{tool}",), "ICA", "matched |r| with MELODIC, median"),
)  # fmt: skip
# x range per ORACLE panel where the full range hides the comparison: motion R² past 0.6 is
# the same few very short runs for every tool
ORACLE_XLIM = {"Motion correction": (0.0, 0.6)}
BASELINE = {"affine", "raw", "moco", "header"}  # no correction: the floor each tool starts from
ROLE = {"ffs": "#257de0", "reference": "#4d4d4d", "baseline": "#b3b3b3"}


def oracle_table(root: Path, data: dict) -> pd.DataFrame:
    """unit_id, panel, row, role, value for every ORACLE score; warp_mni's cohort adds a
    median and a bad tail per tool: the 5th percentile of Dice, the 95th of HD95."""
    rows = []
    for k, (check, keys, _, _) in enumerate(ORACLE):
        if check not in data:
            continue
        spec, df, _ = data[check]
        if keys[0].startswith("cohort:"):
            score = keys[0].split(":")[1]
            tail = "p05" if score == "dice" else "p95"
            cohs = sorted((Path(root) / "units" / check / "Mindboggle101").glob("cohort_*.json"))
            for tool, sc in (json.loads(cohs[-1].read_text())["scores"] if cohs else {}).items():
                for q, name in (("median", "median"), (tail, "tail")):
                    if sc.get(f"pair_{score}_{q}") is None:
                        continue
                    rows.append({"panel": k, "row": spec.tools.get(tool, tool), "unit_id": name,
                                 "value": sc[f"pair_{score}_{q}"], "role": _role(tool, spec.tools.get(tool, tool))})  # fmt: skip
            continue
        better = {m.key: m for m in spec.metrics}
        phase = dict(zip(df.unit_id, df.phase, strict=True)) if "phase" in df else {}
        label = {}
        if phase:  # each row carries the rate it is judged on: runs whose phase locked on
            right = pd.to_numeric(df.get(keys[0].replace("_plv", "_right")), errors="coerce")
            for has, (name, rank) in PHASE_ROWS.items():
                w = right[df.phase == has].dropna()
                label[has] = (f"{name}\n{w.mean():.0%} of {len(w)} right" if len(w) else name, rank)
        for key in keys:
            d = R.metric_long(df, better[key], spec)
            tissue = (key.split(".")[1].split("_")[0].upper() + ": ") if len(keys) > 1 else ""
            for r in d.to_dict("records"):
                tool = str(r["tool"] or "")
                row, rank = tissue + _short(tool or spec.timing.get("ffs")), 0
                if r["unit_id"] in phase:  # physio: runs given phase images on top
                    row, rank = label[bool(phase[r["unit_id"]])]
                rows.append({"panel": k, "row": row, "rank": rank,
                             "unit_id": r["unit_id"], "value": r["value"], "dataset": r["dataset"],
                             "role": _role(str(r["suffix"]), tool or "ffs_")})  # fmt: skip
    return pd.DataFrame(rows)


PHASE_ROWS = {True: ("with phase", 0), False: ("magnitude only", 1)}


def tag_physio_phase(root: Path, data: dict) -> None:
    """Add physio's ``phase`` column: whether ffs_physio was given the run's phase images
    (it takes them whenever the dataset has one per magnitude echo)."""
    import sqlite3

    if "physio" not in data:
        return
    had: dict = {}
    for _, path in R.worklist_files(root):
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            got = db.execute(
                "SELECT dataset, unit_key, inputs FROM units WHERE check_name = 'physio'"
            ).fetchall()
        except sqlite3.OperationalError:
            got = []
        finally:
            db.close()
        for ds, key, inputs in got:
            had[(ds, key)] = had.get((ds, key), False) or "phase" in (inputs or "")
    df = data["physio"][1]
    df["phase"] = [had.get((d, k), False) for d, k in zip(df.dataset, df.unit_key, strict=True)]


def _role(suffix: str, name: str) -> str:
    return "baseline" if suffix in BASELINE else "ffs" if name.startswith("ffs_") else "reference"


def oracle_panels(data: dict) -> pd.DataFrame:
    """Per ORACLE panel: title, x label with its better-arrow, whether it is a cohort summary,
    and a note drawn in the corner (physio's share of runs right)."""
    rows = []
    for k, (check, keys, title, xlabel) in enumerate(ORACLE):
        if keys[0].startswith("cohort:"):
            lower = keys[0] == "cohort:hd95"
        else:
            m = (
                next((m for m in data[check][0].metrics if m.key == keys[0]), None)
                if check in data
                else None
            )
            lower = m is not None and m.better == "lower"
        note = ""
        if check == "physio" and check in data:  # the rate it is judged on, beside the locking
            col = "truth.card_right" if "card" in keys[0] else "truth.resp_right"
            v = pd.to_numeric(data[check][1].get(col), errors="coerce").dropna()
            # the split rows carry their own rates; the pooled one only when nothing is split
            note = "" if "phase" in data[check][1] else f"{v.mean():.0%} of {len(v)} runs right"
        rows.append({"panel": k, "check": check, "title": title,
                     "xlabel": xlabel + ("  (← better)" if lower else "  (better →)"),
                     "cohort": keys[0].startswith("cohort:"), "note": note,
                     "xmin": ORACLE_XLIM.get(title, (None, None))[0],
                     "xmax": ORACLE_XLIM.get(title, (None, None))[1]})  # fmt: skip
    return pd.DataFrame(rows)


def fig_oracle(orc: pd.DataFrame, panels: pd.DataFrame, out: Path, stem: str, ncol: int = 3) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    nrow = -(-len(panels) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.0, 3.4 * nrow + 0.5), squeeze=False)
    rng = np.random.default_rng(0)
    order = {"baseline": 0, "reference": 1, "ffs": 2}
    import matplotlib as mpl
    from matplotlib.ticker import MaxNLocator

    names = sorted(orc.dataset.dropna().unique()) if "dataset" in orc else []
    cmap = mpl.colormaps["tab20"]  # deliberately many hues: one per dataset, fixed by name
    dcol = {d: mpl.colors.to_hex(cmap(i % 20)) for i, d in enumerate(names)}
    for k, ax in enumerate(axs.flat):
        g = orc[orc.panel == k] if len(orc) else orc
        if g.empty:
            ax.set_visible(False)
            continue
        pm = panels.iloc[k]
        g = g.assign(rank=g["rank"].fillna(0)) if "rank" in g else g.assign(rank=0)
        rows = (g.groupby("row").agg(role=("role", "first"), rank=("rank", "first"))
                .assign(role=lambda d: d.role.map(order)).reset_index()
                .sort_values(["role", "rank", "row"]).row.tolist())  # fmt: skip
        for i, h in enumerate(g[g.row == n] for n in rows):
            col = ROLE[h.role.iloc[0]]
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f1f1f1", lw=0, zorder=0)
            if pm.cohort:  # median dot, whisker out to the bad tail
                med, tail = (
                    float(h.loc[h.unit_id == q, "value"].iloc[0]) for q in ("median", "tail")
                )
                ax.hlines(i, tail, med, color=col, lw=1.2, zorder=3)
                ax.scatter(
                    [med], [i], s=26, color=col, zorder=4, edgecolors="white", linewidths=0.6
                )
            else:  # points by dataset, each in its own strip: a one-dataset failure is one clump
                _dist(
                    ax,
                    h.value.to_numpy(float),
                    i,
                    col,
                    False,
                    1.0,
                    rng,
                    h.dataset.map(dcol).to_numpy(),
                    h.dataset.to_numpy(),
                )
        ax.set_yticks(range(len(rows)), rows, fontsize=9)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        if isinstance(pm.note, str) and pm.note:
            ax.text(0.02, 0.04, pm.note, transform=ax.transAxes, fontsize=8.5, color=INK2)
        ax.set_xlabel(R._wrap(pm.xlabel, 30), fontsize=9.5)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if pd.notna(pm.xmin):
            ax.set_xlim(pm.xmin, pm.xmax)
        R._grid(ax, "x")
        ax.set_title(R._wrap(pm.title, 21), fontsize=10.5, loc="left", fontweight="bold")
    roles = [Line2D([], [], ls="", marker="s", ms=8, color=c, label=n) for n, c in
             (("ffs", ROLE["ffs"]), ("reference tool", ROLE["reference"]),
              ("no correction", ROLE["baseline"]))]  # fmt: skip
    spare = axs.flat[len(panels) :]
    if len(spare):  # the key sits in an empty grid slot, so no strip is reserved above
        spare[0].set_visible(True)
        spare[0].axis("off")
        spare[0].legend(handles=roles, loc="center", fontsize=10, frameon=False)
        fig.tight_layout(w_pad=1.2)
    else:
        fig.legend(handles=roles, loc="upper center", ncol=3, fontsize=10, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()), w_pad=1.2)
    R._save(fig, out, stem, orc)
    return stem


def struggles(par: pd.DataFrame, jud: pd.DataFrame, sp: pd.DataFrame) -> list[dict]:
    """Every shortfall with the units behind it, worst first."""

    def units(d: pd.DataFrame, n: int = 8) -> str:
        s = ", ".join(
            f"{u} ({ds})" for u, ds in zip(d.unit_id.head(n), d.dataset.head(n), strict=True)
        )
        return s + (f" … +{len(d) - n}" if len(d) > n else "")

    out = []
    for _, r in par[par.share < 0.95].sort_values("share").iterrows():
        top = ", ".join(f"{k} ({v})" for k, v in r.bad.dataset.value_counts().head(3).items())
        out.append({"check": r.check, "what": f"{r.label}: {len(r.bad)} of {r.n} units miss "
                    f"(worst {r.bad.value.iloc[0]:.3g}); most from {top}.", "units": units(r.bad)})  # fmt: skip
    for _, r in jud[jud.loss >= 0.2].sort_values("loss", ascending=False).iterrows():
        out.append({"check": r.check, "what": f"{r.label}: the reference is better on {r.loss:.0%} of {r.n} units.",
                    "units": units(r.losers)})  # fmt: skip
    med = sp[sp.ffs_arch.isin(ARCH)].groupby(["pair", "ffs_arch"]).speedup.agg(["median", "size"])
    slow = med[(med["median"] < 1) & (med["size"] >= 3)].sort_values("median")
    if len(slow):
        out.append({"check": "speed", "units": "", "what": "Slower than the reference (median): " + "; ".join(
            f"{_short(p)} on {ARCH[a][0]} {v:.2f}×" for (p, a), v in slow["median"].items())})  # fmt: skip
    return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>fastfuncstuff benchmark</title>
<style>
body{font:17px/1.55 system-ui,sans-serif;color:#191919;max-width:1100px;margin:2em auto;padding:0 1em}
h1{font-size:1.5em;margin-bottom:.1em} h2{font-size:1.15em;margin-top:2em} .sub{color:#666}
.tiles{display:flex;gap:1.4em;flex-wrap:wrap;margin:1.2em 0}
.tiles b{display:block;font-size:1.7em;font-weight:600}.tiles span{color:#666;font-size:.85em}
figure{margin:1em 0}figure img{max-width:100%}figcaption{font-size:.95em;color:#333}
table{border-collapse:collapse;font-size:.92em}td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f6f6f6}td.u{font-family:ui-monospace,monospace;font-size:.9em;color:#555}
</style></head><body>
<h1>fastfuncstuff beside the reference tools</h1>
<div class="sub">Built {{built}} from {{n_sources}} sets of runs. Each unit counts its latest result. Every figure has a PDF and a CSV beside it. <a href="explore.html">Interactive explorer</a>: every unit clickable.</div>
<div class="tiles">{% for v, k in tiles %}<div><b>{{v}}</b><span>{{k}}</span></div>{% endfor %}</div>
<h2>1. Many kinds of data, tested many times</h2>
<figure><img src="{{variety}}.svg"><figcaption>{{caps[0]}}</figcaption></figure>
<h2>2. The same answers, by the reference's measure and by independent ones</h2>
<figure><img src="{{agree}}.svg"><figcaption>{{caps[1]}}</figcaption></figure>
<h3>How close, measure by measure</h3>
<figure><img src="{{accuracy}}.svg"><figcaption>{{caps[7]}}</figcaption></figure>
<table><tr><th>check</th><th>measure</th><th>units</th><th>gate</th><th>inside</th><th>median</th><th>95% of units reach</th><th>worst</th></tr>
{% for g in gates %}<tr>{% for c in g %}<td>{{c}}</td>{% endfor %}</tr>{% endfor %}</table>
<h2>3. What it costs in time</h2>
<figure><img src="{{speed}}.svg"><figcaption>{{caps[2]}}</figcaption></figure>
<h3>Start-up time: ffs_moco against niimath</h3>
<p>{{startup_text}}</p>
<figure><img src="{{startup}}.svg"><figcaption>{{caps[6]}}</figcaption></figure>
<h2>4. Every tool under a judge of its own</h2>
<figure><img src="{{oracle}}.svg"><figcaption>{{caps[4]}}</figcaption></figure>
<h2>5. Every unit, tool by tool</h2>
<figure><img src="{{per_tool}}.svg"><figcaption>{{caps[3]}}</figcaption></figure>
{% if threads %}<h2>6. How to run it: threads or parallel jobs</h2>
<figure><img src="{{threads}}.svg"><figcaption>{{caps[5]}}</figcaption></figure>{% endif %}
<h2>Where ffs differs most, or takes longer</h2>
<table><tr><th>check</th><th>what</th><th>units (id, dataset), worst first</th></tr>
{% for s in struggles %}<tr><td>{{s.check}}</td><td>{{s.what}}</td><td class="u">{{s.units}}</td></tr>{% endfor %}</table>
</body></html>"""


def recorded_seconds(check: str, timings: pd.DataFrame) -> float:
    """Count the common MNI affine once while preserving each end-to-end comparison."""
    total = float(timings.seconds.sum())
    if check != "warp_mni" or timings.empty:
        return total
    key = ["host", "unit_id", "device"]
    affine = timings.loc[timings.side == "ffs_affine", [*key, "seconds"]]
    pipelines = timings.side.isin(["ffs_formwarp", "ffs_qwarp", "ffs_optiwarp_hs", "ref_fireants"])
    shared = timings.loc[pipelines, key].merge(affine, on=key, validate="m:1")
    return total - float(shared.seconds.sum())


def threshold_table(data: dict) -> pd.DataFrame:
    """Every pass line behind fig 1c and fig 2, for writing the text: the headline metric's
    rule, the band graded "just misses", and the judged pairs' tie margins."""
    rows = []
    for check, (spec, _, _) in data.items():
        for m in (m for m in spec.metrics if m.headline):
            if m.kind == "rate":
                rule, band = "right / wrong per unit", "none (a unit is right or wrong)"
            elif m.line is None or m.better == "none":
                continue
            elif m.better == "lower":
                rule, band = f"≤ {m.line:g}", f"≤ {2 * m.line:g}"
            else:
                room = 1 - m.line if m.line < 1 else abs(m.line) * 0.1
                rule, band = f"≥ {m.line:g}", f"≥ {m.line - room:g}"
            rows.append({"check": check, "kind": "parity", "metric": m.label, "pass": rule,
                         "just_misses": band, "about": m.note})  # fmt: skip
        labels = {m.key: m for m in spec.metrics}
        for key, f, r, tie in spec.judged:
            m = labels.get(key)
            rows.append({"check": check, "kind": "judged", "metric": (m.label if m else key),
                         "pass": f"{_short(spec.tools.get(f, f))} not worse than {_short(spec.tools.get(r, r))} by > {tie:g}",
                         "just_misses": f"worse by ≤ {3 * tie:g}" if tie > 0 else "none (tie margin 0)",
                         "about": m.note if m else ""})  # fmt: skip
    return pd.DataFrame(rows)


def _sig(v: float) -> str:
    """Three figures, or for a correlation just under 1 enough digits to tell it from 1."""
    if 0.99 < v < 1:
        return f"{v:.{min(9, 2 - int(np.floor(np.log10(1 - v))))}f}".rstrip("0")
    return f"{v:.3g}"


def gate_rows(gates: pd.DataFrame) -> list[list[str]]:
    """The gate table as text cells; a signed difference shows its 5th to 95th percentile."""

    def f(v: float) -> str:
        return _sig(v) if np.isfinite(v) else ""

    rows = []
    for r in gates.itertuples():
        reach = f"{r.low5:+.3g} to {r.high5:+.3g}" if np.isfinite(r.low5) else f(r.p95)
        inside = f"{r.inside:.1%}" if np.isfinite(r.inside) else ""
        gate = f"{r.gate:g}" if np.isfinite(r.gate) else "none"
        rows.append([r.check, html.escape(r.measure), str(r.n), gate, inside, f(r.median), reach, f(r.worst)])  # fmt: skip
    return rows


def export_figdata(dest: Path, **tables: pd.DataFrame) -> None:
    """Each figure's inputs as CSV, for notebooks/bench_paper_figures.ipynb."""
    dest.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(dest / f"{name}.csv", index=False)


def build_paper(root: Path, out: Path, font_scale: float = 1.0) -> Path:
    import jinja2

    R._style()
    R.FONT_SCALE = font_scale
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        if f.is_file() and f.suffix in (".csv", ".pdf", ".svg", ".html"):
            f.unlink()
    data = load_all(root)
    tag_physio_phase(root, data)
    par, jud, sp = parity_table(data), judged_table(data), speed_table(data)
    acq, cnt, var = variety_tables(root, data)
    size, orc, panels, tab = (
        run_sizes(root, data),
        oracle_table(root, data),
        oracle_panels(data),
        thread_table(root),
    )
    acc = accuracy_table(data)
    export_figdata(out / "figdata", acq=acq, units_per_check=cnt, parity=par.drop(columns="bad"),
                   judged=jud.drop(columns="losers"), speed=sp,
                   run_sizes=size.rename_axis(["check", "unit_id"]).rename("size").reset_index(),
                   oracle=orc, oracle_panels=panels, threads=tab, thresholds=threshold_table(data),
                   accuracy=acc)  # fmt: skip
    from .explorer import build_explorer

    build_explorer(root, data, sp, orc, panels, acq, size, out)
    var["stem"] = fig_variety(acq, cnt, out, "fig1_variety")
    agree = fig_agreement(par, jud, out, "fig2_agreement")
    accuracy = fig_accuracy(acc, out, "fig2s_accuracy")
    gates = gate_table(acc)
    gates.to_csv(out / "gates.csv", index=False)
    speed = fig_speed(sp, out, "fig3_speed")
    startup = fig_startup(sp, size, out, "fig3s_startup")
    oracle = fig_oracle(orc, panels, out, "fig4_oracle")
    per_tool = fig_per_tool(sp, out, "fig5_per_tool")
    threads = fig_threads(tab, out, "fig6_threads")
    a = var["acq"]
    hours = sum(recorded_seconds(c, t) for c, (_, _, t) in data.items()) / 3600
    tiles = [(f"{var['units']:,}", f"units scored, {var['checks']} checks"), (str(var["datasets"]), "datasets"),
             (f"{var['subjects']:,}", "subjects"), (f"{hours:,.0f} h", "recorded tool time"),
             (str(len(a.vendor.dropna().unique())), "scanner vendors")]  # fmt: skip
    fixed = ", ".join(f"{v:.1f} s on the {ARCH[k][0]}" for k, v in startup["fixed"].items())
    bd = BATCH_DEMO
    startup_text = (
        "niimath is a small C program: it starts in milliseconds. Every ffs tool is a Python "
        "process that imports PyTorch, picks a device and, on a GPU, compiles its kernels before the "
        f"first volume moves; fitted against run size, that fixed cost is {fixed}. On the short runs "
        "that fill much of the benchmark (one unit is one run in its own process) the start-up is most "
        "of ffs_moco's time, so niimath finishes them first, and on a CPU the median run too. That is a real "
        "cost: a user correcting one short run waits longer with ffs. The cost is per process, not "
        "per run, and in normal processing it is paid once. ffs_moco -batch (likewise ffs_nwarp, "
        "ffs_allineate and the other batchable tools; ffs_autoproc writes its motion and warp stages "
        f"this way) takes a manifest of runs and corrects them in one process: {bd['runs']} short runs "
        f"took {bd['separate_s']:.1f} s as separate calls and {bd['batch_s']:.1f} s as one batch on the "
        f"{bd['machine']}, {(bd['separate_s'] - bd['batch_s']) / bd['runs']:.1f} s saved per run. "
        "Past the start-up the comparison is the per-volume cost, where ffs is quicker once runs grow "
        "(right side of a)."
    )
    caps = [
        f"<b>a</b> Every functional acquisition benchmarked ({len(a)} from {a.dataset.nunique()} datasets): "
        f"TR {a.tr_s.min():g}–{a.tr_s.max():g} s, voxels {a.voxel_mm3.min():.2g}–{a.voxel_mm3.max():.3g} mm³; "
        "marker size grows with the units drawn from the dataset. <b>b</b> The same acquisitions by how much "
        "one run holds. <b>c</b> Units (a run, a session or a subject pair, scored against the reference) "
        "per check, each by its latest result.",
        "<b>a</b> Share of units where ffs matches the reference within the tolerance in each row (the "
        "check's own line). Red: below 95% (dashed). † most runs unverified: tool code changed since, "
        "results version held. <b>b</b> Where a judge scores every tool the same way (manual labels, "
        "the tissue judge, agreement of a corrected blip-up/down pair, motion-locked variance left, "
        "MELODIC against itself), the share of units where ffs is better, tied or worse.",
        "<b>a</b> Speed-up of every unit (points) per comparison and hardware class; boxes span the "
        "interquartile range with the median marked, whiskers the 5th to 95th percentile. The "
        "reference runs on the same host's processor, "
        "so a GPU point is ffs on the graphics card against the reference on the processor; only FireANTs "
        "uses CUDA itself. Each check's longest-running comparison plus every one "
        "against niimath or ANTs; fewer than three units on a machine are left out. ffs_moco against "
        "niimath has its own section below (start-up time). <b>b</b> Median time per unit of each check's headline comparison, by tool family: colour is the "
        "tool, shape the machine; diagonals mark 1×, 10×, 100×. A speed-up matters where the reference "
        "takes minutes, not where both finish in seconds.",
        "Figure 3b unit by unit: ffs time against the reference's for every unit, one panel per comparison "
        "(bold: niimath, ANTs), each on its own scale; colour and shape are the machine, diagonals 1×, 10×, "
        "100×. Points further right are bigger jobs, so a cloud that bends towards the diagonal is a "
        "speed-up that shrinks with size, one that bends away a speed-up that grows.",
        "Scores from a judge applied the same way to every tool, every unit a point (boxes: interquartile range "
        "and median, whiskers 5th to 95th percentile). Blue ffs, dark gray the reference tools, light "
        "gray no correction (affine only, raw data, headers). Brain to MNI: the Mindboggle101 cohort "
        "keeps only summaries, the median pairwise Dice or HD95 (dot) and its worst 5% (whisker: the 5th percentile of Dice, the 95th of HD95). HD95 is the 95th-percentile distance between matching label boundaries, in mm. Physio: "
        "ffs_physio finds the cardiac and respiratory phase from the BOLD data alone; the recording "
        "judges it, and the share of runs whose rate is right is printed beside it.",
        "<b>a</b> Speed-up of one job over its own 1-thread time (median unit per tool), by tool "
        "family and machine; dashed, the linear ideal. Every tool falls away from it, most by 8 to 16 "
        "threads, and a few (blipflip, fc) slow down past that. <b>b</b> The cohort view: the "
        "machine's cores split into jobs of that many threads, all running at once, as a share of the "
        "throughput of 1-thread jobs (gray, one tool; black, the median). Many narrow jobs beat one "
        "wide job on every machine. Sweeps ran on the code of 2026-12-04/05 and are not yet filtered "
        "by tool version.",
        "ffs_moco against niimath -moco, quintile medians of run size per machine. <b>a</b> The "
        "speed-up crosses 1× where ffs's per-volume advantage pays back its start-up. <b>b</b> Seconds "
        "per run, ffs solid and niimath dashed: ffs's floor is its start-up, niimath's line falls to "
        "fractions of a second.",
        "Every unit's distance from the reference tool, one panel per comparison, a row per machine "
        "(boxes: interquartile range and median, whiskers 5th to 95th percentile). Dashed red, the "
        "gate; shaded, outside it. Correlations and overlaps are spaced by what they lack to 1. "
        "Panels without a gate are there to be read, not passed: two sound warps or fields can "
        "differ, so those tools are also scored by judges of their own (labels, up against down).",
    ]
    page = jinja2.Template(PAGE).render(
        built=time.strftime("%Y-%m-%d %H:%M"), n_sources=len(R.worklist_files(root)),
        tiles=tiles, variety=var["stem"], agree=agree, speed=speed, startup=startup["stem"],
        startup_text=startup_text, per_tool=per_tool, oracle=oracle, threads=threads, caps=caps,
        struggles=struggles(par, jud, sp), accuracy=accuracy, gates=gate_rows(gates),
    )  # fmt: skip
    (out / "index.html").write_text(page)
    return out / "index.html"
