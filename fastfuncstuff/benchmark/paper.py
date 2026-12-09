"""The short benchmark report: three figures and a table that tell the paper's story.

``work -report`` draws every metric of every check (hundreds of figures, the dev view).
This draws the argument instead, from the same fresh runs (:func:`report.load_check`):

1. data variety and how much was tested (acquisition space, run sizes, units per check);
2. agreement: parity with each reference tool within a stated tolerance, and ffs against
   the reference on judges independent of both (manual labels, tissue contrast,
   consistency of a corrected pair);
3. speed against each reference, per hardware class, with the fast modern tools
   (niimath, ANTs) on top;

plus the places where ffs still struggles, listed by unit. Every tolerance is written in
the figure's own row label, so a reader sees what "matches" means for each check.
"""

from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import report as R

# Categorical slots validated all-pairs (light surface, CVD and normal vision); below 3:1
# contrast for slots 2-3, so every mark also carries a distinct marker and a legend.
ARCH_CLASSES = {
    "EPYC 9555 (CPU)": ("server CPU (EPYC 9555)", "#257de0", "s"),
    "RTX 5070 Ti (CUDA)": ("consumer GPU (RTX 5070 Ti)", "#f47230", "o"),
    "Apple M4 Max (MPS)": ("laptop GPU (Apple M4 Max)", "#00b894", "D"),
}
WIN, TIE, LOSS = "#2370cd", "#c9c9c9", "#ec4647"  # diverging pair, neutral midpoint
INK, INK2 = "#191919", "#666666"
FIELD_RAMP = {"3 T": "#84b9f3", "7 T": "#2370cd", "≥ 9.4 T": "#0e3d7e"}  # ordinal blue


@dataclass(frozen=True)
class Parity:
    check: str
    key: str
    op: str  # "<=" | ">="
    tol: float
    label: str  # what is compared, and the tolerance in words


# The spec's own line where it has one; otherwise the tolerance is stated in the label.
PARITY = (
    Parity("moco", "reference.aff12_max_trans_mm", "<=", 0.5, "ffs_moco vs 3dvolreg: translation within 0.5 mm"),
    Parity("slicetime", "reference.median_r", ">=", 0.999, "ffs_slicetime vs 3dTshift: median voxel r ≥ 0.999"),
    Parity("reml", "reference.reml_tstat_min_r", ">=", 0.99, "ffs_reml vs 3dREMLfit: t maps r ≥ 0.99 (worst condition)"),
    Parity("deconvolve", "reference.iresp_temporal_r_median", ">=", 0.95, "ffs_deconvolve vs 3dDeconvolve: HRF r ≥ 0.95"),
    Parity("tproject", "reference.voxel_r_p01", ">=", 0.999, "ffs_util_tproject vs 3dTproject: 1st-percentile voxel r ≥ 0.999"),
    Parity("nwarp", "reference.wsinc5_4d_r", ">=", 0.999, "ffs_nwarp vs 3dNwarpApply: 4D chain r ≥ 0.999"),
    Parity("fc", "reference.fz_max_abs_diff", "<=", 1e-3, "ffs_fc vs 3dNetCorr: every Fisher z within 0.001"),
    Parity("group", "reference.twosamp_t_max_diff", "<=", 1e-4, "ffs_group vs 3dttest++: every t within 1e-4"),
    Parity("fwhm", "reference.acf_fwhm_rel_diff", "<=", 0.05, "ffs_util_fwhm vs 3dFWHMx: ACF FWHM within 5%"),
    Parity("clustsim", "reference.nn1_bisided_rel_diff_med", "<=", 0.05, "ffs_clustsim vs 3dClustSim: cluster thresholds within 5%"),
    Parity("localacf", "reference.fwhm_med_abs_diff_mm", "<=", 0.25, "ffs_util_localstat vs 3dLocalACF: local FWHM within 0.25 mm"),
    Parity("nordic", "reference.ts_median_r", ">=", 0.98, "ffs_nordic vs NIFTI_NORDIC: denoised series r ≥ 0.98"),
    Parity("segment", "reference.gm_dice", ">=", 0.95, "ffs_segment vs SPM25: GM Dice ≥ 0.95"),
    Parity("pyrf", "reference.ffs_worse_core", "<=", 0.05, "ffs_pyrf vs analyzePRF: ≤ 5% of voxels worse by 0.5 R² points"),
    Parity("glmsingle", "reference.beta_spatial_r_d", ">=", 0.95, "ffs_single vs GLMsingle: type-D betas r ≥ 0.95"),
)  # fmt: skip


@dataclass(frozen=True)
class Judged:
    check: str
    metric: str  # with {tool}
    ffs: str
    ref: str
    better: str  # higher | lower
    tie: float  # |difference| counted as a tie; relative when ``rel``
    label: str
    rel: bool = False


JUDGED = (
    Judged("allineate", "truth.aligned_{tool}", "ffs", "ref", "higher", 0.0, "EPI → T1: aligned by the tissue judge, vs align_epi_anat.py"),
    Judged("bbr", "truth.wm_contrast_{tool}", "ffs", "ref", "higher", 0.01, "EPI → T1 refinement: GM–WM contrast, ffs_bbr vs FSL epi_reg"),
    Judged("segment", "truth.gm_dice_{tool}", "ffs", "ref", "higher", 0.01, "Segmentation: GM Dice with manual labels, vs SPM25"),
    Judged("warp_pair", "truth.dice_mean_{tool}", "formwarp", "ants", "higher", 0.005, "Brain to brain: label Dice, ffs_formwarp vs ANTs SyN"),
    Judged("warp_pair", "truth.dice_mean_{tool}", "optiwarp_hs", "ants", "higher", 0.005, "Brain to brain: label Dice, ffs_optiwarp (hs) vs ANTs SyN"),
    Judged("moco", "realdata.motion_r2_{tool}", "ffs", "mcflirt", "lower", 0.002, "Motion correction: motion-locked variance left, vs mcflirt"),
    Judged("moco", "realdata.motion_r2_{tool}", "ffs", "volreg", "lower", 0.002, "Motion correction: motion-locked variance left, vs 3dvolreg"),
    Judged("blipflip", "consistency.updown_nrms_{tool}", "ffs_workhard", "topup", "lower", 0.005, "Distortion: corrected blip-up vs blip-down mismatch, vs topup"),
    Judged("locomoco", "intrinsic.tsnr_median_{tool}", "ffs", "ants", "higher", 0.01, "Within-volume motion: tSNR, ffs_locomoco vs ANTs per volume", rel=True),
    Judged("melodic", "reference.matched_r_median_{tool}", "ffs", "ref_repeat", "higher", 0.01, "ICA: agreement with MELODIC, vs MELODIC run twice"),
)  # fmt: skip

# (check, pair as report.speedups names it, group). Group 0: the fast modern tools.
SPEED_ROWS = (
    ("moco", "ffs_moco vs niimath -moco", 0),
    ("allineate", "ffs_allineate vs niimath -allineate", 0),
    ("warp_pair", "ffs_formwarp vs ANTs SyN", 0),
    ("warp_mni", "ffs_formwarp vs ANTs SyN", 0),
    ("locomoco", "ffs_locomoco vs ANTs per volume", 0),
    ("moco", "ffs_moco vs 3dvolreg", 1),
    ("moco", "ffs_moco vs mcflirt", 1),
    ("slicetime", "ffs_slicetime vs 3dTshift", 1),
    ("blipflip", "ffs_blipflip (default) vs topup", 1),
    ("allineate", "ffs_allineate vs align_epi_anat.py", 1),
    ("bbr", "ffs_bbr (wm) vs FSL epi_reg", 1),
    ("warp_mni", "ffs_formwarp vs @SSwarper", 1),
    ("nwarp", "ffs_nwarp (4D wsinc5) vs 3dNwarpApply (4D wsinc5)", 1),
    ("tproject", "ffs_util_tproject vs 3dTproject", 1),
    ("reml", "ffs_reml vs 3dREMLfit", 1),
    ("deconvolve", "ffs_deconvolve (TENT) vs 3dDeconvolve (TENT)", 1),
    ("fc", "ffs_fc (parity) vs 3dNetCorr", 1),
    ("group", "ffs_group -clustsim vs 3dttest++ -Clustsim", 1),
    ("fwhm", "ffs_util_fwhm vs 3dFWHMx", 1),
    ("clustsim", "ffs_clustsim vs 3dClustSim", 1),
    ("localacf", "ffs_util_localstat vs 3dLocalACF", 1),
    ("melodic", "ffs_ica vs MELODIC", 1),
    ("segment", "ffs_segment vs SPM25", 1),
    ("nordic", "ffs_nordic vs NIFTI_NORDIC", 1),
    ("glmsingle", "ffs_single (all) vs GLMsingle (all)", 1),
    ("pyrf", "ffs_pyrf (parity) vs analyzePRF", 1),
)


def _num(df: pd.DataFrame, key: str) -> pd.Series:
    return pd.to_numeric(df[key], errors="coerce") if key in df else pd.Series(dtype=float)


def _passes(v: pd.Series, op: str, tol: float) -> pd.Series:
    return v <= tol if op == "<=" else v >= tol


def load_all(root: Path) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    from .checks import CHECKS

    out = {}
    for name, c in CHECKS.items():
        spec = getattr(c, "report", None)
        if spec is not None:
            out[name] = R.load_check(
                root, name, spec.code, False, tuple(spec.references), spec.since
            )
    return out


def parity_table(data) -> pd.DataFrame:
    rows = []
    for p in PARITY:
        df = data.get(p.check, (None, pd.DataFrame(), None))[1]
        v = _num(df, p.key).dropna() if len(df) else pd.Series(dtype=float)
        ok = _passes(v, p.op, p.tol)
        rows.append({
            "check": p.check, "label": p.label, "n": len(v),
            "datasets": df.loc[v.index, "dataset"].nunique() if len(v) else 0,
            "share": float(ok.mean()) if len(v) else np.nan,
            "median": float(v.median()) if len(v) else np.nan,
            "unverified": float(df.loc[v.index, "unverified"].mean()) if len(v) else np.nan,
        })  # fmt: skip
    # physio has no reference tool: the recording is the truth
    df = data.get("physio", (None, pd.DataFrame(), None))[1]
    if len(df):
        scored = df[_num(df, "truth.card_unscored") == 0]
        v = _num(scored, "truth.card_right")
        rows.append({
            "check": "physio", "label": "ffs_physio vs the recording: cardiac rate right",
            "n": len(v), "datasets": scored.dataset.nunique(), "share": float(v.mean()),
            "median": float(v.median()), "unverified": float(scored.unverified.mean()),
        })  # fmt: skip
    return pd.DataFrame(rows)


def judged_table(data) -> pd.DataFrame:
    rows = []
    for j in JUDGED:
        df = data.get(j.check, (None, pd.DataFrame(), None))[1]
        a, b = _num(df, j.metric.format(tool=j.ffs)), _num(df, j.metric.format(tool=j.ref))
        if a.empty or b.empty:
            continue
        m = a.notna() & b.notna()
        a, b = a[m], b[m]
        diff = (a - b) if j.better == "higher" else (b - a)
        scale = b.abs() if j.rel else 1.0
        tie = diff.abs() <= j.tie * scale
        win, loss = (diff > 0) & ~tie, (diff < 0) & ~tie
        rows.append({
            "check": j.check, "label": j.label, "n": int(m.sum()),
            "datasets": df.loc[m[m].index, "dataset"].nunique(),
            "win": float(win.mean()), "tie": float(tie.mean()), "loss": float(loss.mean()),
            "ffs_median": float(a.median()), "ref_median": float(b.median()),
        })  # fmt: skip
    return pd.DataFrame(rows)


def speed_table(data) -> pd.DataFrame:
    from .checks import CHECKS

    rows = []
    for check, pair, group in SPEED_ROWS:
        if check not in data or data[check][2] is None or data[check][2].empty:
            continue
        sp = R.speedups(data[check][2], getattr(CHECKS[check], "report"))  # noqa: B009
        if sp.empty:
            continue
        sp = sp[~sp.get("estimated", pd.Series(False, index=sp.index)).fillna(False).astype(bool)]
        sp = sp[sp.pair == pair]
        for arch, g in sp.groupby("ffs_arch"):
            if arch not in ARCH_CLASSES or len(g) < 3:
                continue
            rows.append({
                "check": check, "pair": pair, "group": group, "arch": arch, "n": len(g),
                "speedup": float(g.speedup.median()),
                "lo": float(g.speedup.quantile(0.25)), "hi": float(g.speedup.quantile(0.75)),
                "ffs_s": float(g.ffs_s.median()), "ref_s": float(g.ref_s.median()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def _manifest_rows(root: Path, datasets: set[str]) -> pd.DataFrame:
    import yaml

    rows = []
    for ds in sorted(datasets):
        mp = Path(root) / "manifests" / f"{ds}.yaml"
        if not mp.is_file():
            continue
        m = yaml.safe_load(mp.read_text()) or {}
        offers = set(m.get("offers") or [])
        for a in m.get("acquisitions") or []:
            if a.get("suffix") not in (None, "bold", "cbv", "vaso") or not a.get("tr_s"):
                continue
            vox = a.get("voxel_mm") or []
            mat = a.get("matrix") or []
            rows.append({
                "dataset": ds, "private": bool((m.get("source") or {}).get("private")),
                "tr_s": float(a["tr_s"]),
                "voxel_mm3": float(np.prod(vox)) if len(vox) == 3 else np.nan,
                "field_T": float(a["field_T"]) if a.get("field_T") else np.nan,
                "vendor": a.get("manufacturer") or "?",
                "n_vols": float(a["n_vols"]) if a.get("n_vols") else np.nan,
                "n_vox": float(np.prod(mat)) if len(mat) == 3 else np.nan,
                "echoes": len(a.get("te_ms") or [1]),
                "kind": "VASO" if "vaso" in offers and "vaso" in str(a.get("id", "")).lower()
                else "multi-echo" if len(a.get("te_ms") or [1]) > 1
                else "3D EPI" if a.get("acq_type") == "3D" else "2D EPI",
                "subjects": int(m.get("n_subjects") or 0),
            })  # fmt: skip
    return pd.DataFrame(rows)


def _field_bin(t: float) -> str | None:
    if t != t:
        return None
    return "≥ 9.4 T" if t >= 9 else "7 T" if t >= 6 else "3 T"


def fig_variety(root: Path, data, out: Path, stem: str) -> dict:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    units = {c: v[1] for c, v in data.items() if len(v[1])}
    per_ds: dict[str, int] = {}
    for df in units.values():
        for ds, n in df.dataset.value_counts().items():
            per_ds[ds] = per_ds.get(ds, 0) + int(n)
    acq = _manifest_rows(root, set(per_ds))
    # one point per dataset acquisition actually distinct in (TR, voxel)
    acq = acq.dropna(subset=["tr_s", "voxel_mm3"]).drop_duplicates(["dataset", "tr_s", "voxel_mm3"])
    acq["field"] = acq.field_T.map(_field_bin)
    acq["units"] = acq.dataset.map(per_ds).fillna(1)

    fig = plt.figure(figsize=(10.4, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.05], wspace=0.42)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    markers = {"2D EPI": "o", "multi-echo": "s", "3D EPI": "^", "VASO": "D"}
    for (field, kind), g in acq.groupby([acq.field.fillna("?"), "kind"]):  # ty: ignore[not-iterable]
        kw = dict(c=FIELD_RAMP.get(field, "#9c9c9c"), marker=markers.get(kind, "o"),
                  edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)  # fmt: skip
        ax_a.scatter(g.voxel_mm3, g.tr_s, s=14 + 3.5 * np.sqrt(g.units), **kw)
        gb = g.dropna(subset=["n_vols", "n_vox"])
        ax_b.scatter(gb.n_vox, gb.n_vols, s=14 + 3.5 * np.sqrt(gb.units), **kw)
    ax_a.set(xscale="log", yscale="log", xlabel="voxel volume (mm³)", ylabel="TR (s)")
    ax_b.set(xscale="log", yscale="log", xlabel="voxels per volume", ylabel="volumes per run")
    for ax in (ax_a, ax_b):
        R._grid(ax)
        ax.tick_params(labelsize=7)
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax_a.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.set_title("a  Acquisition space", loc="left", fontsize=9, fontweight="bold")
    ax_b.set_title("b  Run size", loc="left", fontsize=9, fontweight="bold")
    fields = [Line2D([], [], ls="", marker="o", ms=5, color=c, label=k) for k, c in FIELD_RAMP.items()
              if k in set(acq.field)]  # fmt: skip
    if acq.field.isna().any():
        fields.append(
            Line2D([], [], ls="", marker="o", ms=5, color="#9c9c9c", label="not recorded")
        )
    kinds = [Line2D([], [], ls="", marker=mk, ms=5, color=INK2, label=k) for k, mk in markers.items()
             if k in set(acq.kind)]  # fmt: skip
    leg = ax_a.legend(handles=fields, loc="lower left", fontsize=6.5, handletextpad=0.2,
                      borderaxespad=0.2, title="field", title_fontsize=6.5)  # fmt: skip
    ax_a.add_artist(leg)
    ax_b.legend(handles=kinds, loc="lower left", fontsize=6.5, handletextpad=0.2,
                borderaxespad=0.2, title="acquisition", title_fontsize=6.5)  # fmt: skip

    # c: how much was tested, per check
    cnt = pd.DataFrame([
        {"check": c, "units": len(df), "datasets": df.dataset.nunique(),
         "unverified": int(df.unverified.sum())} for c, df in units.items()
    ]).sort_values("units")  # fmt: skip
    y = np.arange(len(cnt))
    ax_c.barh(y, cnt.units, color="#2370cd", height=0.62, zorder=2)
    for yi, (_, r) in zip(y, cnt.iterrows(), strict=True):
        ax_c.text(r.units * 1.08, yi, f"{r.units}  ·  {r.datasets} ds", va="center", fontsize=6,
                  color=INK2)  # fmt: skip
    ax_c.set_yticks(y, cnt.check, fontsize=6.5)
    ax_c.set_xscale("log")
    ax_c.set_xlim(8, cnt.units.max() * 6)
    ax_c.set_xlabel("units scored on current code (log)", fontsize=8)
    ax_c.tick_params(axis="x", labelsize=7)
    R._grid(ax_c, "x")
    ax_c.set_title("c  Units tested, per check", loc="left", fontsize=9, fontweight="bold")
    stem = R._save(fig, out, stem, acq)
    cnt.to_csv(out / f"{stem}_units.csv", index=False)
    subjects = set()
    for df in units.values():
        for ds, key in zip(df.dataset, df.unit_key, strict=True):
            try:
                k = json.loads(key) if isinstance(key, str) else {}
            except ValueError:
                k = {}
            subjects.add((ds, k.get("sub") or k.get("subject") or key))
    return {
        "stem": stem, "acq": acq, "units": int(cnt.units.sum()), "checks": len(cnt),
        "datasets": len(per_ds), "subjects": len(subjects),
        "vendors": sorted(set(acq.vendor) - {"?"}),
        "tr": (acq.tr_s.min(), acq.tr_s.max()), "vox": (acq.voxel_mm3.min(), acq.voxel_mm3.max()),
        "fields": sorted(acq.field_T.dropna().unique()),
    }  # fmt: skip


def fig_agreement(par: pd.DataFrame, jud: pd.DataFrame, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt

    par = par[par.n > 0].sort_values("share")
    jud = jud.assign(score=jud.win - jud.loss).sort_values("score")
    h = max(len(par), len(jud) * 1.25) * 0.27 + 1.2
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.2, h), gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 1.15}
    )
    y = np.arange(len(par))
    ax_a.hlines(y, 0, par.share * 100, color="#9dc8f7", lw=2.2, zorder=2)
    ax_a.scatter(par.share * 100, y, s=34, color="#2370cd", zorder=3, edgecolors="white", lw=0.6)
    for yi, (_, r) in zip(y, par.iterrows(), strict=True):
        flag = " †" if r.unverified > 0.5 else ""
        ax_a.text(103, yi, f"{r.share * 100:.0f}%  n={r.n}{flag}", va="center", fontsize=6.3,
                  color=INK if r.share >= 0.95 else "#b3261e")  # fmt: skip
    ax_a.set_yticks(y, [R._wrap(s, 46) for s in par.label], fontsize=6.3)
    ax_a.set_xlim(0, 100)
    ax_a.axvline(95, color=INK2, lw=0.6, ls=(0, (3, 3)), zorder=1)
    ax_a.set_xlabel("units within the stated tolerance (%)", fontsize=8)
    ax_a.tick_params(axis="x", labelsize=7)
    R._grid(ax_a, "x")
    ax_a.set_title("a  Parity with the reference tool", loc="left", fontsize=9, fontweight="bold")

    y = np.arange(len(jud))
    left = -jud.loss - jud.tie / 2
    for col, start, width in (
        (LOSS, left, jud.loss), (TIE, -jud.tie / 2, jud.tie), (WIN, jud.tie / 2, jud.win),
    ):  # fmt: skip
        ax_b.barh(y, width * 100, left=start * 100, color=col, height=0.62,
                  edgecolor="white", linewidth=1.0, zorder=2)  # fmt: skip
    for yi, (_, r) in zip(y, jud.iterrows(), strict=True):
        ax_b.text(102, yi, f"n={r.n}", va="center", fontsize=6.3, color=INK2)
        for val, x in ((r.loss, -(r.tie / 2 + r.loss / 2)), (r.win, r.tie / 2 + r.win / 2)):
            if val >= 0.12:
                ax_b.text(x * 100, yi, f"{val * 100:.0f}", ha="center", va="center", fontsize=6,
                          color="white")  # fmt: skip
    ax_b.axvline(0, color=INK, lw=0.6, zorder=3)
    ax_b.set_yticks(y, [R._wrap(s, 44) for s in jud.label], fontsize=6.3)
    ax_b.set_xlim(-100, 100)
    ax_b.set_xticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
    ax_b.tick_params(axis="x", labelsize=7)
    ax_b.set_xlabel("units (%):  ← reference better    ffs better →", fontsize=8)
    R._grid(ax_b, "x")
    from matplotlib.patches import Patch

    ax_b.legend(handles=[Patch(color=LOSS, label="reference better"), Patch(color=TIE, label="tie"),
                         Patch(color=WIN, label="ffs better")],
                loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=6.5,
                handlelength=1.0, columnspacing=0.8)  # fmt: skip
    ax_b.set_title("b  Judged independently of both tools", loc="left", fontsize=9,
                   fontweight="bold")  # fmt: skip
    R._save(fig, out, stem, pd.concat([par.assign(panel="a"), jud.assign(panel="b")]))
    return stem


def _pair_label(check: str, pair: str) -> str:
    return pair.replace(" (4D wsinc5)", "").replace(" (TENT)", "").replace(" (parity)", "").replace(
        "(all)", ""
    ).replace("  ", " ").strip() + ("  (to MNI)" if check == "warp_mni" else "  (brain to brain)"
                                    if check == "warp_pair" else "")  # fmt: skip


def fig_speed(sp: pd.DataFrame, out: Path, stem: str) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = []
    for check, pair, group in SPEED_ROWS:
        if ((sp.check == check) & (sp.pair == pair)).any():
            rows.append((check, pair, group))
    gap = 0.9
    ypos, labels, y = {}, [], 0.0
    for i, (check, pair, group) in enumerate(rows):
        if i and group != rows[i - 1][2]:
            y += gap
        ypos[(check, pair)] = y
        labels.append((y, _pair_label(check, pair), group))
        y += 1
    fig, ax = plt.subplots(figsize=(7.4, 0.25 * y + 1.4))
    offs = {a: (k - 1) * 0.22 for k, a in enumerate(ARCH_CLASSES)}
    for _, r in sp.iterrows():
        if (r.check, r.pair) not in ypos:
            continue
        _, col, mk = ARCH_CLASSES[r.arch]
        yy = ypos[(r.check, r.pair)] + offs[r.arch]
        ax.hlines(yy, r.lo, r.hi, color=col, lw=1.2, alpha=0.6, zorder=2)
        ax.scatter(r.speedup, yy, color=col, marker=mk, s=26, edgecolors="white", lw=0.5, zorder=3)
    ax.axvline(1, color=INK, lw=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_yticks([t[0] for t in labels], [t[1] for t in labels], fontsize=6.6)
    for t, (_, _, g) in zip(ax.get_yticklabels(), labels, strict=True):
        t.set_fontweight("bold" if g == 0 else "normal")
    ax.invert_yaxis()
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_xlabel("speed-up, reference time / ffs time on the same unit and host (median, IQR)",
                  fontsize=7.5)  # fmt: skip
    ax.tick_params(axis="x", labelsize=7)
    R._grid(ax, "x")
    lo = min(0.25, sp.lo.min() * 0.8)
    ax.set_xlim(lo, max(sp.hi.max() * 1.3, 200))
    ax.text(lo * 1.05, -0.9, "ffs slower", fontsize=6.5, color=INK2, ha="left")
    ax.text(1.08, -0.9, "ffs faster →", fontsize=6.5, color=INK2, ha="left")
    first_classic = next((t[0] for t in labels if t[2] == 1), None)
    if first_classic is not None:
        ax.text(ax.get_xlim()[1], first_classic - 0.75, "established references ", fontsize=6.5,
                color=INK2, ha="right", va="bottom", style="italic")  # fmt: skip
        ax.text(ax.get_xlim()[1], labels[0][0] - 0.75, "fast modern tools ", fontsize=6.5,
                color=INK2, ha="right", va="bottom", style="italic")  # fmt: skip
    ax.legend(handles=[Line2D([], [], ls="", marker=mk, color=c, ms=5, label=n)
                       for n, c, mk in ARCH_CLASSES.values()],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.5)  # fmt: skip
    R._save(fig, out, stem, sp)
    return stem


def struggles(data, sp: pd.DataFrame) -> list[dict]:
    """Where ffs still struggles: each entry names the units, so it can be chased."""

    def units(df, mask, n=6, key=None):
        d = df[mask]
        if key is not None:
            d = d.assign(_v=_num(d, key)).sort_values("_v")
        return ", ".join(f"{u} ({ds})" for u, ds in zip(d.unit_id.head(n), d.dataset.head(n), strict=True)) + (
            f" … +{len(d) - n}" if len(d) > n else ""
        )  # fmt: skip

    out = []

    def add(area, what, df=None, mask=None, key=None, asc=True):
        if df is not None and mask is not None and not mask.any():
            return
        u = ""
        if df is not None and mask is not None:
            d = (
                df[mask]
                .assign(_v=_num(df[mask], key) if key else 0)
                .sort_values("_v", ascending=asc)
            )
            top = d.dataset.value_counts().head(3)
            u = units(d, pd.Series(True, index=d.index))
            what += f" Most from {', '.join(f'{k} ({v})' for k, v in top.items())}."
        out.append({"area": area, "what": what, "units": u})

    g = lambda c: data.get(c, (None, pd.DataFrame(), None))[1]  # noqa: E731
    df = g("bbr")
    if len(df):
        a, r = _num(df, "truth.wm_contrast_ffs"), _num(df, "truth.wm_contrast_ref")
        add("bbr", f"ffs_bbr's GM–WM contrast trails FSL epi_reg (median {a.median():.3f} vs "
            f"{r.median():.3f}); worse by > 0.01 on {((r - a) > 0.01).mean():.0%} of {len(df)} units, "
            f"and -target wm+tissue is worse still (aligned {_num(df, 'truth.aligned_ffs_tissue').mean():.0%} "
            f"vs epi_reg {_num(df, 'truth.aligned_ref').mean():.0%}).",
            df, (r - a) > 0.03, None)  # fmt: skip
    df = g("physio")
    if len(df):
        w = _num(df, "truth.card_wrong") > 0
        add("physio", f"Cardiac rate confidently wrong on {w.mean():.1%} of {len(df)} runs; "
            f"respiration locked on {_num(df, 'truth.resp_right').mean():.0%} of runs with a readable belt.",
            df, w)  # fmt: skip
    df = g("tproject")
    if len(df):
        v = _num(df, "reference.voxel_r_p01")
        add("tproject", f"1st-percentile voxel r below 0.999 on {(v < 0.999).mean():.0%} of {len(df)} units "
            f"(median {v.median():.4f}, worst {v.min():.3f}): a tail of voxels differs from 3dTproject.",
            df, v < 0.99, "reference.voxel_r_p01")  # fmt: skip
    df = g("blipflip")
    if len(df):
        v = _num(df, "reference.field_r_workhard")
        add("blipflip", f"Field r with topup is only {v.median():.2f} median (worst {v.min():.2f}), although the "
            "corrected pair agrees better than topup's: the two fields differ where the data cannot tell.",
            df, v < 0.7, "reference.field_r_workhard")  # fmt: skip
    df = g("locomoco")
    if len(df):
        v = _num(df, "agreement.ts_r_median")
        add("locomoco", f"Corrected series r with ANTs median {v.median():.2f}, worst {v.min():.2f} "
            f"(28 units; tSNR is higher than ANTs's on most).", df, v < 0.8, "agreement.ts_r_median")  # fmt: skip
    df = g("deconvolve")
    if len(df):
        v = _num(df, "reference.iresp_nrms_max")
        add("deconvolve", f"HRF NRMS above 5% on {(v > 0.05).mean():.0%} of {len(df)} units; one unit's HRF "
            f"r is {_num(df, 'reference.iresp_temporal_r_median').min():.2f}.",
            df, v > 0.05, "reference.iresp_nrms_max", asc=False)  # fmt: skip
    df = g("allineate")
    if len(df):
        f_, r_ = _num(df, "truth.aligned_ffs"), _num(df, "truth.aligned_ref")
        add("allineate", f"Not aligned by the tissue judge on {(f_ == 0).mean():.0%} of {len(df)} units "
            f"(align_epi_anat.py {(r_ == 0).mean():.0%}); ffs fails where the reference succeeds on "
            f"{((f_ == 0) & (r_ == 1)).sum()}.", df, (f_ == 0) & (r_ == 1))  # fmt: skip
    df = g("group")
    if len(df):
        v = _num(df, "reference.clustsim_nn1_bisided_rel_diff_med")
        add("group", f"Permutation ClustSim thresholds differ from 3dttest++'s by {v.median():.1%} median "
            f"(worst {v.max():.1%}); the t maps themselves match.", df, v > 0.05,
            "reference.clustsim_nn1_bisided_rel_diff_med", asc=False)  # fmt: skip
    df = g("pyrf")
    if len(df):
        v = _num(df, "reference.ffs_worse_core")
        add("pyrf", "One subject (ds004496 sub-06) has 26% of core voxels worse by 0.5 R² points: different "
            "local minima on a weak subject. Elsewhere ffs reaches the exponent bound more often than "
            "analyzePRF, with the better fit there; pRF size is ill-determined at that bound in both.",
            df, v > 0.05, "reference.ffs_worse_core", asc=False)  # fmt: skip
    df = g("nordic")
    if len(df):
        v = _num(df, "reference.ts_median_r")
        add("nordic", f"Denoised series r with MATLAB below 0.98 on {(v < 0.98).sum()} of {len(df)} datasets "
            f"(worst {v.min():.3f}) while the g-factor maps agree (r ≥ {_num(df, 'reference.gfactor_r').min():.3f}).",
            df, v < 0.98, "reference.ts_median_r")  # fmt: skip
    df = g("segment")
    if len(df):
        v = _num(df, "reference.gm_dice")
        add("segment", f"GM Dice with SPM25 below 0.95 on {(v < 0.95).sum()} of {len(df)} subjects (worst "
            f"{v.min():.2f}); only {_num(df, 'truth.gm_dice_ffs').notna().sum()} have manual labels to say who is right.",
            df, v < 0.95, "reference.gm_dice")  # fmt: skip
    df = g("localacf")
    if len(df):
        v = _num(df, "reference.fwhm_r")
        add("localacf", f"Local FWHM maps correlate {v.median():.2f} median with 3dLocalACF though the median "
            "difference is 0.03 mm: the per-voxel a/b/c fit is degenerate, so maps are noisy in both.")  # fmt: skip
    # speed: where ffs is slower than the reference on some hardware
    slow = sp[sp.speedup < 1].sort_values("speedup")
    if len(slow):
        txt = "; ".join(f"{_pair_label(r.check, r.pair)} on {ARCH_CLASSES[r.arch][0]}: {r.speedup:.2f}×"
                        for _, r in slow.iterrows())  # fmt: skip
        out.append(
            {"area": "speed", "what": "Slower than the reference: " + txt + ".", "units": ""}
        )
    return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>fastfuncstuff benchmark</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;color:#191919;max-width:1080px;margin:2em auto;padding:0 1em}
h1{font-size:1.5em;margin-bottom:.1em} h2{font-size:1.15em;margin-top:2em}
.sub{color:#666}.tiles{display:flex;gap:1.2em;flex-wrap:wrap;margin:1.2em 0}
.tile{min-width:120px}.tile b{display:block;font-size:1.7em;font-weight:600}.tile span{color:#666;font-size:.85em}
figure{margin:1em 0}figure img{max-width:100%}figcaption{font-size:.88em;color:#333}
table{border-collapse:collapse;font-size:.85em;margin:.5em 0}td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f6f6f6}td.u{font-family:ui-monospace,monospace;font-size:.9em;color:#555}
</style></head><body>
<h1>fastfuncstuff against the reference tools</h1>
<div class="sub">Built {{built}} from {{sources}}. Current tool code only: runs of an older results version are left out.</div>
<div class="tiles">{% for v, k in tiles %}<div class="tile"><b>{{v}}</b><span>{{k}}</span></div>{% endfor %}</div>

<h2>1. Many kinds of data, tested many times</h2>
<figure><img src="{{variety}}.svg"><figcaption>{{cap_variety}}</figcaption></figure>

<h2>2. The same answers, by the reference's measure and by independent ones</h2>
<figure><img src="{{agree}}.svg"><figcaption>{{cap_agree}}</figcaption></figure>

<h2>3. Faster, against the established tools and the fast modern ones</h2>
<figure><img src="{{speed}}.svg"><figcaption>{{cap_speed}}</figcaption></figure>

<h2>Where ffs still struggles</h2>
<table><tr><th>check</th><th>what</th><th>units to look at (id, dataset)</th></tr>
{% for s in struggles %}<tr><td>{{s.area}}</td><td>{{s.what}}</td><td class="u">{{s.units}}</td></tr>{% endfor %}</table>

<h2>Bench state</h2>
<table><tr><th>check</th><th>units on current code</th><th>of which unverified</th><th>datasets</th></tr>
{% for r in state %}<tr><td>{{r.check}}</td><td>{{r.units}}</td><td>{{r.unverified}}</td><td>{{r.datasets}}</td></tr>{% endfor %}</table>
<p class="sub">Unverified: the tool's code changed since the run without a MAJOR results bump; <code>work -revalidate CHECK</code> reruns a sample to confirm the numbers held. Every figure has a CSV beside it.</p>
</body></html>"""


def build_paper(root: Path, out: Path) -> Path:
    import jinja2

    R._style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        if f.is_file() and f.suffix in (".csv", ".pdf", ".svg", ".html"):
            f.unlink()
    data = load_all(root)
    var = fig_variety(root, data, out, "fig1_variety")
    par, jud, sp = parity_table(data), judged_table(data), speed_table(data)
    agree = fig_agreement(par, jud, out, "fig2_agreement")
    speed = fig_speed(sp, out, "fig3_speed")

    hours = sum(float(v[2].seconds.sum()) for v in data.values() if v[2] is not None and len(v[2]))
    archs = sorted(
        {a for v in data.values() if v[2] is not None and len(v[2]) for a in v[2].arch.unique()}
    )
    tiles = [
        (f"{var['units']:,}", f"units scored, {var['checks']} checks"),
        (str(var["datasets"]), "datasets"),
        (f"{var['subjects']:,}", "subjects"),
        (f"{hours / 3600:,.0f} h", "of tool wall time kept"),
        (str(len(archs)), "hardware configurations"),
    ]
    a_ = var["acq"]
    cap_variety = (
        f"<b>a</b> Every functional acquisition benchmarked ({len(a_)} from {a_.dataset.nunique()} datasets), "
        f"by voxel volume and TR: TR {var['tr'][0]:g}–{var['tr'][1]:g} s, voxels {var['vox'][0]:.2g}–"
        f"{var['vox'][1]:.3g} mm³, {', '.join(f'{t:g}' for t in var['fields'])} T, "
        f"{len(var['vendors'])} vendors ({', '.join(var['vendors'])}); marker size grows with the units "
        "drawn from that dataset. <b>b</b> The same acquisitions by how much data one run holds. "
        "<b>c</b> Units (a run, a session or a subject pair, scored by the check against its reference) "
        "per check on the current tool code, with the number of datasets they come from."
    )
    n_ok = int((par.share >= 0.95).sum())
    cap_agree = (
        f"<b>a</b> Share of units where ffs matches the reference tool within the tolerance written in "
        f"each row; {n_ok} of {len(par[par.n > 0])} checks are at or above 95% (dashed). Red: below 95%; "
        "† most of the check's runs are unverified (tool code changed since, results version held). "
        "<b>b</b> Where a judge exists that neither tool optimises (manual labels, the tissue contrast "
        "across the T1 white-matter boundary, how well a corrected blip-up/down pair agrees, motion-locked "
        "variance left in the series, MELODIC's agreement with itself), the share of units where ffs is "
        "better, tied (within the row's tolerance) or worse than the reference."
    )
    cap_speed = (
        "Median speed-up per comparison and hardware class (bars: interquartile range over units). The "
        "reference runs on the CPU of the same host; on the GPU rows ffs uses the GPU. Top block: the fast "
        "modern tools (niimath, ANTs). Rows with fewer than three units on a hardware class are omitted."
    )
    state = []
    for c, (_, df, _) in sorted(data.items()):
        state.append({"check": c, "units": len(df), "unverified": int(df.unverified.sum()) if len(df) else 0,
                      "datasets": df.dataset.nunique() if len(df) else 0})  # fmt: skip
    page = jinja2.Template(PAGE).render(
        built=time.strftime("%Y-%m-%d %H:%M"),
        sources=html.escape(", ".join(h for h, _ in R.worklist_files(root))),
        tiles=tiles, variety=var["stem"], agree=agree, speed=speed,
        cap_variety=cap_variety, cap_agree=cap_agree, cap_speed=cap_speed,
        struggles=struggles(data, sp), state=state,
    )  # fmt: skip
    (out / "index.html").write_text(page)
    return out / "index.html"
