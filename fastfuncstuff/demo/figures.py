"""The demo's figures: brains first, numbers beside them, every PNG the QC look.

Slices go through ``qc.render`` (numpy + PIL, RAS from the header), traces and bars
through matplotlib in ``qc.style``. Each item figure is one PNG: a header band with the
speed-up and the parity number, the images that show the two tools agree, and a timing
strip at the bottom.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..qc import render, style

FFS_COLOUR = style.AQUA
REF_COLOUR = "#77766f"
DIVERGING = "berlin"  # dark at zero: agreement recedes into the surface instead of glaring white
LABEL_W = 190
BENCH_COLOUR = "#4a4a46"


# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------


def load(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y, z[, t])`` float32 data and the affine, any format the toolbox reads."""
    from ..io.afni import load_nifti

    img = load_nifti(str(path))
    return np.asarray(img.dataobj, dtype=np.float32), np.asarray(img.affine, dtype=float)


def to_ras(vol_xyz: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, tuple]:
    from ..termvis import to_ras as _to_ras

    out, zooms = _to_ras(np.asarray(vol_xyz, dtype=np.float32), np.asarray(affine, float))
    return np.ascontiguousarray(out), zooms


def tsnr(series_xyzt: np.ndarray, skip: int = 0, chunk: int = 8) -> np.ndarray:
    """Temporal SNR per voxel (mean / SD over time), a few slices at a time."""
    nz = series_xyzt.shape[2]
    out = np.zeros(series_xyzt.shape[:3], dtype=np.float32)
    for z0 in range(0, nz, chunk):
        blk = np.asarray(series_xyzt[:, :, z0 : z0 + chunk, skip:], dtype=np.float64)
        m, sd = blk.mean(-1), blk.std(-1)
        out[:, :, z0 : z0 + chunk] = np.where(sd > 0, m / np.maximum(sd, 1e-12), 0)
    return out


def head_mask(mean_ras: np.ndarray) -> np.ndarray:
    v = mean_ras[mean_ras > 0]
    return mean_ras > (0.25 * np.percentile(v, 98) if v.size else 0)


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def row_panels(grid: render.Grid, vol: np.ndarray, plane: str, lo, hi, cmap="gray", height=220,
               edges: np.ndarray | None = None, edge_rgb=(255, 214, 10),
               edge_threshold: float = 0.3) -> list:  # fmt: skip
    """One row: the grid's cuts of ``vol`` in ``plane``, with the edges of ``edges`` (a
    volume on the same grid) drawn on top at display resolution, one pixel wide."""
    from PIL import Image

    asp = grid.aspect(plane)
    cuts = grid.slices(vol, plane)
    edge_cuts = grid.slices(edges, plane) if edges is not None else [None] * len(cuts)
    out = []
    for c, e in zip(cuts, edge_cuts, strict=True):
        img = render.panel(render.colorize(c, lo, hi, cmap), asp, height)
        if e is not None:
            m = _display_edges(e, img.size, edge_threshold)
            arr = np.asarray(img).copy()
            arr[m] = edge_rgb
            img = Image.fromarray(arr)
        out.append(img)
    return out


def _display_edges(sl: np.ndarray, size: tuple[int, int], threshold: float) -> np.ndarray:
    """Edges of a slice found after scaling it to ``size`` (so lines are display pixels
    thin), smoothed in proportion so the same anatomical boundaries survive."""
    import torch
    from PIL import Image

    from ..processing.edges import edge_map

    scale = size[1] / max(sl.shape[0], 1)
    src = Image.fromarray(np.nan_to_num(sl).astype(np.float32), mode="F")
    up = np.array(src.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    e = edge_map(torch.from_numpy(up), sigma=1.2 * scale,
                 threshold=threshold)  # fmt: skip
    return e.numpy() > 0


def timing_strip(timings: list[dict], width: int = style.WIDTH):
    """Horizontal wall-time bars: references grey, ffs in colour, bench quotes dark."""
    from matplotlib.figure import Figure

    rows = sorted(timings, key=lambda t: (t["side"].startswith("ffs"), -t["seconds"]))
    with style.mpl_style():
        fig = Figure(figsize=(width / 100, 0.45 * len(rows) + 0.9), dpi=100)
        ax = fig.add_axes(
            (0.22, 0.75 / (0.45 * len(rows) + 0.9), 0.7, 1 - 1.05 / (0.45 * len(rows) + 0.9))
        )
        y = np.arange(len(rows))
        cols = [FFS_COLOUR if t["side"].startswith("ffs") else BENCH_COLOUR if t.get("from_bench")
                else REF_COLOUR for t in rows]  # fmt: skip
        secs = [t["seconds"] for t in rows]
        ax.barh(y, secs, color=cols, height=0.62)
        xmax = max(secs) * 1.12
        for yi, t in zip(y, rows, strict=True):
            where = f"bench, {t['host']}; " if t.get("host") else ""
            tag = f"{t['seconds']:.1f} s" + (
                f"  ({where}not run here)" if t.get("from_bench") else ""
            )
            inside = t["seconds"] > 0.6 * xmax  # a long bar holds its own tag
            x = t["seconds"] + (-1 if inside else 1) * xmax * 0.008
            ax.text(x, yi, tag, va="center", ha="right" if inside else "left", fontsize=10,
                    color=style.INK)  # fmt: skip
        ax.set_yticks(y, [f"{t['label']}  [{t['device']}]" for t in rows], fontsize=10)
        ax.set_xlim(0, xmax)
        ax.invert_yaxis()
        ax.set_xlabel("wall seconds (outputs written uncompressed; gzip happens after the clock)")
        ax.grid(axis="y", visible=False)
        return render.figure_image(fig)


def _stats(r) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    if s := main_speedup(r):
        out.append((f"{s['x']:.1f}x faster than {s['ref_label']}", None))
    for h in r.headline[:1]:
        status = {True: "ok", False: "warn", None: None}[h["ok"]]
        out.append((f"{_short_label(h['label'])} {fmt_value(h)}", status))
    return out


def quoted(r, s: dict) -> bool:
    return any(t.get("from_bench") for t in r.timings if t["side"] == s["ref"])


def main_speedup(r) -> dict | None:
    """The pair to headline: the slowest reference measured here, else a quoted one."""
    if not r.speedups:
        return None
    return max(r.speedups, key=lambda s: (not quoted(r, s), s["ref_s"]))


def fmt_value(h: dict) -> str:
    """Enough digits to tell 0.99996 from 1, a sign and % for a percentage."""
    v = h["value"]
    if h["label"].endswith("(%)"):
        return f"{v:+.1f}%"
    import re

    unit = re.search(r"\((mm|s|deg|vox)\)$", h["label"])
    tail = f" {unit.group(1)}" if unit else ""
    if 0.99 <= abs(v) < 1:
        return f"{v:.5f}{tail}"
    return f"{v:.3g}{tail}"


def _short_label(label: str) -> str:
    return label.split(",")[0].split("(")[0].strip()


def _subtitle(item, r) -> str:
    warm = " ffs tools started warm through ffs_daemon." if r.warm else ""
    if item.cohort:
        keys = [item.key, *(u["key"] for u in item.cohort)]
        who = ", ".join(str(k.get("subject") or k.get("sub")) for k in keys)
        return f"{item.dataset}: {len(keys)} subjects ({who}); times are medians per subject.{warm}"
    return (
        f"{item.dataset} {' '.join(f'{k}-{v}' for k, v in item.key.items() if k != 'acq')}.{warm}"
    )


def _finish(item, r, body, out: Path, caption: str = "") -> Path:
    img = render.compose(render.vstack([body, timing_strip(r.timings)]), item.title,
                         _subtitle(item, r), _stats(r), caption or item.blurb)  # fmt: skip
    path = out / "figures" / f"{item.name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    return render.save_png(img, path)


# ---------------------------------------------------------------------------
# Item figures
# ---------------------------------------------------------------------------


def make(item, r, out: Path) -> list[Path]:
    return MAKERS.get(item.figure, fig_generic)(item, r, out)


def fig_generic(item, r, out: Path) -> list[Path]:
    """Timing and the parity numbers, for checks without a picture of their own yet."""
    from PIL import Image, ImageDraw

    lines = [f"{h['label']}: {fmt_value(h)}" + (f"   (line {h['line']:g})" if h["line"] is not None else "")
             for h in r.headline]  # fmt: skip
    body = Image.new("RGB", (style.WIDTH, 40 + 26 * max(len(lines), 1)), style.SURFACE)
    d = ImageDraw.Draw(body)
    for i, ln in enumerate(lines or ["(no parity metric for this check without its reference)"]):
        d.text((24, 20 + 26 * i), ln, font=style.pil_font(16), fill=style.INK2)
    return [_finish(item, r, body, out)]


def _motion_traces(ref_1d: Path, ffs_1d: Path, tr: float | None = None, extra: dict | None = None):
    """Rotations and translations, ffs over the reference, one panel each."""
    from matplotlib.figure import Figure

    ref, ffs = np.loadtxt(ref_1d, ndmin=2), np.loadtxt(ffs_1d, ndmin=2)
    t = np.arange(len(ref)) * (tr or 1.0)
    names = ("roll", "pitch", "yaw", "dS", "dL", "dP")
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 3.6), dpi=100)
        axes = fig.subplots(1, 2)
        for ax, cols, unit in ((axes[0], range(3), "degrees"), (axes[1], range(3, 6), "mm")):
            for j, c in enumerate(cols):
                colour = style.SERIES[j]
                ax.plot(t, ref[:, c], color=REF_COLOUR, lw=3.2, alpha=0.9, solid_capstyle="round")
                ax.plot(t, ffs[:, c], color=colour, lw=1.3, label=names[c])
            ax.set_ylabel(unit)
            ax.set_xlabel("seconds" if tr else "volume")
            ax.legend(loc="upper left", ncols=3)
        axes[0].set_title("Rotations: ffs_moco in colour over 3dvolreg in grey")
        axes[1].set_title("Translations")
        fig.tight_layout()
        return render.figure_image(fig)


def fig_moco(item, r, out: Path) -> list[Path]:
    w = Path(r.work)
    src = _input_series(item, w)
    raw, aff = load(src)
    skip = 5 if raw.shape[3] > 40 else 0
    series = {"raw (uncorrected)": raw}
    if (w / "ref" / "moco.nii").exists():
        series["3dvolreg"] = load(w / "ref" / "moco.nii")[0]
    series["ffs_moco"] = load(w / "ffs" / "moco.nii")[0]
    maps = {k: to_ras(tsnr(v, skip), aff)[0] for k, v in series.items()}
    del series, raw
    mean_ras, zooms = to_ras(np.asarray(load(w / "ffs" / "mean.nii.gz")[0]), aff)
    mask = head_mask(mean_ras)
    grid = render.Grid(mean_ras, zooms, mask, n_cut=7)
    hi = float(np.percentile(maps["ffs_moco"][mask], 98))
    rows = [(f"tSNR\n{k}", row_panels(grid, v, "axial", 0, hi, "inferno")) for k, v in maps.items()]
    if "3dvolreg" in maps:
        d = maps["ffs_moco"] - maps["3dvolreg"]
        lim = float(np.percentile(np.abs(d[mask]), 99)) or 1.0
        d = np.where(mask, d, np.nan)
        rows.append(
            ("ffs - 3dvolreg\ntSNR difference", row_panels(grid, d, "axial", -lim, lim, DIVERGING))
        )
    body = [render.montage(rows, label_w=LABEL_W)]
    if (w / "ref" / "motion.1D").exists():
        body.append(_motion_traces(w / "ref" / "motion.1D", w / "ffs" / "motion.1D"))
    gain = {k: float(np.median(v[mask])) for k, v in maps.items()}
    cap = ("Temporal SNR (mean over standard deviation, inferno 0 to "
           f"{hi:.0f}) before and after correction: median in the head {gain['raw (uncorrected)']:.1f} "
           f"raw, {gain['ffs_moco']:.1f} after ffs_moco"
           + (f", {gain['3dvolreg']:.1f} after 3dvolreg." if "3dvolreg" in gain else ".")
           + " The difference row is blue where 3dvolreg's tSNR is higher, red where ffs_moco's is,"
           " and dark where they agree.")  # fmt: skip
    return [_finish(item, r, render.vstack(body), out, cap)]


def _input_series(item, work: Path) -> Path:
    """The run the check read: from the cache folder the item was fetched into."""
    import json

    doc = json.loads((work.parents[1] / "inputs.json").read_text())
    return Path(doc[item.name][item.inputs[0]])


def fig_allineate(item, r, out: Path) -> list[Path]:
    w = Path(r.work)
    t1, aff = load(w / "seg" / "t1_brain.nii.gz")
    t1_ras, zooms = to_ras(t1, aff)
    mask = t1_ras > 0
    grid = render.Grid(t1_ras, zooms, mask, n_cut=6)
    wm = to_ras(load(w / "seg" / "t1_c2.nii.gz")[0], aff)[0]
    tools = [
        ("align_epi_anat.py", w / "ref" / "al.nii.gz"),
        ("ffs_allineate", w / "ffs" / "al.nii.gz"),
    ]
    rows, frames = [], []
    # the reference gets one plane, ffs all three: side by side they look alike, which is the point
    for (name, p), planes, head in zip(
        tools, (("axial",), ("axial", "coronal", "sagittal")), ("reference", "ffs"), strict=True
    ):
        if not p.exists():
            continue
        epi = to_ras(load(p)[0], aff)[0]
        lo, hi = render.window(epi, mask)
        for plane in planes:
            rows.append(
                (f"{head}\n{name}, {plane}", row_panels(grid, epi, plane, lo, hi, edges=wm))
            )
    # flicker: the T1 and ffs's EPI on the same cuts, frame by frame
    lo_t, hi_t = render.window(t1_ras, mask)
    epi_ffs = to_ras(load(w / "ffs" / "al.nii.gz")[0], aff)[0]
    lo_e, hi_e = render.window(epi_ffs, mask)
    for vol, lo, hi, label in (
        (t1_ras, lo_t, hi_t, "T1w"),
        (epi_ffs, lo_e, hi_e, "EPI (ffs_allineate)"),
    ):
        frames.append(
            render.montage(
                [(label, row_panels(grid, vol, "axial", lo, hi, edges=wm))], label_w=LABEL_W
            )
        )
    cap = ("Each tool's aligned EPI mean, with the T1w's white-matter boundary in yellow. "
           "A good alignment puts the yellow line on the EPI's own grey/white edge.")  # fmt: skip
    fig = _finish(item, r, render.montage(rows, label_w=LABEL_W), out, cap)
    flick = render.save_apng(frames, out / "figures" / f"{item.name}_flicker.png", 700)
    return [fig, flick]


def _vol(path: Path, index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A 3-D volume: one sub-brick of a 4-D file when ``index`` is given, else the mean."""
    data, aff = load(path)
    if data.ndim > 3:
        data = data.reshape(*data.shape[:3], -1)
        data = data[..., index] if index is not None else data.mean(-1)
    return data, aff


def fig_pair(item, r, out: Path) -> list[Path]:
    """The reference's output and ffs's, same cuts and window, and where they differ.

    ``item.pair``: ``ref`` / ``ffs`` (paths in the unit), optional ``index`` (sub-brick),
    ``edges`` (a volume on the same grid whose edges are drawn on both), ``cmap``, ``what``
    (a phrase for the caption), ``ref_label`` / ``ffs_label``."""
    cfg = item.pair
    w = Path(r.work)
    ref, aff = _vol(w / cfg["ref"], cfg.get("index"))
    ffs = _vol(w / cfg["ffs"], cfg.get("index"))[0]
    ref_r, zooms = to_ras(ref, aff)
    ffs_r = to_ras(ffs, aff)[0]
    edges = to_ras(_vol(w / cfg["edges"])[0], aff)[0] if cfg.get("edges") else None
    mask = head_mask(np.abs(ref_r))
    grid = render.Grid(ref_r, zooms, mask, n_cut=7)
    lo, hi = render.window(ref_r, mask)
    cmap = cfg.get("cmap", "gray")
    names = (cfg.get("ref_label", "reference"), cfg.get("ffs_label", "ffs"))
    rows = []
    for plane in ("axial", "coronal"):
        for name, v in zip(names, (ref_r, ffs_r), strict=True):
            rows.append(
                (
                    f"{name}\n{plane}",
                    row_panels(
                        grid,
                        v,
                        plane,
                        lo,
                        hi,
                        cmap,
                        edges=edges,
                        edge_threshold=cfg.get("edge_threshold", 0.3),
                    ),
                )
            )
    d = np.where(mask, ffs_r - ref_r, np.nan)
    lim = (hi - lo) * 0.05 or 1.0
    rows.append(("difference\nffs - ref, +-5% of range",
                 row_panels(grid, d, "axial", -lim, lim, DIVERGING)))  # fmt: skip
    cap = (f"{cfg.get('what', 'Output')}: {names[0]} above, {names[1]} below, same cuts and window. "
           "The last row is their difference, dark where they agree"
           + (", with edges of the underlying image in yellow." if edges is not None else "."))  # fmt: skip
    return [_finish(item, r, render.montage(rows, label_w=LABEL_W), out, cap)]


def _cluster_rows(grid: render.Grid, mean, rows: list[tuple[str, np.ndarray, np.ndarray]],
                  tmax: float, height: int = 200) -> list:  # fmt: skip
    """Each (label, t, clusters): axial cuts of ``mean`` with ``t`` painted inside the
    clusters, one diverging window shared by every row."""
    lo, hi = render.window(mean, grid.mask)
    table = render.diverging_overlay_lut()
    asp = grid.aspect("axial")
    out = []
    for label, t, cl in rows:
        panels = []
        for m, ts, c in zip(*(grid.slices(v, "axial") for v in (mean, t, cl)), strict=True):
            rgb = render.overlay(render.colorize(m, lo, hi), ts, c > 0, -tmax, tmax, table)
            panels.append(render.panel(rgb, asp, height))
        out.append((label, panels))
    return out


def _firstlevel_plots(w: Path, m: dict):
    """Smoothness, the threshold it buys, and the response it finds, AFNI against ffs."""
    import json

    from matplotlib.figure import Figure

    from ..stats.clustsim import parse_clustsim_niml

    a_acf, f_acf = np.loadtxt(w / "afni/acf_curve.1D"), np.loadtxt(w / "ffs/acf_curve.1D")
    ffs_c = style.SERIES[0]
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 3.9), dpi=100)
        ax_acf, ax_cs, ax_tent = fig.subplots(1, 3, width_ratios=(1, 1, 1.25))

        ax_acf.plot(a_acf[:, 0], a_acf[:, 1], "o", color=REF_COLOUR, ms=7, alpha=0.8,
                    label="measured")  # fmt: skip
        ax_acf.plot(f_acf[:, 0], f_acf[:, 1], ".", color=ffs_c, ms=4)
        ax_acf.plot(a_acf[:, 0], a_acf[:, 2], color=REF_COLOUR, lw=3.2, label="3dFWHMx model")
        ax_acf.plot(f_acf[:, 0], f_acf[:, 2], color=ffs_c, lw=1.3, label="ffs_util_fwhm model")
        ax_acf.plot(f_acf[:, 0], f_acf[:, 3], ":", color=style.MUTED, lw=1.2, label="Gaussian")
        for key, col, lw in (("acf_fwhm_afni", REF_COLOUR, 3.0), ("acf_fwhm_ffs", ffs_c, 1.2)):
            if key in m:
                ax_acf.axvline(m[key] / 2, color=col, lw=lw, ls="--", alpha=0.8)
        ax_acf.axhline(0.5, color=style.GRID, lw=0.8)
        fw = [m[k] for k in ("acf_fwhm_afni", "acf_fwhm_ffs") if k in m]
        ax_acf.set_title(
            "Residual ACF" + (f": FWHM {fw[0]:.2f} vs {fw[1]:.2f} mm" if len(fw) == 2 else "")
        )
        ax_acf.set_xlabel("radius (mm); dashed = FWHM / 2")
        ax_acf.set_ylim(-0.02, 1.02)
        ax_acf.legend(loc="upper right")

        for tool, path, col, lw in (("3dClustSim", w / "afni/cs.NN1_bisided.niml", REF_COLOUR, 3.2),
                                    ("ffs_reml -clustsim", w / "ffs/cs.NN1_bisided.niml", ffs_c, 1.3)):  # fmt: skip
            if not path.exists() or (tab := parse_clustsim_niml(path.read_text())) is None:
                continue
            j = int(np.argmin(np.abs(np.asarray(tab.athr) - 0.05)))
            ax_cs.plot(tab.pthr, tab.sizes[:, j], color=col, lw=lw, marker="o" if lw < 2 else None,
                       ms=3, label=tool)  # fmt: skip
        ax_cs.set_xscale("log")
        ax_cs.set_yscale("log")
        ax_cs.invert_xaxis()
        ax_cs.axvline(0.001, color=style.GRID, lw=0.8)
        ax_cs.set_title("Minimum cluster at alpha 0.05 (NN1, bi-sided)")
        ax_cs.set_xlabel("per-voxel p")
        ax_cs.set_ylabel("voxels")
        ax_cs.legend(loc="upper left")

        tc = w / "tent_curves.json"
        if tc.exists():
            d = json.loads(tc.read_text())
            step = d["window_s"] / max(d["n_knots"] - 1, 1)
            t = np.arange(d["n_knots"]) * step
            for i, roi in enumerate(d["rois"]):
                col = style.SERIES[i % len(style.SERIES)]
                ax_tent.plot(t, roi["afni"], color=REF_COLOUR, lw=3.6, alpha=0.85)
                ax_tent.plot(
                    t,
                    roi["ffs"],
                    color=col,
                    lw=1.4,
                    label=f"cluster {roi['roi']} ({roi['n_vox']} vox)",
                )
            if d.get("duration_s"):
                ax_tent.axvspan(0, d["duration_s"], color=style.GRID, alpha=0.35, lw=0)
            ax_tent.axhline(0, color=style.GRID, lw=0.8)
            ax_tent.set_title(f"TENT response to {d.get('label', d['condition'])}, per cluster")
            ax_tent.set_xlabel("seconds from onset (shaded: the block)")
            ax_tent.set_ylabel("% of ROI mean")
            ax_tent.legend(loc="upper right")
        fig.tight_layout()
        return render.figure_image(fig)


def fig_firstlevel(item, r, out: Path) -> list[Path]:
    """afni_proc's first level and ffs's: the clusters each finds, then why they agree."""
    w = Path(r.work)
    m = r.metrics.get("reference", r.metrics)
    mean, aff = _vol(w / "mean.nii.gz")
    mean_r, zooms = to_ras(mean, aff)
    mask_r = to_ras(_vol(w / "mask.nii.gz")[0], aff)[0] > 0
    grid = render.Grid(mean_r, zooms, mask_r, n_cut=7)
    rows, tmax = [], 1.0
    for label, side in (("3dREMLfit\n+ 3dClustSim", "afni"), ("ffs_reml\n-clustsim", "ffs")):
        cl = to_ras(_vol(w / side / "clusters.nii.gz")[0], aff)[0]
        t = to_ras(_vol(w / side / "tstat.nii.gz")[0], aff)[0]
        tmax = max(tmax, float(np.nanpercentile(np.abs(t[cl > 0]), 99)) if (cl > 0).any() else 1.0)
        rows.append((label, t, cl))
    rows_img = render.montage(_cluster_rows(grid, mean_r, rows, tmax), label_w=LABEL_W)
    body = render.vstack([rows_img, _firstlevel_plots(w, m)])
    dice = m.get("cluster_dice")
    moved = (w / "motion.1D").exists()
    cap = ("The same task run, "
           + ("registered by 3dvolreg with its six motion parameters in the design, "
              if moved else "")
           + "through afni_proc's regression and clustering steps (3dmerge "
           "blur, 3dREMLfit, 3dFWHMx, 3dClustSim"
           + ("" if moved else "; no motion regressors, so the rim shows task-locked motion")
           + ") and through ffs_reml with -blur_kernel afni -clustsim_recipe afni; "
           "both maps are cut by 3dClusterize at p = 0.001 with each tool's own table"
           + (f" (Dice {dice:.3f})" if dice is not None else "")
           + ". The clusters' t is shown on the mean EPI. Below: each tool's smoothness "
           "estimate on the same residuals, the cluster-size threshold it implies, and the "
           "TENT response ffs_deconvolve and 3dDeconvolve find in AFNI's four largest "
           "clusters (AFNI thick grey, ffs over it).")  # fmt: skip
    return [_finish(item, r, body, out, cap)]


def fig_locomoco(item, r, out: Path) -> list[Path]:
    """tSNR after rigid moco and after locomoco, where it changed, and how far voxels moved."""
    w = Path(r.work)
    moco, aff = load(w / "moco.nii.gz")
    lm = load(w / "ffs" / "lm_locomoco.nii.gz")[0]
    t_moco, zooms = to_ras(tsnr(moco), aff)
    t_lm = to_ras(tsnr(lm), aff)[0]
    del moco, lm
    # the check's FireANTs arm (CUDA only) leaves its resampled volumes one file each
    fa_vols = sorted((w / "fireants").glob("v[0-9][0-9][0-9][0-9]_w.nii.gz"))
    t_fa = None
    if fa_vols:
        fa = np.stack([load(p)[0] for p in fa_vols], axis=3)
        t_fa = to_ras(tsnr(fa), aff)[0]
        del fa
    warp = load(w / "ffs" / "lm_warp.nii.gz")[0]  # (x, y, z, t, 3) mm
    move = to_ras(np.sqrt((warp**2).sum(-1)).max(-1), aff)[0]
    del warp
    mask = to_ras(load(w / "mask.nii.gz")[0], aff)[0] > 0
    grid = render.Grid(t_moco, zooms, mask, n_cut=7)
    hi = float(np.percentile(t_lm[mask], 98))
    from scipy.ndimage import gaussian_filter

    # voxel-wise ratios are speckle; 1.5 voxels of smoothing (inside the brain) shows where
    raw_gain = np.where(mask, 100 * (t_lm - t_moco) / np.maximum(t_moco, 1e-6), 0)
    wsum = gaussian_filter(mask.astype(np.float32), 1.5)
    gain = np.where(mask, gaussian_filter(raw_gain, 1.5) / np.maximum(wsum, 1e-6), np.nan)
    glim = float(np.nanpercentile(np.abs(gain[mask]), 98)) or 1.0
    mlim = float(np.percentile(move[mask], 99)) or 1.0
    rows = [
        ("tSNR\nrigid moco only", row_panels(grid, t_moco, "axial", 0, hi, "inferno")),
        *(
            [("tSNR\n+ FireANTs SyN", row_panels(grid, t_fa, "axial", 0, hi, "inferno"))]
            if t_fa is not None
            else []
        ),
        ("tSNR\n+ ffs_locomoco", row_panels(grid, t_lm, "axial", 0, hi, "inferno")),
        (
            "tSNR change (%)\nsmoothed 1.5 voxels",
            row_panels(grid, gain, "axial", -glim, glim, DIVERGING),
        ),
        (
            "largest voxel\ndisplacement (mm)",
            row_panels(grid, np.where(mask, move, np.nan), "axial", 0, mlim, "viridis"),
        ),
    ]
    med_m, med_l = float(np.median(t_moco[mask])), float(np.median(t_lm[mask]))
    r.headline = [{"key": "tsnr_gain_pct", "label": "median tSNR gain (%)",
                   "value": 100 * (med_l - med_m) / med_m, "line": None, "better": "higher", "ok": None}]  # fmt: skip
    fa_txt = (f" ({float(np.median(t_fa[mask])):.1f} after FireANTs SyN per volume, the same model "
              "on the GPU)" if t_fa is not None else "")  # fmt: skip
    cap = (f"Median tSNR in the brain {med_m:.1f} after rigid motion correction, {med_l:.1f} after "
           f"ffs_locomoco also removes the nonlinear motion{fa_txt}. Change row: ffs_locomoco against "
           f"moco only (orange: higher; {glim:.0f}% at full colour). Bottom row: the most "
           f"any volume moved each voxel, 0 to {mlim:.1f} mm.")  # fmt: skip
    return [_finish(item, r, render.montage(rows, label_w=LABEL_W), out, cap)]


# ---------------------------------------------------------------------------
# Movies
# ---------------------------------------------------------------------------


# How each tool is told to make its movie, and the file it writes: (flags to drop, flags to
# add with {dest} for the movie path, the file it writes with {stem} for the -prefix stem).
MOVIE_RECIPES = {
    "ffs_allineate": ((), ("-movie", "{dest}"), "{dest}"),
    "ffs_locomoco": (("-no_movie",), (), "{stem}_flow.mp4"),
}


def fig_tproject(item, r, out: Path) -> list[Path]:
    """What projection does to a voxel's timeseries, and where it does the most.

    Voxels are picked by the fraction of their variance the nuisance model removed (the
    50th, 90th and 99.5th percentile in the mask), so the rows run from a typical voxel
    to one the drift and motion dominate. Each shows the input (percent of its mean,
    demeaned), 3dTproject's residual and ffs's over it."""
    from matplotlib.figure import Figure

    w = Path(r.work)
    raw_img = nib_load(_input_series(item, w))
    ref, aff = _vol4(w / "ref/clean.nii.gz")
    ffs = _vol4(w / "ffs/clean.nii.gz")[0]
    nt = ref.shape[-1]
    mask = np.asarray(nib_load(w / "mask.nii.gz").dataobj) > 0
    raw = np.asarray(raw_img.dataobj[..., :nt], dtype=np.float32)[mask]
    mu = raw.mean(axis=1, keepdims=True)
    raw_pct = (raw - mu) / np.maximum(mu, 1e-6) * 100
    ref_pct = ref[mask] / np.maximum(mu, 1e-6) * 100
    ffs_pct = ffs[mask] / np.maximum(mu, 1e-6) * 100
    removed = 1 - ref_pct.var(axis=1) / np.maximum(raw_pct.var(axis=1), 1e-12)
    tr = float(r.metrics.get("reference", r.metrics).get("tr", 1.0))
    t = np.arange(nt) * tr
    picks = [int(np.argsort(removed)[int(q * (len(removed) - 1))]) for q in (0.5, 0.9, 0.995)]

    vol = np.full(mask.shape, np.nan, np.float32)
    vol[mask] = removed * 100
    vol_r, zooms = to_ras(vol, aff)
    grid = render.Grid(vol_r, zooms, np.isfinite(vol_r), n_cut=7)
    rows = [
        (
            "variance removed\n0 to 60%",
            row_panels(grid, vol_r, "axial", 0, 60, "inferno", height=180),
        )
    ]

    mot = w / "motion.1D"
    n_ax = len(picks) + (1 if mot.exists() else 0)
    ffs_c = style.SERIES[0]
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 1.9 * n_ax + 0.6), dpi=100)
        axes = list(np.atleast_1d(fig.subplots(n_ax, 1, sharex=True)))
        if mot.exists():
            m = np.loadtxt(mot, ndmin=2)[:nt]
            ax = axes.pop(0)
            for j, name in enumerate(("roll", "pitch", "yaw", "dS", "dL", "dP")):
                ax.plot(t, m[:, j] - m[0, j], color=style.SERIES[j], lw=1.1, label=name)
            ax.set_ylabel("deg / mm")
            ax.set_title("The six 3dvolreg motion parameters projected out, with Legendre drift")
            ax.legend(loc="upper left", ncols=6)
        for ax, i, q in zip(
            axes, picks, ("median", "90th percentile", "99.5th percentile"), strict=True
        ):
            ax.plot(t, raw_pct[i], color=style.MUTED, lw=0.9, label="input")
            ax.plot(t, ref_pct[i], color=REF_COLOUR, lw=3.2, alpha=0.9, label="3dTproject")
            ax.plot(t, ffs_pct[i], color=ffs_c, lw=1.1, label="ffs_util_tproject")
            ax.set_ylabel("% of mean")
            ax.set_title(
                f"A voxel at the {q} of variance removed ({removed[i] * 100:.0f}%)", loc="left"
            )
            ax.legend(loc="upper right", ncols=3)
        axes[-1].set_xlabel("seconds")
        fig.tight_layout()
        plots = render.figure_image(fig)
    body = render.vstack([render.montage(rows, label_w=LABEL_W), plots])
    cap = (
        "Projection, one call each: the input timeseries (light grey), 3dTproject's "
        "residual (thick grey) and ffs_util_tproject's drawn over it. The map is the share "
        "of each voxel's variance the drift and motion regressors removed."
    )
    return [_finish(item, r, body, out, cap)]


def _input_path(item, work: Path, ends: str) -> Path:
    """The fetched input whose name ends with ``ends``."""
    import json

    doc = json.loads((work.parents[1] / "inputs.json").read_text())[item.name]
    return Path(next(p for rel, p in doc.items() if rel.endswith(ends)))


def _axial_row(label: str, vol_xyz, aff, lo, hi, cmap: str, mask_xyz=None, plane="axial") -> tuple:
    vol_r, zooms = to_ras(vol_xyz, aff)
    m = np.isfinite(vol_r) if mask_xyz is None else to_ras(mask_xyz.astype(np.float32), aff)[0] > 0
    grid = render.Grid(vol_r, zooms, m, n_cut=7)
    return label, row_panels(grid, vol_r, plane, lo, hi, cmap, height=170)


def fig_slicetime(item, r, out: Path) -> list[Path]:
    """When each slice was taken, and what shifting it to the start of the TR does.

    The map is how far the shift moves each voxel's series (RMS change over its SD), so
    the slices acquired late in the TR stand out; the trace is one of their voxels, its
    raw samples drawn at the times they were actually acquired."""
    from matplotlib.figure import Figure

    w = Path(r.work)
    st = np.loadtxt(w / "tpattern.txt", ndmin=1)
    raw, aff = _vol4(_input_series(item, w))
    ref = _vol4(w / "ref_tshift.nii")[0]
    ffs = _vol4(w / "ffs_tshift.nii")[0]
    nt = ref.shape[-1]
    raw = raw[..., :nt]
    mu = raw.mean(-1)
    mask = mu > 0.25 * np.percentile(mu[mu > 0], 98)
    sd = raw.std(-1)
    moved = np.where(mask, np.sqrt(((ref - raw) ** 2).mean(-1)) / np.maximum(sd, 1e-6), np.nan)
    tr = float(nib_load(_input_series(item, w)).header.get_zooms()[3]) or 1.0
    late = int(np.argmax(st))
    # a strong in-brain voxel of the last slice: the 90th percentile of its tSNR
    snr = np.where(mask[..., late], mu[..., late] / np.maximum(sd[..., late], 1e-6), np.nan)
    q = np.nanpercentile(snr, 90)
    i, j = np.unravel_index(int(np.nanargmin(np.abs(snr - q))), snr.shape)
    rows = [
        _axial_row("series moved\nRMS / SD, 0 to 1", moved, aff, 0, 1, "inferno", mask, "coronal")
    ]

    t = np.arange(nt) * tr
    win = slice(0, min(nt, int(round(24 / tr))))
    pct = 100 / max(float(mu[i, j, late]), 1e-6)
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 5.2), dpi=100)
        a0, a1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2.6]})
        a0.scatter(st * 1000, np.arange(len(st)), s=9, color=FFS_COLOUR)
        a0.set_xlabel("acquired at (ms into the TR)")
        a0.set_ylabel("slice")
        n_shots = len(set(np.round(st, 4)))
        a0.set_title(f"{len(st)} slices in {n_shots} shots", loc="left")
        tt = t[win]
        a1.plot(tt + st[late], (raw[i, j, late, win] - mu[i, j, late]) * pct, "o", ms=4,
                color=style.MUTED, label=f"raw, at its acquisition time (+{st[late] * 1000:.0f} ms)")  # fmt: skip
        a1.plot(tt, (ref[i, j, late, win] - mu[i, j, late]) * pct, color=REF_COLOUR, lw=3.2,
                alpha=0.9, label="3dTshift, at the TR's start")  # fmt: skip
        a1.plot(tt, (ffs[i, j, late, win] - mu[i, j, late]) * pct, color=FFS_COLOUR, lw=1.1,
                label="ffs_slicetime")  # fmt: skip
        a1.set_xlabel("seconds")
        a1.set_ylabel("% of mean")
        a1.set_title(f"A voxel in slice {late}, the last acquired", loc="left")
        a1.legend(loc="upper right", ncols=1)
        fig.tight_layout()
        plots = render.figure_image(fig)
    body = render.vstack([render.montage(rows, label_w=LABEL_W), plots])
    cap = (
        "Slice timing, wsinc9, to the start of each TR. Left: the acquisition order the "
        "sidecar gives. Right: one voxel's raw samples where they were taken, 3dTshift's "
        "(thick grey) and ffs_slicetime's drawn over it, at the TR's start. The coronal map "
        "shows how much the shift changes each voxel's series, slice by slice."
    )
    return [_finish(item, r, body, out, cap)]


def fig_nordic(item, r, out: Path) -> list[Path]:
    """tSNR before and after, MATLAB's and ffs's, on one scale; both g-factor maps; and a
    voxel's series. ffs here is the parity recipe (MATLAB's estimator and overlap).
    Without MATLAB, ffs's alone."""
    from matplotlib.figure import Figure

    w = Path(r.work)
    raw_p = _input_series(item, w)
    raw, aff = _vol4(raw_p)
    have_ref = (w / "ref/nordic.nii").exists()
    ffs = _vol4(w / "ffs/nordic.nii.gz")[0]
    ref = _vol4(w / "ref/nordic.nii")[0] if have_ref else ffs
    keep = min(raw.shape[-1], ref.shape[-1], ffs.shape[-1])
    keep -= int(r.metrics.get("reference", {}).get("noise_volumes") or 0)
    raw, ref, ffs = raw[..., :keep], ref[..., :keep], ffs[..., :keep]
    mu = raw.mean(-1)
    mask = mu > 0.25 * np.percentile(mu[mu > 0], 98)
    ts = {n: np.where(mask, tsnr(v), np.nan) for n, v in (("raw", raw), ("ref", ref), ("ffs", ffs))}
    hi = float(np.nanpercentile(ts["ffs"], 99))

    def gmap(path: Path) -> np.ndarray:
        g = np.squeeze(np.asarray(nib_load(path).dataobj, np.float32))
        return g[..., 0] if g.ndim == 4 else g

    g_ffs = gmap(w / "ffs/nordic_gfactor.nii.gz")
    g_ref = gmap(w / "ref/gfactor_nordic.nii") if have_ref else g_ffs
    # each tool's g map on its own scale (MATLAB's is in raw noise units): over its median
    g_ref = g_ref / max(float(np.median(g_ref[mask])), 1e-12)
    g_ffs = g_ffs / max(float(np.median(g_ffs[mask])), 1e-12)
    g_hi = float(np.nanpercentile(g_ref[mask], 99))
    rows = [_axial_row(f"tSNR, raw\n0 to {hi:.0f}", ts["raw"], aff, 0, hi, "viridis", mask)]
    if have_ref:
        rows.append(_axial_row("tSNR,\nNIFTI_NORDIC", ts["ref"], aff, 0, hi, "viridis", mask))
    rows.append(_axial_row("tSNR,\nffs_nordic", ts["ffs"], aff, 0, hi, "viridis", mask))
    g_rows = [("MATLAB", g_ref)] if have_ref else []
    for who, g in [*g_rows, ("ffs", g_ffs)]:
        label = f"g-factor, {who}\n/ median, 0 to {g_hi:.1f}"
        rows.append(_axial_row(label, np.where(mask, g, np.nan), aff, 0, g_hi, "magma", mask))
    v = np.where(mask, ts["raw"], np.nan)
    med = np.nanmedian(v)
    i, j, z = np.unravel_index(int(np.nanargmin(np.abs(v - med))), v.shape)
    tr = float(nib_load(raw_p).header.get_zooms()[3]) or 1.0
    n = min(keep, int(round(90 / tr)))
    t = np.arange(n) * tr
    m0 = max(float(mu[i, j, z]), 1e-6)

    def pct(x: np.ndarray) -> np.ndarray:
        return (x[i, j, z, :n] - m0) / m0 * 100

    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 2.8), dpi=100)
        ax = fig.subplots()
        ax.plot(t, pct(raw), color=style.MUTED, lw=0.9, label="raw")
        if have_ref:
            ax.plot(t, pct(ref), color=REF_COLOUR, lw=3.2, alpha=0.9, label="NIFTI_NORDIC")
        ax.plot(t, pct(ffs), color=FFS_COLOUR, lw=1.1, label="ffs_nordic")
        ax.set_xlabel("seconds")
        ax.set_ylabel("% of mean")
        ax.set_title(f"A voxel at the median raw tSNR ({med:.0f})", loc="left")
        ax.legend(loc="upper right", ncols=3)
        fig.tight_layout()
        plots = render.figure_image(fig)
    body = render.vstack([render.montage(rows, label_w=LABEL_W), plots])
    i_ = r.metrics.get("intrinsic", {})
    parts = [f"raw {i_['tsnr_raw']:.0f}"] if "tsnr_raw" in i_ else []
    parts += [f"MATLAB {i_['tsnr_ref']:.0f}"] if "tsnr_ref" in i_ else []
    parts += [f"ffs {i_['tsnr_ffs']:.0f}"] if "tsnr_ffs" in i_ else []
    parts += (
        [f"ffs default recipe {i_['tsnr_ffs_default']:.0f}"] if "tsnr_ffs_default" in i_ else []
    )
    cap = (
        f"NORDIC on magnitude and phase. Median tSNR in the head: {', '.join(parts)}. The "
        "g-factor maps are each tool's own estimate of the noise amplification."
    )
    return [_finish(item, r, body, out, cap)]


def fig_physio(item, r, out: Path) -> list[Path]:
    """Cardiac and respiratory cycles read from the images alone, against the recording.

    The map is where ffs_physio found the pulse (its cardiac weight). The traces put the
    recorded cycle phase (from the ECG's R peaks) beside the phase ffs_physio gives every
    slice at its own acquisition time, merged in time order; the bars are the phase
    locking per slice."""
    import json

    from matplotlib.figure import Figure

    from ..benchmark.checks.physio import _read_physio, _recording

    w = Path(r.work)
    z = np.load(w / "truth.npz")
    times = z["times"]
    wmap, aff = _vol4(w / "ffs/run.cardiac_weight.nii.gz")
    wmap = np.squeeze(wmap)
    mean = np.asarray(nib_load(_input_series(item, w)).dataobj[..., :10], np.float32).mean(-1)
    mask = mean > 0.25 * np.percentile(mean[mean > 0], 98)
    w_hi = float(np.percentile(np.abs(wmap[mask]), 99.5)) or 1.0
    rows = [
        _axial_row("mean EPI", mean, aff, 0, float(np.percentile(mean, 99.5)), "gray", mask),
        _axial_row("cardiac weight", np.where(mask, np.abs(wmap), np.nan), aff, 0, w_hi, "inferno", mask),
    ]  # fmt: skip
    order = np.argsort(times.ravel())
    tt = times.ravel()[order]
    m = r.metrics.get("truth", {})
    belt = None
    phys = _input_path(item, w, "_physio.tsv.gz")
    meta = json.loads(phys.with_name(phys.name.replace(".tsv.gz", ".json")).read_text())
    rec = _recording(_read_physio(phys, meta), meta)
    if "respiratory" in rec:
        bt, bx = rec["respiratory"]
        step = max(1, int(float(meta["SamplingFrequency"]) / 25))
        bt, bx = bt[::step], bx[::step]
        belt = (bt, (bx - bx.mean()) / (bx.std() or 1))

    t0 = 60.0
    with style.mpl_style():
        n_ax = 4 if belt is not None and "resp_phi_ffs" in z else 3
        fig = Figure(figsize=(style.WIDTH / 100, 1.95 * n_ax + 0.4), dpi=100)
        axes = list(fig.subplots(n_ax, 1))
        ax = axes[0]
        win = (tt >= t0) & (tt <= t0 + 12)
        if "card_phi_rec" in z:
            ax.plot(
                tt[win],
                np.cos(z["card_phi_rec"].ravel()[order][win]),
                color=REF_COLOUR,
                lw=3.2,
                alpha=0.9,
                label="from the ECG",
            )
        ax.plot(
            tt[win],
            np.cos(z["card_phi_ffs"].ravel()[order][win]),
            color=FFS_COLOUR,
            lw=1.1,
            label="ffs_physio, from the images",
        )
        pk = z["card_peaks"]
        for p in pk[(pk >= t0) & (pk <= t0 + 12)]:
            ax.axvline(p, color=style.MUTED, lw=0.6, zorder=0)
        ax.set_ylabel("cos(phase)")
        ax.set_xlabel("seconds")
        plv_s = m.get("card_plv")
        curve = None
        if "card_phi_rec" in z and pk.size > 2:
            from ..benchmark.checks.physio import lag_curve

            curve = lag_curve(pk, z["card_phi_ffs"], times, z["card_ok"])
        ax.set_title(
            f"Cardiac cycle, 12 s; R peaks as lines. Phase locking {plv_s:.3f}"
            if plv_s
            else "Cardiac cycle",
            loc="left",
        )
        ax.legend(loc="upper right", ncols=2)

        ax = axes[1]
        if pk.size > 2:
            mid = 0.5 * (pk[1:] + pk[:-1])
            ax.plot(mid, 60 / np.diff(pk), color=REF_COLOUR, lw=2.4, alpha=0.9, label="ECG")
        ffs_rate = None
        rates = w / "ffs/run.rates.tsv"
        if rates.exists():
            rt = np.genfromtxt(rates, dtype=None, names=True, delimiter="\t", encoding=None)
            sel = rt["band"] == "cardiac"
            ffs_rate = (rt["time_s"][sel], rt["rate_per_min"][sel])
            ax.plot(*ffs_rate, color=FFS_COLOUR, lw=1.3, label="ffs_physio")
        ax.set_ylabel("beats / min")
        ax.set_xlabel("seconds")
        ax.set_title(
            f"Heart rate over the run: ECG {m.get('card_rate_rec_per_min', 0):.1f}, ffs {m.get('card_rate_ffs_per_min', 0):.1f} per min",
            loc="left",
        )
        ax.legend(loc="upper right", ncols=2)

        ax = axes[2]
        if curve is not None:
            lags, v, _ = curve
            i = int(np.argmax(v))
            ax.plot(lags * 1000, v, color=FFS_COLOUR, lw=1.6)
            ax.axvline(lags[i] * 1000, color=style.INK2, lw=1)
            ax.axvline(0, color=style.MUTED, lw=0.6)
            ax.set_title(
                f"Locking against the recording's delay: best {lags[i] * 1000:.0f} ms after the "
                f"R peak (+{v[i] - v[int(np.argmin(np.abs(lags)))]:.4f}); only the heart "
                "rate's variation decides it",
                loc="left",
            )
        ax.set_xlabel("recorded beats shifted by (ms)")
        ax.set_ylabel("phase locking")
        if n_ax == 4 and belt is not None:
            ax = axes[3]
            bwin = (belt[0] >= 30) & (belt[0] <= 120)
            ax.plot(
                belt[0][bwin], belt[1][bwin], color=REF_COLOUR, lw=2.4, alpha=0.9, label="belt (z)"
            )
            rwin = (tt >= 30) & (tt <= 120)
            ax.plot(
                tt[rwin],
                np.cos(z["resp_phi_ffs"].ravel()[order][rwin]),
                color=FFS_COLOUR,
                lw=1.1,
                label="ffs_physio cos(phase)",
            )
            ax.set_xlabel("seconds")
            ax.set_title(
                f"Breathing, 90 s: ffs median {m.get('resp_rate_ffs_per_min', 0):.0f} per min",
                loc="left",
            )
            ax.legend(loc="upper right", ncols=2)
        fig.tight_layout()
        plots = render.figure_image(fig)
    body = render.vstack([render.montage(rows, label_w=LABEL_W), plots])
    cap = (
        "ffs_physio reads the cardiac and breathing cycles from the magnitude and phase "
        "images alone; the recording plays no part. The ECG is the judge for the heart. "
        "The pulse reaches the brain after the R peak (and a fingertip after the brain), "
        "so the recording is also scored shifted by the delay that locks best; a steady "
        "heart leaves that delay broad, a varying one pins it. The belt is drawn for breathing but not scored: on this run it "
        "has energy at two rates (about 18 and 27 per minute)."
    )
    return [_finish(item, r, body, out, cap)]


def fig_blipflip(item, r, out: Path) -> list[Path]:
    """After correction the two polarities should be one image: each tool's |up - down|
    on one scale (agreement goes dark), then the fields. 3dQwarp appears when AFNI ran."""
    w = Path(r.work)

    def vol(p: Path) -> np.ndarray:
        return np.squeeze(np.asarray(nib_load(p).dataobj, np.float32))

    aff = nib_load(w / "up.nii.gz").affine
    raw = np.stack([vol(w / "up.nii.gz"), vol(w / "down.nii.gz")], -1)
    pairs = [("uncorrected", raw)]
    if (w / "topup/unwarped.nii.gz").exists():
        pairs.append(("topup", vol(w / "topup/unwarped.nii.gz")))
    if (w / "qwarp/up_dc.nii.gz").exists():
        qw = np.stack([vol(w / "qwarp/up_dc.nii.gz"), vol(w / "qwarp/down_dc.nii.gz")], -1)
        pairs.append(("3dQwarp -plusminus", qw))
    pairs.append(("ffs_blipflip", vol(w / "ffs_workhard/dc_unwarped.nii.gz")))
    mean = pairs[-1][1].mean(-1)
    mask = mean > 0.1 * np.percentile(mean, 98)
    scale = float(np.percentile(mean[mask], 98))
    cons = r.metrics.get("consistency", {})
    keys = {
        "uncorrected": "raw",
        "topup": "topup",
        "3dQwarp -plusminus": "qwarp",
        "ffs_blipflip": "ffs_workhard",
    }
    rows = [_axial_row("ffs corrected\nmean", mean, aff, 0, scale, "gray")]
    for name, pr in pairs:
        diff = np.where(mask, np.abs(pr[..., 0] - pr[..., 1]) / scale, np.nan)
        rr = cons.get(f"updown_r_{keys[name]}")
        label = f"{name}\n|up - down|, r {rr:.3f}" if rr is not None else f"{name}\n|up - down|"
        rows.append(_axial_row(label, diff, aff, 0, 0.5, "inferno", mask))
    fields = []
    if (w / "topup/field.nii.gz").exists():
        fields.append(("topup", vol(w / "topup/field.nii.gz")))
    fields.append(("ffs_blipflip", vol(w / "ffs_workhard/dc_field.nii.gz")))
    lim = float(np.percentile(np.abs(fields[0][1][mask]), 98)) or 1.0
    for name, f in fields:
        rows.append(
            _axial_row(
                f"field, {name}\n±{lim:.0f} Hz",
                np.where(mask, f, np.nan),
                aff,
                -lim,
                lim,
                DIVERGING,
                mask,
            )
        )
    body = render.montage(rows, label_w=LABEL_W)
    cap = (
        "A reversed phase-encoding pair at 7T. Each row of differences is one tool's two "
        "corrected images subtracted (a fraction of the brain's intensity; dark is "
        "agreement). topup and ffs_blipflip also correct the intensity the distortion "
        "piles up or spreads out; 3dQwarp -plusminus, as afni_proc runs it, aligns the "
        "pair without that, which this judge counts against it."
    )
    return [_finish(item, r, body, out, cap)]


MNI_ROWS = (  # (folder, label, cohort tool key)
    ("ffs_qwarp", "ffs_qwarp", "qwarp"),
    ("ffs_optiwarp_hs", "ffs_optiwarp", "optiwarp_hs"),
    ("ffs_formwarp", "ffs_formwarp\n(ANTs' SyN flags)", "formwarp"),
    ("fireants", "FireANTs SyN", "fireants"),
)


def _label_agreement(paths: list[Path]) -> np.ndarray:
    """Per voxel, the share of subject pairs that put the same label there, over the pairs
    where either subject has one; NaN where no subject does."""
    import itertools

    labs = [np.asarray(nib_load(p).dataobj, np.int32) for p in paths]
    agree = np.zeros(labs[0].shape, np.float32)
    seen = np.zeros(labs[0].shape, np.float32)
    for a, b in itertools.combinations(labs, 2):
        either = (a > 0) | (b > 0)
        seen += either
        agree += either & (a == b)
    return np.where(seen > 0, agree / np.maximum(seen, 1), np.nan)


def fig_warp_mni(item, r, out: Path) -> list[Path]:
    """Where the subjects' manual labels land on each other in the template, per tool.

    Each row is every pair of subjects compared voxel by voxel (bright: the same label in
    both); the plot puts this run's pairwise Dice beside the bench's whole cohort."""
    from matplotlib.figure import Figure

    w = Path(r.work)
    units = sorted(
        (d for d in w.iterdir() if (d / "prep/tmpl_brain.nii.gz").exists()), key=lambda d: d.name
    )
    tmpl = nib_load(units[0] / "prep/tmpl_brain.nii.gz")
    aff = tmpl.affine
    tv = np.asarray(tmpl.dataobj, np.float32)
    tmask = np.asarray(nib_load(units[0] / "prep/tmpl_mask.nii.gz").dataobj) > 0
    coh = r.metrics.get("cohort", {})
    bench = item.bench_cohort.get("pair_dice_mean", {})
    n_bench = item.bench_cohort.get("n", "")

    def label(name: str, key: str) -> str:
        here = coh.get(f"pair_dice_mean_{key}")
        b = bench.get(key)
        lines = [name] + ([f"pair Dice {here:.3f} here"] if here is not None else [])
        return "\n".join(lines + ([f"bench {b:.3f}"] if b is not None else []))

    rows = [
        _axial_row(
            "MNI152 2009\ntemplate", tv, aff, 0, float(np.percentile(tv[tmask], 99)), "gray", tmask
        )
    ]
    aff_paths = [u / "ffs_qwarp/labels_affine_mni.nii.gz" for u in units]
    if all(p.exists() for p in aff_paths):
        rows.append(
            _axial_row(
                "affine only\n(ffs_allineate)",
                _label_agreement(aff_paths),
                aff,
                0,
                1,
                "inferno",
                tmask,
            )
        )
    drawn = []
    for folder, name, key in MNI_ROWS:
        paths = [u / folder / "labels_mni.nii.gz" for u in units]
        if all(p.exists() for p in paths):
            rows.append(
                _axial_row(label(name, key), _label_agreement(paths), aff, 0, 1, "inferno", tmask)
            )
            drawn.append(key)
    body = [render.montage(rows, label_w=LABEL_W)]

    tools = [("sswarper", "@SSwarper"), ("ants", "ANTs SyN"), ("formwarp", "ffs_formwarp"),
             ("fireants", "FireANTs SyN"), ("qwarp", "ffs_qwarp"), ("optiwarp_hs", "ffs_optiwarp")]  # fmt: skip
    tools = [(k, n) for k, n in tools if k in bench or f"pair_dice_mean_{k}" in coh]
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 0.42 * len(tools) + 1.1), dpi=100)
        ax = fig.add_axes(
            (0.22, 0.75 / (0.42 * len(tools) + 1.1), 0.7, 1 - 1.15 / (0.42 * len(tools) + 1.1))
        )
        y = np.arange(len(tools))
        for yi, (k, _) in zip(y, tools, strict=True):
            ffs = k in ("formwarp", "qwarp", "optiwarp_hs")
            if k in bench:
                ax.barh(
                    yi, bench[k], color=FFS_COLOUR if ffs else REF_COLOUR, height=0.6, alpha=0.55
                )
                ax.text(
                    bench[k] - 0.002,
                    yi,
                    f"{bench[k]:.3f}",
                    va="center",
                    ha="right",
                    fontsize=10,
                    color=style.INK,
                )
            if (v := coh.get(f"pair_dice_mean_{k}")) is not None:
                ax.plot([v], [yi], "o", color=style.INK, ms=7)
        ax.set_yticks(y, [n for _, n in tools], fontsize=10)
        lo = min(
            [bench[k] for k, _ in tools if k in bench]
            + [coh.get(f"pair_dice_mean_{k}", 1) for k, _ in tools]
        )
        ax.set_xlim(
            max(0.0, lo - 0.06),
            max(
                [*bench.values(), *(v for v in coh.values() if isinstance(v, float) and v < 1)],
                default=1,
            )
            + 0.04,
        )
        ax.invert_yaxis()
        ax.set_xlabel(f"manual labels, mean Dice between subjects in the template (bars: bench, {n_bench} subjects; "
                      f"dots: the {len(units)} run here)")  # fmt: skip
        ax.grid(axis="y", visible=False)
        body.append(render.figure_image(fig))
    cap = (
        "Mindboggle-101 heads, each with its brain extraction and manual DKT31 cortical labels "
        "(Klein & Tourville 2012). The labels follow each subject's warp into the template; "
        "where two subjects' labels coincide is anatomy matched, which the warp's own cost "
        "never sees. Rows: share of subject pairs labelling each voxel alike. @SSwarper and "
        "ANTs take 1.5-2 h and ~20 min a subject on 6 cores, so their times and scores are "
        "the bench's; everything else ran here."
    )
    return [_finish(item, r, render.vstack(body), out, cap)]


def nib_load(path: Path):
    import nibabel as nib

    return nib.load(str(path))


def _vol4(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib_load(path)
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


MAKERS = {
    "generic": fig_generic,
    "moco": fig_moco,
    "allineate": fig_allineate,
    "locomoco": fig_locomoco,
    "pair": fig_pair,
    "firstlevel": fig_firstlevel,
    "tproject": fig_tproject,
    "slicetime": fig_slicetime,
    "nordic": fig_nordic,
    "physio": fig_physio,
    "blipflip": fig_blipflip,
    "warp_mni": fig_warp_mni,
}


def movie(item, r, out: Path) -> list[Path]:
    """Re-run the item's ffs command with its movie on, untimed: the timing is the plain run."""
    import shutil

    from .runner import DIM, RESET, say

    tool = item.movie
    drop, add, made = MOVIE_RECIPES[tool]
    cmd = next((list(c) for c in r.raw_commands if Path(c[0]).name == tool), None)
    if cmd is None:
        return []
    scratch = Path(r.work) / "movie_run"
    scratch.mkdir(exist_ok=True)
    cmd = [a for a in cmd if a not in drop]
    i = cmd.index("-prefix") + 1
    ext = ".nii.gz" if cmd[i].endswith(".nii.gz") else ""
    cmd[i] = str(scratch / f"m{ext}")
    stem = str(scratch / "m")
    dest = out / "movies" / f"{item.name}.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd += [a.format(dest=dest) for a in add]
    say(
        f"    {DIM}making the movie (untimed): {tool} ... {' '.join(a.format(dest=dest.name) for a in add) or 'with its flow movie on'}{RESET}"
    )
    with open(scratch / "movie.log", "w") as log:
        subprocess.run(cmd, cwd=scratch, stdout=log, stderr=subprocess.STDOUT, check=True)
    got = Path(made.format(dest=dest, stem=stem))
    if got != dest and got.exists():
        shutil.move(got, dest)
    if not dest.exists():  # no ffmpeg: the tools fall back to a gif beside it
        dest = next(iter(sorted(dest.parent.glob(f"{item.name}.*"))), dest)
    return [dest] if dest.exists() else []
