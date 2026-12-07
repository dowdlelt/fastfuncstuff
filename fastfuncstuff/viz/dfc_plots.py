"""Publication figures and MP4/GIF movies for ``ffs_plexica`` and ``ffs_dynaica``.

Reuses:
* :mod:`fastfuncstuff.dynamics.plots` — curated ``STATE_COLORS``, ``SEQUENTIAL``,
  and ``DIVERGING`` colormaps and recessive axis styling.
* :mod:`fastfuncstuff.surface.render` — headless z-buffer cortical rendering
  for dual magnitude+phase maps, N-depth laminar strips, state galleries, and
  looping phase-delay wave movies.
* :mod:`fastfuncstuff.viz.encode` — ffmpeg MP4 / imageio GIF movie encoding.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import cm
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from fastfuncstuff.dynamics.plots import (
    _INK,
    _INK2,
    _SURFACE,
    DIVERGING,
    SEQUENTIAL,
    _style_axes,
    state_colors,
)
from fastfuncstuff.viz.encode import default_movie_format, movie_path, write_movie

matplotlib.use("Agg")


def _cmap_lut(name_or_cmap) -> np.ndarray:
    """Convert a matplotlib colormap name or object into a ``(256, 3)`` uint8 LUT."""
    cmap = plt.get_cmap(name_or_cmap) if isinstance(name_or_cmap, str) else name_or_cmap
    rgb = cmap(np.linspace(0.0, 1.0, 256))[:, :3]
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _fig_to_rgb(fig) -> np.ndarray:
    """Rasterize a matplotlib Figure into an ``(H, W, 3)`` uint8 RGB array."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[..., :3].copy()


def _make_hemi_scenes(
    hemispheres: dict,
    values_by_hemi: dict[str, np.ndarray],
    keep_by_hemi: dict[str, np.ndarray],
    table: np.ndarray,
    lo: float,
    hi: float,
    views: list[str],
    *,
    surface_state: str = "inflated",
) -> dict:
    """Build :class:`HemiScene` objects for :func:`surface.render.render_figure`."""
    from fastfuncstuff.surface.render import HemiScene, Overlay, underlay_field

    scenes = {}
    for h, hemi in hemispheres.items():
        if h not in values_by_hemi:
            continue
        state = surface_state if surface_state in hemi.states else next(iter(hemi.states))
        coords = hemi.states[state]
        n_v = int(coords.shape[0])
        curv = getattr(hemi, "curv", None)
        underlay = underlay_field(curv, "binary" if curv is not None else "off", n_v)
        ov = Overlay(
            values=np.asarray(values_by_hemi[h], dtype=np.float32),
            keep=np.asarray(keep_by_hemi[h], dtype=bool),
            table=table,
            lo=float(lo),
            hi=float(hi),
        )
        scenes[h] = HemiScene(
            hemi=h,
            positions={v: coords for v in views},
            faces={v: hemi.faces for v in views},
            underlay=underlay,
            underlay_mode="binary" if curv is not None else "off",
            overlay=ov,
            closed={v: (v != "flat") for v in views},
        )
    return scenes


# ---------------------------------------------------------------------------
# ffs_plexica figures & movies
# ---------------------------------------------------------------------------


def plot_plexica_summary(result, out_path: str | Path, *, max_comps: int = 6) -> Path:
    """Multi-panel QC & summary figure for ``ffs_plexica`` (CPCA / CICA / TICA)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_comp = int(result.loadings.shape[0])
    has_depth = result.depth_propagation is not None
    n_rows = 2 if has_depth else 2
    fig = plt.figure(figsize=(13.5, 8.2 if has_depth else 7.2), facecolor=_SURFACE)
    gs = fig.add_gridspec(n_rows, 2, hspace=0.38, wspace=0.28)

    # Panel 1: Explained variance scree.
    ax1 = fig.add_subplot(gs[0, 0], facecolor=_SURFACE)
    _style_axes(ax1)
    idx = np.arange(1, n_comp + 1)
    ev = result.explained_variance_ratio * 100.0
    ax1.bar(idx, ev, color="#2a78d6", alpha=0.85, label="Component %")
    ax1.plot(idx, np.cumsum(ev), color="#e34948", marker="o", lw=1.8, ms=4, label="Cumulative %")
    ax1.set_xlabel("Component")
    ax1.set_ylabel("Variance explained (%)")
    rot_tag = f" ({result.rotation})" if result.rotation else ""
    ax1.set_title(f"{result.method.upper()}{rot_tag} — Variance Explained", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8)

    # Panel 2: Dominant frequency per component.
    ax2 = fig.add_subplot(gs[0, 1], facecolor=_SURFACE)
    _style_axes(ax2)
    freqs = result.dominant_freq_hz
    ax2.bar(idx, freqs, color="#1baf7a", alpha=0.85)
    ax2.set_xlabel("Component")
    ax2.set_ylabel("Dominant frequency (Hz)")
    ax2.set_title("Dominant Temporal Frequency", fontweight="bold")
    for i, f in enumerate(freqs):
        if f > 0:
            ax2.text(
                i + 1,
                f + 0.002,
                f"{1.0 / f:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7,
                color=_INK2,
            )

    # Panel 3: Top component temporal courses (real + envelope).
    ax3 = fig.add_subplot(gs[1, 0], facecolor=_SURFACE)
    _style_axes(ax3)
    k_show = min(max_comps, n_comp, 5)
    t_sec = np.arange(result.scores.shape[0], dtype=np.float64) * result.tr
    cols = state_colors(k_show)
    for ci in range(k_show):
        s = result.scores[:, ci]
        real_s = np.real(s)
        scale = float(np.max(np.abs(s))) or 1.0
        offset = (k_show - 1 - ci) * 2.4
        ax3.plot(t_sec, real_s / scale + offset, color=cols[ci], lw=1.0, alpha=0.9)
        if np.iscomplexobj(s):
            env = np.abs(s) / scale
            ax3.fill_between(t_sec, offset - env, offset + env, color=cols[ci], alpha=0.14)
        ax3.text(t_sec[0], offset + 0.6, f"C{ci + 1}", fontsize=8, color=_INK, fontweight="bold")
    ax3.set_yticks([])
    ax3.set_xlabel("Time (s)")
    ax3.set_title("Top Component Timecourses (real + amplitude envelope)", fontweight="bold")

    # Panel 4: Cross-depth lag heatmap (if depth propagation present) or phase histogram.
    ax4 = fig.add_subplot(gs[1, 1], facecolor=_SURFACE)
    _style_axes(ax4)
    if has_depth:
        dp = result.depth_propagation
        mat = dp.comp_depth_lag_s  # (K, D)
        vmax = max(float(np.nanmax(np.abs(mat))), 0.25)
        im = ax4.imshow(mat, aspect="auto", cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        ax4.set_xticks(np.arange(dp.n_depths))
        ax4.set_xticklabels([f"{f:.2f}" for f in dp.depth_fracs])
        ax4.set_yticks(np.arange(n_comp))
        short_tag = {
            "bold_vascular_lag": "VASC",
            "non_bold_sync": "SYNC",
            "laminar_nonmonotonic": "LAM",
            "laminar_inverted": "INV",
        }
        ylabels = [
            f"C{i + 1} [{short_tag.get(dp.classification[i], '?')} r={dp.spearman_r[i]:+.2f}]"
            for i in range(n_comp)
        ]
        ax4.set_yticklabels(ylabels, fontsize=7.5)
        ax4.set_xlabel("Cortical depth fraction (0=white, 1=pial)")
        ax4.set_title("Cross-Depth Lag (s, rel. mid-depth)", fontweight="bold")
        cb = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
        cb.set_label("Lag (s)", fontsize=8, color=_INK2)
    else:
        # Phase distribution of top component (weighted by magnitude).
        ph = np.angle(result.loadings[0])
        mag = np.abs(result.loadings[0])
        ax4.hist(ph, bins=36, weights=mag, color="#4a3aa7", alpha=0.8)
        ax4.set_xlim(-np.pi, np.pi)
        ax4.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax4.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$+\pi/2$", r"$+\pi$"])
        ax4.set_xlabel("Spatial phase (rad)")
        ax4.set_ylabel("Magnitude-weighted count")
        ax4.set_title("Component 1 Phase Distribution", fontweight="bold")

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)
    return out_path


def _draw_timecourse_and_fft(
    ax_tc,
    ax_fft,
    score_k: np.ndarray,
    tr: float,
    *,
    dark: bool = True,
) -> None:
    """Plot zero-lag component timecourse Re(s_k) and its FFT power spectrum."""
    fg = "#e6e6e6" if dark else _INK
    fg2 = "#a8a8a8" if dark else _INK2
    bg = "#18181e" if dark else _SURFACE
    ax_tc.set_facecolor(bg)
    ax_fft.set_facecolor(bg)
    for ax in (ax_tc, ax_fft):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(fg2)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=fg2, labelsize=8)

    real_s = np.real(score_k).astype(np.float64)
    real_s = real_s - real_s.mean()
    n_t = real_s.size
    t_sec = np.arange(n_t, dtype=np.float64) * tr

    ax_tc.plot(t_sec, real_s, color="#5aa9ff" if dark else "#2a78d6", lw=1.1)
    if np.iscomplexobj(score_k):
        env = np.abs(score_k)
        ax_tc.fill_between(t_sec, -env, env, color="#5aa9ff" if dark else "#2a78d6", alpha=0.14)
    ax_tc.axhline(0.0, color=fg2, lw=0.6, ls="--", alpha=0.6)
    ax_tc.set_xlim(t_sec[0], t_sec[-1] if n_t > 1 else 1.0)
    ax_tc.set_xlabel("Time (s)", color=fg2, fontsize=8.5)
    ax_tc.set_ylabel("Amplitude", color=fg2, fontsize=8.5)
    ax_tc.set_title(
        "Timecourse (zero-lag Re(s) + envelope)", color=fg, fontsize=9.5, fontweight="bold"
    )

    freqs = np.fft.rfftfreq(n_t, d=tr)
    power = np.abs(np.fft.rfft(real_s)) ** 2
    if power.size > 1:
        power[0] = 0.0
    p_norm = power / max(float(power.max()), 1e-12)
    ax_fft.plot(freqs, p_norm, color="#3dd6a3" if dark else "#1baf7a", lw=1.2)
    ax_fft.fill_between(freqs, 0.0, p_norm, color="#3dd6a3" if dark else "#1baf7a", alpha=0.22)
    if freqs.size > 1:
        pk = int(np.argmax(power))
        f_pk = float(freqs[pk])
        ax_fft.axvline(f_pk, color="#ff6b6b", ls="--", lw=1.1)
        per_str = f" ({1.0 / f_pk:.1f}s)" if f_pk > 1e-4 else ""
        ax_fft.text(
            f_pk,
            0.92,
            f" {f_pk:.3f} Hz{per_str}",
            color="#ff8585" if dark else "#c92a2a",
            fontsize=8,
            fontweight="bold",
            va="top",
        )
    ax_fft.set_xlim(0.0, float(freqs[-1]) if freqs.size else 0.5)
    ax_fft.set_ylim(0.0, 1.08)
    ax_fft.set_xlabel("Frequency (Hz)", color=fg2, fontsize=8.5)
    ax_fft.set_ylabel("Norm. Power", color=fg2, fontsize=8.5)
    ax_fft.set_title("FFT Power Spectrum", color=fg, fontsize=9.5, fontweight="bold")


def render_complex_surface_figure(
    hemispheres: dict,
    mag_by_hemi: dict[str, np.ndarray],
    phase_by_hemi: dict[str, np.ndarray],
    out_path: str | Path,
    *,
    title: str = "Complex Component",
    views: list[str] | None = None,
    width: int = 1200,
    mag_percentile: float = 70.0,
    lag_slope_by_hemi: dict[str, np.ndarray] | None = None,
    score_k: np.ndarray | None = None,
    tr: float = 1.0,
    phase_cmap: str = "twilight",
) -> Path:
    """Dual cortical surface figure: Magnitude + Phase (+ Depth Lag Slope) + Timecourse & FFT."""
    from fastfuncstuff.surface.render import render_figure

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    views = views or ["lateral", "medial"]

    all_mag = np.concatenate([m.ravel() for m in mag_by_hemi.values()])
    mag_thr = (
        float(np.percentile(all_mag[all_mag > 0], mag_percentile)) if np.any(all_mag > 0) else 0.0
    )
    mag_hi = float(np.percentile(all_mag[all_mag > 0], 98.5)) if np.any(all_mag > 0) else 1.0
    keep_by_hemi = {h: (m >= mag_thr) & np.isfinite(m) for h, m in mag_by_hemi.items()}

    mag_scenes = _make_hemi_scenes(
        hemispheres, mag_by_hemi, keep_by_hemi, _cmap_lut("inferno"), mag_thr, mag_hi, views
    )
    mag_img = np.asarray(
        render_figure(mag_scenes, views, width=width, background=(18, 18, 22)).convert("RGB")
    )

    phase_scenes = _make_hemi_scenes(
        hemispheres, phase_by_hemi, keep_by_hemi, _cmap_lut(phase_cmap), -np.pi, np.pi, views
    )
    phase_img = np.asarray(
        render_figure(phase_scenes, views, width=width, background=(18, 18, 22)).convert("RGB")
    )

    panels = [
        ("Magnitude", mag_img, "inferno", (mag_thr, mag_hi)),
        ("Phase (rad, + = lagging)", phase_img, phase_cmap, (-np.pi, np.pi)),
    ]

    if lag_slope_by_hemi is not None:
        all_lag = np.concatenate([v.ravel() for v in lag_slope_by_hemi.values()])
        lag_max = (
            float(np.percentile(np.abs(all_lag[np.isfinite(all_lag)]), 96)) if all_lag.size else 1.0
        )
        lag_max = max(lag_max, 0.2)
        lag_scenes = _make_hemi_scenes(
            hemispheres,
            lag_slope_by_hemi,
            keep_by_hemi,
            _cmap_lut(DIVERGING),
            -lag_max,
            lag_max,
            views,
        )
        lag_img = np.asarray(
            render_figure(lag_scenes, views, width=width, background=(18, 18, 22)).convert("RGB")
        )
        panels.append(("Cross-Depth Lag Slope (s/ribbon)", lag_img, DIVERGING, (-lag_max, lag_max)))

    has_tc = score_k is not None
    n_rows = len(panels) + (1 if has_tc else 0)
    ratios = [1.0] * len(panels) + ([0.52] if has_tc else [])
    fig = plt.figure(
        figsize=(11.2, 4.1 * len(panels) + (2.4 if has_tc else 0.0)), facecolor="#121216"
    )
    gs = fig.add_gridspec(n_rows, 1, height_ratios=ratios, hspace=0.26)
    fig.suptitle(title, color="#f2f2f2", fontsize=13, fontweight="bold", y=0.995)

    for row_i, (label, img, cmap_obj, (vmin, vmax)) in enumerate(panels):
        ax = fig.add_subplot(gs[row_i, 0])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(label, color="#e6e6e6", fontsize=10.5, pad=4)
        sm = cm.ScalarMappable(
            cmap=plt.get_cmap(cmap_obj) if isinstance(cmap_obj, str) else cmap_obj
        )
        sm.set_clim(vmin, vmax)
        cb = fig.colorbar(sm, ax=ax, fraction=0.022, pad=0.01)
        cb.ax.yaxis.set_tick_params(color="#cccccc", labelcolor="#cccccc", labelsize=8)

    if has_tc:
        gs_bot = gs[len(panels), 0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.22)
        _draw_timecourse_and_fft(
            fig.add_subplot(gs_bot[0, 0]),
            fig.add_subplot(gs_bot[0, 1]),
            score_k,
            tr,
            dark=True,
        )

    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#121216")
    plt.close(fig)
    return out_path


def _canonical_ras_with_affine(
    vol: np.ndarray, affine: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Reorient a 3-D volume AND its affine to closest canonical RAS."""
    if affine is None:
        return vol, np.eye(4, dtype=np.float64)
    import nibabel as nib

    aff = np.asarray(affine, dtype=np.float64)
    ornt = nib.orientations.io_orientation(aff)
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    xfm = nib.orientations.ornt_transform(ornt, ras)
    vol_ras = nib.orientations.apply_orientation(vol, xfm)
    inv_aff = nib.orientations.inv_ornt_aff(xfm, vol.shape)
    aff_ras = aff @ inv_aff
    return vol_ras, aff_ras


def _canonical_ras(vol: np.ndarray, affine: np.ndarray | None) -> np.ndarray:
    """Reorient a 3-D volume to closest canonical RAS so Sagittal/Coronal/Axial are upright."""
    return _canonical_ras_with_affine(vol, affine)[0]


def _slice_plane_mm(
    vol_ras: np.ndarray,
    aff_ras: np.ndarray,
    world_xyz: np.ndarray,
) -> tuple[list[tuple[str, np.ndarray, tuple[float, float, float, float]]], tuple[int, int, int]]:
    """Extract Sagittal, Coronal, and Axial 2-D slices at ``world_xyz`` (mm) with physical extents.

    Each entry is ``(label, img_2d, (left_mm, right_mm, bottom_mm, top_mm))`` with
    ``origin='lower'`` so two grids of different resolutions (e.g. 0.7 mm T1 underlay
    and 1.6 mm EPI overlay) composite in exact millimeter space without resampling either.
    """
    ijk = np.linalg.solve(aff_ras[:3, :3], world_xyz - aff_ras[:3, 3])
    nx, ny, nz = vol_ras.shape
    cx = int(np.clip(round(float(ijk[0])), 0, nx - 1))
    cy = int(np.clip(round(float(ijk[1])), 0, ny - 1))
    cz = int(np.clip(round(float(ijk[2])), 0, nz - 1))

    # Diagonal voxel sizes & origins in canonical RAS.
    dx, dy, dz = float(aff_ras[0, 0]), float(aff_ras[1, 1]), float(aff_ras[2, 2])
    ox, oy, oz = float(aff_ras[0, 3]), float(aff_ras[1, 3]), float(aff_ras[2, 3])
    x0, x1 = ox - 0.5 * dx, ox + (nx - 0.5) * dx
    y0, y1 = oy - 0.5 * dy, oy + (ny - 0.5) * dy
    z0, z1 = oz - 0.5 * dz, oz + (nz - 0.5) * dz

    # With origin='lower': row axis = vertical (S or A), col axis = horizontal (A or R).
    slices = [
        (f"Sagittal (x={world_xyz[0]:+.0f}mm)", vol_ras[cx, :, :].T, (y0, y1, z0, z1)),
        (f"Coronal (y={world_xyz[1]:+.0f}mm)", vol_ras[:, cy, :].T, (x0, x1, z0, z1)),
        (f"Axial (z={world_xyz[2]:+.0f}mm)", vol_ras[:, :, cz].T, (x0, x1, y0, y1)),
    ]
    return slices, (cx, cy, cz)


def _ras_boxes_overlap(
    shape_a: tuple[int, int, int],
    aff_a: np.ndarray,
    shape_b: tuple[int, int, int],
    aff_b: np.ndarray,
) -> bool:
    """Return True if two canonical RAS volumes overlap in scanner millimeter space."""
    for ax in range(3):
        a0 = float(aff_a[ax, 3])
        a1 = a0 + shape_a[ax] * float(aff_a[ax, ax])
        b0 = float(aff_b[ax, 3])
        b1 = b0 + shape_b[ax] * float(aff_b[ax, ax])
        lo_a, hi_a = min(a0, a1), max(a0, a1)
        lo_b, hi_b = min(b0, b1), max(b0, b1)
        if hi_a < lo_b or hi_b < lo_a:
            return False
    return True


def render_complex_volume_figure(
    vol_mag: np.ndarray,
    vol_phase: np.ndarray,
    out_path: str | Path,
    *,
    affine: np.ndarray | None = None,
    bg_vol: np.ndarray | None = None,
    bg_affine: np.ndarray | None = None,
    score_k: np.ndarray | None = None,
    tr: float = 1.0,
    title: str = "Complex Component (Volume)",
    mag_percentile: float = 78.0,
    phase_cmap: str = "twilight",
) -> Path:
    """3-plane canonical RAS volume figure: Magnitude + Phase + Timecourse & FFT.

    Supports a high-resolution anatomical underlay (``bg_vol`` + ``bg_affine``)
    composited in exact scanner RAS millimeters without resampling the component map.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vol_mag, aff_f = _canonical_ras_with_affine(vol_mag, affine)
    vol_phase, _ = _canonical_ras_with_affine(vol_phase, affine)

    nz = vol_mag[vol_mag > 0]
    mag_thr = float(np.percentile(nz, mag_percentile)) if nz.size else 0.0
    mag_hi = float(np.percentile(nz, 99.0)) if nz.size else 1.0
    if mag_hi <= mag_thr:
        mag_hi = mag_thr + 1e-4

    if nz.size:
        pk_ijk = np.array(
            np.unravel_index(int(np.argmax(vol_mag)), vol_mag.shape), dtype=np.float64
        )
    else:
        pk_ijk = np.array([s // 2 for s in vol_mag.shape], dtype=np.float64)
    world_xyz = aff_f[:3, :3] @ pk_ijk + aff_f[:3, 3]

    mag_sl, _ = _slice_plane_mm(vol_mag, aff_f, world_xyz)
    ph_sl, _ = _slice_plane_mm(vol_phase, aff_f, world_xyz)

    bg_sl = None
    if bg_vol is not None:
        bg_ras, aff_b = _canonical_ras_with_affine(
            bg_vol, bg_affine if bg_affine is not None else affine
        )
        if _ras_boxes_overlap(vol_mag.shape, aff_f, bg_ras.shape, aff_b):
            bg_pos = bg_ras[bg_ras > 0]
            hi_bg = float(np.percentile(bg_pos, 98.5)) if bg_pos.size else 1.0
            bg_norm = np.clip(bg_ras / max(hi_bg, 1e-6), 0.0, 1.0)
            bg_sl, _ = _slice_plane_mm(bg_norm, aff_b, world_xyz)
        else:
            print(
                "  ⚠️  -plot_underlay does not overlap functional volume in scanner RAS; skipping underlay"
            )

    has_tc = score_k is not None
    n_rows = 3 if has_tc else 2
    ratios = [1.0, 1.0, 0.72] if has_tc else [1.0, 1.0]
    fig = plt.figure(figsize=(11.5, 9.2 if has_tc else 6.8), facecolor="#121216")
    gs = fig.add_gridspec(n_rows, 1, height_ratios=ratios, hspace=0.28)
    fig.suptitle(title, color="#f2f2f2", fontsize=12.5, fontweight="bold", y=0.995)

    for row_i, (row_title, sl_list, cmap_name, vmin, vmax) in enumerate(
        [
            ("Magnitude", mag_sl, "inferno", mag_thr, mag_hi),
            ("Phase (rad, + = lagging)", ph_sl, phase_cmap, -np.pi, np.pi),
        ]
    ):
        gs_row = gs[row_i, 0].subgridspec(1, 3, wspace=0.06)
        im_last = None
        for col_i, (sname, sl, f_ext) in enumerate(sl_list):
            ax = fig.add_subplot(gs_row[0, col_i], facecolor="#0c0c10")
            if bg_sl is not None:
                _, bsl, b_ext = bg_sl[col_i]
                ax.imshow(
                    bsl,
                    cmap="gray",
                    vmin=0.0,
                    vmax=1.0,
                    origin="lower",
                    extent=b_ext,
                    interpolation="bilinear",
                )
            mask_sl = mag_sl[col_i][1] >= mag_thr
            masked = np.ma.masked_where(~mask_sl, sl)
            im_last = ax.imshow(
                masked,
                cmap=cmap_name,
                vmin=vmin,
                vmax=vmax,
                alpha=0.86,
                origin="lower",
                extent=f_ext,
                interpolation="nearest",
            )
            ax.set_xlim(f_ext[0], f_ext[1])
            ax.set_ylim(f_ext[2], f_ext[3])
            ax.set_aspect("equal")
            ax.set_axis_off()
            if row_i == 0:
                ax.set_title(sname, color="#cccccc", fontsize=9)
            if col_i == 0:
                ax.text(
                    0.02,
                    0.96,
                    row_title,
                    transform=ax.transAxes,
                    color="#f0f0f0",
                    fontsize=8.5,
                    fontweight="bold",
                    va="top",
                    bbox={"facecolor": "#121216", "alpha": 0.65, "edgecolor": "none", "pad": 2},
                )
        if im_last is not None:
            cax = fig.add_axes((0.92, 0.66 if row_i == 0 else 0.37, 0.015, 0.22))
            cb = fig.colorbar(im_last, cax=cax)
            cb.ax.yaxis.set_tick_params(color="#cccccc", labelcolor="#cccccc", labelsize=8)

    if has_tc:
        gs_bot = gs[2, 0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.22)
        _draw_timecourse_and_fft(
            fig.add_subplot(gs_bot[0, 0]),
            fig.add_subplot(gs_bot[0, 1]),
            score_k,
            tr,
            dark=True,
        )

    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#121216")
    plt.close(fig)
    return out_path


def render_depth_strip_figure(
    hemispheres: dict,
    mag_vd_by_hemi: dict[str, np.ndarray],
    phase_vd_by_hemi: dict[str, np.ndarray],
    depth_names: list[str],
    out_path: str | Path,
    *,
    title: str = "Cross-Depth Phase Profile",
    view: str = "lateral",
    width: int = 900,
    mag_percentile: float = 70.0,
    phase_cmap: str = "twilight",
) -> Path:
    """One row per cortical depth showing magnitude-masked phase on the cortex."""
    from fastfuncstuff.surface.render import render_figure

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_d = len(depth_names)

    all_mag = np.concatenate([m.ravel() for m in mag_vd_by_hemi.values()])
    mag_thr = (
        float(np.percentile(all_mag[all_mag > 0], mag_percentile)) if np.any(all_mag > 0) else 0.0
    )
    lut = _cmap_lut(phase_cmap)

    fig, axes = plt.subplots(n_d, 1, figsize=(10.0, 3.1 * n_d), facecolor="#121216")
    if n_d == 1:
        axes = [axes]
    fig.suptitle(title, color="#f2f2f2", fontsize=12.5, fontweight="bold", y=0.995)

    for d, (ax, dname) in enumerate(zip(axes, depth_names, strict=True)):
        vals = {h: arr[:, d] for h, arr in phase_vd_by_hemi.items()}
        keep = {
            h: (arr[:, d] >= mag_thr) & np.isfinite(arr[:, d]) for h, arr in mag_vd_by_hemi.items()
        }
        scenes = _make_hemi_scenes(hemispheres, vals, keep, lut, -np.pi, np.pi, [view])
        img = np.asarray(
            render_figure(scenes, [view], width=width, background=(18, 18, 22)).convert("RGB")
        )
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"Depth: {dname}", color="#e6e6e6", fontsize=10, pad=3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#121216")
    plt.close(fig)
    return out_path


def _draw_phase_dial(ax, angle_rad: float, *, phase_cmap: str = "twilight") -> None:
    """Compact polar phase-angle dial colored with ``phase_cmap`` at the current wave angle."""
    ax.set_facecolor("#18181e")
    theta = np.linspace(0.0, 2.0 * np.pi, 180)
    cmap = plt.get_cmap(phase_cmap)
    # Color ring around unit circle.
    for i in range(theta.size - 1):
        c = cmap(((theta[i] + np.pi) % (2.0 * np.pi)) / (2.0 * np.pi))
        ax.plot(
            [np.cos(theta[i]), np.cos(theta[i + 1])],
            [np.sin(theta[i]), np.sin(theta[i + 1])],
            color=c,
            lw=3.2,
        )
    # Sweeping needle.
    ax.plot(
        [0.0, 0.85 * np.cos(angle_rad)], [0.0, 0.85 * np.sin(angle_rad)], color="#ffffff", lw=2.2
    )
    ax.scatter(
        [0.85 * np.cos(angle_rad)], [0.85 * np.sin(angle_rad)], s=32, color="#ff6b6b", zorder=5
    )
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(
        f"Phase {np.degrees(angle_rad):5.1f}°", color="#e6e6e6", fontsize=9, fontweight="bold"
    )


def render_phase_wave_movie(
    frames_2d: np.ndarray,
    angles: np.ndarray,
    out_prefix: str | Path,
    *,
    hemispheres: dict | None = None,
    hemi_map_fn=None,
    volume_shape: tuple[int, int, int] | None = None,
    volume_mask: np.ndarray | None = None,
    affine: np.ndarray | None = None,
    bg_vol: np.ndarray | None = None,
    bg_affine: np.ndarray | None = None,
    score_k: np.ndarray | None = None,
    tr: float = 1.0,
    phase_cmap: str = "twilight",
    views: list[str] | None = None,
    width: int = 800,
    fps: int = 12,
    fmt: str | None = None,
    title: str = "Traveling Wave",
) -> str:
    """Render an all-in-one looping 0 -> 2*pi wave movie (maps + phase dial + timecourse + FFT)."""
    fmt = fmt or default_movie_format()
    dest = movie_path(str(out_prefix), fmt)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)

    vmax = float(np.percentile(np.abs(frames_2d), 98.5)) or 1.0
    thr = float(np.percentile(np.abs(frames_2d), 55.0))
    lut = _cmap_lut(DIVERGING)
    n_frames = int(frames_2d.shape[0])
    has_tc = score_k is not None
    score_phase = np.mod(np.angle(score_k), 2.0 * np.pi) if score_k is not None else None
    t_sec = np.arange(score_k.size, dtype=np.float64) * tr if score_k is not None else None
    rgb_frames: list[np.ndarray] = []

    def _add_bottom_curves(fig, gs_row, angle_rad: float) -> None:
        gs_bot = gs_row.subgridspec(1, 3, width_ratios=[0.55, 1.45, 1.0], wspace=0.26)
        _draw_phase_dial(fig.add_subplot(gs_bot[0, 0]), angle_rad, phase_cmap=phase_cmap)
        ax_tc = fig.add_subplot(gs_bot[0, 1])
        ax_fft = fig.add_subplot(gs_bot[0, 2])
        assert score_k is not None and score_phase is not None and t_sec is not None
        _draw_timecourse_and_fft(ax_tc, ax_fft, score_k, tr, dark=True)
        # Highlight TRs whose instantaneous phase is near the current movie angle.
        dphi = np.abs(np.angle(np.exp(1j * (score_phase - angle_rad))))
        hit = dphi < (np.pi / max(n_frames / 2.0, 6.0))
        if np.any(hit):
            real_s = np.real(score_k) - np.real(score_k).mean()
            ax_tc.scatter(t_sec[hit], real_s[hit], s=14, color="#ff6b6b", zorder=5)

    if hemispheres is not None and hemi_map_fn is not None:
        from fastfuncstuff.surface.render import render_figure

        views = views or ["lateral", "medial"]
        for fi in range(n_frames):
            per_hemi = hemi_map_fn(frames_2d[fi])
            keep = {h: np.abs(v) >= thr for h, v in per_hemi.items()}
            scenes = _make_hemi_scenes(
                hemispheres, per_hemi, keep, lut, -vmax, vmax, views, surface_state="inflated"
            )
            surf_img = np.asarray(
                render_figure(
                    scenes, views, width=width, supersample=1, background=(18, 18, 22)
                ).convert("RGB")
            )
            if has_tc:
                fig = plt.figure(figsize=(10.2, 7.2), dpi=100, facecolor="#121216")
                gs = fig.add_gridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.22)
                ax = fig.add_subplot(gs[0, 0])
                ax.imshow(surf_img)
                ax.set_axis_off()
                ax.set_title(
                    f"{title}  |  phase = {np.degrees(angles[fi]):5.1f}°",
                    color="#f0f0f0",
                    fontsize=11,
                    fontweight="bold",
                )
                _add_bottom_curves(fig, gs[1, 0], float(angles[fi]))
            else:
                fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=100, facecolor="#121216")
                ax.imshow(surf_img)
                ax.set_axis_off()
                ax.set_title(
                    f"{title}  |  phase = {np.degrees(angles[fi]):5.1f}°",
                    color="#f0f0f0",
                    fontsize=11,
                    fontweight="bold",
                )
            rgb_frames.append(_fig_to_rgb(fig))
            plt.close(fig)
    elif volume_shape is not None and volume_mask is not None:
        amp = np.max(np.abs(frames_2d), axis=0)
        amp_vol = np.zeros(volume_shape, dtype=np.float32)
        amp_vol[volume_mask] = amp
        amp_ras, aff_f = _canonical_ras_with_affine(amp_vol, affine)
        if np.any(amp_ras > 0):
            pk_ijk = np.array(
                np.unravel_index(int(np.argmax(amp_ras)), amp_ras.shape), dtype=np.float64
            )
        else:
            pk_ijk = np.array([s // 2 for s in amp_ras.shape], dtype=np.float64)
        world_xyz = aff_f[:3, :3] @ pk_ijk + aff_f[:3, 3]

        bg_sl = None
        if bg_vol is not None:
            b_ras, aff_b = _canonical_ras_with_affine(
                bg_vol, bg_affine if bg_affine is not None else affine
            )
            if _ras_boxes_overlap(amp_ras.shape, aff_f, b_ras.shape, aff_b):
                b_pos = b_ras[b_ras > 0]
                hi_b = float(np.percentile(b_pos, 98.5)) if b_pos.size else 1.0
                b_norm = np.clip(b_ras / max(hi_b, 1e-6), 0.0, 1.0)
                bg_sl, _ = _slice_plane_mm(b_norm, aff_b, world_xyz)

        vol = np.zeros(volume_shape, dtype=np.float32)
        for fi in range(n_frames):
            vol.fill(0.0)
            vol[volume_mask] = frames_2d[fi]
            v_ras, _ = _canonical_ras_with_affine(vol, affine)
            f_sl, _ = _slice_plane_mm(v_ras, aff_f, world_xyz)
            if has_tc:
                fig = plt.figure(figsize=(10.6, 6.4), dpi=100, facecolor="#121216")
                gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.28)
                gs_top = gs[0, 0].subgridspec(1, 3, wspace=0.06)
                axes = [fig.add_subplot(gs_top[0, i], facecolor="#0c0c10") for i in range(3)]
                _add_bottom_curves(fig, gs[1, 0], float(angles[fi]))
            else:
                fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=100, facecolor="#121216")

            for col_i, (ax, (sname, sl, f_ext)) in enumerate(zip(axes, f_sl, strict=True)):
                if bg_sl is not None:
                    _, bsl, b_ext = bg_sl[col_i]
                    ax.imshow(
                        bsl,
                        cmap="gray",
                        vmin=0.0,
                        vmax=1.0,
                        origin="lower",
                        extent=b_ext,
                        interpolation="bilinear",
                    )
                masked = np.ma.masked_where(np.abs(sl) < thr, sl)
                ax.imshow(
                    masked,
                    cmap=DIVERGING,
                    vmin=-vmax,
                    vmax=vmax,
                    alpha=0.88,
                    origin="lower",
                    extent=f_ext,
                    interpolation="nearest",
                )
                ax.set_xlim(f_ext[0], f_ext[1])
                ax.set_ylim(f_ext[2], f_ext[3])
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.set_title(sname, color="#cccccc", fontsize=9)
            fig.suptitle(
                f"{title}  |  phase = {np.degrees(angles[fi]):5.1f}°",
                color="#f0f0f0",
                fontsize=11,
                fontweight="bold",
                y=0.98,
            )
            rgb_frames.append(_fig_to_rgb(fig))
            plt.close(fig)
    else:
        raise ValueError("Provide either (hemispheres, hemi_map_fn) or (volume_shape, volume_mask)")

    arr = np.stack(rgb_frames, axis=0)
    return write_movie(arr, dest, fps=fps, fmt=fmt)


# ---------------------------------------------------------------------------
# ffs_dynaica figures & movies
# ---------------------------------------------------------------------------


def plot_dynaica_dashboard(result, out_path: str | Path) -> Path:
    """Publication multi-panel dashboard for ``ffs_dynaica`` (sliding-window dFC or LEiDA)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    k = int(result.n_states)
    cols = state_colors(k)
    has_depth = result.depth_coupling is not None
    n_rows = 4 if has_depth else 3

    fig = plt.figure(figsize=(14.5, 3.6 * n_rows), facecolor=_SURFACE)
    gs = fig.add_gridspec(
        n_rows, 1, height_ratios=[1.15, 0.75, 1.15] + ([0.95] if has_depth else []), hspace=0.42
    )

    # Row 0: K state FC / phase-coherence heatmaps.
    gs_top = gs[0].subgridspec(1, k, wspace=0.22)
    pct98 = float(np.percentile(np.abs(result.state_matrices), 98))
    vmax = pct98 if pct98 > 1e-6 else 0.25
    if result.method == "window":
        vmax = max(vmax, 0.25)
    for ci in range(k):
        ax = fig.add_subplot(gs_top[0, ci], facecolor=_SURFACE)
        ax.imshow(
            result.state_matrices[ci],
            cmap=DIVERGING,
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(
            f"State {ci + 1}\nFO={result.occupancy[ci] * 100:.1f}% | DT={result.mean_lifetime_s[ci]:.1f}s",
            fontsize=8.5,
            fontweight="bold",
            color=cols[ci],
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(cols[ci])
            side.set_linewidth(1.8)

    # Row 1: State timeline ribbon + co-fluctuation RSS.
    gs_mid = gs[1].subgridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.18)
    ax_rib = fig.add_subplot(gs_mid[0, 0], facecolor=_SURFACE)
    all_labels = np.concatenate(result.run_labels)
    cmap_states = ListedColormap(cols)
    ax_rib.imshow(
        all_labels[None, :],
        aspect="auto",
        cmap=cmap_states,
        vmin=0,
        vmax=max(k - 1, 1),
        interpolation="nearest",
    )
    ax_rib.set_yticks([])
    ax_rib.set_xticks([])
    ax_rib.set_title(
        f"ffs_dynaica ({result.method.upper()}) — State Timeline  (eff. states = {result.effective_states:.2f})",
        fontsize=10,
        fontweight="bold",
        color=_INK,
    )
    # Mark run boundaries.
    pos = 0
    for rl in result.run_labels[:-1]:
        pos += len(rl)
        ax_rib.axvline(pos - 0.5, color="#ffffff", lw=1.4, ls="--")

    ax_rss = fig.add_subplot(gs_mid[1, 0], facecolor=_SURFACE)
    _style_axes(ax_rss)
    rss_all = np.concatenate(result.run_rss)
    t_rss = np.arange(rss_all.size) * result.tr
    ax_rss.plot(t_rss, rss_all, color="#2a78d6", lw=0.9)
    ax_rss.fill_between(t_rss, 0, rss_all, color="#2a78d6", alpha=0.14)
    ax_rss.set_xlim(t_rss[0], t_rss[-1] if t_rss.size > 1 else 1.0)
    ax_rss.set_xlabel("Time (s)")
    ax_rss.set_ylabel("Edge RSS")

    # Row 2: Kinetics (occupancy/lifetime), Transition matrix, FCD, and 2-D state-space trajectory.
    gs_bot = gs[2].subgridspec(1, 4, wspace=0.50)

    ax_fo = fig.add_subplot(gs_bot[0, 0], facecolor=_SURFACE)
    _style_axes(ax_fo)
    x_pos = np.arange(k)
    ax_fo.bar(x_pos, result.occupancy * 100.0, color=cols, alpha=0.9)
    ax_fo.set_xticks(x_pos)
    ax_fo.set_xticklabels([f"S{i + 1}" for i in range(k)])
    ax_fo.set_ylabel("Occupancy (%)")
    ax_fo.set_title("Fractional Occupancy", fontsize=9.5, fontweight="bold")

    ax_tr = fig.add_subplot(gs_bot[0, 1], facecolor=_SURFACE)
    im_tr = ax_tr.imshow(result.transition_matrix, cmap=SEQUENTIAL, vmin=0.0, vmax=1.0)
    ax_tr.set_xticks(x_pos)
    ax_tr.set_yticks(x_pos)
    ax_tr.set_xticklabels([f"S{i + 1}" for i in range(k)], fontsize=8)
    ax_tr.set_yticklabels([f"S{i + 1}" for i in range(k)], fontsize=8)
    ax_tr.set_xlabel("To state")
    ax_tr.set_ylabel("From state")
    ax_tr.set_title("Transition Matrix", fontsize=9.5, fontweight="bold", color=_INK)
    fig.colorbar(im_tr, ax=ax_tr, fraction=0.046, pad=0.04)

    ax_fcd = fig.add_subplot(gs_bot[0, 2], facecolor=_SURFACE)
    im_fcd = ax_fcd.imshow(
        result.fcd_matrix, cmap=DIVERGING, vmin=-1.0, vmax=1.0, interpolation="nearest"
    )
    ax_fcd.set_xlabel("Window / TR")
    ax_fcd.set_ylabel("Window / TR")
    ax_fcd.set_title("FCD (Time x Time)", fontsize=9.5, fontweight="bold", color=_INK)
    fig.colorbar(im_fcd, ax=ax_fcd, fraction=0.046, pad=0.04)

    ax_traj = fig.add_subplot(gs_bot[0, 3], facecolor=_SURFACE)
    _style_axes(ax_traj)
    feats = result.features
    if feats.shape[0] >= 3 and feats.shape[1] >= 2:
        fc = feats - feats.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(fc, full_matrices=False)
        proj = fc @ vt[:2].T
        ax_traj.plot(proj[:, 0], proj[:, 1], color="#b8b6b0", lw=0.6, alpha=0.7, zorder=1)
        for ci in range(k):
            m = all_labels == ci
            ax_traj.scatter(
                proj[m, 0],
                proj[m, 1],
                s=14,
                color=cols[ci],
                alpha=0.85,
                label=f"S{ci + 1}",
                zorder=2,
            )
        ax_traj.set_xlabel("PC 1")
        ax_traj.set_ylabel("PC 2")
        ax_traj.set_title("State-Space Trajectory", fontsize=9.5, fontweight="bold")
        ax_traj.legend(frameon=False, fontsize=7, ncol=2)

    # Optional Row 3: Per-state laminar depth x depth coupling matrices.
    if has_depth:
        gs_dep = gs[3].subgridspec(1, k, wspace=0.25)
        dc = result.depth_coupling
        d_vmax = max(float(np.max(np.abs(dc))), 0.2)
        d_lbls = ["D", "M", "S"] if dc.shape[1] == 3 else [f"D{i + 1}" for i in range(dc.shape[1])]
        for ci in range(k):
            ax = fig.add_subplot(gs_dep[0, ci], facecolor=_SURFACE)
            ax.imshow(dc[ci], cmap=DIVERGING, vmin=-d_vmax, vmax=d_vmax, interpolation="nearest")
            ax.set_xticks(range(dc.shape[1]))
            ax.set_yticks(range(dc.shape[1]))
            ax.set_xticklabels(d_lbls, fontsize=8)
            ax.set_yticklabels(d_lbls, fontsize=8)
            ax.set_title(
                f"S{ci + 1} Depth FC (inter/intra={result.depth_inter_intra_ratio[ci]:.2f})",
                fontsize=8.5,
                color=cols[ci],
                fontweight="bold",
            )

    fig.savefig(out_path, dpi=175, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)
    return out_path


def render_state_surface_gallery(
    hemispheres: dict,
    state_maps_by_hemi: list[dict[str, np.ndarray]],
    out_path: str | Path,
    *,
    state_titles: list[str] | None = None,
    views: list[str] | None = None,
    width: int = 900,
) -> Path:
    """Render a cortical surface gallery with one panel per discovered dynamic-FC state."""
    from fastfuncstuff.surface.render import render_figure

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    views = views or ["lateral", "medial"]
    k = len(state_maps_by_hemi)
    cols = state_colors(k)
    lut = _cmap_lut(DIVERGING)

    all_vals = np.concatenate([v.ravel() for sm in state_maps_by_hemi for v in sm.values()])
    vmax = (
        float(np.percentile(np.abs(all_vals[np.isfinite(all_vals)]), 98)) if all_vals.size else 1.0
    )
    vmax = max(vmax, 1e-3)

    fig, axes = plt.subplots(k, 1, figsize=(10.0, 3.6 * k), facecolor="#121216")
    if k == 1:
        axes = [axes]

    for ci, (ax, sm) in enumerate(zip(axes, state_maps_by_hemi, strict=True)):
        keep = {h: np.isfinite(v) & (np.abs(v) > 1e-6) for h, v in sm.items()}
        scenes = _make_hemi_scenes(hemispheres, sm, keep, lut, -vmax, vmax, views)
        img = np.asarray(
            render_figure(scenes, views, width=width, background=(18, 18, 22)).convert("RGB")
        )
        ax.imshow(img)
        ax.set_axis_off()
        lbl = state_titles[ci] if state_titles and ci < len(state_titles) else f"State {ci + 1}"
        ax.set_title(lbl, color=cols[ci], fontsize=11, fontweight="bold", pad=3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#121216")
    plt.close(fig)
    return out_path


def render_dfc_movie(
    result,
    out_prefix: str | Path,
    *,
    max_frames: int = 160,
    fps: int = 12,
    fmt: str | None = None,
    run_index: int = 0,
) -> str:
    """Render an MP4/GIF movie of the evolving FC matrix + moving state-timeline cursor."""
    fmt = fmt or default_movie_format()
    dest = movie_path(str(out_prefix), fmt)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)

    k = int(result.n_states)
    cols = state_colors(k)
    cmap_states = ListedColormap(cols)

    # Slice features for the requested run.
    offset = sum(len(rl) for rl in result.run_labels[:run_index])
    labels = result.run_labels[run_index]
    n_win = len(labels)
    feats = result.features[offset : offset + n_win]
    centers_s = result.run_centers_tr[run_index] * result.tr

    frame_idx = np.linspace(0, n_win - 1, min(n_win, max_frames), dtype=int)
    n_nodes = result.n_nodes
    tri_r, tri_c = np.triu_indices(n_nodes, k=1)
    pct98 = float(np.percentile(np.abs(result.state_matrices), 98))
    vmax = max(pct98, 0.3) if result.method == "window" else (pct98 if pct98 > 1e-6 else 0.05)

    rgb_frames: list[np.ndarray] = []
    for wi in frame_idx:
        if result.method == "window":
            mat = np.eye(n_nodes, dtype=np.float32)
            mat[tri_r, tri_c] = feats[wi]
            mat[tri_c, tri_r] = feats[wi]
        else:
            v = feats[wi]
            mat = np.outer(v, v)

        st = int(labels[wi])
        fig = plt.figure(figsize=(8.6, 4.8), dpi=100, facecolor="#121216")
        gs = fig.add_gridspec(
            2, 2, height_ratios=[3.2, 1.0], width_ratios=[1.15, 1.0], hspace=0.25, wspace=0.25
        )

        ax_mat = fig.add_subplot(gs[0, 0])
        ax_mat.imshow(mat, cmap=DIVERGING, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax_mat.set_xticks([])
        ax_mat.set_yticks([])
        ax_mat.set_title(
            f"Live {result.method.upper()}  |  t = {centers_s[wi]:.1f} s",
            color="#f0f0f0",
            fontsize=10,
            fontweight="bold",
        )

        ax_cent = fig.add_subplot(gs[0, 1])
        ax_cent.imshow(
            result.state_matrices[st],
            cmap=DIVERGING,
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        ax_cent.set_xticks([])
        ax_cent.set_yticks([])
        ax_cent.set_title(f"Active State {st + 1}", color=cols[st], fontsize=10, fontweight="bold")
        for side in ax_cent.spines.values():
            side.set_color(cols[st])
            side.set_linewidth(2.0)

        ax_rib = fig.add_subplot(gs[1, :])
        ax_rib.imshow(
            labels[None, :],
            aspect="auto",
            cmap=cmap_states,
            vmin=0,
            vmax=max(k - 1, 1),
            interpolation="nearest",
        )
        ax_rib.axvline(wi, color="#ffffff", lw=2.2)
        ax_rib.set_yticks([])
        ax_rib.set_xlabel("Window / Frame", color="#cccccc", fontsize=8.5)
        ax_rib.tick_params(colors="#cccccc", labelsize=8)

        rgb_frames.append(_fig_to_rgb(fig))
        plt.close(fig)

    return write_movie(np.stack(rgb_frames, axis=0), dest, fps=fps, fmt=fmt)


def plot_task_fc_contrast(
    result,
    out_path: str | Path,
    *,
    alpha: float = 0.05,
    top_nodes: int = 12,
) -> Path:
    """Publication figure for within-subject task-weighted FC permutation contrasts.

    * **Panel A (Split matrix)**: upper triangle = observed ``Delta Z (A - B)``;
      lower triangle = only edges surviving FWE or NBS (``p <= alpha``).
    * **Panel B**: Permutation null distribution for max-stat ``|z|`` and NBS
      connected-component extent with observed markers and ``p = 0.05`` cutoff.
    * **Panel C**: Top reconfigured nodes (net significant coupling change).
    * **Panel D** (when ``n_depths > 1``): ``D x D`` laminar contrast heatmap
      with FWE significance stars.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_depth = result.depth_delta_z is not None
    fig = plt.figure(figsize=(14.5, 8.8 if has_depth else 5.2), facecolor=_SURFACE)
    if has_depth:
        gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.9], hspace=0.38, wspace=0.36)
    else:
        gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.95], wspace=0.36)

    label_b = result.cond_b if result.cond_b is not None else "rest"
    ev_tag = "bg-FC (evoked removed)" if result.evoked_removed else "total FC (evoked kept)"

    # Panel A: Split contrast matrix (upper = raw Delta Z, lower = sig FWE/NBS edges).
    ax_mat = fig.add_subplot(gs[0, 0], facecolor=_SURFACE)
    sig_mask = (result.p_fwe <= alpha) | result.nbs_sig_mask
    split = np.zeros_like(result.delta_z)
    tri_u = np.triu_indices(result.n_nodes, k=1)
    tri_l = np.tril_indices(result.n_nodes, k=-1)
    split[tri_u] = result.delta_z[tri_u]
    split[tri_l] = np.where(sig_mask[tri_l], result.delta_z[tri_l], 0.0)
    vmax = max(float(np.percentile(np.abs(result.delta_z), 98)), 0.15)
    im = ax_mat.imshow(split, cmap=DIVERGING, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax_mat.plot([0, result.n_nodes - 1], [0, result.n_nodes - 1], color=_INK2, lw=0.8, ls="--")
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])
    n_sig_fwe = int((result.p_fwe[tri_u] <= alpha).sum())
    n_sig_nbs = int(result.nbs_sig_mask[tri_u].sum())
    ax_mat.set_title(
        f"ΔZ ({result.cond_a} − {label_b}) | {ev_tag}\n"
        f"Upper: raw ΔZ | Lower: FWE={n_sig_fwe}, NBS={n_sig_nbs} edges",
        fontsize=9.2,
        fontweight="bold",
        color=_INK,
    )
    cb = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cb.set_label("Δ Fisher-z", fontsize=8, color=_INK2)

    # Panel B: Permutation null distributions (max-stat |z| and NBS component extent).
    gs_null = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    ax_max = fig.add_subplot(gs_null[0, 0], facecolor=_SURFACE)
    _style_axes(ax_max)
    obs_max = float(np.max(np.abs(result.z_score)))
    ax_max.hist(result.null_max_abs, bins=30, color="#86b6ef", edgecolor="#2a78d6", alpha=0.8)
    crit_max = float(np.percentile(result.null_max_abs, 100.0 * (1.0 - alpha)))
    ax_max.axvline(crit_max, color=_INK2, ls="--", lw=1.2, label=f"p={alpha:g} ({crit_max:.2f})")
    ax_max.axvline(obs_max, color="#e34948", lw=2.0, label=f"Obs ({obs_max:.2f})")
    ax_max.set_xlabel("Max |z| across edges", fontsize=8)
    ax_max.set_ylabel("Count", fontsize=8)
    ax_max.set_title(
        f"Max-Stat FWE Null ({result.perm_mode}, P={result.n_perm})", fontsize=9, fontweight="bold"
    )
    ax_max.legend(frameon=False, fontsize=7.5)

    ax_nbs = fig.add_subplot(gs_null[1, 0], facecolor=_SURFACE)
    _style_axes(ax_nbs)
    obs_nbs = max(
        (float(c.get("intensity", c["n_edges"])) for c in result.nbs_components), default=0.0
    )
    ax_nbs.hist(
        result.null_nbs_max_extent, bins=25, color="#9ee0c7", edgecolor="#1baf7a", alpha=0.8
    )
    crit_nbs = float(np.percentile(result.null_nbs_max_extent, 100.0 * (1.0 - alpha)))
    ax_nbs.axvline(crit_nbs, color=_INK2, ls="--", lw=1.2, label=f"p={alpha:g} ({crit_nbs:.1f})")
    ax_nbs.axvline(obs_nbs, color="#e34948", lw=2.0, label=f"Obs ({obs_nbs:.1f})")
    ax_nbs.set_xlabel(f"Largest component intensity (|z|>{result.nbs_thresh:g})", fontsize=8)
    ax_nbs.set_ylabel("Count", fontsize=8)
    ax_nbs.set_title("NBS Connected-Component Null", fontsize=9, fontweight="bold")
    ax_nbs.legend(frameon=False, fontsize=7.5)

    # Panel C: Top reconfigured nodes (sum of significant Delta Z per node, fallback to raw).
    ax_bar = fig.add_subplot(gs[0, 2], facecolor=_SURFACE)
    _style_axes(ax_bar)
    use_mat = np.where(sig_mask, result.delta_z, 0.0) if np.any(sig_mask) else result.delta_z
    node_delta = use_mat.sum(axis=1)
    k_show = min(top_nodes, result.n_nodes)
    top_idx = np.argsort(np.abs(node_delta))[::-1][:k_show][::-1]
    vals = node_delta[top_idx]
    lbls = [result.node_names[i] for i in top_idx]
    bar_cols = ["#e34948" if v >= 0 else "#2a78d6" for v in vals]
    ax_bar.barh(np.arange(k_show), vals, color=bar_cols, alpha=0.88)
    ax_bar.axvline(0.0, color=_INK2, lw=0.8)
    ax_bar.set_yticks(np.arange(k_show))
    ax_bar.set_yticklabels(lbls, fontsize=7.5)
    ax_bar.set_xlabel("Net ΔZ (red: A>B, blue: B>A)", fontsize=8)
    tag = "Significant" if np.any(sig_mask) else "Unthresholded"
    ax_bar.set_title(f"Top Reconfigured Nodes ({tag})", fontsize=9.2, fontweight="bold")

    # Optional Row 1: Laminar D x D contrast heatmap with FWE stars.
    if has_depth:
        ax_dep = fig.add_subplot(gs[1, 1], facecolor=_SURFACE)
        dd = result.depth_delta_z
        dp = result.depth_p_fwe
        dv = max(float(np.max(np.abs(dd))), 0.1)
        im_d = ax_dep.imshow(dd, cmap=DIVERGING, vmin=-dv, vmax=dv, interpolation="nearest")
        d_lbls = (
            ["Deep", "Mid", "Sup"]
            if dd.shape[0] == 3
            else [f"D{i + 1}" for i in range(dd.shape[0])]
        )
        ax_dep.set_xticks(range(dd.shape[0]))
        ax_dep.set_yticks(range(dd.shape[0]))
        ax_dep.set_xticklabels(d_lbls, fontsize=8.5)
        ax_dep.set_yticklabels(d_lbls, fontsize=8.5)
        for i in range(dd.shape[0]):
            for j in range(dd.shape[1]):
                star = "**" if dp[i, j] <= 0.01 else ("*" if dp[i, j] <= alpha else "")
                ax_dep.text(
                    j,
                    i,
                    f"{dd[i, j]:+.2f}{star}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if star else "normal",
                    color=_INK,
                )
        ax_dep.set_title(
            "Laminar Depth × Depth ΔZ (FWE *p<.05, **p<.01)",
            fontsize=9.5,
            fontweight="bold",
            color=_INK,
        )
        fig.colorbar(im_d, ax=ax_dep, fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=175, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)
    return out_path


def plot_connectopic_contrast(
    result,
    out_path: str | Path,
    *,
    alpha: float = 0.05,
) -> Path:
    """Publication summary figure for within-subject connectopic permutation contrasts.

    * **Panel A**: Gradient 1 scatter (Condition A vs B) colored by FWE significance.
    * **Panel B**: Global Procrustes disparity & max fingerprint-shift permutation nulls.
    * **Panel C**: Per-gradient dissimilarity (1 - r) & range change, or TSM polynomial
      coefficient shifts when coordinates were provided.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.0, 5.0), facecolor=_SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.0], wspace=0.35)
    lbl_b = result.cond_b if result.cond_b is not None else "rest"

    # Panel A: G_A vs G_B for Gradient 1.
    ax_sc = fig.add_subplot(gs[0, 0], facecolor=_SURFACE)
    _style_axes(ax_sc)
    ga0 = result.g_a[:, 0]
    gb0 = result.g_b[:, 0]
    sig0 = result.p_fwe_map[:, 0] <= alpha
    ax_sc.scatter(gb0[~sig0], ga0[~sig0], s=10, color="#86b6ef", alpha=0.55, label="n.s.")
    if np.any(sig0):
        ax_sc.scatter(
            gb0[sig0],
            ga0[sig0],
            s=16,
            color="#e34948",
            alpha=0.9,
            label=f"FWE<{alpha:g} ({int(sig0.sum())})",
        )
    lo = float(min(ga0.min(), gb0.min()))
    hi = float(max(ga0.max(), gb0.max()))
    ax_sc.plot([lo, hi], [lo, hi], color=_INK2, ls="--", lw=1.0)
    ax_sc.set_xlabel(f"Gradient 1 ({lbl_b})")
    ax_sc.set_ylabel(f"Gradient 1 ({result.cond_a})")
    ax_sc.set_title(
        f"Connectopic Shift: {result.cond_a} vs {lbl_b}\n"
        f"Global disparity p={result.p_global_disparity:.4f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_sc.legend(frameon=False, fontsize=8)

    # Panel B: Global Procrustes disparity & fingerprint shift nulls.
    gs_null = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    ax_d = fig.add_subplot(gs_null[0, 0], facecolor=_SURFACE)
    _style_axes(ax_d)
    ax_d.hist(
        result.null_global_disparity, bins=25, color="#86b6ef", edgecolor="#2a78d6", alpha=0.8
    )
    crit_d = float(np.percentile(result.null_global_disparity, 100.0 * (1.0 - alpha)))
    ax_d.axvline(crit_d, color=_INK2, ls="--", lw=1.2, label=f"p={alpha:g}")
    ax_d.axvline(
        result.global_disparity,
        color="#e34948",
        lw=2.0,
        label=f"Obs ({result.global_disparity:.2f})",
    )
    ax_d.set_xlabel("Procrustes disparity ||G_A - G_B||_F", fontsize=8)
    ax_d.set_ylabel("Count", fontsize=8)
    ax_d.set_title(
        f"Topography Null ({result.perm_mode}, P={result.n_perm})", fontsize=9, fontweight="bold"
    )
    ax_d.legend(frameon=False, fontsize=7.5)

    ax_fp = fig.add_subplot(gs_null[1, 0], facecolor=_SURFACE)
    _style_axes(ax_fp)
    obs_fp_max = float(result.fingerprint_shift.max())
    ax_fp.hist(
        result.null_max_fingerprint, bins=25, color="#9ee0c7", edgecolor="#1baf7a", alpha=0.8
    )
    crit_fp = float(np.percentile(result.null_max_fingerprint, 100.0 * (1.0 - alpha)))
    ax_fp.axvline(crit_fp, color=_INK2, ls="--", lw=1.2, label=f"p={alpha:g}")
    ax_fp.axvline(obs_fp_max, color="#e34948", lw=2.0, label=f"Obs ({obs_fp_max:.2f})")
    ax_fp.set_xlabel("Max ROI fingerprint shift ||F_A - F_B||_2", fontsize=8)
    ax_fp.set_ylabel("Count", fontsize=8)
    ax_fp.set_title("Model-Free Fingerprint Shift Null", fontsize=9, fontweight="bold")
    ax_fp.legend(frameon=False, fontsize=7.5)

    # Panel C: TSM polynomial shifts (if present) or per-gradient dissimilarity bars.
    ax_c = fig.add_subplot(gs[0, 2], facecolor=_SURFACE)
    _style_axes(ax_c)
    if (
        result.tsm_names is not None
        and result.tsm_delta is not None
        and result.tsm_p_fwe is not None
    ):
        # Show non-intercept TSM terms for Gradient 1.
        names = result.tsm_names[1:]
        vals = result.tsm_delta[1:, 0]
        pvals = result.tsm_p_fwe[1:, 0]
        cols = ["#e34948" if p <= alpha else "#86b6ef" for p in pvals]
        y_pos = np.arange(len(names))
        ax_c.barh(y_pos, vals, color=cols, alpha=0.88)
        ax_c.axvline(0.0, color=_INK2, lw=0.8)
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels(
            [f"{nm}{'*' if p <= alpha else ''}" for nm, p in zip(names, pvals, strict=True)],
            fontsize=8,
        )
        ax_c.set_xlabel("Δ TSM coef (Gradient 1)")
        ax_c.set_title("Trend-Surface Shifts (*FWE<.05)", fontsize=9.5, fontweight="bold")
    else:
        k = result.n_components
        x_pos = np.arange(k)
        cols = ["#e34948" if p <= alpha else "#2a78d6" for p in result.p_grad_dissimilarity]
        ax_c.bar(x_pos, result.grad_dissimilarity, color=cols, alpha=0.88)
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels([f"G{i + 1}" for i in range(k)])
        ax_c.set_ylabel("1 - r(G_A, G_B)")
        ax_c.set_title("Per-Gradient Dissimilarity (red: p<.05)", fontsize=9.5, fontweight="bold")

    fig.savefig(out_path, dpi=175, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)
    return out_path
