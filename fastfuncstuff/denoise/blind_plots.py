"""Publication-grade, Agg-safe diagnostic figures for ``ffs_z_blind_denoise``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from fastfuncstuff.denoise.blind import BlindDenoiseResult, LoroEvaluation

# Colorblind-safe Okabe-Ito inspired palette
_C_RAW = "#5C6B73"
_C_BLIND = "#0072B2"
_C_RESID = "#D55E00"
_C_GT = "#009E73"
_C_PCA = "#CC79A7"
_C_VAL = "#E69F00"


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.7)
    ax.tick_params(labelsize=9)


def plot_blind_denoise_summary(
    result: BlindDenoiseResult,
    save_path: str | Path,
    *,
    ground_truth: torch.Tensor | np.ndarray | None = None,
    voxel_idx: int | None = None,
    tr: float = 1.0,
    title: str | None = None,
    dpi: int = 150,
) -> Path:
    """Render the 4-panel blind denoising summary figure.

    Panels:
      (A) Train vs. held-out validation loss + early-stopping marker (and
          held-out LORO R² gain summary if available).
      (B) Power Spectral Density (PSD) of Raw vs. Denoised vs. Removed Noise.
      (C) Voxelwise tSNR & AR(1) shift distributions (before vs. after).
      (D) Exemplar voxel timeseries overlay (Raw, Denoised, optional Ground
          Truth, Residual) + residual carpet plot (voxels x time).
    """
    diag = result.diagnostics
    if diag is None:
        raise ValueError("BlindDenoiseResult.diagnostics is required for plotting")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(13.5, 9.2), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(
        2, 2, figure=fig, hspace=0.34, wspace=0.26, left=0.07, right=0.97, top=0.91, bottom=0.07
    )

    # ------------------------------------------------------------------
    # Panel A: Training & Validation Loss + Early Stopping
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    epochs = np.arange(1, len(result.train_losses) + 1)
    if epochs.size > 0:
        ax_a.plot(epochs, result.train_losses, color=_C_BLIND, lw=2.0, label="Train MSE")
        ax_a.plot(epochs, result.val_losses, color=_C_VAL, lw=2.0, label="Held-out Val MSE")
        best_ep = result.best_epoch + 1
        best_val = result.val_losses[min(result.best_epoch, len(result.val_losses) - 1)]
        ax_a.axvline(best_ep, color=_C_RESID, ls="--", lw=1.4, label=f"Early stop (ep {best_ep})")
        ax_a.scatter([best_ep], [best_val], color=_C_RESID, zorder=5, s=36)
    ax_a.set_xlabel("Epoch", fontsize=10)
    ax_a.set_ylabel("Standardized MSE Loss", fontsize=10)
    ax_a.set_title(
        "A. Self-Supervised Optimization & Early Stopping",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5, loc="upper right")
    _style_axes(ax_a)

    info_lines = [
        f"Mode: {result.mode_used}",
        f"Temporal gap Δt: {result.temporal_gap_used} | Spatial blind: {result.spatial_blind_used}",
    ]
    if result.val_run_used is not None:
        info_lines.append(f"Held-out val run: #{result.val_run_used}")
    if result.loro is not None:
        info_lines.append(
            f"LORO ΔR²: {result.loro.median_delta_r2:+.4f} "
            f"({result.loro.pct_voxels_improved:.1f}% improved)"
        )
    ax_a.text(
        0.03,
        0.05,
        "\n".join(info_lines),
        transform=ax_a.transAxes,
        fontsize=8.2,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FC", "edgecolor": "#CBD5E1"},
    )

    # ------------------------------------------------------------------
    # Panel B: Power Spectral Density (Raw vs Denoised vs Residual)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    freqs = diag.freqs_hz
    eps = 1e-12
    # Skip DC bin 0 for log clarity when len > 1
    sl = slice(1, None) if freqs.size > 1 else slice(None)
    ax_b.semilogy(
        freqs[sl], np.maximum(diag.psd_raw[sl], eps), color=_C_RAW, lw=1.8, alpha=0.85, label="Raw"
    )
    ax_b.semilogy(
        freqs[sl],
        np.maximum(diag.psd_denoised[sl], eps),
        color=_C_BLIND,
        lw=2.1,
        label="Blind-Denoised",
    )
    ax_b.semilogy(
        freqs[sl],
        np.maximum(diag.psd_residual[sl], eps),
        color=_C_RESID,
        lw=1.6,
        ls="--",
        label="Removed Noise",
    )
    ax_b.set_xlabel("Frequency (Hz)", fontsize=10)
    ax_b.set_ylabel("Mean Power Spectral Density (log)", fontsize=10)
    ax_b.set_title(
        "B. Power Spectral Density (Signal vs. Removed Noise)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5, loc="upper right")
    _style_axes(ax_b)

    # ------------------------------------------------------------------
    # Panel C: Voxelwise tSNR & AR(1) Shift Distributions
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    mask_np = result.mask.detach().cpu().numpy().astype(bool)
    tsnr_raw_v = diag.tsnr_raw[mask_np]
    tsnr_den_v = diag.tsnr_denoised[mask_np]
    hi_tsnr = (
        float(np.percentile(np.concatenate([tsnr_raw_v, tsnr_den_v]), 99))
        if tsnr_raw_v.size
        else 1.0
    )
    hi_tsnr = max(hi_tsnr, 1e-3)
    bins_t = np.linspace(0.0, hi_tsnr, 28)
    ax_c1.hist(
        tsnr_raw_v,
        bins=bins_t,
        density=True,
        alpha=0.5,
        color=_C_RAW,
        label=f"Raw ({diag.median_tsnr_raw:.1f})",
    )
    ax_c1.hist(
        tsnr_den_v,
        bins=bins_t,
        density=True,
        alpha=0.6,
        color=_C_BLIND,
        label=f"Denoised ({diag.median_tsnr_denoised:.1f})",
    )
    ax_c1.set_xlabel("tSNR", fontsize=9.5)
    ax_c1.set_ylabel("Density", fontsize=9.5)
    ax_c1.set_title(
        f"C1. tSNR (×{diag.median_tsnr_gain:.2f} med)", fontsize=10.5, fontweight="bold", loc="left"
    )
    ax_c1.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8)
    _style_axes(ax_c1)

    bins_ar = np.linspace(-0.6, 1.0, 28)
    ax_c2.hist(
        diag.ar1_raw,
        bins=bins_ar,
        density=True,
        alpha=0.45,
        color=_C_RAW,
        label=f"Raw ({diag.median_ar1_raw:.2f})",
    )
    ax_c2.hist(
        diag.ar1_denoised,
        bins=bins_ar,
        density=True,
        alpha=0.55,
        color=_C_BLIND,
        label=f"Den ({diag.median_ar1_denoised:.2f})",
    )
    ax_c2.hist(
        diag.ar1_residual,
        bins=bins_ar,
        density=True,
        alpha=0.55,
        color=_C_RESID,
        label=f"Resid ({diag.median_ar1_residual:.2f})",
    )
    ax_c2.axvline(0.0, color="#333333", ls=":", lw=1.0)
    ax_c2.set_xlabel("Lag-1 AR(1)", fontsize=9.5)
    ax_c2.set_title(
        f"C2. AR(1) | SpCorr res={diag.spatial_corr_residual:.2f}",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax_c2.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=7.8)
    _style_axes(ax_c2)

    # ------------------------------------------------------------------
    # Panel D: Exemplar Timeseries Overlay + Residual Carpet Plot
    # ------------------------------------------------------------------
    gs_d = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[1, 1], height_ratios=[1.15, 1.0], hspace=0.35
    )
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    idx_show = diag.exemplar_voxel_idx if voxel_idx is None else int(voxel_idx)
    t_len = diag.exemplar_raw.shape[0]
    time_s = np.arange(t_len, dtype=np.float32) * tr

    if voxel_idx is None:
        ts_raw = diag.exemplar_raw
        ts_den = diag.exemplar_denoised
        ts_res = diag.exemplar_residual
    else:
        run_idx = result.val_run_used if result.val_run_used is not None else 0
        flat_m = mask_np.reshape(-1)
        den_arr = result.denoised_runs[run_idx].detach().cpu().numpy().reshape(t_len, -1)[:, flat_m]
        res_arr = result.residuals[run_idx].detach().cpu().numpy().reshape(t_len, -1)[:, flat_m]
        idx_show = max(0, min(idx_show, den_arr.shape[1] - 1))
        ts_den = den_arr[:, idx_show]
        ts_res = res_arr[:, idx_show]
        ts_raw = ts_den + ts_res

    # Plot demeaned traces so residual and signal sit cleanly on the same scale
    mu_raw = float(np.mean(ts_raw))
    ax_d1.plot(time_s, ts_raw - mu_raw, color=_C_RAW, lw=1.0, alpha=0.65, label="Raw")
    ax_d1.plot(time_s, ts_den - mu_raw, color=_C_BLIND, lw=2.0, label="Blind-Denoised")
    if ground_truth is not None:
        gt_np = (
            ground_truth.detach().cpu().numpy()
            if isinstance(ground_truth, torch.Tensor)
            else np.asarray(ground_truth)
        )
        gt_flat = gt_np.reshape(t_len, -1)[:, mask_np.reshape(-1)]
        gt_ts = gt_flat[:, min(idx_show, gt_flat.shape[1] - 1)]
        ax_d1.plot(
            time_s,
            gt_ts - float(np.mean(gt_ts)),
            color=_C_GT,
            lw=1.6,
            ls="--",
            label="Ground Truth",
        )
    ax_d1.plot(
        time_s,
        ts_res - float(np.mean(ts_res)),
        color=_C_RESID,
        lw=0.85,
        alpha=0.55,
        label="Residual",
    )
    ax_d1.set_ylabel("Δ Signal", fontsize=9)
    ax_d1.set_title(
        f"D. Exemplar Voxel (#{idx_show}) & Residual Carpet Plot",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_d1.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        fontsize=7.5,
        ncol=4 if ground_truth is not None else 3,
        loc="upper right",
    )
    _style_axes(ax_d1)

    carpet = diag.residual_carpet
    im = ax_d2.imshow(
        carpet,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-3.0,
        vmax=3.0,
        extent=(0.0, float(time_s[-1]) if t_len > 1 else 1.0, carpet.shape[0], 0),
        interpolation="nearest",
    )
    ax_d2.set_xlabel("Time (s)", fontsize=9.5)
    ax_d2.set_ylabel("Voxels", fontsize=9)
    ax_d2.tick_params(labelsize=8.5)
    cbar = fig.colorbar(im, ax=ax_d2, pad=0.015, fraction=0.035)
    cbar.set_label("z", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    suptitle = (
        title or f"ffs_z_blind_denoise Summary — {result.mode_used} (Δt={result.temporal_gap_used})"
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=dpi)
    return out_path


def plot_loro_comparison(
    loro: LoroEvaluation,
    save_path: str | Path,
    *,
    title: str | None = None,
    dpi: int = 150,
) -> Path:
    """Render held-out LORO R² scatter and ΔR² gain distribution."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.5, 4.9), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(1, 2, figure=fig, wspace=0.26, left=0.08, right=0.97, top=0.85, bottom=0.13)

    # Panel A: Scatter Raw vs Blind-Denoised R²
    ax_a = fig.add_subplot(gs[0, 0])
    r_raw = loro.r2_raw
    r_blind = loro.r2_blind
    lo = float(min(np.min(r_raw), np.min(r_blind), -0.1)) if r_raw.size else -0.1
    hi = float(max(np.max(r_raw), np.max(r_blind), 0.2)) if r_raw.size else 1.0
    pad = 0.04 * max(hi - lo, 0.1)
    lim = (max(-1.05, lo - pad), min(1.05, hi + pad))

    ax_a.scatter(
        r_raw, r_blind, s=14, alpha=0.45, color=_C_BLIND, edgecolors="none", label="Voxels"
    )
    ax_a.plot(lim, lim, color="#333333", ls="--", lw=1.2, label="Identity (y = x)")
    ax_a.scatter(
        [loro.median_r2_raw],
        [loro.median_r2_blind],
        color=_C_RESID,
        s=65,
        marker="D",
        zorder=6,
        label=f"Median ({loro.median_r2_raw:.3f} → {loro.median_r2_blind:.3f})",
    )
    if loro.median_r2_pca is not None:
        ax_a.axhline(
            loro.median_r2_pca,
            color=_C_PCA,
            ls=":",
            lw=1.5,
            label=f"PCA median R² ({loro.median_r2_pca:.3f})",
        )
    ax_a.set_xlim(*lim)
    ax_a.set_ylim(*lim)
    ax_a.set_xlabel("Raw Held-Out LORO R²", fontsize=10)
    ax_a.set_ylabel("Blind-Denoised Held-Out LORO R²", fontsize=10)
    ax_a.set_title("A. Voxelwise Held-Out LORO R²", fontsize=11, fontweight="bold", loc="left")
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.3, loc="lower right")
    _style_axes(ax_a)

    # Panel B: ΔR² distribution
    ax_b = fig.add_subplot(gs[0, 1])
    delta = loro.delta_r2_blind
    if delta.size > 0:
        span = max(float(np.percentile(np.abs(delta), 99)), 0.05)
        bins = np.linspace(-span, span, 32)
        ax_b.hist(
            delta,
            bins=bins,
            density=True,
            alpha=0.65,
            color=_C_BLIND,
            label=f"Blind − Raw (med {loro.median_delta_r2:+.4f})",
        )
        if loro.delta_r2_pca is not None:
            med_pca = float(np.median(loro.delta_r2_pca))
            ax_b.hist(
                loro.delta_r2_pca,
                bins=bins,
                density=True,
                alpha=0.45,
                color=_C_PCA,
                label=f"PCA − Raw (med {med_pca:+.4f})",
            )
    ax_b.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax_b.axvline(loro.median_delta_r2, color=_C_RESID, lw=1.8)
    ax_b.set_xlabel("Held-Out ΔR² (Denoised − Raw)", fontsize=10)
    ax_b.set_ylabel("Density", fontsize=10)
    ax_b.set_title(
        f"B. Held-Out Gain ({loro.pct_voxels_improved:.1f}% voxels improved)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.5, loc="upper left")
    _style_axes(ax_b)

    ref_kind = "Design GLM LORO" if loro.used_design else "Repeated-Run LORO"
    suptitle = title or f"ffs_z_blind_denoise Empirical Referee — {ref_kind}"
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.96)
    fig.savefig(out_path, dpi=dpi)
    return out_path


__all__ = [
    "plot_blind_denoise_summary",
    "plot_loro_comparison",
]
