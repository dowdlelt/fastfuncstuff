"""
Publication-grade diagnostic and interpretive figures for amortized laminar SBI.

Every function imports matplotlib lazily on the ``Agg`` backend so CLI runs never
require a display server. Depth convention matches :mod:`fastfuncstuff.laminar`:
index 0 is **superficial (pial)** and index ``K - 1`` is **deep (WM)**.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats

from fastfuncstuff.laminar.sbi import (
    LaminarInferenceResult,
    SBCResult,
    TrainingHistory,
)

# Colorblind-safe Okabe-Ito / scientific palette
_C_RAW = "#c44e52"  # crimson: raw GE-BOLD (vein-biased)
_C_DEVEIN = "#2a7b88"  # deep teal: amortized deveined neural estimate
_C_TRUTH = "#222222"  # charcoal: ground truth
_C_FF = "#3b6ea5"  # steel blue: feedforward (middle)
_C_FB = "#d95f02"  # burnt orange: feedback (superficial + deep)
_C_TRAIN = "#3b6ea5"
_C_VAL = "#c44e52"
_C_BAND = "#d8e2dc"


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "0.85",
        }
    )
    return plt


def _to_np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _depth_labels(n: int) -> list[str]:
    if n == 3:
        return ["Superficial", "Middle", "Deep"]
    return [f"D{i + 1}" for i in range(n)]


def plot_laminar_recovery_summary(
    y_obs: torch.Tensor | np.ndarray,
    inference: LaminarInferenceResult,
    path: str | Path,
    *,
    column_idx: int = 0,
    true_neural: torch.Tensor | np.ndarray | None = None,
    TR: float = 1.6,
    title: str | None = None,
) -> str:
    """Multi-panel laminar recovery figure for a single cortical column.

    Panels:
      (A) Raw GE-BOLD depth profile vs. amortized-deveined neural drive profile
          with 90% credible ribbons (+ ground truth overlay if provided).
      (B) Depth-by-time heatmaps: raw GE-BOLD, deveined neural drive timecourse,
          and posterior predictive residual (with :math:`R^2` annotated).
      (C) Feedforward (middle) vs. Feedback (superficial + deep) posterior
          distributions with Feedback Dominance Index and :math:`P(\\text{FB} > \\text{FF})`.
    """
    plt = _plt()
    y_all = _to_np(y_obs)
    if y_all.ndim == 2:
        y_col = y_all
    else:
        y_col = y_all[column_idx]
    K, T = y_col.shape
    N = inference.neural_drive_mean.shape[-1]
    t_sec = np.arange(T) * TR

    fig = plt.figure(figsize=(14.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.34)

    # ---- Panel A: Raw GE-BOLD vs Deveined Neural Depth Profile ----
    ax_a = fig.add_subplot(gs[0, :2])
    bold_peak = np.max(y_col, axis=-1)  # (K,)
    x_k = np.linspace(0.0, 1.0, K)  # 0 = pial/superficial, 1 = WM/deep
    x_n = np.linspace(0.15, 0.85, N) if N < K else np.linspace(0.0, 1.0, N)

    u_mean = _to_np(inference.neural_drive_mean[column_idx])
    u_lo = _to_np(inference.neural_drive_ci_low[column_idx])
    u_hi = _to_np(inference.neural_drive_ci_high[column_idx])

    ln1 = ax_a.plot(
        x_k, bold_peak, "-o", color=_C_RAW, lw=2.2, ms=5.5, label="Raw GE-BOLD peak (%)"
    )
    ax_a.set_ylabel("Raw GE-BOLD peak (% signal change)", color=_C_RAW)
    ax_a.tick_params(axis="y", labelcolor=_C_RAW)
    ax_a.set_xticks([0.0, 0.5, 1.0], ["Pial (Superficial)", "Middle", "WM (Deep)"])
    ax_a.set_xlabel("Cortical depth")

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.grid(False)
    ax_a2.fill_between(x_n, u_lo, u_hi, color=_C_DEVEIN, alpha=0.22, label="Deveined 90% CI")
    ln2 = ax_a2.plot(
        x_n, u_mean, "-s", color=_C_DEVEIN, lw=2.4, ms=6.5, label="Amortized deveined drive (mean)"
    )
    lns = ln1 + ln2
    if true_neural is not None:
        tn = _to_np(true_neural)
        if tn.ndim == 2:
            tn = tn[column_idx]
        ln3 = ax_a2.plot(
            x_n, tn, "--*", color=_C_TRUTH, lw=1.8, ms=9, label="Ground-truth neural drive"
        )
        lns = lns + ln3
    ax_a2.set_ylabel("Inferred neural drive (a.u.)", color=_C_DEVEIN)
    ax_a2.tick_params(axis="y", labelcolor=_C_DEVEIN)
    labels = [str(line.get_label()) for line in lns]
    ax_a.legend(lns, labels, loc="upper right", fontsize=8.5)
    pial_deep = bold_peak[0] / max(abs(bold_peak[-1]), 1e-6)
    ax_a.set_title(
        f"A. Depth Profile: Vein-Biased GE-BOLD (pial/deep={pial_deep:.2f}) vs. Amortized Deveined Drive"
    )

    # ---- Panel C: Feedforward vs Feedback Posterior Distributions ----
    ax_c = fig.add_subplot(gs[0, 2])
    if inference.samples is not None and N >= 3:
        s_n = _to_np(inference.samples[column_idx, :, :N])
        ff_s = s_n[:, 1:-1].mean(axis=-1)
        fb_s = 0.5 * (s_n[:, 0] + s_n[:, -1])
        bins = np.linspace(
            float(min(ff_s.min(), fb_s.min())),
            float(max(ff_s.max(), fb_s.max())) + 1e-4,
            24,
        )
        ax_c.hist(
            ff_s,
            bins=bins,
            density=True,
            alpha=0.55,
            color=_C_FF,
            edgecolor="white",
            label="Feedforward (middle)",
        )
        ax_c.hist(
            fb_s,
            bins=bins,
            density=True,
            alpha=0.55,
            color=_C_FB,
            edgecolor="white",
            label="Feedback (sup + deep)",
        )
        ax_c.axvline(float(ff_s.mean()), color=_C_FF, lw=2.0, ls="--")
        ax_c.axvline(float(fb_s.mean()), color=_C_FB, lw=2.0, ls="--")
    else:
        # Fallback when posterior samples were not retained: Gaussian summary curves
        ff_m = float(u_mean[1:-1].mean()) if N >= 3 else float(u_mean[0])
        fb_m = float(0.5 * (u_mean[0] + u_mean[-1]))
        u_sd = _to_np(inference.neural_drive_sd[column_idx])
        ff_sd = max(float(u_sd[1:-1].mean()) if N >= 3 else float(u_sd[0]), 1e-3)
        fb_sd = max(float(0.5 * np.hypot(u_sd[0], u_sd[-1])), 1e-3)
        grid = np.linspace(
            min(ff_m - 3 * ff_sd, fb_m - 3 * fb_sd), max(ff_m + 3 * ff_sd, fb_m + 3 * fb_sd), 200
        )
        ax_c.fill_between(
            grid,
            scipy_stats.norm.pdf(grid, ff_m, ff_sd),
            alpha=0.45,
            color=_C_FF,
            label="Feedforward (middle)",
        )
        ax_c.fill_between(
            grid,
            scipy_stats.norm.pdf(grid, fb_m, fb_sd),
            alpha=0.45,
            color=_C_FB,
            label="Feedback (sup + deep)",
        )

    idx_m = float(inference.ff_fb_index_mean[column_idx])
    idx_s = float(inference.ff_fb_index_sd[column_idx])
    p_fb = float(inference.ff_fb_prob_feedback[column_idx])
    ax_c.set_xlabel("Neural drive amplitude (a.u.)")
    ax_c.set_ylabel("Posterior density")
    ax_c.set_title("C. Feedforward vs. Feedback Posterior")
    ax_c.legend(fontsize=8, loc="upper right")
    ax_c.text(
        0.03,
        0.95,
        f"FB index = {idx_m:+.2f} ± {idx_s:.2f}\nP(FB > FF) = {p_fb:.2f}",
        transform=ax_c.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )

    # ---- Panel B: Depth-by-Time Heatmaps ----
    extent_k = (float(t_sec[0]), float(t_sec[-1]), K - 0.5, -0.5)
    vmax_bold = max(float(np.percentile(np.abs(y_col), 99)), 1e-3)

    ax_b1 = fig.add_subplot(gs[1, 0])
    im1 = ax_b1.imshow(
        y_col, aspect="auto", cmap="RdBu_r", vmin=-vmax_bold, vmax=vmax_bold, extent=extent_k
    )
    ax_b1.grid(False)
    ax_b1.set_yticks([0, K - 1], ["Pial", "WM"])
    ax_b1.set(xlabel="Time (s)", ylabel="Depth", title="B1. Raw GE-BOLD (% change)")
    fig.colorbar(im1, ax=ax_b1, fraction=0.046, pad=0.03)

    ax_b2 = fig.add_subplot(gs[1, 1])
    if inference.neuronal_timecourse is not None:
        neur = _to_np(inference.neuronal_timecourse[column_idx])  # (N, T)
    else:
        # Rank-1 visual fallback from inferred drive amplitudes
        env = np.maximum(y_col.mean(axis=0, keepdims=True), 0.0)
        env = env / max(float(env.max()), 1e-6)
        neur = u_mean[:, None] * env
    vmax_n = max(float(np.percentile(np.abs(neur), 99)), 1e-3)
    extent_n = (float(t_sec[0]), float(t_sec[-1]), N - 0.5, -0.5)
    im2 = ax_b2.imshow(neur, aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax_n, extent=extent_n)
    ax_b2.grid(False)
    ax_b2.set_yticks(range(N), _depth_labels(N))
    ax_b2.set(xlabel="Time (s)", title="B2. Deveined Neural Drive (a.u.)")
    fig.colorbar(im2, ax=ax_b2, fraction=0.046, pad=0.03)

    ax_b3 = fig.add_subplot(gs[1, 2])
    if inference.y_pred is not None:
        y_hat = _to_np(inference.y_pred[column_idx])
        resid = y_col - y_hat
        r2_val = float(inference.r2[column_idx]) if inference.r2 is not None else float("nan")
        title_b3 = f"B3. Posterior Predictive Residual ($R^2$={r2_val:.2f})"
    else:
        resid = np.zeros_like(y_col)
        title_b3 = "B3. Posterior Predictive Residual (N/A)"
    vmax_r = max(float(np.percentile(np.abs(resid), 99)), vmax_bold * 0.25, 1e-3)
    im3 = ax_b3.imshow(
        resid, aspect="auto", cmap="coolwarm", vmin=-vmax_r, vmax=vmax_r, extent=extent_k
    )
    ax_b3.grid(False)
    ax_b3.set_yticks([0, K - 1], ["Pial", "WM"])
    ax_b3.set(xlabel="Time (s)", title=title_b3)
    fig.colorbar(im3, ax=ax_b3, fraction=0.046, pad=0.03)

    fig.suptitle(
        title or f"Amortized Biophysical Laminar Inversion — Column #{column_idx}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_sbi_calibration(
    sbc: SBCResult,
    path: str | Path,
    *,
    n_bins: int = 10,
    trade_off_column: int = 0,
    title: str | None = None,
) -> str:
    """Three-part SBI calibration and identifiability figure.

    Panels:
      (A) SBC rank histograms with 95% binomial uniformity band per parameter.
      (B) True vs. posterior mean recovery scatter with 90% CI error bars,
          :math:`R^2`, and empirical 90% coverage.
      (C) Neural-vs-Vascular posterior trade-off contour panel showing joint
          identifiability between superficial neural drive (``u_superficial``)
          and ascending-vein CBV slope (``s_d``).
    """
    plt = _plt()
    D = len(sbc.param_names)
    n_sbc = sbc.ranks.shape[0]
    L = sbc.n_posterior_samples

    fig = plt.figure(figsize=(3.1 * D + 1.0, 9.6))
    gs = fig.add_gridspec(3, D, height_ratios=[1.0, 1.15, 1.25], hspace=0.46, wspace=0.32)

    # Exact 95% binomial uniformity band for each histogram bin
    p_bin = 1.0 / n_bins
    lo_band = float(scipy_stats.binom.ppf(0.025, n_sbc, p_bin))
    hi_band = float(scipy_stats.binom.ppf(0.975, n_sbc, p_bin))
    exp_cnt = n_sbc * p_bin

    # ---- Row A: SBC Rank Histograms ----
    for d, name in enumerate(sbc.param_names):
        ax = fig.add_subplot(gs[0, d])
        counts, edges = np.histogram(sbc.ranks[:, d], bins=n_bins, range=(0, L + 1))
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = (edges[1] - edges[0]) * 0.86
        ax.axhspan(lo_band, hi_band, color=_C_BAND, alpha=0.85, zorder=0, label="95% uniform band")
        ax.axhline(exp_cnt, color="0.35", ls="--", lw=1.0, zorder=1)
        ax.bar(
            centers,
            counts,
            width=width,
            color=_C_FF,
            edgecolor="white",
            lw=0.6,
            alpha=0.88,
            zorder=2,
        )
        ks_p = sbc.ks_pvalues.get(name, float("nan"))
        ax.set_title(f"{name}\nKS p={ks_p:.2f}", fontsize=9.2)
        ax.set_xlabel("Rank")
        if d == 0:
            ax.set_ylabel("A. SBC count")
            ax.legend(fontsize=7.2, loc="upper right")

    # ---- Row B: True vs Posterior Mean Recovery ----
    for d, name in enumerate(sbc.param_names):
        ax = fig.add_subplot(gs[1, d])
        yt = sbc.theta_true[:, d]
        yp = sbc.theta_mean[:, d]
        err_lo = np.maximum(yp - sbc.theta_ci_low[:, d], 0.0)
        err_hi = np.maximum(sbc.theta_ci_high[:, d], yp) - yp
        ax.errorbar(
            yt,
            yp,
            yerr=[err_lo, err_hi],
            fmt="o",
            ms=3.2,
            color=_C_DEVEIN,
            ecolor="0.72",
            elinewidth=0.8,
            alpha=0.82,
        )
        lo_lim = float(min(yt.min(), yp.min()))
        hi_lim = float(max(yt.max(), yp.max()))
        pad = 0.06 * max(hi_lim - lo_lim, 0.1)
        ax.plot(
            [lo_lim - pad, hi_lim + pad], [lo_lim - pad, hi_lim + pad], "k--", lw=1.1, alpha=0.7
        )
        ax.set_xlim(lo_lim - pad, hi_lim + pad)
        ax.set_ylim(lo_lim - pad, hi_lim + pad)
        r2_val = sbc.r2.get(name, float("nan"))
        cov = sbc.coverage_90.get(name, float("nan"))
        ax.set_title(f"$R^2$={r2_val:.2f} | 90% cov={cov:.0%}", fontsize=9.0)
        ax.set_xlabel(f"True {name}")
        if d == 0:
            ax.set_ylabel("B. Posterior mean (±90% CI)")

    # ---- Row C: Neural-vs-Vascular Posterior Trade-Off Contour ----
    sup_idx = 0
    sd_idx = sbc.param_names.index("s_d") if "s_d" in sbc.param_names else D - 1
    col = min(max(trade_off_column, 0), sbc.sample_posteriors.shape[0] - 1)
    samps = sbc.sample_posteriors[col]  # (L, D)
    x_u = samps[:, sup_idx]
    y_sd = samps[:, sd_idx]

    ax_c1 = fig.add_subplot(gs[2, : max(2, D // 2)])
    ax_c1.scatter(
        x_u, y_sd, s=14, alpha=0.38, color=_C_DEVEIN, edgecolors="none", label="Posterior draws"
    )

    # 68% & 95% Gaussian covariance ellipses for clean identifiability readout
    if len(x_u) >= 4:
        cov_mat = np.cov(x_u, y_sd)
        vals, vecs = np.linalg.eigh(cov_mat)
        vals = np.maximum(vals, 1e-8)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        ang = np.linspace(0.0, 2.0 * np.pi, 120)
        circle = np.stack([np.cos(ang), np.sin(ang)], axis=0)
        for chi2_val, ls, lbl in ((2.279, "-", "68% contour"), (5.991, "--", "95% contour")):
            ell = (vecs * np.sqrt(vals * chi2_val)) @ circle
            ax_c1.plot(
                x_u.mean() + ell[0],
                y_sd.mean() + ell[1],
                color=_C_RAW,
                ls=ls,
                lw=1.7,
                label=lbl,
            )
    ax_c1.scatter(
        [sbc.theta_true[col, sup_idx]],
        [sbc.theta_true[col, sd_idx]],
        marker="*",
        s=150,
        color=_C_TRUTH,
        zorder=5,
        label="True parameter",
    )
    corr_val = (
        float(np.corrcoef(x_u, y_sd)[0, 1]) if np.std(x_u) > 1e-8 and np.std(y_sd) > 1e-8 else 0.0
    )
    ax_c1.set(
        xlabel=f"Superficial neural drive ({sbc.param_names[sup_idx]})",
        ylabel=f"Draining-vein CBV slope ({sbc.param_names[sd_idx]})",
        title=f"C. Neural-vs-Vascular Posterior Trade-Off (col #{col}, r={corr_val:+.2f})",
    )
    ax_c1.legend(fontsize=8, loc="best")

    # Companion panel: Recovery R^2 and 90% coverage summary across all parameters
    ax_c2 = fig.add_subplot(gs[2, max(2, D // 2) :])
    idx_p = np.arange(D)
    w = 0.36
    r2_vals = [max(sbc.r2.get(n, 0.0), -0.2) for n in sbc.param_names]
    cov_vals = [sbc.coverage_90.get(n, 0.0) for n in sbc.param_names]
    ax_c2.bar(idx_p - w / 2, r2_vals, width=w, color=_C_FF, label="Recovery $R^2$")
    ax_c2.bar(idx_p + w / 2, cov_vals, width=w, color=_C_FB, label="Empirical 90% coverage")
    ax_c2.axhline(0.90, color=_C_FB, ls=":", lw=1.2, label="Nominal 90% target")
    ax_c2.set_xticks(idx_p, sbc.param_names, rotation=20, ha="right")
    ax_c2.set_ylim(-0.1, 1.08)
    ax_c2.set_ylabel("Score")
    ax_c2.set_title("Parameter Recovery & Credible-Interval Calibration")
    ax_c2.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        title or f"Amortized Laminar SBI Calibration & Identifiability (n_SBC={n_sbc}, L={L})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_training_diagnostics(
    history: TrainingHistory,
    ppc_r2: torch.Tensor | np.ndarray,
    path: str | Path,
    *,
    ood_mask: torch.Tensor | np.ndarray | None = None,
    r2_threshold: float = 0.25,
    title: str | None = None,
) -> str:
    """Two-panel training convergence and posterior predictive :math:`R^2` figure."""
    plt = _plt()
    r2_np = _to_np(ppc_r2).reshape(-1)
    ood_np = _to_np(ood_mask).astype(bool).reshape(-1) if ood_mask is not None else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    epochs = np.arange(1, len(history.train_loss) + 1)
    if len(epochs) > 0:
        ax1.plot(epochs, history.train_loss, "-", color=_C_TRAIN, lw=2.0, label="Train NLL")
    if len(history.val_loss) > 0:
        ax1.plot(epochs, history.val_loss, "-", color=_C_VAL, lw=2.0, label="Validation NLL")
        ax1.axvline(
            history.best_epoch + 1,
            color="0.4",
            ls="--",
            lw=1.2,
            label=f"Best epoch ({history.best_epoch + 1}, val={history.best_val_loss:.2f})",
        )
    ax1.set(
        xlabel="Epoch",
        ylabel="Negative log-likelihood (nats)",
        title="A. Flow Training Convergence",
    )
    ax1.legend(fontsize=8.5, loc="upper right")

    r2_clip = np.clip(r2_np, -0.5, 1.0)
    bins = np.linspace(min(-0.1, float(r2_clip.min())), 1.0, 24)
    ax2.hist(
        r2_clip, bins=bins, color=_C_DEVEIN, edgecolor="white", alpha=0.85, label="All columns"
    )
    med = float(np.median(r2_np))
    q25, q75 = float(np.percentile(r2_np, 25)), float(np.percentile(r2_np, 75))
    ax2.axvline(
        med,
        color=_C_TRUTH,
        lw=2.0,
        ls="-",
        label=f"Median $R^2$={med:.2f} (IQR {q25:.2f}–{q75:.2f})",
    )
    ax2.axvline(
        r2_threshold, color=_C_RAW, lw=1.4, ls="--", label=f"OOD threshold ({r2_threshold:.2f})"
    )
    if ood_np is not None and len(ood_np) > 0:
        ood_pct = 100.0 * float(ood_np.mean())
        ax2.text(
            0.04,
            0.93,
            f"Flagged OOD: {int(ood_np.sum())}/{len(ood_np)} ({ood_pct:.1f}%)",
            transform=ax2.transAxes,
            va="top",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "0.8",
                "alpha": 0.9,
            },
        )
    ax2.set(
        xlabel="Posterior predictive $R^2$",
        ylabel="Column count",
        title="B. Posterior Predictive Fit Across Columns",
    )
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        title or "Amortized Laminar SBI — Training & Posterior Predictive Diagnostics",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)


__all__ = [
    "plot_laminar_recovery_summary",
    "plot_sbi_calibration",
    "plot_training_diagnostics",
]
