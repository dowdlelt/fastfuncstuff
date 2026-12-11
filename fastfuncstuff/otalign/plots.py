"""Publication-grade, Agg-safe diagnostic figures for FUGW & SpectralOT alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fastfuncstuff.otalign.align import CVEvaluationResult, OTAlignResult, ParetoPoint


def _pool_matrix(mat: np.ndarray, max_dim: int = 128) -> np.ndarray:
    """Block-average a large 2-D matrix down to at most ``max_dim x max_dim``."""
    n, m = mat.shape
    if n <= max_dim and m <= max_dim:
        return mat
    rn = int(np.ceil(n / max_dim))
    cm = int(np.ceil(m / max_dim))
    n_out = n // rn
    m_out = m // cm
    trimmed = mat[: n_out * rn, : m_out * cm]
    return trimmed.reshape(n_out, rn, m_out, cm).mean(axis=(1, 3))


def _save_if_requested(fig: Figure, output_path: str | Path | None, dpi: int) -> None:
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas = FigureCanvasAgg(fig)
        canvas.print_figure(str(out), dpi=dpi, bbox_inches="tight")


def plot_otalign_summary(
    result: OTAlignResult,
    cv_result: CVEvaluationResult | None = None,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    dpi: int = 160,
) -> Figure:
    """4-panel interpretive summary figure for FUGW / SpectralOT alignment.

    Panels:
    - (A) Transport plan conditional distribution ``P(j | i)``, sparsity & diagonal
      concentration.
    - (B) Held-out Inter-Subject Correlation (ISC): Anatomical vs FUGW scatter and
      gain distribution (or coupling sharpness if ``cv_result`` is omitted).
    - (C) Local areal expansion / compression ``log2(mass ratio)`` from unbalanced
      marginal relaxation.
    - (D) Cortical displacement distance distribution and FUGW objective convergence.
    """
    fig = Figure(figsize=(12.5, 9.2), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel A: Transport plan structure ------------------------------------
    cond_p: np.ndarray | None = None
    if result.plan is not None:
        plan = np.asarray(result.plan, dtype=np.float64)
        row_sums = np.maximum(plan.sum(axis=1, keepdims=True), 1e-12)
        cond_p = plan / row_sums
        vis_p = _pool_matrix(cond_p, max_dim=128)
        im = ax_a.imshow(vis_p, aspect="auto", cmap="magma", interpolation="nearest")
        fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04, label="P(target | source)")

        # Entropy and effective target support per source vertex.
        safe_p = np.where(cond_p > 1e-15, cond_p, 1.0)
        row_ent = -np.sum(np.where(cond_p > 1e-15, cond_p * np.log(safe_p), 0.0), axis=1)
        eff_k = float(np.mean(np.exp(row_ent)))
        stats_txt = f"eff. support = {eff_k:.1f} verts"
        if plan.shape[0] == plan.shape[1]:
            n = plan.shape[0]
            band = max(1, int(round(0.05 * n)))
            rows_i = np.arange(n)[:, None]
            cols_j = np.arange(n)[None, :]
            diag_mass = float(plan[np.abs(rows_i - cols_j) <= band].sum() / max(plan.sum(), 1e-12))
            stats_txt += f"\n5% diag mass = {100.0 * diag_mass:.1f}%"
        ax_a.text(
            0.03,
            0.96,
            stats_txt,
            transform=ax_a.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 3.5},
        )
        ax_a.set_title("(A) Transport Plan Structure (P)", fontweight="bold", fontsize=10.5)
        ax_a.set_xlabel("Target vertices")
        ax_a.set_ylabel("Source vertices")
    else:
        n_s = int(result.source_marginal.size)
        n_t = int(result.target_marginal.size)
        ax_a.hist(
            np.asarray(result.source_mass_ratio, dtype=np.float64),
            bins=32,
            alpha=0.7,
            color="#d62728",
            label=f"Source (N={n_s:,})",
        )
        ax_a.hist(
            np.asarray(result.target_mass_ratio, dtype=np.float64),
            bins=32,
            alpha=0.6,
            color="#1f77b4",
            label=f"Target (N={n_t:,})",
        )
        ax_a.axvline(1.0, color="#444444", linestyle="--", linewidth=1.0)
        ax_a.set_title("(A) Implicit Tiled Plan Marginals", fontweight="bold", fontsize=10.5)
        ax_a.set_xlabel("Marginal mass ratio")
        ax_a.set_ylabel("Vertex count")
        ax_a.legend(loc="upper right", fontsize=8, frameon=True)
        ax_a.grid(True, alpha=0.25)

    # --- Panel B: Held-out ISC gain -------------------------------------------
    if cv_result is not None and cv_result.anatomical_isc is not None:
        anat = np.asarray(cv_result.anatomical_isc, dtype=np.float64)
        fugw = np.asarray(cv_result.aligned_isc, dtype=np.float64)
        delta = fugw - anat
        lo = float(min(anat.min(), fugw.min(), -0.1))
        hi = float(max(anat.max(), fugw.max(), 1.0))
        ax_b.scatter(anat, fugw, s=14, alpha=0.55, c="#1f77b4", edgecolors="none", label="Vertices")
        ax_b.plot([lo, hi], [lo, hi], linestyle="--", color="#444444", linewidth=1.2, label="Unity")
        ax_b.set_xlim(lo - 0.03, hi + 0.03)
        ax_b.set_ylim(lo - 0.03, hi + 0.03)
        ax_b.set_xlabel("Anatomical held-out ISC (r)")
        ax_b.set_ylabel("FUGW held-out ISC (r)")
        ax_b.set_title(
            "(B) Held-Out ISC Gain (Anatomical vs FUGW)", fontweight="bold", fontsize=10.5
        )
        ax_b.grid(True, alpha=0.25)

        summary_lines = [
            f"Anat mean r = {cv_result.mean_anatomical_isc:.3f}",
            f"FUGW mean r = {cv_result.mean_aligned_isc:.3f} (Δ={np.mean(delta):+.3f})",
        ]
        if cv_result.retrieval_acc_anatomical is not None:
            summary_lines.append(
                f"Retrieval: {100 * cv_result.retrieval_acc_anatomical:.1f}% → "
                f"{100 * cv_result.retrieval_acc_aligned:.1f}%"
            )
        ax_b.text(
            0.04,
            0.96,
            "\n".join(summary_lines),
            transform=ax_b.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"facecolor": "#f8f9fa", "edgecolor": "#cccccc", "pad": 4.0},
        )
        # Inset histogram of per-vertex ISC gain.
        inset = ax_b.inset_axes([0.58, 0.08, 0.38, 0.32])
        inset.hist(delta, bins=20, color="#2ca02c", alpha=0.75, edgecolor="white", linewidth=0.4)
        inset.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        inset.set_title("ΔISC", fontsize=7.5, pad=2)
        inset.tick_params(labelsize=6.5)
    elif cv_result is not None:
        fugw = np.asarray(cv_result.aligned_isc, dtype=np.float64)
        ax_b.hist(fugw, bins=24, color="#1f77b4", alpha=0.8, edgecolor="white")
        ax_b.axvline(cv_result.mean_aligned_isc, color="#d62728", linestyle="--", linewidth=1.4)
        ax_b.set_title("(B) Held-Out FUGW ISC Distribution", fontweight="bold", fontsize=10.5)
        ax_b.set_xlabel("Held-out ISC (r)")
        ax_b.set_ylabel("Vertex count")
        ax_b.grid(True, alpha=0.25)
    elif cond_p is not None:
        max_w = cond_p.max(axis=1)
        ax_b.hist(max_w, bins=24, color="#1f77b4", alpha=0.8, edgecolor="white")
        ax_b.set_title("(B) Row-Peak Transport Concentration", fontweight="bold", fontsize=10.5)
        ax_b.set_xlabel("max_j P(j | i)")
        ax_b.set_ylabel("Source vertex count")
        ax_b.grid(True, alpha=0.25)
    else:
        ax_b.hist(
            np.asarray(result.log2_area_ratio_source, dtype=np.float64),
            bins=24,
            color="#1f77b4",
            alpha=0.8,
            edgecolor="white",
        )
        ax_b.set_title("(B) Source Log2 Area Ratio", fontweight="bold", fontsize=10.5)
        ax_b.set_xlabel("log2(m_s / a)")
        ax_b.set_ylabel("Source vertex count")
        ax_b.grid(True, alpha=0.25)

    # --- Panel C: Local areal expansion / compression -------------------------
    log2_s = np.asarray(result.log2_area_ratio_source, dtype=np.float64)
    log2_t = np.asarray(result.log2_area_ratio_target, dtype=np.float64)
    idx_s = np.arange(log2_s.size)
    ax_c.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax_c.axhspan(-0.5, 0.5, color="#e9ecef", alpha=0.6, label="±1.4× neutral band")
    ax_c.plot(idx_s, log2_s, color="#d62728", linewidth=1.2, alpha=0.85, label="Source log2(m_s/a)")
    if log2_t.size == log2_s.size:
        ax_c.plot(
            idx_s, log2_t, color="#1f77b4", linewidth=1.1, alpha=0.75, label="Target log2(m_t/b)"
        )
    ax_c.set_title(
        "(C) Local Areal Expansion / Compression (Unbalanced Mass)",
        fontweight="bold",
        fontsize=10.5,
    )
    ax_c.set_xlabel("Vertex index")
    ax_c.set_ylabel("log2(marginal mass ratio)")
    ax_c.legend(loc="upper right", fontsize=8, frameon=True)
    ax_c.grid(True, alpha=0.25)
    rho_label = "∞ (balanced)" if result.rho is None else f"{result.rho:g}"
    ax_c.text(
        0.03,
        0.05,
        f"ρ = {rho_label} | source range [{log2_s.min():+.2f}, {log2_s.max():+.2f}]",
        transform=ax_c.transAxes,
        fontsize=8.2,
        bbox={"facecolor": "#f8f9fa", "edgecolor": "#cccccc", "pad": 3.5},
    )

    # --- Panel D: Cortical displacement & FUGW convergence --------------------
    iters = np.arange(len(result.loss_history))
    loss = np.asarray(result.loss_history, dtype=np.float64)
    ax_d.plot(
        iters, loss, marker="o", markersize=3.5, linewidth=1.8, color="#2c3e50", label="FUGW loss"
    )
    ax_d.set_xlabel("FUGW BCD iteration")
    ax_d.set_ylabel("Objective value", color="#2c3e50")
    ax_d.tick_params(axis="y", labelcolor="#2c3e50")
    ax_d.set_title("(D) FUGW Convergence & Cortical Displacement", fontweight="bold", fontsize=10.5)
    ax_d.grid(True, alpha=0.25)

    if result.displacement_source is not None:
        disp = np.asarray(result.displacement_source, dtype=np.float64)
        inset_d = ax_d.inset_axes([0.48, 0.45, 0.48, 0.46])
        inset_d.hist(disp, bins=20, color="#ff7f0e", alpha=0.8, edgecolor="white", linewidth=0.4)
        inset_d.axvline(float(np.mean(disp)), color="#c0392b", linestyle="--", linewidth=1.2)
        inset_d.set_title(f"Displacement (mean={np.mean(disp):.2f})", fontsize=8, pad=2)
        inset_d.tick_params(labelsize=7)

    sup = title or f"FUGW Alignment Summary (α={result.alpha:g}, ρ={rho_label}, ε={result.eps:g})"
    fig.suptitle(sup, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save_if_requested(fig, output_path, dpi)
    return fig


def plot_alpha_pareto(
    pareto_points: list[ParetoPoint],
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    dpi: int = 160,
) -> Figure:
    """Pareto frontier sweeping ``alpha`` in ``[0, 1]`` (functional ISC vs topology).

    Highlights Pareto-optimal operating points and stars the sweet-spot ``alpha*``.
    """
    if not pareto_points:
        raise ValueError("pareto_points must be non-empty")

    pts = sorted(pareto_points, key=lambda p: p.alpha)
    alphas = np.array([p.alpha for p in pts], dtype=np.float64)
    iscs = np.array([p.mean_heldout_isc for p in pts], dtype=np.float64)
    topos = np.array([p.topological_preservation for p in pts], dtype=np.float64)

    fig = Figure(figsize=(8.2, 6.0), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    # Trajectory connecting alpha from 0 (pure functional) to 1 (pure geometric).
    ax.plot(topos, iscs, color="#adb5bd", linewidth=1.6, zorder=1, label="α sweep trajectory")

    # Pareto frontier envelope.
    pareto_pts = sorted([p for p in pts if p.is_pareto], key=lambda p: p.topological_preservation)
    if len(pareto_pts) >= 2:
        ax.plot(
            [p.topological_preservation for p in pareto_pts],
            [p.mean_heldout_isc for p in pareto_pts],
            linestyle="--",
            color="#2ca02c",
            linewidth=2.0,
            zorder=2,
            label="Pareto frontier",
        )

    sc = ax.scatter(
        topos,
        iscs,
        c=alphas,
        cmap="viridis",
        s=90,
        edgecolors="black",
        linewidths=0.8,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("α (0 = pure functional, 1 = pure geometric)")

    for p in pts:
        offset = (6, 6) if not p.is_sweet_spot else (8, -14)
        ax.annotate(
            f"α={p.alpha:g}",
            (p.topological_preservation, p.mean_heldout_isc),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.5,
            fontweight="bold" if p.is_sweet_spot else "normal",
        )
        if p.is_sweet_spot:
            ax.scatter(
                [p.topological_preservation],
                [p.mean_heldout_isc],
                marker="*",
                s=280,
                c="#ffbe0b",
                edgecolors="#b5179e",
                linewidths=1.2,
                zorder=5,
                label=f"Sweet spot α*={p.alpha:g}",
            )

    ax.set_xlabel("Topological preservation (distance correlation r)")
    ax.set_ylabel("Held-out functional ISC (r)")
    ax.set_title(
        title or "FUGW Functional-Geometric Pareto Frontier (α ∈ [0, 1])",
        fontweight="bold",
        fontsize=11.5,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    fig.tight_layout()
    _save_if_requested(fig, output_path, dpi)
    return fig
