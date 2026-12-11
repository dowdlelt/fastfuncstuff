"""Publication-grade, Agg-safe diagnostic figures for 5D complex multi-echo unmixing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from fastfuncstuff.complex_me.physics import TWO_PI
from fastfuncstuff.complex_me.unmix import ComplexMEResult


def _pick_exemplar_voxels(
    result: ComplexMEResult,
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    """Select (microvascular_tissue, macrovascular_vein, thermal_noise) voxel coordinates."""
    mask_np = result.mask.detach().cpu().numpy()
    vein_np = result.vein_index.detach().cpu().numpy()
    dr2s_std = result.delta_r2s_micro.detach().cpu().numpy().std(axis=-1)

    # Vein voxel: highest vein index inside mask.
    vein_score = np.where(mask_np, vein_np, -1.0)
    vx, vy, vz = np.unravel_index(int(np.argmax(vein_score)), vein_score.shape)
    vein_vox = (int(vx), int(vy), int(vz))

    # Microvascular tissue voxel: low vein index, strong microvascular BOLD modulation.
    tissue_cand = mask_np & (vein_np < max(0.35, float(np.median(vein_np[mask_np]))))
    if not np.any(tissue_cand):
        tissue_cand = mask_np
    tissue_score = np.where(tissue_cand, dr2s_std, -1.0)
    tx, ty, tz = np.unravel_index(int(np.argmax(tissue_score)), tissue_score.shape)
    tissue_vox = (int(tx), int(ty), int(tz))

    # Thermal noise voxel: outside brain mask (or lowest S0 if mask fills volume).
    bg_coords = np.argwhere(~mask_np)
    if len(bg_coords) > 0:
        # Pick a background voxel near the mid-slice.
        mid_z = mask_np.shape[2] // 2
        z_dist = np.abs(bg_coords[:, 2] - mid_z)
        nc = bg_coords[int(np.argmin(z_dist))]
        noise_vox = (int(nc[0]), int(nc[1]), int(nc[2]))
    else:
        s0_np = result.s0_base.detach().cpu().numpy()
        nx, ny, nz = np.unravel_index(int(np.argmin(s0_np)), s0_np.shape)
        noise_vox = (int(nx), int(ny), int(nz))

    return tissue_vox, vein_vox, noise_vox


def _align_phasor(
    z_t: np.ndarray,
    phi0: float,
    omega_base_rad: float,
    te_s: float,
) -> np.ndarray:
    """Rotate a complex timeseries to zero static phase and subtract its temporal mean."""
    z_rot = z_t * np.exp(-1j * (phi0 + omega_base_rad * te_s))
    return z_rot - z_rot.mean()


def plot_complex_phasor_diagnostics(
    result: ComplexMEResult,
    raw_data: torch.Tensor,
    output_path: str | Path,
    *,
    tissue_vox: tuple[int, int, int] | None = None,
    vein_vox: tuple[int, int, int] | None = None,
    noise_vox: tuple[int, int, int] | None = None,
    echo_idx: int | None = None,
    dpi: int = 180,
) -> Path:
    """Render complex phasor, TE-phase linearity, and Marchenko-Pastur spectrum diagnostics.

    Panels:
    - (A1) Argand-plane (Real vs Imag) trajectory for an exemplar microvascular tissue voxel
      (before vs after 5D complex unmixing).
    - (A2) Argand-plane trajectory for a macrovascular draining vein voxel vs thermal noise
      (before vs after 5D unmixing).
    - (B) Echo-time phase linearity check Delta-phi(TE) vs TE showing exact Delta-omega * TE lock.
    - (C) 5D Casorati singular value spectrum vs Marchenko-Pastur bulk edge & optimal shrinkage.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    auto_t, auto_v, auto_n = _pick_exemplar_voxels(result)
    tv = tissue_vox if tissue_vox is not None else auto_t
    vv = vein_vox if vein_vox is not None else auto_v
    nv = noise_vox if noise_vox is not None else auto_n

    tes_ms = result.tes_ms.detach().cpu().numpy()
    tes_s = tes_ms / 1000.0
    n_echo = len(tes_ms)
    e_idx = echo_idx if echo_idx is not None else min(1, n_echo - 1)

    raw_np = raw_data.detach().cpu().numpy()
    demod_np = result.data_demod.detach().cpu().numpy()
    den_np = result.data_denoised.detach().cpu().numpy()
    phi0_np = result.phi0_base.detach().cpu().numpy()
    omega_np = result.omega_base_hz.detach().cpu().numpy() * TWO_PI

    fig = Figure(figsize=(13.0, 9.5), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # ---- Panel A1: Microvascular Tissue Voxel Argand Plane ----
    ax_a1 = fig.add_subplot(gs[0, 0])
    z_t_raw = _align_phasor(
        raw_np[tv[0], tv[1], tv[2], e_idx], phi0_np[tv], omega_np[tv], tes_s[e_idx]
    )
    z_t_unm = _align_phasor(
        demod_np[tv[0], tv[1], tv[2], e_idx], phi0_np[tv], omega_np[tv], tes_s[e_idx]
    )
    ax_a1.scatter(z_t_raw.real, z_t_raw.imag, s=16, alpha=0.35, color="#7f8c8d", label="Raw 5D")
    ax_a1.plot(z_t_unm.real, z_t_unm.imag, color="#008080", lw=1.6, alpha=0.85, label="5D Unmixed")
    ax_a1.scatter(z_t_unm.real, z_t_unm.imag, s=18, color="#006666", zorder=4)
    ax_a1.axhline(0.0, color="#cccccc", lw=0.8, ls="--")
    ax_a1.axvline(0.0, color="#cccccc", lw=0.8, ls="--")
    ax_a1.set_aspect("equal", adjustable="datalim")
    ax_a1.set_title(
        f"(A1) Microvascular Tissue Argand Trajectory (TE={tes_ms[e_idx]:.0f} ms)\n"
        f"voxel {tv}, vein idx={float(result.vein_index[tv]):.2f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_a1.set_xlabel("Radial ΔRe(S) [magnitude / BOLD]")
    ax_a1.set_ylabel("Tangential ΔIm(S) [phase / B0]")
    ax_a1.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax_a1.grid(True, alpha=0.25)

    # ---- Panel A2: Macrovascular Vein vs Thermal Noise Argand Plane ----
    ax_a2 = fig.add_subplot(gs[0, 1])
    z_v_raw = _align_phasor(
        raw_np[vv[0], vv[1], vv[2], e_idx], phi0_np[vv], omega_np[vv], tes_s[e_idx]
    )
    z_v_unm = _align_phasor(
        demod_np[vv[0], vv[1], vv[2], e_idx], phi0_np[vv], omega_np[vv], tes_s[e_idx]
    )
    z_n_raw = raw_np[nv[0], nv[1], nv[2], e_idx] - raw_np[nv[0], nv[1], nv[2], e_idx].mean()
    z_n_unm = den_np[nv[0], nv[1], nv[2], e_idx] - den_np[nv[0], nv[1], nv[2], e_idx].mean()

    ax_a2.scatter(z_v_raw.real, z_v_raw.imag, s=15, alpha=0.28, color="#e67e22", label="Vein Raw")
    ax_a2.plot(
        z_v_unm.real, z_v_unm.imag, color="#c0392b", lw=1.6, alpha=0.9, label="Vein 5D Unmixed"
    )
    ax_a2.scatter(z_v_unm.real, z_v_unm.imag, s=16, color="#922b21", zorder=4)
    ax_a2.scatter(
        z_n_raw.real,
        z_n_raw.imag,
        s=14,
        alpha=0.35,
        color="#3498db",
        marker="x",
        label="Thermal Raw",
    )
    ax_a2.scatter(
        z_n_unm.real,
        z_n_unm.imag,
        s=20,
        alpha=0.9,
        color="#1b4f72",
        marker="+",
        label="Thermal 5D Denoised",
    )
    ax_a2.axhline(0.0, color="#cccccc", lw=0.8, ls="--")
    ax_a2.axvline(0.0, color="#cccccc", lw=0.8, ls="--")
    ax_a2.set_aspect("equal", adjustable="datalim")
    ax_a2.set_title(
        f"(A2) Macrovascular Vein vs Thermal Noise (TE={tes_ms[e_idx]:.0f} ms)\n"
        f"vein {vv} (idx={float(result.vein_index[vv]):.2f}), noise {nv}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_a2.set_xlabel("Radial ΔRe(S)")
    ax_a2.set_ylabel("Tangential ΔIm(S)")
    ax_a2.legend(frameon=True, fontsize=8.0, loc="upper right")
    ax_a2.grid(True, alpha=0.25)

    # ---- Panel B: Echo-Time Phase Linearity Check Delta-phi(TE) vs TE ----
    ax_b = fig.add_subplot(gs[1, 0])
    b0_hz_t = result.b0_hz[tv].detach().cpu().numpy()
    t_peak = int(np.argmax(np.abs(b0_hz_t)))
    df_peak_hz = float(b0_hz_t[t_peak])
    dw_peak = TWO_PI * df_peak_hz

    # Measured phase shift relative to static baseline at peak B0 drift timepoint.
    z_raw_te = raw_np[tv[0], tv[1], tv[2], :, t_peak]
    z_den_te = den_np[tv[0], tv[1], tv[2], :, t_peak]
    static_ref = np.exp(1j * (phi0_np[tv] + omega_np[tv] * tes_s))
    dphi_raw = np.angle(z_raw_te * np.conj(static_ref))
    dphi_den = np.angle(z_den_te * np.conj(static_ref))
    # Unwrap relative to the linear model so plot stays continuous even past +-pi.
    model_te = dw_peak * tes_s
    dphi_raw_u = model_te + np.angle(np.exp(1j * (dphi_raw - model_te)))
    dphi_den_u = model_te + np.angle(np.exp(1j * (dphi_den - model_te)))

    te_line = np.linspace(0.0, float(tes_ms[-1]) * 1.08, 100)
    ax_b.plot(
        te_line,
        dw_peak * (te_line / 1000.0),
        color="#2c3e50",
        lw=2.0,
        label=f"Physics lock: Δφ = 2π·({df_peak_hz:+.2f} Hz)·TE",
    )
    ax_b.scatter(tes_ms, dphi_raw_u, s=48, color="#95a5a6", zorder=3, label="Raw echoes")
    ax_b.scatter(tes_ms, dphi_den_u, s=56, color="#d35400", zorder=5, label="5D denoised echoes")

    ss_res = float(np.sum((dphi_den_u - model_te) ** 2))
    ss_tot = float(np.sum((dphi_den_u - dphi_den_u.mean()) ** 2)) + 1e-12
    r2_lin = max(0.0, 1.0 - ss_res / ss_tot)
    ax_b.set_title(
        f"(B) Echo-Time Phase Linearity Check (t={t_peak}, R²={r2_lin:.4f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_b.set_xlabel("Echo Time TE (ms)")
    ax_b.set_ylabel("Phase Shift Δφ(TE) (rad)")
    ax_b.legend(frameon=True, fontsize=8.5)
    ax_b.grid(True, alpha=0.25)

    # ---- Panel C: Singular Value Spectrum vs Marchenko-Pastur Bulk Edge ----
    ax_c = fig.add_subplot(gs[1, 1])
    if result.nordic_summary is not None:
        ns = result.nordic_summary
        idx = np.arange(1, len(ns.sv_raw) + 1)
        ax_c.semilogy(
            idx,
            np.maximum(ns.sv_raw, 1e-6),
            "o-",
            ms=3.5,
            color="#34495e",
            label="Raw Casorati SVs",
        )
        kept = ns.sv_shrunk > 0
        if np.any(kept):
            ax_c.semilogy(
                idx[kept],
                ns.sv_shrunk[kept],
                "s-",
                ms=4.0,
                color="#16a085",
                label="Gavish-Donoho shrunk",
            )
        ax_c.axhline(
            ns.mp_bulk_edge,
            color="#c0392b",
            ls="--",
            lw=1.6,
            label=f"MP bulk edge λ+ = {ns.mp_bulk_edge:.1f}",
        )
        ax_c.axhspan(
            max(float(ns.sv_raw.min()) * 0.8, 1e-6),
            ns.mp_bulk_edge,
            color="#e74c3c",
            alpha=0.10,
            label="Thermal noise bulk",
        )
        ax_c.text(
            0.97,
            0.95,
            f"σ̂ = {ns.sigma_est:.2f}\nβ = {ns.beta:.2f}\nmean rank = {ns.mean_rank_kept:.1f}",
            transform=ax_c.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88},
        )
        ax_c.legend(frameon=True, fontsize=8.0, loc="lower left")
    else:
        ax_c.text(
            0.5,
            0.5,
            "5D NORDIC denoising disabled",
            ha="center",
            va="center",
            transform=ax_c.transAxes,
        )
    ax_c.set_title(
        "(C) 5D Casorati Singular Value Spectrum vs MP Bulk Edge",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_c.set_xlabel("Singular Component Index")
    ax_c.set_ylabel("Singular Value (log scale)")
    ax_c.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Unified Complex 5D Multi-Echo Physics Tensor Unmixing — Phasor & Spectral Diagnostics",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def plot_unmixing_maps(
    result: ComplexMEResult,
    output_path: str | Path,
    *,
    exemplar_vox: tuple[int, int, int] | None = None,
    slice_z: int | None = None,
    dpi: int = 180,
) -> Path:
    """Render spatial unmixing maps, exemplar voxel decomposition, and tSNR/variance summaries.

    Panels:
    - (A) Mid-slice maps of baseline T2* (ms), Macrovascular Vein Index, Dynamic B0 RMS (Hz),
      and tSNR Gain (5D Unmixed / Raw OC).
    - (B) Exemplar voxel timeseries decomposing Raw Echoes -> Delta-R2* (BOLD), Delta-S0
      (inflow/motion), and Delta-f_B0 (Hz drift).
    - (C) Voxelwise tSNR distribution (Raw OC vs Unmixed) and BOLD vs non-BOLD variance separation.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    auto_t, _, _ = _pick_exemplar_voxels(result)
    ev = exemplar_vox if exemplar_vox is not None else auto_t
    mask_np = result.mask.detach().cpu().numpy()
    nz = mask_np.shape[2]
    z_sl = slice_z if slice_z is not None else nz // 2

    def _masked_slice(vol: torch.Tensor) -> np.ndarray:
        arr = vol.detach().cpu().numpy()[:, :, z_sl]
        return np.where(mask_np[:, :, z_sl], arr, np.nan)

    fig = Figure(figsize=(14.0, 11.0), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(3, 4, figure=fig, hspace=0.40, wspace=0.30, height_ratios=[1.05, 1.15, 1.0])

    # ---- Row 1: Panel A (4 Mid-Slice Maps) ----
    maps_spec = [
        (_masked_slice(result.t2s_ms), "Baseline T2* (ms)", "viridis", (10.0, 65.0)),
        (_masked_slice(result.vein_index), "Macrovascular Vein Index", "magma", (0.0, 1.0)),
        (_masked_slice(result.b0_rms_hz), "Dynamic B0 RMS (Hz)", "plasma", None),
        (_masked_slice(result.tsnr_gain), "tSNR Gain (Unmixed / Raw OC)", "cividis", None),
    ]
    for col, (sl_data, title, cmap, vlim) in enumerate(maps_spec):
        ax = fig.add_subplot(gs[0, col])
        vmin, vmax = vlim if vlim is not None else (None, None)
        im = ax.imshow(sl_data.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"(A{col + 1}) {title}", fontsize=9.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ---- Row 2: Panel B (Exemplar Voxel Timeseries Decomposition) ----
    n_time = int(result.delta_r2s_micro.shape[-1])
    t_sec = np.arange(n_time) * result.tr

    ax_b1 = fig.add_subplot(gs[1, :2])
    oc_raw = result.optcom_raw[ev].detach().cpu().numpy()
    oc_unm = result.optcom_unmixed[ev].detach().cpu().numpy()
    oc_raw_psc = 100.0 * (oc_raw - oc_raw.mean()) / max(abs(float(oc_raw.mean())), 1e-6)
    oc_unm_psc = 100.0 * (oc_unm - oc_unm.mean()) / max(abs(float(oc_unm.mean())), 1e-6)
    ax_b1.plot(t_sec, oc_raw_psc, color="#95a5a6", lw=1.1, alpha=0.85, label="Raw Magnitude OC (%)")
    ax_b1.plot(
        t_sec, oc_unm_psc, color="#008080", lw=1.8, label="5D Unmixed Microvascular BOLD (%)"
    )
    ax_b1.set_title(
        f"(B1) Exemplar Voxel {ev}: Raw OC vs 5D Unmixed BOLD",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_b1.set_xlabel("Time (s)")
    ax_b1.set_ylabel("Signal Change (%)")
    ax_b1.legend(frameon=True, fontsize=8.5)
    ax_b1.grid(True, alpha=0.25)

    ax_b2 = fig.add_subplot(gs[1, 2:])
    neg_dr2s = -result.delta_r2s_micro[ev].detach().cpu().numpy()
    ds0_pct = (
        100.0 * result.delta_s0[ev].detach().cpu().numpy() / max(float(result.s0_base[ev]), 1e-6)
    )
    b0_hz = result.b0_hz[ev].detach().cpu().numpy()

    def _z(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / max(float(x.std()), 1e-6)

    ax_b2.plot(t_sec, _z(neg_dr2s) + 3.0, color="#16a085", lw=1.6, label="-ΔR2* BOLD (z + 3)")
    ax_b2.plot(t_sec, _z(ds0_pct), color="#e67e22", lw=1.4, label="ΔS0 Inflow/Motion (z)")
    ax_b2.plot(t_sec, _z(b0_hz) - 3.0, color="#8e44ad", lw=1.4, label="Δf_B0 Drift (z - 3)")
    ax_b2.set_title(
        "(B2) Physics Decomposition: ΔR2* (BOLD), ΔS0 (Inflow), Δf_B0 (Hz)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_b2.set_xlabel("Time (s)")
    ax_b2.set_ylabel("Normalized Amplitude (offset)")
    ax_b2.legend(frameon=True, fontsize=8.0, loc="upper right")
    ax_b2.grid(True, alpha=0.25)

    # ---- Row 3: Panel C (tSNR Histogram & Variance Separation) ----
    ax_c1 = fig.add_subplot(gs[2, :2])
    tsnr_raw = result.tsnr_raw_oc.detach().cpu().numpy()[mask_np]
    tsnr_unm = result.tsnr_unmixed.detach().cpu().numpy()[mask_np]
    bins = np.linspace(
        0.0,
        float(np.percentile(np.concatenate([tsnr_raw, tsnr_unm]), 98)) * 1.05 + 1.0,
        28,
    )
    ax_c1.hist(
        tsnr_raw,
        bins=bins,
        alpha=0.55,
        color="#7f8c8d",
        label=f"Raw OC (med={np.median(tsnr_raw):.1f})",
    )
    ax_c1.hist(
        tsnr_unm,
        bins=bins,
        alpha=0.65,
        color="#16a085",
        label=f"5D Unmixed (med={np.median(tsnr_unm):.1f})",
    )
    ax_c1.set_title(
        "(C1) Voxelwise tSNR Distribution (Raw OC vs 5D Unmixed)", fontsize=10.2, fontweight="bold"
    )
    ax_c1.set_xlabel("Temporal SNR (mean / std)")
    ax_c1.set_ylabel("Voxel Count")
    ax_c1.legend(frameon=True, fontsize=8.5)
    ax_c1.grid(True, alpha=0.25)

    ax_c2 = fig.add_subplot(gs[2, 2:])
    # Fractional signal variance explained by each physical component across the brain mask.
    te_mid = float(result.tes_ms[min(1, len(result.tes_ms) - 1)]) / 1000.0
    var_micro = float(
        np.mean((result.delta_r2s_micro.detach().cpu().numpy()[mask_np] * te_mid) ** 2)
    )
    var_macro = float(
        np.mean((result.delta_r2s_macro.detach().cpu().numpy()[mask_np] * te_mid) ** 2)
    )
    s0_rel = result.delta_s0.detach().cpu().numpy()[mask_np] / np.maximum(
        result.s0_base.detach().cpu().numpy()[mask_np, None], 1e-6
    )
    var_s0 = float(np.mean(s0_rel**2))
    b0_rad_te = TWO_PI * result.b0_hz.detach().cpu().numpy()[mask_np] * te_mid
    var_b0 = float(np.mean(b0_rad_te**2))
    s_mid_base = result.s0_base.detach().cpu().numpy()[mask_np] * np.exp(
        -result.r2s_base.detach().cpu().numpy()[mask_np] * te_mid
    )
    therm_rel = result.thermal_residual_rms.detach().cpu().numpy()[mask_np] / np.maximum(
        s_mid_base, 1e-6
    )
    var_therm = float(np.mean(therm_rel**2))

    labels = [
        "Micro BOLD\n(ΔR2*)",
        "Macro Vein\n(ΔR2*_vein)",
        "Inflow/Motion\n(ΔS0/S0)",
        "B0 Drift\n(Δω·TE)",
        "Thermal\nNoise",
    ]
    vals = np.array([var_micro, var_macro, var_s0, var_b0, var_therm], dtype=np.float64)
    pcts = 100.0 * vals / max(float(vals.sum()), 1e-12)
    colors = ["#16a085", "#c0392b", "#e67e22", "#8e44ad", "#7f8c8d"]
    bars = ax_c2.bar(labels, pcts, color=colors, edgecolor="#2c3e50", linewidth=0.7)
    for bar, pct in zip(bars, pcts, strict=True):
        ax_c2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_c2.set_ylim(0.0, max(float(pcts.max()) * 1.18, 10.0))
    ax_c2.set_title(
        "(C2) BOLD vs Non-BOLD Variance Separation (Mask Mean)", fontsize=10.2, fontweight="bold"
    )
    ax_c2.set_ylabel("Relative Variance Share (%)")
    ax_c2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Unified Complex 5D Multi-Echo Physics Tensor Unmixing — Maps & Component Separation",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out
