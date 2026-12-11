"""Publication-grade, Agg-safe diagnostic figures for cortical wave mechanics.

All figure functions construct a standalone :class:`matplotlib.figure.Figure`
backed by :class:`matplotlib.backends.backend_agg.FigureCanvasAgg` so they
never depend on a GUI display or mutate global pyplot state.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from fastfuncstuff.waves.eigenmodes import DispersionResult, EigenmodeBasis
from fastfuncstuff.waves.helmholtz import HelmholtzResult
from fastfuncstuff.waves.neural_field import NeuralFieldResult


def _project_surface_2d(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equirectangular (longitude, latitude) projection of a 3D surface around its centroid.

    Returns ``(lon, lat, basis_2d)`` where ``lon`` is in ``[-pi, pi]``, ``lat``
    is in ``[-pi/2, pi/2]``, and ``basis_2d`` has shape ``(V, 2, 3)`` holding the
    local unit tangent directions ``(e_lon, e_lat)`` for projecting 3D tangent
    vectors cleanly into 2D quiver arrows.
    """
    v = np.asarray(vertices, dtype=np.float64)
    centered = v - np.mean(v, axis=0, keepdims=True)
    r = np.linalg.norm(centered, axis=1, keepdims=True)
    u = centered / np.maximum(r, 1e-12)

    lon = np.arctan2(u[:, 1], u[:, 0])
    lat = np.arcsin(np.clip(u[:, 2], -1.0, 1.0))

    # Local spherical tangent basis: e_lon = (-sin lon, cos lon, 0),
    # e_lat = (-sin lat cos lon, -sin lat sin lon, cos lat).
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    e_lon = np.stack([-sin_lon, cos_lon, np.zeros_like(lon)], axis=1)
    e_lat = np.stack([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], axis=1)
    basis_2d = np.stack([e_lon, e_lat], axis=1)  # (V, 2, 3)
    return lon, lat, basis_2d


def _save_figure(fig: Figure, out_path: str | os.PathLike | None, dpi: int = 180) -> None:
    if out_path is None:
        return
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())


def plot_eigenmode_dispersion(
    basis: EigenmodeBasis,
    dispersion: DispersionResult,
    r2_counts: np.ndarray,
    r2_values: np.ndarray,
    *,
    out_path: str | os.PathLike | None = None,
    title: str = "Geometric Eigenmodes & Spatiotemporal Dispersion",
) -> Figure:
    """Three-panel figure: (A) Eigenmode power spectrum, (B) 2D P(k, omega), (C) Mode R^2."""
    fig = Figure(figsize=(15.0, 4.6), facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(1, 3, figure=fig, wspace=0.32)

    # --- Panel A: Log-log spatial power spectrum with wavelength top axis ---
    ax_a = fig.add_subplot(gs[0, 0])
    k = dispersion.wavenumbers
    p_k = dispersion.spatial_power
    valid = (k > 1e-8) & (p_k > 0.0)
    if np.any(valid):
        kv = k[valid]
        pv = p_k[valid]
        ax_a.loglog(kv, pv, "o-", color="#1f4e79", markersize=4.5, lw=1.4, label="Modal power")
        if kv.size >= 3:
            slope, intercept = np.polyfit(np.log10(kv), np.log10(pv), 1)
            k_line = np.geomspace(kv.min(), kv.max(), 64)
            ax_a.loglog(
                k_line,
                10.0 ** (intercept + slope * np.log10(k_line)),
                "--",
                color="#d95f02",
                lw=1.5,
                label=rf"Slope $\propto k^{{{slope:.2f}}}$",
            )
        ax_a.legend(frameon=False, fontsize=8.5, loc="lower left")

        def _k_to_wl(x: np.ndarray) -> np.ndarray:
            return 2.0 * np.pi / np.maximum(x, 1e-8)

        sec = ax_a.secondary_xaxis("top", functions=(_k_to_wl, _k_to_wl))
        sec.set_xlabel(r"Spatial wavelength $\Lambda = 2\pi / k$", fontsize=9)
    ax_a.set_xlabel(r"Spatial wavenumber $k = \sqrt{\lambda_m}$", fontsize=9.5)
    ax_a.set_ylabel("Modal power", fontsize=9.5)
    ax_a.set_title("A. Geometric Eigenmode Spectrum", fontsize=10.5, fontweight="bold", pad=22)
    ax_a.grid(True, which="both", alpha=0.25, lw=0.6)

    # --- Panel B: 2D Spatiotemporal dispersion relation P(k, omega) ---
    ax_b = fig.add_subplot(gs[0, 1])
    k_mask = k > 1e-8
    w = dispersion.omega_rad_s
    w_mask = w > 1e-8
    if np.any(k_mask) and np.any(w_mask):
        k_sub = k[k_mask]
        w_sub = w[w_mask]
        p_sub = dispersion.power_kw[np.ix_(k_mask, w_mask)]
        log_p = np.log10(np.maximum(p_sub, np.max(p_sub) * 1e-6 + 1e-24))
        pcm = ax_b.pcolormesh(
            k_sub,
            w_sub,
            log_p.T,
            shading="nearest",
            cmap="inferno",
        )
        cbar = fig.colorbar(pcm, ax=ax_b, pad=0.02)
        cbar.set_label(r"$\log_{10} P(k, \omega)$", fontsize=8.5)
        c_est = dispersion.estimated_wave_speed
        if c_est > 0.0:
            k_ridge = np.linspace(k_sub.min(), k_sub.max(), 100)
            w_ridge = c_est * k_ridge
            in_view = w_ridge <= w_sub.max() * 1.05
            if np.any(in_view):
                ax_b.plot(
                    k_ridge[in_view],
                    w_ridge[in_view],
                    "--",
                    color="#00e5ff",
                    lw=1.8,
                    label=rf"$\omega = c k$ ($c \approx {c_est:.2f}$)",
                )
                ax_b.legend(frameon=True, facecolor="black", labelcolor="white", fontsize=8.5)
    ax_b.set_xlabel(r"Spatial wavenumber $k = \sqrt{\lambda_m}$", fontsize=9.5)
    ax_b.set_ylabel(r"Angular frequency $\omega$ (rad / s)", fontsize=9.5)
    ax_b.set_title(r"B. Dispersion Relation $P(k, \omega)$", fontsize=10.5, fontweight="bold")

    # --- Panel C: Mode reconstruction R^2 vs K ---
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(r2_counts, r2_values, color="#2a9d8f", lw=2.0)
    ax_c.fill_between(r2_counts, 0.0, r2_values, color="#2a9d8f", alpha=0.16)
    for target in (0.5, 0.8, 0.9):
        ax_c.axhline(target, color="gray", ls=":", lw=0.9, alpha=0.7)
        hits = np.flatnonzero(r2_values >= target)
        if hits.size > 0:
            k_hit = int(r2_counts[hits[0]])
            ax_c.plot(k_hit, r2_values[hits[0]], "o", color="#e76f51", ms=5)
            ax_c.annotate(
                f"{int(target * 100)}%: K={k_hit}",
                xy=(k_hit, r2_values[hits[0]]),
                xytext=(6, -10),
                textcoords="offset points",
                fontsize=8,
                color="#333333",
            )
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xlabel("Number of geometric eigenmodes $K$", fontsize=9.5)
    ax_c.set_ylabel(r"Cumulative variance explained ($R^2$)", fontsize=9.5)
    ax_c.set_title("C. Eigenmode Reconstruction $R^2$", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, alpha=0.25, lw=0.6)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    _save_figure(fig, out_path)
    return fig


def plot_wave_helmholtz_summary(
    vertices: np.ndarray,
    faces: np.ndarray,
    hhd: HelmholtzResult,
    phase: np.ndarray,
    tr: float,
    *,
    eigenmode1: np.ndarray | None = None,
    snapshot_index: int | None = None,
    out_path: str | os.PathLike | None = None,
    title: str = "Phase Flow, Helmholtz-Hodge Decomposition & Wave Order",
) -> Figure:
    """Three-panel figure: (A) Phase + velocity quiver + vortices, (B) HHD energy, (C) R(t) & kymograph."""
    fig = Figure(figsize=(15.5, 5.0), facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.25], wspace=0.30, hspace=0.35)

    n_time = phase.shape[1]
    t_axis = np.arange(n_time, dtype=np.float64) * float(tr)
    if snapshot_index is None:
        if hhd.vortex_counts is not None and np.any(hhd.vortex_counts > 0):
            t_snap = int(np.argmax(hhd.vortex_counts))
        else:
            t_snap = n_time // 2
    else:
        t_snap = int(np.clip(snapshot_index, 0, n_time - 1))

    # --- Panel A: 2D projected phase + tangent velocity quiver + spiral vortices ---
    ax_a = fig.add_subplot(gs[:, 0])
    lon, lat, _ = _project_surface_2d(vertices)
    sc = ax_a.scatter(
        np.degrees(lon),
        np.degrees(lat),
        c=phase[:, t_snap],
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
        s=14,
        edgecolors="none",
        alpha=0.92,
    )
    cbar = fig.colorbar(sc, ax=ax_a, pad=0.02, shrink=0.85)
    cbar.set_label("Hilbert phase (rad)", fontsize=8.5)

    # Project face velocity vectors into (lon, lat) tangent basis, subsampled for clarity.
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    centroids = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    f_lon, f_lat, f_basis = _project_surface_2d(centroids)
    v_snap = hhd.velocity[:, :, t_snap] if hhd.velocity.ndim == 3 else hhd.velocity
    u_2d = np.einsum("fd,fd->f", v_snap, f_basis[:, 0, :])
    v_2d = np.einsum("fd,fd->f", v_snap, f_basis[:, 1, :])
    stride = max(1, len(centroids) // 250)
    speed = np.hypot(u_2d[::stride], v_2d[::stride])
    med_spd = float(np.median(speed[speed > 0])) if np.any(speed > 0) else 1.0
    ax_a.quiver(
        np.degrees(f_lon[::stride]),
        np.degrees(f_lat[::stride]),
        u_2d[::stride] / max(med_spd, 1e-8),
        v_2d[::stride] / max(med_spd, 1e-8),
        color="white",
        alpha=0.85,
        scale=28.0,
        width=0.0035,
        headwidth=3.5,
    )

    if hhd.vortices:
        snap_vortices = [ev for ev in hhd.vortices if ev.time_index == t_snap]
        if snap_vortices:
            pos = np.array([ev.position for ev in snap_vortices])
            v_lon, v_lat, _ = _project_surface_2d(pos)
            chir = np.array([ev.chirality for ev in snap_vortices])
            ccw = chir > 0
            if np.any(ccw):
                ax_a.scatter(
                    np.degrees(v_lon[ccw]),
                    np.degrees(v_lat[ccw]),
                    marker="^",
                    s=70,
                    facecolor="#00f5d4",
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=5,
                    label="Vortex (+1 CCW)",
                )
            if np.any(~ccw):
                ax_a.scatter(
                    np.degrees(v_lon[~ccw]),
                    np.degrees(v_lat[~ccw]),
                    marker="v",
                    s=70,
                    facecolor="#fee440",
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=5,
                    label="Vortex (-1 CW)",
                )
            ax_a.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    ax_a.set_xlim(-185, 185)
    ax_a.set_ylim(-95, 95)
    ax_a.set_xlabel("Azimuth (deg)", fontsize=9)
    ax_a.set_ylabel("Elevation (deg)", fontsize=9)
    ax_a.set_title(
        f"A. Phase & Flow Snapshot (t = {t_axis[t_snap]:.2f} s)",
        fontsize=10.5,
        fontweight="bold",
    )

    # --- Panel B: Helmholtz-Hodge Energy Partition Over Time ---
    ax_b = fig.add_subplot(gs[:, 1])
    e_tot = np.maximum(hhd.energy_total, 1e-24)
    f_cf = np.clip(hhd.energy_curl_free / e_tot, 0.0, 1.0)
    f_df = np.clip(hhd.energy_div_free / e_tot, 0.0, 1.0)
    f_h = np.clip(1.0 - f_cf - f_df, 0.0, 1.0)
    ax_b.stackplot(
        t_axis,
        f_cf,
        f_df,
        f_h,
        labels=["Curl-free (sources/sinks)", "Div-free (spirals/vortices)", "Harmonic"],
        colors=["#2b9348", "#f77f00", "#8d99ae"],
        alpha=0.82,
    )
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_xlabel("Time (s)", fontsize=9.5)
    ax_b.set_ylabel("Fraction of flow energy", fontsize=9.5)
    ax_b.set_title("B. Helmholtz-Hodge Energy Partition", fontsize=10.5, fontweight="bold")
    ax_b.legend(loc="upper left", fontsize=8, framealpha=0.88)

    if hhd.vortex_counts is not None:
        ax_b2 = ax_b.twinx()
        ax_b2.plot(
            t_axis,
            hhd.vortex_counts,
            color="#1d3557",
            lw=1.3,
            alpha=0.9,
            label="# vortices",
        )
        ax_b2.set_ylabel("Detected vortices", fontsize=8.5, color="#1d3557")
        ax_b2.tick_params(axis="y", labelcolor="#1d3557")

    # --- Panel C (top): Kuramoto synchrony R(t) & PGD(t) ---
    ax_c1 = fig.add_subplot(gs[0, 2])
    if hhd.kuramoto_r is not None:
        ax_c1.plot(t_axis, hhd.kuramoto_r, color="#3a86ff", lw=1.6, label="Kuramoto $R(t)$")
    if hhd.pgd is not None:
        ax_c1.plot(t_axis, hhd.pgd, color="#ff006e", lw=1.4, ls="--", label="Wave PGD$(t)$")
    ax_c1.set_ylim(0.0, 1.05)
    ax_c1.set_ylabel("Index", fontsize=9)
    ax_c1.set_title("C. Synchrony & Traveling-Wave Kymograph", fontsize=10.5, fontweight="bold")
    ax_c1.legend(loc="upper right", fontsize=8, frameon=False)
    ax_c1.grid(True, alpha=0.25, lw=0.6)

    # --- Panel C (bottom): Traveling-wave kymograph ---
    ax_c2 = fig.add_subplot(gs[1, 2], sharex=ax_c1)
    coord = eigenmode1 if eigenmode1 is not None else lat
    order = np.argsort(coord)
    kymo = phase[order, :]
    # Subsample rows if huge mesh so rendering stays crisp and fast.
    if kymo.shape[0] > 400:
        idx = np.linspace(0, kymo.shape[0] - 1, 400, dtype=np.int64)
        kymo = kymo[idx]
    ax_c2.imshow(
        kymo,
        aspect="auto",
        origin="lower",
        extent=(float(t_axis[0]), float(t_axis[-1]), 0.0, 1.0),
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax_c2.set_xlabel("Time (s)", fontsize=9.5)
    ax_c2.set_ylabel("Cortical axis (sorted)", fontsize=9)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    _save_figure(fig, out_path)
    return fig


def plot_neural_field_fit(
    vertices: np.ndarray,
    observed: np.ndarray,
    nf_result: NeuralFieldResult,
    tr: float,
    *,
    out_path: str | os.PathLike | None = None,
    title: str = "Differentiable Neural Field PDE Inversion",
) -> Figure:
    """Three-panel figure: (A) c(x) & gamma(x) maps/histograms, (B) Traces, (C) Loss & residual."""
    fig = Figure(figsize=(15.5, 5.2), facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1.0], wspace=0.32, hspace=0.40)

    n_time = observed.shape[1]
    t_axis = np.arange(n_time, dtype=np.float64) * float(tr)

    # --- Panel A (top): Spatial map of local wave speed c(x) ---
    ax_a1 = fig.add_subplot(gs[0, 0])
    lon, lat, _ = _project_surface_2d(vertices)
    c_vals = nf_result.wave_speed
    vmin, vmax = np.percentile(c_vals, [2, 98])
    if vmax <= vmin + 1e-8:
        vmin, vmax = float(c_vals.min()) - 0.1, float(c_vals.max()) + 0.1
    sc = ax_a1.scatter(
        np.degrees(lon),
        np.degrees(lat),
        c=c_vals,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        s=12,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax_a1, pad=0.02)
    cbar.set_label("Wave speed $c(x)$", fontsize=8.5)
    ax_a1.set_xlabel("Azimuth (deg)", fontsize=8.5)
    ax_a1.set_ylabel("Elevation (deg)", fontsize=8.5)
    ax_a1.set_title(
        f"A. Local Wave Speed $c(x)$ (Global $R^2$={nf_result.r2:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )

    # --- Panel A (bottom): Distributions of c(x) and gamma(x) ---
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_a2.hist(
        c_vals, bins=24, color="#219ebc", alpha=0.72, label=f"$c(x)$ med={np.median(c_vals):.2f}"
    )
    ax_a2.set_xlabel("Parameter value", fontsize=9)
    ax_a2.set_ylabel("Vertices ($c$)", fontsize=8.5, color="#219ebc")
    ax_a2_r = ax_a2.twinx()
    g_vals = nf_result.damping
    ax_a2_r.hist(
        g_vals,
        bins=24,
        color="#fb8500",
        alpha=0.50,
        label=rf"$\gamma(x)$ med={np.median(g_vals):.3f}",
    )
    ax_a2_r.set_ylabel(r"Vertices ($\gamma$)", fontsize=8.5, color="#fb8500")
    h1, l1 = ax_a2.get_legend_handles_labels()
    h2, l2 = ax_a2_r.get_legend_handles_labels()
    ax_a2.legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="upper right")

    # --- Panel B: Observed vs PDE-predicted timeseries at 3 exemplar vertices ---
    ax_b = fig.add_subplot(gs[:, 1])
    r2_v = nf_result.vertex_r2
    order_r2 = np.argsort(r2_v)
    pick = [
        int(order_r2[-1]),
        int(order_r2[len(order_r2) // 2]),
        int(np.argmax(np.std(observed, axis=1))),
    ]
    # Deduplicate while preserving 3 distinct vertices if possible.
    seen: list[int] = []
    for idx in pick:
        if idx not in seen:
            seen.append(idx)
    for fallback in range(observed.shape[0]):
        if len(seen) >= 3:
            break
        if fallback not in seen:
            seen.append(fallback)

    offset_step = max(float(np.std(observed)) * 3.5, 1e-3)
    for rank, v_idx in enumerate(seen):
        y_off = (len(seen) - 1 - rank) * offset_step
        ax_b.plot(
            t_axis,
            observed[v_idx] + y_off,
            color="#222222",
            lw=1.4,
            label="Observed" if rank == 0 else None,
        )
        ax_b.plot(
            t_axis,
            nf_result.predicted[v_idx] + y_off,
            color="#e63946",
            lw=1.3,
            ls="--",
            label="PDE rollout" if rank == 0 else None,
        )
        ax_b.text(
            t_axis[0],
            y_off + 0.35 * offset_step,
            f"v{v_idx} ($R^2$={r2_v[v_idx]:.2f}, $c$={c_vals[v_idx]:.2f})",
            fontsize=8,
            color="#444444",
        )
    ax_b.set_xlabel("Time (s)", fontsize=9.5)
    ax_b.set_ylabel("Signal (offset per vertex)", fontsize=9.5)
    ax_b.set_title("B. Observed vs PDE Rollout", fontsize=10.5, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=8.5, frameon=False)
    ax_b.grid(True, alpha=0.25, lw=0.6)

    # --- Panel C (top): Optimization loss curve ---
    ax_c1 = fig.add_subplot(gs[0, 2])
    iters = np.arange(1, len(nf_result.loss_history) + 1)
    ax_c1.semilogy(iters, np.maximum(nf_result.loss_history, 1e-12), color="#6a4c93", lw=1.8)
    ax_c1.set_xlabel("Optimization iteration", fontsize=9)
    ax_c1.set_ylabel("Loss (log)", fontsize=9)
    ax_c1.set_title("C. Optimization Loss & Residual Spectrum", fontsize=10.5, fontweight="bold")
    ax_c1.grid(True, which="both", alpha=0.25, lw=0.6)

    # --- Panel C (bottom): Observed vs residual temporal power spectrum ---
    ax_c2 = fig.add_subplot(gs[1, 2])
    obs_c = observed[:, 2:] - np.mean(observed[:, 2:], axis=1, keepdims=True)
    res_c = observed[:, 2:] - nf_result.predicted[:, 2:]
    res_c = res_c - np.mean(res_c, axis=1, keepdims=True)
    freqs = np.fft.rfftfreq(obs_c.shape[1], d=float(tr))
    p_obs = np.mean(np.abs(np.fft.rfft(obs_c, axis=1)) ** 2, axis=0)
    p_res = np.mean(np.abs(np.fft.rfft(res_c, axis=1)) ** 2, axis=0)
    f_pos = freqs > 0
    if np.any(f_pos):
        ax_c2.semilogy(
            freqs[f_pos], np.maximum(p_obs[f_pos], 1e-18), color="#222222", lw=1.5, label="Observed"
        )
        ax_c2.semilogy(
            freqs[f_pos],
            np.maximum(p_res[f_pos], 1e-18),
            color="#e63946",
            lw=1.4,
            ls="--",
            label="PDE residual",
        )
        ax_c2.legend(fontsize=8, frameon=False, loc="upper right")
    ax_c2.set_xlabel("Frequency (Hz)", fontsize=9)
    ax_c2.set_ylabel("Mean PSD", fontsize=9)
    ax_c2.grid(True, which="both", alpha=0.25, lw=0.6)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    _save_figure(fig, out_path)
    return fig
