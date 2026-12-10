#!/usr/bin/env python3
"""ffs_waves -- Cortical wave mechanics: geometric eigenmodes, Helmholtz-Hodge flow & neural field PDE."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

_EPILOG = """\
examples:
  # Self-contained synthetic traveling wave demo on a unit icosphere
  ffs_waves -demo -prefix demo_waves -device cpu

  # Analyze a real cortical surface timeseries (GIfTI mesh + functional series)
  ffs_waves -surf lh.midthickness.surf.gii -input lh.rest.func.gii -tr 0.8 \\
      -n_modes 60 -prefix sub01_lh_waves

outputs:
  {prefix}_eigenmodes.npz      eigenvalues, eigenvectors, wavenumbers, dispersion P(k, omega), R^2
  {prefix}_helmholtz.npz       potentials (phi, psi), energies, Kuramoto R(t), PGD(t), vortices
  {prefix}_neural_field.npz    local wave speed c(x), damping gamma(x), omega0(x), R^2, loss curve
  {prefix}_wave_params.shape.gii  per-vertex maps [wave_speed, damping, omega0, r2]
  {prefix}_dispersion.png      geometric eigenmode spectrum, 2D dispersion & R^2 curve
  {prefix}_helmholtz.png       phase/flow snapshot with vortices, HHD energy & kymograph
  {prefix}_neural_field.png    local c(x)/gamma(x) maps, PDE rollout traces & loss/residual PSD
"""


def create_parser() -> FfsArgumentParser:
    from fastfuncstuff.cli_utils import add_device_arg

    parser = FfsArgumentParser(
        description="ffs_waves - cortical geometric eigenmodes, Helmholtz-Hodge wave flow & neural field PDE inversion",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )
    req = parser.add_argument_group("input & output")
    req.add_argument("-prefix", required=True, help="Output file prefix")
    req.add_argument("-surf", default=None, help="Surface mesh (.surf.gii or FreeSurfer surface)")
    req.add_argument(
        "-input",
        default=None,
        help="4D surface timeseries (.func.gii or .npy of shape (V, T))",
    )
    req.add_argument(
        "-demo",
        action="store_true",
        help="Run a synthetic damped traveling-wave demo on an icosphere",
    )
    req.add_argument(
        "-demo_level",
        type=int,
        default=3,
        help="Icosphere subdivision level for -demo (3 = 642 vertices)",
    )
    req.add_argument(
        "-tr",
        type=float,
        default=None,
        help="Repetition time in seconds (default 0.08 in demo, 1.0 otherwise)",
    )

    ana = parser.add_argument_group("wave analysis")
    ana.add_argument("-n_modes", type=int, default=40, help="Number of geometric eigenmodes")
    ana.add_argument(
        "-n_iters", type=int, default=150, help="Neural field PDE optimization iterations"
    )
    ana.add_argument("-lr", type=float, default=0.05, help="Neural field Adam learning rate")
    ana.add_argument("-rollout_steps", type=int, default=8, help="Multi-step PDE rollout horizon")
    ana.add_argument(
        "-smooth_reg",
        type=float,
        default=1e-2,
        help="Dirichlet spatial smoothness regularization on PDE parameters",
    )
    ana.add_argument(
        "-skip_pde", action="store_true", help="Skip differentiable neural field PDE inversion"
    )
    ana.add_argument("-no_plots", action="store_true", help="Do not render PNG diagnostic figures")

    add_device_arg(parser)
    return parser


def _load_surface_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    if path.endswith(".gii"):
        from fastfuncstuff.io.gifti import load_gifti_surface

        verts, faces, _ = load_gifti_surface(path)
        return verts, faces
    import nibabel as nib

    verts, faces = nib.freesurfer.read_geometry(path)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _load_timeseries(path: str) -> tuple[np.ndarray, float | None]:
    if path.endswith(".npy"):
        arr = np.load(path)
        return np.asarray(arr, dtype=np.float32), None
    from fastfuncstuff.io.gifti import load_gifti_data

    data, meta = load_gifti_data(path)
    tr_val = float(meta["TR_seconds"]) if "TR_seconds" in meta else None
    return np.asarray(data, dtype=np.float32), tr_val


def _make_demo_wave(level: int, dt: float, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic damped traveling wave on a unit icosphere with spatially varying speed."""
    from fastfuncstuff.surface.icosphere import icosphere
    from fastfuncstuff.waves.eigenmodes import build_cotangent_laplacian
    from fastfuncstuff.waves.neural_field import simulate_neural_field

    ico = icosphere(level)
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces)

    # Localized Gaussian wave packet near the south pole with initial upward velocity
    # so it propagates toward the north pole as a traveling wavefront.
    z = verts[:, 2]
    x = verts[:, 0]
    u0 = np.exp(-((z + 0.6) ** 2) / 0.12) * np.cos(2.5 * x)
    v0 = 2.0 * np.exp(-((z + 0.45) ** 2) / 0.14)
    c_true = 1.2 + 0.25 * z
    gamma_true = 0.08 + 0.02 * (1.0 - z**2)

    ts = simulate_neural_field(
        verts,
        faces,
        u0=u0,
        v0=v0,
        dt=dt,
        n_steps=80,
        wave_speed=c_true,
        damping=gamma_true,
        omega0=0.2,
        laplacian=lap,
        device=device,
    )
    return verts, faces, ts


def main(argv: list[str] | None = None) -> int:
    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.gifti import save_gifti_data
    from fastfuncstuff.waves.eigenmodes import (
        build_cotangent_laplacian,
        compute_dispersion_relation,
        compute_geometric_eigenmodes,
        compute_mode_r2_curve,
    )
    from fastfuncstuff.waves.helmholtz import analyze_wave_flow
    from fastfuncstuff.waves.neural_field import fit_neural_field
    from fastfuncstuff.waves.plots import (
        plot_eigenmode_dispersion,
        plot_neural_field_fit,
        plot_wave_helmholtz_summary,
    )

    parser = create_parser()
    args = parser.parse_args(argv)

    if not args.demo and (args.surf is None or args.input is None):
        parser.error("provide both -surf and -input, or pass -demo")

    device = setup_device(args.device)
    t0 = time.perf_counter()

    if args.demo:
        tr = 0.08 if args.tr is None else float(args.tr)
        verts, faces, ts = _make_demo_wave(args.demo_level, tr, device)
    else:
        verts, faces = _load_surface_mesh(args.surf)
        ts, meta_tr = _load_timeseries(args.input)
        tr = float(args.tr) if args.tr is not None else (meta_tr if meta_tr is not None else 1.0)

    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stem = str(prefix)

    lap = build_cotangent_laplacian(verts, faces)
    basis = compute_geometric_eigenmodes(
        verts, faces, n_modes=args.n_modes, laplacian=lap, device=device
    )
    dispersion = compute_dispersion_relation(ts, basis, tr=tr, device=device)
    r2_counts, r2_values = compute_mode_r2_curve(ts, basis, device=device)

    np.savez_compressed(
        f"{stem}_eigenmodes.npz",
        eigenvalues=basis.eigenvalues,
        eigenvectors=basis.eigenvectors,
        wavenumbers=basis.wavenumbers,
        wavelengths=basis.wavelengths,
        freqs_hz=dispersion.freqs_hz,
        omega_rad_s=dispersion.omega_rad_s,
        power_kw=dispersion.power_kw,
        spatial_power=dispersion.spatial_power,
        estimated_wave_speed=dispersion.estimated_wave_speed,
        r2_counts=r2_counts,
        r2_values=r2_values,
    )

    hhd, phase, amplitude = analyze_wave_flow(ts, verts, faces, tr=tr, laplacian=lap, device=device)
    np.savez_compressed(
        f"{stem}_helmholtz.npz",
        scalar_potential=hhd.scalar_potential,
        vector_potential=hhd.vector_potential,
        divergence=hhd.divergence,
        curl=hhd.curl,
        energy_total=hhd.energy_total,
        energy_curl_free=hhd.energy_curl_free,
        energy_div_free=hhd.energy_div_free,
        energy_harmonic=hhd.energy_harmonic,
        kuramoto_r=hhd.kuramoto_r,
        pgd=hhd.pgd,
        vortex_counts=hhd.vortex_counts,
        phase=phase,
        amplitude=amplitude,
    )

    nf_result = None
    if not args.skip_pde:
        nf_result = fit_neural_field(
            ts,
            verts,
            faces,
            dt=tr,
            laplacian=lap,
            n_iters=args.n_iters,
            lr=args.lr,
            rollout_steps=args.rollout_steps,
            smooth_reg=args.smooth_reg,
            device=device,
        )
        np.savez_compressed(
            f"{stem}_neural_field.npz",
            wave_speed=nf_result.wave_speed,
            damping=nf_result.damping,
            omega0=nf_result.omega0,
            vertex_r2=nf_result.vertex_r2,
            r2=nf_result.r2,
            loss_history=nf_result.loss_history,
        )
        param_maps = np.column_stack(
            [nf_result.wave_speed, nf_result.damping, nf_result.omega0, nf_result.vertex_r2]
        ).astype(np.float32)
        save_gifti_data(
            f"{stem}_wave_params.shape.gii",
            param_maps,
            time_series=False,
            names=["wave_speed", "damping", "omega0", "r2"],
        )

    if not args.no_plots:
        plot_eigenmode_dispersion(
            basis,
            dispersion,
            r2_counts,
            r2_values,
            out_path=f"{stem}_dispersion.png",
        )
        e1 = basis.eigenvectors[:, 1] if basis.eigenvectors.shape[1] > 1 else None
        plot_wave_helmholtz_summary(
            verts,
            faces,
            hhd,
            phase,
            tr=tr,
            eigenmode1=e1,
            out_path=f"{stem}_helmholtz.png",
        )
        if nf_result is not None:
            plot_neural_field_fit(
                verts,
                ts,
                nf_result,
                tr=tr,
                out_path=f"{stem}_neural_field.png",
            )

    elapsed = time.perf_counter() - t0
    msg = (
        f"ffs_waves: {verts.shape[0]} vertices, {ts.shape[1]} frames, "
        f"est. wave speed c={dispersion.estimated_wave_speed:.3f}, "
        f"mean R(t)={float(np.mean(hhd.kuramoto_r)):.3f}"
    )
    if nf_result is not None:
        msg += (
            f", PDE R^2={nf_result.r2:.3f}, "
            f"median c(x)={float(np.median(nf_result.wave_speed)):.3f}, "
            f"median gamma(x)={float(np.median(nf_result.damping)):.3f}"
        )
    print(f"{msg} ({elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
