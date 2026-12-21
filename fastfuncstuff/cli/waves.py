#!/usr/bin/env python3
"""ffs_z_waves -- Cortical wave mechanics: geometric eigenmodes, Helmholtz-Hodge flow & neural field PDE."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

_EPILOG = """\
examples:
  # Self-contained synthetic traveling wave demo on a unit icosphere
  ffs_z_waves -demo -prefix demo_waves -device cpu

  # One-command 4D BOLD NIfTI + FreeSurfer subject (auto-TR, ribbon projection, bandpass)
  ffs_z_waves -input rest_bold.nii.gz -fs_subj freesurfer/sub-01 -hemi both \\
      -depth_range 0.2 0.8 -detrend 2 -fmin 0.01 -fmax 0.1 -prefix sub01_waves

  # Analyze an existing cortical surface timeseries (GIfTI mesh + functional series)
  ffs_z_waves -surf lh.midthickness.surf.gii -input lh.rest.func.gii -tr 0.8 \\
      -n_modes 60 -prefix sub01_lh_waves

outputs:
  {prefix}_eigenmodes.npz      eigenvalues, eigenvectors, wavenumbers, dispersion P(k, omega), R^2
  {prefix}_helmholtz.npz       potentials (phi, psi), energies, Kuramoto R(t), PGD(t), vortices
  {prefix}_neural_field.npz    local wave speed c(x), damping gamma(x), omega0(x), R^2, loss curve
  {prefix}_wave_params.shape.gii  per-vertex maps [wave_speed, damping, omega0, r2]
  {prefix}_dispersion.png      geometric eigenmode spectrum, 2D dispersion & R^2 curve
  {prefix}_helmholtz.png       phase/flow snapshot with vortices, HHD energy & kymograph
  {prefix}_neural_field.png    local c(x)/gamma(x) maps, PDE rollout traces & loss/residual PSD

references:
  Geometric eigenmodes and neural field theory
    Pang JC et al. (2023). Geometric constraints on human brain function.
      Nature 618:566. doi:10.1038/s41586-023-06098-1
    Robinson PA et al. (2016). Eigenmodes of brain activity: neural field
      theory predictions and comparison with experiment. NeuroImage 142:79.
      doi:10.1016/j.neuroimage.2016.04.050
    Reuter M, Wolter FE, Peinecke N (2006). Laplace-Beltrami spectra as
      'Shape-DNA' of surfaces and solids. CAD 38:342. doi:10.1016/j.cad.2005.10.011
  Waves, spirals and phase-flow analysis
    Xu Y et al. (2023). Interacting spiral wave patterns underlie complex brain
      dynamics and are related to cognitive processing. Nat Hum Behav 7:1196.
      doi:10.1038/s41562-023-01626-5
    Raut RV et al. (2021). Global waves synchronize the brain's functional
      systems with fluctuating arousal. Sci Adv 7:eabf2709. doi:10.1126/sciadv.abf2709
    Muller L et al. (2018). Cortical travelling waves: mechanisms and
      computational principles. Nat Rev Neurosci 19:255. doi:10.1038/nrn.2018.20
    Townsend RG, Gong P (2018). Detection and analysis of spatiotemporal
      patterns in brain activity. PLoS Comput Biol 14:e1006643.
      doi:10.1371/journal.pcbi.1006643
  Discrete geometry and signal processing
    Meyer M et al. (2003). Discrete differential-geometry operators for
      triangulated 2-manifolds (cotangent Laplacian). doi:10.1007/978-3-662-05105-4_2
    Polthier K, Preuss E (2003). Identifying vector field singularities using a
      discrete Hodge decomposition. doi:10.1007/978-3-662-05105-4_6
    Marple SL (1999). Computing the discrete-time 'analytic' signal via FFT.
      IEEE TSP 47:2600. doi:10.1109/78.782222
"""


def create_parser() -> FfsArgumentParser:
    from fastfuncstuff.cli_utils import add_device_arg
    from fastfuncstuff.surface.ribbon_args import add_ribbon_args

    parser = FfsArgumentParser(
        prog="ffs_z_waves",
        description="EXPERIMENTAL: synthetic-data tests only, not yet validated on real data.\nffs_z_waves - cortical geometric eigenmodes, Helmholtz-Hodge wave flow & neural field PDE inversion",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )
    req = parser.add_argument_group("input & output")
    req.add_argument("-prefix", required=True, help="Output file prefix")
    req.add_argument("-surf", default=None, help="Surface mesh (.surf.gii or FreeSurfer surface)")
    req.add_argument(
        "-input",
        default=None,
        help="4D BOLD NIfTI (with -fs_subj / -white_mesh) or surface timeseries (.func.gii / .npy)",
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
        help="Repetition time in seconds (auto-read from NIfTI/GIfTI header if omitted; 0.08 in demo, 1.0 fallback)",
    )

    ribbon = parser.add_argument_group("cortical ribbon (4D NIfTI projection)")
    add_ribbon_args(ribbon, hemi=True)
    ribbon.add_argument(
        "-depth_frac",
        type=float,
        default=0.5,
        help="Cortical depth fraction (0=white, 1=pial) when -depth_range is not set",
    )
    ribbon.add_argument(
        "-depth_range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="Average BOLD across a cortical depth band (e.g. 0.2 0.8)",
    )
    ribbon.add_argument(
        "-depth_samples",
        type=int,
        default=3,
        help="Number of equivolume surfaces sampled across -depth_range",
    )
    ribbon.add_argument(
        "-depth_interp",
        default="linear",
        choices=("linear", "cubic", "nearest"),
        help="Volume interpolation mode for ribbon projection",
    )

    prep = parser.add_argument_group("temporal preprocessing")
    prep.add_argument(
        "-detrend",
        type=int,
        default=2,
        help="Legendre polynomial detrending order (0 to disable)",
    )
    prep.add_argument(
        "-fmin",
        type=float,
        default=None,
        help="Bandpass high-pass cutoff in Hz (e.g. 0.01)",
    )
    prep.add_argument(
        "-fmax",
        type=float,
        default=None,
        help="Bandpass low-pass cutoff in Hz (e.g. 0.1)",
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


def _run_wave_pipeline(
    verts: np.ndarray,
    faces: np.ndarray,
    ts: np.ndarray,
    tr: float,
    stem: str,
    args,
    device,
    *,
    label: str | None = None,
) -> None:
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

    t0 = time.perf_counter()
    lap = build_cotangent_laplacian(verts, faces)
    basis = compute_geometric_eigenmodes(
        verts, faces, n_modes=args.n_modes, laplacian=lap, device=device
    )
    dispersion = compute_dispersion_relation(ts, basis, tr=tr, device=device)
    r2_counts, r2_values = compute_mode_r2_curve(ts, basis, device=device)

    np.savez_compressed(
        f"{stem}_eigenmodes.npz",
        tr=np.float64(tr),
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
            meta={"TR_seconds": f"{tr:g}"},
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
    tag = f" [{label}]" if label else ""
    msg = (
        f"ffs_z_waves{tag}: {verts.shape[0]} vertices, {ts.shape[1]} frames (TR={tr:g}s), "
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


def main(argv: list[str] | None = None) -> int:
    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.waves.preprocess import (
        extract_nifti_tr,
        preprocess_surface_timeseries,
        project_volume_to_ribbon,
    )

    parser = create_parser()
    args = parser.parse_args(argv)

    ribbon_mode = bool(args.fs_subj or args.white_mesh or args.pial_mesh)
    if not args.demo:
        if ribbon_mode:
            if args.input is None:
                parser.error("provide -input (4D BOLD NIfTI) with -fs_subj / -white_mesh")
        elif args.surf is None or args.input is None:
            parser.error("provide -surf and -input, -input with -fs_subj/-white_mesh, or -demo")

    device = setup_device(args.device)
    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stem = str(prefix)

    if args.demo:
        tr = 0.08 if args.tr is None else float(args.tr)
        verts, faces, ts = _make_demo_wave(args.demo_level, tr, device)
        _run_wave_pipeline(verts, faces, ts, tr, stem, args, device)
        return 0

    if ribbon_mode:
        from fastfuncstuff.io.afni import load_nifti
        from fastfuncstuff.surface.volume_depth import resolve_ribbon_surfaces

        try:
            ribbons = resolve_ribbon_surfaces(
                fs_subj=args.fs_subj,
                white=args.white,
                pial=args.pial,
                white_mesh=args.white_mesh,
                pial_mesh=args.pial_mesh,
                cortex_label=args.cortex_label,
                hemi=args.hemi,
                log=print,
            )
        except ValueError as err:
            parser.error(str(err))

        img = load_nifti(args.input)
        vol = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        if vol.ndim != 4:
            parser.error(f"-input must be a 4D NIfTI volume, got shape {vol.shape}")
        affine = np.asarray(img.affine, dtype=np.float64)
        header_tr = extract_nifti_tr(img)
        tr = (
            float(args.tr) if args.tr is not None else (header_tr if header_tr is not None else 1.0)
        )
        depth_range = (
            (float(args.depth_range[0]), float(args.depth_range[1]))
            if args.depth_range is not None
            else None
        )

        for ribbon in ribbons:
            hemi_stem = f"{stem}_{ribbon.name}" if len(ribbons) > 1 else stem
            verts, faces, ts, cortex_mask = project_volume_to_ribbon(
                vol,
                affine,
                ribbon,
                depth_frac=args.depth_frac,
                depth_range=depth_range,
                n_depth_samples=args.depth_samples,
                equivolume=True,
                interp=args.depth_interp,
            )
            ts = preprocess_surface_timeseries(
                ts,
                tr,
                detrend_order=args.detrend,
                fmin=args.fmin,
                fmax=args.fmax,
                cortex_mask=cortex_mask,
                device=device,
            )
            _run_wave_pipeline(verts, faces, ts, tr, hemi_stem, args, device, label=ribbon.name)
        return 0

    verts, faces = _load_surface_mesh(args.surf)
    ts, meta_tr = _load_timeseries(args.input)
    tr = float(args.tr) if args.tr is not None else (meta_tr if meta_tr is not None else 1.0)
    if args.detrend > 0 or args.fmin is not None or args.fmax is not None:
        ts = preprocess_surface_timeseries(
            ts,
            tr,
            detrend_order=args.detrend,
            fmin=args.fmin,
            fmax=args.fmax,
            device=device,
        )
    _run_wave_pipeline(verts, faces, ts, tr, stem, args, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
