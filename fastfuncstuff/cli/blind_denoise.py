#!/usr/bin/env python3
"""CLI for subject-specific self-supervised blind 4D fMRI denoising (``ffs_z_blind_denoise``)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import (
    add_device_arg,
    add_verbose_arg,
    parse_prefix,
    print_cli_header,
    setup_device,
)
from fastfuncstuff.denoise.blind import (
    BlindDenoiseConfig,
    extract_tr_from_header,
    make_synthetic_fmri_4d,
    project_volume_to_ribbon,
    resolve_auto_mode,
    run_blind_denoise,
)
from fastfuncstuff.denoise.blind_plots import plot_blind_denoise_summary, plot_loro_comparison
from fastfuncstuff.processing.io import load_image, save_image
from fastfuncstuff.surface.ribbon_args import add_ribbon_args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = FfsArgumentParser(
        prog="ffs_z_blind_denoise",
        description=(
            "EXPERIMENTAL: synthetic-data tests only, not yet validated on real data.\n\n"
            "Subject-specific self-supervised blind 4D fMRI denoising.\n"
            "Trains directly on the subject's own data with zero external pretraining:\n"
            "  - j_invariant : single-echo autocorrelation-aware blind-spot denoising\n"
            "  - cross_run   : multi-run Noise2Noise with held-out run validation\n"
            "  - cross_echo  : multi-echo Noise2Noise across thermally independent echoes"
        ),
        formatter_class=FfsHelpFormatter,
        epilog="""
Examples:
  # Single-echo, single-run resting-state or task scan (autocorrelation-aware J-invariant)
  ffs_z_blind_denoise -input run1.nii.gz -mode j_invariant -out run1_blind -fig_dir qc_blind

  # Multi-run task/naturalistic fMRI with held-out validation run
  ffs_z_blind_denoise -input run1.nii.gz run2.nii.gz run3.nii.gz \\
                    -mode cross_run -val_run 2 -out blind_runs -fig_dir qc_blind

  # Multi-echo Noise2Noise (optional bonus mode)
  ffs_z_blind_denoise -input echo1.nii.gz echo2.nii.gz echo3.nii.gz \\
                    -mode cross_echo -out blind_me

  # Fast synthetic benchmark demo (no input files required)
  ffs_z_blind_denoise -demo -fig_dir demo_blind_qc

references:
  Self-supervised denoising
    Lehtinen J et al. (2018). Noise2Noise: learning image restoration without
      clean data. ICML. arXiv:1803.04189
    Batson J, Royer L (2019). Noise2Self: blind denoising by self-supervision
      (J-invariance). ICML. arXiv:1901.11365
    Krull A, Buchholz TO, Jug F (2019). Noise2Void: learning denoising from
      single noisy images. CVPR. doi:10.1109/CVPR.2019.00223
  Inspirations (neuroimaging and time series)
    Fadnavis S, Batson J, Garyfallidis E (2020). Patch2Self: denoising
      diffusion MRI with self-supervised learning. NeurIPS. arXiv:2011.01355
    Lecoq J et al. (2021). Removing independent noise in systems neuroscience
      data using DeepInterpolation. Nat Methods 18:1401.
      doi:10.1038/s41592-021-01285-2
    Li X et al. (2021). Reinforcing neuron extraction and spike inference in
      calcium imaging using deep self-supervised denoising (DeepCAD).
      Nat Methods 18:1395. doi:10.1038/s41592-021-01225-0
  Peer to compare against (thermal noise; run before motion correction)
    Moeller S et al. (2021). NORDIC PCA with complex-valued parameter-free
      locally low-rank processing. NeuroImage 226:117539.
      doi:10.1016/j.neuroimage.2020.117539
    Vizioli L et al. (2021). Lowering the thermal noise barrier in functional
      brain mapping with MRI (NORDIC fMRI). Nat Commun 12:5181.
      doi:10.1038/s41467-021-25431-8
  Complementary, not a competitor (structured noise; stack after)
    Kay KN et al. (2013). GLMdenoise: a fast, automated technique for
      denoising task-based fMRI data. Front Neurosci 7:247.
      doi:10.3389/fnins.2013.00247
""",
    )

    io_group = parser.add_argument_group("Input / Output")
    io_group.add_argument(
        "-input",
        nargs="+",
        default=None,
        help="One or more 4D fMRI NIfTI files (runs or echoes). Not required with -demo.",
    )
    io_group.add_argument(
        "-mask",
        default=None,
        help="Optional 3D brain mask NIfTI (auto-masked via automask if omitted)",
    )
    io_group.add_argument(
        "-no_automask",
        action="store_true",
        help="Disable automask when -mask is omitted (fall back to simple non-zero threshold)",
    )
    io_group.add_argument(
        "-out",
        default=None,
        help="Output prefix or NIfTI path for denoised volume(s)",
    )
    io_group.add_argument(
        "-fig_dir",
        default=None,
        help="Directory to write publication-grade diagnostic figures (PNG)",
    )
    io_group.add_argument(
        "-design",
        default=None,
        help="Optional whitespace-delimited (T x C) design matrix text file for LORO referee",
    )
    io_group.add_argument(
        "-save_residual",
        action="store_true",
        help="Also save removed-noise residual 4D NIfTI volume(s)",
    )
    io_group.add_argument(
        "-save_tsnr",
        action="store_true",
        help="Also save 3D tSNR before/after/gain NIfTI maps",
    )

    algo_group = parser.add_argument_group("Algorithm")
    algo_group.add_argument(
        "-mode",
        choices=["auto", "j_invariant", "cross_run", "cross_echo"],
        default="auto",
        help="Self-supervised denoising regime ('auto' inspects BIDS .json EchoTime "
        "sidecars for cross_echo, otherwise cross_run for >=2 matching runs or "
        "j_invariant for 1 run)",
    )
    algo_group.add_argument(
        "-temporal_gap",
        default="auto",
        help="Temporal exclusion half-width delta_t >= 1 for j_invariant mode "
        "('auto' estimates from median AR(1), or integer >= 0)",
    )
    algo_group.add_argument(
        "-spatial_blind",
        action="store_true",
        dest="spatial_blind",
        default=True,
        help="Include hollow 3D spatial neighborhood donut (center voxel zeroed; default: on)",
    )
    algo_group.add_argument(
        "-no_spatial_blind",
        action="store_false",
        dest="spatial_blind",
        help="Disable hollow 3D spatial neighborhood donut (temporal blind-spot only)",
    )
    algo_group.add_argument(
        "-spatial_temporal_gap",
        action="store_true",
        help="Also exclude [t - delta_t, t + delta_t] from spatial neighbors in j_invariant mode",
    )
    algo_group.add_argument(
        "-val_run",
        type=int,
        default=None,
        help="0-based index of held-out validation run for cross_run mode (default: last run when R>=3)",
    )
    algo_group.add_argument(
        "-epochs",
        type=int,
        default=40,
        help="Maximum training epochs (with early stopping on held-out loss)",
    )
    algo_group.add_argument(
        "-patience",
        type=int,
        default=8,
        help="Early-stopping patience in epochs",
    )
    algo_group.add_argument(
        "-hidden_channels",
        type=int,
        default=32,
        help="Hidden channels in spatiotemporal denoiser",
    )
    algo_group.add_argument(
        "-lr",
        type=float,
        default=2e-3,
        help="AdamW learning rate",
    )
    algo_group.add_argument(
        "-polort",
        type=int,
        default=2,
        help="Legendre polynomial drift order for LORO referee",
    )
    algo_group.add_argument(
        "-tr",
        type=float,
        default=None,
        help="Repetition time in seconds (auto-read from NIfTI header if omitted)",
    )
    algo_group.add_argument(
        "-seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val split and initialization",
    )
    algo_group.add_argument(
        "-demo",
        action="store_true",
        help="Run a fast synthetic 4D benchmark demo instead of loading files",
    )

    surf_group = parser.add_argument_group("Cortical Surface (Optional)")
    add_ribbon_args(surf_group)
    surf_group.add_argument(
        "-depth_frac",
        type=float,
        default=0.5,
        help="Cortical depth fraction for surface projection (0=white, 0.5=midthickness, 1=pial)",
    )
    surf_group.add_argument(
        "-surf_interp",
        choices=("nearest", "linear", "cubic"),
        default="linear",
        help="Volume-to-surface interpolation mode for cortical ribbon projection",
    )

    compute_group = parser.add_argument_group("Compute")
    add_device_arg(compute_group)
    add_verbose_arg(compute_group)

    return parser.parse_args(argv)


def _parse_temporal_gap(spec: str | int) -> int | str:
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"-temporal_gap must be >= 0, got {spec}")
        return spec
    if str(spec).strip().lower() == "auto":
        return "auto"
    val = int(spec)
    if val < 0:
        raise ValueError(f"-temporal_gap must be >= 0, got {val}")
    return val


def _extract_tr(header_info: dict, override_tr: float | None) -> float:
    return extract_tr_from_header(header_info, override_tr=override_tr)


def _run_demo(args: argparse.Namespace, device: torch.device) -> int:
    verbose = not getattr(args, "quiet", False)
    demo_mode = "cross_run" if args.mode == "cross_run" else "j_invariant"
    n_runs = 3 if demo_mode == "cross_run" else 1
    noisy_runs, clean, mask, design = make_synthetic_fmri_4d(
        shape=(64, 6, 8, 8),
        n_runs=n_runs,
        snr=0.75,
        ar1_rho=0.45,
        seed=args.seed,
    )
    gap = _parse_temporal_gap(args.temporal_gap)
    cfg = BlindDenoiseConfig(
        mode=demo_mode,  # type: ignore[arg-type]
        temporal_gap=gap,  # type: ignore[arg-type]
        spatial_blind=args.spatial_blind,
        spatial_temporal_gap=args.spatial_temporal_gap,
        val_run=args.val_run,
        epochs=min(args.epochs, 30),
        patience=args.patience,
        hidden_channels=args.hidden_channels,
        lr=args.lr,
        polort=args.polort,
        tr=args.tr if args.tr is not None else 1.0,
        seed=args.seed,
        verbose=verbose,
    )
    res = run_blind_denoise(
        noisy_runs,
        mask=mask,
        config=cfg,
        design_per_run=design if n_runs >= 2 else None,
        device=device,
    )

    eval_idx = res.val_run_used if res.val_run_used is not None else 0
    m = mask.bool()
    raw_m = noisy_runs[eval_idx][:, m]
    den_m = res.denoised_runs[eval_idx][:, m]
    cln_m = clean[:, m]
    mse_raw = float((raw_m - cln_m).pow(2).mean().item())
    mse_den = float((den_m - cln_m).pow(2).mean().item())

    if verbose:
        print(
            f"\n[Demo] mode={res.mode_used} | gap={res.temporal_gap_used} | best_epoch={res.best_epoch + 1}"
        )
        print(
            f"  MSE vs ground truth: raw={mse_raw:.2f} -> blind={mse_den:.2f} ({mse_raw / max(mse_den, 1e-8):.2f}x reduction)"
        )
        if res.diagnostics is not None:
            print(
                f"  Median tSNR: {res.diagnostics.median_tsnr_raw:.1f} -> "
                f"{res.diagnostics.median_tsnr_denoised:.1f} (x{res.diagnostics.median_tsnr_gain:.2f})"
            )
            print(
                f"  Median AR(1): raw={res.diagnostics.median_ar1_raw:.3f}, "
                f"denoised={res.diagnostics.median_ar1_denoised:.3f}, "
                f"residual={res.diagnostics.median_ar1_residual:.3f}"
            )
        if res.loro is not None:
            print(
                f"  Held-out LORO R²: raw={res.loro.median_r2_raw:.3f} -> "
                f"blind={res.loro.median_r2_blind:.3f} "
                f"(Δ={res.loro.median_delta_r2:+.4f}, {res.loro.pct_voxels_improved:.1f}% improved)"
            )

    if args.fig_dir:
        fig_dir = Path(args.fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        p1 = plot_blind_denoise_summary(
            res,
            fig_dir / "blind_denoise_summary.png",
            ground_truth=clean,
            tr=cfg.tr,
        )
        if verbose:
            print(f"  Saved summary figure: {p1}")
        if res.loro is not None:
            p2 = plot_loro_comparison(res.loro, fig_dir / "loro_comparison.png")
            if verbose:
                print(f"  Saved LORO figure:    {p2}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    verbose = not getattr(args, "quiet", False)
    device = setup_device(args.device, tf32=True)

    if verbose:
        print_cli_header(
            "ffs_z_blind_denoise", subtitle=f"Self-supervised blind 4D denoiser ({device})"
        )

    if args.demo:
        return _run_demo(args, device)

    if not args.input:
        print("Error: -input is required unless -demo is specified.", file=sys.stderr)
        return 2
    if not args.out:
        print("Error: -out is required unless -demo is specified.", file=sys.stderr)
        return 2

    runs: list[torch.Tensor] = []
    headers: list[dict] = []
    for path in args.input:
        data, hdr = load_image(path, device=torch.device("cpu"))
        runs.append(data)
        headers.append(hdr)

    mask_tensor: torch.Tensor | None = None
    if args.mask:
        mask_data, _ = load_image(args.mask, device=torch.device("cpu"))
        mask_tensor = mask_data > 0

    design_tensor: torch.Tensor | None = None
    if args.design:
        arr = np.loadtxt(args.design, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        design_tensor = torch.from_numpy(arr)

    tr = _extract_tr(headers[0], args.tr)
    mode_resolved, echo_times = resolve_auto_mode(args.input, runs, args.mode)
    if verbose:
        if args.mode == "auto":
            if mode_resolved == "cross_echo" and echo_times is not None:
                te_str = ", ".join(
                    f"{te * 1000:.1f}ms" if te < 1.0 else f"{te:.1f}ms" for te in echo_times
                )
                print(f"  Auto-mode: cross_echo (detected distinct BIDS EchoTime: {te_str})")
            else:
                print(f"  Auto-mode: {mode_resolved} ({len(runs)} input volume(s))")
        if args.tr is None:
            print(f"  Auto-TR: {tr:.4g} s (from NIfTI header)")
        if args.mask is None:
            mask_label = "automask" if not args.no_automask else "non-zero threshold"
            print(f"  Brain mask: auto ({mask_label})")

    ribbon_requested = bool(args.fs_subj or args.white_mesh or args.pial_mesh)
    surfaces = None
    if ribbon_requested:
        from fastfuncstuff.surface.volume_depth import resolve_ribbon_surfaces

        try:
            surfaces = resolve_ribbon_surfaces(
                fs_subj=args.fs_subj,
                white=args.white,
                pial=args.pial,
                white_mesh=args.white_mesh,
                pial_mesh=args.pial_mesh,
                cortex_label=args.cortex_label,
                hemi=args.hemi,
                log=print if verbose else None,
            )
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2

    gap = _parse_temporal_gap(args.temporal_gap)
    cfg = BlindDenoiseConfig(
        mode=mode_resolved,  # type: ignore[arg-type]
        temporal_gap=gap,  # type: ignore[arg-type]
        spatial_blind=args.spatial_blind,
        spatial_temporal_gap=args.spatial_temporal_gap,
        val_run=args.val_run,
        epochs=args.epochs,
        patience=args.patience,
        hidden_channels=args.hidden_channels,
        lr=args.lr,
        polort=args.polort,
        tr=tr,
        seed=args.seed,
        use_automask=not args.no_automask,
        verbose=verbose,
    )

    # Create the output folder before training: a missing directory used to
    # surface only at save time, after the whole fit.
    prefix = parse_prefix(args.out)
    Path(prefix.as_file()).parent.mkdir(parents=True, exist_ok=True)

    res = run_blind_denoise(
        runs,
        mask=mask_tensor,
        config=cfg,
        design_per_run=design_tensor,
        device=device,
    )

    n_runs = len(res.denoised_runs)
    for idx in range(n_runs):
        out_path = prefix.as_file() if n_runs == 1 else prefix.with_suffix(f"run{idx + 1:02d}")
        save_image(res.denoised_runs[idx], out_path, header_info=headers[idx])
        if verbose:
            print(f"  Saved denoised volume: {out_path}")
        if args.save_residual:
            res_path = (
                prefix.with_suffix("residual")
                if n_runs == 1
                else prefix.with_suffix(f"run{idx + 1:02d}_residual")
            )
            save_image(res.residuals[idx], res_path, header_info=headers[idx])

    if args.save_tsnr and res.diagnostics is not None:
        hdr0 = headers[0]
        save_image(
            torch.from_numpy(res.diagnostics.tsnr_raw),
            prefix.with_suffix("tsnr_raw"),
            header_info=hdr0,
        )
        save_image(
            torch.from_numpy(res.diagnostics.tsnr_denoised),
            prefix.with_suffix("tsnr_denoised"),
            header_info=hdr0,
        )
        save_image(
            torch.from_numpy(res.diagnostics.tsnr_gain),
            prefix.with_suffix("tsnr_gain"),
            header_info=hdr0,
        )

    if surfaces is not None:
        for idx in range(n_runs):
            run_tag = f"run{idx + 1:02d}" if n_runs > 1 else None
            proj_list = project_volume_to_ribbon(
                runs[idx],
                res.denoised_runs[idx],
                headers[idx]["affine"],
                surfaces,
                depth_frac=args.depth_frac,
                interp=args.surf_interp,
                out_prefix=prefix.stem,
                run_tag=run_tag,
                tr=tr,
            )
            if verbose:
                for pr in proj_list:
                    print(
                        f"  Surface [{pr.hemi}] depth={args.depth_frac:.2f}: {pr.output_path} "
                        f"(cortical tSNR {pr.median_tsnr_raw:.1f} -> "
                        f"{pr.median_tsnr_denoised:.1f}, x{pr.median_tsnr_gain:.2f}, "
                        f"n={pr.n_cortex_vertices:,} verts)"
                    )

    if args.fig_dir:
        fig_dir = Path(args.fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        p1 = plot_blind_denoise_summary(res, fig_dir / "blind_denoise_summary.png", tr=tr)
        if verbose:
            print(f"  Saved summary figure:  {p1}")
        if res.loro is not None:
            p2 = plot_loro_comparison(res.loro, fig_dir / "loro_comparison.png")
            if verbose:
                print(f"  Saved LORO figure:     {p2}")

    if verbose:
        dt = time.perf_counter() - t0
        print(f"Done in {dt:.2f}s (mode={res.mode_used}, best_epoch={res.best_epoch + 1}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
