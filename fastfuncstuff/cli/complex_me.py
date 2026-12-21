"""CLI for Unified Complex 5D Multi-Echo Physics Tensor Unmixing (ffs_z_complex_me).

Usage:
    ffs_z_complex_me -mag e1_mag.nii.gz e2_mag.nii.gz e3_mag.nii.gz \\
        -phase e1_ph.nii.gz e2_ph.nii.gz e3_ph.nii.gz \\
        -tes 14 32 50 -prefix sub01_cme -device cuda

    ffs_z_complex_me -demo -prefix demo_cme -device cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, add_verbose_arg, setup_device, spinner
from fastfuncstuff.surface.ribbon_args import add_ribbon_args, depth_requested

_EPILOG = """\
references:
  Multi-echo signal model
    Posse S et al. (1999). Enhancement of BOLD-contrast sensitivity by
      single-shot multi-echo functional MR imaging. MRM 42:87.
      doi:10.1002/(SICI)1522-2594(199907)42:1<87::AID-MRM13>3.0.CO;2-O
    Kundu P et al. (2012). Differentiating BOLD and non-BOLD signals in fMRI
      time series using multi-echo EPI. NeuroImage 60:1759.
      doi:10.1016/j.neuroimage.2011.12.028
  Complex low-rank denoising
    Moeller S et al. (2021). NORDIC PCA in dMRI with complex-valued
      parameter-free locally low-rank processing. NeuroImage 226:117539.
      doi:10.1016/j.neuroimage.2020.117539
    Vizioli L et al. (2021). Lowering the thermal noise barrier in functional
      brain mapping with MRI. Nat Commun 12:5181. doi:10.1038/s41467-021-25431-8
    Gavish M, Donoho DL (2017). Optimal shrinkage of singular values. IEEE
      Trans Inf Theory 63:2137. doi:10.1109/TIT.2017.2653801
  Phase and macrovascular signal
    Menon RS (2002). Postacquisition suppression of large-vessel BOLD signals
      in high-resolution fMRI. MRM 47:1. doi:10.1002/mrm.10041
    Stanley OW et al. (2021). Effects of phase regression on high-resolution
      functional MRI of the primary visual cortex. NeuroImage 227:117631.
      doi:10.1016/j.neuroimage.2020.117631
  Dynamic multi-echo B0
    Van AN et al. (2026). Frame-wise multi-echo distortion correction for
      superior functional MRI (MEDIC). Imaging Neurosci. doi:10.1162/IMAG.a.1262
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = FfsArgumentParser(
        prog="ffs_z_complex_me",
        epilog=_EPILOG,
        description=(
            "EXPERIMENTAL: synthetic-data tests only, not yet validated on real data.\n\n"
            "Unified Complex 5D (space x echoes x time) Multi-Echo Physics Tensor Unmixing: "
            "5D Marchenko-Pastur complex denoising, physics-locked dynamic B0 demodulation, "
            "phase-magnitude macrovascular vein unmixing, and Delta-R2* vs S0 separation."
        ),
    )
    parser.add_argument(
        "-mag",
        nargs="+",
        default=None,
        help="Per-echo 4D magnitude NIfTIs in ascending echo order (pair with -phase).",
    )
    parser.add_argument(
        "-phase",
        nargs="+",
        default=None,
        help=(
            "Per-echo 4D phase NIfTIs, same order as -mag. Scanner integer ranges "
            "(Siemens 12-bit, Philips/GE milliradians, [0, 2pi]) are auto-rescaled "
            "to [-pi, pi] unless -no_phase_rescale is set."
        ),
    )
    parser.add_argument(
        "-real",
        nargs="+",
        default=None,
        help="Per-echo 4D real-part NIfTIs in ascending echo order (pair with -imag).",
    )
    parser.add_argument(
        "-imag",
        nargs="+",
        default=None,
        help="Per-echo 4D imaginary-part NIfTIs, same order as -real.",
    )
    parser.add_argument(
        "-tes",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Echo times in ms or s (auto-detected). Optional when matching BIDS "
            ".json sidecars provide EchoTime, or when -demo is set."
        ),
    )
    parser.add_argument(
        "-mask",
        default=None,
        help="Optional 3D binary brain mask NIfTI (auto-masked from echo 1 if omitted).",
    )
    parser.add_argument(
        "-no_automask",
        action="store_true",
        help="Disable automatic brain masking when -mask is omitted (process all voxels).",
    )
    parser.add_argument(
        "-no_phase_rescale",
        action="store_true",
        help="Disable automatic phase rescaling to radians [-pi, pi] for -phase inputs.",
    )
    parser.add_argument(
        "-tr",
        type=float,
        default=None,
        help="Repetition time in seconds (read from NIfTI header if omitted; default 1.0).",
    )
    parser.add_argument(
        "-prefix",
        required=True,
        help="Output prefix for unmixed NIfTI maps and diagnostic PNG figures.",
    )
    parser.add_argument(
        "-demo",
        action="store_true",
        help="Run synthetic 5D complex multi-echo benchmark mode and report ground-truth recovery.",
    )
    parser.add_argument(
        "-demo_shape",
        nargs=3,
        type=int,
        default=[16, 16, 8],
        metavar=("NX", "NY", "NZ"),
        help="Spatial dimensions for -demo synthetic volume.",
    )
    parser.add_argument(
        "-demo_nt",
        type=int,
        default=64,
        help="Number of timepoints for -demo synthetic volume.",
    )
    parser.add_argument(
        "-no_nordic",
        action="store_true",
        help="Skip Stage 1 5D complex patch-wise Marchenko-Pastur denoising.",
    )
    parser.add_argument(
        "-patch_size",
        nargs=3,
        type=int,
        default=[3, 3, 3],
        metavar=("PX", "PY", "PZ"),
        help="3D spatial patch size for 5D NORDIC Casorati matrices.",
    )
    parser.add_argument(
        "-patch_stride",
        nargs=3,
        type=int,
        default=[2, 2, 2],
        metavar=("SX", "SY", "SZ"),
        help="3D stride between overlapping 5D NORDIC patches.",
    )
    parser.add_argument(
        "-b0_fwhm",
        type=float,
        default=2.5,
        help="Spatial Gaussian FWHM (voxels) for smooth macroscopic B0 drift estimation.",
    )
    parser.add_argument(
        "-no_vein_unmix",
        action="store_true",
        help="Compute Macrovascular Vein Index without regressing vein phase out of Delta-R2*.",
    )
    parser.add_argument(
        "-no_plots",
        action="store_true",
        help="Skip saving diagnostic PNG figures.",
    )
    surf_grp = parser.add_argument_group(
        "Optional cortical surface projection",
        "When -fs_subj or -white_mesh/-pial_mesh are given, project delta_r2s_micro "
        "(.func.gii), vein_index, and T2* (.shape.gii) onto the cortical ribbon.",
    )
    add_ribbon_args(surf_grp)
    surf_grp.add_argument(
        "-depth_frac",
        type=float,
        default=0.5,
        help="Equivolume cortical depth fraction (0=white, 1=pial) for surface projection.",
    )
    add_device_arg(parser)
    add_verbose_arg(parser, default=1)
    return parser.parse_args(argv)


def _load_5d_complex_niftis(
    paths_a: list[str],
    paths_b: list[str],
    *,
    polar: bool,
    rescale_phase: bool = True,
    device: torch.device,
) -> tuple[torch.Tensor, dict, float, str | None]:
    """Load paired per-echo 4D NIfTIs into a ``(X, Y, Z, E, T)`` complex64 tensor."""
    from fastfuncstuff.complex_me.io import ensure_phase_radians, extract_tr_from_nifti
    from fastfuncstuff.processing.io import load_image

    if len(paths_a) != len(paths_b):
        raise SystemExit(f"Mismatched echo counts: {len(paths_a)} vs {len(paths_b)}")

    vols_a: list[torch.Tensor] = []
    vols_b: list[torch.Tensor] = []
    header_info: dict | None = None
    for pa, pb in zip(paths_a, paths_b, strict=True):
        va, ha = load_image(pa, device=device)
        vb, _ = load_image(pb, device=device)
        if va.ndim != 4 or vb.ndim != 4:
            raise SystemExit(f"Expected 4D NIfTI volumes, got {va.shape} and {vb.shape}")
        if va.shape != vb.shape:
            raise SystemExit(f"Shape mismatch between {pa} ({va.shape}) and {pb} ({vb.shape})")
        header_info = header_info or ha
        # load_image returns (nt, nz, ny, nx) -> permute to (nx, ny, nz, nt).
        vols_a.append(va.float().permute(3, 2, 1, 0).contiguous())
        vols_b.append(vb.float().permute(3, 2, 1, 0).contiguous())

    assert header_info is not None
    tr = extract_tr_from_nifti(header_info)
    a_5d = torch.stack(vols_a, dim=3)  # (X, Y, Z, E, T)
    b_5d = torch.stack(vols_b, dim=3)  # (X, Y, Z, E, T)
    phase_desc: str | None = None
    if polar:
        if rescale_phase:
            b_5d, phase_desc = ensure_phase_radians(b_5d)
        data_5d = torch.polar(a_5d, b_5d).to(torch.complex64)
    else:
        data_5d = torch.complex(a_5d, b_5d).to(torch.complex64)
    return data_5d, header_info, tr, phase_desc


def _save_outputs(
    result,
    prefix: str,
    header_info: dict | None,
    *,
    verb: int,
) -> list[Path]:
    """Save 3D and 4D unmixed NIfTI outputs using fastfuncstuff.processing.io.save_image."""
    from fastfuncstuff.processing.io import save_image

    p = Path(prefix)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = str(p)
    written: list[Path] = []

    def _write_3d(vol: torch.Tensor, suffix: str) -> None:
        out_path = Path(f"{stem}_{suffix}.nii.gz")
        # (nx, ny, nz) -> (nz, ny, nx) for save_image.
        save_image(vol.permute(2, 1, 0).contiguous(), out_path, header_info=header_info)
        written.append(out_path)

    def _write_4d(vol: torch.Tensor, suffix: str) -> None:
        out_path = Path(f"{stem}_{suffix}.nii.gz")
        # (nx, ny, nz, nt) -> (nt, nz, ny, nx) for save_image.
        save_image(vol.permute(3, 2, 1, 0).contiguous(), out_path, header_info=header_info)
        written.append(out_path)

    _write_3d(result.t2s_ms, "T2star_ms")
    _write_3d(result.s0_base, "S0_base")
    _write_3d(result.vein_index, "vein_index")
    _write_3d(result.b0_rms_hz, "B0_rms_Hz")
    _write_3d(result.thermal_residual_rms, "thermal_rms")
    _write_3d(result.tsnr_gain, "tSNR_gain")
    _write_4d(result.delta_r2s_micro, "delta_R2s_micro")
    _write_4d(result.s0_ts, "S0_ts")
    _write_4d(result.b0_hz, "B0_Hz")
    _write_4d(result.optcom_unmixed, "optcom_unmixed")

    if verb >= 1:
        print(f"Saved {len(written)} NIfTI outputs with prefix '{stem}_*'")
    return written


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from fastfuncstuff.complex_me.io import (
        auto_brain_mask,
        discover_echo_times_ms,
        project_complex_me_to_surface,
    )
    from fastfuncstuff.complex_me.physics import simulate_complex_me_volume
    from fastfuncstuff.complex_me.plots import (
        plot_complex_phasor_diagnostics,
        plot_unmixing_maps,
    )
    from fastfuncstuff.complex_me.unmix import ComplexMEConfig, unmix_complex_5d
    from fastfuncstuff.processing.io import load_image

    device = setup_device(args.device)
    verb = args.verb
    t0 = time.perf_counter()

    cfg = ComplexMEConfig(
        denoise_nordic=not args.no_nordic,
        patch_size=(int(args.patch_size[0]), int(args.patch_size[1]), int(args.patch_size[2])),
        patch_stride=(
            int(args.patch_stride[0]),
            int(args.patch_stride[1]),
            int(args.patch_stride[2]),
        ),
        b0_fwhm_vox=float(args.b0_fwhm),
        unmix_veins=not args.no_vein_unmix,
    )

    header_info: dict | None = None
    synth = None
    mask_3d: torch.Tensor | None = None

    if args.demo:
        shape = (int(args.demo_shape[0]), int(args.demo_shape[1]), int(args.demo_shape[2]))
        tes_tuple = tuple(float(t) for t in args.tes) if args.tes else (14.0, 32.0, 50.0)
        tr = float(args.tr) if args.tr is not None else 1.0
        with spinner("Generating synthetic 5D complex multi-echo phantom", enabled=verb >= 1):
            synth = simulate_complex_me_volume(
                shape=shape,
                tes_ms=tes_tuple,
                n_time=int(args.demo_nt),
                tr=tr,
                device=device,
            )
        data_5d = synth.data
        tes_ms = synth.tes_ms
        mask_3d = synth.mask
    else:
        if args.mag and args.phase:
            input_a, input_b, polar = args.mag, args.phase, True
            label = f"Loading {len(args.mag)} mag+phase echoes"
        elif args.real and args.imag:
            input_a, input_b, polar = args.real, args.imag, False
            label = f"Loading {len(args.real)} real+imag echoes"
        else:
            raise SystemExit("ffs_z_complex_me: provide -mag & -phase, -real & -imag, or -demo")

        tes_list = args.tes
        if tes_list is None:
            tes_list = discover_echo_times_ms(input_a) or discover_echo_times_ms(input_b)
            if tes_list is None:
                raise SystemExit(
                    "ffs_z_complex_me: -tes is required when matching BIDS .json sidecars "
                    "do not provide EchoTime (or use -demo)"
                )
            if verb >= 1:
                te_str = ", ".join(f"{t:.2f}" for t in tes_list)
                print(f"Auto-discovered echo times from BIDS .json sidecars: [{te_str}] ms")

        with spinner(label, enabled=verb >= 1):
            data_5d, header_info, hdr_tr, phase_desc = _load_5d_complex_niftis(
                input_a,
                input_b,
                polar=polar,
                rescale_phase=not args.no_phase_rescale,
                device=device,
            )
        if phase_desc is not None and verb >= 1:
            print(f"Phase scaling: {phase_desc}")

        tes_ms = torch.tensor(tes_list, dtype=torch.float32, device=device)
        tr = float(args.tr) if args.tr is not None else hdr_tr
        if args.mask:
            m_vol, _ = load_image(args.mask, device=device)
            # (nz, ny, nx) -> (nx, ny, nz).
            mask_3d = (m_vol.permute(2, 1, 0) > 0.5).contiguous()
        elif not args.no_automask:
            with spinner("Computing automatic brain mask from echo 1", enabled=verb >= 1):
                mask_3d = auto_brain_mask(data_5d[:, :, :, 0, :].abs(), device=device)
            if verb >= 1:
                n_vox = int(mask_3d.sum().item())
                total = mask_3d.numel()
                print(f"Auto-mask: {n_vox}/{total} voxels ({100.0 * n_vox / max(total, 1):.1f}%)")
        else:
            mask_3d = torch.ones(data_5d.shape[:3], dtype=torch.bool, device=device)

    with spinner("Running 5D complex multi-echo physics tensor unmixing", enabled=verb >= 1):
        result = unmix_complex_5d(
            data_5d,
            tes_ms,
            mask=mask_3d,
            tr=tr,
            config=cfg,
            device=device,
        )

    _save_outputs(result, args.prefix, header_info, verb=verb)

    if depth_requested(args):
        with spinner(
            f"Projecting cortical maps at depth_frac={args.depth_frac:g}", enabled=verb >= 1
        ):
            project_complex_me_to_surface(
                result,
                args.prefix,
                header_info,
                fs_subj=args.fs_subj,
                white=args.white,
                pial=args.pial,
                white_mesh=args.white_mesh,
                pial_mesh=args.pial_mesh,
                cortex_label=args.cortex_label,
                hemi=args.hemi,
                depth_frac=float(args.depth_frac),
                verb=verb,
            )

    if not args.no_plots:
        p_phasor = plot_complex_phasor_diagnostics(
            result, data_5d, f"{args.prefix}_phasor_diagnostics.png"
        )
        p_maps = plot_unmixing_maps(result, f"{args.prefix}_unmixing_maps.png")
        if verb >= 1:
            print(f"Saved diagnostic figures: {p_phasor}, {p_maps}")

    if verb >= 1:
        m = result.mask
        med_t2s = float(torch.median(result.t2s_ms[m]))
        med_gain = float(torch.median(result.tsnr_gain[m]))
        med_b0 = float(torch.median(result.b0_rms_hz[m]))
        print(
            f"ffs_z_complex_me done in {time.perf_counter() - t0:.2f}s | "
            f"median T2*={med_t2s:.1f} ms | median B0 RMS={med_b0:.2f} Hz | "
            f"median tSNR gain={med_gain:.2f}x"
        )
        if synth is not None:
            gm = synth.gm_mask
            vein = synth.vein_mask
            v_vein = float(result.vein_index[vein].mean())
            v_gm = float(result.vein_index[gm].mean())
            gt_micro = synth.delta_r2s_micro[gm].detach().cpu().numpy()
            est_micro = result.delta_r2s_micro[gm].detach().cpu().numpy()
            raw_oc = result.optcom_raw[gm].detach().cpu().numpy()
            corrs_unm = [
                float(np.corrcoef(gt_micro[i], est_micro[i])[0, 1])
                for i in range(gt_micro.shape[0])
            ]
            corrs_raw = [
                float(np.corrcoef(-gt_micro[i], raw_oc[i])[0, 1]) for i in range(gt_micro.shape[0])
            ]
            print(
                f"  [demo GT] GM micro-BOLD r: {np.mean(corrs_raw):.3f} (raw OC) -> "
                f"{np.mean(corrs_unm):.3f} (5D unmixed) | "
                f"vein index: {v_vein:.2f} (veins) vs {v_gm:.2f} (GM)"
            )


if __name__ == "__main__":
    main()
