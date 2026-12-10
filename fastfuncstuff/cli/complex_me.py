"""CLI for Unified Complex 5D Multi-Echo Physics Tensor Unmixing (ffs_complex_me).

Usage:
    ffs_complex_me -mag e1_mag.nii.gz e2_mag.nii.gz e3_mag.nii.gz \\
        -phase e1_ph.nii.gz e2_ph.nii.gz e3_ph.nii.gz \\
        -tes 14 32 50 -prefix sub01_cme -device cuda

    ffs_complex_me -demo -prefix demo_cme -device cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, add_verbose_arg, setup_device, spinner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = FfsArgumentParser(
        prog="ffs_complex_me",
        description=(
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
        help="Per-echo 4D phase NIfTIs in radians, same order as -mag.",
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
        help="Echo times in ms or s (auto-detected). Required unless -demo is set.",
    )
    parser.add_argument(
        "-mask",
        default=None,
        help="Optional 3D binary brain mask NIfTI (auto-derived from echo 1 if omitted).",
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
    add_device_arg(parser)
    add_verbose_arg(parser, default=1)
    return parser.parse_args(argv)


def _load_5d_complex_niftis(
    paths_a: list[str],
    paths_b: list[str],
    *,
    polar: bool,
    device: torch.device,
) -> tuple[torch.Tensor, dict, float]:
    """Load paired per-echo 4D NIfTIs into a ``(X, Y, Z, E, T)`` complex64 tensor."""
    from fastfuncstuff.processing.io import load_image

    if len(paths_a) != len(paths_b):
        raise SystemExit(f"Mismatched echo counts: {len(paths_a)} vs {len(paths_b)}")

    echoes: list[torch.Tensor] = []
    header_info: dict | None = None
    for pa, pb in zip(paths_a, paths_b, strict=True):
        va, ha = load_image(pa, device=device)
        vb, _ = load_image(pb, device=device)
        if va.ndim != 4 or vb.ndim != 4:
            raise SystemExit(f"Expected 4D NIfTI volumes, got {va.shape} and {vb.shape}")
        if va.shape != vb.shape:
            raise SystemExit(f"Shape mismatch between {pa} ({va.shape}) and {pb} ({vb.shape})")
        header_info = header_info or ha
        va_f = va.float()
        vb_f = vb.float()
        z = torch.polar(va_f, vb_f) if polar else torch.complex(va_f, vb_f)
        # load_image returns (nt, nz, ny, nx) -> permute to (nx, ny, nz, nt).
        echoes.append(z.permute(3, 2, 1, 0).contiguous())

    assert header_info is not None
    zooms = header_info["header"].get_zooms()
    tr = float(zooms[3]) if len(zooms) > 3 and float(zooms[3]) > 0 else 1.0
    data_5d = torch.stack(echoes, dim=3).to(torch.complex64)  # (X, Y, Z, E, T)
    return data_5d, header_info, tr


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
        if args.tes is None:
            raise SystemExit("ffs_complex_me: -tes is required unless -demo is set")
        if args.mag and args.phase:
            with spinner(f"Loading {len(args.mag)} mag+phase echoes", enabled=verb >= 1):
                data_5d, header_info, hdr_tr = _load_5d_complex_niftis(
                    args.mag, args.phase, polar=True, device=device
                )
        elif args.real and args.imag:
            with spinner(f"Loading {len(args.real)} real+imag echoes", enabled=verb >= 1):
                data_5d, header_info, hdr_tr = _load_5d_complex_niftis(
                    args.real, args.imag, polar=False, device=device
                )
        else:
            raise SystemExit("ffs_complex_me: provide -mag & -phase, -real & -imag, or -demo")

        tes_ms = torch.tensor(args.tes, dtype=torch.float32, device=device)
        tr = float(args.tr) if args.tr is not None else hdr_tr
        if args.mask:
            m_vol, _ = load_image(args.mask, device=device)
            # (nz, ny, nx) -> (nx, ny, nz).
            mask_3d = (m_vol.permute(2, 1, 0) > 0.5).contiguous()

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
            f"ffs_complex_me done in {time.perf_counter() - t0:.2f}s | "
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
                float(np.corrcoef(gt_micro[i], est_micro[i])[0, 1]) for i in range(gt_micro.shape[0])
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
