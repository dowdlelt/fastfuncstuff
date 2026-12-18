"""ffs_util_blur -- spatially blur a 3-D or 4-D dataset (3dmerge -1blur_fwhm, 3dBlurInMask).

Three blurs:

  whole grid      no mask: a separable Gaussian over the whole grid. The default kernel
                  is 3dmerge -1blur_fwhm's (afni), matching it to float rounding.
  -inmask diffuse with a mask (the default): 3dBlurInMask's explicit diffusion between
                  in-mask neighbours. Nothing crosses the mask's edge, so a thin or
                  folded mask (a cortical ribbon, one hemisphere) blurs along its shape.
                  Matches 3dBlurInMask to float rounding.
  -inmask gauss   with a mask: the Gaussian of the masked data over the Gaussian of the
                  mask -- an average of in-mask voxels only. The exact Gaussian inside
                  the mask, but it reaches straight across a gap in the mask that
                  diffusion goes round.

FWHM is in mm: one value (-fwhm) or one per grid axis i, j, k (-fwhm_xyz, as AFNI's
-FWHMxyz). Like 3dmerge and 3dBlurInMask, this adds FWHM of blur to whatever
smoothness the data already has; it does not blur *to* a target smoothness.

Examples:
    ffs_util_blur -input bold.nii.gz -fwhm 4 -prefix bold_b4.nii.gz
    ffs_util_blur -input bold.nii.gz -fwhm 6 -automask -prefix bold_b6.nii.gz
    ffs_util_blur -input bold.nii.gz -fwhm_xyz 2 2 4 -mask ribbon.nii.gz -preserve \\
        -prefix bold_ribbon.nii.gz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg


def _build_parser() -> argparse.ArgumentParser:
    p = FfsArgumentParser(prog="ffs_util_blur", description=__doc__,
                          formatter_class=FfsHelpFormatter)  # fmt: skip
    io = p.add_argument_group("Input / output")
    io.add_argument(
        "-input",
        required=True,
        metavar="FILE",
        help="3-D or 4-D dataset; AFNI sub-brick selectors work (quote them).",
    )
    io.add_argument("-prefix", required=True, metavar="FILE",
                    help="Output dataset, float32 (.nii, .nii.gz or .nii.zst).")  # fmt: skip
    io.add_argument("-quiet", action="store_true", help="No progress output.")

    bl = p.add_argument_group("Blur")
    fw = bl.add_mutually_exclusive_group(required=True)
    fw.add_argument("-fwhm", type=float, metavar="MM", help="FWHM of the blur in mm.")
    fw.add_argument("-fwhm_xyz", type=float, nargs=3, metavar=("FX", "FY", "FZ"),
                    help="FWHM in mm along each grid axis (i, j, k), as AFNI's -FWHMxyz.\n"
                    "0 leaves an axis unblurred.")  # fmt: skip
    bl.add_argument("-kernel", choices=("afni", "sampled"), default="afni",
                    help="The Gaussian for the whole-grid and -inmask gauss blurs.\n"
                    "afni: each tap the Gaussian averaged over its voxel, mirrored at the\n"
                    "grid's edges -- 3dmerge -1blur_fwhm's. sampled: the Gaussian at voxel\n"
                    "centres, zero beyond the grid (ffs_reml -do_blur's default). They\n"
                    "differ below a voxel of sigma: 4 mm on 3 mm voxels comes out 4.33 mm\n"
                    "(afni) and 3.55 mm (sampled) by 3dFWHMx.")  # fmt: skip

    mk = p.add_argument_group("Mask")
    mg = mk.add_mutually_exclusive_group()
    mg.add_argument("-mask", metavar="FILE", help="Blur inside this mask (nonzero voxels) only.")
    mg.add_argument("-automask", action="store_true",
                    help="Blur inside 3dAutomask of the input's mean absolute value\n"
                    "(3dBlurInMask -automask).")  # fmt: skip
    mk.add_argument("-inmask", choices=("diffuse", "gauss"), default="diffuse",
                    help="How a mask is respected. diffuse: 3dBlurInMask's diffusion,\n"
                    "which never crosses the mask's edge. gauss: a Gaussian normalised by\n"
                    "the blurred mask, which can reach across a gap in it.")  # fmt: skip
    mk.add_argument(
        "-preserve",
        action="store_true",
        help="Keep voxels outside the mask as they were (default: 0).",
    )
    add_device_arg(p)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _run(args, verbose=not args.quiet)
    except (ValueError, FileNotFoundError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2


def _run(args, verbose: bool) -> int:
    import torch

    from fastfuncstuff.cli_utils import parse_prefix, setup_device
    from fastfuncstuff.io.afni import load_nifti, save_nifti
    from fastfuncstuff.processing.blur import blur_4d

    device = setup_device(args.device, tf32=False)
    fx, fy, fz = args.fwhm_xyz if args.fwhm_xyz else (args.fwhm,) * 3
    fwhm = (float(fx), float(fy), float(fz))
    if any(f < 0 for f in fwhm) or not any(f > 0 for f in fwhm):
        raise ValueError(f"FWHM must be >= 0 with at least one axis > 0, got {fwhm}")

    t0 = time.perf_counter()
    img = load_nifti(args.input)
    data = np.asarray(img.dataobj, dtype=np.float32)
    was_3d = data.ndim == 3
    if was_3d:
        data = data[..., None]
    elif data.ndim != 4:
        raise ValueError(f"-input must be 3-D or 4-D, got shape {data.shape}")
    vox = tuple(float(abs(z)) for z in img.header.get_zooms()[:3])

    mask = None
    if args.mask:
        mask = np.asarray(load_nifti(args.mask).dataobj) != 0
        mask = mask.reshape(mask.shape[:3]) if mask.ndim > 3 and mask.shape[3] == 1 else mask
        if mask.shape != data.shape[:3]:
            raise ValueError(f"-mask grid {mask.shape} does not match the input's {data.shape[:3]}")
    elif args.automask:
        from fastfuncstuff.processing.mask import automask

        mask = automask(torch.from_numpy(np.abs(data).mean(axis=3))).numpy()
    if mask is not None and not mask.any():
        raise ValueError("the mask is empty")
    if verbose:
        what = ("whole grid" if mask is None
                else f"{args.inmask} in {int(mask.sum()):,} mask voxels")  # fmt: skip
        print(f"ffs_util_blur: FWHM {' x '.join(f'{f:g}' for f in fwhm)} mm, {what}, "
              f"{data.shape[3]} volume(s) on {device} (read {time.perf_counter() - t0:.1f} s)")  # fmt: skip

    t1 = time.perf_counter()
    out = blur_4d(data, vox, fwhm, mask=mask, inmask=args.inmask, kernel=args.kernel,
                  preserve=args.preserve, device=device, verbose=verbose)  # fmt: skip
    t_blur = time.perf_counter() - t1

    pre = parse_prefix(args.prefix)
    path = Path(pre.stem + pre.nifti_ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(out[..., 0] if was_3d else out, path, affine=img.affine, header=img.header)
    if verbose:
        print(f"  blurred in {t_blur:.2f} s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
