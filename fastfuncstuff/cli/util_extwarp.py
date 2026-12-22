"""ffs_util_extwarp -- a nonlinear warp by FireANTs, SynthMorph, 3dQwarp or ANTs, in our files.

For two images of one contrast already lined up linearly on one grid (run to run, session to
session). The engine finds the warp; it is written in AFNI's layout, so ffs_nwarp and
3dNwarpApply read it in a chain like any other, and the source is resampled here.

It takes the same -base/-source/-prefix/-save_warp/-warp_prefix/-batch as ffs_formwarp,
ffs_optiwarp and ffs_qwarp, which is what lets ffs_autoproc swap it in for one of them.

Examples:
  ffs_util_extwarp -engine fireants -base run1_mean.nii.gz -source run2_al.nii.gz \\
      -prefix run2_nl.nii.gz -save_warp
  ffs_util_extwarp -engine 3dQwarp -batch jobs.txt -batch_jobs auto -device cpu
  ffs_util_extwarp -engine ants -engine_opts='-t SyN[0.1,3,0] -c [40x20,1e-6,10] -f 2x1 -s 1x0vox' ...
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_device_arg,
    add_verbose_arg,
    collect_batch_jobs,
    parse_prefix,
    run_batch_jobs,
    setup_device,
)
from fastfuncstuff.external import (
    ENGINES,
    WARP_DEFAULTS,
    WARP_ENGINES,
    ExternalToolError,
    estimate_warp,
    require,
)
from fastfuncstuff.utils import REGISTRATION_TF32


def parse_args(
    argv: list[str] | None = None, namespace: argparse.Namespace | None = None
) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_util_extwarp", description=__doc__)
    g = p.add_argument_group("Input/Output")
    g.add_argument("-base", help="Image to warp onto [required unless -batch].")
    g.add_argument("-source", help="Image to warp, on the base's grid [required unless -batch].")
    g.add_argument("-prefix", help="The warped source [required unless -batch].")
    g.add_argument("-save_warp", action="store_true", help="Write the warp, PREFIX_WARP.")
    g.add_argument(
        "-warp_prefix",
        metavar="PREFIX",
        help="Name the warp after this instead of -prefix.",
    )
    add_batch_args(
        g,
        tool="ffs_util_extwarp",
        what="base/source pairs",
        example="-base ref.nii.gz -source run2.nii.gz -prefix run2_nl.nii.gz -save_warp",
        skip_note="-prefix / -warp_prefix",
    )
    e = p.add_argument_group("Engine")
    e.add_argument(
        "-engine",
        choices=WARP_ENGINES,
        default="fireants",
        help="fireants: FireANTs' SyN, on -device (a GPU, in practice). 3dQwarp and ants "
        "(antsRegistration's SyN) run on the CPU. synthmorph is FreeSurfer's mri_synthmorph "
        "(-m deform), a trained network for whole brains of any contrast: on the CPU, 14 GB "
        "of RAM; -engine_opts='-r 0.25' warps more freely (0 to 1, its default 0.5). "
        "Made for person to template; between two runs it took minutes and gained little.",
    )
    e.add_argument(
        "-engine_opts",
        metavar="'OPTS'",
        help="Replace the engine's settings, in its own words, as one string with an = sign. "
        "Used without it:\n"
        + "\n".join(
            f"  {k}: {v or 'its authors settings, fixed'}" for k, v in WARP_DEFAULTS.items()
        )
        + "\n3dQwarp should not blur here (-blur 0 0): two runs of one head start so alike "
        "that with its default blur it stops at once and returns no warp.",
    )
    e.add_argument(
        "-final_interp",
        default="wsinc5",
        help="Kernel for the warped source; any that ffs_nwarp takes.",
    )
    e.add_argument(
        "-check",
        nargs="+",
        metavar="PROGRAM",
        choices=sorted(ENGINES),
        help="Only say where these programs are; exit 1 if one is missing. Also knows the "
        "engines of ffs_moco and ffs_allineate.",
    )
    h = p.add_argument_group("Hardware")
    add_device_arg(h)
    add_verbose_arg(h, default=1)
    return p.parse_args(argv, namespace or argparse.Namespace())


def _warp_path(args: argparse.Namespace) -> str:
    pfx = parse_prefix(args.prefix)
    stem = parse_prefix(args.warp_prefix).stem if args.warp_prefix else pfx.stem
    return f"{stem}_WARP{pfx.nifti_ext}"


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    return [parse_prefix(args.prefix).as_file()] + ([_warp_path(args)] if args.save_warp else [])


def _validate(args: argparse.Namespace) -> None:
    missing = [f for f in ("base", "source", "prefix") if getattr(args, f, None) is None]
    if missing:
        raise ValueError("missing " + ", ".join("-" + m for m in missing))


def _volume(path: str) -> tuple[torch.Tensor, dict]:
    from fastfuncstuff.processing.io import load_image

    vol, header = load_image(path)
    if vol.ndim == 4:
        if vol.shape[0] != 1:
            raise ValueError(f"{path} is a series; a warp is fitted to one volume")
        vol = vol[0]
    return vol.float(), header


def _dispatch_run(args: argparse.Namespace, device: torch.device) -> None:
    import tempfile
    from pathlib import Path

    from fastfuncstuff.io.afni import load_nifti, save_nifti

    t0 = time.time()
    base, bh = _volume(args.base)
    source, sh = _volume(args.source)
    if base.shape != source.shape or not np.allclose(bh["affine"], sh["affine"], atol=1e-3):
        raise ValueError(
            f"{args.source} is not on the grid of {args.base}; line it up first "
            "(ffs_allineate -rigid)"
        )
    if args.verb >= 1:
        print(f"ffs_util_extwarp: {args.source} -> {args.base} by {args.engine}")
    with tempfile.TemporaryDirectory(prefix="ffs_extwarp_") as tmp:
        plain = Path(tmp) / "w_WARP.nii"
        estimate_warp(
            args.engine,
            base,
            source,
            bh["affine"],
            plain,
            opts=None if args.engine_opts is None else shlex.split(args.engine_opts),
            threads=torch.get_num_threads(),
            device=device,
            verb=args.verb,
        )
        from fastfuncstuff.cli.nwarp import main as nwarp

        nwarp(
            ["-nwarp", str(plain), "-source", args.source, "-master", args.base, "-prefix",
             parse_prefix(args.prefix).as_file(), "-interp", args.final_interp, "-device",
             str(device), "-verb", "0"]
        )  # fmt: skip
        if args.save_warp:
            img = load_nifti(plain)
            save_nifti(
                np.asarray(img.dataobj, dtype=np.float32), _warp_path(args), affine=img.affine
            )
    if args.verb >= 1:
        print("  Wrote " + ", ".join(_expected_outputs(args)) + f" ({time.time() - t0:.1f}s)")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        missing = 0
        for name in args.check:
            try:
                print(f"{name}: {require(name)}")
            except ExternalToolError as exc:
                print(f"MISSING TOOL: {exc}")
                missing = 1
        return missing
    device = setup_device(args.device, tf32=REGISTRATION_TF32)
    if args.batch is not None or args.batch_run:
        run_batch_jobs(
            tool="ffs_util_extwarp",
            jobs=collect_batch_jobs(args.batch, args.batch_run),
            device=device,
            parse_line=lambda line, base: parse_args(shlex.split(line), base),
            defaults=args,
            dispatch=_dispatch_run,
            validate=_validate,
            is_nested=lambda ra: ra.batch is not None or ra.batch_run is not None,
            expected_outputs=_expected_outputs,
            skip_existing=args.batch_skip,
            verb=args.verb,
        )
        return 0
    try:
        _validate(args)
        _dispatch_run(args, device)
    except (ValueError, ExternalToolError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
