"""ffs_util_tproject — project nuisance out of 4-D runs in one pass (3dTproject).

Load the runs once and do everything there: optional percent-signal scaling per run,
then per-run removal of Legendre drift, nuisance regressors and a passband, with
censored TRs dropped before the fit. The runs come out as ONE concatenated residual
series (or one file per run with -split), each run treated independently, exactly as
a GLM's block-diagonal baseline treats it. This replaces the usual chain of
3dTstat + 3dAutomask + 3dcalc + 3dTproject/3dDeconvolve -errts + 3dTcat.

Residuals of a full task GLM are the same projection: feed its design matrix as a
nuisance block (``-ortvec X.xmat.1D design``; 3dDeconvolve ``-x1D_stop`` builds one
without fitting anything) and the output is that model's OLS residual series.

The projection is the one ffs_fc cleans with (connectivity/prep.py): 3dTproject's
passband rule bin for bin, censored TRs removed before the fit (3dTproject's
``-cenmode KILL``), and the exact FFT route for uncensored runs with a passband.

Outputs
-------
  PREFIX            residual series (float32; zero outside the mask)
  PREFIX.rNN        with -split: one file per run instead
  -save_mask FILE   the mask used (e.g. the -automask result)

Examples
--------
    ffs_util_tproject -input run1.nii.gz run2.nii.gz -polort auto \\
        -ortvec motion.1D motion -passband 0.01 0.1 -prefix clean.nii.gz
    ffs_util_tproject -input bold.nii.gz -automask -save_mask mask.nii.gz -scale \\
        -prefix resid.nii.gz
    3dDeconvolve -nodata 300 2 -polort A -num_stimts 1 -stim_times 1 ons.1D 'BLOCK(2,1)' \\
        -x1D X.xmat.1D -x1D_stop
    ffs_util_tproject -input bold.nii.gz -ortvec X.xmat.1D design -scale -automask \\
        -prefix errts.nii.gz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import add_device_arg, add_ortvec_arguments, parse_prefix


def _build_parser() -> argparse.ArgumentParser:
    p = FfsArgumentParser(
        prog="ffs_util_tproject", description=__doc__, formatter_class=FfsHelpFormatter
    )
    io = p.add_argument_group("Input / output")
    io.add_argument(
        "-input",
        nargs="+",
        required=True,
        metavar="FILE",
        help="4-D runs on one grid, concatenated in order. AFNI sub-brick selectors\n"
        "work (quote them): 'bold.nii.gz[0..119]'.",
    )
    io.add_argument("-prefix", required=True, help="Output residual series (see Outputs).")
    io.add_argument(
        "-split",
        action="store_true",
        help="Write one file per run (PREFIX.r01, PREFIX.r02, ...) instead of one\n"
        "concatenated series.",
    )
    io.add_argument("-tr", type=float, default=None, help="TR in s (default: header).")
    mk = io.add_mutually_exclusive_group()
    mk.add_argument("-mask", default=None, metavar="FILE", help="Only these voxels are processed.")
    mk.add_argument(
        "-automask",
        action="store_true",
        help="3dAutomask of the first run's mean (bit-identical to 3dAutomask).",
    )
    io.add_argument(
        "-save_mask", default=None, metavar="FILE", help="Write the mask that was used."
    )
    io.add_argument(
        "-scale",
        action="store_true",
        help="Scale each voxel to percent of its own run mean first, min(200, 100*a/mean)\n"
        "(3dDeconvolve -do_scale / afni_proc's scale block), so residuals are in\n"
        "percent signal change. Needs data with a positive baseline.",
    )
    io.add_argument(
        "-keep_mean",
        action="store_true",
        help="Add each voxel's mean back after the projection (a cleaned series on the\n"
        "original level, e.g. for viewing). Default: residuals with zero mean.",
    )

    cl = p.add_argument_group("Projection (per run, uncensored TRs only)")
    cl.add_argument(
        "-polort",
        default="auto",
        metavar="N|auto|N,N,..",
        help="Legendre drift degree per run: one N for every run, one per run\n"
        "(comma-separated), or auto = AFNI's 1 + floor(run_seconds/150).\n"
        "-1 = none (nothing removes the run means then, unless a regressor does).",
    )
    add_ortvec_arguments(cl)
    cl.add_argument(
        "-censor",
        default=None,
        metavar="FILE.1D",
        help="1 = keep, 0 = censor, one row per concatenated TR. Censored TRs are left\n"
        "out of the fit, so a spike cannot pull the drift fit.",
    )
    cl.add_argument(
        "-cenmode",
        choices=["KILL", "ZERO"],
        default="KILL",
        help="KILL: censored TRs are removed from the output (3dTproject's default).\n"
        "ZERO: they stay in place, set to 0, so the output keeps the input length.",
    )
    cl.add_argument(
        "-passband",
        nargs=2,
        type=float,
        default=None,
        metavar=("FBOT", "FTOP"),
        help="Keep FBOT..FTOP Hz: every Fourier frequency of each run outside it is\n"
        "projected out (3dTproject -passband, bin for bin). FTOP 0 = highpass only.\n"
        "Costs two dof per removed frequency.",
    )
    cl.add_argument(
        "-recipe",
        choices=["exact", "afni"],
        default="exact",
        help="exact: the projection I - A pinv(A) that 3dTproject documents.\n"
        "afni: what 3dTproject computes, its damped pseudo-inverse, which leaves part of\n"
        "the drift in when high polort and slow stopband sines are nearly collinear\n"
        "(polort >= 5 on long runs). For matching AFNI output only; slower (no FFT route).",
    )
    add_device_arg(p)
    p.add_argument("-quiet", action="store_true", help="Suppress progress output.")
    return p


def _say(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True)


def _polort_arg(text: str) -> int | list[int] | None:
    if text == "auto":
        return None
    try:
        vals = [int(v) for v in text.split(",")]
    except ValueError:
        raise ValueError(f"-polort takes N, auto or N,N,..; got {text!r}") from None
    return vals[0] if len(vals) == 1 else vals


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    verbose = not args.quiet
    try:
        return _run(args, verbose)
    except (ValueError, FileNotFoundError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2


def _run(args, verbose: bool) -> int:
    import torch

    from fastfuncstuff.cli_utils import (
        assemble_per_run_nuisance,
        collect_nuisance_blocks,
        compute_automask_from_data,
        load_and_preprocess_runs,
        run_lengths_from_starts,
        save_4d_nifti,
        setup_device,
    )
    from fastfuncstuff.connectivity.prep import build_cleaner, has_baseline
    from fastfuncstuff.design.polort import resolve_polort
    from fastfuncstuff.io.afni import load_nifti, save_nifti

    if args.passband is not None:
        fbot, ftop = args.passband
        if fbot < 0 or ftop < 0 or (ftop > 0 and ftop <= fbot):
            raise ValueError(
                f"-passband needs 0 <= FBOT < FTOP (FTOP 0 = no lowpass), got {fbot} {ftop}"
            )
    polort_arg = _polort_arg(args.polort)
    # TF32 off: the projection's accuracy is the result (see Cleaner.apply).
    device = setup_device(args.device, tf32=False)
    pre = parse_prefix(args.prefix)
    Path(pre.stem).parent.mkdir(parents=True, exist_ok=True)

    mask_arr = None
    if args.mask:
        mask_arr = np.asarray(load_nifti(args.mask).dataobj) != 0
        if mask_arr.ndim != 3:
            raise ValueError(f"-mask must be 3-D, got shape {mask_arr.shape}")
    loaded = load_and_preprocess_runs(
        args.input, tr=args.tr, mask_array=mask_arr, do_scale=False, device=device,
        verbose=verbose,
    )  # fmt: skip
    data, run_starts, n_t = loaded.data, list(loaded.run_starts), loaded.n_timepoints
    shape3 = tuple(loaded.volume_shape)
    mask_flat = loaded.mask_flat
    if mask_flat is None:
        mask_flat = np.ones(int(np.prod(shape3)), bool)
    if args.automask:
        auto = compute_automask_from_data(
            data, run_starts, shape3, mask_flat=None, dilate_extra=0, verbose=False
        )
        data = data[torch.as_tensor(auto[mask_flat], device=data.device)]
        mask_flat = auto
        _say(verbose, f"   automask: {int(auto.sum()):,} voxels")

    if args.scale:
        from fastfuncstuff.utils import scale_to_percent_signal

        if not has_baseline(data, run_starts):
            raise ValueError(
                "-scale: the input has no positive baseline (residuals, demeaned or z-scored "
                "data?), so percent change would divide by ~0"
            )
        data, _, _ = scale_to_percent_signal(
            data, run_starts, verbose=False, track_violations=False
        )

    keep = None
    if args.censor:
        from fastfuncstuff.io.afni import read_censor_1d

        keep = np.zeros(n_t, bool)
        keep[read_censor_1d(args.censor, n_expected=n_t)] = True
    run_lengths = run_lengths_from_starts(run_starts, n_t)
    polort = resolve_polort(polort_arg, run_lengths, loaded.tr, verbose=verbose, indent="   ")
    blocks = collect_nuisance_blocks(args, run_starts, n_t, verbose=verbose)
    nuis = assemble_per_run_nuisance(blocks, run_starts, n_t, polort, device=torch.device("cpu"))
    cleaner = build_cleaner(
        nuis.per_run, run_starts, n_t, keep=keep, tr=loaded.tr,
        passband=tuple(args.passband) if args.passband else None,
        method="afni" if args.recipe == "afni" else "auto",
    )  # fmt: skip
    _say(
        verbose,
        f"   {data.shape[0]:,} voxels, {cleaner.n_kept}/{n_t} TRs kept, "
        f"{cleaner.n_removed} dimensions removed, residual dof {cleaner.dof}",
    )
    resid = cleaner.apply(
        data, device=device, out_device=torch.device("cpu"), verbose=verbose,
        keep_mean=args.keep_mean,
    )  # fmt: skip

    if args.cenmode == "ZERO" and cleaner.n_kept < n_t:
        full = torch.zeros(resid.shape[0], n_t, dtype=resid.dtype)
        full[:, torch.as_tensor(np.flatnonzero(cleaner.keep))] = resid
        resid, starts = full, run_starts
    else:
        # KILL: runs whose every TR was censored drop out of the output.
        starts = cleaner.kept_run_starts

    header = loaded.nifti_header
    if args.split:
        ends = starts[1:] + [resid.shape[1]]
        for k, (a, b) in enumerate(zip(starts, ends, strict=True), 1):
            out = f"{pre.stem}.r{k:02d}{pre.nifti_ext}"
            save_4d_nifti(resid[:, a:b], out, shape3, loaded.affine, mask_flat, header)
            _say(verbose, f"   wrote {out}")
    else:
        out = f"{pre.stem}{pre.nifti_ext}"
        save_4d_nifti(resid, out, shape3, loaded.affine, mask_flat, header)
        _say(verbose, f"   wrote {out}")
    if args.save_mask:
        save_nifti(
            mask_flat.reshape(shape3).astype(np.uint8), output_path=args.save_mask,
            affine=loaded.affine, header=header,
        )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
