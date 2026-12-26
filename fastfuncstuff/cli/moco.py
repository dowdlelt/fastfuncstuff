"""CLI for GPU-accelerated motion correction (ffs_moco).

Command: ffs_moco (registered as entry point in pyproject.toml)

Usage:
    ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -1Dfile motion.1D
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import KERNEL_HELP, FfsArgumentParser, FfsHelpFormatter, suggest
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_device_arg,
    add_outlier_censor_args,
    add_verbose_arg,
    collect_batch_jobs,
    entity_path,
    entity_stem,
    parse_prefix,
    print_cli_footer,
    print_cli_header,
    print_cli_section,
    run_batch_jobs,
    setup_device,
    spinner,
)
from fastfuncstuff.processing import censor as censor_lib
from fastfuncstuff.processing.affine import (
    save_matrix_1D,
    voxel_matrix_to_dicom,
)
from fastfuncstuff.processing.ffs_moco import (
    MocoConfig,
    _blur_volume,
    afni_motion_params_batched,
    moco,
    moco_spacetime,
    resample_timeseries,
    save_maxdisp_1D,
    save_moco_1D,
    save_moco_dfile,
    to_afni_motion,
)
from fastfuncstuff.processing.io import (
    derive_prefixed_output_path,
    load_image,
    save_first_last,
    save_image,
    save_tsnr,
)
from fastfuncstuff.processing.locomoco import normalize_axis_argv, resolve_pe_axis
from fastfuncstuff.processing.motsim import (
    motsim_regressors,
    parse_motsim_spec,
)
from fastfuncstuff.processing.motsim import (
    save_1d as save_motsim_1D,
)
from fastfuncstuff.processing.prefiltered_interp import TAPS
from fastfuncstuff.processing.shiftcorr import (
    ShiftEstimate,
    apply_shift,
    axis_to_dim,
    estimate_shifts,
    fold_partition_into_matrices,
    load_shift_table,
    partition_correction_matrices,
    save_shift_tables,
    shift_table_paths,
)
from fastfuncstuff.utils import REGISTRATION_TF32

# Sentinel for `-save_mean` / `-save_max` / `-save_min` given with no value:
# derive the path from -prefix.
_MEAN_FROM_PREFIX = "\x00from_prefix"

# Temporal reductions of the corrected series, in the order they are written.
# max/min exist for coverage, not contrast: motion carries edge voxels out of the
# FoV, where the resampler writes 0, so the max over time is the union of what
# was ever imaged (the most complete alignment target) and the min is the
# intersection (0 wherever ANY volume lost the voxel — an exact "analysable
# everywhere" mask). Both compose down a chain of maxes/mins; a mean does not.
_TEMPORAL_REDUCTIONS: tuple[tuple[str, str], ...] = (
    ("save_mean", "mean"),
    ("save_max", "max"),
    ("save_min", "min"),
    ("save_median", "median"),
)

# Sentinel for `-save_weight` given with no value: derive the paths from -prefix.
_WEIGHT_FROM_PREFIX = "\x00weight_from_prefix"


def _echo_reduction(value: str, which: str, echo: int) -> str:
    """Echo ``echo``'s copy of an explicit reduction path, entity before the
    reduction suffix: ``run_mean.nii.zst`` -> ``run.echo-2_mean.nii.zst``."""
    p = parse_prefix(value)
    tail = f"_{which}"
    if p.stem.endswith(tail):
        return entity_stem(p.stem[: -len(tail)], echo=echo) + tail + p.nifti_ext
    return entity_path(p.as_file(), echo=echo)


def _sibling(path: str, prefix: str) -> str:
    """Return ``path`` with ``prefix`` prepended to its basename (dir preserved)."""
    import os

    d, base = os.path.split(path)
    return os.path.join(d, prefix + base)


def _run_estimation(args, data, config, header_info, base_vol, input_file, verb):
    """Dispatch to slice-timing-aware moco (space-time) or plain moco.

    When -tpattern is given, resolve the TR (flag > JSON RepetitionTime > header)
    and run the alternating joint slice-timing + motion estimator; otherwise the
    standard estimator. -engine hands the estimate to another program.
    """
    if args.engine != "ffs":
        return _external_estimation(args, data, config, header_info, base_vol, verb)
    if config.slice_times is None:
        return moco(data, config, header_info=header_info, base_vol=base_vol)

    tr = config.st_tr
    if tr is None and args.tpattern.endswith(".json"):
        import json

        jdata = json.loads(Path(args.tpattern).read_text())
        if "RepetitionTime" in jdata:
            tr = float(jdata["RepetitionTime"])
    if tr is None:
        from fastfuncstuff.io.afni import get_tr_from_file

        hdr_tr = get_tr_from_file(input_file)
        if hdr_tr and hdr_tr > 0:
            tr = hdr_tr
    if tr is None:
        print(
            "Error: -tpattern needs a TR; none in JSON/header, pass -TR.",
            file=sys.stderr,
        )
        sys.exit(1)

    from dataclasses import replace as _replace

    if config.st_tr != tr:
        config = _replace(config, st_tr=tr)
    if verb >= 1:
        print(f"Slice-timing-aware moco: {len(config.slice_times)} slices, TR={tr:.4f}s")
    return moco_spacetime(data, config, header_info=header_info, base_vol=base_vol)


def _external_estimation(args, data, config, header_info, base_vol, verb):
    """-engine: another program finds the motion, everything after that is ours."""
    from fastfuncstuff.external import estimate_motion
    from fastfuncstuff.processing.ffs_moco import moco_from_matrices

    mats = estimate_motion(
        args.engine,
        data,
        header_info["affine"],
        config.base_index if base_vol is None else base_vol,
        threads=torch.get_num_threads(),
        twopass=args.twopass,
        opts=None if args.engine_opts is None else shlex.split(args.engine_opts),
        verb=verb,
    )
    return moco_from_matrices(data, config, mats, header_info, base_vol)


# What shapes our own estimate and has no counterpart in another program's
_ENGINE_CANNOT = (
    "tpattern", "cost", "reweight", "blur", "slice_lowpass", "automask", "weight_automask",
    "save_weight", "iterfile", "interp", "maxiter", "dxy_thresh", "dph_thresh", "fast",
    "workhard", "chain_init", "stack",
)  # fmt: skip


def engine_clashes(args: argparse.Namespace) -> list[str]:
    """Options set here that -engine's program cannot honour."""
    defaults = vars(parse_args([]))
    return [k for k in _ENGINE_CANNOT if getattr(args, k, None) != defaults.get(k)]


def _validate_engine_args(args: argparse.Namespace) -> None:
    if args.engine == "ffs":
        if args.engine_opts:
            sys.exit("Error: -engine_opts is for -engine 3dvolreg or niimath.")
        return
    from fastfuncstuff.external import ExternalToolError, require

    clash = engine_clashes(args)
    if clash:
        sys.exit(
            f"Error: -engine {args.engine} estimates the motion itself, so these cannot apply: "
            + ", ".join(f"-{k}" for k in clash)
            + ". Its own options go in -engine_opts."
        )
    try:
        require(args.engine)
    except ExternalToolError as exc:
        sys.exit(f"Error: {exc}")


def parse_args(
    argv: list[str] | None = None, namespace: argparse.Namespace | None = None
) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = FfsArgumentParser(
        prog="ffs_moco",
        description="GPU-accelerated motion correction for fMRI/fNIRS timeseries "
        "(inspired by 3dvolreg)",
        epilog="""Examples:
  # Standard motion correction:
  ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -1Dfile motion.1D

  # With affine matrix output:
  ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -1Dmatrix_save mat.aff12.1D

  # Use LPA cost function:
  ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -cost lpa

  # Two-pass with base volume 10:
  ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -base 10 -twopass

  # Multi-echo: estimate from echo 1, apply to all echoes (writes e1_/e2_/e3_):
  ffs_moco -input e1.nii.gz e2.nii.gz e3.nii.gz -reg_echo 1 -prefix mc.nii.gz

  # Estimate from the cross-echo mean instead:
  ffs_moco -input e?.nii.gz -reg_echo mean -prefix mc.nii.gz -1Dfile motion.1D

  # Multi-echo 3-D EPI: strip the TE-dependent partition-axis shift first, then
  # motion-correct, in one resample; save the per-echo TOTAL transforms:
  ffs_moco -input e1.nii.gz e2.nii.gz e3.nii.gz -reg_echo 1 -prefix mc.nii.gz \\
      -me_3depi -axis IS -echo_times 7.61 21.71 35.81 -shift_ordering ascending \\
      -1Dfile motion.1D -1Dfile_shiftcorr motion_shiftcorr.1D \\
      -1Dmatrix_shiftcorr mat_shiftcorr.aff12.1D -save_shifts mc

  # Drop the first 4 and last 2 volumes of every input:
  ffs_moco -input epi.nii.gz -prefix epi_mc.nii.gz -skip_first 4 -skip_last 2
""",
        formatter_class=FfsHelpFormatter,
    )

    # --- Input/Output ---
    io_group = parser.add_argument_group("Input/Output")
    io_group.add_argument(
        "-input",
        nargs="+",
        dest="input_file",
        metavar="FILE",
        help="4D timeseries (.nii/.nii.gz) [required unless -batch]. Pass several "
        "files (one per echo, in echo order) together with -reg_echo for "
        "multi-echo registration: motion is estimated once and applied to "
        "every echo.",
    )
    io_group.add_argument(
        "-stack",
        nargs="+",
        metavar="FILE",
        help="Cross-run alignment: a BASE image followed by one or more SOURCE "
        "images (3D, e.g. run means). They are stacked as one short series, "
        "registered to the base (volume 0) like any moco run, and each source's "
        "matrix is written to -stack_matrices in the ffs_allineate -1Dmatrix_save "
        "form, so it drops into an allineate cross-run step. A source on another "
        "grid is first moved onto the base grid through its header (wsinc5); that "
        "is the identity in scanner space, so its matrix still maps base to the "
        "ORIGINAL source. Replaces -input / -base / -prefix / -1Dmatrix_save; the "
        "estimation options (-twopass, -interp, -automask, ...) apply as usual.",
    )
    io_group.add_argument(
        "-stack_matrices",
        nargs="+",
        metavar="FILE",
        help="-stack: one .aff12.1D per SOURCE, in order (required with -stack).",
    )
    io_group.add_argument(
        "-stack_aligned",
        nargs="+",
        metavar="FILE",
        help="-stack: optionally one aligned 3D image per SOURCE, on the base grid.",
    )
    add_batch_args(
        io_group,
        tool="ffs_moco",
        what="motion corrections",
        example="-input a.nii -base 0 -prefix a_mc.nii -dfile a.1D",
        skip_note="-prefix / -save_mean / -1Dfile / -1Dmatrix_save / -dfile / "
        "-maxdisp1D / -iterfile / QC flags",
    )
    io_group.add_argument(
        "-reg_echo",
        "-reg-echo",
        dest="reg_echo",
        default=None,
        metavar="N|mean",
        help="Multi-echo: which echo drives the estimation. An integer N "
        "(1-based) estimates motion from that echo; 'mean' estimates from the "
        "per-timepoint mean across echoes. The transforms are then applied to "
        "every echo. Required when more than one -input file is given.",
    )
    io_group.add_argument(
        "-prefix",
        default=None,
        help="Output prefix for the corrected timeseries. Omit to skip writing "
        "it (e.g. when you only want motion params or -save_mean). With "
        "multiple echoes each output gets a .echo-N entity (out.echo-1.nii.gz, ...).",
    )
    io_group.add_argument(
        "-phase",
        nargs="+",
        default=None,
        metavar="PHASE",
        help="UNWRAPPED phase, one series per -input echo (same grid, same order). Motion is"
        " still estimated from the magnitude alone; each phase is resampled with exactly the"
        " matrices its magnitude echo gets (with -me_3depi, including that echo's partition"
        " shift -- it moves the complex image) and written next to it as {prefix}.part-phase"
        " ({prefix}.echo-N.part-phase for multi-echo). Wrapped phase must never be interpolated, so a"
        " wrapped or raw-scanner input is refused before the registration runs. Needs"
        " -prefix; -phase_units hz also needs -echo_times (the wrap period is 1000/TE Hz).",
    )
    io_group.add_argument(
        "-phase_units",
        choices=("hz", "rad"),
        default="hz",
        help="[-phase] hz (a field map, e.g. ffs_medic -save_unwrapped_phase) or rad"
        " (unwrapped radians, e.g. ROMEO; TE-free check, period 2 pi).",
    )
    io_group.add_argument(
        "-base",
        default="0",
        help="Base volume index (default: 0), or path to external 3D file. "
        "The index is into the series after -skip_first/-skip_last trimming.",
    )
    io_group.add_argument(
        "-skip_first",
        "-skip-first",
        dest="skip_first",
        type=int,
        default=0,
        help="Drop this many volumes from the start of every input before "
        "registration (default: 0). Alternative to a [n..$] sub-brick selector "
        "for globbed multi-echo inputs.",
    )
    io_group.add_argument(
        "-skip_last",
        "-skip-last",
        dest="skip_last",
        type=int,
        default=0,
        help="Drop this many volumes from the end of every input (default: 0).",
    )

    # --- Method ---
    method_group = parser.add_argument_group("Method")
    method_group.add_argument(
        "-cost",
        choices=["wls", "lpa", "quad"],
        default="wls",
        help="Cost function: wls=weighted least squares "
        "(default), lpa=local Pearson absolute, quad=quadrature phase",
    )
    method_group.add_argument(
        "-maxiter",
        type=int,
        default=23,
        help="Max GN iterations per volume (default: 23, matches 3dvolreg)",
    )
    method_group.add_argument(
        "-dxy_thresh",
        type=float,
        default=0.01,
        help="Translation convergence threshold in voxels (default: 0.01, matches 3dvolreg -x_thresh)",
    )
    method_group.add_argument(
        "-dph_thresh",
        type=float,
        default=0.02,
        help="Rotation convergence threshold in degrees (default: 0.02, matches 3dvolreg -rot_thresh)",
    )
    method_group.add_argument("-twopass", action="store_true", help="Coarse blur + fine pass")
    method_group.add_argument(
        "-chain_init",
        dest="chain_init",
        action="store_true",
        help="Warm-start each volume's estimate from the previous volume. "
        "Faster but tends to under-detect TR-to-TR motion; off by default so "
        "every volume is estimated independently (matches 3dvolreg sensitivity).",
    )
    # Deprecated no-ops: chaining is now off by default.
    method_group.add_argument(
        # -nochain has no separator, so FfsArgumentParser cannot derive it.
        "-no_chain",
        "-nochain",
        dest="no_chain",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    method_group.add_argument("-automask", action="store_true", help="Use automask for weighting")
    method_group.add_argument(
        "-weight_automask",
        action="store_true",
        help="Use automask × continuous weight (tight mask + quality weighting)",
    )
    method_group.add_argument(
        "-blur",
        type=float,
        default=0.0,
        help=(
            "EXPERIMENTAL. Estimation-only Gaussian FWHM, in voxels (default: 0). On "
            "simulated truth it made the motion parameters more accurate; on real runs "
            "it did not improve the corrected data (slightly more motion-locked "
            "variance). See docs/moco.md. The output is never blurred."
        ),
    )
    method_group.add_argument(
        "-slice_lowpass",
        type=float,
        default=None,
        metavar="SIGMA",
        help=(
            "EXPERIMENTAL. Estimation-only Gaussian along the slice axis (k), sigma in "
            "slices (default: 0; 1.0 with -interp fourier). Same finding as -blur: "
            "better parameters on simulated truth, no real-data benefit. See "
            "docs/moco.md."
        ),
    )
    method_group.add_argument(
        "-fast",
        action="store_true",
        help="Fast mode: fixed iterations, no convergence check (runs exactly -maxiter)",
    )
    method_group.add_argument(
        "-workhard",
        action="store_true",
        help="Spend the speed on accuracy: 5x stricter convergence thresholds "
        "and double the max iterations. Useful for high-motion or demanding runs.",
    )
    method_group.add_argument(
        "-no_compile",
        dest="no_compile",
        action="store_true",
        help="Disable torch.compile for hot path (default: compile on CUDA)",
    )

    # --- Reweight (data-driven weight refinement) ---
    rw_group = parser.add_argument_group("Reweight")
    rw_group.add_argument(
        "-reweight",
        action="store_true",
        help="Pre-pass that softly downweights regions whose residual improves less "
        "than the brain-wide trend under an initial whole-head alignment. Like "
        "-twopass, it looks at the data first, then reruns estimation with the "
        "refined weight.",
    )
    rw_group.add_argument(
        "-reweight_tolerance",
        "-reweight-tolerance",
        dest="reweight_tolerance",
        type=float,
        default=1.1,
        help="Leave a region unchanged when its post/pre residual ratio is no "
        "more than this multiple of the brain-wide ratio; larger values are "
        "more conservative (default: 1.1; must be >= 1).",
    )
    rw_group.add_argument(
        "-save_weight",
        "-save-weight",
        dest="save_weight",
        nargs="?",
        const=_WEIGHT_FROM_PREFIX,
        default=None,
        metavar="PREFIX",
        help="Save the original weight, the soft reweighted weight, and a binary "
        "map of downweighted voxels. With no value, derives the paths "
        "from -prefix.",
    )

    # --- Interpolation ---
    interp_group = parser.add_argument_group("Interpolation")
    interp_group.add_argument(
        "-interp",
        choices=["linear", "cubic", "quintic", "heptic", "wsinc5", "fourier", "fourier3d"],
        default="heptic",
        help=(
            "During estimation (default: heptic, as 3dvolreg).\n"
            "fourier / fourier3d (EXPERIMENTAL): shift rows by an FFT phase ramp, exact "
            "only for band-limited data. Magnitude images are not band-limited, and on "
            "real runs neither mode improved the corrected data. See docs/moco.md.\n"
            "Paths without the shear estimator (-cost lpa/quad, -no_shear, -chain_init "
            "on CUDA) use heptic for the Fourier modes, and say so."
        ),
    )
    interp_group.add_argument(
        "-final",
        choices=[
            "linear",
            "cubic",
            "quintic",
            "heptic",
            "wsinc5",
            *TAPS,
            "fourier",
            "fourier3d",
        ],
        default="wsinc5",
        dest="final_interp",
        help=(
            "For the output (default: wsinc5). On real runs the Fourier modes "
            "(EXPERIMENTAL) left 3-4%% more motion-locked variance than wsinc5. " + KERNEL_HELP
        ),
    )
    interp_group.add_argument(
        "-no_shear",
        dest="no_shear",
        action="store_true",
        help="Disable shear-based rigid resampling for the final pass "
        "(AFNI THD_rota_vol method); use the general affine resampler instead.",
    )

    st_group = parser.add_argument_group("Slice timing (space-time realignment)")
    st_group.add_argument(
        "-tpattern",
        default=None,
        help="Per-slice acquisition timing (text: one time/line in seconds, or "
        "BIDS JSON with SliceTiming). Enables slice-timing-AWARE motion "
        "correction: motion is estimated on data with the slice-timing-vs-BOLD "
        "confound removed (reduces stimulus-correlated motion), and the aligned "
        "output applies motion+slice-timing in one interpolation. Requires a TR.",
    )
    st_group.add_argument(
        "-TR",
        type=float,
        default=None,
        help="Repetition time (seconds) for -tpattern; read from the NIfTI "
        "header (or JSON RepetitionTime) when omitted.",
    )
    st_group.add_argument(
        "-tzero",
        type=float,
        default=None,
        help="Reference time within the TR to align slices to (seconds). "
        "Default: mean of slice times.",
    )
    st_group.add_argument(
        "-tinterp",
        choices=["linear", "cubic", "wsinc5", "wsinc9"],
        default="cubic",
        help="Temporal interpolation kernel for -tpattern (default cubic).",
    )
    st_group.add_argument(
        "-st_iters",
        "-st-iters",
        type=int,
        default=2,
        dest="st_iters",
        help="Space-time outer refinement iterations (default 2; 1 == "
        "tshift-then-moco, each extra iter re-estimates motion on freshly "
        "joint-corrected data).",
    )

    sc_group = parser.add_argument_group(
        "Multi-echo 3-D EPI partition-axis shift correction (-me_3depi)"
    )
    sc_group.add_argument(
        "-me_3depi",
        "-me-3depi",
        dest="me_3depi",
        action="store_true",
        help="Before estimating motion, remove the TE-dependent apparent shift along "
        "the partition (slow phase-encode) axis that a frequency drift over the 3-D "
        "shot produces. It is a DIFFERENT shift for every echo, which is exactly what "
        "one-pose-for-all-echoes multi-echo moco cannot represent, and a bulk "
        "translation that would confuse ffs_locomoco downstream. Estimated per volume "
        "by whole-volume inter-echo cross-correlation, then FOLDED into each echo's "
        "motion matrix so the data is still resampled only once. Needs -axis and "
        "several -input echoes.",
    )
    sc_group.add_argument(
        "-axis",
        default=None,
        help="Partition (slow phase-encode) axis for -me_3depi: a direction code "
        "AP/PA/LR/RL/IS/SI or an axis letter x/y/z (i/j/k).",
    )
    sc_group.add_argument(
        "-echo_times",
        "-echo-times",
        dest="echo_times",
        nargs="+",
        type=float,
        default=None,
        help="Echo times in MILLISECONDS, one per -input echo. Enables the TE "
        "regression: the shift is fit as a line in TE per volume and applied through "
        "the origin, so echo 1 is corrected too and only the echo-COMMON offset (the "
        "fit's intercept) is left for rigid motion correction. Without it, the raw "
        "cumulative shifts are applied and echo 1 is the fixed reference.",
    )
    sc_group.add_argument(
        "-shift_ordering",
        "-shift-ordering",
        dest="shift_ordering",
        choices=["ascending", "descending", "unknown"],
        default="unknown",
        help="Partition view ordering. A known ordering fixes the sign of the drift "
        "and halves the search — but over a timeseries respiration swings the frequency "
        "BOTH ways, and a constrained range pins every volume that wanted the other sign "
        "at exactly zero. Leave this at 'unknown' unless you know the drift is "
        "one-directional.",
    )
    sc_group.add_argument(
        "-shift_max",
        "-shift-max",
        dest="shift_max",
        type=float,
        default=5.0,
        help="Shift search half-range in voxels.",
    )
    sc_group.add_argument(
        "-corr_extent",
        "-corr-extent",
        dest="corr_extent",
        choices=["full", "inner_half"],
        default="full",
        help="Which voxels the inter-echo correlation sees. 'full' uses the whole "
        "volume, tapering only the outermost few partitions a trial shift fills with "
        "replicated content; 'inner_half' is the reference script's central-half crop "
        "(which assumes the anatomy is centred on the partition axis).",
    )
    sc_group.add_argument(
        "-shift_weight",
        "-shift-weight",
        dest="shift_weight",
        choices=["none", "signal"],
        default="none",
        help="Voxel weighting for the correlation. 'none' is a plain Pearson r over "
        "the whole volume and is enough here because the patch IS the volume; "
        "'signal' softly weights by mean echo-1 intensity.",
    )
    sc_group.add_argument(
        "-shift_table",
        default=None,
        metavar="FILE",
        help="Use these per-echo partition shifts [voxels; rows = volumes after "
        "-skip_first/-skip_last, cols = echoes] instead of estimating them by "
        "inter-echo cross-correlation. ffs_phase_unwrap -save_partition_shift writes "
        "one from the phase echo-slope, which needs no image registration; a "
        "-save_shifts _shifts_applied.1D from an earlier run also works.",
    )
    sc_group.add_argument(
        "-stretch_table",
        default=None,
        metavar="FILE",
        help="With -shift_table: a matching table of per-echo partition STRETCH [voxels "
        "per voxel, about the slab centre], so the correction is shift + stretch along "
        "the partition axis only (a breathing field's gradient changes at different "
        "rates across the head). Written by ffs_phase_unwrap -save_partition_stretch. "
        "Motion stays rigid; this is folded into each echo's matrices like the shift.",
    )
    sc_group.add_argument(
        "-save_shifts",
        "-save-shifts",
        dest="save_shifts",
        default=None,
        help="Stem for the -me_3depi shift/QC tables: {stem}_shifts_xcorr.1D, "
        "_shifts_applied.1D, _corr.1D and (with -echo_times) _te_fit.1D.",
    )

    # --- SS-SI VASO ---
    vaso_group = parser.add_argument_group(
        "SS-SI VASO (interleaved nulled / BOLD)",
        "With -vaso the input is one interleaved VASO run. It is trimmed, split into "
        "its nulled and BOLD streams, each stream is motion-corrected against its own "
        "contrast, BOLD is shifted in time onto the nulled acquisition times, and "
        "VASO = nulled / BOLD (LN_BOCO's rule). -prefix is required; from it come "
        "{stem}_null / _bold / _vaso (+ mean_ of each), {stem}_null_motion.1D, "
        "{stem}_bold_motion.1D (BOLD's own times), {stem}_bold_motion_aligned.1D, "
        "{stem}_motion_compare.tsv, and a .json sidecar per series carrying the pair "
        "TR and the discarded-volume count. Trailing noise-map volumes (signal below half "
        "the image level) are detected and dropped. An input named *_cbv.* turns -vaso on "
        "unless -no_vaso is given.",
    )
    vaso_group.add_argument("-vaso", action="store_true", help="Process an SS-SI VASO run.")
    vaso_group.add_argument(
        "-no_vaso",
        action="store_true",
        help="Treat a *_cbv input as an ordinary series (no VASO split).",
    )
    vaso_group.add_argument(
        "-pair_tr",
        type=float,
        default=None,
        metavar="SEC",
        help="Time from one nulled volume to the next, in seconds (required). Not "
        "taken from the header: 3-D VASO headers hold a shot or volume TR. This "
        "becomes the TR of every output series.",
    )
    vaso_group.add_argument(
        "-vaso_delay",
        type=float,
        default=None,
        metavar="SEC",
        help="Time from a nulled readout to its BOLD readout, in seconds. For "
        "back-to-back 3-D readouts this is the volume TR. Default: pair_tr / 2, "
        "the assumption the LayNii pipeline (3dUpsample -n 2 and a one-sample "
        "shift) makes; set it whenever the protocol says otherwise.",
    )
    vaso_group.add_argument(
        "-vaso_first",
        choices=("nulled", "bold"),
        default="nulled",
        help="Contrast of raw volume 0. A check warns when the stream called nulled "
        "is brighter than the BOLD one, the signature of the wrong parity.",
    )
    vaso_group.add_argument(
        "-vaso_trim",
        default="4",
        metavar="N|auto",
        help="Raw volumes dropped from the start (non-steady state). 'auto' drops "
        "until both streams' brain means stay within 1%% of their level. If the "
        "trim leaves a BOLD volume first, one more is dropped so pairs start on "
        "a nulled volume. Inputs are never modified.",
    )
    vaso_group.add_argument(
        "-vaso_tinterp",
        default="heptic",
        choices=("linear", "cubic", "quintic", "heptic", "wsinc5", "wsinc9", "fourier"),
        help="Temporal kernel for the BOLD shift. heptic is the 7th-order Lagrange "
        "interpolant 3dUpsample uses.",
    )
    vaso_group.add_argument(
        "-vaso_upsample",
        type=int,
        default=1,
        metavar="N",
        help="Write the outputs on a grid N times denser than the pair TR (TR = "
        "pair_tr / N), as LayNii pipelines do with 3dUpsample -n 2. The extra "
        "points are interpolated, not measured: they add no bandwidth, and they "
        "correlate neighbouring residuals in a GLM. Off (1) by default.",
    )
    vaso_group.add_argument(
        "-vaso_save_unshifted",
        action="store_true",
        help="Also write the motion-corrected BOLD at its own acquisition times "
        "({stem}_bold_unshifted).",
    )

    # --- Output files ---
    out_group = parser.add_argument_group("Output files")
    out_group.add_argument("-1Dfile", default=None, help="Save 6-column motion parameters (.1D)")
    out_group.add_argument("-1Dmatrix_save", default=None, help="Save affine matrices (.aff12.1D)")
    out_group.add_argument(
        "-1Dfile_shiftcorr",
        "-1Dfile-shiftcorr",
        dest="onedfile_shiftcorr",
        default=None,
        help="-me_3depi: save the TOTAL per-echo motion parameters — rigid motion "
        "WITH that echo's partition-axis shift folded in — one 6-column .1D per echo,"
        " named PREFIX.echo-N.1D. Unlike -1Dfile (one shared rigid pose) these differ across "
        "echoes, which is the whole point.",
    )
    out_group.add_argument(
        "-1Dmatrix_shiftcorr",
        "-1Dmatrix-shiftcorr",
        dest="onedmatrix_shiftcorr",
        default=None,
        help="-me_3depi: the same total per-echo transforms as affine matrices, one "
        "PREFIX.echo-N.aff12.1D per echo. These are exactly the matrices the "
        "resampler used.",
    )
    out_group.add_argument(
        "-dfile",
        default=None,
        help="Save 9-column diagnostic file. With -reg_echo mean the final RMS "
        "column is 0 (no single echo to measure against); with -reg_echo N it "
        "reports echo N.",
    )
    out_group.add_argument("-maxdisp1D", default=None, help="Save max displacement per volume")
    out_group.add_argument("-iterfile", default=None, help="Save iterations per volume (.1D)")
    out_group.add_argument(
        "-save_mean",
        nargs="?",
        const=_MEAN_FROM_PREFIX,
        default=None,
        metavar="PREFIX",
        help="Save the temporal mean of the corrected series. With no value, "
        "derives mean_{prefix} from -prefix (legacy behavior); give a PREFIX to "
        "write it there (and you may then omit -prefix to skip the full series).",
    )
    out_group.add_argument(
        "-save_max",
        "-save-max",
        dest="save_max",
        nargs="?",
        const=_MEAN_FROM_PREFIX,
        default=None,
        metavar="PREFIX",
        help="Save the temporal MAX of the corrected series (max_{prefix} with no "
        "value). Voxels that motion carried outside the FoV are 0 in the volumes "
        "that lost them, so the max is the union of everything ever imaged — a "
        "fuller alignment target than the mean, which dims those edges.",
    )
    out_group.add_argument(
        "-save_min",
        "-save-min",
        dest="save_min",
        nargs="?",
        const=_MEAN_FROM_PREFIX,
        default=None,
        metavar="PREFIX",
        help="Save the temporal MIN of the corrected series (min_{prefix} with no "
        "value): 0 wherever ANY volume lost the voxel, so >0 is exactly the region "
        "with complete data for every timepoint.",
    )
    out_group.add_argument(
        "-save_median",
        dest="save_median",
        nargs="?",
        const=_MEAN_FROM_PREFIX,
        default=None,
        metavar="PREFIX",
        help="Save the temporal MEDIAN of the corrected series (median_{prefix} "
        "with no value): like the mean, but a few spiking or badly corrected "
        "volumes do not move it.",
    )
    # --- MotSim nuisance regressors ---
    ms_group = parser.add_argument_group("MotSim regressors (Patriat et al. 2017)")
    suggest(
        ms_group.add_argument(
            "-motsim",
            nargs="?",
            const="both,12",
            default=None,
            metavar="MODE[,N]",
            help="Estimate motion-simulation nuisance regressors in-line and write "
            "them as a .1D. MODE is forward|backward|both; N is a PC count, or a "
            "fraction in (0,1) asking for that much of the simulated series' "
            "variance. Bare -motsim means both,12, the paper's 12Both. This is the "
            "right place to compute them: the base volume and the per-volume "
            "matrices are already here, and 'backward' re-registers the simulated "
            "series under THIS run's settings, so it measures the residual of the "
            "correction that actually ran. 'forward' skips that second pass and "
            "costs almost nothing.",
        ),
        ("both,12", "both,24", "both,0.95", "forward,12", "forward,0.95", "backward,12"),
    )
    ms_group.add_argument(
        "-motsim_1D",
        "-motsim-1D",
        dest="motsim_1D",
        default=None,
        metavar="OUT.1D",
        help="Where to write the MotSim regressors. Derived from -prefix "
        "({prefix}_motsim.1D) when omitted.",
    )
    ms_group.add_argument(
        "-motsim_mask",
        "-motsim-mask",
        dest="motsim_mask",
        default=None,
        metavar="MASK.nii.gz",
        help="Brain mask for the MotSim PCA. An automask of the base is used "
        "otherwise. Either way it is dilated 2 voxels outward, because the "
        "improvement over the plain motion parameters lives at the brain edge.",
    )

    out_group.add_argument(
        "-save_first_last",
        "-save-first-last",
        dest="save_first_last",
        action="store_true",
        help="Save the first & last corrected volumes as one switchable file "
        "firstlast_{prefix} — flip between them in a viewer to see how well the "
        "correction worked. Requires -prefix (used to name the file).",
    )
    out_group.add_argument(
        "-save_first_last_diff",
        "-save-first-last-diff",
        dest="save_first_last_diff",
        action="store_true",
        help="Like -save_first_last but the file also carries a third volume, the "
        "difference (last - first): firstlastdiff_{prefix}. Written separately so "
        "the signed difference keeps its own scale.",
    )
    out_group.add_argument(
        "-save_tsnr",
        "-save-tsnr",
        dest="save_tsnr",
        action="store_true",
        help="Save a temporal-SNR map (temporal mean / temporal std) of the "
        "corrected series as tsnr_{prefix} — a QC map of where the correction "
        "left clean signal. Requires -prefix (used to name the file).",
    )
    out_group.add_argument(
        "-save_initial",
        "-save-initial",
        dest="save_initial",
        action="store_true",
        help="Also emit the requested QC files (first/last, diff, tSNR) for the "
        "ORIGINAL uncorrected data (e.g. firstlast_initial_{prefix}, "
        "tsnr_initial_{prefix}), for a before/after comparison. Defaults to plain "
        "first/last when no other QC flag is given.",
    )

    # --- Censoring ---
    cen_group = parser.add_argument_group(
        "Censoring",
        "Per-TR traces and an AFNI-style censor file (1=keep, 0=censor), computed "
        "here because the motion and the raw series are both in memory. Matches "
        "afni_proc.py: motion = 1d_tool.py -censor_motion, outliers = 3dToutcount.",
    )
    cen_group.add_argument(
        "-enorm",
        default=None,
        metavar="FILE.1D",
        help="Save the Euclidean norm of the per-TR motion derivative (AFNI enorm; "
        "degrees and mm summed as-is).",
    )
    cen_group.add_argument(
        "-fd",
        default=None,
        metavar="FILE.1D",
        help="Save framewise displacement (Power 2012: rotations as arc length on a 50 mm sphere).",
    )
    cen_group.add_argument(
        "-outcount",
        default=None,
        metavar="FILE.1D",
        help="Save the per-TR outlier fraction of the input series (3dToutcount "
        "-automask -fraction -legendre; see ffs_util_outcount). Multi-echo counts "
        "the registration source (-reg_echo).",
    )
    cen_group.add_argument(
        "-censor_motion",
        nargs="?",
        const=censor_lib.DEFAULT_MOTION_LIMIT,
        type=float,
        default=None,
        metavar="L",
        help="Censor TRs whose motion trace exceeds L (afni_proc "
        f"-regress_censor_motion). Bare flag = {censor_lib.DEFAULT_MOTION_LIMIT}.",
    )
    cen_group.add_argument(
        "-censor_metric",
        choices=censor_lib.MOTION_METRICS,
        default="enorm",
        help="Trace that -censor_motion thresholds.",
    )
    cen_group.add_argument(
        "-censor_prev",
        choices=("yes", "no"),
        default="yes",
        help="Also censor the TR before each motion-censored one (afni_proc "
        "-regress_censor_prev): a backward difference spans both volumes.",
    )
    cen_group.add_argument(
        "-censor_first_trs",
        type=int,
        default=0,
        metavar="N",
        help="With -censor_motion, also censor the first N TRs (afni_proc "
        "-regress_censor_first_trs).",
    )
    add_outlier_censor_args(cen_group)
    cen_group.add_argument(
        "-censor",
        default=None,
        metavar="FILE.1D",
        help="Write the combined keep mask (product of the motion and outlier "
        "masks). Feed it to ffs_reml -censor, or to any -ortvec tool as "
        "FILE.1D:spikes.",
    )

    # --- RF spikes ---
    from fastfuncstuff.processing import spikehunt as spike_lib

    spk_group = parser.add_argument_group(
        "RF spikes",
        "k-space (radio-frequency) spikes found in the 2D spectrum of each slice "
        "of the raw magnitude series, before estimation; see ffs_util_spikehunt. "
        "Single-echo only for now.",
    )
    spk_group.add_argument(
        "-spikehunt",
        choices=("none", "detect", "clean"),
        default="none",
        help="detect: report hit slices with volume and acquisition time (slice "
        "timing from -tpattern or the JSON sidecar) and write PREFIX_spikes.tsv. "
        "clean: also repair them (temporal interpolation of the spike's outlier "
        "k-points; ffs_util_spikehunt -repair) before motion estimation, so the "
        "estimate and every output see the repaired series. Costs one FFT pass "
        "over the series (~3 s on CPU for 48 x 74 x 60 x 219, ~1 s on a GPU).",
    )
    spk_group.add_argument(
        "-spikeplot",
        choices=("no", "yes"),
        default="no",
        help="With -spikehunt: write PREFIX_spikehunt.png (score heatmap, timing "
        "within the TR, worst hits before/after).",
    )
    spk_group.add_argument(
        "-spike_thresh",
        type=float,
        default=spike_lib.DEFAULT_THRESHOLD,
        help="With -spikehunt: candidate threshold on the slice-normalised score; "
        "candidates must also pass the k-space point check (ffs_util_spikehunt "
        "-thresh / -point_frac).",
    )

    eng_group = parser.add_argument_group("Another program's estimate")
    eng_group.add_argument(
        "-engine",
        choices=("ffs", "3dvolreg", "niimath"),
        default="ffs",
        help="Which program estimates the motion. 3dvolreg and niimath only estimate: the "
        "series is still resampled here (-final_interp), and every output of this tool keeps "
        "its name and meaning. They run on the CPU whatever -device says. 3dvolreg uses one "
        "core, so give a batch of runs -batch_jobs auto.",
    )
    eng_group.add_argument(
        "-engine_opts",
        default=None,
        metavar="'OPTS'",
        help="Options in the engine's own words, as one string with an = sign, e.g. "
        "-engine 3dvolreg -engine_opts='-heptic -maxite 40' (-heptic is what it gets without "
        "this). -twopass is passed on to 3dvolreg; our other estimation options are refused.",
    )

    # --- Hardware ---
    from fastfuncstuff.qc.record import add_qc_args

    add_qc_args(parser)

    hw_group = parser.add_argument_group("Hardware")
    add_device_arg(
        hw_group,
        extra="On Apple Silicon, MPS is routed to CPU because CPU beats Metal on this tool.",
    )
    add_verbose_arg(hw_group, default=1)
    hw_group.add_argument(
        "-debug_memory",
        action="store_true",
        help="Print VRAM usage vs. prediction after registration and resampling loops",
    )

    # `-axis -k` looks like an option flag to argparse; rewrite the axis token.
    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(
        normalize_axis_argv(list(argv), {"-axis"}), namespace or argparse.Namespace()
    )
    return args


def _select_device(arg_device: str | None, verb: int = 1) -> torch.device:
    """Resolve the -device flag (or auto-detect); route MPS to CPU per _MPS_CPU_OPS."""
    from fastfuncstuff.utils import cpu_if_mps

    device = setup_device(arg_device, tf32=REGISTRATION_TF32)
    if cpu_if_mps(device, "moco_registration") != device:
        if verb >= 1:
            print("ffs_moco: the CPU beats Metal on this tool; running there.")
        device = setup_device("cpu", tf32=REGISTRATION_TF32)
    return device


def _parse_base(args: argparse.Namespace, verb: int) -> tuple[torch.Tensor | None, int]:
    """Resolve -base into (external base volume or None, base index)."""
    try:
        return None, int(args.base)
    except ValueError:
        if verb >= 1:
            print(f"Loading external base: {args.base}")
        with spinner(f"Loading {Path(args.base).name}"):
            base_vol, _ = load_image(args.base)
        if base_vol.ndim == 4:
            base_vol = base_vol[0]
        return base_vol, 0


def _load_trimmed(path: str, skip_first: int, skip_last: int, verb: int):
    """Load a 4D series and drop -skip_first / -skip_last volumes from the ends."""
    with spinner(f"Loading {Path(path).name}"):
        data, header_info = load_image(path)
    if data.ndim != 4:
        print(f"Error: input must be 4D, got {data.ndim}D ({path})", file=sys.stderr)
        sys.exit(1)
    nt = data.shape[0]
    if skip_first < 0 or skip_last < 0:
        print("Error: -skip_first and -skip_last must be non-negative.", file=sys.stderr)
        sys.exit(1)
    if skip_first + skip_last >= nt:
        print(
            f"Error: -skip_first={skip_first} + -skip_last={skip_last} removes all "
            f"{nt} volumes of {path}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if skip_first or skip_last:
        data = data[skip_first : nt - skip_last]
        if verb >= 1:
            print(
                f"  Trimmed {path}: {nt} -> {data.shape[0]} volumes "
                f"(-skip_first {skip_first}, -skip_last {skip_last})"
            )
    return data, header_info


def _partition_correct(data, est, i: int, axis: int, config, device):
    """Echo ``i``'s -me_3depi correction applied to a raw series before estimation.

    A pure shift is a sinc-exact Fourier shift; with a stretch the correction varies
    along the axis, so it goes through the same resampler as the final output.
    """
    if est.stretch is None:
        return apply_shift(data, est.applied[:, i], axis, device=device)
    mats = partition_correction_matrices(
        est.applied[:, i], est.stretch[:, i], axis, est.stretch_center
    )
    out, _ = resample_timeseries(data, mats.float(), config, device)
    return out


def _fold_partition(matrices, est, i: int, axis: int):
    stretch = None if est.stretch is None else est.stretch[:, i]
    return fold_partition_into_matrices(
        matrices, est.applied[:, i], stretch, axis, est.stretch_center
    )


def _load_echo_mean(
    input_files: list[str],
    skip_first: int,
    skip_last: int,
    verb: int,
    est=None,
    axis: int | None = None,
    config=None,
    device=None,
):
    """Per-timepoint mean across echoes, accumulated one echo at a time.

    Loads echoes sequentially and sums in place so peak memory stays at roughly
    two 4D volumes rather than N — the running accumulator plus the current echo.
    With an ``est`` from -me_3depi, each echo is shift-corrected BEFORE it enters
    the sum: averaging echoes that sit at different partition offsets would blur
    the very structure the rigid estimate needs.
    """
    if verb >= 1:
        print(f"Building reg series: mean of {len(input_files)} echoes")
    acc = None
    header_info = None
    for i, path in enumerate(input_files):
        echo, hdr = _load_trimmed(path, skip_first, skip_last, verb)
        if est is not None:
            echo = _partition_correct(echo, est, i, axis, config, device)
        if acc is None:
            acc = echo.float()
            header_info = hdr
        else:
            if echo.shape != acc.shape:
                print(
                    f"Error: echo {path} shape {tuple(echo.shape)} does not match "
                    f"the first echo {tuple(acc.shape)}.",
                    file=sys.stderr,
                )
                sys.exit(1)
            acc += echo.float()
        del echo
    acc /= len(input_files)
    return acc, header_info


def _build_config(
    args: argparse.Namespace,
    device: torch.device,
    verb: int,
    skip_resample: bool,
    base_index: int,
) -> MocoConfig:
    """Assemble a MocoConfig from parsed args (shared by single/multi-echo)."""
    # -workhard: trade the speed headroom for accuracy — stricter convergence
    # and twice the iteration budget.
    max_iter = args.maxiter * 2 if args.workhard else args.maxiter
    dxy_thresh = args.dxy_thresh * 0.2 if args.workhard else args.dxy_thresh
    dph_thresh = args.dph_thresh * 0.2 if args.workhard else args.dph_thresh
    if args.workhard and verb >= 1:
        print(f"  -workhard: max_iter={max_iter}, dxy={dxy_thresh:g}, dph={dph_thresh:g}")

    slice_times = None
    if getattr(args, "tpattern", None) is not None:
        from fastfuncstuff.processing.slicetime import load_slice_timing

        slice_times = load_slice_timing(args.tpattern)

    return MocoConfig(
        skip_resample=skip_resample,
        base_index=base_index,
        cost=args.cost,
        slice_times=slice_times,
        st_tr=args.TR,
        st_tzero=args.tzero,
        st_tinterp=args.tinterp,
        st_iters=args.st_iters,
        interp=args.interp,
        final_interp=args.final_interp,
        max_iter=max_iter,
        twopass=args.twopass,
        blur_fwhm=args.blur,
        slice_lowpass=args.slice_lowpass,
        chain_init=args.chain_init,
        use_shear=not args.no_shear,
        automask=args.automask,
        weight_automask=args.weight_automask,
        dxy_thresh=dxy_thresh,
        dph_thresh=dph_thresh,
        fixed_iter=args.fast,
        compile=not args.no_compile,
        device=str(device),
        verb=verb,
        debug_memory=args.debug_memory,
        reweight=args.reweight,
        reweight_tolerance=args.reweight_tolerance,
    )


def _want_qc(args) -> bool:
    """True if any QC-output flag (first/last, diff, tSNR, initial) was requested."""
    return bool(
        args.save_first_last or args.save_first_last_diff or args.save_tsnr or args.save_initial
    )


def _want_corrected_qc(args) -> bool:
    """True if a QC output needs the resampled corrected series (not just the raw)."""
    return bool(args.save_first_last or args.save_first_last_diff or args.save_tsnr)


def _write_qc(args, corrected, original, base_path, header_info, verb) -> None:
    """Write the requested QC files (first/last, difference, tSNR) for one series.

    ``corrected`` is the aligned 4-D series (named files use it), ``original`` is
    the matching pre-correction series (for -save_initial). ``base_path`` is the
    corrected-series output path the files are named after.
    """
    want_plain = args.save_first_last
    want_diff = args.save_first_last_diff

    if want_plain:
        save_first_last(corrected, base_path, header_info, include_diff=False, verb=verb)
    if want_diff:
        save_first_last(corrected, base_path, header_info, include_diff=True, verb=verb)
    if args.save_tsnr:
        save_tsnr(corrected, base_path, header_info, verb=verb)

    if args.save_initial:
        # -save_initial mirrors whichever QC output(s) are active onto the raw
        # data; alone it means plain first/last on the raw data.
        if want_plain or not (want_diff or args.save_tsnr):
            save_first_last(
                original, base_path, header_info, include_diff=False, initial=True, verb=verb
            )
        if want_diff:
            save_first_last(
                original, base_path, header_info, include_diff=True, initial=True, verb=verb
            )
        if args.save_tsnr:
            save_tsnr(original, base_path, header_info, initial=True, verb=verb)


def _save_estimation_outputs(args, result, header_info, verb) -> None:
    """Save the single-instance outputs (one per run, independent of echo).

    Covers the motion parameters, affine matrices, dfile, max-displacement,
    iteration counts, and reweight weight/diagnostic images. The corrected series
    and its mean are handled per echo by the caller.
    """
    # Motion parameters
    onedfile = getattr(args, "1Dfile", None)
    if onedfile is not None:
        save_moco_1D(result.params, onedfile)
        if verb >= 1:
            print(f"Saved 1Dfile: {onedfile}")

        # Reweight diagnostic: the pre-reweight (consensus) motion estimated with
        # the original weight, in the same AFNI 6-column format, for comparison
        # against the final post-reweight params above.
        if args.reweight and result.params_preweight is not None:
            pre_path = _sibling(onedfile, "preweight_")
            save_moco_1D(result.params_preweight, pre_path)
            if verb >= 1:
                print(f"Saved preweight params: {pre_path}")

    # Affine matrices
    matrix_save = getattr(args, "1Dmatrix_save", None)
    if matrix_save is not None:
        save_matrix_1D(
            result.matrices_dicom,
            matrix_save,
            header="ffs_moco matrices (DICOM-to-DICOM, row-by-row):",
        )
        if verb >= 1:
            print(f"Saved matrices: {matrix_save}")

    # Diagnostic file
    if args.dfile is not None:
        save_moco_dfile(result.params, result.rms_before, result.rms_after, args.dfile)
        if verb >= 1:
            print(f"Saved dfile: {args.dfile}")

    # Max displacement
    if args.maxdisp1D is not None:
        save_maxdisp_1D(result.max_displacement, args.maxdisp1D)
        if verb >= 1:
            print(f"Saved maxdisp: {args.maxdisp1D}")

    # Iterations per volume
    if args.iterfile is not None:
        with open(args.iterfile, "w") as f:
            for it in result.n_iters:
                f.write(f"{it}\n")
        if verb >= 1:
            print(f"Saved iterfile: {args.iterfile}")

    # Reweight weight images + downweighted-voxel map (single, estimated once).
    if args.save_weight is not None:
        if not args.reweight:
            print(
                "Warning: -save_weight given without -reweight; nothing to save.",
                file=sys.stderr,
            )
        elif result.weight_refined is None or result.patch_labels is None:
            print(
                "Warning: reweight did not run (empty weight / low-motion guard); "
                "skipping -save_weight.",
                file=sys.stderr,
            )
        else:
            if args.save_weight is _WEIGHT_FROM_PREFIX:
                if args.prefix is None:
                    print(
                        "Error: -save_weight with no value needs -prefix to derive "
                        "the paths; pass -save_weight PREFIX instead.",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                pfx = parse_prefix(args.prefix)
            else:
                pfx = parse_prefix(args.save_weight)
            w_orig = pfx.with_suffix("weight_orig")
            w_new = pfx.with_suffix("weight_reweight")
            w_patch = pfx.with_suffix("patches")
            with spinner(f"Writing reweight maps ({pfx.stem})", enabled=verb >= 1):
                save_image(result.weight_orig, w_orig, header_info=header_info)
                save_image(result.weight_refined, w_new, header_info=header_info)
                save_image(result.patch_labels.float(), w_patch, header_info=header_info)


def _want_censor_outputs(args) -> bool:
    return any(getattr(args, n, None) is not None for n in ("enorm", "fd", "outcount", "censor"))


def _save_censor_outputs(args, result, series, input_file, device, verb, qc=False) -> dict:
    """Motion traces, outlier fractions and the combined censor file for one run.

    ``series`` is the trimmed, uncorrected estimation source: afni_proc counts
    outliers on the raw (tcat) data, before any resampling smooths spikes out.
    Returns what was computed (traces, ``outfrac``, ``keep``) for -qc, which asks
    for the traces and outlier fractions even when no file was requested.
    """
    if not _want_censor_outputs(args) and not qc:
        return {}
    computed: dict = {}
    afni_params = to_afni_motion(result.params)
    traces = {m: censor_lib.motion_trace(afni_params, m) for m in censor_lib.MOTION_METRICS}
    computed.update(traces)
    for metric in censor_lib.MOTION_METRICS:
        path = getattr(args, metric, None)
        if path is not None:
            censor_lib.write_1d(path, traces[metric], fmt="%.6f")
            if verb >= 1:
                print(f"Saved {metric}: {path}")

    masks = []
    if args.censor_motion is not None:
        keep = censor_lib.censor_from_trace(
            traces[args.censor_metric],
            args.censor_motion,
            censor_prev=args.censor_prev == "yes",
            first_trs=args.censor_first_trs,
        )
        masks.append(keep)
        if verb >= 1:
            print(
                f"  motion censoring ({args.censor_metric} > {args.censor_motion:g}): "
                f"{int((keep == 0).sum())} of {keep.size} TRs"
            )

    if args.outcount is not None or args.censor_outliers is not None or qc:
        tr = None
        if args.outlier_polort is None:
            from fastfuncstuff.io.afni import get_tr_from_file

            tr = get_tr_from_file(input_file)
        frac, nvox = censor_lib.outlier_fraction_4d(
            series.float(), tr=tr, polort=args.outlier_polort, progress=verb >= 1, device=device
        )
        computed["outfrac"] = frac
        if args.outcount is not None:
            censor_lib.write_1d(args.outcount, frac, fmt="%0.5f")
            if verb >= 1:
                print(f"Saved outcount: {args.outcount} ({nvox[0]:,} automask voxels)")
        if verb >= 1 and frac[0] > censor_lib.PRE_STEADY_STATE_LIMIT:
            print(f"  ** TR #0 outliers ({frac[0]:.2f}): possible pre-steady state TRs")
        if args.censor_outliers is not None:
            keep = censor_lib.censor_from_outliers(
                frac, args.censor_outliers, skip_first=args.skip_first_outliers
            )
            masks.append(keep)
            if verb >= 1:
                print(
                    f"  outlier censoring (fraction > {args.censor_outliers:g}): "
                    f"{int((keep == 0).sum())} of {keep.size} TRs"
                )

    if masks:
        computed["keep"] = censor_lib.combine_censor(*masks)
    if args.censor is not None:
        keep = computed["keep"]
        censor_lib.write_1d(args.censor, keep, fmt="%d")
        if verb >= 1:
            print(f"Saved censor: {args.censor} ({int((keep == 0).sum())} of {keep.size} censored)")
    return computed


def _qc_record(args, input_file: str):
    """The -qc record for this run, or None. Labelled by -qc_label, else -prefix,
    else the input name."""
    from fastfuncstuff.qc.record import QCRecord

    return QCRecord.for_args(args, "moco", args.prefix or input_file)


def _write_moco_qc(rec, args, result, aligned, header_info, input_file, computed, device) -> None:
    """-qc: the motion story, then the corrected series' mean, tSNR and carpet."""
    from fastfuncstuff.qc import checks

    try:
        from fastfuncstuff.io.afni import get_tr_from_file

        tr = float(get_tr_from_file(input_file)) or None
    except Exception:
        tr = None
    rec.info["input"] = input_file
    rec.info["base"] = args.base
    checks.motion_check(
        rec,
        1,
        to_afni_motion(result.params),
        tr=tr,
        enorm=computed.get("enorm"),
        fd=computed.get("fd"),
        max_displacement=result.max_displacement,
        outlier_frac=computed.get("outfrac"),
        keep=computed.get("keep"),
        motion_limit=args.censor_motion,
        motion_metric=args.censor_metric,
        outlier_limit=args.censor_outliers,
    )
    if aligned is not None and aligned.ndim == 4 and aligned.shape[0] > 3:
        affine = header_info.get("affine") if header_info else None
        checks.epi_check(
            rec,
            2,
            aligned,
            affine,
            tr=tr,
            keep=computed.get("keep"),
            motion=computed.get(args.censor_metric),
            motion_name=args.censor_metric,
            device=device,
        )


def _validate_censor_args(args) -> None:
    sources = args.censor_motion is not None or args.censor_outliers is not None
    if sources and args.censor is None:
        print(
            "Error: -censor_motion / -censor_outliers need -censor FILE.1D to write to.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.censor is not None and not sources:
        print(
            "Error: -censor needs -censor_motion and/or -censor_outliers.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.censor_motion is not None and args.censor_motion < 0:
        print("Error: -censor_motion limit must be >= 0.", file=sys.stderr)
        sys.exit(1)
    if args.censor_outliers is not None and not 0.0 <= args.censor_outliers <= 1.0:
        print("Error: -censor_outliers must be in [0, 1].", file=sys.stderr)
        sys.exit(1)


def _motsim_path(args) -> str | None:
    """Where ``-motsim`` writes, or None when it is off."""
    if args.motsim is None:
        return None
    if args.motsim_1D is not None:
        return args.motsim_1D
    return f"{parse_prefix(args.prefix).stem}_motsim.1D"


def _save_motsim(args, result, reference, config, device, header_info, verb) -> None:
    """Estimate MotSim regressors from this run's own base and matrices.

    Deliberately in-line rather than a second pass over the data: everything the
    method needs is already in hand, and the backward variant's re-registration
    inherits ``config``, so what it models is the residual of the correction that
    just ran rather than of a cheaper one configured elsewhere.
    """
    out_path = _motsim_path(args)
    if out_path is None:
        return

    spec = parse_motsim_spec(args.motsim)
    mask = None
    if args.motsim_mask is not None:
        with spinner(f"Loading {Path(args.motsim_mask).name}", enabled=verb >= 1):
            mask_data, _ = load_image(args.motsim_mask, device=torch.device("cpu"))
        mask = mask_data > 0.5

    if verb >= 1:
        print(f"MotSim regressors ({spec}):")
    t0 = time.time()
    ms = motsim_regressors(
        reference.detach().to(device="cpu", dtype=torch.float32),
        result.matrices_vox,
        spec,
        device,
        config=config,
        mask=mask,
        header_info=header_info,
        verb=verb,
    )
    save_motsim_1D(ms.pcs, ms.var_explained, out_path, spec.variant, result.matrices_vox.shape[0])
    if verb >= 1:
        cum = float(ms.var_explained.sum()) * 100.0
        print(
            f"  {ms.pcs.shape[1]} PCs, {cum:.1f}% of the simulated series' variance "
            f"({time.time() - t0:.2f}s)"
        )
        print(f"Saved motsim: {out_path}")


def _parse_reg_echo(reg_echo: str | None, n_echoes: int) -> tuple[bool, int]:
    """Resolve -reg_echo into (use_mean, zero_based_echo_index).

    A value of 'mean' selects the cross-echo mean; an integer is 1-based. With a
    single input, only 1 or 'mean' are valid (both reduce to that one echo).
    """
    if reg_echo is None:
        return False, 0
    if str(reg_echo).lower() == "mean":
        return True, 0
    try:
        r = int(reg_echo)
    except ValueError:
        print(
            f"Error: -reg_echo must be an integer (1-based) or 'mean', got {reg_echo!r}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not (1 <= r <= n_echoes):
        print(f"Error: -reg_echo {r} out of range for {n_echoes} echo(es).", file=sys.stderr)
        sys.exit(1)
    return False, r - 1


def _want_reductions(args: argparse.Namespace) -> bool:
    """True when any temporal reduction was requested (each needs the resample)."""
    return any(getattr(args, dest, None) is not None for dest, _ in _TEMPORAL_REDUCTIONS)


def _reduce_time(series: torch.Tensor, which: str) -> torch.Tensor:
    """One temporal reduction of a (nt, nz, ny, nx) corrected series."""
    if which == "max":
        return series.amax(dim=0)
    if which == "min":
        return series.amin(dim=0)
    if which == "median":
        from fastfuncstuff.processing.censor import afni_median

        return afni_median(series, dim=0)
    return series.mean(dim=0)


def _reduction_path(value: str, which: str, prefix: str | None, flag: str) -> str:
    """Output path for a temporal reduction: the given PREFIX, or ``{which}_`` on
    the front of -prefix when the flag was passed bare. Exits when neither exists."""
    if value is not _MEAN_FROM_PREFIX:
        return parse_prefix(value).as_file()
    if prefix is None:
        print(
            f"Error: -{flag} with no value needs -prefix to derive the "
            f"{which} path; pass -{flag} PREFIX instead.",
            file=sys.stderr,
        )
        sys.exit(1)
    return derive_prefixed_output_path(parse_prefix(prefix).as_file(), which)


def _validate_run_args(args: argparse.Namespace) -> None:
    """Validate the output/QC request for one run; exit(1) on an empty request.

    Shared by the standalone path and every -batch line so a manifest run is
    validated exactly like the equivalent solo invocation.
    """
    if args.reweight_tolerance < 1:
        print("Error: -reweight_tolerance must be >= 1.", file=sys.stderr)
        sys.exit(1)

    # Guard against a run that would produce nothing.
    _any_output = any(
        getattr(args, name, None) is not None
        for name in (
            "prefix",
            "save_mean",
            "save_max",
            "save_min",
            "save_median",
            "1Dfile",
            "1Dmatrix_save",
            "dfile",
            "maxdisp1D",
            "iterfile",
            "save_weight",
            "save_shifts",
            "onedfile_shiftcorr",
            "onedmatrix_shiftcorr",
            "motsim",
            "enorm",
            "fd",
            "outcount",
            "censor",
            "qc",
        )
    ) or _want_qc(args)
    if not _any_output:
        print(
            "Error: no outputs requested. Give at least one of -prefix, "
            "-save_mean, -save_max, -save_min, -save_median, -1Dfile, -1Dmatrix_save, -dfile, "
            "-maxdisp1D, -iterfile, -enorm, -fd, -outcount, -censor, -qc.",
            file=sys.stderr,
        )
        sys.exit(1)

    _validate_shiftcorr_args(args)
    _validate_phase_args(args)
    _validate_censor_args(args)
    _validate_engine_args(args)

    # A bare -save_mean/-save_max/-save_min/-save_weight derives its path from
    # -prefix, and without one the run cannot write what it was asked for. Catch
    # that here rather than where the path is built: those call sites sit after
    # the correction, so the user paid for a full 300-volume registration before
    # being told the invocation was unusable (bug of record).
    _bare = [
        f"-{flag}"
        for flag, _which in _TEMPORAL_REDUCTIONS
        if getattr(args, flag, None) is _MEAN_FROM_PREFIX
    ]
    if getattr(args, "save_weight", None) is _WEIGHT_FROM_PREFIX:
        _bare.append("-save_weight")
    if _bare and args.prefix is None:
        _plural = len(_bare) > 1
        print(
            f"Error: {', '.join(_bare)} given with no value, so "
            f"{'their paths are' if _plural else 'its path is'} derived from "
            f"-prefix. Pass -prefix, or give {'each flag' if _plural else 'the flag'} "
            "an explicit PREFIX.",
            file=sys.stderr,
        )
        sys.exit(1)

    _validate_motsim_args(args)

    # The QC files are named after -prefix; require it when requested.
    if _want_qc(args) and args.prefix is None:
        print(
            "Error: -save_first_last / -save_first_last_diff / -save_tsnr / "
            "-save_initial name their files after -prefix; pass -prefix.",
            file=sys.stderr,
        )
        sys.exit(1)


def _validate_motsim_args(args: argparse.Namespace) -> None:
    """Validate the -motsim request, before a 300-volume registration is paid for."""
    for name, flag in (("motsim_1D", "-motsim_1D"), ("motsim_mask", "-motsim_mask")):
        if getattr(args, name, None) is not None and args.motsim is None:
            print(f"Error: {flag} only applies with -motsim.", file=sys.stderr)
            sys.exit(1)
    if args.motsim is None:
        return
    try:
        parse_motsim_spec(args.motsim)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.motsim_1D is None and args.prefix is None:
        print(
            "Error: -motsim writes {prefix}_motsim.1D by default, and there is no "
            "-prefix to derive it from. Pass -motsim_1D OUT.1D.",
            file=sys.stderr,
        )
        sys.exit(1)


def _validate_shiftcorr_args(args: argparse.Namespace) -> None:
    """Validate the -me_3depi request (and the flags that only mean anything with it)."""
    dependent = {
        "shift_table": "-shift_table",
        "stretch_table": "-stretch_table",
        "save_shifts": "-save_shifts",
        "onedfile_shiftcorr": "-1Dfile_shiftcorr",
        "onedmatrix_shiftcorr": "-1Dmatrix_shiftcorr",
        "echo_times": "-echo_times",
    }
    if not args.me_3depi:
        for name, flag in dependent.items():
            # -phase in Hz reads its wrap period off -echo_times.
            if name == "echo_times" and getattr(args, "phase", None):
                continue
            if getattr(args, name, None) is not None:
                print(f"Error: {flag} only applies with -me_3depi.", file=sys.stderr)
                sys.exit(1)
        return

    n_echoes = len(args.input_file or [])
    if n_echoes < 2:
        print(
            "Error: -me_3depi estimates the shift BETWEEN echoes; give at least two "
            "-input files (one per echo).",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.axis is None:
        print("Error: -me_3depi requires -axis (the partition direction).", file=sys.stderr)
        sys.exit(1)
    try:
        resolve_pe_axis(args.axis)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.echo_times is not None and len(args.echo_times) != n_echoes:
        print(
            f"Error: -echo_times has {len(args.echo_times)} values but -input has "
            f"{n_echoes} echoes.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.tpattern is not None:
        print("Error: -me_3depi and -tpattern cannot be combined yet.", file=sys.stderr)
        sys.exit(1)
    if args.shift_max <= 0:
        print("Error: -shift_max must be positive.", file=sys.stderr)
        sys.exit(1)
    if args.stretch_table is not None and args.shift_table is None:
        print("Error: -stretch_table goes with -shift_table.", file=sys.stderr)
        sys.exit(1)


def _validate_phase_args(args: argparse.Namespace) -> None:
    """Validate -phase: one unwrapped series per echo, somewhere to write it, a wrap period."""
    if not args.phase:
        return
    n_echoes = len(args.input_file or [])
    problems = []
    if len(args.phase) != n_echoes:
        problems.append(f"-phase has {len(args.phase)} series for {n_echoes} -input echo(es).")
    if args.prefix is None:
        problems.append("-phase writes phase_{prefix}; give -prefix.")
    if args.phase_units == "hz" and (args.echo_times is None or len(args.echo_times) != n_echoes):
        problems.append(
            "-phase_units hz needs -echo_times, one TE (ms) per echo: the wrap check needs "
            "each echo's period (1000/TE Hz). Or pass radians with -phase_units rad."
        )
    if args.tpattern is not None:
        problems.append(
            "-phase with -tpattern is not wired: the space-time resample interpolates in time "
            "too, and the phase must get exactly the magnitude's resample."
        )
    for msg in problems:
        print(f"Error: {msg}", file=sys.stderr)
    if problems:
        sys.exit(1)


def _check_phase_inputs(args, input_files: list[str], verb: int) -> None:
    """Refuse wrapped / raw-scanner phase BEFORE the registration is paid for."""
    from fastfuncstuff.processing.mask import automask
    from fastfuncstuff.processing.phase_input import phase_input_problem, wrap_period

    def mid_frame(path):
        data, _ = _load_trimmed(path, args.skip_first, args.skip_last, 0)
        vol = data[data.shape[0] // 2].float().cpu().numpy()
        return vol, tuple(data.shape)

    mag, mag_shape = mid_frame(input_files[0])
    brain = automask(torch.from_numpy(mag)).numpy().astype(bool)
    # The decisive echoes are the shortest (smoothness) and the longest (range); a
    # middle echo can only fail the shape check, which the resample loop repeats.
    which = sorted({0, len(args.phase) - 1})
    vols, periods = [], []
    for i in which:
        vol, shape = mid_frame(args.phase[i])
        if shape != mag_shape:
            print(
                f"Error: -phase {args.phase[i]} is {shape}, -input is {mag_shape}.", file=sys.stderr
            )
            sys.exit(1)
        vols.append(vol)
        te = args.echo_times[i] if args.echo_times else None
        periods.append(wrap_period(args.phase_units, te))
    problem = phase_input_problem(vols, periods, brain)
    if problem:
        print(
            f"Error: -phase: {problem} Unwrap first (ffs_medic -save_unwrapped_phase; ROMEO for "
            "a single echo) and check -phase_units.",
            file=sys.stderr,
        )
        sys.exit(1)
    if verb >= 1:
        print(
            f"  Phase: {len(args.phase)} unwrapped series ({args.phase_units}), wrap check passed"
        )


def _resample_phase(args, i, n_echoes, matrices, config, device, base_copy_idx, ref_shape, verb):
    """Resample -phase echo ``i`` with the magnitude's exact matrices and write it."""
    path = args.phase[i]
    ph, hdr = _load_trimmed(path, args.skip_first, args.skip_last, verb)
    if tuple(ph.shape) != tuple(ref_shape):
        print(
            f"Error: -phase {path} is {tuple(ph.shape)}, its magnitude is {tuple(ref_shape)}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if verb >= 1:
        print(f"Resampling phase {i + 1} with {config.final_interp}: {path}")
    aligned, _ = resample_timeseries(
        ph, matrices, config, device, base_copy_idx=base_copy_idx, disable_pbar=verb == 0
    )
    out_path = entity_path(
        parse_prefix(args.prefix).as_file(), echo=i + 1 if n_echoes > 1 else None, phase=True
    )
    with spinner(f"Writing {out_path}", enabled=verb >= 1):
        save_image(aligned, out_path, header_info=hdr)


def _estimate_shiftcorr(args, input_files: list[str], device: torch.device, verb: int):
    """Run the -me_3depi inter-echo estimate, streaming one echo at a time.

    Only two echoes are ever resident: the estimator consumes the generator
    lazily, so a 5-echo series costs the same RAM as a 2-echo one.
    """
    axis = resolve_pe_axis(args.axis)
    tes = np.asarray(args.echo_times, dtype=np.float64) if args.echo_times else None
    if args.shift_table is not None:
        first, _ = _load_trimmed(input_files[0], args.skip_first, args.skip_last, verb)
        n_t = int(first.shape[0]) if first.ndim == 4 else 1
        n_axis = int(first.shape[axis_to_dim(axis, first.ndim)])
        del first
        try:
            applied = load_shift_table(args.shift_table, n_t, len(input_files))
        except (OSError, ValueError) as exc:
            print(f"Error: -shift_table: {exc}", file=sys.stderr)
            sys.exit(1)
        if verb >= 1:
            print(
                f"-me_3depi: partition axis {args.axis} (voxel axis {axis}), shifts from "
                f"{args.shift_table} (SD per echo {np.round(applied.std(0), 4)} vox)"
            )
        stretch = None
        center = 0.0
        if args.stretch_table is not None:
            try:
                stretch = load_shift_table(args.stretch_table, n_t, len(input_files))
            except (OSError, ValueError) as exc:
                print(f"Error: -stretch_table: {exc}", file=sys.stderr)
                sys.exit(1)
            center = (n_axis - 1) / 2.0
        nan = np.full_like(applied, np.nan)
        slope = applied[:, 0] / tes[0] if tes is not None else None
        est = ShiftEstimate(
            pairwise=nan,
            cumulative=nan,
            corr=nan,
            slope=slope,
            intercept=np.zeros(n_t) if tes is not None else None,
            applied=applied,
            stretch=stretch,
            stretch_center=center,
        )
        if args.save_shifts is not None:
            save_shift_tables(est, args.save_shifts, tes, verb)
        return est, axis
    if verb >= 1:
        mode = "TE regression through the origin" if tes is not None else "raw cumulative"
        print(
            f"-me_3depi: partition axis {args.axis} (voxel axis {axis}), "
            f"{args.shift_ordering} ordering, {mode}"
        )

    def _echo_stream():
        for path in input_files:
            data, _ = _load_trimmed(path, args.skip_first, args.skip_last, verb)
            yield data

    est = estimate_shifts(
        _echo_stream(),
        axis,
        tes=tes,
        ordering=args.shift_ordering,
        max_shift=args.shift_max,
        weight=None if args.shift_weight == "none" else args.shift_weight,
        extent=args.corr_extent,
        device=device,
        verb=verb,
    )
    if args.save_shifts is not None:
        save_shift_tables(est, args.save_shifts, tes, verb)
    return est, axis


def _save_shiftcorr_params(
    args, result, est, axis: int, header_info, vol_shape: tuple[int, int, int], verb: int
) -> None:
    """Write the per-echo TOTAL transforms (rigid motion + that echo's shift).

    -1Dfile / -1Dmatrix_save report the one rigid pose shared by every echo;
    these report what each echo's voxels actually did, which is the shared pose
    plus a translation that differs per echo and per volume.
    """
    if args.onedfile_shiftcorr is None and args.onedmatrix_shiftcorr is None:
        return
    affine = header_info["affine"] if header_info else np.eye(4)
    for i in range(est.applied.shape[1]):
        mats = _fold_partition(result.matrices_vox, est, i, axis)
        dicom = voxel_matrix_to_dicom(mats, affine, affine).numpy()
        if args.onedmatrix_shiftcorr is not None:
            path = entity_path(args.onedmatrix_shiftcorr, echo=i + 1)
            save_matrix_1D(
                dicom,
                path,
                header=f"ffs_moco echo {i + 1} matrices, motion + -me_3depi shift "
                "(DICOM-to-DICOM, row-by-row):",
            )
            if verb >= 1:
                print(f"Saved echo {i + 1} matrices: {path}")
        if args.onedfile_shiftcorr is not None:
            params = afni_motion_params_batched(dicom, affine, vol_shape)
            path = entity_path(args.onedfile_shiftcorr, echo=i + 1)
            save_moco_1D(params, path)
            if verb >= 1:
                print(f"Saved echo {i + 1} params: {path}")


def _dispatch_run(args: argparse.Namespace, device: torch.device, verb: int) -> None:
    """Estimate + resample one self-contained run (single- or multi-echo).

    This is the entire per-file body; both the standalone path and the batch
    loop go through it, so a manifest line reproduces a solo run bit-for-bit.
    """
    input_files = args.input_file
    if _vaso_requested(args, verb):
        t0 = time.time()
        _run_vaso(args, input_files, device, verb)
        if verb >= 1:
            print_cli_footer("ffs_moco", elapsed_seconds=time.time() - t0)
        return
    n_echoes = len(input_files)
    if n_echoes > 1 and args.reg_echo is None:
        print(
            "Error: multiple -input files require -reg_echo N|mean to choose the "
            "echo (or 'mean') that drives the estimation.",
            file=sys.stderr,
        )
        sys.exit(1)
    reg_mean, reg_index = _parse_reg_echo(args.reg_echo, n_echoes)
    if args.phase:
        _check_phase_inputs(args, input_files, verb)

    t0 = time.time()
    if n_echoes == 1:
        _run_single_echo(args, input_files[0], device, verb)
    else:
        _run_multi_echo(args, input_files, device, verb, reg_mean, reg_index)

    if verb >= 1:
        print_cli_footer("ffs_moco", elapsed_seconds=time.time() - t0)


# Options -vaso honours: everything that shapes the per-stream registration, plus
# I/O and run control. Any other option set away from its default is refused rather
# than silently ignored -- each would need its own two-stream meaning first.
_VASO_COMPATIBLE = frozenset(
    {
        "input_file",
        "prefix",
        "base",
        # An explicit tail drop (e.g. known noise maps); the noise check still runs after it.
        "skip_last",
        "cost",
        "maxiter",
        "dxy_thresh",
        "dph_thresh",
        "twopass",
        "chain_init",
        "no_chain",
        "automask",
        "weight_automask",
        "blur",
        "fast",
        "workhard",
        "no_compile",
        "reweight",
        "reweight_tolerance",
        "interp",
        "final_interp",
        "no_shear",
        "device",
        "verb",
        "debug_memory",
        "batch",
        "batch_run",
        "batch_skip",
        "vaso",
        "no_vaso",
        "pair_tr",
        "vaso_delay",
        "vaso_first",
        "vaso_trim",
        "vaso_tinterp",
        "vaso_upsample",
        "vaso_save_unshifted",
    }
)


def _vaso_requested(args: argparse.Namespace, verb: int) -> bool:
    """-vaso, or a single *_cbv input (BIDS' suffix for VASO) without -no_vaso."""
    if args.vaso:
        return True
    files = args.input_file or []
    if args.no_vaso or len(files) != 1:
        return False
    if Path(files[0]).name.split(".")[0].endswith("_cbv"):
        if verb >= 1:
            print(f"  {Path(files[0]).name}: *_cbv input, running as VASO (-no_vaso to skip)")
        return True
    return False


def _vaso_paths(prefix: str) -> dict[str, str]:
    p = parse_prefix(prefix)
    paths = {k: f"{p.stem}_{k}{p.nifti_ext}" for k in ("null", "bold", "vaso", "bold_unshifted")}
    for k in ("null", "bold", "vaso"):
        paths[f"{k}_mean"] = derive_prefixed_output_path(paths[k], "mean")
    for k in ("null_motion", "bold_motion", "bold_motion_aligned"):
        paths[k] = f"{p.stem}_{k}.1D"
    for k in ("null_aff12", "bold_aff12"):
        paths[k] = f"{p.stem}_{k.removesuffix('_aff12')}.aff12.1D"
    paths["compare"] = f"{p.stem}_motion_compare.tsv"
    return paths


def _vaso_expected_outputs(args: argparse.Namespace) -> list[str]:
    paths = _vaso_paths(args.prefix)
    if not args.vaso_save_unshifted:
        del paths["bold_unshifted"]
    return list(paths.values())


def _validate_vaso_args(args: argparse.Namespace) -> None:
    def fail(msg: str) -> None:
        print(f"Error: -vaso: {msg}", file=sys.stderr)
        sys.exit(1)

    if len(args.input_file or []) != 1:
        fail("takes exactly one interleaved -input series")
    if args.prefix is None:
        fail("-prefix is required (it names the _null / _bold / _vaso outputs)")
    if args.pair_tr is None or args.pair_tr <= 0:
        fail(
            "-pair_tr SEC is required: the nulled-to-nulled time. A 3-D VASO header "
            "holds a shot or volume TR, so it is never read from there."
        )
    if args.vaso_delay is not None and not 0 < args.vaso_delay < args.pair_tr:
        fail(f"-vaso_delay {args.vaso_delay:g} must lie between 0 and -pair_tr {args.pair_tr:g}")
    if args.vaso_upsample < 1:
        fail(f"-vaso_upsample must be >= 1, got {args.vaso_upsample}")
    if args.vaso_trim != "auto":
        try:
            if int(args.vaso_trim) < 0:
                raise ValueError
        except ValueError:
            fail(f"-vaso_trim takes a non-negative integer or 'auto', got {args.vaso_trim!r}")
    try:
        int(args.base)
    except ValueError:
        fail("-base must be an index into each stream; an external base has one contrast")
    defaults = vars(parse_args([]))
    clash = sorted(
        k for k, v in vars(args).items() if k not in _VASO_COMPATIBLE and v != defaults.get(k, v)
    )
    if clash:
        fail("not supported yet with -vaso: " + ", ".join(f"-{k}" for k in clash))


def _vaso_header(header_info: dict, pair_tr: float) -> dict:
    """header_info with the pair TR, in seconds, as the time step."""
    hdr = header_info["header"].copy()
    zooms = tuple(hdr.get_zooms())
    hdr.set_zooms(zooms[:3] + (float(pair_tr),) + zooms[4:])
    hdr.set_xyzt_units(xyz=hdr.get_xyzt_units()[0], t="sec")
    return {**header_info, "header": hdr}


def _write_vaso_sidecar(path: str, meta: dict) -> None:
    import json

    p = parse_prefix(path)
    Path(p.stem + ".json").write_text(json.dumps(meta, indent=2) + "\n")


def _run_vaso(args, input_files: list[str], device: torch.device, verb: int) -> None:
    """ffs_moco -vaso: one interleaved SS-SI VASO run -> aligned BOLD + VASO."""
    from fastfuncstuff.processing import vaso as vaso_lib

    _validate_vaso_args(args)
    input_file = input_files[0]
    data, header_info = _load_trimmed(input_file, 0, args.skip_last, verb)
    if verb >= 1:
        print_cli_section("Input (VASO)")
        print(f"  File: {input_file}")
        print(f"  Data: {tuple(data.shape)} ({data.shape[0]} interleaved volumes)")

    means = vaso_lib.volume_means(data)
    n_noise = vaso_lib.trailing_noise_volumes(means)
    if n_noise:
        data, means = data[: data.shape[0] - n_noise], means[: means.size - n_noise]
        if verb >= 1:
            print(f"  Dropped {n_noise} trailing noise-map volume(s)")
    if args.vaso_trim == "auto":
        trim = vaso_lib.detect_steady_state(means)
        how = "auto"
    else:
        trim = int(args.vaso_trim)
        how = "fixed"
    delay = args.vaso_delay if args.vaso_delay is not None else args.pair_tr / 2
    if verb >= 1:
        print(f"  Trim: {trim} raw volumes ({how})")
        print(f"  Pair TR: {args.pair_tr:g} s;  BOLD delay after nulled: {delay:g} s", end="")
        print("  (default pair_tr/2)" if args.vaso_delay is None else "")

    config = _build_config(args, device, verb, skip_resample=False, base_index=int(args.base))
    if verb >= 1:
        print_cli_section("Estimating motion (per stream)")
    res = vaso_lib.run_vaso(
        data,
        config,
        pair_tr=args.pair_tr,
        bold_delay=delay,
        first=args.vaso_first,
        trim=trim,
        tinterp=args.vaso_tinterp,
        header_info=header_info,
        device=device,
        upsample=args.vaso_upsample,
    )
    split = res.split
    if verb >= 1:
        print_cli_section("VASO")
        print(
            f"  Discarded {split.n_discarded} leading volume(s)"
            + (f" and {split.n_tail} trailing" if split.n_tail else "")
            + f"; {split.n_pairs} nulled/BOLD pairs"
        )
        if split.n_discarded != trim:
            print("    (+1 beyond -vaso_trim so the first pair starts on a nulled volume)")
        print(
            f"  BOLD shifted by {res.shift:.4f} pair-TR samples ({args.vaso_tinterp}) "
            "onto the nulled times"
        )
        if res.upsample > 1:
            print(
                f"  Upsampled x{res.upsample}: {res.nulled.shape[0]} volumes at "
                f"TR {args.pair_tr / res.upsample:g} s (interpolated, not measured)"
            )
    n_mean, b_mean = res.brightness
    if n_mean >= b_mean:
        print(
            f"  WARNING: the 'nulled' stream is brighter than the BOLD one in brain "
            f"({n_mean:.1f} vs {b_mean:.1f}). Nulled is darker in tissue, so the parity "
            f"is probably wrong and the VASO here is inverted: check -vaso_first "
            f"(now {args.vaso_first!r}) and -vaso_trim.",
            file=sys.stderr,
        )
    elif verb >= 1:
        print(f"  Brain mean: nulled {n_mean:.1f} < BOLD {b_mean:.1f} (parity looks right)")

    if verb >= 1:
        print_cli_section("Motion agreement (nulled vs BOLD on nulled times)")
        print("  " + vaso_lib.format_motion_comparison(res.comparison).replace("\n", "\n  "))

    paths = _vaso_paths(args.prefix)
    out_tr = args.pair_tr / args.vaso_upsample
    hdr = _vaso_header(header_info, out_tr)
    meta = {
        "RepetitionTime": float(out_tr),
        "VasoPairRepetitionTime": float(args.pair_tr),
        "VasoUpsample": int(args.vaso_upsample),
        "NumberOfVolumesDiscardedByUser": int(split.n_discarded),
        # Seconds from the first raw volume to output volume 0: subtract from event
        # onsets timed to the first raw volume.
        "StartTimeOffset": vaso_lib.anchor_time(
            split.n_discarded, args.vaso_first, args.pair_tr, delay
        ),
        "VasoNoiseVolumesDropped": int(n_noise),
        "VasoFirstContrast": args.vaso_first,
        "VasoBoldDelay": float(delay),
        "VasoTemporalInterpolation": args.vaso_tinterp,
        "Sources": [str(input_file)],
    }
    series = {"null": res.nulled, "bold": res.bold, "vaso": res.vaso}
    if args.vaso_save_unshifted:
        series["bold_unshifted"] = res.bold_unshifted
    if verb >= 1:
        print_cli_section("Outputs")
    for key, vol in series.items():
        sidecar = dict(meta)
        key_hdr = hdr
        if key == "bold_unshifted":
            # BOLD's own acquisitions: never upsampled, so at the pair TR.
            sidecar["StartTimeOffset"] += float(delay)
            sidecar["RepetitionTime"] = float(args.pair_tr)
            sidecar["VasoUpsample"] = 1
            key_hdr = _vaso_header(header_info, args.pair_tr)
        with spinner(f"Writing {paths[key]}", enabled=verb >= 1):
            save_image(vol, paths[key], header_info=key_hdr)
        _write_vaso_sidecar(paths[key], sidecar)
        if key != "bold_unshifted":
            save_image(vol.mean(dim=0), paths[f"{key}_mean"], header_info=hdr)
    np.savetxt(paths["null_motion"], res.motion_nulled, fmt="%9.4f")
    np.savetxt(paths["bold_motion"], res.motion_bold, fmt="%9.4f")
    np.savetxt(paths["bold_motion_aligned"], res.comparison.bold_aligned, fmt="%9.4f")
    save_matrix_1D(
        res.matrices_nulled,
        paths["null_aff12"],
        header="ffs_moco -vaso nulled matrices (DICOM-to-DICOM, row-by-row):",
    )
    save_matrix_1D(
        res.matrices_bold,
        paths["bold_aff12"],
        header="ffs_moco -vaso BOLD matrices (DICOM-to-DICOM, row-by-row):",
    )
    Path(paths["compare"]).write_text(vaso_lib.format_motion_comparison(res.comparison) + "\n")
    if verb >= 1:
        for key in (
            "null_motion",
            "bold_motion",
            "bold_motion_aligned",
            "null_aff12",
            "bold_aff12",
            "compare",
        ):
            print(f"  {paths[key]}")


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    """Concrete output file paths a solo run of ``args`` would write.

    Mirrors the naming in `_run_single_echo` / `_run_multi_echo` and
    `_save_estimation_outputs` so `-batch_skip` checks exactly what the run
    produces. Multi-echo per-echo files get their .echo-N entity. Conditional QC /
    reweight maps are listed on intent: if a runtime guard prevents one (tSNR
    needs >=2 volumes; reweight maps need a live reweight), the run simply isn't
    skipped next time — safe, since re-running is cheaper than a wrong skip.
    """
    if _vaso_requested(args, verb=0):
        return _vaso_expected_outputs(args)
    outs: list[str] = []
    n_echoes = len(args.input_file or [])
    echoes: list[int | None] = list(range(1, n_echoes + 1)) if n_echoes > 1 else [None]

    def _pfx(value: str, echo: int | None) -> str:
        return entity_path(parse_prefix(value).as_file(), echo=echo)

    for tag in echoes:
        # Corrected series.
        if args.prefix is not None:
            outs.append(_pfx(args.prefix, tag))
            if getattr(args, "phase", None):
                # its phase, named as _resample_phase writes it: without this a work dir
                # that adds -phase skips the run and never writes the phase it now needs
                outs.append(entity_path(parse_prefix(args.prefix).as_file(), echo=tag, phase=True))
        # Temporal reductions of the corrected series.
        for dest, which in _TEMPORAL_REDUCTIONS:
            value = getattr(args, dest, None)
            if value is None:
                continue
            if value is _MEAN_FROM_PREFIX:
                if args.prefix is not None:
                    outs.append(derive_prefixed_output_path(_pfx(args.prefix, tag), which))
            elif tag is None:
                outs.append(parse_prefix(value).as_file())
            else:
                outs.append(_echo_reduction(value, which, tag))
        # QC files — all named after the (per-echo) prefix.
        if _want_qc(args) and args.prefix is not None:
            base_file = _pfx(args.prefix, tag)
            want_plain = bool(args.save_first_last)
            want_diff = bool(args.save_first_last_diff)
            if want_plain:
                outs.append(derive_prefixed_output_path(base_file, "firstlast"))
            if want_diff:
                outs.append(derive_prefixed_output_path(base_file, "firstlastdiff"))
            if args.save_tsnr:
                outs.append(derive_prefixed_output_path(base_file, "tsnr"))
            if args.save_initial:
                if want_plain or not (want_diff or args.save_tsnr):
                    outs.append(derive_prefixed_output_path(base_file, "firstlast_initial"))
                if want_diff:
                    outs.append(derive_prefixed_output_path(base_file, "firstlastdiff_initial"))
                if args.save_tsnr:
                    outs.append(derive_prefixed_output_path(base_file, "tsnr_initial"))

    # Single-instance outputs (once per run, echo-independent).
    for name in (
        "1Dfile",
        "1Dmatrix_save",
        "dfile",
        "maxdisp1D",
        "iterfile",
        "enorm",
        "fd",
        "outcount",
        "censor",
    ):
        val = getattr(args, name, None)
        if val is not None:
            outs.append(val)
    motsim_out = _motsim_path(args)
    if motsim_out is not None:
        outs.append(motsim_out)
    if getattr(args, "spikehunt", "none") != "none" and args.prefix is not None:
        stem = parse_prefix(args.prefix).stem
        outs.append(f"{stem}_spikes.tsv")
        if args.spikeplot == "yes":
            outs.append(f"{stem}_spikehunt.png")

    # -me_3depi: the QC tables, plus the per-echo total-transform files.
    if args.me_3depi:
        if args.save_shifts is not None:
            outs.extend(shift_table_paths(args.save_shifts, args.echo_times is not None))
        for name in ("onedfile_shiftcorr", "onedmatrix_shiftcorr"):
            val = getattr(args, name, None)
            if val is not None:
                outs.extend(entity_path(val, echo=e) for e in echoes)

    # Reweight weight/diagnostic maps — only written when reweight actually runs.
    if args.save_weight is not None and args.reweight:
        wv = args.prefix if args.save_weight is _WEIGHT_FROM_PREFIX else args.save_weight
        if wv is not None:
            pfx = parse_prefix(wv)
            outs.append(pfx.with_suffix("weight_orig"))
            outs.append(pfx.with_suffix("weight_reweight"))
            outs.append(pfx.with_suffix("patches"))

    return outs


def _validate_batch_run(run_args: argparse.Namespace) -> None:
    """Per-run validation for a batch job: needs -input, then the usual checks."""
    if not run_args.input_file:
        raise ValueError("run has no -input")
    _validate_run_args(run_args)


def _run_batch(args: argparse.Namespace) -> None:
    """Run every -batch / -batch_run job in this one process via the shared runner.

    The wins over a shell loop are all fixed costs: the Python interpreter, the
    torch/CUDA import, the CUDA context, and — the big one — torch.compile's
    kernel warmup are paid once and reused across runs. The per-file load /
    estimate / write cost is unchanged. With -batch_skip, jobs whose outputs all
    exist are skipped.
    """
    device = _select_device(args.device, args.verb)  # chosen once; reused for every run
    jobs = collect_batch_jobs(args.batch, args.batch_run)
    run_batch_jobs(
        tool="ffs_moco",
        jobs=jobs,
        device=device,
        parse_line=lambda line, base: parse_args(shlex.split(line), base),
        defaults=args,
        dispatch=lambda run_args, dev: _dispatch_run(run_args, dev, run_args.verb),
        validate=_validate_batch_run,
        is_nested=lambda ra: ra.batch is not None or ra.batch_run is not None,
        expected_outputs=_expected_outputs,
        skip_existing=args.batch_skip,
        verb=args.verb,
    )


def main(argv: list[str] | None = None) -> None:
    """Main CLI entry point for ffs_moco."""
    args = parse_args(argv)

    if args.batch is not None or args.batch_run:
        _run_batch(args)
        return

    if args.stack:
        _run_stack(args)
        return

    if not args.input_file:
        print(
            "Error: -input is required (or use -batch FILE / -batch_run ARGS).",
            file=sys.stderr,
        )
        sys.exit(1)

    _validate_run_args(args)

    verb = args.verb
    device = _select_device(args.device, verb)
    if verb >= 1:
        print_cli_header("ffs_moco", "Rigid-body motion correction")
        print_cli_section("Configuration", leading_blank=False)
        print(f"  Device: {device}")
        print(
            "  interpolation kernels:\n"
            f"    motion estimation: {args.interp}\n"
            f"    final data resampling: {args.final_interp}"
        )
        if args.tpattern is not None:
            print(f"    temporal resampling: {args.tinterp}")
        print()

    _dispatch_run(args, device, verb)


def _run_stack(args: argparse.Namespace) -> None:
    """-stack: register N source images to a base as one short series and write one
    allineate-form matrix per source (see the -stack help)."""
    import tempfile

    import numpy as np

    from fastfuncstuff.processing.grid import resample_to_grid

    base_path, sources = args.stack[0], args.stack[1:]
    if args.spikehunt != "none":
        sys.exit("Error: -spikehunt needs a time series; -stack registers a few images.")
    if not sources:
        sys.exit("Error: -stack needs a base and at least one source image.")
    if not args.stack_matrices or len(args.stack_matrices) != len(sources):
        sys.exit(f"Error: -stack_matrices needs one file per source ({len(sources)}).")
    if args.stack_aligned and len(args.stack_aligned) != len(sources):
        sys.exit(f"Error: -stack_aligned needs one file per source ({len(sources)}).")
    taken = [f for f, v in (("-input", args.input_file), ("-prefix", args.prefix),
                            ("-1Dmatrix_save", getattr(args, "1Dmatrix_save", None)))
             if v]  # fmt: skip
    if taken or args.base not in (None, "0", 0):
        sys.exit(f"Error: -stack sets these itself: {', '.join(taken or ['-base'])}.")

    def volume(path):
        vol, hdr = load_image(path)
        if vol.ndim == 4:
            if vol.shape[0] != 1:
                sys.exit(f"Error: -stack images must be 3D (e.g. a run mean): {path}")
            vol = vol[0]
        return vol.float(), hdr

    base, header = volume(base_path)
    shape, affine = tuple(base.shape), np.asarray(header["affine"], np.float64)
    vols = [base]
    for path in sources:
        vol, hdr = volume(path)
        src_affine = np.asarray(hdr["affine"], np.float64)
        if tuple(vol.shape) != shape or not np.allclose(src_affine, affine, atol=1e-4):
            if args.verb >= 1:
                print(f"  {Path(path).name}: onto the base grid through its header")
            vol = resample_to_grid(vol, src_affine, shape, affine, interp="wsinc5")
        vols.append(vol)
    with tempfile.TemporaryDirectory(prefix="ffs_moco_stack_") as tmp:
        stack_path, mat_path = f"{tmp}/stack.nii.gz", f"{tmp}/stack.aff12.1D"
        save_image(torch.stack(vols), stack_path, header_info=header)
        args.input_file, args.base = [stack_path], "0"
        setattr(args, "1Dmatrix_save", mat_path)
        args.prefix = f"{tmp}/stack_mc.nii.gz" if args.stack_aligned else None
        _validate_run_args(args)
        device = _select_device(args.device, args.verb)
        if args.verb >= 1:
            print_cli_header("ffs_moco", f"Cross-run stack: {len(sources)} source(s) -> base")
        _dispatch_run(args, device, args.verb)
        rows = [
            ln
            for ln in Path(mat_path).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        if len(rows) != len(vols):
            sys.exit(f"Error: expected {len(vols)} matrices, moco wrote {len(rows)}.")
        for row, out in zip(rows[1:], args.stack_matrices, strict=True):
            Path(out).write_text(row.strip() + "\n")
        if args.stack_aligned:
            aligned, _ = load_image(args.prefix)
            for i, out in enumerate(args.stack_aligned, start=1):
                save_image(aligned[i], out, header_info=header)
    if args.verb >= 1:
        for out in args.stack_matrices:
            print(f"  Matrix: {out}")


def _spikehunt(args, data: torch.Tensor, input_file: str, device: torch.device, verb: int) -> None:
    """-spikehunt: score the raw series for RF spikes; with clean, repair ``data`` in place.

    Runs before estimation so a spiked slice cannot pull the motion fit, and
    on the trimmed series, so reported volumes are offset by -skip_first to
    count from the scan's first volume.
    """
    if args.spikehunt == "none":
        return
    import re

    from fastfuncstuff.processing import spikehunt as spike_lib

    clean = args.spikehunt == "clean"
    plot = args.spikeplot == "yes"
    if verb >= 1:
        print_cli_section("RF spikes")
    tr, slice_times, tsrc = spike_lib.resolve_timing(input_file, args.tpattern, args.TR)
    if slice_times is not None and len(slice_times) != data.shape[1]:
        print(f"  ** {tsrc}: {len(slice_times)} slice times for {data.shape[1]} slices, ignored")
        slice_times = None
    acq = spike_lib.acquisition_window(tr, slice_times, first_volume=args.skip_first)
    # noise scans at the end (NORDIC) are pure noise: hunt on a view without them,
    # so a clean repair still lands in ``data``
    n_noise = spike_lib.trailing_noise_volumes(data)
    if n_noise:
        data = data[: data.shape[0] - n_noise]
        if verb >= 1:
            print(f"  {n_noise} trailing noise volumes left out of the hunt")
    before = data.clone() if (clean and plot) else data
    scan = spike_lib.hunt_spikes(
        before,
        threshold=args.spike_thresh,
        slice_times=slice_times,
        clean=clean,
        out=data if clean else None,
        compute_device=device,
        progress=verb >= 1,
    )
    events = spike_lib.group_events(scan, acq)
    if verb >= 1:
        print(f"  timing: {tsrc}")
        spike_lib.print_report(scan, events, acq, data.shape[0])
        if clean and scan.repair:
            left = 0 if scan.residual is None else len(scan.residual)
            print(
                f"  repaired {len(scan.repair)} slice-volumes before estimation; "
                f"{left} still > {args.spike_thresh:g} after repair"
            )
    if args.prefix is not None:
        stem = parse_prefix(args.prefix).stem
    else:
        stem = re.sub(r"\.nii(\.gz|\.zst)?$", "", Path(input_file).name)
    spike_lib.write_hits_tsv(f"{stem}_spikes.tsv", scan, acq)
    if verb >= 1:
        print(f"  Saved {stem}_spikes.tsv")
    if plot:
        spike_lib.plot_spikehunt(
            f"{stem}_spikehunt.png",
            scan,
            acq,
            before,
            data if clean else None,
            title=Path(input_file).name,
        )
        if verb >= 1:
            print(f"  Saved {stem}_spikehunt.png")


def _run_single_echo(args, input_file: str, device: torch.device, verb: int) -> None:
    """Classic single-input motion correction: estimate and resample one series."""
    t0 = time.time()
    data, header_info = _load_trimmed(input_file, args.skip_first, args.skip_last, verb)
    if verb >= 1:
        print_cli_section("Input")
    if verb >= 1:
        print(f"  File: {input_file}")
        print(f"  Data: {tuple(data.shape)} ({data.shape[0]} volumes, {time.time() - t0:.2f}s)")

    _spikehunt(args, data, input_file, device, verb)

    base_vol, base_index = _parse_base(args, verb)

    # Resampling is only needed if we will emit a corrected series, its mean, or a
    # corrected-series QC map (-save_initial reads the raw data only).
    rec = _qc_record(args, input_file)
    need_aligned = (
        args.prefix is not None
        or _want_reductions(args)
        or _want_corrected_qc(args)
        or rec is not None
    )
    config = _build_config(
        args, device, verb, skip_resample=not need_aligned, base_index=base_index
    )

    if verb >= 1:
        print_cli_section("Estimating motion")
    t1 = time.time()
    result = _run_estimation(args, data, config, header_info, base_vol, input_file, verb)
    if verb >= 1:
        print(f"  Registration: {time.time() - t1:.2f}s")

    if verb >= 1:
        print_cli_section("Outputs")

    # Corrected timeseries (skipped when -prefix is omitted).
    if args.prefix is not None:
        out_path = parse_prefix(args.prefix).as_file()
        with spinner(f"Writing {out_path}", enabled=verb >= 1):
            save_image(result.aligned, out_path, header_info=header_info)

    # Temporal reductions of the corrected series (mean / max / min).
    for dest, which in _TEMPORAL_REDUCTIONS:
        value = getattr(args, dest)
        if value is None:
            continue
        out = _reduction_path(value, which, args.prefix, dest)
        with spinner(f"Writing {which} {out}", enabled=verb >= 1):
            save_image(_reduce_time(result.aligned, which), out, header_info=header_info)

    if _want_qc(args):
        base_path = parse_prefix(args.prefix).as_file()
        _write_qc(args, result.aligned, data, base_path, header_info, verb)

    if args.phase:
        _resample_phase(
            args,
            0,
            1,
            result.matrices_vox,
            config,
            device,
            base_index if base_vol is None else -1,
            data.shape,
            verb,
        )

    _save_estimation_outputs(args, result, header_info, verb)
    computed = _save_censor_outputs(
        args, result, data, input_file, device, verb, qc=rec is not None
    )
    if rec is not None:
        _write_moco_qc(rec, args, result, result.aligned, header_info, input_file, computed, device)
        rec.write(verb)
    _save_motsim(
        args,
        result,
        base_vol if base_vol is not None else data[base_index],
        config,
        device,
        header_info,
        verb,
    )


def _run_multi_echo(
    args,
    input_files: list[str],
    device: torch.device,
    verb: int,
    reg_mean: bool,
    reg_index: int,
) -> None:
    """Multi-echo: estimate motion from one echo (or the cross-echo mean), then
    apply the same transforms to every echo, writing .echo-N outputs."""
    if getattr(args, "tpattern", None) is not None:
        print(
            "Error: -tpattern (slice-timing-aware moco) is single-echo only for now.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.spikehunt != "none":
        # a spike in one echo's readout hits that echo only: it needs per-echo
        # detection, and a repair that leaves the other echoes alone
        print("Error: -spikehunt is single-echo only for now.", file=sys.stderr)
        sys.exit(1)

    n_echoes = len(input_files)
    if verb >= 1:
        print_cli_section("Input")
        which = "mean" if reg_mean else f"echo {reg_index + 1}"
        print(f"  Multi-echo: {n_echoes} echoes; estimation source: {which}")
    base_vol, base_index = _parse_base(args, verb)

    # -me_3depi: take the TE-dependent partition shift out FIRST, so the rigid
    # estimate below sees geometry that is genuinely common to all echoes.
    est = shift_axis = None
    if args.me_3depi:
        est, shift_axis = _estimate_shiftcorr(args, input_files, device, verb)

    # Estimate once — matrices only. Each echo (including the reg echo) is
    # resampled separately below from its own data, so skip Pass 2 here.
    config = _build_config(args, device, verb, skip_resample=True, base_index=base_index)

    # Build the estimation source (one echo, or the per-timepoint mean).
    if reg_mean:
        reg_data, header_info = _load_echo_mean(
            input_files,
            args.skip_first,
            args.skip_last,
            verb,
            est=est,
            axis=shift_axis,
            config=config,
            device=device,
        )
    else:
        reg_data, header_info = _load_trimmed(
            input_files[reg_index], args.skip_first, args.skip_last, verb
        )
        if est is not None:
            reg_data = _partition_correct(reg_data, est, reg_index, shift_axis, config, device)
    if verb >= 1:
        print_cli_section("Estimating motion")
    t1 = time.time()
    if args.engine != "ffs":
        result = _external_estimation(args, reg_data, config, header_info, base_vol, verb)
    else:
        result = moco(reg_data, config, header_info=header_info, base_vol=base_vol)
    _, nz_, ny_, nx_ = reg_data.shape
    vol_shape = (int(nz_), int(ny_), int(nx_))
    if verb >= 1:
        print(f"  Registration: {time.time() - t1:.2f}s")
    # The dfile's post-alignment RMS must be measured against the SHIFT-CORRECTED
    # base, since that is the geometry the matrices were estimated in.
    reg_base_shifted = reg_data[base_index].clone() if est is not None else None
    # The MotSim reference, grabbed before the estimation series is freed. It is
    # the reg echo's base, which is the volume the matrices below describe.
    motsim_base = (
        None
        if args.motsim is None
        else (base_vol if base_vol is not None else reg_data[base_index].clone())
    )
    rec = _qc_record(args, input_files[0])
    qc_echo = 0 if reg_mean else reg_index
    computed = _save_censor_outputs(
        args, result, reg_data, input_files[qc_echo], device, verb, qc=rec is not None
    )
    del reg_data  # free the estimation series before loading echoes for resampling

    write_series = args.prefix is not None
    write_reductions = _want_reductions(args)
    want_qc = _want_qc(args)

    # Resample each echo with the shared matrices and write .echo-N outputs.
    if write_series or write_reductions or want_qc or rec is not None:
        # Normally the base volume is copied through verbatim to spare it an
        # interpolation. With -me_3depi it must NOT be: its own shift correction
        # is nonzero and lives in the matrix we are about to fold.
        base_copy_idx = -1 if est is not None else (base_index if base_vol is None else -1)
        dtype = torch.float32
        if verb >= 1:
            print_cli_section("Resampling and outputs")
        for i, path in enumerate(input_files):
            echo_num = i + 1
            echo, echo_hdr = _load_trimmed(path, args.skip_first, args.skip_last, verb)

            # Fold this echo's partition shift into the shared rigid matrices, so
            # motion and shift reach the output through ONE interpolation.
            matrices = result.matrices_vox
            if est is not None:
                matrices = _fold_partition(matrices, est, i, shift_axis)

            # Post-alignment RMS is only wired into the dfile, which reports the
            # reg echo's motion — compute it just for that echo when -dfile is set.
            base_est = None
            if not reg_mean and i == reg_index and args.dfile is not None:
                if base_vol is not None:
                    bsrc = base_vol
                elif reg_base_shifted is not None:
                    bsrc = reg_base_shifted
                else:
                    bsrc = echo[base_index]
                base_est = _blur_volume(bsrc.to(device=device, dtype=dtype), args.blur)

            if verb >= 1:
                print(f"Resampling echo {echo_num} with {config.final_interp}: {path}")
            aligned, rms_after = resample_timeseries(
                echo,
                matrices,
                config,
                device,
                base_copy_idx=base_copy_idx,
                base_est=base_est,
                disable_pbar=verb == 0,
            )
            if base_est is not None:
                result.rms_after = rms_after  # feed the dfile written after the loop

            if write_series:
                out_path = entity_path(parse_prefix(args.prefix).as_file(), echo=echo_num)
                with spinner(f"Writing {out_path}", enabled=verb >= 1):
                    save_image(aligned, out_path, header_info=echo_hdr)

            for dest, which in _TEMPORAL_REDUCTIONS:
                value = getattr(args, dest)
                if value is None:
                    continue
                echo_prefix = (
                    entity_path(parse_prefix(args.prefix).as_file(), echo=echo_num)
                    if args.prefix
                    else None
                )
                out_path = _reduction_path(
                    value
                    if value is _MEAN_FROM_PREFIX
                    else _echo_reduction(value, which, echo_num),
                    which,
                    echo_prefix,
                    dest,
                )
                with spinner(f"Writing {which} {out_path}", enabled=verb >= 1):
                    save_image(_reduce_time(aligned, which), out_path, header_info=echo_hdr)

            if want_qc:
                base_path = entity_path(parse_prefix(args.prefix).as_file(), echo=echo_num)
                _write_qc(args, aligned, echo, base_path, echo_hdr, verb)

            if rec is not None and i == qc_echo:
                rec.info["qc_echo"] = echo_num
                _write_moco_qc(rec, args, result, aligned, echo_hdr, path, computed, device)

            if args.phase:
                # This echo's matrices, partition shift folded in: the shift moves the
                # complex image, so the phase must take the identical resample.
                _resample_phase(
                    args, i, n_echoes, matrices, config, device, base_copy_idx, echo.shape, verb
                )

            del echo, aligned
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _save_estimation_outputs(args, result, header_info, verb)
    if rec is not None:
        rec.write(verb)
    if motsim_base is not None:
        _save_motsim(args, result, motsim_base, config, device, header_info, verb)
    if est is not None:
        _save_shiftcorr_params(args, result, est, shift_axis, header_info, vol_shape, verb)


if __name__ == "__main__":
    main()
