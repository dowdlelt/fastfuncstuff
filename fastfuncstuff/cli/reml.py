#!/usr/bin/env python3
"""
ffs_reml - Fast ARMA(1,1) GLM for fMRI using GPU acceleration

This is a PyTorch/GPU-accelerated implementation of AFNI's 3dREMLfit,
providing 5-50x speedup for ARMA(1,1) prewhitened GLM fitting.

Basic usage:
    ffs_reml -input func.nii.gz -matrix X.xmat.1D -Rnuisance stats_REML

For help:
    ffs_reml -help
"""

import argparse
import contextlib
import os
import re
import sys
import tempfile
from pathlib import Path

# Reduce CUDA fragmentation: groups allocate/free n_time×n_time Cholesky tensors
# in a loop while a multi-GB grid stays resident — exactly the workload
# expandable_segments was built for. Must be set before `import torch`.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

try:
    import nibabel as nib  # noqa: F401 — availability check
except ImportError:
    print("ERROR: nibabel is required. Install with: pip install nibabel")
    sys.exit(1)

# Import fastfuncstuff modules
try:
    from fastfuncstuff.analysis import analyze_from_design_matrix
    from fastfuncstuff.cli_utils import (
        add_bids_events_args,
        add_cv_strategy_arg,
        add_device_arg,
        add_microtime_offset_arg,
        add_noise_ceiling_args,
        add_noise_comps_arguments,
        add_onset_offset_arg,
        add_ortvec_arguments,
        add_round_onsets_arguments,
        add_trim_args,
        add_verbose_arg,
        append_nuisance_blocks_to_design_info,
        apply_onset_rounding,
        apply_trim_to_timing,
        build_nuisance_block_diag,
        build_nuisance_per_run,
        collect_noise_comp_blocks,
        collect_nuisance_blocks,
        compute_run_lengths,
        has_imaging_ext,
        microtime_offset_bins,
        output_file,
        parse_cv_strategy,
        parse_device_arg,
        parse_input_files,
        parse_prefix,
        polort_column_labels,
        resolve_event_filters,
        resolve_microtime_dt,
        resolve_microtime_offset,
        resolve_polort,
        setup_device,
        trim_spec_from_args,
        xmat_nuisance_per_run,
    )
    from fastfuncstuff.design.stim_vec import (
        add_stim_vec_arguments,
        append_stim_vecs_to_task_design,
        build_stim_vec_design,
        collect_stim_vec_blocks,
        resolve_stim_vec_hrf,
    )
    from fastfuncstuff.glm.outputs import (
        slice_glm_results,
        write_glm_bucket_as_nifti,
        write_single_trials_output,
    )
    from fastfuncstuff.io.afni import (
        get_tr_from_file,
        load_and_concatenate_runs,
        load_nifti,
        nifti_shape,
        read_afni_design_matrix,  # noqa: F401 — re-imported in sub-function but also used at module scope
        read_nifti_header,
        replace_afni_extension,
        save_nifti,
    )
    from fastfuncstuff.processing.roi_collapse import add_roi_args
    from fastfuncstuff.surface.ribbon_args import add_depth_args, depth_requested
    from fastfuncstuff.utils import (
        cpu_if_mps,
        gaussian_blur_3d,
        scale_to_percent_signal,
    )
except ImportError as e:
    print(f"ERROR: Could not import fastfuncstuff: {e}")
    print("Make sure fastfuncstuff is installed: pip install -e .")
    sys.exit(1)


def parse_grid_arg(grid_str: str) -> torch.Tensor:
    """
    Parse a grid argument into a 1D tensor of float values.

    Accepted formats:
      start:stop:num   Linspace range, e.g.  0.025:0.9:32  or  -0.9:0.9:65
                       (colon separator avoids argparse negative-number issues)
      v1,v2,v3,...     Explicit list, e.g.   0.1,0.2,0.3,0.5,0.7,0.9
      start,stop,num   Legacy linspace (3 comma-sep values, last is integer ≥ 2)
    """
    grid_str = grid_str.strip()

    # ── Colon-separated linspace: start:stop:num ─────────────────────────────
    if ":" in grid_str:
        parts = grid_str.split(":")
        if len(parts) != 3:
            print(f"ERROR: colon range must be start:stop:num, got '{grid_str}'")
            sys.exit(1)
        try:
            start, stop, num = float(parts[0]), float(parts[1]), int(parts[2])
        except ValueError:
            print(f"ERROR parsing range '{grid_str}'")
            sys.exit(1)
        if num < 2:
            print(f"ERROR: num_points must be >= 2 in '{grid_str}'")
            sys.exit(1)
        return torch.linspace(start, stop, num)

    # ── Comma-separated: explicit list or legacy start,stop,num ──────────────
    parts = grid_str.split(",")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        print(f"ERROR: could not parse grid values '{grid_str}'")
        sys.exit(1)

    # Legacy detection: exactly 3 values where the last is a whole number ≥ 2
    if len(values) == 3 and values[2] == int(values[2]) and int(values[2]) >= 2:
        start, stop, num = values[0], values[1], int(values[2])
        return torch.linspace(start, stop, num)

    # Explicit list
    if len(values) < 1:
        print(f"ERROR: grid must have at least one value: '{grid_str}'")
        sys.exit(1)
    return torch.tensor(values)


def _extract_grid_args(argv: list[str]) -> tuple[list[str], str | None, str | None]:
    """
    Pull -a_grid / -b_grid values out of argv before argparse sees them.

    argparse cannot handle option values that start with '-' unless they look
    like bare negative numbers (e.g. '-0.9' is fine, but '-0.9,0.9,65' is not).
    Extracting these manually sidesteps the issue entirely.
    """
    a_grid_str: str | None = None
    b_grid_str: str | None = None
    new_argv: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("-a_grid", "--a_grid") and i + 1 < len(argv):
            a_grid_str = argv[i + 1]
            i += 2
            continue
        if tok in ("-b_grid", "--b_grid") and i + 1 < len(argv):
            b_grid_str = argv[i + 1]
            i += 2
            continue
        if tok.startswith(("-a_grid=", "--a_grid=")):
            a_grid_str = tok.split("=", 1)[1]
            i += 1
            continue
        if tok.startswith(("-b_grid=", "--b_grid=")):
            b_grid_str = tok.split("=", 1)[1]
            i += 1
            continue
        new_argv.append(tok)
        i += 1
    return new_argv, a_grid_str, b_grid_str


def detect_format(filepath: str) -> str:
    """Detect file format from extension"""
    p = Path(filepath)
    if p.suffix == ".gz" and p.stem.endswith(".nii"):
        return "nii.gz"
    elif p.suffix in [".nii"]:
        return "nii"
    elif "+orig" in p.name or "+tlrc" in p.name:
        return "afni"
    else:
        # Default to nifti
        return "nii.gz"


def extract_onset_times_from_design(design_matrix: np.ndarray, column_indices: list) -> list:
    """
    Extract onset times for stimulus columns from design matrix.

    For each stimulus column, finds the first timepoint where the column becomes non-zero.
    This represents the onset time of that stimulus.

    Parameters
    ----------
    design_matrix : np.ndarray
        Design matrix (n_timepoints, n_regressors)
    column_indices : list of int
        Column indices to extract onset times for

    Returns
    -------
    onset_times : list of int
        Onset timepoint for each column (same length as column_indices)
    """
    onset_times = []

    for col_idx in column_indices:
        column = design_matrix[:, col_idx]

        # Find first non-zero timepoint
        nonzero_indices = np.nonzero(column)[0]

        if len(nonzero_indices) > 0:
            onset_time = int(nonzero_indices[0])
        else:
            # Column is all zeros - use large value to sort to end
            onset_time = len(column) + col_idx  # Add col_idx to maintain stable sort

        onset_times.append(onset_time)

    return onset_times


def create_parser():
    """Create argument parser"""
    parser = FfsArgumentParser(
        description="ffs_reml - Fast GPU-accelerated ARMA(1,1) GLM fitting",
        formatter_class=FfsHelpFormatter,
        epilog="""
Examples:
  # Basic REML analysis with main bucket output
  ffs_reml -input func.nii.gz -matrix X.xmat.1D -Rbuck stats_REML
  
  # Multiple runs
  ffs_reml -input "run1.nii.gz run2.nii.gz run3.nii.gz" \\
             -matrix X.xmat.1D -Rbuck stats_REML
  
  # With all outputs
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rbuck stats_REML -Rvar params_REML \\
             -Rfitts fitts_REML -Rerrts errts_REML \\
             -Rbeta betas_only_REML -fout -tout -rout
  
  # With OLS comparison
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rbuck stats_REML -Obuck stats_OLS
  
  # Nuisance regressors only
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rnuisance nuisance_REML -Onuisance nuisance_OLS

  # Single-trial outputs (reordered by onset time)
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rbuck stats_REML -single_trials movie
  # Creates: ols_movie_single.nii.gz, reml_movie_single.nii.gz

  # Wider ARMA grid (default matches AFNI: a in [0,0.8], b in [-0.8,0.8])
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rbuck stats_REML -use_double \\
             -a_grid 0:0.9:10 -b_grid -0.9:0.9:19

  # Manual batch size control (for memory tuning)
  ffs_reml -input func.nii.gz -matrix X.xmat.1D \\
             -Rbuck stats_REML -batch_size 2000
        """,
    )

    # Required arguments
    required = parser.add_argument_group("Required Arguments")
    required.add_argument(
        "-input",
        nargs="+",
        required=True,
        help="Input fMRI dataset(s). Can be single file, multiple files, or glob patterns (e.g., run*.nii.gz)",
    )
    required.add_argument(
        "-matrix",
        required=False,
        help="Design matrix file (X.xmat.1D from 3dDeconvolve). Mutually exclusive with -onsets / -events / -spec.",
    )
    required.add_argument(
        "-spec",
        required=False,
        help="ffs_design_spec TOML file. Compiled to <specname>.xmat.1D before "
        "the GLM runs (so REML errors out fast on a bad spec rather than "
        "after a long data load). Mutually exclusive with -matrix / -onsets / -events.",
    )
    required.add_argument(
        "-xmat",
        required=False,
        help="When using -spec, override the auto-derived output xmat path "
        "(default: <specname>.xmat.1D in the spec's directory, which is "
        "rewritten on every run). A path named here is NOT overwritten "
        "without -overwrite. Ignored without -spec.",
    )
    required.add_argument(
        "-overwrite",
        action="store_true",
        help="Allow -spec compile to overwrite an existing -xmat output. Only "
        "needed for an -xmat path you named yourself: the auto-derived "
        "<specname>.xmat.1D is always rebuilt from the spec.",
    )

    # Output arguments - REML
    reml_out = parser.add_argument_group("REML Output Options")
    reml_out.add_argument(
        "-Rvar",
        help="Output REML variance parameters (up to 5 volumes: a, b, lambda, StDev, -LogLik)",
    )
    reml_out.add_argument(
        "-Rlklhd",
        dest="Rlklhd",
        metavar="PREFIX",
        help="Output full REML likelihood surface: 4D NIfTI with one sub-brik per valid "
        "(a,b) grid point (~117 sub-briks). Sub-brik k = L(a_k, b_k) per voxel. "
        "Sub-briks are labeled 'a=0.00_b=0.30' etc. Argmin sub-brik identifies "
        "the selected (a,b) pair for each voxel.",
    )
    reml_out.add_argument(
        "-load_Rvar",
        help="Load precomputed ARMA parameters from this file to skip the grid search "
        "(saves ~80%% compute time on re-runs). Must be a -Rvar output from a "
        "previous run. If not specified, the grid search always runs from scratch.",
    )
    reml_out.add_argument("-Rbuck", help="Output REML betas + statistics (main bucket output)")
    reml_out.add_argument("-Rbeta", help="Output REML betas only (no statistics)")
    reml_out.add_argument(
        "-Rnuisance", help="Output REML betas + statistics for NUISANCE regressors only"
    )
    reml_out.add_argument(
        "-nuisance_summary",
        metavar="PREFIX",
        default=None,
        help="Where each nuisance regressor, and each GROUP of them, did work: a bucket "
        "with, per group (motion, motion derivatives, physio card / resp / rvt, dsort, "
        "drift...) and then per column of it, the size of its fitted signal first and its "
        "significance last -- PSC (temporal SD of the fitted signal, %% of the voxel "
        "mean), R2unique (share of the voxel's variance lost without it; approximate: "
        "whitened F, unwhitened R2), R2partial (share of what the rest leaves; exact), "
        "then the group's Wald F / the column's t (AFNI stat-tagged). Columns lead with "
        "their Coef; drift (degree >= 1, run means left out) gets the group only. Groups come from the column labels "
        "(mot_demean.r01[3] -> mot_demean, ffs_physio card.c1 -> card) or "
        "-nuisance_group. Works on -events/-onsets/-spec designs too (their nuisance "
        "betas are otherwise not kept). Off by default: one joint test per group and "
        "column inside the fit, and a bucket of ~5 bricks per nuisance column.",
    )
    reml_out.add_argument(
        "-nuisance_group",
        nargs=2,
        action="append",
        metavar=("NAME", "REGEX"),
        default=None,
        help="With -nuisance_summary: nuisance columns whose label matches REGEX form "
        "group NAME (checked before the label-derived default). Repeatable, first "
        "match wins. E.g. -nuisance_group motion 'mot_(demean|deriv)'.",
    )
    reml_out.add_argument("-Rfitts", help="Output REML fitted model time series")
    reml_out.add_argument("-Rerrts", help="Output REML residuals")
    reml_out.add_argument("-Rwherr", help="Output REML whitened residuals")
    reml_out.add_argument(
        "-save_clean",
        "-save-clean",
        dest="save_clean",
        metavar="PATH",
        help="Save a nuisance-removed ('clean') timeseries: the raw data minus the "
        "fitted nuisance signal (everything NOT a stimulus column — polynomials, "
        "motion, etc.), with the per-voxel temporal mean added back so the series "
        "sits at the original signal level. Equals task_fit + residuals + mean. "
        "Because the GLM fits task and nuisance jointly, the task keeps variance a "
        "plain projection would leak into nuisance. Off by default; requires the full "
        "design (not StimBots/StimTops-filtered).",
    )
    reml_out.add_argument(
        "-save_nuisance",
        "-save-nuisance",
        dest="save_nuisance",
        metavar="PATH",
        help="Save the reconstructed nuisance-only timeseries (fitted nuisance "
        "regressors × their betas) — the signal -save_clean removes. Off by default.",
    )
    reml_out.add_argument(
        "-save_taskfit",
        "-save-taskfit",
        dest="save_taskfit",
        metavar="PATH",
        help="Save the pure task fit (stimulus columns × their betas), with NO "
        "residual and NO mean. This is the smooth model signal; -save_clean is the "
        "same task fit PLUS the residual (and baseline). Comparing the two shows what "
        "the model explains vs. what it leaves as noise. Off by default. Together with "
        "-save_nuisance and -Rerrts it gives the exact partition data = taskfit + "
        "nuisance + residual.",
    )
    reml_out.add_argument(
        "-save_per_run_polort",
        "-save-per-run-polort",
        dest="save_per_run_polort",
        action="store_true",
        help="Modifier for -save_clean: instead of adding back one per-voxel grand "
        "mean, keep each run's fitted polort-0 baseline (the per-run means). Preserves "
        "run-to-run offsets rather than collapsing them to a common level. No effect "
        "without -save_clean.",
    )

    # Whole-dataset diagnostics: cheap maps that fall out of data already resident
    # during the fit (the one point the entire timeseries is in RAM). See
    # glm/reml_diagnostics.py. Any of these forces the manual load path.
    diag_out = parser.add_argument_group("Whole-dataset Diagnostics")
    diag_out.add_argument(
        "-save_grandmean",
        "-save-grandmean",
        dest="save_grandmean",
        metavar="PATH",
        help="Save the grand mean (per-voxel temporal mean, BEFORE scaling) as NIfTI.",
    )
    diag_out.add_argument(
        "-save_tsnr",
        "-save-tsnr",
        dest="save_tsnr",
        metavar="PREFIX",
        help="Save temporal-SNR maps: PREFIX.raw_tsnr (mean/std of the scaled data; "
        "requires -do_scale) and, when residuals are available, PREFIX.resid_tsnr_ols "
        "/ PREFIX.resid_tsnr_reml (scaled mean / residual std).",
    )
    diag_out.add_argument(
        "-save_acf",
        "-save-acf",
        dest="save_acf",
        metavar="PREFIX",
        help="Save per-run spatial ACF / effective FWHM of the residuals (3dFWHMx-style, "
        "a*exp(-r^2/2b^2)+(1-a)*exp(-r/c)) as PREFIX.fwhmx_ols.txt / .fwhmx_reml.txt.",
    )
    diag_out.add_argument(
        "-save_mask",
        "-save-mask",
        dest="save_mask",
        metavar="PATH",
        help="Save the diagnostics brain mask as NIfTI. When no -mask is given, this "
        "is the automask computed from the grand mean (the same mask -save_acf / "
        "-save_tsnr use). No-op if -mask was supplied (that mask is already on disk).",
    )
    diag_out.add_argument(
        "-clustsim",
        action="store_true",
        help="Monte-Carlo cluster-size thresholds (3dClustSim) for the stat bucket, "
        "attached to its header so the AFNI viewer reports cluster significance. "
        "The ACF comes from this fit's own residuals -- already in memory, estimated "
        "per run and averaged -- so no residual dataset is written and no .1D is "
        "parsed back in. Needs a mask (-mask, else the automask of the grand mean).",
    )
    diag_out.add_argument(
        "-clustsim_null",
        choices=("acf", "resid"),
        default=None,
        help="-clustsim's null fields. acf: noise with the residuals' mixed ACF "
        "(3dClustSim; stationary by construction). resid: random Gaussian-weighted sums "
        "of this fit's own residual time points, which carry their real spatial "
        "covariance -- the heavy tail, and smoothness that varies across the brain. On "
        "a half-rough, half-smooth null field the ACF table's real false-positive rate "
        "was 0.17 at a nominal 0.05, the residual table's 0.050; on a stationary field "
        "both were ~0.05; on real cortex the two tables differed ~3x at p=0.01. "
        "RECOMMENDED: resid -- above all with -blur_to_local / -blur_to_tsnr, which make "
        "smoothness vary on purpose. Default acf, for 3dClustSim compatibility.",
    )
    diag_out.add_argument(
        "-clustsim_recipe",
        choices=("ffs", "afni"),
        default="ffs",
        help="-clustsim's null field under -clustsim_null acf, as ffs_clustsim -recipe. "
        "ffs: exactly the residuals' ACF. afni: 3dClustSim's, whose kernel crop leaves "
        "the band around Nyquist unfilled, so its thresholds come out 2-7%% larger; "
        "for tables that match an afni_proc run.",
    )
    diag_out.add_argument(
        "-clustsim_niter",
        "-clustsim-niter",
        dest="clustsim_niter",
        type=int,
        default=10000,
        metavar="N",
        help="Monte-Carlo iterations for -clustsim. Below ~2000 the tail of the "
        "table is too noisy to trust.",
    )
    diag_out.add_argument(
        "-clustsim_prefix",
        "-clustsim-prefix",
        dest="clustsim_prefix",
        metavar="PREFIX",
        help="Where to write the -clustsim .1D / .niml / .mask side files "
        "(default: a <bucket>_clustsim/ directory beside the bucket). There are "
        "twenty of them and they share the bucket's stem, so they get their own "
        "folder rather than burying it. The tables are in the bucket's header "
        "either way; these are the readable copy.",
    )
    diag_out.add_argument(
        "-adjust_dof",
        "-adjust-dof",
        dest="adjust_dof",
        metavar="MAP|N",
        default=None,
        help="After writing the stat buckets, correct their degrees of freedom "
        "(e.g. for NORDIC component removal): subtract N (a number) or a per-voxel "
        "map of lost dof, convert each t/F sub-brick to a z-score at the new dof, "
        "and insert it (Coef,Tstat -> Coef,Tstat,Zstat). Applies to -Obuck/-Rbuck. "
        "Voxels with new dof<=0 are flagged in a *_invalid_dof map. Same as "
        "running ffs_util_updatedof on the outputs.",
    )

    # Output arguments - OLS
    ols_out = parser.add_argument_group("OLS Output Options (for comparison)")
    ols_out.add_argument("-Obuck", help="Output OLS betas + statistics (main bucket output)")
    ols_out.add_argument("-Obeta", help="Output OLS betas only (no statistics)")
    ols_out.add_argument(
        "-Onuisance", help="Output OLS betas + statistics for NUISANCE regressors only"
    )
    ols_out.add_argument("-Oerrts", help="Output OLS residuals (the OLS-baseline errts)")
    ols_out.add_argument("-Ofitts", help="Output OLS fitted model time series")

    # FDR options
    fdr_group = parser.add_argument_group("FDR Options")
    fdr_group.add_argument(
        "-add_fdr",
        action="store_true",
        help=(
            "Compute and store AFNI FDRCURVE attributes for every stat sub-brick "
            "in -Rbuck / -Obuck / -Rnuisance / -Onuisance outputs (matches AFNI's "
            "3drefit -addFDR behavior). The GUI / fdrval can then read q from a "
            "threshold without re-running BH."
        ),
    )

    input_group = parser.add_argument_group("Run Ordering / Timing Validation")
    input_group.add_argument(
        "-sort",
        "-sort_runs",
        "-sort-runs",
        dest="sort_runs",
        action="store_true",
        help=(
            "Reorder runs into acquisition order by (session, task, run) parsed from the "
            "filenames, instead of using -input order as given. The same permutation is "
            "applied to -events so pairing is preserved. Useful when runs were listed "
            "ad hoc and you want concatenation (and single-trial output) in true time "
            "order. Not compatible with -onsets (those files are per-condition, with one "
            "line per run, so run order is baked into the file)."
        ),
    )
    input_group.add_argument(
        "-allow_late_events",
        "-allow-late-events",
        dest="allow_late_events",
        action="store_true",
        help=(
            "Events whose onset falls at or after the end of their run (a scan stopped "
            "early while the stimulus kept going) are dropped with a warning by default. "
            "It is an error only when dropping them leaves a condition with no events in "
            "any run, which usually means the timing files are paired with the wrong runs; "
            "this flag drops them and continues even then."
        ),
    )

    # Special output options
    special_out = parser.add_argument_group("Special Output Options")
    special_out.add_argument(
        "-single_trials",
        "-single-trials",
        dest="single_trials",
        type=str,
        default=None,
        metavar="LABEL",
        help=(
            "Single-trial mode. Rebuilds the design so each event onset is its own "
            "regressor (GLMsingle-style) and fits trial-specific betas, then writes "
            "them ordered chronologically. LABEL is inserted into filenames: "
            "ols_LABEL_single.nii.gz, reml_LABEL_single.nii.gz. Requires -events or "
            "-onsets/-durations; not compatible with -matrix or FIR/TENT. Combines "
            "with -hrfopt_prefix for per-voxel HRFs (unlike -beta_cv, which is "
            "canonical-HRF only)."
        ),
    )

    # Statistics options
    stats_opts = parser.add_argument_group("Statistics Options")
    stats_opts.add_argument(
        "-fout",
        action="store_true",
        help="Add an F-statistic per stimulus (over all its columns, after its last "
        "coefficient) and per contrast (after its t) to -Rbuck/-Obuck, as 3dREMLfit "
        "-fout does. Full_Fstat is written either way.",
    )
    stats_opts.add_argument(
        "-tout", action="store_true", help="Include t-statistics in output buckets"
    )
    stats_opts.add_argument(
        "-rout",
        action="store_true",
        help="Include R² statistics in output buckets (total model R²)",
    )
    stats_opts.add_argument(
        "-rpartial",
        nargs="?",
        const="full",
        choices=["full", "task"],
        help="Include partial R² per condition in output buckets. "
        "'full' (default): partial R² as proportion of total variance. "
        "'task': partial R² as proportion of variance remaining after nuisance regressors (more interpretable for task effects). "
        "NOTE: Partial R² values do NOT sum to total R² (they sum to MORE due to shared variance between regressors).",
    )
    stats_opts.add_argument(
        "-r2semipartial",
        nargs="?",
        const="full",
        choices=["full", "task"],
        help="Include semi-partial R² (squared part correlation) per condition in output buckets. "
        "'full' (default): semi-partial R² as proportion of total variance. "
        "'task': semi-partial R² as proportion of variance remaining after nuisance regressors. "
        "Semi-partial R² shows unique variance contribution and DOES sum to total R² (additive contributions). "
        "Formula: r²_semi = (R²_full - R²_without_regressor)",
    )
    stats_opts.add_argument(
        "-beta_cv",
        action="store_true",
        help="Use beta-space cross-validation (GLMsingle-style). "
        "Fits single-trial model once on all data with ARMA(1,1) prewhitening, "
        "evaluates R² on condition-averaged vs individual trial betas across folds. "
        "Requires -onsets (not -matrix). "
        "NOTE: This is different from -single_trials (which reorders output by onset time).",
    )
    stats_opts.add_argument(
        "-xval_r2",
        "-xval-r2",
        dest="xval_r2",
        action="store_true",
        help="Cross-validated R² on the condition-level design: betas fitted on "
        "the training runs predict each held-out run's timecourse (LORO by "
        "default, see -cv_strategy). The ARMA(1,1) parameters are NOT "
        "re-estimated per fold -- they are reused from the whole-data fit, so "
        "only the betas are refitted. That leaks slightly, but into the noise "
        "model rather than the betas that generate the prediction, and it avoids "
        "multiplying the tool's most expensive stage by the fold count. R² is "
        "reported in unwhitened units, so it is directly comparable to "
        "ffs_denoise and ffs_hrfopt. Written to {prefix}_xval_r2.nii.gz.",
    )
    stats_opts.add_argument(
        "-cv_design",
        "-cv-design",
        dest="cv_design",
        choices=["condition", "single"],
        default=None,
        help="Which design the cross-validation is scored against, spelled the "
        "same way as in ffs_denoise / ffs_hrfopt. 'condition' is equivalent to "
        "-xval_r2 (held-out run timecourses); 'single' is equivalent to -beta_cv "
        "(held-out trial betas). Given either, the corresponding flag is set for "
        "you; -beta_cv and -xval_r2 remain accepted.",
    )
    add_cv_strategy_arg(stats_opts)
    add_noise_ceiling_args(
        stats_opts,
        stage_note="Requires -xval_r2, whose folds it shares so the ceiling and "
        "the R2 are measured on the same held-out timepoints.",
    )

    # ARMA grid options
    arma_opts = parser.add_argument_group("ARMA(1,1) Grid Options")
    arma_opts.add_argument(
        "-a_grid",
        help=(
            "AR parameter grid. Default matches AFNI 3dREMLfit:\n"
            "  0:0.8:9  (i.e. [0.0, 0.1, ..., 0.8], step=0.1, MAXa=0.8)\n"
            "Three formats accepted:\n"
            "  start:stop:num  — linspace, e.g.  0:0.9:10  (widen MAXa to 0.9)\n"
            "  v1,v2,...       — explicit list, e.g.  0.1,0.3,0.5,0.7,0.9\n"
            "  start,stop,num  — legacy linspace, e.g.  0,0.9,10\n"
            "Stationary AR values must be strictly below 1; e.g. 0:0.99:100 "
            "covers slow noise at fast TRs. Check residual whiteness."
        ),
    )
    arma_opts.add_argument(
        "-b_grid",
        help=(
            "MA parameter grid. Default matches AFNI 3dREMLfit:\n"
            "  -0.8:0.8:17  (i.e. [-0.8, -0.7, ..., 0.7, 0.8], step=0.1, MAXb=0.8)\n"
            "Three formats accepted:\n"
            "  start:stop:num  — linspace, e.g.  -0.9:0.9:19  (widen MAXb to 0.9)\n"
            "  v1,v2,...       — explicit list, e.g.  -0.5,-0.2,0.0,0.2,0.5\n"
            "  start,stop,num  — legacy linspace, e.g.  -0.9,0.9,19\n"
            "Invertible MA values must have absolute value strictly below 1."
        ),
    )
    arma_opts.add_argument(
        "-afni_mode",
        "-afni-mode",
        action="store_true",
        help=(
            "Match AFNI 3dREMLfit byte-for-byte on the small (a,b) divergences "
            "instead of FFS's more-accurate defaults. Switches three things to "
            "AFNI's choices: banded covariance (corcut=1e-4 truncation) instead "
            "of the exact dense Toeplitz; the coarser hierarchical search top "
            "level; and dropping near-white grid points (0<lam<corcut). "
            "Default OFF — FFS is at least as accurate. Use only for AFNI parity."
        ),
    )
    arma_opts.add_argument(
        "-grid_batching",
        action="store_true",
        help=(
            "Force grid batching mode (low memory, slightly slower). "
            "Processes all voxels for each (a,b) pair instead of precomputing the full grid. "
            "Memory: ~3 GB regardless of grid size. "
            "Default: auto-detect (uses grid batching if grid > 8 GB). "
            "Best for: long timeseries, double precision, limited GPU memory."
        ),
    )
    arma_opts.add_argument(
        "-no_grid_batching",
        action="store_true",
        help=(
            "Force full grid precomputation (AFNI approach, faster but more memory). "
            "Precomputes all Cholesky factorizations once, then reuses for all voxels. "
            "Memory: can be 10+ GB with long timeseries and double precision. "
            "Default: auto-detect (uses full grid if grid ≤ 8 GB). "
            "Best for: short timeseries, float32, abundant GPU memory."
        ),
    )
    arma_opts.add_argument(
        "-exhaustive",
        action="store_true",
        help=(
            "Force exhaustive 117-point (a,b) grid search on CPU. Default on "
            "CPU is AFNI-style hierarchical descent (matches 3dREMLfit, ~3x "
            "fewer pair evaluations). GPU always uses exhaustive. Required "
            "when -Rlklhd is set since the likelihood surface needs every "
            "grid point evaluated."
        ),
    )

    # Processing options
    proc_opts = parser.add_argument_group("Processing Options")
    proc_opts.add_argument(
        "-use_double",
        action="store_true",
        help="Use double precision (float64) - matches AFNI exactly, ~2x memory, ~1.5x slower",
    )
    proc_opts.add_argument("-mask", help="Mask file to restrict analysis")
    add_roi_args(proc_opts)
    add_depth_args(parser.add_argument_group("ROI depth sampling (with -atlas/-rois)"))
    proc_opts.add_argument(
        "-roi_maps",
        "-roi-maps",
        dest="roi_maps",
        action="store_true",
        help=(
            "With -atlas/-rois: ALSO write the usual voxel volumes (-Rbuck, -Rvar, ...), each "
            "ROI's value painted into its voxels (a display aid; there is no within-ROI "
            "structure).  Needs a single 3-D label map.  Without it ROI mode writes only "
            "{Rbuck stem}_roi.tsv and the text response curves."
        ),
    )

    # ── Missing-data handling ────────────────────────────────────────────────
    # A voxel can be in-mask and still be dead in some runs (coverage that moves
    # between sessions, a subject who moved on the last run). Those rows assert
    # "response = 0" against a nonzero regressor, diluting beta while deflating
    # sigma2 by the same factor -- the t-stat barely moves, so it is silent.
    missing_opts = parser.add_argument_group("Missing-Data Options")
    missing_opts.add_argument(
        "-no_guard",
        "-no-guard",
        dest="no_guard",
        action="store_true",
        help="Disable the default missing-data guard. By default ffs_reml drops "
        "from the analysis mask any voxel that is constant within a run, hits "
        "exact zeros within a run, or goes negative for a run — all of which "
        "silently corrupt the betas and deflate the noise variance. Use this "
        "only if you know your data has none of those.",
    )
    missing_opts.add_argument(
        "-handle_missing",
        "-handle-missing",
        dest="handle_missing",
        action="store_true",
        help="Instead of only dropping partially-valid voxels, rescue them: "
        "group them into families sharing a run-validity pattern, refit each "
        "family against its own censored design, and record the per-voxel dof "
        "lost. Statistics for those voxels are valid only after the z-conversion "
        "(-adjust_dof), because their dof differs from the bucket header's.",
    )
    missing_opts.add_argument(
        "-save_runmask",
        "-save-runmask",
        dest="save_runmask",
        metavar="FILE",
        default=None,
        help="Where to write the 4D (X,Y,Z,n_runs) run-inclusion mask: volume r "
        "is 1 where run r contributed to that voxel's fit. Feeds "
        "ffs_util_updatedof -adjust_dof_set so a per-run dof cost (e.g. NORDIC) "
        "is charged only for the runs a voxel actually used. Written "
        "automatically under -handle_missing as <bucket>_runmask.nii.gz; this "
        "flag only overrides the path.",
    )
    missing_opts.add_argument(
        "-save_dofloss",
        "-save-dofloss",
        dest="save_dofloss",
        metavar="FILE",
        default=None,
        help="Where to write the per-voxel dof lost to missing-data censoring, "
        "ready to pass straight to -adjust_dof (or to sum with a NORDIC map). "
        "Written automatically under -handle_missing as "
        "<bucket>_dofloss.nii.gz; this flag only overrides the path.",
    )
    missing_opts.add_argument(
        "-no_runmask",
        "-no-runmask",
        dest="no_runmask",
        action="store_true",
        help="Do not write the run-inclusion mask that -handle_missing writes by default.",
    )
    missing_opts.add_argument(
        "-no_dofloss",
        "-no-dofloss",
        dest="no_dofloss",
        action="store_true",
        help="Do not write the dof-loss map that -handle_missing writes by "
        "default. You almost certainly want it: without it the bucket's t-stats "
        "sit at the header dof, which is wrong for every rescued voxel.",
    )
    missing_opts.add_argument(
        "-guard_min_family",
        "-guard-min-family",
        dest="guard_min_family",
        type=int,
        default=50,
        metavar="N",
        help="Minimum voxels for a -handle_missing family to be worth its own "
        "fit; smaller families are dropped from the mask instead (default 50).",
    )
    missing_opts.add_argument(
        "-guard_max_families",
        "-guard-max-families",
        dest="guard_max_families",
        type=int,
        default=32,
        metavar="N",
        help="Cap on -handle_missing families (default 32). Each costs a full "
        "REML fit with its own autocorrelation cache, which cannot be shared "
        "across families because it is keyed on timepoint count. Overflow "
        "families are dropped from the mask.",
    )
    missing_opts.add_argument(
        "-guard_min_task_mass",
        "-guard-min-task-mass",
        dest="guard_min_task_mass",
        type=float,
        default=0.0,
        metavar="FRAC",
        help="Optional PRECISION floor: fraction (0-1) of a task regressor's "
        "design mass that must survive censoring for a family to be fitted. "
        "Default 0 = no floor, because a regressor estimated from fewer runs is "
        "still estimable and the dof accounting already reports it honestly "
        "(fewer dof, bigger SE, correct z). Raise it only if you would rather "
        "discard weakly-sampled voxels than read an unimpressive statistic. "
        "Unestimability — a condition with NO data in the surviving runs, or a "
        "rank-deficient censored design — is always rejected regardless.",
    )
    missing_opts.add_argument(
        "-guard_min_task_runs",
        "-guard-min-task-runs",
        dest="guard_min_task_runs",
        type=int,
        default=1,
        metavar="N",
        help="Optional PRECISION floor expressed in runs: each task regressor "
        "must be observed in at least N surviving runs (default 1 = observed at "
        "all). Use this rather than -guard_min_task_mass when you think in runs; "
        "the two are not interchangeable, since a condition presented in only "
        "one run keeps 100%% of its mass from that single run.",
    )

    proc_opts.add_argument(
        "-censor",
        metavar="FILE.1D",
        help=(
            "Censor file: one value per concatenated TR (1=keep, 0=censor), in "
            "order across runs (e.g. 600 rows for 3×200-TR runs). Censored TRs "
            "are dropped from data and design; the ARMA noise model steps across "
            "each gap via tau (lag respects the true time distance), and run "
            "boundaries stay a hard cut. Use with -onsets/-events; for -matrix "
            "the xmat GoodList is honoured automatically (and -censor overrides)."
        ),
    )
    proc_opts.add_argument(
        "-do_scale",
        action="store_true",
        help="Scale each voxel per run to mean=100 (percent signal change units). "
        "Values are clipped to max 200 (100%% increase from mean).",
    )
    proc_opts.add_argument(
        "-do_blur",
        type=float,
        metavar="FWHM",
        default=None,
        help="Apply 3D Gaussian spatial smoothing with FWHM in mm. "
        "Smoothing is applied BEFORE masking to avoid edge effects. "
        "Typical values: 4-8 mm. On surface (.gii) input: heat diffusion ALONG the "
        "cortex on the data's own midthickness (never across a sulcus), inside -mask "
        "(its edge is a wall), to the same FWHM.",
    )
    proc_opts.add_argument(
        "-blur_kernel",
        choices=["sampled", "afni"],
        default="sampled",
        help="Volume -do_blur's kernel. sampled: the Gaussian at voxel centres. afni: "
        "3dmerge -1blur_fwhm's, each tap the Gaussian averaged over its voxel, mirrored "
        "at the grid's edges; it matches 3dmerge to float rounding, and so afni_proc's "
        "blur block. Below a voxel of sigma it smooths more (4 mm on 3 mm voxels: 4.33 "
        "mm by 3dFWHMx, against 3.55 sampled).",
    )
    proc_opts.add_argument(
        "-blur_to_fwhm",
        type=float,
        metavar="FWHM",
        default=None,
        help="Blur TO this smoothness instead of BY it (3dBlurToFWHM / SurfSmooth "
        "-target_fwhm -blurmaster). Surface input: a heat kernel along the cortex; "
        "volume input: a Gaussian inside -mask (required; nothing outside it bleeds "
        "in, and voxels outside it are left alone). The kernel is chosen so the "
        "residuals of an OLS fit of this model to the unblurred data measure FWHM mm "
        "(1-difference estimate) -- the task is not mistaken for smoothness, and "
        "blurring commutes with that fit, so no refit is needed -- then every run is "
        "smoothed with it. Data already that smooth are left alone. Exclusive with "
        "-do_blur.",
    )
    proc_opts.add_argument(
        "-blur_to_columns",
        type=int,
        metavar="N",
        default=None,
        help="-blur_to_fwhm: how many uncensored time points, spread over the runs, "
        "carry the search. Default 40: the global FWHM averages over every edge, so a "
        "few dozen pin the kernel to ~2%%. With -blur_to_local / -blur_to_tsnr 160: a local estimate "
        "averages over a neighbourhood only, and on real cortex 40 points leave a "
        "90th-percentile error of ~7%% against a true spread of ~17%%; 160 halve it.",
    )
    proc_opts.add_argument(
        "-blur_to_tsnr",
        type=float,
        metavar="TSNR",
        default=None,
        help="Blur each place only as much as it needs to reach this RESIDUAL tSNR "
        "(temporal mean over the SD of the OLS residuals): noisy places get more, clean "
        "ones none. A place also stops at -blur_tsnr_max_fwhm, or once a step that grew "
        "its smoothness ~12%% bought under 3%% of tSNR -- spatially structured noise "
        "(physiological, vascular) does not average down. Diffusion, as -blur_to_local; "
        "pair -clustsim with -clustsim_null resid, since smoothness varies by design. "
        "Volume input needs -mask. Exclusive with -do_blur / -blur_to_fwhm.",
    )
    proc_opts.add_argument(
        "-blur_tsnr_max_fwhm",
        type=float,
        metavar="MM",
        default=8.0,
        help="-blur_to_tsnr: no place is smoothed past this local FWHM.",
    )
    proc_opts.add_argument(
        "-blur_to_local",
        action="store_true",
        help="-blur_to_fwhm, spatially varying (3dBlurToFWHM's method): diffuse in small "
        "steps and stop wherever the LOCAL smoothness has reached the target, until the "
        "global one has. Rough places get more blur than smooth ones, so the residuals "
        "come out closer to the stationary field a cluster table assumes.",
    )
    proc_opts.add_argument(
        "-blur_to_nbhd",
        type=float,
        metavar="MM",
        default=8.0,
        help="-blur_to_local / -blur_to_tsnr: the neighbourhood (FWHM of a Gaussian, mm) "
        "each local smoothness or tSNR estimate is pooled over.",
    )
    proc_opts.add_argument(
        "-save_blur_fwhm",
        metavar="FILE",
        default=None,
        help="-blur_to_fwhm / -blur_to_tsnr: write the local FWHM of the blurred master (one map; "
        ".shape.gii on surface input) -- where the target was and was not reached.",
    )
    proc_opts.add_argument(
        "-surf_geom",
        metavar="SURF.gii",
        default=None,
        help="Surface input: the mesh the data live on, for -do_blur (the midthickness "
        "in this subject). Default: the 'geometry' file named in the input's metadata "
        "(ffs_nwarp -surf writes it beside the data). Its fingerprint must match.",
    )
    proc_opts.add_argument(
        "-cache",
        metavar="FILE.h5",
        help="HDF5 cache file for fast data loading. If exists, loads from cache. If not, creates cache from input files.",
    )
    proc_opts.add_argument(
        "-test",
        type=int,
        metavar="N_VOXELS",
        help="Test mode: extract ~N voxels from center of volume (fast iteration for debugging)",
    )
    proc_opts.add_argument(
        "-batch_size",
        type=int,
        help="Number of voxels per batch for ARMA grid search (default: auto-detect). OLS will use 4x this value.",
    )
    proc_opts.add_argument(
        "-force_format",
        choices=["nii", "nii.gz", "afni"],
        help="Force output format (default: match input)",
    )
    add_microtime_offset_arg(proc_opts)
    add_device_arg(proc_opts)
    add_trim_args(proc_opts)
    add_onset_offset_arg(proc_opts)
    add_verbose_arg(proc_opts, default=0)
    proc_opts.add_argument(
        "-legacy_contrasts",
        action="store_true",
        help="Use legacy loop-based GLT contrast computation (slower, for validation only)",
    )
    proc_opts.add_argument(
        "-debug_memory",
        action="store_true",
        help="Print detailed memory profiling at every step (for debugging)",
    )

    # Voxel-wise regressors (ANATICOR-style)
    vox_opts = parser.add_argument_group("Voxel-wise Regressors (ANATICOR)")
    vox_opts.add_argument(
        "-dsort",
        action="append",
        nargs="+",
        metavar="DSET",
        default=None,
        help=(
            "Voxel-wise baseline regressor(s) (like AFNI 3dREMLfit -dsort), a 4D "
            "dataset giving a different baseline for every voxel. Pass ONE OR MORE "
            "files after -dsort; they are concatenated in time to the (concatenated) "
            "input length. The regressor is fit PER RUN (block-diagonal, one column "
            "per run, like polynomials/motion). Repeatable: each -dsort is a separate "
            "block-diagonal set. The ARMA (a,b) is estimated WITHOUT dsort, then the "
            "final GLS is redone per voxel WITH it. See -dsort_betas to output betas."
        ),
    )
    vox_opts.add_argument(
        "-dsort_betas",
        "-dsort-betas",
        dest="dsort_betas",
        choices=("yes", "no"),
        default="no",
        help=(
            "Write the per-run -dsort coefficients (and t-stats) as trailing "
            "sub-bricks in -Rbuck / -Rbeta. Default 'no' (dsort is fit as a nuisance "
            "but its betas are not reported)."
        ),
    )
    vox_opts.add_argument(
        "-dsort_nods",
        "-dsort-nods",
        dest="dsort_nods",
        action="store_true",
        help=(
            "Also write the no-dsort results (base design only) to parallel outputs "
            "with '_nods' appended to each prefix, for comparison."
        ),
    )
    vox_opts.add_argument(
        "-slibase",
        action="append",
        metavar="FILE.1D",
        default=None,
        help=(
            "Slicewise baseline regressors (AFNI 3dREMLfit -slibase), e.g. physiological "
            "noise. The .1D file has n_slices*m columns in slice-MINOR (cyclic) order: "
            "bb[0]→slice0, bb[1]→slice1, ..., bb[n_slices]→slice0. Each slice gets its "
            "own [design | slice_block] design, folded into the REML (a,b) estimate. "
            "Columns are nuisance (surface via -Rnuisance). Repeatable. Use -slibase_sm "
            "if your columns are in slice-MAJOR order."
        ),
    )
    vox_opts.add_argument(
        "-slibase_sm",
        "-slibase-sm",
        dest="slibase_sm",
        action="append",
        metavar="FILE.1D",
        default=None,
        help=(
            "Like -slibase but columns are in slice-MAJOR order (all of slice 0's "
            "regressors first, then slice 1's, ...). Repeatable."
        ),
    )

    # Onset-based design (alternative to -matrix)
    onset_group = parser.add_argument_group("Onset-Based Design (alternative to -matrix)")
    onset_group.add_argument(
        "-onsets",
        nargs="+",
        help="Onset timing files (AFNI format). One per condition. Mutually exclusive with -matrix and -events.",
    )
    onset_group.add_argument(
        "-durations",
        nargs="+",
        help="Stimulus durations. Single value, per-condition, or 'value,count'. Required with -onsets.",
    )
    add_bids_events_args(
        onset_group,
        events_help="BIDS events TSV files, one per run (e.g. sub-01_task-loc_run-01_events.tsv). "
        "Mutually exclusive with -matrix and -onsets. Files are sorted by run number "
        "automatically (handles both run-1 and run-01 zero-padding). "
        "The TSV must contain 'onset', 'duration', and 'trial_type' columns "
        "(override with -event_cols). "
        "Conditions are derived from unique trial_type values (sorted). "
        "Durations are derived from the TSV data.",
    )
    onset_group.add_argument(
        "-contrasts",
        nargs="+",
        metavar="TOML",
        default=None,
        help=(
            "Contrasts to compute in the fit, from TOML files holding only [[contrasts]] "
            "tables (the same fragment a design TOML takes; e.g. label = 'all_con', "
            "sym = 'SYM: +0.5*a +0.5*b'). Needs -events/-onsets. Written to the "
            "bucket beside the conditions, with the fit's own per-voxel HRFs and noise "
            "model behind the t-stats. t-tests only. [[conjunctions]] tables in the "
            "same files are computed too (see -conj)."
        ),
    )
    onset_group.add_argument(
        "-conj",
        nargs=2,
        action="append",
        metavar=("LABEL", "COMPONENTS"),
        default=None,
        help=(
            "Minimum-statistic conjunction (Nichols et al. 2005), repeatable: "
            "-conj AandB 'A B'. COMPONENTS (space or comma separated, at least two) "
            "name conditions/design columns or contrasts of this fit; '-A' negates "
            "one. Written as LABEL#0_Coef / LABEL#0_Tstat beside the contrasts on "
            "every bucket: t = voxelwise minimum of the component t-stats (same DoF, "
            "so the usual t threshold tests 'every component is active'), Coef = "
            "voxelwise minimum of the component coefficients (not the argmin-t "
            "one's). Positive conjunction only: negate every component for 'all "
            "negative'. Works with -events/-onsets, -matrix and -spec; a design TOML "
            "takes the same as [[conjunctions]] label = '...' components = ['A', 'B']."
        ),
    )
    add_round_onsets_arguments(onset_group, hyphen=False)
    onset_group.add_argument(
        "-round_durations",
        type=int,
        metavar="PLACES",
        help=(
            "Round stimulus durations to PLACES decimal places before uniquing "
            "and design matrix construction (0=integer, 1=tenth, etc.)."
        ),
    )
    onset_group.add_argument(
        "-microtime_dt",
        type=float,
        default=0.1,
        help="Microtime resolution (seconds, default: 0.1)",
    )
    onset_group.add_argument(
        "-tr",
        "-TR",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Override TR from input files (seconds). Default: read from the header.",
    )
    onset_group.add_argument(
        "-polort",
        type=int,
        default=None,
        help=(
            "Legendre drift order, the same for every run. Default: per run, "
            "1 + floor(run_seconds / 150) for each run in its own block."
        ),
    )
    add_ortvec_arguments(onset_group)
    add_noise_comps_arguments(onset_group)
    add_stim_vec_arguments(onset_group)
    onset_group.add_argument(
        "-canonical",
        type=str,
        default=None,
        help="(DEPRECATED) Use -hrf_model instead. Canonical HRF: 'spmg1' or 'glmsingle'",
    )
    onset_group.add_argument(
        "-hrf_model",
        type=str,
        default="spmg1",
        help="HRF model: 'spmg1' (default), 'spmg2', 'spmg3', 'glmsingle', 'FIR', 'TENT', or 'TENT(bot,top,n)'. "
        "SPMG2 = canonical + temporal derivative. SPMG3 = canonical + time + dispersion derivatives. "
        "FIR/TENT use durations to set window (default: 0 to max(durations)). "
        "Example: 'TENT(0,15,6)' for 6 tent basis functions from 0-15s",
    )
    onset_group.add_argument(
        "-hrfopt_prefix",
        "-hrf-opt",
        "-hrf_opt",
        dest="hrfopt_prefix",
        type=str,
        default=None,
        help=(
            "Per-voxel HRF mode. PREFIX from ffs_hrfopt — loads {PREFIX}_hrf_index.nii.gz (.shape.gii for surface input) "
            "and {PREFIX}_hrf_library.pt. Each voxel is fit with its assigned HRF. "
            "A PREFIX from ffs_hrftdv assigns an early/late PAIR instead, fit together as "
            "two columns per condition ({cond}_early, {cond}_late). "
            "Requires -events, -onsets or -spec (the spec's events, nuisance, drift and "
            "contrasts, built against the library's curves; a pair library splits each "
            "t-contrast into NAME_early / NAME_late); mutually exclusive with -matrix."
        ),
    )

    from fastfuncstuff.qc.record import add_qc_args

    add_qc_args(parser)
    parser.add_argument(
        "-qc_underlay",
        default=None,
        metavar="DSET",
        help="Anatomy to draw the -qc F and Coef maps on (any grid in the same space: the "
        "maps are resampled onto it). Without it they sit on a silhouette of the fit mask.",
    )
    parser.add_argument(
        "-qc_tissue",
        default=None,
        metavar="DSET",
        help="Segmentation that names the bands of the -qc model carpet and the dots of its "
        "tSNR scatter: a label volume (1, 2, 3, ...) or a stack of tissue probabilities, on "
        "any grid in the same space as the input (it is resampled). A voxel joins a tissue "
        "only where that tissue holds 90%% of it, since most EPI voxels are partial volume. "
        "Only meaningful when the data is aligned to the anatomy the segmentation came from. "
        "Without it the bands are the mask's outer shell and its interior.",
    )
    parser.add_argument(
        "-qc_tissue_names",
        nargs="+",
        default=None,
        metavar="NAME",
        help="One name per -qc_tissue volume (or label value), in order. A repeated name "
        "pools its volumes (cortex and subcortex both GM); '-' leaves a volume out. "
        "Default: GM WM CSF, SPM's order, and anything after them left out.",
    )
    return parser


def _voxels_to_4d_volume(data_2d, volume_shape, voxel_mask) -> np.ndarray:
    """Reshape a ``(n_voxels, n_timepoints)`` array to a 4D ``(nx, ny, nz, T)`` volume.

    ``results.residuals`` / ``results.predicted`` are stored ``(n_voxels, n_time)``
    (see fit_glm_arma11). With a ``voxel_mask`` the fitted rows are scattered onto
    the full grid; without one (whole-brain fit) every voxel is present and the rows
    reshape directly. ``volume_shape`` is ``(nx, ny, nz)`` matching the C-order voxel
    flattening used by the fitter. Shared by -Rfitts / -Rerrts / -Oerrts so the
    no-mask case can't fall through to a 2D array (which nibabel rejects).
    """
    arr = np.ascontiguousarray(data_2d)
    n_time = arr.shape[1]
    vol = np.zeros((*volume_shape, n_time), dtype=np.float32)
    if voxel_mask is not None:
        vol[np.asarray(voxel_mask).reshape(volume_shape)] = arr
    else:
        vol[...] = arr.reshape(*volume_shape, n_time)
    return vol


def _resolve_xval_prefix(args) -> str:
    """Where the cross-validation maps go, given ffs_reml has no single -prefix.

    The tool names each output independently (-Rbuck, -Rerrts, ...), so there is
    no prefix to hang a new map off. -Rbuck is the stats bucket every real run
    writes, which makes it the least surprising anchor; the explicit -prefix
    wins when given.
    """
    if getattr(args, "prefix", None):
        return str(args.prefix)
    for candidate in (args.Rbuck, args.Obuck, args.Rbeta, args.Obeta):
        if candidate:
            stem = replace_afni_extension(str(candidate), "").rsplit(".nii", 1)[0]
            for ext in (".func.gii", ".shape.gii", ".gii"):  # a surface bucket's name
                stem = stem.removesuffix(ext)
            return stem
    return "ffs_reml"


def _run_condition_xval(
    args,
    results,
    design_info,
    fmri_data,
    device,
    geometry=None,
    write=True,
    designs_by_hrf=None,
    hrf_indices=None,
) -> list:
    """Held-out R2 on the condition design, plus its ceiling, written as maps.

    Kept out of ``main`` because it is self-contained: everything it needs is
    already computed by the time it runs, and it writes its own outputs.
    Returns the ``[(map, label), ...]`` layers (empty when skipped); ROI mode
    passes ``write=False`` and puts them in its table instead.

    With ``designs_by_hrf`` + ``hrf_indices`` (``-hrfopt_prefix``) each voxel is
    scored, and its ceiling estimated, against its own HRF's design: the fit
    was, and ``design_info["matrix"]`` is only one representative of them.
    """
    import torch as _torch

    from fastfuncstuff.glm.reml_xval import censor_xval_inputs, compute_xval_r2_arma
    from fastfuncstuff.glm.xval import generate_cv_splits

    arma_params = getattr(results, "arma_params", None)
    if arma_params is None:
        print("  ⚠️  -xval_r2 needs ARMA parameters; skipped (OLS-only run).")
        return []

    run_starts = list(design_info.get("run_starts") or [0])
    if len(run_starts) < 2:
        print("  ⚠️  -xval_r2 needs at least 2 runs; skipped.")
        return []

    if not isinstance(fmri_data, (np.ndarray, _torch.Tensor)):
        # The data would have to be re-read from disk, and the fit has already
        # freed it. Say so rather than silently doing a second full load.
        print(
            "  ⚠️  -xval_r2 needs the data resident in memory, which this run's "
            "load path did not keep. Re-run without -no_guard (the default keeps "
            "it) to enable cross-validation."
        )
        return []

    data = _torch.as_tensor(np.asarray(fmri_data))
    if data.ndim == 4:
        data = data.reshape(-1, data.shape[-1])
    voxel_mask = getattr(results, "voxel_mask", None)
    if voxel_mask is not None:
        data = data[_torch.as_tensor(np.asarray(voxel_mask)).reshape(-1).bool()]
    data = data.float()

    design = np.asarray(design_info["matrix"], dtype=np.float32)
    if "stim_indices" in design_info:
        stim_indices = list(design_info["stim_indices"])
        nuisance_indices = list(design_info["nuisance_indices"])
    else:
        # A design read back from an xmat (-matrix, or -spec without -hrf_opt,
        # which compiles to one) carries only AFNI's stim bots/tops.
        bots, tops = design_info.get("stim_bots") or [], design_info.get("stim_tops") or []
        stim_indices = [i for b, t in zip(bots, tops, strict=True) for i in range(b, t + 1)]
        if not stim_indices:
            print("  ⚠️  -xval_r2: the design names no stimulus columns; skipped.")
            return []
        stim_set = set(stim_indices)
        nuisance_indices = [i for i in range(design.shape[1]) if i not in stim_set]

    # (voxel mask, design) pairs; one pair covering every voxel unless per-HRF.
    groups: list = [(None, design)]
    if designs_by_hrf is not None and hrf_indices is not None:
        idx = _torch.as_tensor(np.asarray(hrf_indices)).reshape(-1).long()
        if voxel_mask is not None and idx.numel() != data.shape[0]:
            idx = idx[_torch.as_tensor(np.asarray(voxel_mask)).reshape(-1).bool()]
        if idx.numel() != data.shape[0]:
            print("  ⚠️  -xval_r2: per-voxel HRF indices do not match the fitted units; skipped.")
            return []
        groups = []
        for h in _torch.unique(idx).tolist():
            # Censored the same way as the data below.
            _, group_design, _, _ = censor_xval_inputs(
                data[:0],
                np.asarray(designs_by_hrf[h].detach().cpu(), dtype=np.float32),
                run_starts,
                design_info.get("good_list"),
            )
            groups.append((idx == h, group_design))

    # Score only the TRs the fit kept, as the fit did: a censored motion spike
    # in a held-out run would otherwise dominate its residual. tau carries the
    # true time gaps into the ARMA whitening across each censored hole.
    data, design, run_starts, tau = censor_xval_inputs(
        data, design, run_starts, design_info.get("good_list")
    )
    if len(run_starts) < 2:
        print("  ⚠️  -xval_r2 needs at least 2 runs with uncensored TRs; skipped.")
        return []

    strategy = parse_cv_strategy(str(args.cv_strategy))
    cv_splits = generate_cv_splits(len(run_starts), strategy=strategy)
    print()
    print(f"📈 Cross-validated R² on the condition design ({len(cv_splits)} folds)")

    arma_cpu = arma_params.detach().cpu()
    xval_r2 = None
    for group_mask, group_design in groups:
        sel = slice(None) if group_mask is None else group_mask
        xval = compute_xval_r2_arma(
            data=data[sel],
            design_matrix=group_design,
            run_starts=run_starts,
            stim_indices=stim_indices,
            nuisance_indices=nuisance_indices,
            cv_splits=cv_splits,
            arma_params=arma_cpu[sel],
            device=device,
            verbose=args.verb >= 1,
            tau=tau,
        )
        group_r2 = xval["r2"]
        assert isinstance(group_r2, _torch.Tensor)
        if xval_r2 is None:
            xval_r2 = _torch.full(
                (data.shape[0],), float("nan"), dtype=group_r2.dtype, device=group_r2.device
            )
        xval_r2[sel] = group_r2
    assert xval_r2 is not None
    finite = xval_r2[_torch.isfinite(xval_r2)]
    if finite.numel():
        print(
            f"  Median xval R²: {finite.median():.4f}  (positive in {(finite > 0).float().mean() * 100:.1f}% of voxels)"
        )

    geometry = geometry or {}
    volume_shape = geometry.get("volume_shape") or getattr(results, "original_shape", None)
    if volume_shape is not None:
        volume_shape = tuple(volume_shape)[:3]
    affine = geometry.get("affine")
    header = geometry.get("nifti_header")

    ceiling_layers: list = []

    if args.noise_ceiling in ("auto", "loro"):
        from fastfuncstuff.stats.noise_ceiling import (
            loro_two_half_ceiling,
            merge_voxel_group_ceilings,
        )

        per_group = [
            (
                _torch.ones(data.shape[0], dtype=_torch.bool) if group_mask is None else group_mask,
                loro_two_half_ceiling(
                    data=data if group_mask is None else data[group_mask],
                    design_matrix=group_design,
                    run_starts=run_starts,
                    stim_indices=stim_indices,
                    nuisance_indices=nuisance_indices,
                    cv_splits=cv_splits,  # same folds: that is what makes them comparable
                    device=device,
                    verbose=False,
                ),
            )
            for group_mask, group_design in groups
        ]
        ceiling = (
            per_group[0][1]
            if len(per_group) == 1
            else merge_voxel_group_ceilings(per_group, n_voxels=data.shape[0])
        )
        print(f"  Noise ceiling: {ceiling.summarize(ceiling.explainable_r2(xval_r2))}")
        for note in ceiling.notes:
            print(f"  NOTE: {note}")
        if ceiling.n_usable:
            ceiling_layers = [
                (ceiling.ceiling, "noise_ceiling"),
                (ceiling.explainable_r2(xval_r2), "explainable_R2"),
            ]

    layers = [(xval_r2, "xval_R2"), *ceiling_layers]
    if write:
        mask_flat = None if voxel_mask is None else np.asarray(voxel_mask).reshape(-1)
        _write_xval_stack(args, layers, volume_shape, affine, header, mask_flat)
    return layers


def _write_xval_stack(args, layers, volume_shape, affine, header, mask_flat) -> None:
    prefix = _resolve_xval_prefix(args)
    # One stack, so the R2 can never be read without the ceiling that scales it.
    if volume_shape is None:
        print("  ⚠️  no volume geometry available; xval_r2 not written")
    else:
        from fastfuncstuff.cli_utils import save_r2_ceiling_stack
        from fastfuncstuff.io.gifti import surface_meta

        ext = ".func.gii" if surface_meta(header) is not None else ".nii.gz"
        path = save_r2_ceiling_stack(
            layers,
            f"{prefix}_xval_r2{ext}",
            volume_shape,
            affine,
            mask_flat=mask_flat,
            header=header,
        )
        print(f"  • xval_r2: {path}")


def _surface_geometry(args, input_file, header, n_vertices: int):
    """(vertices, faces) of the mesh surface data live on: -surf_geom, or the input's
    'geometry' metadata, checked against the data's mesh fingerprint."""
    from fastfuncstuff.io.gifti import data_geometry, surface_meta

    try:
        return data_geometry(
            str(input_file).split("[")[0], surface_meta(header), n_vertices, args.surf_geom
        )
    except ValueError as e:
        raise SystemExit(f"ffs_reml: {e}") from None


def _surface_mask(args) -> np.ndarray | None:
    from fastfuncstuff.io.afni import load_afni_mask

    return load_afni_mask(args.mask).reshape(-1) if args.mask else None


def _surface_device(device):
    """The torch device for surface solves: the GPU when there is one in use, else
    None (the exact CPU direct solve, which beats CG on the CPU)."""
    return device if device is not None and device.type == "cuda" else None


def _surface_smoother(args, input_file, header, n_vertices: int):
    """The HeatSmoother for -do_blur on surface input: the data's own mesh, the mask."""
    from fastfuncstuff.surface.smooth import HeatSmoother

    vertices, faces = _surface_geometry(args, input_file, header, n_vertices)
    return HeatSmoother(vertices, faces, args.do_blur, mask=_surface_mask(args))


def _blur_to_good_list(args, design_info, run_starts, total_tps, trim):
    """The uncensored TRs, as analyze_from_design_matrix will resolve them: -censor
    overrides an xmat GoodList. None when nothing is censored."""
    if args.censor is not None:
        from fastfuncstuff.io.afni import read_censor_1d

        bounds = list(run_starts) + [total_tps]
        return read_censor_1d(
            args.censor,
            n_expected=total_tps,
            run_lengths_tr=[bounds[i + 1] - bounds[i] for i in range(len(run_starts))],
            trim=trim,
        )
    return design_info.get("good_list")


def _blur_to_master(args, data, design_info, run_starts, trim):
    """-blur_to_fwhm's master: OLS residuals of the unblurred data against the model's
    own design, at -blur_to_columns uncensored time points spread over every run."""
    from fastfuncstuff.stats.blur_to import residual_master, sample_columns

    total = data.shape[1]
    good = _blur_to_good_list(args, design_info, run_starts, total, trim)
    bounds = [int(r) for r in run_starts] + [total]
    lengths = [bounds[i + 1] - bounds[i] for i in range(len(run_starts))]
    n_cols = args.blur_to_columns or (160 if _blur_varies(args) else 40)
    cols = sample_columns(lengths, n_cols, good=good)
    return residual_master(data, design_info["matrix"], cols, good=good)


def _blur_varies(args) -> bool:
    """Whether the blur is spatially varying on purpose (-blur_to_local, -blur_to_tsnr)."""
    return bool(args.blur_to_local) or args.blur_to_tsnr is not None


def _report_blur_tsnr(args, op, t0, t1, local, n_cols):
    t0, t1, local = (np.asarray(a.cpu() if hasattr(a, "cpu") else a) for a in (t0, t1, local))
    ok = np.isfinite(t1)
    if op is None:
        print(f"  Residual tSNR already >= {args.blur_to_tsnr:g} everywhere: no blur applied")
        return
    print(
        f"  Blurring TO residual tSNR {args.blur_to_tsnr:g} (cap {args.blur_tsnr_max_fwhm:g} mm, "
        f"{n_cols} time points): median tSNR {np.nanmedian(t0):.1f} -> {np.nanmedian(t1):.1f}, "
        f"{100 * np.mean(t1[ok] >= args.blur_to_tsnr):.0f}% reach it; local FWHM median "
        f"{np.nanmedian(local):.2f} mm (90th pct {np.nanpercentile(local, 90):.2f})"
    )


def _report_blur_to(args, op, start, achieved, n_cols, what):
    if op is None:
        print(
            f"  Residuals already {start:.2f} mm smooth (>= {args.blur_to_fwhm}): no blur applied"
        )
        return
    how = "spatially varying diffusion" if args.blur_to_local else what
    print(
        f"  Blurring TO {args.blur_to_fwhm} mm by {how}: OLS residuals at {n_cols} time "
        f"points go {start:.2f} -> {achieved:.2f} mm"
    )


def _surface_blur_to(
    args, input_file, header, n_vertices: int, master, keep=None, device=None, mean=None
):
    """-blur_to_fwhm / -blur_to_tsnr on the surface: heat smoothing that brings
    ``master`` to the target -- one kernel, or diffusion that stops where it is reached."""
    from fastfuncstuff.io.gifti import save_gifti_data, surface_meta
    from fastfuncstuff.surface.acf import (
        blur_to_fwhm,
        blur_to_fwhm_local,
        blur_to_tsnr,
        local_surface_fwhm,
    )
    from fastfuncstuff.surface.smooth import surface_fwhm

    vertices, faces = _surface_geometry(args, input_file, header, n_vertices)
    mask = _surface_mask(args)
    if keep is not None:
        mask = np.asarray(keep, bool) if mask is None else mask & np.asarray(keep, bool)
    on = _surface_device(device)
    local = None
    if args.blur_to_tsnr is not None:
        op, t0, t1, local = blur_to_tsnr(
            master, mean, vertices, faces, args.blur_to_tsnr, args.blur_tsnr_max_fwhm, mask,
            args.blur_to_nbhd, device=on,
        )  # fmt: skip
        _report_blur_tsnr(args, op, t0, t1, local, master.shape[1])
    elif args.blur_to_local:
        op, start, achieved, local = blur_to_fwhm_local(
            master, vertices, faces, args.blur_to_fwhm, mask, args.blur_to_nbhd, device=on
        )
        _report_blur_to(args, op, start, achieved, master.shape[1], "")
    else:
        start = surface_fwhm(master, vertices, faces, mask)[0]
        op, kernel, achieved = blur_to_fwhm(
            master, vertices, faces, args.blur_to_fwhm, mask, n_columns=master.shape[1]
        )
        _report_blur_to(
            args, op, start, achieved, master.shape[1], f"a {kernel:.2f} mm heat kernel"
        )
    if args.save_blur_fwhm:
        if local is None:
            after = master if op is None else op(master)
            local = local_surface_fwhm(after, vertices, faces, mask, args.blur_to_nbhd, on)
        meta = {k: v for k, v in (surface_meta(header) or {}).items() if k == "mesh_fingerprint"}
        save_gifti_data(
            args.save_blur_fwhm, np.nan_to_num(local).astype(np.float32), meta, time_series=False
        )
        print(f"  • local FWHM after blurring: {args.save_blur_fwhm}")
    return op


def _volume_blur_to(args, master, volume_shape, voxel_sizes, keep, device, affine, mean=None):
    """-blur_to_fwhm / -blur_to_tsnr on a voxel grid, inside -mask (and the guard's
    keep): one in-mask Gaussian, or diffusion that stops where the target is reached."""
    from fastfuncstuff.io.afni import load_afni_mask
    from fastfuncstuff.stats.blur_to import (
        local_volume_fwhm,
        volume_blur_to_fwhm,
        volume_blur_to_fwhm_local,
        volume_blur_to_tsnr,
        volume_fwhm,
    )

    mask = load_afni_mask(args.mask).reshape(-1).astype(bool)
    if keep is not None:
        mask &= np.asarray(keep, bool)
    mask = mask.reshape(volume_shape)
    local = None
    if args.blur_to_tsnr is not None:
        op, t0, t1, local = volume_blur_to_tsnr(
            master, mean, mask, voxel_sizes, args.blur_to_tsnr, args.blur_tsnr_max_fwhm,
            args.blur_to_nbhd, device=device,
        )  # fmt: skip
        _report_blur_tsnr(args, op, t0[mask], t1[mask], local[mask], master.shape[1])
    elif args.blur_to_local:
        op, start, achieved, local = volume_blur_to_fwhm_local(
            master, mask, voxel_sizes, args.blur_to_fwhm, args.blur_to_nbhd, device=device
        )
        _report_blur_to(args, op, start, achieved, master.shape[1], "")
    else:
        start = volume_fwhm(master, mask, voxel_sizes, device)
        op, kernel, achieved = volume_blur_to_fwhm(
            master, mask, voxel_sizes, args.blur_to_fwhm, device=device
        )
        _report_blur_to(
            args,
            op,
            start,
            achieved,
            master.shape[1],
            f"a {kernel:.2f} mm Gaussian inside the mask",
        )
    if args.save_blur_fwhm:
        if local is None:
            after = master if op is None else op(master)
            local = local_volume_fwhm(after, mask, voxel_sizes, args.blur_to_nbhd, device)
        from fastfuncstuff.io.afni import save_nifti

        vol = np.nan_to_num(local.cpu().numpy()).astype(np.float32)
        save_nifti(vol, args.save_blur_fwhm, affine=affine)
        print(f"  • local FWHM after blurring: {args.save_blur_fwhm}")
    return op


def _observe_surface_acf(args, input_file, residuals, mask, label, device):
    """The mixed ACF and per-vertex FWHM of surface residuals: ``{label: (acf, fwhm, per)}``."""
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.surface.acf import surface_acf
    from fastfuncstuff.surface.smooth import surface_fwhm

    header = load_nifti(input_file).header
    vertices, faces = _surface_geometry(args, input_file, header, residuals.shape[0])
    acf = surface_acf(residuals, vertices, faces, mask, device=_surface_device(device))
    fwhm, per = surface_fwhm(residuals, vertices, faces, mask)
    print(
        f"  • surface ACF ({label}): a={acf.a:.4f} b={acf.b:.3f} c={acf.c:.3f} "
        f"-> ACF FWHM {acf.fwhm:.2f} mm; classic FWHM {fwhm:.2f} mm"
    )
    return {"label": label, "acf": acf, "fwhm": fwhm, "per_vertex": per,
            "vertices": vertices, "faces": faces, "mask": mask, "header": header}  # fmt: skip


def _save_surface_acf(prefix, info) -> None:
    """-save_acf on surface input: the fit, the curve, and a per-vertex FWHM map."""
    from fastfuncstuff.io.afni import save_nifti

    if not info:
        print("  ⚠️  -save_acf: no surface ACF was estimated (needs residuals)")
        return
    acf, label = info["acf"], info["label"]
    lines = [
        f"# surface ACF of the {label} residuals: a b c ACF-FWHM classic-FWHM (mm)",
        f"{acf.a:.5f} {acf.b:.4f} {acf.c:.4f} {acf.fwhm:.4f} {info['fwhm']:.4f}",
        "# r(mm) mean-correlation",
        *(f"{r:.3f} {c:.5f}" for r, c in zip(acf.r, acf.curve, strict=True) if np.isfinite(c)),
    ]
    stem = str(prefix).removesuffix(".gii").removesuffix(".shape")
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{stem}.acf_{label}.txt").write_text("\n".join(lines) + "\n")
    per = np.nan_to_num(info["per_vertex"], nan=0.0).astype(np.float32)[:, None, None]
    save_nifti(per, f"{stem}.fwhm_{label}.shape.gii", header=info["header"])
    print(f"  • surface ACF: {stem}.acf_{label}.txt, {stem}.fwhm_{label}.shape.gii")


def _run_surface_clustsim(args, diag, device) -> None:
    """-clustsim on surface input: SurfClustSim with this fit's residual ACF.

    Tables (cluster AREA in mm^2) go into the bucket's GIfTI metadata as JSON, keyed
    by sidedness, and beside it as 3dClustSim-style text. The null depends only on
    (geometry, mask, ACF), so a repeat with the same ones comes from the cache.
    """
    import json

    import nibabel as nib

    from fastfuncstuff.stats.clustsim import ACF, DEFAULT_CS_ATHR
    from fastfuncstuff.stats.surface_clustsim import surface_clustsim, table_text

    print()
    print("=" * 70)
    print("🎲 SurfClustSim: Monte-Carlo cluster-AREA thresholds on the surface (-clustsim)")
    print("=" * 70)
    info = getattr(diag, "surface_acf", None) if diag is not None else None
    if not info:
        print("  ⚠️  skipped: no surface ACF was estimated (needs residuals and -mask).")
        return
    buck = _resolve_written_bucket(args.Rbuck if info["label"] == "reml" else args.Obuck)
    if buck is None:
        print("  ⚠️  skipped: no bucket to attach the tables to.")
        return
    a = info["acf"]
    noise = None
    _encourage_residual_null(args, indent="  ")
    if _clustsim_null(args) == "resid":
        noise = _residual_null(diag, info["mask"], _surface_device(device) or torch.device("cpu"))
        print(
            "  null: Gaussian sums of the residuals (their own spatial covariance, no ACF model)"
            if noise is not None
            else "  ⚠️  no residuals kept for -clustsim_null resid: using the ACF null"
        )
    try:
        res = surface_clustsim(
            info["vertices"], info["faces"], ACF(a.a, a.b, max(a.c, 1e-3)), info["mask"],
            niter=args.clustsim_niter, device=_surface_device(device), verb=1, noise=noise,
        )  # fmt: skip
        stem = str(buck).removesuffix(".gii").removesuffix(".func").removesuffix(".shape")
        out_dir = Path(args.clustsim_prefix or f"{stem}_clustsim")
        out_dir.mkdir(parents=True, exist_ok=True)
        img = nib.load(buck)
        assert isinstance(img, nib.gifti.GiftiImage)
        for sided in res.max_areas:
            (out_dir / f"surfclustsim.{sided}.1D").write_text(table_text(res, sided))
            img.meta[f"ClustSim_{sided}"] = json.dumps({
                "pthr": list(res.pthr), "athr": list(DEFAULT_CS_ATHR),
                "area_mm2": res.table(sided).round(2).tolist(),
                "acf": [a.a, a.b, a.c], "niter": res.niter,
            })  # fmt: skip
        nib.save(img, buck)
        print(f"  • tables ({'cached' if res.cached else f'{res.niter} iterations'}): "
              f"{out_dir}/ and the metadata of {buck}")  # fmt: skip
        print(table_text(res, "bi-sided"))
    except Exception as e:  # never lose a finished GLM to a table
        print(f"    ⚠️  SurfClustSim failed (the bucket is still valid): {e}")


# Whole-file output flags and the GIfTI flavour a bare name gets on surface input:
# one map per vertex is .shape.gii, anything with sub-bricks or time is .func.gii.
_SURFACE_OUTPUT_EXT = {
    **dict.fromkeys(
        (
            "Obuck",
            "Obeta",
            "Onuisance",
            "Oerrts",
            "Ofitts",
            "Rbuck",
            "Rbeta",
            "Rnuisance",
            "nuisance_summary",
            "Rfitts",
            "Rerrts",
            "Rwherr",
            "Rvar",
            "Rlklhd",
            "save_clean",
            "save_nuisance",
            "save_taskfit",
            "save_runmask",
        ),
        ".func.gii",
    ),  # fmt: skip
    **dict.fromkeys(("save_dofloss", "save_mask", "save_grandmean"), ".shape.gii"),
}


def _derive_rvar_path(rbuck_path: str) -> str:
    """Append ``_ffsremlvar`` to the Rbuck stem, preserving its multi-suffix
    extension (``.nii.gz`` / ``.nii.zst`` / ``.nii``). Mirrors AFNI's
    ``<prefix>_REMLvar+orig`` convention but with the FFS-specific suffix so
    AFNI's REMLvar file in the same directory never gets clobbered.

    Examples:
        ``stats.nii.gz``         → ``stats_ffsremlvar.nii.gz``
        ``stats_bucket.nii.zst`` → ``stats_bucket_ffsremlvar.nii.zst``
        ``stats.nii``            → ``stats_ffsremlvar.nii``
    """
    p = Path(rbuck_path)
    name = p.name
    for suffix in (".nii.gz", ".nii.zst", ".nii", ".func.gii", ".shape.gii", ".gii"):
        if name.endswith(suffix):
            return str(p.with_name(name[: -len(suffix)] + "_ffsremlvar" + suffix))
    # Unknown extension: drop the single suffix and re-add it.
    return str(p.with_name(p.stem + "_ffsremlvar" + p.suffix))


def _insert_path_suffix(path: str, suffix: str) -> str:
    """Insert ``suffix`` before the (possibly multi-part) extension of ``path``.

    Used for ``-dsort_nods`` parallel outputs: ``stats.nii.gz`` → ``stats_nods.nii.gz``.
    """
    p = Path(path)
    name = p.name
    for ext in (".nii.gz", ".nii.zst", ".nii", ".func.gii", ".shape.gii", ".gii"):
        if name.endswith(ext):
            return str(p.with_name(name[: -len(ext)] + suffix + ext))
    return str(p.with_name(p.stem + suffix + p.suffix))


def print_header(args):
    """Print program header"""
    from datetime import datetime

    print("=" * 70)
    print("ffs_reml - GPU-Accelerated ARMA(1,1) GLM")
    print("=" * 70)
    print(f"🕐 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    if args.use_double:
        print("⚙️  Precision: DOUBLE (float64) - matches AFNI exactly")
    else:
        print("⚙️  Precision: SINGLE (float32) - default, faster")
    print()


def _report_loaded_design(design_info: dict, source: str) -> None:
    """Echo a run-structure / column summary for a pre-built design matrix.

    Mirrors the reporting the -events/-onsets path prints while building the
    design, so a user who passed -matrix or -spec still sees run count, polort,
    stim classes, nuisance width and contrasts before the GLM runs. Purely
    cosmetic — the numbers come straight out of the already-parsed xmat.
    """
    matrix = design_info.get("matrix")
    n_rows = matrix.shape[0] if matrix is not None else design_info.get("n_timepoints")
    n_cols = matrix.shape[1] if matrix is not None else design_info.get("n_regressors")
    run_starts = design_info.get("run_starts") or [0]
    groups = design_info.get("column_groups")
    stim_labels = design_info.get("stim_labels") or []
    glt_labels = design_info.get("glt_labels") or []

    print()
    print("Design matrix summary (loaded, not rebuilt):")
    print(f"  Source: {source}")
    if design_info.get("tr") is not None:
        print(f"  TR: {design_info['tr']:.3f}s")
    print(f"  Runs: {len(run_starts)}")
    print(f"  Total timepoints: {n_rows}")
    print(f"  Run starts (TRs): {run_starts}")
    print(f"  Regressors: {n_cols}")

    # AFNI ColumnGroups convention: -1 = polort drift, 0 = nuisance, ≥1 = stim.
    if groups:
        n_polort = sum(1 for g in groups if g == -1)
        n_stim_cols = sum(1 for g in groups if g >= 1)
        n_nuis = sum(1 for g in groups if g == 0)
        n_runs = len(run_starts)
        polort_note = ""
        # Per-run widths can differ (automatic polort is per run), so read the
        # degrees off the Run#kPol#j labels when they are there.
        per_run_cols: dict[int, int] = {}
        for lab in design_info.get("column_labels") or []:
            m = re.fullmatch(r"Run#(\d+)Pol#\d+", str(lab))
            if m:
                per_run_cols[int(m.group(1))] = per_run_cols.get(int(m.group(1)), 0) + 1
        if per_run_cols and sum(per_run_cols.values()) == n_polort:
            degrees = [per_run_cols[k] - 1 for k in sorted(per_run_cols)]
            if len(set(degrees)) == 1:
                polort_note = f" (order {degrees[0]} per run × {len(degrees)} runs)"
            else:
                polort_note = f" (per-run orders {degrees})"
        elif n_runs and n_polort % n_runs == 0:
            polort_note = f" (order {n_polort // n_runs - 1} per run × {n_runs} runs)"
        print(f"  Polort drift columns: {n_polort}{polort_note}")
        print(f"  Stim columns: {n_stim_cols}")
        print(f"  Other nuisance columns (ortvec/motion/etc): {n_nuis}")
    if stim_labels:
        print(f"  Stim classes ({len(stim_labels)}): {list(stim_labels)}")
    if glt_labels:
        print(f"  Contrasts ({len(glt_labels)}): {list(glt_labels)}")


def print_output_summary(args, out_ext: str = ".nii.gz"):
    """Print summary of requested outputs"""
    print("=" * 70)
    print("📋 Requested Outputs")
    print("=" * 70)

    # ARMA/REML outputs
    arma_outputs = []
    if args.Rbuck:
        arma_outputs.append(f"  • Rbuck (betas + stats): {args.Rbuck}")
    if args.Rbeta:
        arma_outputs.append(f"  • Rbeta (betas only): {args.Rbeta}")
    if args.Rnuisance:
        arma_outputs.append(f"  • Rnuisance (nuisance betas + stats): {args.Rnuisance}")
    if args.Rvar:
        arma_outputs.append(f"  • Rvar (ARMA parameters): {args.Rvar}")
    if args.Rfitts:
        arma_outputs.append(f"  • Rfitts (fitted model): {args.Rfitts}")
    if args.Rerrts:
        arma_outputs.append(f"  • Rerrts (residuals): {args.Rerrts}")
    if args.Rwherr:
        arma_outputs.append(f"  • Rwherr (whitened residuals): {args.Rwherr}")
    if args.save_clean:
        arma_outputs.append(f"  • save_clean (nuisance-removed timeseries): {args.save_clean}")
    if args.save_nuisance:
        arma_outputs.append(f"  • save_nuisance (nuisance-only timeseries): {args.save_nuisance}")
    if args.save_taskfit:
        arma_outputs.append(f"  • save_taskfit (task-only fit): {args.save_taskfit}")
    if getattr(args, "Rlklhd", None):
        arma_outputs.append(f"  • Rlklhd (full likelihood surface): {args.Rlklhd}")

    if arma_outputs:
        print("ARMA/REML Outputs:")
        for output in arma_outputs:
            print(output)
    else:
        print("ARMA/REML Outputs: None")

    print()

    # OLS outputs
    ols_outputs = []
    if args.Obuck:
        ols_outputs.append(f"  • Obuck (betas + stats): {args.Obuck}")
    if args.Obeta:
        ols_outputs.append(f"  • Obeta (betas only): {args.Obeta}")
    if args.Onuisance:
        ols_outputs.append(f"  • Onuisance (nuisance betas + stats): {args.Onuisance}")

    if ols_outputs:
        print("OLS Outputs:")
        for output in ols_outputs:
            print(output)
    else:
        print("OLS Outputs: None")

    print()

    # Special outputs
    special_outputs = []
    if args.single_trials:
        label = args.single_trials
        # Only promise the REML file when an -R* output will actually trigger a REML
        # fit; otherwise this is an OLS-only run and reml_*_single is never written.
        files = [f"ols_{label}_single{out_ext}"]
        if arma_outputs:
            files.append(f"reml_{label}_single{out_ext}")
        special_outputs.append(
            f"  • Single-trial mode (one regressor per event, chronological output): "
            f"{', '.join(files)}"
        )

    if special_outputs:
        print("Special Outputs:")
        for output in special_outputs:
            print(output)
        print()

    # Statistics flags
    stat_flags = []
    if args.fout:
        stat_flags.append("F-statistics")
    if args.tout:
        stat_flags.append("t-statistics")
    if args.rout:
        stat_flags.append("R² statistics")

    if stat_flags:
        print(f"Statistics: {', '.join(stat_flags)}")
    else:
        print("Statistics: Default (Full_Fstat, coefficients and t-statistics)")

    print("=" * 70)
    print()


# Options that only make sense on a voxel grid or per voxel.  ROI mode fits a handful of
# ROI-mean series, so these are refused up front, not half-honoured.
_ROI_INCOMPATIBLE = {
    "handle_missing": "-handle_missing",
    "dsort": "-dsort",
    "slibase": "-slibase",
    "slibase_sm": "-slibase_sm",
    "save_grandmean": "-save_grandmean",
    "save_tsnr": "-save_tsnr",
    "save_acf": "-save_acf",
    "clustsim": "-clustsim",
    "save_mask": "-save_mask",
    "save_runmask": "-save_runmask",
    "save_dofloss": "-save_dofloss",
    "cache": "-cache",
    "test": "-test",
    "Obuck": "-Obuck",
    "Obeta": "-Obeta",
    "Onuisance": "-Onuisance",
    "Oerrts": "-Oerrts",
    "Ofitts": "-Ofitts",
    "load_Rvar": "-load_Rvar",
}


def _refuse_roi_incompatible(args) -> None:
    bad = [flag for attr, flag in _ROI_INCOMPATIBLE.items() if getattr(args, attr, None)]
    if bad:
        print(
            f"❌ ERROR: -atlas/-rois fits ROI means, which {', '.join(bad)} cannot work with "
            "(they are per-voxel or need the voxel grid).  -do_blur and -blur_to_* are fine: "
            "they run on the voxels before the ROIs are averaged.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.roi_maps and not (
        args.Rbuck or args.Rvar or args.Rbeta or args.Rfitts or args.Rerrts or args.beta_cv
    ):
        print("❌ ERROR: -roi_maps has nothing to paint without an -R* output.", file=sys.stderr)
        sys.exit(1)


def _collapse_preprocessed_to_rois(args, data, volume_shape, geometry, input_path, device=None):
    """Average the resident ``(n_voxels, T)`` series within each ROI, inside the mask in effect.

    Runs after the blur / scaling / missing-data guard, so ``args.mask`` already names
    the voxels the analysis would have used (the user's, or the guard's).  Returns the
    ROI set and the ``(n_rois, 1, 1, T)`` pseudo-volume the fit runs on.
    """
    from fastfuncstuff.io.afni import load_afni_mask
    from fastfuncstuff.processing.roi_depth import roi_set_from_args

    mask = load_afni_mask(args.mask).reshape(tuple(volume_shape)) if args.mask else None
    try:
        roi_set = roi_set_from_args(
            args,
            tuple(volume_shape),
            geometry.get("affine"),
            mask=mask,
            header=geometry.get("nifti_header"),
            input_path=str(input_path),
            device=device,
        )
    except (OSError, ValueError) as exc:
        print(f"❌ ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.roi_maps and not roi_set.disjoint:
        print(
            "❌ ERROR: -roi_maps needs a single 3-D label map; overlapping or weighted ROIs "
            "cannot be painted back onto voxels.",
            file=sys.stderr,
        )
        sys.exit(1)
    print("\n🧩 Fitting ROI means (averaged BEFORE the fit)")
    for line in roi_set.describe():
        print(f"   {line}")
    series = roi_set.collapse(torch.from_numpy(data[roi_set.rows.reshape(-1)])).numpy()
    return roi_set, series.reshape(roi_set.n_rois, 1, 1, series.shape[1])


def _roi_hrf_indices(roi_set, hrf_indices):
    """Per-voxel HRF indices -> one per ROI row: the entry holding most of its weight.

    Exact for ``ffs_hrftdv -atlas`` (every voxel of an ROI shares its pair); for any
    other index an ROI row averages voxels fit with different curves, so say how
    mixed the rows are.
    """
    import torch

    flat = np.asarray(hrf_indices.detach().cpu()).reshape(-1)
    best, share = roi_set.dominant(flat[roi_set.rows.reshape(-1)])
    mixed = np.flatnonzero(share < 0.9)
    print(
        f"  Per-ROI HRF: each of {roi_set.n_rois} rows takes its dominant library entry "
        f"({len(np.unique(best))} distinct; median share {np.median(share):.2f})"
    )
    if mixed.size:
        names = ", ".join(roi_set.names[i] for i in mixed[:5]) + (", ..." if mixed.size > 5 else "")
        print(
            f"  ⚠️  {mixed.size} row(s) hold under 90% of one entry ({names}): their mean mixes "
            "voxels fit with other curves. ffs_hrftdv -atlas on the same files gives one per ROI."
        )
    return torch.as_tensor(best, dtype=hrf_indices.dtype)


def _roi_rows(values, voxel_mask, n_rois: int) -> torch.Tensor:
    """Per-fitted-row *values* on all ``n_rois`` rows (NaN for any the fit dropped)."""
    values = torch.as_tensor(values).detach().cpu().float()
    if values.shape[0] == n_rois or voxel_mask is None:
        return values
    full = torch.full((n_rois, *values.shape[1:]), float("nan"))
    full[torch.as_tensor(np.asarray(voxel_mask)).reshape(-1).bool()] = values
    return full


def _write_roi_outputs(
    args, results, design_info, roi_set, fitted_labels, hrf_info, xval_layers=()
) -> None:
    """The ROI-mode result: ``{stem}_roi.tsv`` (the -Rbuck columns, one row per ROI, plus
    -xval_r2's held-out R2 and ceiling) and one ``{stem}_iresp_<condition>.tsv`` per
    FIR/TENT condition."""
    from fastfuncstuff.glm.roi_outputs import roi_bucket_columns, roi_response_curves

    stem = _resolve_xval_prefix(args)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    contrast_names = getattr(results, "contrast_labels", None)
    columns = roi_bucket_columns(results, fitted_labels, contrast_names)
    voxel_mask = getattr(results, "voxel_mask", None)
    for values, label in xval_layers:
        columns[label] = _roi_rows(values, voxel_mask, roi_set.n_rois)
    table = roi_set.write_table(f"{stem}_roi.tsv", columns)
    print(f"  • Wrote {table} ({roi_set.n_rois} ROIs)")
    psf = roi_set.write_depth_psf(stem)
    if psf:
        print(f"  • Wrote {psf} (each depth bin's mix of true depths)")
    if args.single_trials:
        from fastfuncstuff.glm.roi_outputs import write_roi_single_trials

        for path in write_roi_single_trials(results, design_info, roi_set, stem):
            print(f"  • Wrote {path}")
    lag_times = (hrf_info or {}).get("lag_times")
    for cond, (lags, curves) in roi_response_curves(results, design_info, lag_times).items():
        path = roi_set.write_timecourses(f"{stem}_iresp_{cond}.tsv", lags, curves)
        print(f"  • Wrote {path}")


def _write_roi_beta_cv(
    args, roi_set, results_st, betas, r2, trial_labels, cond_ids, run_ids, condition_labels
) -> dict[str, str]:
    """-beta_cv in ROI mode: ``{stem}_beta_cv.tsv`` (beta-space R2 and the condition-mean
    betas, one row per ROI) and ``{stem}_single_trials.tsv`` (trials down, ROIs across)."""
    from fastfuncstuff.glm.outputs import condition_average_betas

    stem = _resolve_xval_prefix(args)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    mask = getattr(results_st, "voxel_mask", None)
    betas = _roi_rows(betas, mask, roi_set.n_rois)
    cond_means = condition_average_betas(betas, cond_ids)
    columns = {"beta_cv_R2": _roi_rows(r2, mask, roi_set.n_rois)}
    for c, name in enumerate(condition_labels[: cond_means.shape[1]]):
        columns[f"{name}_mean_beta"] = cond_means[:, c]
    runs = run_ids.cpu().tolist()
    conds = cond_ids.cpu().tolist()
    index = {
        "trial": [str(k + 1) for k in range(len(trial_labels))],
        "label": list(trial_labels),
        "condition": [condition_labels[c] for c in conds],
        "run": [str(r + 1) for r in runs],
    }
    return {
        "beta_cv_table": roi_set.write_table(f"{stem}_beta_cv.tsv", columns),
        "single_trials_table": roi_set.write_rows(
            f"{stem}_single_trials.tsv", index, betas, "beta"
        ),
    }


def main():
    # Pre-extract -a_grid / -b_grid before argparse sees them.
    # argparse cannot handle values like "-0.9,0.9,65" (starts with '-' but not a
    # bare number), so we pull those out manually before parse_args().
    raw_argv = sys.argv[1:]

    # No-args shows help (argparse handles -h/--help itself)
    if not raw_argv:
        parser = create_parser()
        parser.print_help()
        sys.exit(0)

    filtered_argv, a_grid_str, b_grid_str = _extract_grid_args(raw_argv)

    parser = create_parser()
    # Temporarily replace sys.argv so parse_args() sees the filtered list
    _orig_argv = sys.argv
    sys.argv = [sys.argv[0]] + filtered_argv
    try:
        args = parser.parse_args()
    finally:
        sys.argv = _orig_argv

    # -cv_design is the harmonized spelling; translate it into the two flags
    # the rest of this file already reads, so both vocabularies stay valid.
    if args.cv_design == "condition":
        args.xval_r2 = True
    elif args.cv_design == "single":
        args.beta_cv = True

    # The single-trial beta-space CV design is built with the canonical HRF
    # and takes no HRF library, so -hrfopt_prefix would be silently ignored
    # for the part of the run the user asked it for.  Refuse rather than
    # quietly analyse a different model than the flags describe.
    if args.beta_cv and args.hrfopt_prefix:
        print(
            "ERROR: -beta_cv (-cv_design single) does not support per-voxel HRFs.\n"
            "       The single-trial CV design is built with the canonical HRF, so\n"
            f"       -hrfopt_prefix {args.hrfopt_prefix} would be ignored.\n"
            "       Use -cv_design condition (-xval_r2) to cross-validate WITH the\n"
            "       per-voxel library, or drop -hrfopt_prefix to accept the canonical HRF."
        )
        sys.exit(1)

    # Show help if no arguments provided (argparse handles -h/-help itself)
    if not filtered_argv:
        parser.print_help()
        sys.exit(0)

    # -afni_mode: switch the REML noise model to AFNI-faithful behaviour for the
    # whole run (banded R, AFNI ltop, corcut grid filter). Default is FFS-accurate.
    if getattr(args, "afni_mode", False):
        from fastfuncstuff.glm.arma import set_afni_mode

        set_afni_mode(True)

    # Validate design input: exactly one of -matrix, -onsets, -events, -spec.
    _design_sources = [
        bool(args.matrix),
        bool(args.onsets),
        bool(args.events),
        bool(args.spec),
    ]
    if sum(_design_sources) > 1:
        print("ERROR: Specify only one of -matrix, -onsets, -events, or -spec")
        sys.exit(1)
    if not any(_design_sources):
        print("ERROR: Must specify one of -matrix, -onsets, -events, or -spec")
        sys.exit(1)
    try:
        event_filters = resolve_event_filters(args)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    # A filter reads TSV columns, so it means nothing to an xmat or a .1D timing file.
    if event_filters and not (args.events or args.spec):
        print("ERROR: -event_filter_in/-event_filter_out need -events or -spec")
        sys.exit(1)

    _matrix_from_spec = False
    conjunction_requests: list[tuple[str, list[str] | str]] = []

    # ── -spec handling: compile to xmat *before* loading any data ────────
    # We do this early so a syntax error or missing event file fails fast
    # instead of after the slow input load. The compiled xmat becomes the
    # input for the rest of the pipeline (treated as -matrix from here on).
    if args.spec and args.hrfopt_prefix:
        # A compiled xmat fixes the HRF, and -hrf_opt replaces it per voxel, so
        # the spec becomes -onsets inputs instead: same events, durations,
        # nuisance, drift and contrasts, built against the library's curves.
        from fastfuncstuff.cli.design_spec import resolve_spec_timing
        from fastfuncstuff.cli_utils import is_pair_library

        hrfopt_pairs = is_pair_library(args.hrfopt_prefix)
        try:
            st = resolve_spec_timing(
                args.spec,
                event_filters=event_filters,
                basis_split=("early", "late") if hrfopt_pairs else None,
            )
        except (FileNotFoundError, ValueError) as exc:
            sys.exit(f"ERROR: -spec with -hrf_opt: {exc}")
        print(
            f"📐 Spec {args.spec} → {len(st.labels)} conditions as -onsets "
            f"(-hrf_opt replaces the HRF: {', '.join(sorted(set(st.hrf_models)))})",
            flush=True,
        )
        for note in st.notes:
            print(f"   {note}")
        if args.contrasts and st.contrasts_file:
            sys.exit("ERROR: -contrasts with -spec: put the contrasts in the spec.")
        args.onsets, args.durations = st.onset_files, [f"{d:g}" for d in st.durations]
        args.ortvec = (args.ortvec or []) + [list(x) for x in st.ortvec]
        args.ortvec_run = (args.ortvec_run or []) + [list(x) for x in st.ortvec_run]
        if args.polort is None:
            args.polort = st.polort
        if args.censor is None:
            args.censor = st.censor
        if st.contrasts_file:
            args.contrasts = [st.contrasts_file]
        args.spec = None
        event_filters = []  # applied by the resolver; -onsets carry none
    if args.spec:
        from fastfuncstuff.cli.design_spec import (
            _do_compile as _design_spec_compile,
        )
        from fastfuncstuff.cli.design_spec import (
            _resolve_spec_path as _design_spec_resolve,
        )

        spec_path = _design_spec_resolve(args.spec)
        if args.xmat:
            compiled_xmat = Path(args.xmat)
        else:
            # Default: <specname>.xmat.1D next to the spec. Avoids clobbering
            # AFNI's conventional X.xmat.1D in the same directory.
            stem = spec_path.stem
            compiled_xmat = spec_path.with_name(f"{stem}.xmat.1D")

        print(f"📐 Compiling spec {spec_path} → {compiled_xmat}", flush=True)
        compile_args = argparse.Namespace(
            spec=str(spec_path),
            xmat=str(compiled_xmat),
            verb=0,  # quiet — our header above + the REML banner are enough
            # An auto-derived xmat is a file this tool owns and can rebuild from
            # the spec in a second, so it is always rewritten: the whole point of
            # -spec is that you edit the TOML and re-run the SAME command, and a
            # stale xmat from the previous fit is not something to protect. (It
            # used to abort here -- fatal under `bash script.sh`, which has no tty
            # to answer the prompt.) A -xmat you named yourself still asks.
            overwrite=args.overwrite or not args.xmat,
            # The xmat is built against the trimmed runs, so -drop_first works
            # through -spec even though the compiled result is used as -matrix.
            drop_first=int(getattr(args, "drop_first", 0) or 0),
            drop_last=int(getattr(args, "drop_last", 0) or 0),
            # Stacked on the TOML's own [meta].event_filters, so one design can be
            # fit per hemifield (or any subset) without a second TOML.
            event_filters=event_filters,
        )
        rc = _design_spec_compile(compile_args)
        if rc != 0:
            sys.exit(rc)
        args.matrix = str(compiled_xmat)
        args.spec = None  # downstream branches key off args.matrix from here
        # The xmat has no field for conjunctions, so they come from the spec itself.
        from fastfuncstuff.design.spec import load_spec as _load_design_spec

        conjunction_requests += [
            (c.label, c.components) for c in _load_design_spec(spec_path).conjunctions
        ]
        _matrix_from_spec = True

    # Auto-write Rvar alongside Rbuck so future ffs_concalc has the per-voxel
    # ARMA (a, b) it needs to rebuild (X̃ᵀX̃)⁻¹ on demand. AFNI does the same
    # with its `_REMLvar+orig` companion. Skip when the user explicitly set
    # -Rvar (they already chose a name).
    if args.Rbuck and not args.Rvar:
        args.Rvar = _derive_rvar_path(args.Rbuck)
        print(
            f"📝 Auto-saving Rvar for concalc: {args.Rvar}\n"
            "   (sub-bricks 0 and 1 are ARMA `a` and `b`; "
            "pass -Rvar to override the path)",
            flush=True,
        )

    # -event_ignore / -event_cols are only meaningful with -events
    if args.event_ignore and not args.events:
        print("ERROR: -event_ignore requires -events")
        sys.exit(1)
    if args.event_cols and not args.events:
        print("ERROR: -event_cols requires -events")
        sys.exit(1)

    # Per-voxel HRF needs the design built from onsets/events — a pre-built
    # AFNI .xmat.1D file fixed the HRF at build time, so per-voxel HRFs are
    # mathematically impossible from that input.
    if args.hrfopt_prefix and not (args.events or args.onsets):
        print(
            "ERROR: -hrfopt_prefix requires -events or -onsets/-durations "
            "(design must be built from onsets, not a pre-built -matrix)."
        )
        sys.exit(1)

    if args.contrasts:
        if not (args.events or args.onsets):
            print(
                "ERROR: -contrasts needs -events or -onsets/-durations. A -matrix or -spec "
                "design carries its own contrasts (put [[contrasts]] in the spec)."
            )
            sys.exit(1)
        if args.single_trials:
            print(
                "ERROR: -contrasts cannot be combined with -single_trials: the design is "
                "rewritten to one column per trial, so the condition names no longer exist."
            )
            sys.exit(1)

    if args.conj and args.single_trials:
        print(
            "ERROR: -conj cannot be combined with -single_trials: the design is "
            "rewritten to one column per trial, so the condition names no longer exist."
        )
        sys.exit(1)

    # Single-trial design needs onset times; -matrix lacks per-event structure.
    if args.single_trials and not (args.events or args.onsets):
        print(
            "ERROR: -single_trials requires -events or -onsets/-durations "
            "(per-event regressors must be built from onsets, not a pre-built -matrix)."
        )
        sys.exit(1)

    # Check that at least one output is requested
    outputs = [
        args.Rvar,
        args.Rbuck,
        args.Rbeta,
        args.Rnuisance,
        args.nuisance_summary,
        args.Rfitts,
        args.Rerrts,
        args.Rwherr,
        args.save_clean,
        args.save_nuisance,
        args.save_taskfit,
        args.Obuck,
        args.Obeta,
        args.Onuisance,
        args.Oerrts,
        args.Ofitts,
        getattr(args, "Rlklhd", None),
    ]
    if args.save_per_run_polort and not args.save_clean:
        print("⚠️  -save_per_run_polort has no effect without -save_clean; ignoring.")

    if not any(outputs):
        print("ERROR: At least one output option must be specified")
        print("       Use -Rbuck, -Rbeta, -Rnuisance, -Rvar, -Rfitts, -Rerrts, -Rwherr,")
        print("       -Obuck, -Obeta, -Onuisance, -Oerrts or -Ofitts")
        sys.exit(1)

    print_header(args)

    # Parse input files
    input_files = parse_input_files(args.input)

    # The same run listed twice is silently concatenated twice, double-counting its
    # timepoints and its events. The usual cause is a glob like '*_final.nii.*' matching
    # both a .nii.gz and a .nii.zst copy of the same data.
    from fastfuncstuff.design.bids_events import find_duplicate_inputs

    _dupes = find_duplicate_inputs(input_files)
    if _dupes:
        _lines = []
        for grp in _dupes[:10]:
            _lines.append("  " + "  ".join(Path(input_files[i]).name for i in grp))
        if len(_dupes) > 10:
            _lines.append(f"  ... and {len(_dupes) - 10} more")
        raise SystemExit(
            f"\n❌ {len(_dupes)} run(s) appear more than once in -input, differing only by "
            f"file extension:\n" + "\n".join(_lines) + "\n\n"
            "Each would be concatenated as a separate run, double-counting that data.\n"
            "Narrow the glob to one compression format (e.g. '*_final.nii.gz')."
        )

    # Length agreement is checked before -sort touches either list: the two are paired
    # by position, and reordering a mismatched pair indexes off the end.
    if args.events and len(args.events) > 1 and len(args.events) != len(input_files):
        raise SystemExit(
            f"\n❌ {len(input_files)} input runs but {len(args.events)} events files.\n"
            "-events takes one TSV per run (paired by position) or a single shared TSV."
        )

    if getattr(args, "sort_runs", False):
        if args.onsets:
            raise SystemExit(
                "❌ -sort is not compatible with -onsets: AFNI timing files are "
                "per-condition with one line per run, so run order is baked into the "
                "file and reordering -input alone would desynchronise them."
            )
        from fastfuncstuff.design.bids_events import sort_runs_by_entities

        order, sorted_inputs, sorted_events = sort_runs_by_entities(
            input_files, list(args.events) if args.events and len(args.events) > 1 else None
        )
        if order != list(range(len(order))):
            print("🔀 -sort: reordering runs into (session, task, run) acquisition order")
            input_files = sorted_inputs
            if sorted_events is not None:
                args.events = sorted_events
        else:
            print("🔀 -sort: runs already in (session, task, run) order")

    print(f"📁 Input files: {len(input_files)} file(s)")
    for f in input_files:
        print(f"   • {f}")
    print()

    # Fail fast on a mask/data grid mismatch. The full check lives in
    # analyze_from_design_matrix, but by then we've paid for a full volume load
    # (minutes for large 4D inputs). Headers are cheap — nibabel reads shape
    # without touching the data — so compare grids up front.
    if args.mask:
        data_shape = nifti_shape(input_files[0])[:3]
        mask_shape = nifti_shape(args.mask)[:3]
        if mask_shape != data_shape:
            raise SystemExit(
                f"❌ Mask/data grid mismatch: mask '{args.mask}' is {mask_shape} "
                f"but input '{input_files[0]}' is {data_shape}. "
                "Resample the mask onto the data grid (or pick the right mask) "
                "before running."
            )

    if args.handle_missing and args.no_guard:
        raise SystemExit("❌ -handle_missing needs the guard's detection; drop -no_guard.")
    if args.nuisance_group and not args.nuisance_summary:
        raise SystemExit("❌ -nuisance_group only shapes -nuisance_summary; add it or drop it.")
    if args.nuisance_summary and args.handle_missing:
        # the family refits overwrite rows after the in-fit set tests ran
        raise SystemExit(
            "❌ -nuisance_summary cannot be combined with -handle_missing (the censored "
            "family refits would leave its maps from the uncensored fit)."
        )
    if args.fout and args.handle_missing:
        # same reason: the per-stimulus F is tested inside the fit, before the refits
        raise SystemExit(
            "❌ -fout cannot be combined with -handle_missing (the censored family refits "
            "would leave its per-stimulus F from the uncensored fit)."
        )
    if args.handle_missing:
        # OLS-only and REML-only both refit families fine. What cannot work is
        # the OLS *baseline alongside* REML: that bucket is streamed out by a
        # write callback that fires inside the ARMA fit, before any family has
        # been refitted, so its family voxels would keep their uncensored
        # values -- exactly the silent wrongness this flag exists to remove.
        _ols_flags = [
            n for n in ("Obuck", "Obeta", "Onuisance", "Oerrts", "Ofitts") if getattr(args, n, None)
        ]
        _reml_flags = [
            n
            for n in ("Rvar", "Rbuck", "Rbeta", "Rnuisance", "Rfitts", "Rerrts", "Rwherr")
            if getattr(args, n, None)
        ]
        if _ols_flags and _reml_flags:
            raise SystemExit(
                "❌ -handle_missing cannot write OLS and REML outputs in one run "
                f"({', '.join('-' + f for f in _ols_flags + _reml_flags)}). The OLS "
                "baseline is streamed out from inside the ARMA fit, before the "
                "censored refit happens, so its missing-data voxels would be "
                "wrong. Run the two passes separately — each is corrected on its "
                "own."
            )
        if args.hrfopt_prefix or args.slibase or args.slibase_sm:
            raise SystemExit(
                "❌ -handle_missing cannot yet be combined with per-voxel HRF "
                "(-hrfopt_prefix) or slicewise regressors (-slibase): both already "
                "partition voxels by design, and families multiply against that "
                "grouping rather than composing with it."
            )
    if args.no_guard and (args.save_runmask or args.save_dofloss):
        raise SystemExit(
            "❌ -save_runmask / -save_dofloss need the missing-data guard, but "
            "-no_guard disabled it."
        )

    # -handle_missing writes its bookkeeping by default, named off whichever
    # bucket the run is producing. The dof-loss map especially: without it the
    # bucket's t-stats sit at the header dof, which is wrong for exactly the
    # voxels this flag went to the trouble of rescuing.
    if args.handle_missing:
        _bucket = next(
            (
                getattr(args, n)
                for n in ("Rbuck", "Obuck", "Rbeta", "Obeta", "Rnuisance", "Onuisance")
                if getattr(args, n, None)
            ),
            None,
        )
        if _bucket is not None:
            if not args.no_runmask and not args.save_runmask:
                args.save_runmask = _insert_path_suffix(_bucket, "_runmask")
            if not args.no_dofloss and not args.save_dofloss:
                args.save_dofloss = _insert_path_suffix(_bucket, "_dofloss")
        elif not (args.no_runmask and args.no_dofloss):
            print(
                "ℹ️  -handle_missing: no bucket output to name the run-inclusion / "
                "dof-loss maps after; pass -save_runmask / -save_dofloss "
                "explicitly if you want them."
            )

    # Get TR: an explicit -tr overrides whatever is in the header (headers get
    # mangled by upstream tools, so being explicit at the modeling stage is safer).
    if args.tr is not None:
        tr = args.tr
        print(f"⏱️  TR: {tr:.3f} seconds (specified)")
    else:
        tr = get_tr_from_file(input_files[0])
        args.tr = tr
        print(f"⏱️  TR: {tr:.3f} seconds (from header)")
    args.microtime_dt = resolve_microtime_dt(args.tr, args.microtime_dt)
    try:
        args.microtime_offset = resolve_microtime_offset(
            args.microtime_offset, input_files, args.tr
        )
        microtime_onset_bin = microtime_offset_bins(
            args.microtime_offset, args.tr, args.microtime_dt
        )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    trim = trim_spec_from_args(args, tr=tr)
    if trim.onset_offset:
        if args.matrix:
            # Covers -spec too (compiled to a matrix above): neither path rebuilds
            # timing through apply_trim_to_timing, so the offset would be ignored.
            sys.exit(
                "ERROR: -onset_offset shifts event timing, so it needs -events or "
                "-onsets; a -matrix/-spec design has its timing fixed already."
            )
        if len(trim.onset_offset) not in (1, len(input_files)):
            sys.exit(
                f"ERROR: -onset_offset takes one value or one per run: got "
                f"{len(trim.onset_offset)} values for {len(input_files)} runs."
            )
    if trim.active and args.matrix and not _matrix_from_spec:
        # A user-supplied xmat already fixes the timeline: its rows are the
        # design, and there is no timing left to shift onto a shorter one. A
        # spec is different -- it is compiled above against the trimmed runs.
        print(
            "ERROR: -drop_first/-drop_last cannot be combined with -matrix. The xmat "
            "has a fixed row count; rebuild it against the trimmed runs (or use "
            "-spec, which is compiled against them automatically).",
            file=sys.stderr,
        )
        sys.exit(1)
    print()

    # Detect input format (for informational purposes only)
    # NOTE: All outputs are written as NIfTI .nii.gz regardless of input format
    if args.force_format:
        output_format = args.force_format  # Keep var name for compatibility
    else:
        output_format = detect_format(input_files[0])
    from fastfuncstuff.io.gifti import is_gifti

    surface_input = is_gifti(str(input_files[0]).split("[")[0])
    # For outputs the tool names itself (single trials, R² maps without -Rbuck).
    out_ext = ".func.gii" if surface_input else ".nii.gz"
    blurs = [f for f, on in (("-do_blur", args.do_blur is not None),
                             ("-blur_to_fwhm", args.blur_to_fwhm is not None),
                             ("-blur_to_tsnr", args.blur_to_tsnr is not None)) if on]  # fmt: skip
    if len(blurs) > 1:
        print(f"❌ ERROR: {' and '.join(blurs)} are alternatives: pick one.", file=sys.stderr)
        sys.exit(1)
    if args.blur_to_local and args.blur_to_fwhm is None:
        print("❌ ERROR: -blur_to_local goes with -blur_to_fwhm.", file=sys.stderr)
        sys.exit(1)
    if blurs and blurs[0] != "-do_blur" and not surface_input and not args.mask:
        # The guard's own mask keeps every voxel with a signal, air included, and
        # white noise there would drag the measured smoothness down.
        print(f"❌ ERROR: {blurs[0]} on volume data needs -mask (the brain).", file=sys.stderr)
        sys.exit(1)
    from fastfuncstuff.processing.roi_reads import adopt_roi_series_input

    series_error = adopt_roi_series_input(args, input_files)
    if series_error:
        print(f"❌ ERROR: {series_error}", file=sys.stderr)
        sys.exit(1)
    if args.atlas:
        _refuse_roi_incompatible(args)
    elif args.roi_maps:
        print("❌ ERROR: -roi_maps needs -atlas/-rois.", file=sys.stderr)
        sys.exit(1)
    if depth_requested(args) and not args.atlas:
        print(
            "❌ ERROR: -fs_subj / -white_mesh sample ROIs by depth: give -atlas/-rois.",
            file=sys.stderr,
        )
        sys.exit(1)
    if surface_input:
        # Surface data run as AFNI's 1-D volume (V, 1, 1, T); the GLM itself does
        # not care, but anything spatial assumes a voxel grid and has no surface
        # twin yet (Surfaces as an analysis space, S3-S5).
        grid_only = [flag for flag, on in () if on]
        if grid_only:
            print(
                f"❌ ERROR: {', '.join(grid_only)} need a voxel grid; surface (.gii) input "
                "has no surface version yet (planned: heat smoothing, surface FWHM, "
                "surface ClustSim).",
                file=sys.stderr,
            )
            sys.exit(1)
        needs_mask = (
            args.save_tsnr
            or args.save_grandmean
            or args.save_mask
            or args.save_acf
            or args.clustsim
        )
        if needs_mask and not args.mask:
            print(
                "❌ ERROR: the diagnostics need -mask on surface input (an automask has no "
                "meaning on vertices): pass the projection's ?h.mask.shape.gii.",
                file=sys.stderr,
            )
            sys.exit(1)
        # A bare (or AFNI-style) output name on surface input means GIfTI: a NIfTI
        # holding vertices opens as a 1-D volume nowhere useful. Naming them here
        # once lets every writer and derived sibling (_partialR2, _nods,
        # _ffsremlvar) follow the extension.
        for flag, ext in _SURFACE_OUTPUT_EXT.items():
            value = getattr(args, flag, None)
            if value and not has_imaging_ext(value):
                setattr(args, flag, output_file(value, ext).as_file())
        print("📥 Input: surface data (GIfTI, read as V x 1 x 1)")
        print("📤 Output: GIfTI unless an output is named .nii/.nii.gz/.nii.zst")
    else:
        print(f"📥 Input format detected: {output_format}")
        print("📤 Output format: NIfTI (.nii.gz) - all outputs written as compressed NIfTI")
    print()

    # Print summary of requested outputs
    print_output_summary(args, out_ext)

    # Parse device specification using shared utility
    import os

    _, cpu_threads_override, _ = parse_device_arg(args.device)
    # No TF32: a float32 product at TF32's ~3 significant digits wrecked the held-out
    # R2 of a design with small, near-collinear nuisance columns (RVT lags) on CUDA --
    # median -127 on a synthetic replica, fine on the CPU. Statistics are not where
    # TF32's speed is worth that; ffs_group made the same call against 3dttest++.
    device = setup_device(
        args.device,
        float64_only="ffs_reml -use_double" if args.use_double else None,
        tf32=False,
    )
    if cpu_if_mps(device, "reml") != device:
        print("ffs_reml: the CPU beats Metal on this tool; running there.")
        device = setup_device("cpu", tf32=False)

    if device.type == "cpu":
        from fastfuncstuff.utils import resolve_cpu_threads

        num_threads, thread_source = resolve_cpu_threads(cpu_threads_override)
        # Propagate to MKL/OpenMP for any library that reads them later, and
        # for children we spawn. (Most OpenMP runtimes latch the value at their
        # first parallel region, so this backs up torch's setting rather than
        # replacing it.)
        os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(num_threads))
        print(f"🖥️  Device: {device}")
        print(f"⚡ CPU threads: {num_threads} ({thread_source})")
    else:
        print(f"🖥️  Device: {device}")
    print()

    # Parse ARMA grids if provided (values pre-extracted from argv by _extract_grid_args)
    a_grid = None
    b_grid = None
    if a_grid_str:
        a_grid = parse_grid_arg(a_grid_str).to(device)
        print(
            f"🔢 Custom a_grid: {a_grid.numel()} points [{a_grid[0].item():.4g}, {a_grid[-1].item():.4g}]"
        )
    elif args.a_grid:
        # Fallback: value didn't need pre-extraction (no leading '-')
        a_grid = parse_grid_arg(args.a_grid).to(device)
        print(
            f"🔢 Custom a_grid: {a_grid.numel()} points [{a_grid[0].item():.4g}, {a_grid[-1].item():.4g}]"
        )
    if b_grid_str:
        b_grid = parse_grid_arg(b_grid_str).to(device)
        print(
            f"🔢 Custom b_grid: {b_grid.numel()} points [{b_grid[0].item():.4g}, {b_grid[-1].item():.4g}]"
        )
    elif args.b_grid:
        b_grid = parse_grid_arg(args.b_grid).to(device)
        print(
            f"🔢 Custom b_grid: {b_grid.numel()} points [{b_grid[0].item():.4g}, {b_grid[-1].item():.4g}]"
        )
    if a_grid_str or b_grid_str or args.a_grid or args.b_grid:
        print()

    # Print batch size if specified
    if args.batch_size:
        print(f"📦 Batch size: {args.batch_size:,} voxels per batch")
        print()

    # Determine requested output families
    want_ols = (
        args.Obuck is not None
        or args.Obeta is not None
        or args.Onuisance is not None
        or args.Oerrts is not None
        or args.Ofitts is not None
    )
    want_reml = any(
        x is not None
        for x in [
            args.Rvar,
            args.Rbuck,
            args.Rbeta,
            args.Rnuisance,
            args.nuisance_summary,
            args.Rfitts,
            args.Rerrts,
            args.Rwherr,
            args.save_clean,
            args.save_nuisance,
            args.save_taskfit,
        ]
    )
    ols_output_path = args.Obuck if args.Obuck else None

    # Load or build design matrix
    from fastfuncstuff.io.afni import read_afni_design_matrix

    if args.matrix:
        if args.stim_event_vec or args.stim_vec:
            print(
                "ERROR: -stim_event_vec / -stim_vec build design columns, so they only "
                "apply to the onset-based path (-events / -onsets). With -matrix the "
                "columns must already be in the .xmat.1D -- declare them as a "
                "[[stim_vec]] block in your design.toml and let ffs_design_spec "
                "compile them in."
            )
            sys.exit(1)
        # Load design matrix from file
        design_info = read_afni_design_matrix(args.matrix)
        if args.noise_comps:
            print()
            print("Adding -noise_comps to the loaded design...")
            _nc_blocks = collect_noise_comp_blocks(
                args,
                input_files,
                design_info["run_starts"],
                xmat_nuisance_per_run(design_info, device=device),
                trim=trim,
                device=device,
                verbose=True,
            )
            append_nuisance_blocks_to_design_info(design_info, _nc_blocks)
        # Echo a summary so -matrix / -spec runs confirm run structure, polort
        # and nuisance width just like the onset-building path does.
        _report_loaded_design(design_info, source=str(args.matrix))
    else:
        # Build design matrix from onsets
        print()
        print("=" * 70)
        print("Building design matrix from onsets")
        print("=" * 70)
        print()

        from fastfuncstuff.cli_utils import parse_timing_spec

        print("Parsing event timing...")
        try:
            timing = parse_timing_spec(
                events=args.events,
                onsets=args.onsets,
                durations_arg=args.durations,
                n_runs=len(input_files),
                event_ignore=args.event_ignore,
                event_cols=tuple(args.event_cols) if args.event_cols else None,
                round_durations=args.round_durations,
                input_files=input_files,
                event_filters=event_filters,
                event_prefix=args.event_prefix,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)

        all_onsets = timing.all_onsets
        durations = timing.durations
        condition_labels = timing.condition_labels
        n_conditions = timing.n_conditions
        n_runs = len(input_files)

        if len(set(durations)) == 1:
            print(f"\n  Single duration for all conditions: {durations[0]:.3f}s")
        else:
            print(
                f"\n  Per-condition durations: {dict(zip(condition_labels, durations, strict=False))}"
            )

        # Parse HRF model arguments
        print()
        from fastfuncstuff.cli_utils import parse_hrf_model_args

        hrf_info = parse_hrf_model_args(
            hrf_model_arg=args.hrf_model,
            canonical_arg=args.canonical,
            durations=durations,
            condition_labels=condition_labels,
            tr=args.tr,
        )

        hrf_model_name = hrf_info["hrf_model_name"]
        is_fir_model = hrf_info["is_fir_model"]
        fir_bot = hrf_info["fir_bot"]
        fir_top = hrf_info["fir_top"]
        n_basis = hrf_info["n_basis"]
        condition_labels_full = hrf_info["condition_labels_full"]

        # ffs_reml doesn't support -hrf_opt or -single_trial, so no compatibility check needed
        # (FIR is compatible with ARMA modeling)

        # Compute run starts from input files
        print()
        print("Computing run structure...")
        run_starts = [0]
        total_tps = 0
        run_lengths_tr: list[int] = []
        for f in input_files:
            img_shape = nifti_shape(f)
            run_len = img_shape[3] if len(img_shape) > 3 else img_shape[0]
            # The run structure describes what survives -drop_first/-drop_last,
            # because that is what the design and the loaded data will contain.
            run_len = trim.trimmed_length(run_len) if trim.active else run_len
            run_lengths_tr.append(run_len)
            total_tps += run_len
            if f != input_files[-1]:  # Don't add start for after last run
                run_starts.append(total_tps)
        n_timepoints = total_tps

        # Shift event timing onto the retained window (see design/trim.py). Done
        # before the late-event guard below, so that guard judges the real design.
        apply_trim_to_timing(timing, trim, run_lengths_tr=run_lengths_tr, n_runs=n_runs)
        all_onsets = timing.all_onsets

        # Rounding comes after the trim shift, so the snap lands on the TR grid
        # the design is actually built on.
        all_onsets = apply_onset_rounding(args, all_onsets, tr, args.microtime_offset, verbose=True)

        print(f"  Runs: {n_runs}")
        print(f"  Total timepoints: {n_timepoints}")
        print(f"  Run starts (TRs): {run_starts}")

        # An onset at or past its run's end contributes an all-zero column (single-trial)
        # or silently nothing (condition-level). A scan cut short while the stimulus ran
        # on is routine, so those events are dropped with a warning; a condition left
        # with no events anywhere is a rank-deficient design and the signature of timing
        # paired with the wrong runs, so that stays fatal unless -allow_late_events.
        from fastfuncstuff.design.bids_events import drop_late_events, find_late_events

        _run_lengths = compute_run_lengths(run_starts, n_timepoints)
        _run_len_sec = [rl * tr for rl in _run_lengths]
        late = find_late_events(all_onsets, _run_len_sec, condition_labels)
        if late:
            n_late = sum(item["n_late"] for item in late)
            lines = [
                f"  run {item['run']:>3} (len {item['length_sec']:.0f}s): "
                f"{item['n_late']} event(s), last onset {item['last_onset']:.1f}s "
                f"[{', '.join(item['conditions'])}]"
                for item in late[:12]
            ]
            if len(late) > 12:
                lines.append(f"  ... and {len(late) - 12} more run(s)")
            detail = "\n".join(lines)
            kept = drop_late_events(all_onsets, _run_len_sec)
            emptied = [
                lab
                for lab, before, after in zip(condition_labels, all_onsets, kept, strict=True)
                if any(np.size(o) for o in before) and not any(np.size(o) for o in after)
            ]
            if emptied and not args.allow_late_events:
                raise SystemExit(
                    f"\n❌ {n_late} event(s) start at or after the end of their run, "
                    f"across {len(late)} run(s):\n{detail}\n\n"
                    f"Dropping them leaves no events at all for: {', '.join(emptied)} "
                    "(an all-zero column, a rank-deficient fit).\n"
                    "Most often the events files are paired with the wrong runs — events "
                    "are matched to -input by position (or by -sort). Check the pairing "
                    "first; use -allow_late_events to drop them and continue anyway."
                )
            print(f"\n⚠️  Dropping {n_late} event(s) starting at/after their run's end:")
            print(detail)
            print(
                "  (a scan stopped early; if not, check the events are paired with the right runs)"
            )
            all_onsets = kept

        # -polort N for every run, else each run's own automatic degree.
        polort = resolve_polort(args.polort, compute_run_lengths(run_starts, n_timepoints), tr)

        # Per-voxel HRF: load assignments + library if -hrfopt_prefix set
        hrf_library_obj = None
        hrf_indices_obj = None
        pair_basis = False
        model_durations = durations
        if args.hrfopt_prefix:
            from fastfuncstuff.cli_utils import load_hrf_index_for_input

            hrf_lib_file = f"{parse_prefix(args.hrfopt_prefix).stem}_hrf_library.pt"
            if not Path(hrf_lib_file).exists():
                print(f"ERROR: HRF library file not found: {hrf_lib_file}")
                sys.exit(1)

            print()
            print(f"Loading per-voxel HRF assignments from {args.hrfopt_prefix}...")
            # Volume-aligned (no mask) — analyze_from_design_matrix masks alongside data
            try:
                hrf_indices_obj = load_hrf_index_for_input(
                    args.hrfopt_prefix, load_nifti(str(input_files[0]).split("[")[0]).header
                )
            except (FileNotFoundError, ValueError) as exc:
                sys.exit(f"ERROR: {exc}")
            from fastfuncstuff.cli_utils import load_hrfopt_library

            # The shared loader inherits duration_convolved (impulse onsets for a
            # library that carries the boxcar) and checks the indices and the
            # -microtime_dt against the saved library.
            hrf_library_obj, _durations = load_hrfopt_library(
                args.hrfopt_prefix,
                hrf_indices_obj,
                microtime_dt=args.microtime_dt,
                device=device,
                model_durations=list(durations),
                pairs=True,
            )
            assert _durations is not None
            model_durations = _durations
            unique_hrfs, counts = torch.unique(hrf_indices_obj, return_counts=True)
            print(f"  HRF library shape: {tuple(hrf_library_obj.shape)}")
            if hrf_library_obj.ndim == 3:
                # ffs_hrftdv: an early and a late curve per entry, fit together as
                # two columns per condition so the late one can take the venous part.
                pair_basis = True
                n_basis = int(hrf_library_obj.shape[1])
                suffixes = (
                    ["_early", "_late"] if n_basis == 2 else [f"_b{k}" for k in range(n_basis)]
                )
                condition_labels_full = [f"{c}{s}" for c in condition_labels for s in suffixes]
                print(f"  Early/late pairs: {n_basis} columns per condition")
            print(
                f"  {len(unique_hrfs)} unique HRFs across {hrf_indices_obj.numel():,} volume voxels"
            )

        # Build task design matrix using refactored function
        print()
        from fastfuncstuff.cli_utils import build_task_design_from_args

        task_design, designs_by_hrf = build_task_design_from_args(
            hrf_model_name=hrf_model_name,
            is_fir_model=is_fir_model,
            fir_bot=fir_bot,
            fir_top=fir_top,
            n_basis=n_basis,
            all_onsets=all_onsets,
            stim_durations=model_durations,
            n_conditions=n_conditions,
            n_timepoints=n_timepoints,
            run_starts=run_starts,
            tr=args.tr,
            microtime_dt=args.microtime_dt,
            device=device,
            hrf_opt=args.hrfopt_prefix,
            hrf_library=hrf_library_obj,
            hrf_indices=hrf_indices_obj,
            n_voxels=hrf_indices_obj.numel() if hrf_indices_obj is not None else None,
            microtime_offset=args.microtime_offset,
        )

        per_voxel_hrf_mode = designs_by_hrf is not None
        if per_voxel_hrf_mode:
            # In per-HRF mode all designs share column count — use first as the
            # canonical "task_design" for shape/label bookkeeping below.
            rep_hrf_idx = next(iter(designs_by_hrf.keys()))
            task_design = designs_by_hrf[rep_hrf_idx]
            print(
                f"  Per-voxel HRF: {len(designs_by_hrf)} task designs, "
                f"each {tuple(task_design.shape)}"
            )
        else:
            assert task_design is not None
            print(f"  Task design shape: {task_design.shape}")

        # --- Single-trial design rewrite ---
        # `-single_trials LABEL` converts the condition-based task design into
        # one regressor per event (GLMsingle-style). Trials are sorted by
        # absolute onset time, so output betas read chronologically.
        is_single_trial = False
        trial_cond_ids = None
        trial_run_ids = None
        if args.single_trials:
            if is_fir_model:
                print("ERROR: -single_trials is incompatible with FIR/TENT models.")
                sys.exit(1)
            if per_voxel_hrf_mode and (n_basis or 1) > 1:
                print(
                    "ERROR: -single_trials with -hrfopt_prefix requires n_basis=1 "
                    "(SPMG1 / glmsingle). SPM derivatives (SPMG2/3) cannot be combined "
                    "with per-voxel HRF libraries."
                )
                sys.exit(1)

            from fastfuncstuff.glm.ridge import create_single_trial_design

            print()
            print(
                f"🎯 Single-trial mode (label: {args.single_trials}) — "
                "rebuilding design with one regressor per event"
                + (" × per-voxel HRF" if per_voxel_hrf_mode else "")
            )

            st_design_out, trial_labels, trial_cond_ids, trial_run_ids, _cond_design = (
                create_single_trial_design(
                    onsets_by_condition=all_onsets,
                    durations=model_durations,
                    run_starts=run_starts,
                    tr=args.tr,
                    n_timepoints=n_timepoints,
                    microtime_dt=args.microtime_dt,
                    condition_labels=condition_labels,
                    device=device,
                    hrf_model_name=hrf_model_name,
                    n_basis=n_basis if n_basis else 1,
                    hrf_library=hrf_library_obj if per_voxel_hrf_mode else None,
                    hrf_index_per_voxel=hrf_indices_obj if per_voxel_hrf_mode else None,
                    microtime_onset=microtime_onset_bin,
                )
            )

            if per_voxel_hrf_mode:
                # create_single_trial_design returned (n_hrfs, n_t, n_trials).
                # Replace the condition-based designs_by_hrf with per-HRF single-trial.
                assert st_design_out.dim() == 3, (
                    f"Expected 3D stacked design, got {st_design_out.shape}"
                )
                designs_by_hrf = {int(i): st_design_out[i] for i in range(st_design_out.shape[0])}
                task_design = designs_by_hrf[next(iter(designs_by_hrf.keys()))]
                print(
                    f"  Single-trial × HRF designs: {len(designs_by_hrf)} HRFs, "
                    f"each {tuple(task_design.shape)}"
                )
            else:
                task_design = st_design_out
                print(
                    f"  Single-trial design: {tuple(task_design.shape)} "
                    f"({len(trial_labels)} columns)"
                )

            # Companion table describing every single-trial column, in column order.
            # Written here rather than at save time because the design (and therefore
            # the ordering) is what it describes, and three separate save paths below
            # emit the same trial ordering.
            from fastfuncstuff.design.trial_table import write_single_trial_event_table

            # ffs_reml has no -prefix; its single-trial buckets are named after the
            # -single_trials label (ols_LABEL_single / reml_LABEL_single), so the
            # companion table sits beside them under the same label.
            write_single_trial_event_table(
                str(args.single_trials),
                args.events,
                run_starts,
                args.tr,
                event_ignore=args.event_ignore,
                event_cols=tuple(args.event_cols) if args.event_cols else None,
                n_runs=n_runs,
                run_lengths_sec=_run_len_sec,
                n_basis=n_basis if n_basis else 1,
                event_filters=event_filters,
                event_prefix=args.event_prefix,
            )

            # Override label/count bookkeeping so downstream design_info uses
            # per-trial columns (each trial is its own "condition" for output).
            condition_labels_full = trial_labels
            condition_labels = trial_labels
            n_conditions = len(trial_labels)
            is_single_trial = True

        # --- Continuous stimulus vectors (-stim_event_vec / -stim_vec) ---
        # Appended AFTER the single-trial rewrite on purpose: a stim vector
        # describes a continuous input (an oscillating background), so there is
        # no trial to split it into. It stays one column per input column and
        # soaks up its own variance while the trial betas are estimated around
        # it. Living in the task block (not the nuisance block) is what gives it
        # a beta and a t-stat, and what makes cross-validation fit it on the
        # training runs instead of projecting it out.
        stim_vec_blocks = collect_stim_vec_blocks(
            args,
            run_starts,
            n_timepoints,
            trim=trim,
            verbose=True,
        )
        stim_vec_labels: list[str] = []
        stim_vec_groups: list[tuple[str, int, int]] = []
        if stim_vec_blocks and pair_basis:
            sys.exit(
                "ERROR: -stim_vec cannot yet be combined with an ffs_hrftdv pair library "
                "(-hrf_opt): the vectors would need an early/late split of their own."
            )
        if stim_vec_blocks:
            print()
            print(f"Adding {len(stim_vec_blocks)} continuous stimulus vector block(s)...")
            task_design, designs_by_hrf, stim_vec_labels, stim_vec_groups = (
                append_stim_vecs_to_task_design(
                    stim_vec_blocks,
                    task_design=None if per_voxel_hrf_mode else task_design,
                    designs_by_hrf=designs_by_hrf if per_voxel_hrf_mode else None,
                    hrf_library=hrf_library_obj,
                    hrf_model_name=hrf_model_name,
                    is_fir_model=is_fir_model,
                    n_basis=n_basis,
                    n_timepoints=n_timepoints,
                    tr=args.tr,
                    microtime_dt=args.microtime_dt,
                    run_starts=run_starts,
                    device=device,
                    microtime_onset=microtime_onset_bin,
                )
            )
            if per_voxel_hrf_mode:
                assert designs_by_hrf is not None
                task_design = designs_by_hrf[next(iter(designs_by_hrf.keys()))]

        # Build nuisance design (polynomials + ortvec)
        print()
        print("Building nuisance regressors...")
        nuisance_blocks = collect_nuisance_blocks(
            args,
            run_starts,
            n_timepoints,
            verbose=True,
        )
        if args.noise_comps:
            nuisance_blocks = nuisance_blocks + collect_noise_comp_blocks(
                args,
                input_files,
                run_starts,
                build_nuisance_per_run(
                    run_starts=run_starts,
                    n_timepoints=n_timepoints,
                    polort=polort,
                    device=device,
                    blocks=nuisance_blocks,
                ),
                trim=trim,
                device=device,
                verbose=True,
            )
        nuisance_design = build_nuisance_block_diag(
            run_starts=run_starts,
            n_timepoints=n_timepoints,
            polort=polort,
            device=device,
            blocks=nuisance_blocks,
            verbose=True,
        )

        # Build full design: [task | nuisance]
        full_design = torch.cat([task_design, nuisance_design], dim=1)
        # Per-voxel HRF: build one full design per HRF (same nuisance, different task).
        full_designs_by_hrf = None
        if per_voxel_hrf_mode:
            # per_voxel_hrf_mode is defined as designs_by_hrf is not None, and every
            # later reassignment of designs_by_hrf stays inside a per_voxel_hrf_mode
            # branch too, so it's guaranteed non-None here.
            assert designs_by_hrf is not None
            full_designs_by_hrf = {
                int(h): torch.cat([designs_by_hrf[h], nuisance_design], dim=1)
                for h in designs_by_hrf
            }
        print()
        print(f"Full design matrix shape: {full_design.shape}")
        print(f"  Task columns: {task_design.shape[1]}")
        print(f"  Nuisance columns: {nuisance_design.shape[1]}")
        if per_voxel_hrf_mode:
            print(f"  Per-HRF designs: {len(full_designs_by_hrf)}")

        # Create design_info dict to match format from read_afni_design_matrix
        task_indices = list(range(task_design.shape[1]))
        nuisance_indices = list(range(task_design.shape[1], full_design.shape[1]))

        # Build column labels
        column_labels = []
        if is_fir_model:
            # FIR: condition_labels_full already has expanded labels (e.g., "cond1_t0.0s", "cond1_t1.5s", ...)
            # Add #0 suffix to match AFNI format
            for cond_label in condition_labels_full:
                column_labels.append(f"{cond_label}#0")
        else:
            # Canonical: condition_labels_full = condition_labels (no expansion)
            for cond_label in condition_labels_full:
                column_labels.append(f"{cond_label}#0")

        # Stim vector columns sit at the end of the task block, so their labels
        # go in before the nuisance ones.
        column_labels.extend(stim_vec_labels)

        # Add nuisance labels
        _nuisance_label_offset = len(column_labels)
        column_labels.extend(polort_column_labels(polort, n_runs))

        # Nuisance block labels (one entry per column; widest column count
        # per block when per-run widths differ).
        for block in nuisance_blocks:
            column_labels.extend(block.get_column_names())

        # Build stim_bots and stim_tops
        if is_fir_model or pair_basis:
            # FIR, and early/late pairs: each condition has n_basis columns
            stim_bots = []
            stim_tops = []
            for cond_idx in range(n_conditions):
                bot = cond_idx * n_basis
                top = (cond_idx + 1) * n_basis - 1
                stim_bots.append(bot)
                stim_tops.append(top)
        else:
            # Canonical: each condition has 1 column
            stim_bots = list(range(n_conditions))
            stim_tops = list(range(n_conditions))

        # One stim class per vector block, so a multi-column vector gets a
        # single grouped F-test rather than N unrelated one-column classes.
        stim_labels_all = list(condition_labels)
        for vec_label, bot, top in stim_vec_groups:
            stim_bots.append(bot)
            stim_tops.append(top)
            stim_labels_all.append(vec_label)

        full_design_np = full_design.cpu().numpy()
        design_info = {
            "matrix": full_design_np,
            "design_matrix": full_design_np,
            "tr": args.tr,
            "n_timepoints": full_design_np.shape[0],
            "n_regressors": full_design_np.shape[1],
            "column_labels": column_labels,
            "stim_indices": task_indices,
            "nuisance_indices": nuisance_indices,
            "stim_bots": stim_bots,
            "stim_tops": stim_tops,
            "stim_labels": stim_labels_all,  # Original (unexpanded) labels + stim vectors
            # Task columns that are NOT trials/conditions, so the single-trial
            # writers can drop them (they have no onset and no trial-table row).
            "stim_vec_indices": [i for _, bot, top in stim_vec_groups for i in range(bot, top + 1)],
            "run_starts": run_starts,
            "n_runs": n_runs,
        }

        if args.contrasts:
            from fastfuncstuff.cli_utils import glt_from_contrast_files

            try:
                design_info["glt_labels"], design_info["glt_matrices"] = glt_from_contrast_files(
                    args.contrasts,
                    stim_labels_all,
                    stim_bots,
                    stim_tops,
                    full_design_np.shape[1],
                    extra_labels=stim_vec_labels,
                )
            except ValueError as exc:
                sys.exit(f"ERROR: {exc}")
            print(f"  Contrasts: {', '.join(design_info['glt_labels'])}")
            from fastfuncstuff.design.spec import parse_conjunctions_text

            for _path in args.contrasts:
                conjunction_requests += [
                    (c.label, c.components)
                    for c in parse_conjunctions_text(Path(_path).read_text(), str(_path))
                ]

        print()
        print("=" * 70)
        print()

    conjunction_requests += [(label, comps) for label, comps in (args.conj or [])]
    if conjunction_requests:
        from fastfuncstuff.glm.conjunction import plan_conjunctions

        try:
            plan_conjunctions(conjunction_requests, design_info)
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
        print(f"  Conjunctions: {', '.join(label for label, _ in conjunction_requests)}")

    # Setup OLS write callback if any OLS output is requested
    _ols_write_callback = None
    if want_ols:
        # Capture single_trials flag and design_info for callback
        want_single_trials = args.single_trials
        callback_design_info = design_info  # Capture in closure

        def write_ols_results(ols_results, original_shape, affine):
            """Write OLS results immediately after computation"""
            print("\n💾 Writing OLS outputs (before ARMA)...")

            # OLS residuals / fitted series (full-model), if requested. Written
            # here while ols_results is still in memory (it's cleared afterward).
            if args.Oerrts or args.Ofitts:
                from fastfuncstuff.glm.outputs import (
                    _ensure_numpy,
                    _get_voxel_mask,
                    _resolve_shape,
                )

                _ols_vm = _get_voxel_mask(ols_results)
                _ols_shape = _resolve_shape(ols_results, original_shape)
                _ols_aff = affine if affine is not None else np.eye(4)
                _ols_hdr = getattr(ols_results, "nifti_header", None)
                if args.Oerrts and getattr(ols_results, "residuals", None) is not None:
                    print(f"  • Writing OLS residuals: {args.Oerrts}")
                    save_nifti(
                        _voxels_to_4d_volume(
                            _ensure_numpy(ols_results.residuals), _ols_shape, _ols_vm
                        ),
                        output_path=output_file(args.Oerrts).as_file(),
                        affine=_ols_aff,
                        header=_ols_hdr,
                    )
                if args.Ofitts and getattr(ols_results, "predicted", None) is not None:
                    print(f"  • Writing OLS fitted model: {args.Ofitts}")
                    save_nifti(
                        _voxels_to_4d_volume(
                            _ensure_numpy(ols_results.predicted), _ols_shape, _ols_vm
                        ),
                        output_path=output_file(args.Ofitts).as_file(),
                        affine=_ols_aff,
                        header=_ols_hdr,
                    )

            # IMPORTANT: When task_indices is passed to fit_glm(), the OLS results
            # already contain ONLY the task regressors (stimulus columns).
            # Extract stimulus labels for proper labeling
            stim_bots: list = callback_design_info.get("stim_bots", [])
            stim_tops: list = callback_design_info.get("stim_tops", [])
            stim_indices = []
            if stim_bots and stim_tops:
                for bot, top in zip(stim_bots, stim_tops, strict=False):
                    stim_indices.extend(range(bot, top + 1))

            # Extract labels for stimulus columns only (not all 322 columns!)
            if stim_indices and "column_labels" in callback_design_info:
                stim_labels = [callback_design_info["column_labels"][i] for i in stim_indices]
            else:
                stim_labels = callback_design_info.get("column_labels")

            # Set spatial metadata on OLS results for writing. The REML route
            # passes None for flattened data after already attaching the real
            # shape and affine, so only fill in what is given.
            if original_shape is not None:
                ols_results.original_shape = original_shape
            if affine is not None:
                ols_results.affine = affine
            from fastfuncstuff.glm.conjunction import apply_conjunctions

            apply_conjunctions(ols_results, callback_design_info.get("glt_conjunctions"))

            # Voxel-wise (-dsort) coefficients: appended as trailing beta/t-stat
            # sub-bricks only on -dsort_betas yes (default: dsort is a nuisance whose
            # per-run betas aren't reported). Mirrors the REML -Rbuck path.
            _want_dsort_betas = getattr(args, "dsort_betas", "no") == "yes"
            _ols_dsort_betas = getattr(ols_results, "dsort_betas", None)

            @contextlib.contextmanager
            def _spliced_ols_dsort(base_labels):
                if _ols_dsort_betas is None or not _want_dsort_betas:
                    yield list(base_labels) if base_labels is not None else base_labels
                    return
                d_labels = getattr(ols_results, "dsort_labels", None) or [
                    f"dsort#{k}" for k in range(_ols_dsort_betas.shape[1])
                ]
                saved_b, saved_t = ols_results.betas, ols_results.tstats
                try:
                    ols_results.betas = torch.cat([saved_b, _ols_dsort_betas], dim=1)
                    if (
                        saved_t is not None
                        and getattr(ols_results, "dsort_tstats", None) is not None
                    ):
                        ols_results.tstats = torch.cat([saved_t, ols_results.dsort_tstats], dim=1)
                    yield (list(base_labels) if base_labels is not None else []) + list(d_labels)
                finally:
                    ols_results.betas, ols_results.tstats = saved_b, saved_t

            if args.Obuck:
                print(f"  • Writing OLS betas + stats (bucket): {args.Obuck}")
                # Results already contain only stimulus columns (252), use stim_labels
                contrast_names = getattr(ols_results, "contrast_labels", None)

                # Build contrast_results dict if we have contrasts
                ols_contrast_results = None
                if (
                    hasattr(ols_results, "contrast_betas")
                    and ols_results.contrast_betas is not None
                ):
                    ols_contrast_results = {
                        "contrast_betas": ols_results.contrast_betas,
                        "contrast_tstats": ols_results.contrast_tstats,
                    }
                    # Add partial R² if available and requested
                    if (
                        hasattr(ols_results, "contrast_r2_partial")
                        and ols_results.contrast_r2_partial is not None
                    ):
                        ols_contrast_results["contrast_r2_partial"] = (
                            ols_results.contrast_r2_partial
                        )
                    # Add semi-partial R² if available and requested
                    if (
                        hasattr(ols_results, "contrast_r2_semipartial")
                        and ols_results.contrast_r2_semipartial is not None
                    ):
                        ols_contrast_results["contrast_r2_semipartial"] = (
                            ols_results.contrast_r2_semipartial
                        )

                if args.fout:
                    _tag_stim_fstats(ols_results, callback_design_info, stim_indices)
                with _spliced_ols_dsort(stim_labels) as _obuck_labels:
                    write_glm_bucket_as_nifti(
                        ols_results,
                        args.Obuck,
                        condition_names=_obuck_labels,  # stim labels (+ dsort on -dsort_betas yes)
                        contrast_names=contrast_names,
                        contrast_results=ols_contrast_results,
                        add_fdr=args.add_fdr,
                    )

            if args.Obeta:
                print(f"  • Writing OLS betas only: {args.Obeta}")
                # Write only betas using the write_glm_results_nifti function correctly
                # Create a temporary results-like object with only betas

                from fastfuncstuff.glm.outputs import (
                    _ensure_numpy,
                    _get_voxel_mask,
                    _reshape_parameter_map,
                    _resolve_shape,
                )

                affine = getattr(ols_results, "affine", np.eye(4))
                volume_shape = _resolve_shape(ols_results, None)
                voxel_mask = _get_voxel_mask(ols_results)

                # Append dsort coefficients last only on -dsort_betas yes.
                _obeta_betas = ols_results.betas
                if _want_dsort_betas and _ols_dsort_betas is not None:
                    _obeta_betas = torch.cat([_obeta_betas, _ols_dsort_betas], dim=1)
                betas_np = _ensure_numpy(_obeta_betas)
                betas_vol = _reshape_parameter_map(betas_np, volume_shape, voxel_mask)

                from fastfuncstuff.cli_utils import spinner

                _obeta_path = output_file(args.Obeta).as_file()
                with spinner(f"Writing {Path(_obeta_path).name}"):
                    save_nifti(
                        betas_vol,
                        output_path=_obeta_path,
                        affine=affine,
                        header=getattr(ols_results, "nifti_header", None),
                    )

            if args.Onuisance:
                # NOTE: When task_indices is provided, OLS results contain only stimulus columns.
                # There are no nuisance columns in the OLS results to write out.
                # Nuisance parameters are in the full design matrix but not fitted separately.
                if stim_indices:
                    print(
                        "  ⚠️  Skipping -Onuisance: OLS fit only includes stimulus columns (not nuisance)"
                    )
                    print(
                        "      To get nuisance parameters, fit the full model without StimBots/StimTops filtering"
                    )
                else:
                    # No filtering - all regressors are present
                    print(f"  • Writing OLS nuisance betas + stats: {args.Onuisance}")
                    write_glm_bucket_as_nifti(
                        ols_results,
                        args.Onuisance,
                        condition_names=stim_labels,
                        add_fdr=args.add_fdr,
                    )

            if want_single_trials:
                if stim_indices:
                    ols_single_path = f"ols_{want_single_trials}_single{out_ext}"
                    print(f"  • Writing OLS single-trial betas (onset order): {ols_single_path}")
                    if "matrix" in callback_design_info:
                        write_single_trials_output(
                            ols_results,
                            ols_single_path,
                            callback_design_info["matrix"],
                            stim_indices,
                            stim_labels,
                            n_stim_keep=len(stim_indices)
                            - len(callback_design_info.get("stim_vec_indices") or []),
                        )
                    else:
                        print(
                            "      ⚠️  Warning: Design matrix not available, cannot determine onset times"
                        )
                else:
                    print(
                        "  ⚠️  Skipping single-trial output: No stimulus columns found (StimBots/StimTops)"
                    )

            # Partial and semi-partial R² siblings of the bucket, if requested.
            from fastfuncstuff.glm.outputs import (
                _get_voxel_mask,
                _resolve_shape,
                write_partial_r2_with_labels,
            )

            for r2_mode, attr, kind, title in (
                (args.rpartial, "r2_partial", "partialR2", "partial"),
                (args.r2semipartial, "r2_semipartial", "semipartialR2", "semi-partial"),
            ):
                r2_map = getattr(ols_results, attr, None)
                if not r2_mode or r2_map is None:
                    continue
                r2_path = output_file(args.Obuck or "OLS", out_ext).with_suffix(kind)
                print(f"  • Writing OLS {title} R² per condition: {r2_path}")
                write_partial_r2_with_labels(
                    r2_map,
                    r2_path,
                    condition_labels=stim_labels,
                    volume_shape=_resolve_shape(ols_results, None),
                    voxel_mask=_get_voxel_mask(ols_results),
                    affine=getattr(ols_results, "affine", None),
                    header=getattr(ols_results, "nifti_header", None),
                    n_timepoints=callback_design_info.get("n_timepoints"),
                    n_regressors=callback_design_info.get("n_regressors"),
                    apply_afni_metadata=True,
                    mode=r2_mode,  # "full" or "task"
                )
                suffix = f"_{kind}_task" if r2_mode == "task" else f"_{kind}"
                print(f"     Sub-bricks ({title} R² with AFNI stat params):")
                for idx, label in enumerate(stim_labels):
                    print(f"       [{idx}] {label}{suffix}")

            print()

        _ols_write_callback = write_ols_results

    # Set environment variable for partial R² mode (so analysis.py callback can access it)
    if args.rpartial:
        import os

        os.environ["FASTFUNCSIM_R2_PARTIAL_MODE"] = args.rpartial

    # Set environment variable for semi-partial R² mode (so analysis.py callback can access it)
    if args.r2semipartial:
        import os

        os.environ["FASTFUNCSIM_R2_SEMIPARTIAL_MODE"] = args.r2semipartial

    # ==========================================================================
    # Preprocessing: Blur and/or Scale if requested
    # ==========================================================================
    # Whole-dataset diagnostics need the manual load path (data resident in RAM).
    # -clustsim rides the -save_acf path: it needs the same per-run residual ACF,
    # so it turns on residual computation and the FWHMx estimate without
    # requiring the user to ask for the tables it happens to be built on.
    want_acf = bool(args.save_acf or args.clustsim)
    want_diag = bool(args.save_grandmean or args.save_tsnr or want_acf or args.save_mask)
    # The guard has to see RAW data, before the blur smears nonzero samples into
    # the dead voxels and destroys the exact-zero signature. Detection therefore
    # runs inside the per-run load callback below, which forces the resident-load
    # path (the same one -save_* diagnostics use). -no_guard restores the old
    # behaviour, including the -cache fast path.
    guard_enabled = not args.no_guard
    preprocessing_applied = (
        args.do_blur is not None
        or args.blur_to_fwhm is not None
        or args.blur_to_tsnr is not None
        or args.do_scale
        or want_diag
        or guard_enabled
        or bool(args.atlas)
    )
    roi_set = None
    roi_geometry = None
    xval_layers: list = []
    # Set by the guard block below, then handed to analyze_from_design_matrix so
    # -handle_missing can partition the salvageable voxels into families.
    guard_validity = None
    guard_volume_shape = None
    guard_keep = None
    guard_affine = None
    guard_header = None
    preproc_cached_metadata = None
    diag = None

    if preprocessing_applied:
        print()
        print("📦 Preprocessing data...")

        # Get header info from first file. NIfTI from the header alone: decoding
        # the first run here was a full extra decompression of the series.
        if str(input_files[0]).split("[")[0].lower().endswith((".nii", ".nii.gz", ".nii.zst")):
            nifti_header = read_nifti_header(input_files[0], extensions=True).copy()
            affine = nifti_header.get_best_affine()
            volume_shape = tuple(int(d) for d in nifti_header.get_data_shape()[:3])
        else:
            first_img = load_nifti(input_files[0])
            affine = first_img.affine
            nifti_header = first_img.header.copy()
            # nibabel ships without type stubs, so ty infers an overly broad
            # (possibly-None) shape from its untyped source; a loaded image
            # always has a concrete shape.
            assert first_img.shape is not None
            volume_shape = first_img.shape[:3]
        # Voxel sizes from pixdim (get_zooms), which is orientation-independent.
        # The affine diagonal is wrong for permuted/oblique grids (e.g. an RSP/LIA
        # FreeSurfer master): the size sits off-diagonal, so np.diag reads 0 mm and
        # divide-by-zeros the blur. Fall back to the affine column norms (never the
        # diagonal) if pixdim is unset.
        voxel_sizes = tuple(float(z) for z in nifti_header.get_zooms()[:3])
        if any(v == 0 for v in voxel_sizes):
            voxel_sizes = tuple(np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))

        # Preserve geometry/header metadata so ndarray-based analysis keeps
        # the same spatial orientation and voxel sizes as the original input.
        preproc_cached_metadata = {
            "affine": affine,
            "volume_shape": volume_shape,
            "nifti_header": nifti_header,
        }

        # Get run structure for preprocessing.
        # The -onsets path sets run_starts earlier (line ~1152). The -matrix
        # path skips that block, so we have to read RunStart out of the xmat
        # here. The reader stores it under the key "run_starts" — the older
        # "run_trs" lookup never worked and left run_starts unbound.
        if args.matrix is not None and not args.onsets:
            design_info_pre = read_afni_design_matrix(args.matrix)
            run_starts_from_xmat = design_info_pre.get("run_starts")
            if run_starts_from_xmat:
                run_starts = [int(rs) for rs in run_starts_from_xmat]
            else:
                # No RunStart header → single concatenated block.
                run_starts = [0]

        # Load each run straight into a single preallocated buffer. The old
        # path appended every run to a list and then np.concatenate'd it, which
        # keeps the full list AND the new concatenated array alive at once
        # (~2x peak). At 100-run / 160 GB scale that doubling OOM-kills the
        # host right after load (the concatenate memcpy is also what pins a
        # few cores). The design's n_timepoints is the authoritative total
        # length the analysis uses downstream, so allocate to it up front and
        # fill run-by-run — peak stays ~one extra run instead of a full copy.
        n_voxels = int(np.prod(volume_shape))
        total_tps = int(design_info["n_timepoints"])

        surface_smoother = None
        if args.do_blur is not None and surface_input:
            surface_smoother = _surface_smoother(args, input_files[0], nifti_header, n_voxels)
            print(
                f"  Applying surface heat smoothing (FWHM = {args.do_blur} mm along the "
                f"cortex, {int(surface_smoother.mask.sum()):,} vertices)..."
            )
        elif args.do_blur is not None:
            print(f"  Applying Gaussian blur (FWHM = {args.do_blur} mm)...")

        def _blur_run(run_data, run_idx):
            if surface_smoother is not None:
                return torch.from_numpy(surface_smoother(run_data.numpy()).astype(np.float32))
            # The loader hands us (n_voxels, n_tps) in C order, so the view back
            # to (x, y, z, t) is free. volume_shape is set once, above, before
            # this closure is ever invoked.
            assert volume_shape is not None
            n_tps = run_data.shape[1]
            blurred = gaussian_blur_3d(
                run_data.numpy().reshape(*volume_shape, n_tps),
                fwhm_mm=args.do_blur,
                voxel_sizes=voxel_sizes,
                device=device,
                verbose=(run_idx == 0),  # Only print details for first run
                kernel=args.blur_kernel,
            )
            return torch.from_numpy(blurred.reshape(n_voxels, n_tps))

        # Load only the -mask voxels when no step before the fit needs any other:
        # the guard and the scaling work voxel by voxel. On a slab resampled into
        # anatomical space the mask can be 3% of the grid, and guarding and
        # scaling the other 97% was nearly all of the run time and memory.
        # Spatial steps (blur, blur-to, ROI collapse) and the whole-volume
        # diagnostics still load everything.
        prefilter = None
        if (
            args.mask
            and args.do_blur is None
            and args.blur_to_fwhm is None
            and args.blur_to_tsnr is None
            and not args.atlas
            and not want_diag
            and not surface_input
        ):
            prefilter = (load_nifti(args.mask).get_fdata() > 0).reshape(-1)
            if prefilter.size != n_voxels:
                print(f"\n❌ ERROR: -mask has {prefilter.size:,} voxels, the data {n_voxels:,}")
                sys.exit(1)
            print(f"  Loading the {int(prefilter.sum()):,} -mask voxels only "
                  f"({100 * prefilter.mean():.1f}% of the grid)")  # fmt: skip
        n_rows = n_voxels if prefilter is None else int(prefilter.sum())

        guard_acc = None
        const_acc = None  # -no_guard still drops voxels constant in every run
        from fastfuncstuff.glm.missing import RunValidityAccumulator

        if guard_enabled:
            guard_acc = RunValidityAccumulator(n_rows, len(run_starts))
        else:
            const_acc = RunValidityAccumulator(n_rows, len(run_starts))

        def _per_run(run_data, run_idx):
            # Guard first: it must read the run RAW. Blurring here would smear
            # live signal into the dead voxels and erase the exact-zero
            # signature that a mid-run dropout is detected by.
            if guard_acc is not None:
                guard_acc.observe_run(run_data, run_idx)
            if const_acc is not None:
                const_acc.observe_run(run_data, run_idx)
            # -blur_to_fwhm blurs after the load instead: its kernel is chosen on
            # the residuals of the whole, still unblurred, dataset.
            if args.do_blur is not None or surface_smoother is not None:
                return _blur_run(run_data, run_idx)
            return run_data

        # Shared loader: threaded decode, the fast volume-major -> voxel-major
        # reorder, and the same preallocate-and-fill / length-check behaviour
        # this branch used to hand-roll. keep_on_cpu because the diagnostics and
        # scaling below work on the whole resident dataset.
        data_tensor, _loaded_run_starts = load_and_concatenate_runs(
            input_files,
            keep_on_cpu=True,
            total_timepoints=total_tps,
            drop_first=trim.drop_first,
            drop_last=trim.drop_last,
            per_run_fn=_per_run
            if (
                guard_acc is not None
                or const_acc is not None
                or (args.do_blur is not None or surface_smoother is not None)
            )
            else None,
            mask_flat=prefilter,
            mask_before_fn=prefilter is not None,
        )
        fmri_data_preprocessed = data_tensor.numpy()
        del data_tensor

        # ── Missing-data guard ───────────────────────────────────────────────
        # Intersect the analysis mask down to voxels that carry usable data in
        # EVERY run. Anything else silently corrupts its own beta: the dead rows
        # pull it toward zero while contributing no residual, so sigma2 deflates
        # by the same factor and the t-stat barely moves.
        if guard_acc is not None:
            print("\n🛡️  Missing-data guard (raw data, pre-blur/scale)")
            user_mask_flat = None
            if args.mask:
                user_mask_flat = torch.from_numpy(
                    (load_nifti(args.mask).get_fdata() > 0).reshape(-1)
                )
            if prefilter is not None:  # every loaded row is in the mask
                guard_validity = guard_acc.finalize(mask=None, verbose=True)
                user_mask_flat = torch.from_numpy(prefilter)
                guard_validity = guard_validity.expand(user_mask_flat)
            else:
                guard_validity = guard_acc.finalize(mask=user_mask_flat, verbose=True)
            guard_volume_shape = tuple(volume_shape)

            full = guard_validity.all_runs_valid
            partial = guard_validity.any_run_valid & ~full
            # -handle_missing fits the partial voxels too (against a censored
            # design), so they have to be inside the mask the analysis sees.
            keep = (full | partial) if args.handle_missing else full
            if user_mask_flat is not None:
                keep = keep & user_mask_flat
                partial = partial & user_mask_flat
            was_in = user_mask_flat if user_mask_flat is not None else torch.ones_like(keep)
            n_dropped = int((was_in & ~keep).sum())

            if not bool(keep.any()):
                print(
                    "\n❌ ERROR: the missing-data guard excluded every voxel. Check the "
                    "input for a run that is constant or zero everywhere, or rerun "
                    "with -no_guard if that is expected."
                )
                sys.exit(1)

            if args.handle_missing:
                print(
                    f"  → keeping {int(partial.sum()):,} partially-valid voxel(s) for "
                    "censored refitting (-handle_missing)"
                )
                if n_dropped:
                    print(f"  → dropped {n_dropped:,} voxel(s) with no valid run at all")
            elif n_dropped:
                print(f"  → dropped {n_dropped:,} voxel(s) from the analysis mask")
                if int(partial.sum()):
                    print(
                        f"  ℹ️  {int(partial.sum()):,} of those have data in SOME runs — "
                        "-handle_missing can refit them against a censored design "
                        "instead of discarding them."
                    )
            else:
                print("  → no voxels dropped; all in-mask voxels are valid in every run")

            # The guard mask is what the analysis actually runs on, so it has to
            # reach analyze_from_design_matrix as a file like any other -mask.
            guard_mask_vol = keep.reshape(*volume_shape).numpy().astype(np.float32)
            guard_tmpdir = tempfile.mkdtemp(prefix="ffs_reml_guard_")
            guard_mask_path = str(Path(guard_tmpdir) / "guard_mask.nii.gz")
            save_nifti(guard_mask_vol, guard_mask_path, affine=affine)
            args.mask = guard_mask_path
            guard_keep = keep
            guard_affine = affine
            guard_header = nifti_header

        # A voxel constant in every run has no signal left after each run's
        # baseline: its residual is zero and any statistic is rounding noise
        # (ds001555: voxels saturated at 4095 gave t = -4.4). Unusable whatever
        # -no_guard says, so it leaves the mask and its outputs are 0.
        if const_acc is not None:
            dead = const_acc.constant.all(dim=1)
            if prefilter is not None:
                full = torch.zeros(n_voxels, dtype=torch.bool)
                full[torch.from_numpy(prefilter)] = dead
                dead = full
            in_mask = (
                torch.from_numpy((load_nifti(args.mask).get_fdata() > 0).reshape(-1))
                if args.mask
                else torch.ones(n_voxels, dtype=torch.bool)
            )
            n_dead = int((dead & in_mask).sum())
            if n_dead:
                print(
                    f"  ⚠️  {n_dead:,} in-mask voxel(s) are constant in every run "
                    "(e.g. saturated); they carry no signal and are written as 0"
                )
                keep_vol = (in_mask & ~dead).reshape(*volume_shape).numpy().astype(np.float32)
                const_tmpdir = tempfile.mkdtemp(prefix="ffs_reml_const_")
                const_mask_path = str(Path(const_tmpdir) / "nonconstant_mask.nii.gz")
                save_nifti(keep_vol, const_mask_path, affine=affine)
                args.mask = const_mask_path

        if args.blur_to_fwhm is not None or args.blur_to_tsnr is not None:
            print("  Blur TO a target: master = OLS residuals of the unblurred data")
            master = _blur_to_master(args, fmri_data_preprocessed, design_info, run_starts, trim)
            mean = (
                fmri_data_preprocessed.mean(axis=1, dtype=np.float64)
                if args.blur_to_tsnr is not None
                else None
            )
            keep_np = None if guard_keep is None else guard_keep.numpy()
            if surface_input:
                blur_to = _surface_blur_to(
                    args, input_files[0], nifti_header, n_voxels, master, keep_np, device, mean
                )
            else:
                blur_to = _volume_blur_to(
                    args, master, volume_shape, voxel_sizes, keep_np, device, affine, mean
                )
            del master
            if blur_to is not None:
                bounds = [int(r) for r in run_starts] + [fmri_data_preprocessed.shape[1]]
                for r0, r1 in zip(bounds[:-1], bounds[1:], strict=True):
                    seg = fmri_data_preprocessed[:, r0:r1]
                    fmri_data_preprocessed[:, r0:r1] = blur_to(seg)

        # Diagnostics hook 1: grand mean, computed on the un-scaled data.
        if want_diag:
            from fastfuncstuff.glm.reml_diagnostics import DatasetDiagnostics

            diag = DatasetDiagnostics(
                volume_shape=tuple(volume_shape),
                run_starts=[int(rs) for rs in run_starts],
                voxdims=tuple(float(v) for v in voxel_sizes),
                device=device,
            )
            diag.observe_raw(torch.from_numpy(fmri_data_preprocessed))

        # Apply scaling if requested (on concatenated 2D data)
        if args.do_scale:
            print("  Applying scaling (mean=100 per run)...")
            # Convert to torch for scale_to_percent_signal
            data_tensor = torch.from_numpy(fmri_data_preprocessed)
            # reml only consumes the violation counts in scale_info, so skip the
            # full (n_voxels, n_timepoints) mask -- it would add tens of GB on a
            # whole-dataset run.
            data_tensor, _violations_mask, scale_info = scale_to_percent_signal(
                data=data_tensor,
                run_starts=run_starts,
                max_scale=200.0,
                verbose=True,
                track_violations=False,
            )
            fmri_data_preprocessed = data_tensor.numpy()

            if scale_info["n_violations"] > 0:
                # Scaling runs on the whole volume, before masking, so the
                # headline violation count is dominated by out-of-brain air:
                # near-zero run means give enormous scale factors. Re-report
                # against the analysis mask, where the number actually means
                # something.
                if guard_keep is not None:
                    _vi = scale_info["violation_voxel_indices"]
                    _rows_keep = guard_keep if prefilter is None else guard_keep[prefilter]
                    _in_mask = int(_rows_keep[_vi].sum())
                    _n_mask = int(guard_keep.sum())
                    print(
                        f"  ⚠️  {_in_mask:,} of {_n_mask:,} in-mask voxels "
                        f"({100.0 * _in_mask / max(_n_mask, 1):.1f}%) hit the ceiling "
                        f"at least once — the whole-volume figure above counts "
                        "out-of-brain air, where a near-zero run mean makes the "
                        "scale factor explode."
                    )
                else:
                    print(f"  ⚠️  {scale_info['n_violations']:,} ceiling violations")

            # Diagnostics hook 2: raw tSNR on the scaled data.
            if diag is not None:
                diag.observe_scaled(torch.from_numpy(fmri_data_preprocessed))
        elif want_diag and args.save_tsnr and diag is not None:
            # tSNR = mean/std is invariant to per-voxel scaling (the mean just
            # isn't ~100), so unscaled data gives the same tSNR -- don't block it
            # on -do_scale.
            diag.observe_scaled(torch.from_numpy(fmri_data_preprocessed))

        # Reshape back to 4D for analyze_from_design_matrix
        total_tps = fmri_data_preprocessed.shape[1]
        if prefilter is not None:
            # Downstream indexes the full grid; outside the mask is never read.
            full = np.zeros((n_voxels, total_tps), dtype=fmri_data_preprocessed.dtype)
            full[prefilter] = fmri_data_preprocessed
            fmri_data_preprocessed = full
            del full
        if args.atlas:
            roi_geometry = dict(preproc_cached_metadata)
            roi_set, fmri_data_preprocessed = _collapse_preprocessed_to_rois(
                args, fmri_data_preprocessed, volume_shape, roi_geometry, input_files[0], device
            )
            if locals().get("hrf_indices_obj") is not None:
                hrf_indices_obj = _roi_hrf_indices(roi_set, hrf_indices_obj)
            # The fit sees a (n_rois, 1, 1) grid with no mask: x is the ROI index.
            volume_shape = fmri_data_preprocessed.shape[:3]
            preproc_cached_metadata = {"affine": np.eye(4), "volume_shape": volume_shape}
            args.mask = None
            guard_validity = None
        else:
            fmri_data_preprocessed = fmri_data_preprocessed.reshape(*volume_shape, total_tps)

        print(f"  ✓ Preprocessing complete: {volume_shape} × {total_tps} timepoints")
        print()

    print("🚀 Starting GLM analysis...")
    print()

    # Handle HDF5 caching for fast data loading
    fmri_data_to_use = None
    cache_metadata = None

    # If preprocessing was applied, use that data
    if preprocessing_applied:
        fmri_data_to_use = fmri_data_preprocessed
        cache_metadata = preproc_cached_metadata

    if args.cache and not preprocessing_applied:
        from fastfuncstuff.data_cache import check_cache_valid, load_cache

        cache_valid = check_cache_valid(args.cache, input_files)

        if cache_valid:
            # Load from cache
            cached_data, cache_metadata = load_cache(args.cache, input_files, validate=True)

            # Reshape to 4D if volume_shape available (needed for test mode and output writing)
            if "volume_shape" in cache_metadata:
                vol_shape = cache_metadata["volume_shape"]
                n_timepoints = cached_data.shape[1]
                # Reshape from (n_voxels, n_timepoints) to (x, y, z, n_timepoints)
                cached_data = cached_data.reshape(*vol_shape, n_timepoints)

            fmri_data_to_use = cached_data  # Pass numpy array instead of file list
        else:
            # Will create cache after loading data
            print(f"📝 Cache not found or invalid - will create: {args.cache}")

    # ========== SINGLE-TRIAL BETA-SPACE CV PATH ==========
    if args.beta_cv:
        from fastfuncstuff.glm.outputs import save_single_trial_results
        from fastfuncstuff.glm.ridge import create_single_trial_design
        from fastfuncstuff.glm.xval import compute_xval_r2_single_trials, generate_cv_splits

        print()
        print("=" * 70)
        print("Using beta-space cross-validation with ARMA(1,1) prewhitening")
        print("=" * 70)
        print()

        # Validate that we're in onset-based mode
        if not (args.onsets or args.events):
            print("ERROR: -beta_cv requires -onsets or -events (not -matrix)")
            sys.exit(1)

        # 1. Build single-trial design
        print("Building single-trial design...")
        st_design, trial_labels, trial_cond_ids, trial_run_ids, cond_design = (
            create_single_trial_design(
                onsets_by_condition=all_onsets,
                # canonical-hrf: this design carries no library, so the boxcar
                # is not already inside the response and the PHYSICAL duration
                # is the right one.  -beta_cv with -hrfopt_prefix is refused in
                # preflight, so no library can be in play here.
                durations=durations,
                run_starts=run_starts,
                tr=args.tr,
                n_timepoints=n_timepoints,
                microtime_dt=args.microtime_dt,
                condition_labels=condition_labels,
                device=device,
                microtime_onset=microtime_onset_bin,
            )
        )
        print(f"  Single-trial design: {st_design.shape}")
        n_trials = st_design.shape[1]

        # Stim vectors ride along in the task block so the background is
        # modelled rather than left in the residual, but they are not trials:
        # the beta-space CV and the saved outputs only ever see the first
        # n_trials columns.
        st_vec_blocks = collect_stim_vec_blocks(
            args, run_starts, n_timepoints, trim=trim, verbose=True
        )
        st_vec_labels: list[str] = []
        if st_vec_blocks:
            st_hrf_bases, _st_hrf_note = resolve_stim_vec_hrf(
                hrf_model_name,
                is_fir_model=is_fir_model,
                n_basis=n_basis,
                microtime_dt=args.microtime_dt,
                device=device,
            )
            st_vec_design, st_vec_labels, _ = build_stim_vec_design(
                st_vec_blocks,
                n_timepoints=n_timepoints,
                tr=args.tr,
                microtime_dt=args.microtime_dt,
                hrf_bases=st_hrf_bases,
                run_starts=run_starts,
                device=device,
                microtime_onset=microtime_onset_bin,
            )
            st_design = torch.cat([st_design, st_vec_design], dim=1)
            print(f"  + {len(st_vec_labels)} stim vector column(s)")

        # 2. Build wide design: [single_trial | nuisance]
        # Note: design_info was already created with condition-level design
        # We need to rebuild it with single-trial design
        print("Building nuisance regressors for single-trial design...")
        nuisance_blocks_st = collect_nuisance_blocks(
            args,
            run_starts,
            n_timepoints,
            verbose=False,
        )
        nuisance_design_st = build_nuisance_block_diag(
            run_starts=run_starts,
            n_timepoints=n_timepoints,
            polort=polort,
            device=device,
            blocks=nuisance_blocks_st,
            verbose=True,
        )

        full_design_st = torch.cat([st_design, nuisance_design_st], dim=1)
        n_task_st = st_design.shape[1]
        task_indices_st = list(range(n_task_st))
        nuisance_indices_st = list(range(n_task_st, full_design_st.shape[1]))

        print(f"  Full design (wide): {full_design_st.shape}")
        print(f"    Task columns (single-trial): {n_trials}")
        print(f"    Nuisance columns: {len(nuisance_indices_st)}")

        # 3. Run ARMA(1,1) analysis on wide design
        print()
        print("Running ARMA(1,1) analysis on single-trial design...")

        # Build nuisance labels: per-run poly + per-block column names.
        nuisance_labels_st: list[str] = []
        nuisance_labels_st.extend(polort_column_labels(polort, n_runs, style="short"))
        for block in nuisance_blocks_st:
            nuisance_labels_st.extend(block.get_column_names())
        # Pad if rounding/widening mismatch (shouldn't happen, but be safe).
        while len(nuisance_labels_st) < len(nuisance_indices_st):
            nuisance_labels_st.append(f"nuisance_{len(nuisance_labels_st)}")
        nuisance_labels_st = nuisance_labels_st[: len(nuisance_indices_st)]

        # Create a temporary design_info for single-trial mode (schema matches
        # read_afni_design_matrix()'s return dict, since analyze_from_design_matrix
        # only accepts a design_info dict, not raw matrix/indices kwargs).
        design_info_st = {
            "matrix": full_design_st.cpu().numpy(),
            "column_labels": trial_labels + st_vec_labels + nuisance_labels_st,
            "stim_bots": task_indices_st,
            "stim_tops": task_indices_st,
            "run_starts": run_starts,
            "n_timepoints": full_design_st.shape[0],
            "n_regressors": full_design_st.shape[1],
            "tr": args.tr,
        }

        # The resident, preprocessed data when there is one (blur, scaling, the
        # guard's mask -- or the ROI means), else the files.
        results_st, _ = analyze_from_design_matrix(
            fmri_data=fmri_data_to_use if fmri_data_to_use is not None else input_files,
            design_info=design_info_st,
            method="arma11",
            arma_a_grid=a_grid,
            arma_b_grid=b_grid,
            device=device,
            mask_file=args.mask,
            cached_metadata=cache_metadata,
            voxel_chunk_size=args.batch_size,
            use_double=args.use_double,
        )

        # 4. Extract single-trial betas
        assert results_st.betas is not None
        # Drop the stim-vector columns: everything downstream is indexed by
        # trial (trial_cond_ids / trial_run_ids / trial_labels).
        st_betas = results_st.betas[:, :n_trials]  # (n_voxels, n_trials)
        print(f"  Single-trial betas: {st_betas.shape}")

        # 5. Beta-space CV
        print()
        print("Computing beta-space cross-validated R²...")
        cv_splits = generate_cv_splits(n_runs, strategy=1)  # LORO
        xval = compute_xval_r2_single_trials(
            st_betas,
            trial_cond_ids,
            trial_run_ids,
            cv_splits,
            metric="cod",
            device=device,
            verbose=True,
        )

        # 6. Save outputs
        print()
        print("Saving single-trial outputs...")

        # Get spatial metadata
        volume_shape = results_st.original_shape
        affine = results_st.affine
        voxel_mask = getattr(results_st, "voxel_mask", None)
        nifti_header = getattr(results_st, "nifti_header", None)
        st_r2 = xval["r2"]
        assert isinstance(st_r2, torch.Tensor)
        r2_median = float(st_r2.median())

        output_files = {}
        if roi_set is not None:
            output_files = _write_roi_beta_cv(
                args, roi_set, results_st, st_betas, st_r2, trial_labels,
                trial_cond_ids, trial_run_ids, condition_labels,
            )  # fmt: skip
            st_betas = _roi_rows(st_betas, voxel_mask, roi_set.n_rois)
            st_r2 = _roi_rows(st_r2, voxel_mask, roi_set.n_rois)
            if args.roi_maps:
                assert roi_geometry is not None
                st_betas = torch.from_numpy(roi_set.paint(st_betas))
                st_r2 = torch.from_numpy(roi_set.paint(st_r2))
                volume_shape = roi_geometry["volume_shape"]
                affine = roi_geometry["affine"]
                nifti_header = roi_geometry.get("nifti_header")
                voxel_mask = torch.from_numpy(roi_set.rows.reshape(-1))

        if roi_set is None or args.roi_maps:
            output_files |= save_single_trial_results(
                betas=st_betas,
                xval_r2=st_r2,
                trial_labels=trial_labels,
                trial_condition_ids=trial_cond_ids,
                trial_run_ids=trial_run_ids,
                condition_labels=condition_labels,
                output_prefix=_resolve_xval_prefix(args),
                volume_shape=volume_shape,
                affine=affine,
                voxel_mask=voxel_mask,
                nifti_header=nifti_header,
                nii_ext=out_ext,
            )

        print()
        print("=" * 70)
        print("✅ ffs_reml (single-trial mode) Complete!")
        print("=" * 70)
        print(f"  Median beta-space R²: {r2_median:.4f}")
        print(f"  {xval['n_test_trials_total']} test trials across {xval['n_splits']} folds")
        print()
        for key, path in output_files.items():
            print(f"  {key}: {path}")
        print("=" * 70)

        # Early exit - don't run standard pipeline
        return

    # Refuse, before the fit, outputs the fit cannot produce. A design with
    # stimulus columns (StimBots/StimTops, every -events/-onsets design) keeps
    # only the task betas and t-stats, so there is nothing to put in a nuisance
    # bucket; and a per-voxel HRF has no single design to rebuild the -save_*
    # series against.
    _has_stim = bool(design_info.get("stim_indices") or design_info.get("stim_bots"))
    _nuis_flags = [f for f in ("Rnuisance", "Onuisance") if getattr(args, f, None)]
    if _has_stim and _nuis_flags:
        sys.exit(
            f"ERROR: -{' / -'.join(_nuis_flags)} needs a fit of the full design, and this "
            "design marks stimulus columns, so only their betas are kept. Use "
            "-save_nuisance for the nuisance time series, or a -matrix without "
            "StimBots/StimTops for nuisance betas."
        )
    _save_flags = [f for f in ("save_clean", "save_nuisance", "save_taskfit") if getattr(args, f)]
    if _save_flags and locals().get("full_designs_by_hrf") is not None:
        sys.exit(
            f"ERROR: -{' / -'.join(_save_flags)} cannot be rebuilt under a per-voxel HRF: "
            "each voxel has its own design. Use -Rerrts / -Rfitts instead."
        )

    # Run analysis
    try:
        # Determine analysis method from requested outputs
        analysis_method = "arma11" if want_reml else "ols"
        if analysis_method == "ols":
            print("ℹ️  No -R* outputs requested: running OLS only (skipping ARMA grid search)")

            # ARMA-specific options are ignored in OLS-only mode
            if any(
                [
                    a_grid_str or args.a_grid,
                    b_grid_str or args.b_grid,
                    args.grid_batching,
                    args.no_grid_batching,
                    args.load_Rvar,
                    args.Rvar,
                ]
            ):
                print("   Note: ARMA-specific options are ignored in OLS-only mode")

        # Determine grid batching strategy
        use_grid_batching = None  # Auto-detect by default
        if analysis_method == "arma11" and args.grid_batching:
            use_grid_batching = True
        elif analysis_method == "arma11" and args.no_grid_batching:
            use_grid_batching = False

        # Use cached data if available, otherwise load from files
        if fmri_data_to_use is None:
            fmri_data_to_use = input_files if len(input_files) > 1 else input_files[0]

        # Load precomputed ARMA params only if explicitly requested via -load_Rvar
        precomputed_arma = None
        if analysis_method == "arma11" and args.load_Rvar:
            # Try with automatic extension detection
            rvar_base = Path(args.load_Rvar)
            rvar_path = None
            for candidate in [
                rvar_base,
                Path(str(rvar_base) + ".nii.gz"),
                Path(str(rvar_base) + ".nii"),
                Path(str(rvar_base) + ".func.gii"),
            ]:
                if candidate.exists():
                    rvar_path = candidate
                    break

            if rvar_path is None:
                print(f"\n❌ ERROR: -load_Rvar file not found: {args.load_Rvar}")
                sys.exit(1)

            print(f"\n📂 Loading precomputed ARMA parameters from: {rvar_path}")
            print("   (Skipping grid search - saves ~80% compute time)")

            try:
                from fastfuncstuff.cli_utils import spinner

                with spinner(f"Loading {Path(rvar_path).name}"):
                    rvar_img = load_nifti(rvar_path)
                    rvar_data = rvar_img.get_fdata()  # (x, y, z[, 1], n_params)

                # AFNI bucket files sometimes store sub-briks in the 5th dimension
                # with a singleton 4th dimension (e.g. shape (x, y, z, 1, n)).
                # Squeeze out all size-1 dimensions that sit before the last axis.
                while rvar_data.ndim > 4 and rvar_data.shape[-2] == 1:
                    rvar_data = rvar_data[..., 0, :]  # drop singleton dim

                if rvar_data.ndim != 4:
                    raise ValueError(
                        f"Expected 4D Rvar file, got {rvar_data.ndim}D "
                        f"(shape {rvar_img.shape}). "
                        "Cannot reduce to (x, y, z, n_params)."
                    )
                if rvar_data.shape[3] < 2:
                    raise ValueError(
                        f"Rvar file must have at least 2 sub-briks (a, b), found {rvar_data.shape[3]}"
                    )

                precomputed_arma = rvar_data[..., :2]  # (x, y, z, 2) — only a and b needed
                n_voxels_total = np.prod(precomputed_arma.shape[:3])
                a_range = (precomputed_arma[..., 0].min(), precomputed_arma[..., 0].max())
                b_range = (precomputed_arma[..., 1].min(), precomputed_arma[..., 1].max())
                print(f"   ✓ Loaded ARMA params: {n_voxels_total:,} voxels × 2 params (a, b)")
                print(f"   • a range: [{a_range[0]:.3f}, {a_range[1]:.3f}]")
                print(f"   • b range: [{b_range[0]:.3f}, {b_range[1]:.3f}]")

            except Exception as e:
                print(f"   ⚠️  Failed to load Rvar file: {e}")
                print("   Proceeding with grid search instead")
                precomputed_arma = None

        # Warn if the Rvar output file already exists (user may want -load_Rvar instead)
        if analysis_method == "arma11" and args.Rvar and not args.load_Rvar:
            rvar_out_base = Path(args.Rvar)
            for candidate in [
                rvar_out_base,
                Path(str(rvar_out_base) + ".nii.gz"),
                Path(str(rvar_out_base) + ".nii"),
                Path(str(rvar_out_base) + ".func.gii"),
            ]:
                if candidate.exists():
                    print(f"\n⚠️  Note: {candidate} already exists and will be overwritten.")
                    print(
                        "   To reuse precomputed ARMA params instead, pass: -load_Rvar {candidate}"
                    )
                    break

        _per_hrf = locals().get("full_designs_by_hrf") is not None

        results, design_info = analyze_from_design_matrix(
            fmri_data=fmri_data_to_use,
            design_matrix_file=args.matrix,
            design_info=design_info
            if (args.onsets or args.events or args.noise_comps or conjunction_requests)
            else None,
            method=analysis_method,
            arma_a_grid=a_grid,
            arma_b_grid=b_grid,
            precomputed_arma_params=precomputed_arma,
            want_ols=(want_ols and analysis_method == "arma11"),
            want_ols_residuals=bool(args.Oerrts),
            want_ols_predicted=bool(args.Ofitts),
            ols_output_path=ols_output_path,
            # The CLI's writer, so -Obeta/-Oerrts/-Ofitts/single trials come out of
            # a REML run the same as an OLS-only one (analysis's own writer only
            # knows the bucket).
            ols_writer=_ols_write_callback if analysis_method == "arma11" else None,
            device=device,
            mask_file=args.mask,
            cache_file=args.cache if (args.cache and cache_metadata is None) else None,
            cached_metadata=cache_metadata,  # Pass cached header/affine/volume_shape
            test_n_voxels=args.test,
            voxel_chunk_size=args.batch_size,
            use_double=args.use_double,
            debug_memory=args.debug_memory,
            force_exhaustive_search=args.exhaustive,
            use_grid_batching=use_grid_batching,
            want_r2_partial=bool(args.rpartial),  # True if flag is set (any mode)
            r2_partial_mode=args.rpartial if args.rpartial else "full",  # "full" or "task"
            want_r2_semipartial=bool(args.r2semipartial),  # True if flag is set (any mode)
            r2_semipartial_mode=args.r2semipartial
            if args.r2semipartial
            else "full",  # "full" or "task"
            legacy_contrasts=args.legacy_contrasts,
            save_profile_likelihoods=bool(getattr(args, "Rlklhd", None)) and not _per_hrf,
            designs_by_hrf=locals().get("full_designs_by_hrf"),
            hrf_indices=locals().get("hrf_indices_obj"),
            dsort_files=args.dsort,
            want_dsort_nods=args.dsort_nods,
            slibase_files=args.slibase,
            slibase_files_sm=args.slibase_sm,
            censor_file=args.censor,
            censor_trim=trim,
            want_nuisance_summary=bool(args.nuisance_summary),
            nuisance_groups=[tuple(g) for g in args.nuisance_group or []],
            want_stim_fstats=bool(args.fout),
            want_residuals=bool(args.Rerrts)
            or bool(args.save_clean)
            or (analysis_method == "ols" and bool(args.Oerrts))
            or (want_diag and bool(args.save_tsnr or want_acf)),
            # The -save_* family needs the full fitted signal to recover the
            # nuisance betas a StimBots/StimTops fit does not keep.
            want_predicted=bool(args.Rfitts)
            or bool(args.save_clean or args.save_nuisance or args.save_taskfit)
            or (analysis_method == "ols" and bool(args.Ofitts)),
            want_ljung_box=bool(args.Rvar),
            run_validity=guard_validity,
            handle_missing=args.handle_missing,
            missing_min_family=args.guard_min_family,
            missing_max_families=args.guard_max_families,
            missing_min_task_mass=args.guard_min_task_mass,
            missing_min_task_runs=args.guard_min_task_runs,
        )

        # ── Cross-validated R2 on the condition design, and its ceiling ──────
        # Runs after the fit because it reuses that fit's ARMA parameters; only
        # the betas are refitted per fold. See glm/reml_xval.py for why that
        # trade is the right one.
        if args.xval_r2:
            xval_layers = _run_condition_xval(
                args,
                results,
                design_info,
                fmri_data_to_use,
                device,
                geometry=preproc_cached_metadata or cache_metadata or {},
                write=roi_set is None,
                designs_by_hrf=locals().get("full_designs_by_hrf"),
                hrf_indices=locals().get("hrf_indices_obj"),
            )

        # ── Missing-data bookkeeping ─────────────────────────────────────────
        # Written after the fit because -handle_missing only knows which
        # families actually earned a censored refit once build_families has
        # screened them (size, surviving runs, task-regressor survival).
        if guard_validity is not None and guard_volume_shape is not None:
            from fastfuncstuff.glm.missing import MissingFamily, run_inclusion_map

            # guard_validity/guard_volume_shape/guard_keep are always set together
            # in the guard block above.
            assert guard_keep is not None
            _fams = getattr(results, "missing_families", []) or []
            _dof_loss_masked = getattr(results, "missing_dof_loss", None)
            _demoted_masked = getattr(results, "missing_demoted", None)

            _vol_idx = guard_keep.nonzero(as_tuple=True)[0]
            _n_vol = int(guard_keep.numel())

            # A demoted family never got a valid fit, so its voxels must leave
            # the mask rather than ship the (wrong) uncensored numbers.
            _final_keep = guard_keep.clone()
            if _demoted_masked is not None and bool(_demoted_masked.any()):
                _final_keep[_vol_idx[_demoted_masked]] = False
                # Zero their rows too: they are inside results.voxel_mask, so
                # without this the bucket would ship the uncensored (wrong)
                # numbers the main fit produced for them.
                from fastfuncstuff.glm.arma import VOXEL_SCATTER_ATTRS

                for _attr in VOXEL_SCATTER_ATTRS:
                    _arr = getattr(results, _attr, None)
                    if _arr is not None and _arr.shape[0] == _demoted_masked.shape[0]:
                        _arr[_demoted_masked] = 0
                print(
                    f"  ⚠️  {int(_demoted_masked.sum()):,} voxel(s) whose family was "
                    "rejected are zeroed in the outputs (no valid fit exists for them)"
                )

            if args.save_runmask:
                # Families index the masked voxel axis; lift them to volume
                # indices so the map lines up with the stats bucket.
                _vol_fams = [
                    MissingFamily(
                        pattern=_f.pattern,
                        voxel_indices=_vol_idx[_f.voxel_indices],
                        good_list=_f.good_list,
                    )
                    for _f in _fams
                ]
                inc = run_inclusion_map(guard_validity, _vol_fams, _final_keep)
                runmask_path = output_file(args.save_runmask).as_file()
                save_nifti(
                    inc.reshape(*guard_volume_shape, guard_validity.n_runs).numpy(),
                    runmask_path,
                    affine=guard_affine,
                    header=guard_header,
                )
                print(f"  • run-inclusion mask: {runmask_path}")

            if args.save_dofloss:
                loss_vol = torch.zeros(_n_vol, dtype=torch.float32)
                if _dof_loss_masked is not None:
                    loss_vol[_vol_idx] = _dof_loss_masked
                loss_vol[~_final_keep] = 0.0
                dofloss_path = output_file(args.save_dofloss).as_file()
                save_nifti(
                    loss_vol.reshape(*guard_volume_shape).numpy(),
                    dofloss_path,
                    affine=guard_affine,
                    header=guard_header,
                )
                _nz = int((loss_vol > 0).sum())
                if _nz:
                    print(
                        f"  • dof-loss map: {dofloss_path} ({_nz:,} voxel(s) lost dof; "
                        f"max {float(loss_vol.max()):.0f}). Pass it to -adjust_dof — "
                        "the t-stats in the bucket carry the header's dof, not theirs."
                    )
                else:
                    print(f"  • dof-loss map: {dofloss_path} (all zero — nothing was censored)")

        # In OLS-only mode, write requested OLS outputs here (ARMA path writes via callback).
        if analysis_method == "ols" and want_ols and _ols_write_callback is not None:
            _ols_write_callback(
                results,
                getattr(results, "original_shape", None),
                getattr(results, "affine", None),
            )
    except Exception as e:
        print(f"\n❌ ERROR during analysis: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    print("✅ Analysis complete!")
    print()

    # ── Whole-dataset diagnostics (grand mean / tSNR / FWHMx) ───────────────
    # Bonus maps from data that was resident for the fit; never fatal to the
    # main analysis (wrapped so a diagnostics bug can't lose the GLM output).
    if diag is not None:
        try:
            _diag_meta = preproc_cached_metadata or {}
            _diag_affine = _diag_meta.get("affine")
            _diag_header = _diag_meta.get("nifti_header")
            print("🧪 Writing whole-dataset diagnostics...")

            # Residual-derived maps: label by the model that ran (OLS residuals
            # in OLS mode, REML/GLS residuals under -reml). residuals are
            # (n_fit_voxels, n_time); place them onto the full grid, then extract
            # at the diagnostics mask (the -mask, else an automask of the grand
            # mean) for resid tSNR + per-run FWHMx.
            _resid = getattr(results, "residuals", None)
            _label = "ols" if analysis_method == "ols" else "reml"
            _want_resid_obs = _resid is not None and (args.save_tsnr or want_acf)
            if _want_resid_obs or args.save_mask:
                from fastfuncstuff.glm.reml_diagnostics import resolve_mask

                _gm = torch.from_numpy(diag.maps["grandmean"])
                _user_mask = None
                if args.mask:
                    from fastfuncstuff.cli_utils import spinner

                    with spinner(f"Loading {Path(args.mask).name}"):
                        _user_mask = torch.from_numpy(
                            (load_nifti(args.mask).get_fdata() > 0).astype("float32")
                        )
                # Run the automask on the GPU (device=device); without it the
                # 3dAutomask dilation/fill ran on the CPU grand mean (millions of
                # voxels) — a big CPU spike right before the GPU ACF.
                _dmask = resolve_mask(_user_mask, _gm, device=device)
                # Keep it: -clustsim runs after the buckets are written (and
                # after -adjust_dof rewrites them) and needs this exact mask --
                # the simulation geometry has to be the one the ACF came from.
                diag._mask = _dmask

                # -save_mask: persist the diagnostics automask (only when we made
                # one — a user-supplied -mask is already on disk). Route through
                # diag.save_map so it gets the same grid/header handling as the
                # grand-mean map.
                if args.save_mask and _user_mask is None:
                    mask_path = output_file(args.save_mask).as_file()
                    diag.maps["automask"] = _dmask.cpu().numpy().astype(np.float32)
                    diag.save_map("automask", mask_path, _diag_affine, _diag_header)
                    print(f"  • diagnostics automask: {mask_path}")

                if _want_resid_obs:
                    _nvox = int(np.prod(diag.volume_shape))
                    _rt = (
                        _resid.detach().cpu().float()
                        if hasattr(_resid, "detach")
                        else torch.as_tensor(np.asarray(_resid), dtype=torch.float32)
                    )
                    _nt = _rt.shape[1]
                    _fit_vm = getattr(results, "voxel_mask", None)
                    if _fit_vm is not None:
                        _vmf = torch.as_tensor(np.asarray(_fit_vm)).reshape(-1).bool()
                        _full = torch.zeros(_nvox, _nt)
                        _full[_vmf] = _rt
                    else:
                        _full = _rt  # fit used all voxels
                    # _full is CPU (built from CPU residuals); _dmask lives on the
                    # compute device. Index with a CPU mask to avoid a CPU/CUDA
                    # index mismatch. observe_residuals re-homes _dmask itself.
                    _dmf = _dmask.reshape(-1).bool().cpu()
                    if args.clustsim and _clustsim_null(args) == "resid":
                        # Kept for the residual null, which runs after the buckets
                        # are written; ResidualNull uses at most 1000 points.
                        _keep_t = np.sort(
                            np.random.default_rng(0).choice(_nt, size=min(_nt, 1000), replace=False)
                        )
                        diag.null_resid = _full[_dmf][:, torch.as_tensor(_keep_t)].clone()
                    diag.observe_residuals(
                        {_label: _full[_dmf]},
                        _dmask,
                        want_tsnr=bool(args.save_tsnr),
                        want_fwhmx=want_acf and not surface_input,
                    )
                    if surface_input and want_acf:
                        diag.surface_acf = _observe_surface_acf(
                            args, input_files[0], _full.numpy(), _dmf.numpy(), _label, device
                        )

            # Surface input writes its diagnostics as GIfTI maps on the same mesh.
            _dext = ".shape.gii" if surface_input else ".nii.gz"
            _tsnr_stem = (
                str(args.save_tsnr).removesuffix(".shape.gii").removesuffix(".gii")
                if args.save_tsnr
                else ""
            )
            if args.save_grandmean:
                diag.save_map(
                    "grandmean",
                    output_file(args.save_grandmean, _dext).as_file(),
                    _diag_affine,
                    _diag_header,
                )
            if args.save_tsnr:
                diag.save_map(
                    "raw_tsnr", f"{_tsnr_stem}.raw_tsnr{_dext}", _diag_affine, _diag_header
                )
                diag.save_map(
                    f"resid_tsnr_{_label}",
                    f"{_tsnr_stem}.resid_tsnr_{_label}{_dext}",
                    _diag_affine,
                    _diag_header,
                )
            if args.save_acf and surface_input:
                _save_surface_acf(args.save_acf, getattr(diag, "surface_acf", None))
            elif args.save_acf:
                diag.save_table(f"fwhmx_{_label}", f"{args.save_acf}.fwhmx_{_label}.txt")
                diag.save_table(f"blur_est_{_label}", f"{args.save_acf}.blur_est_{_label}.1D")
        except Exception as _diag_err:  # diagnostics must never break the fit output
            import traceback as _tb

            print(f"  ⚠️  diagnostics failed (continuing): {_diag_err}")
            _tb.print_exc()
        print()

    # Write outputs
    print("💾 Writing outputs...")
    print()

    want_r2_partial = args.rpartial

    # Extract design metadata using helper function (clean naming!)
    from fastfuncstuff.io.afni import extract_design_metadata

    full_labels, stim_labels, stim_column_indices = extract_design_metadata(design_info)

    # Determine which columns were actually fitted (use metadata from results object)
    fitted_column_indices = getattr(results, "fitted_column_indices", None)

    # Extract labels matching what was actually fitted
    if fitted_column_indices is not None:
        # Results were filtered - use the labels that match fitted columns
        # (In most cases, fitted_column_indices == stim_column_indices)
        fitted_labels = [full_labels[i] for i in fitted_column_indices]
        stim_indices = fitted_column_indices  # For single-trials output
    else:
        # All columns were fitted
        fitted_labels = full_labels
        stim_indices = stim_column_indices if stim_column_indices else list(range(len(full_labels)))

    if roi_set is not None:
        _write_roi_outputs(
            args,
            results,
            design_info,
            roi_set,
            fitted_labels,
            locals().get("hrf_info"),
            xval_layers,
        )
        if args.roi_maps and xval_layers:
            assert roi_geometry is not None
            _write_xval_stack(
                args,
                [
                    (roi_set.paint(_roi_rows(v, results.voxel_mask, roi_set.n_rois)), lab)
                    for v, lab in xval_layers
                ],
                tuple(roi_geometry["volume_shape"]),
                roi_geometry["affine"],
                roi_geometry.get("nifti_header"),
                roi_set.rows.reshape(-1),
            )
        if not args.roi_maps:
            print("\n✅ ROI mode complete (volume outputs need -roi_maps).")
            return
        from fastfuncstuff.glm.roi_outputs import expand_to_voxels

        assert roi_geometry is not None
        expand_to_voxels(
            results,
            roi_set,
            volume_shape=roi_geometry["volume_shape"],
            affine=roi_geometry["affine"],
            nifti_header=roi_geometry.get("nifti_header"),
        )
        print("  • -roi_maps: ROI values painted into their voxels for the volume writers")

    # Voxel-wise (-dsort) coefficients are appended as trailing beta/t-stat
    # sub-bricks (AFNI places them last). The bucket/beta writers read
    # results.betas/tstats directly, so we temporarily splice the dsort columns
    # in around each write and restore afterwards (keeps r2_partial etc. aligned
    # to the task columns).
    _want_dsort_betas = getattr(args, "dsort_betas", "no") == "yes"

    @contextlib.contextmanager
    def _spliced_dsort(res, base_labels):
        d_betas = getattr(res, "dsort_betas", None)
        # dsort is always fit as a nuisance; only report its betas on -dsort_betas yes.
        if d_betas is None or not _want_dsort_betas:
            yield list(base_labels)
            return
        d_labels = getattr(res, "dsort_labels", None) or [
            f"dsort#{k}" for k in range(d_betas.shape[1])
        ]
        saved_b, saved_t = res.betas, res.tstats
        try:
            res.betas = torch.cat([saved_b, d_betas], dim=1)
            if saved_t is not None and getattr(res, "dsort_tstats", None) is not None:
                res.tstats = torch.cat([saved_t, res.dsort_tstats], dim=1)
            yield list(base_labels) + list(d_labels)
        finally:
            res.betas, res.tstats = saved_b, saved_t

    # REML outputs
    if args.Rbuck:
        print(f"  • Writing REML betas + stats (bucket): {args.Rbuck}")
        # Rbuck: Betas + stats for fitted regressors + GLT contrasts
        # Use fitted_labels which match results.betas shape
        contrast_names = getattr(results, "contrast_labels", None)

        # Build contrast_results dict if we have contrasts
        contrast_results = None
        if hasattr(results, "contrast_betas") and results.contrast_betas is not None:
            contrast_results = {
                "contrast_betas": results.contrast_betas,
                "contrast_tstats": results.contrast_tstats,
            }
            # Add partial R² if available and requested
            if hasattr(results, "contrast_r2_partial") and results.contrast_r2_partial is not None:
                contrast_results["contrast_r2_partial"] = results.contrast_r2_partial
            # Add semi-partial R² if available and requested
            if (
                hasattr(results, "contrast_r2_semipartial")
                and results.contrast_r2_semipartial is not None
            ):
                contrast_results["contrast_r2_semipartial"] = results.contrast_r2_semipartial

        if args.fout:
            _tag_stim_fstats(results, design_info, fitted_column_indices)
        with _spliced_dsort(results, fitted_labels) as _rbuck_labels:
            write_glm_bucket_as_nifti(
                results,
                args.Rbuck,
                condition_names=_rbuck_labels,
                contrast_names=contrast_names,
                contrast_results=contrast_results,
                add_fdr=args.add_fdr,
            )

        # -dsort_nods: parallel no-dsort bucket for comparison. nods_results only
        # exists on ARMA11Results (dsort_nods is a REML-only feature).
        from fastfuncstuff.glm.arma import ARMA11Results

        if isinstance(results, ARMA11Results) and results.nods_results is not None:
            nods_path = _insert_path_suffix(args.Rbuck, "_nods")
            print(f"  • Writing no-dsort REML bucket: {nods_path}")
            nods = results.nods_results
            nods_contrasts = None
            if getattr(nods, "contrast_betas", None) is not None:
                nods_contrasts = {
                    "contrast_betas": nods.contrast_betas,
                    "contrast_tstats": nods.contrast_tstats,
                }
            write_glm_bucket_as_nifti(
                nods,
                nods_path,
                condition_names=fitted_labels,
                contrast_names=getattr(nods, "contrast_labels", None),
                contrast_results=nods_contrasts,
                add_fdr=args.add_fdr,
            )

    # Single-trial REML output: chronologically ordered per-trial betas.
    #
    # Gated on want_reml: in OLS-only mode `results` holds OLS betas, so writing them
    # under a reml_* name claimed a REML fit that never happened (no ARMA grid search,
    # no prewhitening). The OLS single-trial file is written separately by the analysis
    # callback. This block is also the sole writer of reml_*_single.nii.gz -- a second
    # copy of it further down used to re-emit the identical file a few lines later.
    if want_reml and args.single_trials and getattr(results, "betas", None) is not None:
        stim_idx = design_info.get("stim_indices") or []
        stim_lbls = (
            [design_info["column_labels"][i] for i in stim_idx]
            if "column_labels" in design_info and stim_idx
            else None
        )
        if stim_idx:
            reml_single_path = f"reml_{args.single_trials}_single{out_ext}"
            print(f"  • Writing REML single-trial betas (onset order): {reml_single_path}")
            write_single_trials_output(
                results,
                reml_single_path,
                design_info["matrix"],
                stim_idx,
                stim_lbls,
                n_stim_keep=len(stim_idx) - len(design_info.get("stim_vec_indices") or []),
            )
        else:
            print("  ⚠️  Skipping REML single-trial output: no stimulus columns in design")

    if args.Rbeta:
        from fastfuncstuff.glm.arma import ARMA11Results

        # -Rbeta forces want_reml (see want_reml above), so `results` is always
        # the ARMA11Results branch here, never plain GLMResults.
        assert isinstance(results, ARMA11Results)

        print(f"  • Writing REML betas only: {args.Rbeta}")
        # Rbeta: ALL betas, no stats
        from fastfuncstuff.glm.outputs import (
            _ensure_numpy,
            _get_voxel_mask,
            _reshape_parameter_map,
            _resolve_shape,
        )

        affine = getattr(results, "affine", np.eye(4))
        volume_shape = _resolve_shape(results, None)
        voxel_mask = _get_voxel_mask(results)

        assert results.betas is not None, "Results must have betas"
        # Append dsort coefficients last, only on -dsort_betas yes (else dsort is a
        # nuisance whose per-run betas aren't reported).
        _rbeta_betas = results.betas
        if _want_dsort_betas and getattr(results, "dsort_betas", None) is not None:
            _rbeta_betas = torch.cat([_rbeta_betas, results.dsort_betas], dim=1)
        betas_np = _ensure_numpy(_rbeta_betas)
        betas_vol = _reshape_parameter_map(betas_np, volume_shape, voxel_mask)

        from fastfuncstuff.cli_utils import spinner

        _rbeta_file = output_file(args.Rbeta)
        _rbeta_path = _rbeta_file.as_file()
        _rbeta_header = getattr(results, "nifti_header", None)
        with spinner(f"Writing {Path(_rbeta_path).name}"):
            save_nifti(betas_vol, output_path=_rbeta_path, affine=affine, header=_rbeta_header)

        # -dsort_nods: parallel no-dsort betas.
        if results.nods_results is not None:
            _nods_beta_path = _rbeta_file.with_suffix("nods")
            print(f"  • Writing no-dsort REML betas only: {_nods_beta_path}")
            nods_betas_np = _ensure_numpy(results.nods_results.betas)
            nods_betas_vol = _reshape_parameter_map(nods_betas_np, volume_shape, voxel_mask)
            with spinner(f"Writing {Path(_nods_beta_path).name}"):
                save_nifti(
                    nods_betas_vol,
                    output_path=_nods_beta_path,
                    affine=affine,
                    header=_rbeta_header,
                )

    if args.Rnuisance:
        print(f"  • Writing REML nuisance betas + stats: {args.Rnuisance}")
        # Rnuisance: Extract nuisance regressors (everything NOT in stimulus columns)
        # NOTE: This only works if full design was fitted (not filtered)
        if fitted_column_indices is not None:
            print(
                "  ⚠️  Skipping -Rnuisance: REML fit only includes stimulus columns (not nuisance)"
            )
            print(
                "      To get nuisance parameters, fit the full model without StimBots/StimTops filtering"
            )
        else:
            if stim_indices:
                all_indices = list(range(len(full_labels)))
                nuisance_indices = [i for i in all_indices if i not in stim_indices]
                nuisance_results = slice_glm_results(results, nuisance_indices)
                nuisance_names = (
                    [design_info["column_labels"][i] for i in nuisance_indices]
                    if "column_labels" in design_info
                    else None
                )
            else:
                # No stimulus indices specified, use all regressors
                nuisance_results = results
                nuisance_names = design_info.get("column_labels")

            write_glm_bucket_as_nifti(
                nuisance_results,
                args.Rnuisance,
                condition_names=nuisance_names,
                add_fdr=args.add_fdr,
            )

    if args.nuisance_summary:
        _write_nuisance_summary(args.nuisance_summary, results)

    if args.Rvar:
        from fastfuncstuff.glm.arma import ARMA11Results

        # -Rvar forces want_reml (see want_reml above), so `results` is always
        # the ARMA11Results branch here, never plain GLMResults.
        assert isinstance(results, ARMA11Results)

        # Respect the extension the user gave (.nii/.nii.gz/.nii.zst); default
        # to compressed .nii.gz only when no NIfTI extension is present.
        rvar_output_path = Path(args.Rvar)
        if not has_imaging_ext(rvar_output_path):
            rvar_output_path = Path(str(rvar_output_path) + ".nii.gz")

        print(f"  • Writing REML variance parameters: {rvar_output_path}")
        # Stack variance parameters: a, b, lambda, StDev (all reliably computed)
        var_stack = []
        var_labels = []

        if results.arma_params is not None:
            var_stack.append(results.arma_params[:, 0])  # a
            var_stack.append(results.arma_params[:, 1])  # b
            var_labels.extend(["a", "b"])

        if results.arma_lambda is not None:
            var_stack.append(results.arma_lambda)  # lambda
            var_labels.append("lambda")

        if results.sigma2 is not None:
            var_stack.append(torch.sqrt(results.sigma2))  # StDev
            var_labels.append("StDev")

        # -LogLik: AFNI's Rvar[4] = the minimized REML criterion
        # (n-m)log(RSS_w) + logdet(R) + logdet(X'R^-1 X) — the same value (and
        # sign) we already track per voxel as reml_likelihood. Matches
        # 3dREMLfit's "-LogLik" subbrik (remla.c:1014).
        if getattr(results, "reml_likelihood", None) is not None:
            var_stack.append(results.reml_likelihood)
            var_labels.append("-LogLik")

        # -Rvar[5] = LjungBox: whiteness of the prewhitened residuals ("did the
        # ARMA(1,1) actually remove the autocorrelation?"). AFNI writes it for
        # every -Rvar (3dREMLfit.c:3780) — not only under -Rwherr — so it is
        # computed inside the GLS loop rather than from retained residuals.
        rvar_stataux = None
        if getattr(results, "ljung_box", None) is not None:
            var_stack.append(results.ljung_box)
            var_labels.append("LjungBox")
            if results.ljung_box_dof:
                from fastfuncstuff.io.afni import stat_type_to_stataux

                rvar_stataux = {
                    len(var_labels) - 1: stat_type_to_stataux(
                        "fict", (float(results.ljung_box_dof),)
                    )
                }

        # Stack and write
        var_data = torch.stack(var_stack, dim=1)
        # Write variance parameters directly as 4D NIfTI
        affine = getattr(results, "affine", np.eye(4))
        volume_shape = getattr(results, "original_shape", None)
        voxel_mask = getattr(results, "voxel_mask", None)

        # Reshape var_data to 4D volume (convert to numpy first!)
        var_data_np = var_data.cpu().numpy() if isinstance(var_data, torch.Tensor) else var_data

        if volume_shape is not None and voxel_mask is not None:
            n_params = var_data_np.shape[1]
            var_vol = np.zeros((*volume_shape, n_params), dtype=np.float32)
            voxel_mask_np = (
                voxel_mask.cpu().numpy() if isinstance(voxel_mask, torch.Tensor) else voxel_mask
            )
            var_vol[voxel_mask_np.reshape(volume_shape)] = var_data_np
        else:
            # Assume already in volume shape
            var_vol = var_data_np.reshape(*volume_shape, -1) if volume_shape else var_data_np

        # Inherit AFNI header from source data so SCENE_DATA[0] (view) and
        # TEMPLATE_SPACE carry forward correctly (e.g. TLRC + MNI_2009c_asym).
        # Then set SCENE_DATA[1] and TYPESTRING to fbuc/3DIM_HEAD_FUNC since
        # GLM outputs are stat buckets, not EPI timeseries.
        nifti_header_rvar = getattr(results, "nifti_header", None)
        var_header = None
        if nifti_header_rvar is not None:
            import copy

            var_header = copy.deepcopy(nifti_header_rvar)
            var_header.set_data_shape(var_vol.shape)
            var_header.set_data_dtype(
                var_vol.dtype
            )  # don't quantize float stats to an int source dtype
        from fastfuncstuff.io.afni import set_afni_func_type

        if var_header is not None:
            set_afni_func_type(var_header, func_code=11)  # fbuc / 3DIM_HEAD_FUNC

        # Sub-brick labels are written into the AFNI extension in-script by
        # save_nifti (no 3drefit round-trip); compression is chosen from the
        # output extension in the same single pass.
        from fastfuncstuff.cli_utils import spinner

        with spinner(f"Writing {rvar_output_path.name}"):
            save_nifti(
                var_vol,
                output_path=rvar_output_path,
                affine=affine,
                header=var_header,
                brick_labels=var_labels,
                brick_stataux=rvar_stataux,
            )
        print(f"    ✓ Labeled {len(var_labels)} sub-briks: {', '.join(var_labels)}")

    # Write full REML likelihood surface if requested (-Rlklhd). reml_lklhd_surface
    # only exists on ARMA11Results (isinstance, not hasattr, so ty can narrow it).
    from fastfuncstuff.glm.arma import ARMA11Results

    _rlklhd = getattr(args, "Rlklhd", None)
    _has_surface = isinstance(results, ARMA11Results) and results.reml_lklhd_surface is not None
    if _rlklhd and _has_surface:
        import copy

        from fastfuncstuff.io.afni import set_afni_func_type

        assert isinstance(results, ARMA11Results) and results.reml_lklhd_surface is not None
        print(f"  • Writing REML likelihood surface: {_rlklhd}")
        surface_np = results.reml_lklhd_surface.cpu().float().numpy()
        surf_params = results.reml_surface_params
        assert surf_params is not None  # always set alongside reml_lklhd_surface
        n_pairs = surface_np.shape[1]
        print(f"    {n_pairs} valid (a,b) grid points → {n_pairs} sub-briks")

        affine_lk = getattr(results, "affine", np.eye(4))
        volume_shape_lk = getattr(results, "original_shape", None)
        voxel_mask_lk = getattr(results, "voxel_mask", None)
        nifti_header_lk = getattr(results, "nifti_header", None)

        if volume_shape_lk is not None and voxel_mask_lk is not None:
            voxel_mask_np = (
                voxel_mask_lk.cpu().numpy() if hasattr(voxel_mask_lk, "cpu") else voxel_mask_lk
            )
            vol_4d = np.zeros((*volume_shape_lk, n_pairs), dtype=np.float32)
            vol_4d[voxel_mask_np.reshape(volume_shape_lk)] = surface_np
        elif volume_shape_lk is not None:
            vol_4d = surface_np.reshape(*volume_shape_lk, n_pairs)
        else:
            vol_4d = surface_np

        lklhd_header = None
        if nifti_header_lk is not None:
            lklhd_header = copy.deepcopy(nifti_header_lk)
            lklhd_header.set_data_shape(vol_4d.shape)
            # don't quantize float stats to an int source dtype
            lklhd_header.set_data_dtype(vol_4d.dtype)
            set_afni_func_type(lklhd_header, func_code=11)

        # Normalise output path, respecting the user's extension
        # (.nii/.nii.gz/.nii.zst); default to .nii.gz only when none is given.
        lklhd_out = _rlklhd
        if not has_imaging_ext(lklhd_out):
            lklhd_out = lklhd_out + ".nii.gz"
        lklhd_path = Path(lklhd_out)

        # Label each sub-brik with its (a, b) pair, in-script via save_nifti.
        lklhd_labels = [f"a={a_k:.2f}_b={b_k:.2f}" for (a_k, b_k) in surf_params]
        from fastfuncstuff.cli_utils import spinner

        with spinner(f"Writing {lklhd_path.name}"):
            save_nifti(
                vol_4d,
                output_path=lklhd_path,
                affine=affine_lk,
                header=lklhd_header,
                brick_labels=lklhd_labels,
            )
        print(f"    ✓ Labeled {n_pairs} sub-briks (a=X.XX_b=Y.YY format)")

    elif _rlklhd and not _has_surface:
        print(
            "  ⚠️  Likelihood surface requested but not available (OLS mode or precomputed ARMA params?)"
        )

    # The R² maps sit beside -Rbuck in its format, or under REML_* without one.
    _rbuck_file = output_file(args.Rbuck or "REML", out_ext)

    # Write partial R² if requested and available
    if want_r2_partial and hasattr(results, "r2_partial") and results.r2_partial is not None:
        partial_r2_path = _rbuck_file.with_suffix("partialR2")
        print(f"  • Writing REML partial R² per condition: {partial_r2_path}")

        from fastfuncstuff.glm.outputs import (
            _get_voxel_mask,
            _resolve_shape,
            write_partial_r2_with_labels,
        )

        # Get design info for stat parameters
        n_timepoints_reml = design_info.get("n_timepoints")
        n_regressors_reml = design_info.get("n_regressors")

        # Get mode
        r2_mode = args.rpartial if args.rpartial else "full"

        write_partial_r2_with_labels(
            results.r2_partial,
            partial_r2_path,
            condition_labels=fitted_labels,
            volume_shape=_resolve_shape(results, None),
            voxel_mask=_get_voxel_mask(results),
            affine=getattr(results, "affine", None),
            header=getattr(results, "nifti_header", None),
            n_timepoints=n_timepoints_reml,
            n_regressors=n_regressors_reml,
            apply_afni_metadata=True,
            mode=r2_mode,  # "full" or "task"
        )

        suffix = "_partialR2_task" if r2_mode == "task" else "_partialR2"
        print("     Sub-bricks (partial R² with AFNI stat params):")
        for idx, label in enumerate(fitted_labels):
            print(f"       [{idx}] {label}{suffix}")

    # Write nuisance partial R² if available (always "full" mode for nuisance)
    if (
        want_r2_partial
        and hasattr(results, "r2_partial_nuisance")
        and results.r2_partial_nuisance is not None
    ):
        nuisance_r2_path = _rbuck_file.with_suffix("nuisance_partialR2")

        print(f"  • Writing REML nuisance partial R² per regressor: {nuisance_r2_path}")

        from fastfuncstuff.glm.outputs import (
            _get_voxel_mask,
            _resolve_shape,
            write_partial_r2_with_labels,
        )

        # Get nuisance labels from design_info
        nuisance_labels = design_info.get(
            "nuisance_labels",
            [f"nuisance{i}" for i in range(results.r2_partial_nuisance.shape[1])],
        )

        # Get design info for stat parameters
        n_timepoints_reml = design_info.get("n_timepoints")
        n_regressors_reml = design_info.get("n_regressors")

        write_partial_r2_with_labels(
            results.r2_partial_nuisance,
            nuisance_r2_path,
            condition_labels=nuisance_labels,
            volume_shape=_resolve_shape(results, None),
            voxel_mask=_get_voxel_mask(results),
            affine=getattr(results, "affine", None),
            header=getattr(results, "nifti_header", None),
            n_timepoints=n_timepoints_reml,
            n_regressors=n_regressors_reml,
            apply_afni_metadata=True,
            mode="full",  # Always use "full" for nuisance (not rescaled)
        )

        print("     Sub-bricks (nuisance partial R² with AFNI stat params):")
        for idx, label in enumerate(nuisance_labels):
            print(f"       [{idx}] {label}_partialR2")

    # Write semi-partial R² if requested and available
    want_r2_semipartial = args.r2semipartial
    if (
        want_r2_semipartial
        and hasattr(results, "r2_semipartial")
        and results.r2_semipartial is not None
    ):
        semipartial_r2_path = _rbuck_file.with_suffix("semipartialR2")
        print(f"  • Writing REML semi-partial R² per condition: {semipartial_r2_path}")

        from fastfuncstuff.glm.outputs import (
            _get_voxel_mask,
            _resolve_shape,
            write_partial_r2_with_labels,
        )

        # Get design info for stat parameters
        n_timepoints_reml = design_info.get("n_timepoints")
        n_regressors_reml = design_info.get("n_regressors")

        # Get mode
        r2_semi_mode = args.r2semipartial if args.r2semipartial else "full"

        write_partial_r2_with_labels(
            results.r2_semipartial,
            semipartial_r2_path,
            condition_labels=fitted_labels,
            volume_shape=_resolve_shape(results, None),
            voxel_mask=_get_voxel_mask(results),
            affine=getattr(results, "affine", None),
            header=getattr(results, "nifti_header", None),
            n_timepoints=n_timepoints_reml,
            n_regressors=n_regressors_reml,
            apply_afni_metadata=True,
            mode=r2_semi_mode,  # "full" or "task"
        )

        suffix = "_semipartialR2_task" if r2_semi_mode == "task" else "_semipartialR2"
        print("     Sub-bricks (semi-partial R² with AFNI stat params):")
        for idx, label in enumerate(fitted_labels):
            print(f"       [{idx}] {label}{suffix}")

    # Write nuisance semi-partial R² if available (always "full" mode for nuisance)
    if (
        want_r2_semipartial
        and hasattr(results, "r2_semipartial_nuisance")
        and results.r2_semipartial_nuisance is not None
    ):
        nuisance_semi_r2_path = _rbuck_file.with_suffix("nuisance_semipartialR2")

        print(f"  • Writing REML nuisance semi-partial R² per regressor: {nuisance_semi_r2_path}")

        from fastfuncstuff.glm.outputs import (
            _get_voxel_mask,
            _resolve_shape,
            write_partial_r2_with_labels,
        )

        # Get nuisance labels from design_info
        nuisance_labels = design_info.get(
            "nuisance_labels",
            [f"nuisance{i}" for i in range(results.r2_semipartial_nuisance.shape[1])],
        )

        # Get design info for stat parameters
        n_timepoints_reml = design_info.get("n_timepoints")
        n_regressors_reml = design_info.get("n_regressors")

        write_partial_r2_with_labels(
            results.r2_semipartial_nuisance,
            nuisance_semi_r2_path,
            condition_labels=nuisance_labels,
            volume_shape=_resolve_shape(results, None),
            voxel_mask=_get_voxel_mask(results),
            affine=getattr(results, "affine", None),
            header=getattr(results, "nifti_header", None),
            n_timepoints=n_timepoints_reml,
            n_regressors=n_regressors_reml,
            apply_afni_metadata=True,
            mode="full",  # Always use "full" for nuisance (not rescaled)
        )

        print("     Sub-bricks (nuisance semi-partial R² with AFNI stat params):")
        for idx, label in enumerate(nuisance_labels):
            print(f"       [{idx}] {label}_semipartialR2")

    if args.Rfitts:
        print(f"  • Writing REML fitted model: {args.Rfitts}")
        if results.predicted is not None:
            from fastfuncstuff.glm.outputs import _ensure_numpy, _get_voxel_mask, _resolve_shape

            affine = getattr(results, "affine", np.eye(4))
            volume_shape = _resolve_shape(results, None)
            voxel_mask = _get_voxel_mask(results)
            # predicted is (n_voxels, n_timepoints); scatter/reshape to 4D.
            predicted_vol = _voxels_to_4d_volume(
                _ensure_numpy(results.predicted), volume_shape, voxel_mask
            )
            save_nifti(
                predicted_vol,
                output_path=output_file(args.Rfitts).as_file(),
                affine=affine,
                header=getattr(results, "nifti_header", None),
            )
        else:
            print("    ⚠️  Warning: Fitted values not available (predicted=None)")

    if args.Rerrts:
        print(f"  • Writing REML residuals: {args.Rerrts}")
        if results.residuals is not None:
            from fastfuncstuff.glm.outputs import _ensure_numpy, _get_voxel_mask, _resolve_shape

            affine = getattr(results, "affine", np.eye(4))
            volume_shape = _resolve_shape(results, None)
            voxel_mask = _get_voxel_mask(results)
            # residuals is (n_voxels, n_timepoints); scatter/reshape to 4D.
            residuals_vol = _voxels_to_4d_volume(
                _ensure_numpy(results.residuals), volume_shape, voxel_mask
            )
            save_nifti(
                residuals_vol,
                output_path=output_file(args.Rerrts).as_file(),
                affine=affine,
                header=getattr(results, "nifti_header", None),
            )
        else:
            print("    ⚠️  Warning: Residuals not available")

    if args.save_clean or args.save_nuisance or args.save_taskfit:
        from fastfuncstuff.glm.outputs import (
            _ensure_numpy,
            _get_voxel_mask,
            _resolve_shape,
            find_baseline_columns,
            reconstruct_partial_timeseries,
        )

        # All three reconstruct from the full-design betas. StimBots/StimTops
        # filtering stores only the stimulus columns' betas, so those are
        # recovered from the fitted signal below.
        design_mat = design_info.get("matrix", design_info.get("design_matrix"))
        if design_mat is None or (fitted_column_indices is not None and results.predicted is None):
            print(
                "  ⚠️  Skipping -save_clean/-save_nuisance/-save_taskfit: the design "
                "matrix or the fitted signal is unavailable."
            )
        else:
            all_indices = list(range(len(full_labels)))
            task_idx = list(stim_indices) if stim_indices else []
            nuisance_idx = [i for i in all_indices if i not in task_idx]
            affine = getattr(results, "affine", np.eye(4))
            volume_shape = _resolve_shape(results, None)
            voxel_mask = _get_voxel_mask(results)
            design_np = _ensure_numpy(design_mat)
            if fitted_column_indices is not None:
                # The fit kept only the task betas; rebuild the rest from its
                # fitted signal so every column below indexes the full design.
                from fastfuncstuff.glm.outputs import recover_full_betas

                betas_np = recover_full_betas(
                    results.betas, results.predicted, design_np, fitted_column_indices
                )
            else:
                betas_np = _ensure_numpy(results.betas)

            if args.save_nuisance:
                print(f"  • Writing REML nuisance-only timeseries: {args.save_nuisance}")
                if not nuisance_idx:
                    print("    ⚠️  Warning: no nuisance columns in design; output is all zeros")
                nuis_ts = reconstruct_partial_timeseries(betas_np, design_np, nuisance_idx)
                save_nifti(
                    _voxels_to_4d_volume(nuis_ts, volume_shape, voxel_mask),
                    output_path=output_file(args.save_nuisance).as_file(),
                    affine=affine,
                    header=getattr(results, "nifti_header", None),
                )
                del nuis_ts

            if args.save_taskfit:
                # Pure task fit: X_task·β_task, no residual, no mean. With -save_nuisance
                # and -Rerrts this is the exact partition data = taskfit + nuisance + resid.
                print(f"  • Writing REML task-only fit: {args.save_taskfit}")
                if not task_idx:
                    print("    ⚠️  Warning: no stimulus columns identified; output is all zeros")
                task_only = reconstruct_partial_timeseries(betas_np, design_np, task_idx)
                save_nifti(
                    _voxels_to_4d_volume(task_only, volume_shape, voxel_mask),
                    output_path=output_file(args.save_taskfit).as_file(),
                    affine=affine,
                    header=getattr(results, "nifti_header", None),
                )
                del task_only

            if args.save_clean:
                print(f"  • Writing REML nuisance-removed (clean) timeseries: {args.save_clean}")
                if results.residuals is None:
                    print("    ⚠️  Warning: residuals unavailable; cannot build clean timeseries")
                else:
                    resid_np = _ensure_numpy(results.residuals)
                    # clean = data - removed_nuisance_fit + baseline
                    #       = task_fit + residuals + baseline.
                    # Default baseline is one per-voxel grand mean; -save_per_run_polort
                    # instead keeps each run's fitted polort-0 column so run offsets
                    # survive. mean_t(data) = betas @ mean_t(X) + mean_t(residuals), so
                    # the raw data need not be resident — every term comes from the fit.
                    # keep_idx = task columns that stay in the clean signal (task, plus
                    # the per-run baselines when -save_per_run_polort).
                    keep_idx = list(task_idx)
                    baseline = None
                    if args.save_per_run_polort:
                        pol0_idx = find_baseline_columns(design_np, nuisance_idx)
                        if pol0_idx:
                            keep_idx = keep_idx + pol0_idx
                        else:
                            print(
                                "    ⚠️  -save_per_run_polort: no polort-0 columns found; "
                                "falling back to grand mean"
                            )
                            baseline = betas_np @ design_np.mean(axis=0) + resid_np.mean(axis=1)
                    else:
                        baseline = betas_np @ design_np.mean(axis=0) + resid_np.mean(axis=1)
                    # Build in place (keep_fit → clean) to avoid a third (n_vox, n_time) copy.
                    clean_ts = reconstruct_partial_timeseries(betas_np, design_np, keep_idx)
                    clean_ts += resid_np
                    if baseline is not None:
                        clean_ts += baseline[:, None]
                    save_nifti(
                        _voxels_to_4d_volume(clean_ts, volume_shape, voxel_mask),
                        output_path=output_file(args.save_clean).as_file(),
                        affine=affine,
                        header=getattr(results, "nifti_header", None),
                    )
                    del clean_ts

    if args.Rwherr:
        print(f"  • Writing REML whitened residuals: {args.Rwherr}")
        print("    ⚠️  Warning: Whitened residuals not currently computed")
        # Would need to compute: residuals @ inv(chol(R))

    # (reml_*_single.nii.gz is written once, in the REML outputs block above. A duplicate
    # writer lived here and re-emitted the same file — and did so even in OLS-only mode.)

    # OLS outputs - already written by callback during analysis!
    # The callback writes OLS results immediately after OLS completion,
    # freeing memory before the ARMA loop starts.

    # DoF adjustment (e.g. post-NORDIC): rewrite the stat buckets with a reduced
    # dof and inserted z-scores. Done as a post-pass on the finished files so it
    # is identical to running ffs_util_updatedof, regardless of which internal
    # write path produced them.
    if args.adjust_dof:
        from fastfuncstuff.stats.dof_adjust import (
            resolve_dof_adjust_arg,
            update_dof_in_file,
        )

        print()
        print("=" * 70)
        print("🔧 Adjusting statistics for lost degrees of freedom (-adjust_dof)")
        print("=" * 70)
        adjust = resolve_dof_adjust_arg(args.adjust_dof)
        for buck in (args.Obuck, args.Rbuck):
            if not buck:
                continue
            # write_glm_bucket_as_nifti compresses, so a requested ".nii" lands
            # as ".nii.gz"; resolve to whatever was actually written.
            actual = buck if Path(buck).exists() else None
            if actual is None:
                stem = buck
                for ext in (".nii.gz", ".nii.zst", ".nii"):
                    if stem.endswith(ext):
                        stem = stem[: -len(ext)]
                        break
                if Path(stem + ".nii.gz").exists():
                    actual = stem + ".nii.gz"
            if actual is None:
                continue
            print(f"  • {actual}")
            try:
                update_dof_in_file(actual, adjust, actual)
            except ValueError as e:
                # Most likely: no AFNI stat metadata (needs 3drefit at write time).
                print(f"  ⚠️  skipped {actual}: {e}")

    if args.clustsim and surface_input:
        _run_surface_clustsim(args, diag, device)
    elif args.clustsim:
        _run_clustsim(args, diag, device)

    if getattr(args, "qc", None):
        _write_glm_qc(
            args,
            design_info,
            data=None if (surface_input or roi_set is not None) else fmri_data_to_use,
            device=device,
        )

    print()
    print("=" * 70)
    print("✅ ffs_reml completed successfully!")
    print("=" * 70)


def _tag_stim_fstats(results, design_info: dict, condition_columns) -> None:
    """-fout: tell the bucket writer where each stimulus's F brick goes.

    ``condition_columns`` are the full-design columns the bucket's coefficients come
    from (None = all of them); stimulus k's F (``set_fstats[:, k]``) follows its last.
    """
    from fastfuncstuff.io.afni import stimulus_column_sets

    if getattr(results, "set_fstats", None) is None:
        return
    sets = stimulus_column_sets(design_info)
    labels = list(design_info.get("stim_labels") or [])
    labels += [f"stim{k + 1:02d}" for k in range(len(labels), len(sets))]
    cols = list(condition_columns) if condition_columns else None
    results.fout = True
    results.stim_fstat_sets = [
        (lab, cols.index(cs[-1]) if cols is not None else cs[-1], len(cs))
        for lab, cs in zip(labels, sets, strict=False)
    ]


def _write_nuisance_summary(path_arg: str, results) -> None:
    """-nuisance_summary: the per-group / per-column bucket (glm/nuisance_summary.py)."""
    from fastfuncstuff.glm.nuisance_summary import nuisance_summary_bricks
    from fastfuncstuff.glm.outputs import _get_voxel_mask, _resolve_shape
    from fastfuncstuff.io.afni import save_nifti, stat_type_to_stataux

    groups = getattr(results, "nuisance_sets", None)
    if not groups or results.set_fstats is None:
        print("  ⚠️  -nuisance_summary: no nuisance columns in this design; nothing written")
        return
    vals, labels, stat = nuisance_summary_bricks(
        groups,
        results.set_fstats.numpy(),
        results.set_sd.numpy(),
        results.set_coef.numpy(),
        results.r2.numpy(),
        results.voxel_mean.numpy(),
        int(results.dof),
    )
    path = Path(path_arg)
    if not has_imaging_ext(path):
        path = Path(str(path) + ".nii.gz")
    shape = tuple(_resolve_shape(results, None))
    mask = _get_voxel_mask(results)
    vol = np.zeros((int(np.prod(shape)), vals.shape[1]), np.float32)
    if mask is not None:
        vol[np.asarray(mask, bool).reshape(-1)] = vals
    else:
        vol[:] = vals
    save_nifti(
        vol.reshape(*shape, vals.shape[1]),
        output_path=path,
        affine=getattr(results, "affine", None),
        header=getattr(results, "nifti_header", None),
        brick_labels=labels,
        brick_stataux={i: stat_type_to_stataux(t, prm) for i, (t, prm) in stat.items()},
    )
    names = ", ".join(f"{g.name} ({len(g.columns)})" for g in groups)
    print(f"  • Writing nuisance summary ({len(labels)} sub-bricks): {path}\n      groups: {names}")


def _write_glm_qc(args, design_info: dict, data=None, device=None) -> None:
    """-qc: the design and its correlations, the omnibus F from the written bucket,
    and what the model left in the data.

    Reads the F back from the bucket on disk rather than from memory: the written
    file is the one -adjust_dof may have rewritten, and the one people will open.
    ``data`` is the series the fit used, still resident as ``(x, y, z, time)``; the
    residual figures are skipped when the fit read it some other way.
    """
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.headers import read_brick_labels, read_brick_stataux
    from fastfuncstuff.qc import checks
    from fastfuncstuff.qc.record import QCRecord

    buck = _resolve_written_bucket(args.Rbuck) or _resolve_written_bucket(args.Obuck)
    rec = QCRecord.for_args(args, "reml", buck or args.input[0])
    if rec is None:
        return
    rec.info["bucket"] = buck
    kw: dict = {}
    if buck and ".nii" in buck:
        img = load_nifti(buck)
        labels = read_brick_labels(img)
        if len(img.shape) >= 4 and "Full_Fstat" in labels:
            stataux = read_brick_stataux(img)

            def brick(i: int) -> np.ndarray:
                vol = np.asanyarray(img.dataobj[..., i], dtype=np.float32)
                return np.ascontiguousarray(vol.reshape(vol.shape[:3]).transpose(2, 1, 0))

            fi = labels.index("Full_Fstat")
            code, par = stataux.get(fi, (0, ()))
            kw.update(
                fstat=brick(fi),
                affine=img.affine,
                fstat_dof=(par[0], par[1]) if code == 4 and len(par) == 2 else None,
            )
            pick = _strongest_coef(labels, stataux, brick, kw["fstat"] != 0)
            if pick is not None:
                kw.update(pick)
        und = getattr(args, "qc_underlay", None)
        if und and kw:
            try:
                uimg = load_nifti(und)
                u = np.asanyarray(uimg.dataobj, dtype=np.float32)
                u = u.reshape(u.shape[:3]) if u.ndim > 3 else u
                kw.update(
                    underlay=np.ascontiguousarray(u.transpose(2, 1, 0)), underlay_affine=uimg.affine
                )
            except Exception as err:  # QC must never fail a finished fit
                print(f"  QC: could not read -qc_underlay {und} ({err}); drawing without it")
    checks.glm_check(rec, 1, design_info, **kw)
    if kw.get("fstat") is not None:
        try:
            _residual_qc(args, rec, design_info, data, kw["fstat"], kw["affine"], device)
        except Exception as err:  # QC must never fail a finished fit
            print(f"  QC: residual figures skipped ({type(err).__name__}: {err})")
    rec.write()


def _residual_qc(args, rec, design_info: dict, data, fstat, affine, device) -> None:
    """The tSNR-gain scatter and the data / fit / residual carpets, from the resident data."""
    from fastfuncstuff.qc import checks
    from fastfuncstuff.qc.record import label_from_path

    n_time = int(np.asarray(design_info["matrix"]).shape[0])
    grid = fstat.shape[::-1]  # the bucket is drawn (z, y, x); the series is held (x, y, z, t)
    if not isinstance(data, np.ndarray) or data.shape != (*grid, n_time):
        why = "not resident" if not isinstance(data, np.ndarray) else f"shape {data.shape}"
        print(f"  QC: residual figures need the series in memory ({why}); skipped")
        return
    flat_index = np.arange(int(np.prod(grid))).reshape(grid).transpose(2, 1, 0)
    mask = fstat != 0
    checks.residual_check(
        rec,
        4,
        data,
        flat_index,
        mask,
        affine,
        design_info,
        tr=args.tr,
        device=device,
        tissue=_qc_tissue(args, mask, affine),
        fstat=fstat,
        run_labels=[label_from_path(str(f).split("[")[0]) for f in args.input],
    )


def _qc_tissue(args, mask: np.ndarray, affine) -> dict | None:
    """-qc_tissue resampled onto the fit's grid, as ``{name: mask}``; None without it."""
    from typing import cast

    import nibabel as nib

    from fastfuncstuff.qc import render
    from fastfuncstuff.qc import residuals as rs

    path = getattr(args, "qc_tissue", None)
    if not path:
        return None
    try:
        img = cast("nib.Nifti1Image", nib.load(path))
        vol = np.asanyarray(img.dataobj, dtype=np.float32)
    except Exception as err:
        print(f"  QC: could not read -qc_tissue {path} ({err}); using shell / interior")
        return None
    vol = vol.reshape(*vol.shape[:3], -1)
    labels = vol.shape[3] == 1
    names = list(getattr(args, "qc_tissue_names", None) or rs.SPM_CLASSES)
    if labels:
        # One probability volume per label value, so resampling never blends two
        # labels into a third.
        lab = np.rint(vol[..., 0]).astype(int)
        stack = [(lab == i + 1).astype(np.float32) for i in range(len(names))]
    else:
        stack = [vol[..., i] for i in range(min(len(names), vol.shape[3]))]
    on_grid = np.stack(
        [
            render.resample_like(
                np.ascontiguousarray(v.transpose(2, 1, 0)), img.affine, mask.shape, affine
            )
            for v in stack
        ]
    )
    groups = rs.tissue_groups(on_grid, names, mask)
    if not groups:
        print(f"  QC: -qc_tissue {path} has no confident voxels in the fit mask; using shell")
    return groups or None


def _strongest_coef(labels, stataux, brick, mask) -> dict | None:
    """The ``*_Coef`` / ``*_Tstat`` pair with the most voxels past p < 0.001 (two-sided).

    "Most suprathreshold voxels" rather than the largest peak: one vein can carry
    the peak t, and the point of the QC figure is the effect that covers the most
    brain. Each t is read and dropped in turn, so a 40-condition bucket costs one
    volume of memory.
    """
    from scipy import stats as sps

    from fastfuncstuff.qc.checks import GLM_P_THR

    best = None
    n_pairs = 0
    for ti, lab in enumerate(labels):
        if not lab.endswith("_Tstat"):
            continue
        name = lab[: -len("_Tstat")]
        if f"{name}_Coef" not in labels:
            continue
        code, par = stataux.get(ti, (0, ()))
        dof = float(par[0]) if code == 3 and par else None
        t = brick(ti)
        thr = float(sps.t.isf(GLM_P_THR / 2, dof)) if dof else 3.29  # z at p=.001
        n = int((mask & (np.abs(t) >= thr)).sum())
        n_pairs += 1
        if best is None or n > best[0]:
            best = (n, name, ti, dof)
    if best is None:
        return None
    _, name, ti, dof = best
    why = (
        f"most voxels past p < {GLM_P_THR:g} of {n_pairs} Coef/Tstat pairs"
        if n_pairs > 1
        else "the bucket's only Coef/Tstat pair"
    )
    return {
        "coef": brick(labels.index(f"{name}_Coef")),
        "tstat": brick(ti),
        "t_dof": dof,
        "coef_label": f"{name}_Coef",
        "coef_why": why,
    }


def _resolve_written_bucket(buck: str | None) -> str | None:
    """The path a -Obuck/-Rbuck actually landed on, or None if it was not written.

    write_glm_bucket_as_nifti compresses, so a requested ``.nii`` becomes
    ``.nii.gz``; -adjust_dof does the same dance just above.
    """
    if not buck:
        return None
    if Path(buck).exists():
        return buck
    stem = buck
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if Path(stem + ext).exists():
            return stem + ext
    return None


def _clustsim_null(args) -> str:
    """-clustsim_null; acf (3dClustSim-compatible) unless resid is asked for."""
    return args.clustsim_null or "acf"


def _encourage_residual_null(args, indent: str = "    ") -> None:
    """The ACF null is the safe, AFNI-comparable default; say plainly when it is the
    weaker choice -- and loudly when this fit's blur made smoothness vary on purpose."""
    if _clustsim_null(args) != "acf":
        return
    if _blur_varies(args):
        print(
            f"{indent}⚠️  -blur_to_local / -blur_to_tsnr make smoothness vary across the brain, "
            "and one ACF cannot describe that: on a half-rough, half-smooth null field the "
            "ACF table's real false-positive rate was 0.17 at a nominal 0.05.\n"
            f"{indent}   Strongly recommended: rerun with -clustsim_null resid (0.050 there)."
        )
    else:
        print(
            f"{indent}ℹ️  null: the residuals' mixed ACF (3dClustSim-compatible). "
            "-clustsim_null resid uses their real spatial covariance instead -- recommended "
            "(on real cortex it moved thresholds ~3x at p=0.01)."
        )


def _residual_null(diag, mask, device):
    """The residual null from the residuals the diagnostics kept, or None."""
    from fastfuncstuff.stats.clustsim import ResidualNull

    rows = getattr(diag, "null_resid", None)
    if rows is None:
        return None
    return ResidualNull(mask, rows, device=device, seed=0)


def _run_clustsim(args, diag, device) -> None:
    """Attach Monte-Carlo cluster-size tables to the stat bucket(s) (-clustsim).

    Runs last, after -adjust_dof: that rewrites the bucket file wholesale, so
    tables injected before it would be written straight back out of existence.

    Each bucket gets a table built from *its own* model's residual ACF. There is
    normally exactly one: OLS residuals exist only under -Oerrts and are freed
    long before this point, so an ARMA run with both buckets tables the REML one
    and leaves the OLS bucket alone. Borrowing the REML table for the OLS bucket
    would be quietly wrong -- the two smoothnesses differ, and a cluster
    threshold is not a label you can copy across models.
    """
    from fastfuncstuff.stats.clustsim import ACF, attach_clustsim_tables
    from fastfuncstuff.stats.niml import resolve_mask_idcode

    print()
    print("=" * 70)
    print("🎲 ClustSim: Monte-Carlo cluster-size thresholds (-clustsim)")
    print("=" * 70)

    if diag is None or diag._mask is None or not diag.acf:
        print("  ⚠️  skipped: no residual ACF was estimated (needs residuals and a mask).")
        return

    mask = diag._mask.detach().cpu().numpy().astype(bool)
    if not mask.any():
        print("  ⚠️  skipped: the mask is empty.")
        return
    voxmm = tuple(abs(float(v)) for v in diag.voxdims)

    for label, buck in (("ols", args.Obuck), ("reml", args.Rbuck)):
        acf_vals = diag.acf.get(label)
        if acf_vals is None:
            continue
        target = _resolve_written_bucket(buck)
        if target is None:
            continue
        a, b, c, fwhm = acf_vals
        # Its own directory. Twenty .1D/.niml/.mask files sharing the bucket's
        # stem drown the results folder and, worse, make the bucket itself a
        # tab-completion neighbour of them -- which is how a stats bucket ends up
        # passed to ffs_util_concalc as -rvar.
        stem = replace_afni_extension(target, "").removesuffix(".nii")
        prefix = args.clustsim_prefix or str(Path(stem + "_clustsim") / Path(stem).name)
        print(
            f"  • {target}\n"
            f"    ACF({a:.4f}, {b:.4f}, {c:.4f}) from the {label.upper()} residuals, "
            f"FWHM {fwhm:.2f} mm; {int(mask.sum()):,} voxels; {args.clustsim_niter} iterations"
        )
        simulator = None
        _encourage_residual_null(args)
        if _clustsim_null(args) == "resid":
            simulator = _residual_null(diag, mask, device)
            print(
                "    null: Gaussian sums of the residuals (their own spatial covariance, no ACF model)"
                if simulator is not None
                else "    ⚠️  no residuals kept for -clustsim_null resid: using the ACF null"
            )
        try:
            attach_clustsim_tables(
                mask,
                voxmm,
                ACF(a, b, c),
                simulator=simulator,
                prefix=Path(prefix),
                refit=target,
                n_iter=args.clustsim_niter,
                device=device,
                recipe=args.clustsim_recipe,
                mask_name=str(Path(args.mask).resolve()) if args.mask else "<automask>",
                # AFNI cross-references the table's mask by IDCODE; without a
                # -mask file there is nothing on disk to take one from, and the
                # resolver synthesises a stable stand-in.
                mask_idcode=resolve_mask_idcode(args.mask),
                commandline=" ".join(["ffs_reml", *sys.argv[1:]]),
                verbose=True,
            )
            print(f"    cluster tables inserted into {target}")
        except Exception as e:  # never lose a finished GLM to a table
            print(f"    ⚠️  ClustSim failed (the bucket is still valid): {e}")


if __name__ == "__main__":
    main()
