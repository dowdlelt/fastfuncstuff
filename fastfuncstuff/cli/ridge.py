#!/usr/bin/env python3
"""
3dRidgefast - GPU-accelerated ridge regression with single-trial estimation

This tool implements GLMsingle-style ridge regression for fMRI analysis:
- Single-trial beta estimation (one beta per event)
- Cross-validated ridge fraction selection per voxel
- Integration with HRFoptfast (per-voxel HRF shapes)
- Integration with Denoisefast (noise PC regression)
- GPU acceleration with non-TR-locked onsets

Basic usage:
    3dRidgefast -input run1.nii.gz run2.nii.gz run3.nii.gz \\
                -onsets cond1.txt cond2.txt \\
                -durations 2.0 5.0 \\
                -tr 2.0 \\
                -prefix subject01

With HRF optimization:
    3dRidgefast -input run*.nii.gz \\
                -onsets cond1.txt cond2.txt \\
                -durations 2.0 5.0 \\
                -tr 2.0 \\
                -hrf_opt output/hrfopt_prefix \\
                -prefix subject01_ridge

With denoising:
    3dRidgefast -input run*.nii.gz \\
                -onsets cond1.txt cond2.txt \\
                -durations 2.0 5.0 \\
                -tr 2.0 \\
                -denoise output/denoise_prefix \\
                -prefix subject01_ridge

For help:
    3dRidgefast -help
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

# Import fastfuncstuff modules
try:
    from fastfuncstuff.cli_utils import (
        LoadResult,
        add_bids_events_args,
        add_cv_metric_arg,
        add_cv_strategy_arg,
        add_device_arg,
        add_hrf_library_args,
        add_load_threads_arg,
        add_microtime_offset_arg,
        add_noise_ceiling_args,
        add_ortvec_arguments,
        add_paired_surface_args,
        add_round_onsets_arguments,
        add_trim_args,
        add_verbose_arg,
        apply_onset_rounding,
        apply_trim_to_timing,
        assemble_per_run_nuisance,
        bids_event_kwargs,
        build_nuisance_per_run,
        check_bids_event_args,
        collect_nuisance_blocks,
        compute_run_lengths,
        load_and_preprocess_runs,
        load_hrf_index_for_input,
        load_hrfopt_library,
        microtime_offset_bins,
        parse_cv_strategy,
        parse_prefix,
        preflight_check,
        resolve_microtime_dt,
        resolve_microtime_offset,
        resolve_polort,
        run_lengths_from_starts,
        save_4d_nifti,
        save_r2_ceiling_stack,
        save_volume_nifti,
        setup_device,
        spinner,
        trim_spec_from_args,
        validate_paired_surface_args,
    )
    from fastfuncstuff.design.stim_vec import (
        add_stim_vec_arguments,
        build_stim_vec_design,
        collect_stim_vec_blocks,
        recover_stim_vec_betas,
        residualize_stim_vecs,
        resolve_stim_vec_hrf,
        stim_vec_bucket_labels,
    )
    from fastfuncstuff.glm.ridge import (
        create_single_trial_design,
        fit_ridge_single_trial,
        load_noise_pcs,
    )
    from fastfuncstuff.utils import scale_to_percent_signal
except ImportError as e:
    print(f"ERROR: Could not import fastfuncstuff: {e}")
    print("Make sure fastfuncstuff is installed: pip install -e .")
    sys.exit(1)


def create_parser():
    """Create argument parser"""
    parser = FfsArgumentParser(
        description="3dRidgefast - GPU-accelerated ridge regression with single-trial estimation",
        formatter_class=FfsHelpFormatter,
        epilog="""
Examples:
  # Basic single-trial ridge regression
  3dRidgefast -input run1.nii.gz run2.nii.gz run3.nii.gz \\
              -onsets faces.txt houses.txt \\
              -durations 2.0 2.0 \\
              -tr 2.0 \\
              -prefix output/subject01

  # With HRF optimization (per-voxel HRFs)
  3dRidgefast -input run*.nii.gz \\
              -onsets stim1.txt stim2.txt \\
              -durations 1.5 3.0 \\
              -tr 2.5 \\
              -hrf_opt output/hrfopt \\
              -prefix output/ridge

  # With denoising (noise PC regression)
  3dRidgefast -input run*.nii.gz \\
              -onsets stim.txt \\
              -durations 2.0 \\
              -tr 2.0 \\
              -denoise output/denoise \\
              -prefix output/ridge

  # Full pipeline (HRF + denoising)
  3dRidgefast -input run*.nii.gz \\
              -onsets stim.txt \\
              -durations 2.0 \\
              -tr 2.0 \\
              -hrf_opt output/hrfopt \\
              -denoise output/denoise \\
              -ridge_fracs 0.05 1.0 0.05 \\
              -prefix output/ridge_full

  # Many conditions with grouped durations (20 conditions @ 3s, 40 @ 5s)
  3dRidgefast -input run*.nii.gz \\
              -onsets cond*.txt \\
              -durations 3,20 5,40 \\
              -tr 2.0 \\
              -prefix output/ridge_many

Notes:
  - Single-trial estimation: Each event gets its own beta estimate
  - Ridge fractions: Fraction of OLS coefficient norm to retain (1=OLS/no regularization, 0=maximum regularization)
  - CV strategy: Leave-one-run-out by default for fraction selection
  - Output: Single-trial beta maps, optimal ridge fraction map, R² maps
        """,
    )

    # Required arguments
    required = parser.add_argument_group("Required Arguments")
    required.add_argument(
        "-input",
        nargs="+",
        required=True,
        help="Input fMRI dataset(s). Multiple files = multiple runs.",
    )
    add_paired_surface_args(required)
    required.add_argument(
        "-onsets",
        nargs="+",
        required=False,
        default=None,
        help="Onset timing files (AFNI format). One file per condition. "
        "Mutually exclusive with -events.",
    )
    required.add_argument(
        "-durations",
        nargs="+",
        required=False,
        default=None,
        help="Stimulus durations in seconds. Single value, one per condition, or use 'value,count' "
        "format (e.g., '3,20 5,40' for 20 conditions with 3s, then 40 with 5s). "
        "Required when using -onsets; derived automatically from -events.",
    )

    # BIDS events options
    bids_opts = parser.add_argument_group("BIDS Events (alternative to -onsets/-durations)")
    add_bids_events_args(
        bids_opts,
        events_help="BIDS *_events.tsv files, one per run. Sorted by run number automatically. "
        "Mutually exclusive with -onsets.",
    )
    add_round_onsets_arguments(bids_opts, hyphen=False)
    bids_opts.add_argument(
        "-round_durations",
        type=int,
        default=None,
        metavar="PLACES",
        help="Round stimulus durations to PLACES decimal places.",
    )
    required.add_argument(
        "-tr",
        type=float,
        required=False,
        default=None,
        help="Repetition time (TR) in seconds. If not specified, read from NIfTI header.",
    )
    required.add_argument(
        "-prefix",
        required=True,
        help="Output file prefix (e.g., 'output/subject01')",
    )

    # Ridge regression options
    ridge_opts = parser.add_argument_group("Ridge Regression Options")
    ridge_opts.add_argument(
        "-ridge_fracs",
        type=float,
        nargs=3,
        default=[0.05, 1.0, 0.05],
        metavar=("START", "END", "STEP"),
        help="Ridge fractions to test: START END STEP (default: 0.05 1.0 0.05). "
        "Fraction = proportion of OLS coefficient norm to retain (1=no regularization, 0=maximum).",
    )
    add_cv_strategy_arg(ridge_opts)
    ridge_opts.add_argument(
        "-autoscale",
        action="store_true",
        default=True,
        help="Apply GLMsingle-style post-hoc scaling to undo ridge shrinkage bias (default: True). "
        "Recommended to keep enabled.",
    )
    ridge_opts.add_argument(
        "-no_autoscale",
        action="store_false",
        dest="autoscale",
        help="Disable autoscaling (keep ridge-regularized betas as-is).",
    )
    ridge_opts.add_argument(
        "-single_trials",
        "-single-trials",
        action="store_true",
        help="Use beta-space cross-validation (GLMsingle-style). "
        "Fits single-trial model once on all data, evaluates R² on "
        "condition-averaged vs individual trial betas across folds. "
        "Replaces timeseries CV with beta-space CV.",
    )
    add_cv_metric_arg(ridge_opts, dest="metric", default="sse")
    ridge_opts.add_argument(
        "-zscore_by_run",
        action="store_true",
        default=True,
        help="Z-score betas per run before CV using OLS normalization stats "
        "(GLMsingle default; on unless -no_zscore_by_run). Only applies with "
        "-single_trials.",
    )
    ridge_opts.add_argument(
        "-no_zscore_by_run",
        action="store_false",
        dest="zscore_by_run",
        help="Score the raw single-trial betas, keeping between-run amplitude shifts.",
    )
    ridge_opts.add_argument(
        "-temporal_similarity_voxels",
        type=int,
        default=2000,
        metavar="N",
        help="Write {prefix}_temporal_similarity.png/.tsv: trial-by-trial correlation of\n"
        "beta maps in presentation order, OLS vs the final ridge betas (GLMsingle\n"
        "Fig. 5), plus correlation by trials-apart. Uses the N voxels with the best\n"
        "beta-space CV score averaged over OLS and the chosen fraction, so neither\n"
        "version picks its own voxels. 0 disables. Only applies with -single_trials.",
    )
    add_noise_ceiling_args(
        ridge_opts,
        stage_note="ffs_ridge scores in beta space, so 'auto' resolves to "
        "'ncsnr' -- which needs conditions that repeat across runs, not "
        "repeated runs.",
    )

    # Integration options
    integ_opts = parser.add_argument_group("Integration Options")
    integ_opts.add_argument(
        "-hrf_opt",
        "-hrfopt_prefix",
        dest="hrf_opt",
        type=str,
        default=None,
        help="ffs_hrfopt output prefix. Loads {prefix}_hrf_index.nii.gz (.shape.gii for\n"
        "surface input; both when paired) and the {prefix}_hrf_library.pt the indices\n"
        "point into. -hrfopt_prefix is a synonym, as in ffs_reml.",
    )
    integ_opts.add_argument(
        "-denoise",
        type=str,
        default=None,
        help="Denoisefast output prefix. Loads {prefix}_noise_pcs.xmat.1D as nuisance regressors.",
    )
    add_hrf_library_args(
        integ_opts,
        impulse_note="Used when per-voxel HRF indices are loaded via -hrf_opt.",
        raw_note=("Match whichever form ffs_hrfopt used to produce the\nindices you are loading."),
    )

    # Processing options
    proc_opts = parser.add_argument_group("Processing Options")
    add_ortvec_arguments(proc_opts)
    add_stim_vec_arguments(proc_opts)
    proc_opts.add_argument(
        "-stim_vec_ridge",
        "-stim-vec-ridge",
        dest="stim_vec_ridge",
        choices=["unpenalized", "penalized"],
        default="unpenalized",
        help=(
            "How stim vectors enter the ridge fit. 'unpenalized' (default) fits them "
            "at full strength alongside the shrunk trial regressors, so a background "
            "soaks up all of its variance and leaves the trial betas clean; "
            "'penalized' puts them in the shrunk block with the trials. Only applies "
            "with -single_trials."
        ),
    )
    proc_opts.add_argument(
        "-mask",
        type=str,
        default=None,
        help="Brain mask (AFNI or NIfTI format). If not provided, all voxels are used.",
    )
    proc_opts.add_argument(
        "-polort",
        type=int,
        default=None,
        help=(
            "Legendre drift order, the same for every run. Default: per run, "
            "1 + floor(run_seconds / 150) for each run in its own block."
        ),
    )
    proc_opts.add_argument(
        "-microtime_dt",
        type=float,
        default=0.1,
        help="Microtime resolution for non-TR-locked onsets (seconds, default: 0.1)",
    )
    proc_opts.add_argument(
        "-hrf_model",
        type=str,
        default="spmg1",
        help="HRF model: 'spmg1' (default), 'spmg2', 'spmg3', 'glmsingle'. "
        "SPMG2 = canonical + temporal derivative (2 basis per trial). "
        "SPMG3 = canonical + time + dispersion derivatives (3 basis per trial). "
        "NOTE: FIR/TENT not supported in single-trial mode - use 3dDenoisefast instead.",
    )
    add_microtime_offset_arg(proc_opts)
    add_device_arg(proc_opts)
    proc_opts.add_argument(
        "-chunk_size",
        type=int,
        default=0,
        help="Voxels per chunk for processing. 0 = auto-detect based on available memory (default)",
    )
    add_load_threads_arg(proc_opts)
    add_trim_args(proc_opts)
    add_verbose_arg(proc_opts, default=0)
    proc_opts.add_argument(
        "-dry_run",
        action="store_true",
        help="Fast testing mode: load only first run, generate synthetic data for rest. "
        "Results are nonsensical but pipeline runs quickly for testing.",
    )
    proc_opts.add_argument(
        "-do_scale",
        action="store_true",
        help="Scale each voxel per run to mean=100 (percent signal change units). "
        "Values are clipped to max 200 (100%% increase from mean). "
        "Violation locations are saved to {prefix}_scale_violations.nii.gz",
    )

    return parser


def main():
    """Main entry point"""
    parser = create_parser()
    args = parser.parse_args()

    pfx = parse_prefix(args.prefix)
    args.prefix = pfx.stem  # overwrite with clean stem
    _nii_ext = pfx.nifti_ext

    print("=" * 70)
    print("3dRidgefast - Ridge regression with single-trial estimation")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # ========================================================================
    # 1. Parse onset metadata (fail-fast, before slow data loading)
    # ========================================================================
    input_files = args.input
    n_runs = len(input_files)
    validate_paired_surface_args(parser, args, n_runs)

    # Validate onset/events mutual exclusivity
    _has_onsets = bool(args.onsets)
    _has_events = bool(args.events)
    if _has_onsets and _has_events:
        print("ERROR: Specify only one of -onsets/-durations or -events")
        sys.exit(1)
    if not _has_onsets and not _has_events:
        print("ERROR: Must specify one of -onsets/-durations or -events")
        sys.exit(1)
    check_bids_event_args(args, has_events=_has_events)
    if _has_onsets and args.durations is None:
        print("ERROR: -durations is required when using -onsets")
        sys.exit(1)

    from fastfuncstuff.cli_utils import parse_timing_spec

    print("Parsing onset metadata...")
    try:
        timing = parse_timing_spec(
            events=args.events,
            onsets=args.onsets,
            durations_arg=args.durations,
            n_runs=n_runs,
            **bids_event_kwargs(args),
            round_durations=args.round_durations,
            input_files=input_files,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    all_onsets = timing.all_onsets
    durations = timing.durations
    condition_labels = timing.condition_labels
    n_conditions = timing.n_conditions
    onset_files = timing.onset_files

    # Pre-flight checks (before slow data loading)
    preflight_check(
        input_files=input_files,
        onset_files=onset_files,
        hrf_opt_prefix=args.hrf_opt or None,
        denoise_prefix=args.denoise or None,
    )

    # ========================================================================
    # 2. Load data
    # ========================================================================
    print()
    device = setup_device(args.device)

    print(f"Device: {device}")
    print()

    # Load and preprocess data using unified utility
    # Note: do_scale=False here - scaling will be applied separately if requested
    # to maintain the existing behavior of showing scaling info separately
    paired = None
    if args.surface_input:
        from fastfuncstuff.io.paired import load_paired_runs

        paired = load_paired_runs(
            input_files,
            args.surface_input,
            tr=args.tr,
            volume_mask=args.mask,
            surface_mask=args.surface_mask,
            device=device,
            load_threads=args.load_threads,
            drop_first=args.drop_first,
            drop_last=args.drop_last,
        )
        # The pseudo-grid presents itself as an ordinary LoadResult, so nothing
        # below needs to know whether a location is a voxel or a vertex.
        load_result = paired.as_load_result
    else:
        load_result: LoadResult = load_and_preprocess_runs(
            input_files=input_files,
            tr=args.tr,
            mask_file=args.mask,
            blur_fwhm=None,  # No blur in 3dRidgefast
            do_scale=False,
            device=device,
            force_cpu=False,  # 3dRidgefast always loads to GPU
            dry_run=args.dry_run,
            verbose=True,
            load_threads=args.load_threads,
            drop_first=args.drop_first,
            drop_last=args.drop_last,
        )

    # Modify prefix for dry run mode
    if args.dry_run:
        args.prefix = f"dry_run_{args.prefix}"

    from fastfuncstuff.io.gifti import surface_meta

    surface_input = paired is None and surface_meta(load_result.nifti_header) is not None
    if surface_input:
        if pfx.nifti_ext not in (".nii.gz", ".gii", ".shape.gii", ".func.gii"):
            raise ValueError("Surface input needs a .gii output prefix")
        _nii_ext = pfx.nifti_ext if pfx.nifti_ext.endswith(".gii") else ".shape.gii"
    elif pfx.nifti_ext.endswith(".gii"):
        raise ValueError("GIfTI output requires surface input")

    # Paired runs are one pseudo-grid whose header splits every saved map back
    # into its volume and surface files, so there is nothing to branch on here.
    run_starts = load_result.run_starts
    affine = load_result.affine
    data = load_result.data
    mask, mask_flat = load_result.mask, load_result.mask_flat
    volume_shape = load_result.volume_shape
    n_voxels = data.shape[0]
    n_timepoints = load_result.n_timepoints
    n_runs = load_result.n_runs

    # Update args.tr from header (consistent with hrfopt/denoise)
    if args.tr is None:
        args.tr = load_result.tr
        print(f"  TR from header: {args.tr}s")
    else:
        print(f"  TR (specified): {args.tr}s")

    # Every field is unpacked; drop the loader's handle so the full-volume
    # (n_voxels, n_timepoints) tensor has exactly one reference and any later
    # shrink of *data* can actually free the pre-mask copy.
    nifti_header = load_result.nifti_header
    del load_result
    args.microtime_dt = resolve_microtime_dt(args.tr, args.microtime_dt)
    try:
        args.microtime_offset = resolve_microtime_offset(
            args.microtime_offset, list(input_files), args.tr
        )
        microtime_onset_bin = microtime_offset_bins(
            args.microtime_offset, args.tr, args.microtime_dt
        )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    # Shift event timing to the retained window before anything else touches the
    # onsets (rounding below included) -- see design/trim.py.
    trim = trim_spec_from_args(args, tr=args.tr)
    apply_trim_to_timing(
        timing,
        trim,
        run_lengths_tr=run_lengths_from_starts(run_starts, n_timepoints),
        n_runs=n_runs,
    )
    all_onsets = timing.all_onsets

    # ========================================================================
    # 3. Apply onset rounding (TR now known)
    # ========================================================================
    print()
    all_onsets = apply_onset_rounding(
        args, all_onsets, args.tr, args.microtime_offset, verbose=True
    )

    # ========================================================================
    # 4. HRF model args and validation
    # ========================================================================
    print()
    from fastfuncstuff.cli_utils import parse_hrf_model_args, resolve_hrf_library_spec

    # Note: 3dRidgefast doesn't support FIR (use condition-level tools for that)
    # But it DOES support SPMG2/SPMG3 for single-trial with derivatives
    # A duration-convolved library carries the boxcar itself, so the design
    # must be built from impulses -- and that has to reach the design builder,
    # not just the onset construction (see cli_utils.resolve_hrf_library_spec).
    args.hrf_library, model_durations, _raw_library = resolve_hrf_library_spec(args, durations)

    hrf_info = parse_hrf_model_args(
        hrf_model_arg=args.hrf_model if hasattr(args, "hrf_model") else "spmg1",
        canonical_arg=None,  # 3dRidgefast doesn't have -canonical
        durations=model_durations,
        condition_labels=condition_labels,
        tr=args.tr,
    )

    hrf_model_name = hrf_info["hrf_model_name"]
    is_fir_model = hrf_info["is_fir_model"]
    n_basis = hrf_info["n_basis"]

    # Validate: FIR is incompatible with single-trial
    if is_fir_model:
        print("ERROR: FIR/TENT models are incompatible with single-trial estimation")
        print("  Use 3dDenoisefast or ffs_reml for FIR/TENT analysis")
        sys.exit(1)

    # SPMG2/SPMG3 with HRF library is incompatible (checked in create_single_trial_design)

    print()
    print("=" * 70)
    print(f"Validated: {len(all_onsets)} conditions, {len(durations)} durations")
    print("=" * 70)

    # Apply scaling if requested (maintaining existing behavior)
    scale_info = None
    violations_mask = None
    if args.do_scale:
        print()
        data, violations_mask, scale_info = scale_to_percent_signal(
            data,
            run_starts=run_starts,
            max_scale=200.0,
            verbose=True,
        )
        print(f"  Scaled {n_voxels:,} voxels to percent signal change")
        if violations_mask is not None:
            n_violations = violations_mask.any(dim=1).sum().item()
            print(f"  Clipping violations: {n_violations:,} voxels")

    print()

    # Load HRF indices if provided
    hrf_library = None
    hrf_indices = None
    if args.hrf_opt:
        print()
        print(f"Loading HRF optimization results from {args.hrf_opt}...")
        hrf_indices = load_hrf_index_for_input(args.hrf_opt, nifti_header, mask)
        print(f"  Loaded HRF indices: {hrf_indices.shape}")

        hrf_library, model_durations = load_hrfopt_library(
            args.hrf_opt,
            hrf_indices,
            microtime_dt=args.microtime_dt,
            device=device,
            library_path=args.hrf_library,
            model_durations=model_durations,
        )

    # Load noise PCs if provided
    noise_pcs = None
    if args.denoise:
        print()
        print(f"Loading denoising results from {args.denoise}...")

        # Try to load per-run files first (e.g., prefix_run01_selected_PCs.txt)
        # If that fails, try the Denoisefast format (prefix_noise_pcs.xmat.1D)
        try:
            from fastfuncstuff.utils import load_per_run_nuisance_files

            noise_pcs_np = load_per_run_nuisance_files(
                args.denoise, n_runs=n_runs, suffix="_selected_PCs.txt", verbose=True
            )

            # Convert numpy arrays to torch tensors
            noise_pcs = []
            for pcs_np in noise_pcs_np:
                if pcs_np is not None:
                    noise_pcs.append(torch.from_numpy(pcs_np).float())
                else:
                    noise_pcs.append(torch.zeros((0, 0), dtype=torch.float32))

            print(f"  Loaded per-run noise PCs from {args.denoise}")

        except (RuntimeError, FileNotFoundError):
            # Fall back to Denoisefast format (single file)
            print("  Per-run files not found, trying Denoisefast format...")
            noise_pc_file = f"{args.denoise}_noise_pcs.xmat.1D"
            noise_pcs = load_noise_pcs(noise_pc_file, run_starts, n_timepoints)
            print(f"  Loaded {noise_pcs[0].shape[1]} noise PCs per run")

    # -ortvec* blocks join the noise PCs as per-run extra nuisance, so both fit
    # paths (beta-space and timeseries CV) carry them without separate plumbing.
    nuisance_blocks = collect_nuisance_blocks(
        args, run_starts, n_timepoints, verbose=(args.verb >= 1), trim=trim
    )
    if nuisance_blocks:
        noise_pcs = assemble_per_run_nuisance(
            blocks=nuisance_blocks,
            run_starts=run_starts,
            n_timepoints=n_timepoints,
            polort=-1,
            device=torch.device("cpu"),
            noise_pcs=noise_pcs,
            verbose=(args.verb >= 1),
        ).per_run

    # Create single-trial design matrix
    print()
    print("Creating single-trial design matrix...")
    design_matrix, trial_labels, trial_condition_ids, trial_run_ids, condition_design = (
        create_single_trial_design(
            onsets_by_condition=all_onsets,
            durations=model_durations,
            run_starts=run_starts,
            tr=args.tr,
            n_timepoints=n_timepoints,
            hrf_library=hrf_library,
            hrf_index_per_voxel=hrf_indices,
            microtime_dt=args.microtime_dt,
            condition_labels=condition_labels,
            device=device,
            hrf_model_name=hrf_model_name,
            n_basis=n_basis,
            microtime_onset=microtime_onset_bin,
        )
    )

    # --- Continuous stimulus vectors (-stim_event_vec / -stim_vec) ---
    # Never split into trials: they describe a continuous input, so they ride
    # along as extra task columns and are dropped again before anything
    # trial-indexed sees the betas.
    stim_vec_blocks = collect_stim_vec_blocks(
        args, run_starts, n_timepoints, trim=trim, verbose=(args.verb >= 1)
    )
    stim_vec_labels = stim_vec_bucket_labels(stim_vec_blocks)
    if stim_vec_blocks and not args.single_trials:
        print(
            "ERROR: -stim_event_vec / -stim_vec need -single_trials in ffs_ridge. "
            "The timeseries-CV path folds nuisance in per run, which would give a "
            "shared stimulus vector one beta per run instead of one overall."
        )
        sys.exit(1)

    n_columns = len(trial_labels)
    n_condition_cols = condition_design.shape[1]
    # For SPMG1: n_columns = n_trials, n_condition_cols = n_conditions
    # For SPMG2: n_columns = n_trials * 2, n_condition_cols = n_conditions * 2
    # For SPMG3: n_columns = n_trials * 3, n_condition_cols = n_conditions * 3
    n_trials_actual = n_columns // n_basis
    n_conditions = n_condition_cols // n_basis

    print(f"  Total trials: {n_trials_actual}")
    print(f"  Total columns: {n_columns} ({n_trials_actual} trials × {n_basis} basis)")
    print(
        f"  Condition design: {n_condition_cols} columns ({n_conditions} conditions × {n_basis} basis)"
    )
    print(f"  Conditions: {n_conditions}")
    print(f"  Design shape: {design_matrix.shape}")

    # Parse ridge fractions
    frac_start, frac_end, frac_step = args.ridge_fracs
    fracs = np.arange(frac_start, frac_end + frac_step / 2, frac_step, dtype=np.float32)

    print()
    print("=" * 70)
    print("Ridge regression estimation")
    print("=" * 70)
    print()

    # When per-voxel HRFs are in play (-hrf_opt provided indices),
    # the timeseries-CV path can't process the resulting per-HRF
    # design tensor (shape (n_HRFs, n_t, n_trials)) and the only
    # sane storage avenue is the beta-space CV path (which groups
    # voxels by HRF index, processes each group with its own design
    # matrix, no per-voxel design materialisation).  Auto-enable it
    # rather than crashing on a non-obvious ValueError from
    # fit_ridge_single_trial.
    if hrf_indices is not None and not args.single_trials:
        print(
            "  NOTE: per-voxel HRF library detected (-hrf_opt provided "
            "hrf_indices); auto-enabling beta-space CV (-single_trials)."
        )
        args.single_trials = True

    if args.single_trials:
        # Ridge has no -cv_design escape hatch: the fraction regularizes
        # collinearity between adjacent trial regressors, which only exists in the
        # single-trial design, so it cannot be learned on a condition-level one.
        # All we can do is say out loud when the beta-space score is undefined.
        from fastfuncstuff.cli_utils import summarize_trial_repeats

        _repeats = summarize_trial_repeats(all_onsets)
        print(f"  Event repeat structure: {_repeats.describe()}")
        if _repeats.n_predictable_trials == 0:
            print(
                "  WARNING: no condition appears in more than one run, so every "
                "held-out trial's beta-space score is undefined and the selected "
                "fraction is arbitrary. Pass a single value to -ridge_fracs instead."
            )
        elif _repeats.predictable_fraction < 0.5:
            print(
                f"  WARNING: only {100 * _repeats.predictable_fraction:.0f}% of trials "
                "are predictable across runs; fraction selection rests on a thin subset."
            )

        # ========== SINGLE-TRIAL BETA-SPACE CV PATH ==========
        from fastfuncstuff.glm.outputs import save_single_trial_results
        from fastfuncstuff.glm.ridge import _fit_ridge_multiple_fracs
        from fastfuncstuff.glm.xval import (
            compute_r2_metric,
            generate_cv_splits,
            metric_higher_is_better,
            project_out_nuisance_per_run,
            single_trial_cv_helper,
        )

        print("Using beta-space cross-validation (GLMsingle-style)")
        print()

        # Build nuisance design (polynomials + noise PCs)
        # -polort N for every run, else each run's own automatic degree.
        polort = resolve_polort(
            args.polort, compute_run_lengths(run_starts, n_timepoints), args.tr, indent=""
        )

        # Build nuisance per run using shared utility
        nuisance_per_run = build_nuisance_per_run(
            run_starts=run_starts,
            n_timepoints=n_timepoints,
            polort=polort,
            device=device,
            noise_pcs=noise_pcs,
            verbose=False,
        )

        # Generate CV splits
        # -cv_strategy was previously parsed and then ignored here, so every
        # run was LORO whatever the user asked for.
        cv_splits = generate_cv_splits(n_runs, strategy=parse_cv_strategy(args.cv_strategy))
        cv_metric_token = "sse" if args.metric == "sse" else "r2"
        cv_metric_label = "SSE (lower=better)" if args.metric == "sse" else "R²"

        per_voxel_design = design_matrix.ndim == 3
        _hib = metric_higher_is_better(args.metric)
        # The last fraction is the OLS reference and stays out of the selection —
        # unless it is the only one, which is what the no-repeats warning advises.
        n_selectable = max(len(fracs) - 1, 1)
        similarity_tracker = None
        if args.temporal_similarity_voxels > 0 and n_basis == 1:
            from fastfuncstuff.glm.temporal_similarity import TopVoxelTracker

            similarity_tracker = TopVoxelTracker(args.temporal_similarity_voxels, _hib)

        def _vec_design_for(hrf_kernel=None):
            """Stim vector columns convolved with one HRF (None = the design's)."""
            if hrf_kernel is not None:
                bases = hrf_kernel.reshape(1, -1)
            else:
                bases, _note = resolve_stim_vec_hrf(
                    hrf_model_name,
                    is_fir_model=False,
                    n_basis=n_basis,
                    microtime_dt=args.microtime_dt,
                    device=device,
                )
            vec, _labels, _groups = build_stim_vec_design(
                stim_vec_blocks,
                n_timepoints=n_timepoints,
                tr=args.tr,
                microtime_dt=args.microtime_dt,
                hrf_bases=bases,
                run_starts=run_starts,
                device=device,
                microtime_onset=microtime_onset_bin,
            )
            return vec

        # In penalized mode the vectors join the shrunk design up front; in
        # unpenalized mode they are held back and projected out instead (exactly
        # equivalent to fitting them jointly without a penalty -- Frisch-Waugh).
        penalize_vecs = stim_vec_blocks and args.stim_vec_ridge == "penalized"
        n_trial_cols = int(design_matrix.shape[-1])
        stim_vec_betas = None
        if penalize_vecs:
            if per_voxel_design:
                assert hrf_indices is not None
                design_matrix = torch.stack(
                    [
                        torch.cat([design_matrix[h], _vec_design_for(hrf_library[h])], dim=1)
                        for h in range(design_matrix.shape[0])
                    ],
                    dim=0,
                )
            else:
                design_matrix = torch.cat([design_matrix, _vec_design_for()], dim=1)
            print(f"  Stim vectors penalized with the trials (+{len(stim_vec_labels)} columns)")

        if not per_voxel_design:
            # ---- Standard path: single design for all voxels ----
            print("Projecting nuisance from data and design...")
            # data_clean returned on CPU for large datasets (project_out_nuisance_per_run
            # allocates output on "cpu" when chunking is needed, see xval.py:211)
            _unpenalized = bool(stim_vec_blocks) and not penalize_vecs
            _proj_design = (
                torch.cat([design_matrix, _vec_design_for()], dim=1)
                if _unpenalized
                else design_matrix
            )
            data_clean, design_clean = project_out_nuisance_per_run(
                data, _proj_design, nuisance_per_run, run_starts, device=device
            )
            _vec_q = None
            if _unpenalized:
                # Stage two: remove the (already nuisance-residualized) vectors
                # globally. Composed with stage one this is the residual of a
                # joint regression on [nuisance | stim vectors], so the ridge fit
                # below returns the joint model's trial betas with the vectors
                # entering unpenalized.
                design_clean, vec_clean = (
                    design_clean[:, :n_trial_cols],
                    design_clean[:, n_trial_cols:],
                )
                # Keep the stage-one (nuisance-only) data AND design: the
                # back-substitution below needs the design *before* the vectors
                # were projected out of it, or the b-dependent term vanishes.
                _data_pre_vec = data_clean
                _design_pre_vec = design_clean
                data_clean, design_clean, _vec_q, _vec_r = residualize_stim_vecs(
                    data_clean,
                    design_clean,
                    vec_clean,
                    device=device,
                    chunk_size=args.chunk_size if args.chunk_size > 0 else None,
                )
                print(f"  Stim vectors fit unpenalized ({len(stim_vec_labels)} column(s))")

            # Pre-move design to device once (small: n_timepoints × n_trials)
            design_clean_dev = design_clean.to(device)

            # Allocate output accumulators on CPU
            n_cols = design_clean.shape[1]
            final_betas = torch.zeros(n_voxels, n_cols)  # CPU
            xval_r2 = torch.zeros(n_voxels)  # CPU
            full_r2 = torch.zeros(n_voxels)  # CPU
            optimal_fracs = torch.zeros(n_voxels)  # CPU
            r2_by_frac = torch.zeros(n_voxels, len(fracs))  # CPU

            # Auto-detect chunk size if not specified
            if args.chunk_size <= 0:
                from fastfuncstuff.memory import estimate_chunk_size

                args.chunk_size = estimate_chunk_size(
                    n_voxels=n_voxels,
                    n_timepoints=n_timepoints,
                    n_regressors=n_cols,
                    device=device,
                    operation="ridge",
                    verbose=args.verb >= 1,
                )

            n_chunks = (n_voxels + args.chunk_size - 1) // args.chunk_size
            print(
                f"Fitting ridge + beta CV in {n_chunks} voxel chunks "
                f"({args.chunk_size:,} voxels/chunk)..."
            )

            fracs_t = torch.from_numpy(fracs)  # CPU tensor for indexing CPU optimal_fracs

            for c0 in range(0, n_voxels, args.chunk_size):
                c1 = min(c0 + args.chunk_size, n_voxels)
                chunk = c1 - c0

                # data_chunk is on CPU; _fit_ridge_multiple_fracs will stream it to device
                data_chunk = data_clean[c0:c1]  # (chunk, n_timepoints)

                # Fit ridge for all fracs for this voxel chunk
                # chunk is already small — use single-pass (no inner chunking)
                chunk_coefs = _fit_ridge_multiple_fracs(
                    design_clean_dev, data_chunk.T, fracs, device, chunk_size=None
                )
                # chunk_coefs: (n_cols, n_fracs, chunk) on device

                # Beta-space CV for this chunk (all fracs in one pass).
                # GLMsingle pattern: score every variant's condition-average
                # train betas against OLS (frac=1, last index) test betas.
                # This gives a meaningful amplitude signal: high-frac betas
                # ≈ OLS betas for high-SNR voxels, shrunken-to-zero for low-SNR.
                # Then exclude frac=1.0 from selection (always regularise a bit).
                chunk_betas_all = chunk_coefs.permute(1, 2, 0)  # (n_fracs, chunk, n_cols)
                # Beta-space CV is indexed by trial, so any penalized stim
                # vector columns must not reach it.
                chunk_betas_all = chunk_betas_all[:, :, :n_trial_cols]
                n_fracs = len(fracs)
                xval = single_trial_cv_helper(
                    chunk_betas_all,
                    trial_condition_ids,
                    trial_run_ids,
                    cv_splits,
                    metric=args.metric,
                    zscore_by_run=args.zscore_by_run,
                    reference_variant_idx=n_fracs - 1,  # OLS (frac=1.0) sets z-score scale
                    test_variant_idx=n_fracs - 1,
                    device=device,
                    chunk_size=None,
                    verbose=False,
                )
                chunk_r2_frac = xval["r2"].T  # (chunk, n_fracs) on device

                # Select best frac excluding frac=1.0 (last column) — GLMsingle pattern
                # For SSE (GLMsingle "badness"), minimize; for R² metrics, maximize
                _hib = metric_higher_is_better(args.metric)
                if _hib:
                    chunk_xval, chunk_best_idx = chunk_r2_frac[:, :n_selectable].max(dim=1)
                else:
                    chunk_xval, chunk_best_idx = chunk_r2_frac[:, :n_selectable].min(dim=1)
                xval_r2[c0:c1] = chunk_xval.cpu()
                r2_by_frac[c0:c1] = chunk_r2_frac.cpu()
                if similarity_tracker is not None:
                    similarity_tracker.add(
                        (chunk_r2_frac[:, -1] + chunk_xval) / 2,
                        torch.arange(c0, c1),
                        chunk_betas_all[-1],
                    )
                optimal_fracs[c0:c1] = fracs_t[chunk_best_idx.cpu()]

                # Extract final betas at optimal fraction for this chunk
                vox_idx = torch.arange(chunk, device=device)
                chunk_final = chunk_coefs[:, chunk_best_idx, vox_idx].T  # (chunk, n_cols)
                del chunk_coefs

                # Apply autoscale if requested
                if args.autoscale:
                    data_chunk_dev = data_chunk.to(device)
                    predicted = chunk_final @ design_clean_dev.T
                    numer = (data_chunk_dev * predicted).sum(dim=1)
                    denom = (predicted * predicted).sum(dim=1) + 1e-10
                    chunk_final = chunk_final * (numer / denom).unsqueeze(1)

                final_betas[c0:c1] = chunk_final.cpu()

            # Compute full-model R²: COD of task prediction vs nuisance-projected data.
            # Both data_clean and design_clean_dev are nuisance-projected, so this
            # measures task-explained variance — the same quantity GLMsingle reports.
            print("Computing full-model R²...")
            for c0 in range(0, n_voxels, args.chunk_size):
                c1 = min(c0 + args.chunk_size, n_voxels)
                betas_chunk = final_betas[c0:c1].to(device)  # (chunk, n_cols)
                data_chunk = data_clean[c0:c1].to(device)  # (chunk, n_tp)
                predicted = betas_chunk @ design_clean_dev.T  # (chunk, n_tp)
                full_r2[c0:c1] = compute_r2_metric(data_chunk, predicted, metric="cod").cpu()

            if _vec_q is not None:
                # Back-substitute the other half of the Frisch-Waugh split, so
                # the background is reported and not merely absorbed.
                stim_vec_betas = recover_stim_vec_betas(
                    _data_pre_vec,
                    _design_pre_vec,
                    final_betas,
                    _vec_q,
                    _vec_r,
                    chunk_size=args.chunk_size if args.chunk_size > 0 else None,
                )
                del _data_pre_vec, _design_pre_vec

            if penalize_vecs:
                stim_vec_betas = final_betas[:, n_trial_cols:].cpu()
                final_betas = final_betas[:, :n_trial_cols]

            # Move summary stats to device for downstream printing / saving
            xval_r2 = xval_r2.to(device)
            full_r2 = full_r2.to(device)
            optimal_fracs = optimal_fracs.to(device)
            r2_by_frac = r2_by_frac.to(device)
            final_betas = final_betas.to(device)

        else:
            # ---- Per-voxel HRF path: group by unique design ----
            # design_matrix is (n_unique_hrfs, n_timepoints, n_trials)
            assert hrf_indices is not None, "hrf_indices required for per-voxel designs"
            unique_hrfs = torch.unique(hrf_indices).tolist()
            print(f"Per-voxel HRF mode: {len(unique_hrfs)} unique HRFs")

            # Allocate outputs. Under -stim_vec_ridge penalized the design is
            # wider than the trial count; the vector columns are split off again
            # once the fit is done.
            final_betas = torch.zeros(n_voxels, int(design_matrix.shape[-1]), device=device)
            xval_r2 = torch.zeros(n_voxels, device=device)
            full_r2 = torch.zeros(n_voxels, device=device)
            optimal_fracs = torch.zeros(n_voxels, device=device)
            r2_by_frac = torch.zeros(n_voxels, len(fracs), device=device)

            # Auto-detect chunk size if not specified
            if args.chunk_size <= 0:
                from fastfuncstuff.memory import estimate_chunk_size

                args.chunk_size = estimate_chunk_size(
                    n_voxels=n_voxels,
                    n_timepoints=n_timepoints,
                    n_regressors=n_columns,
                    device=device,
                    operation="ridge",
                    verbose=args.verb >= 1,
                )

            # Project nuisance from data once (shared across HRF groups)
            # Use a dummy 2D design just to get projected data
            dummy_design = design_matrix[0]  # (n_timepoints, n_trials)
            data_clean, _ = project_out_nuisance_per_run(
                data, dummy_design, nuisance_per_run, run_starts, device=device
            )

            fracs_dev = torch.from_numpy(fracs).to(device)  # for GPU indexing in per-voxel path

            for hrf_idx in unique_hrfs:
                voxel_mask_cpu = hrf_indices == hrf_idx  # CPU mask for indexing CPU data_clean
                group_voxel_indices = torch.where(voxel_mask_cpu)[
                    0
                ]  # Linear indices of voxels in this group
                n_group = len(group_voxel_indices)
                print(f"  HRF {hrf_idx}: {n_group:,} voxels")

                # Get this group's 2D design and project nuisance
                group_design_2d = design_matrix[hrf_idx]  # (n_timepoints, n_trials)
                _group_unpenalized = bool(stim_vec_blocks) and not penalize_vecs
                _group_proj_design = (
                    torch.cat([group_design_2d, _vec_design_for(hrf_library[hrf_idx])], dim=1)
                    if _group_unpenalized
                    else group_design_2d
                )
                _, design_clean_group = project_out_nuisance_per_run(
                    data[:1],  # minimal data, we only need the projected design
                    _group_proj_design,
                    nuisance_per_run,
                    run_starts,
                    device=device,
                )
                _group_q = None
                if _group_unpenalized:
                    # Same two-stage split as the shared-design path, but this
                    # group's vectors carry this group's HRF, so the projection
                    # has to happen per group rather than once on data_clean.
                    _group_vec_clean = design_clean_group[:, n_trial_cols:]
                    design_clean_group = design_clean_group[:, :n_trial_cols]
                    _group_design_pre_vec = design_clean_group
                    _group_q, _group_r = plinalg.qr(_group_vec_clean.to(device).float())
                    design_clean_group = design_clean_group - _group_q @ (
                        _group_q.T @ design_clean_group
                    )

                # Process this HRF group in chunks to avoid OOM on large groups
                for gc0 in range(0, n_group, args.chunk_size):
                    gc1 = min(gc0 + args.chunk_size, n_group)
                    chunk_size_actual = gc1 - gc0

                    # Linear voxel indices for this chunk — use directly, no 167k-element
                    # bool mask clone/zero/scatter/transfer needed
                    chunk_voxel_idx = group_voxel_indices[gc0:gc1]  # CPU, (chunk,)
                    chunk_voxel_idx_dev = chunk_voxel_idx.to(device)  # GPU, small

                    # Extract data using integer indexing
                    chunk_data_clean = data_clean[chunk_voxel_idx]  # (chunk, n_timepoints)
                    _chunk_pre_vec = None
                    if _group_q is not None:
                        _chunk_pre_vec = chunk_data_clean.to(device)
                        chunk_data_clean = (
                            _chunk_pre_vec.T - _group_q @ (_group_q.T @ _chunk_pre_vec.T)
                        ).T

                    # Fit ridge for all fractions
                    chunk_coefs = _fit_ridge_multiple_fracs(
                        design_clean_group, chunk_data_clean.T, fracs, device
                    )
                    # chunk_coefs: (n_trials, n_fracs, chunk)

                    # Batch beta-space CV across all fractions.
                    # GLMsingle pattern: score against OLS (frac=1, last index)
                    # test betas, then exclude frac=1.0 from selection.
                    all_chunk_betas = chunk_coefs.permute(1, 2, 0)  # (n_fracs, chunk, n_trials)
                    all_chunk_betas = all_chunk_betas[:, :, :n_trial_cols]
                    n_fracs_pv = len(fracs)
                    xval = single_trial_cv_helper(
                        all_chunk_betas,
                        trial_condition_ids,
                        trial_run_ids,
                        cv_splits,
                        metric=args.metric,
                        zscore_by_run=args.zscore_by_run,
                        reference_variant_idx=n_fracs_pv - 1,
                        test_variant_idx=n_fracs_pv - 1,
                        device=device,
                        verbose=False,
                    )
                    r2_chunk = xval["r2"].T.to(device)  # (chunk, n_fracs)
                    r2_by_frac[chunk_voxel_idx_dev] = r2_chunk

                    # Select best frac excluding frac=1.0 (last column)
                    # Use r2_chunk directly — avoids reading back from r2_by_frac
                    # SSE: minimize; R² metrics: maximize
                    if _hib:
                        chunk_r2, chunk_best_idx = r2_chunk[:, :n_selectable].max(dim=1)
                    else:
                        chunk_r2, chunk_best_idx = r2_chunk[:, :n_selectable].min(dim=1)
                    xval_r2[chunk_voxel_idx_dev] = chunk_r2
                    optimal_fracs[chunk_voxel_idx_dev] = fracs_dev[chunk_best_idx]
                    if similarity_tracker is not None:
                        similarity_tracker.add(
                            (r2_chunk[:, -1] + chunk_r2) / 2,
                            chunk_voxel_idx,
                            all_chunk_betas[-1],
                        )

                    # Extract final betas at optimal fraction
                    chunk_voxel_range = torch.arange(chunk_size_actual, device=device)
                    chunk_final_betas = chunk_coefs[:, chunk_best_idx, chunk_voxel_range].T

                    # Autoscale if requested
                    if args.autoscale:
                        predicted = chunk_final_betas @ design_clean_group.T
                        numer = (chunk_data_clean.to(device) * predicted).sum(dim=1)
                        denom = (predicted * predicted).sum(dim=1) + 1e-10
                        scale_factors = numer / denom
                        chunk_final_betas *= scale_factors.unsqueeze(1)

                    final_betas[chunk_voxel_idx_dev] = chunk_final_betas
                    if _group_q is not None:
                        if stim_vec_betas is None:
                            stim_vec_betas = torch.zeros(n_voxels, _group_q.shape[1], device="cpu")
                        _resid = _chunk_pre_vec - chunk_final_betas @ _group_design_pre_vec.T
                        stim_vec_betas[chunk_voxel_idx] = plinalg.solve_triangular(
                            _group_r, _group_q.T @ _resid.T, upper=True
                        ).T.cpu()

                    # Full-model R²: task variance explained after nuisance projection
                    predicted_full = chunk_final_betas @ design_clean_group.T  # (chunk, n_tp)
                    full_r2[chunk_voxel_idx_dev] = compute_r2_metric(
                        chunk_data_clean.to(device), predicted_full, metric="cod"
                    )
                    del predicted_full

                    # Cleanup
                    del chunk_coefs, chunk_final_betas, chunk_data_clean

            if penalize_vecs:
                stim_vec_betas = final_betas[:, n_trial_cols:].cpu()
                final_betas = final_betas[:, :n_trial_cols]

        print()
        print(
            f"Beta-space CV {cv_metric_label}:  mean={xval_r2.mean():.4f}, median={xval_r2.median():.4f}"
        )
        print(f"Full-model R²:     mean={full_r2.mean():.4f}, median={full_r2.median():.4f}")

    else:
        # ========== EXISTING TIMESERIES CV PATH (unchanged) ==========
        results = fit_ridge_single_trial(
            data=data,
            design_matrix=design_matrix,
            run_starts=run_starts,
            tr=args.tr,
            trial_condition_ids=trial_condition_ids,
            condition_design=condition_design,
            fracs=fracs,
            nuisance=noise_pcs,
            # Resolved here, not left to the fitter, whose None means "no drift"
            # whenever noise PCs are supplied — the beta-space path above
            # always models drift, so this one should too.
            polort=resolve_polort(
                args.polort, compute_run_lengths(run_starts, n_timepoints), args.tr, indent=""
            ),
            trial_labels=trial_labels,
            autoscale=args.autoscale,
            chunk_size=args.chunk_size if args.chunk_size > 0 else None,
            device=device,
            verbose=args.verb >= 1,
        )

    # Save outputs
    print()
    print("Saving outputs...")
    if paired is not None:
        print(f"  Each map below is written as *_volume{_nii_ext} and *_surface.shape.gii")
    output_prefix = Path(args.prefix)
    output_dir = output_prefix.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get volume shape and affine for saving
    vol_shape = volume_shape
    # affine is already extracted from load_result

    # Companion table describing every single-trial volume (both output paths below
    # write one volume per trial, in the design's chronological order).
    from fastfuncstuff.design.trial_table import write_single_trial_event_table

    write_single_trial_event_table(
        args.prefix,
        args.events,
        run_starts,
        args.tr,
        **bids_event_kwargs(args),
        n_runs=n_runs,
        n_basis=n_basis,
    )

    if args.single_trials:
        # ========== SINGLE-TRIAL OUTPUT MODE ==========
        # Use save_single_trial_results for single-trial mode
        voxel_mask_tensor = torch.from_numpy(mask_flat) if mask is not None else None

        with spinner("Writing single-trial results"):
            save_single_trial_results(
                betas=final_betas,
                xval_r2=xval_r2,
                trial_labels=trial_labels,
                trial_condition_ids=trial_condition_ids,
                trial_run_ids=trial_run_ids,
                condition_labels=condition_labels,
                output_prefix=str(args.prefix),
                volume_shape=vol_shape,
                affine=affine,
                voxel_mask=voxel_mask_tensor,
                xval_metric_name=cv_metric_token,
                nifti_header=nifti_header,
                nii_ext=_nii_ext,
            )

        # Also save ridge-specific outputs
        voxel_mask_np = mask_flat if mask is not None else None
        if stim_vec_betas is not None:
            # The background is modelled, so report it: one sub-brick per stim
            # vector column, beside the trial betas rather than inside them.
            save_4d_nifti(
                stim_vec_betas,
                f"{args.prefix}_stim_vec_betas{_nii_ext}",
                vol_shape,
                affine,
                voxel_mask_np,
                header=nifti_header,
            )
            print(f"  {args.prefix}_stim_vec_betas{_nii_ext}  ({', '.join(stim_vec_labels)})")
        save_volume_nifti(
            full_r2,
            f"{args.prefix}_single_trial_full_r2{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_single_trial_full_r2{_nii_ext}")
        save_volume_nifti(
            optimal_fracs,
            f"{args.prefix}_optimal_frac{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_optimal_frac{_nii_ext}")
        if similarity_tracker is not None and similarity_tracker.ols is not None:
            from fastfuncstuff.glm.outputs import extract_onset_times_from_design
            from fastfuncstuff.glm.temporal_similarity import (
                plot_temporal_similarity,
                temporal_similarity,
                write_temporal_similarity_tsv,
            )

            _design_2d = design_matrix if design_matrix.ndim == 2 else design_matrix[0]
            _onsets = extract_onset_times_from_design(
                _design_2d[:, :n_trial_cols].cpu().numpy(), list(range(n_trial_cols))
            )
            _order = np.lexsort((_onsets, trial_run_ids.cpu().numpy()))
            _idx = similarity_tracker.index
            _runs = trial_run_ids.cpu().numpy()
            _sel_fracs = optimal_fracs.cpu()[_idx]
            _ridge_name = (
                f"ridge ({args.metric}-selected, median frac {float(_sel_fracs.median()):.2f})"
            )
            _sim = {
                f"OLS (frac {fracs[-1]:g})": temporal_similarity(
                    similarity_tracker.ols.numpy(), _runs, _order
                ),
                _ridge_name: temporal_similarity(
                    final_betas[_idx.to(final_betas.device)].cpu().numpy(), _runs, _order
                ),
            }
            write_temporal_similarity_tsv(f"{args.prefix}_temporal_similarity.tsv", _sim)
            plot_temporal_similarity(
                f"{args.prefix}_temporal_similarity.png",
                _sim,
                f"{len(_idx):,} voxels with the best beta-space CV {args.metric} "
                "(mean of OLS and chosen fraction)",
            )
            print(f"  {args.prefix}_temporal_similarity.png / .tsv")
            for _name, _r in _sim.items():
                print(
                    f"    {_name}: 1 apart {_r.lag_mean[0]:+.3f}, 2 apart {_r.lag_mean[1]:+.3f}, "
                    f"between runs {_r.between_run_mean:+.3f}"
                )
        save_4d_nifti(
            r2_by_frac,
            f"{args.prefix}_{cv_metric_token}_by_frac{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_{cv_metric_token}_by_frac{_nii_ext}")

        if args.noise_ceiling in ("auto", "ncsnr"):
            from fastfuncstuff.stats.noise_ceiling import beta_space_ceiling

            ceiling = beta_space_ceiling(
                betas=final_betas.cpu(),
                condition_ids=trial_condition_ids.cpu(),
                run_ids=trial_run_ids.cpu(),
                cv_splits=cv_splits,
                xval_r2=xval_r2.cpu(),
                # Match the CV's own normalisation, or run-level variance sits
                # in the ceiling's denominator but not the R2's.
                zscore_by_run=args.zscore_by_run and args.metric != "sse",
                metric=args.metric,
            )
            print()
            print(
                f"Noise ceiling (beta space, m={ceiling.n_train_repeats:.1f} "
                "training trials/condition):"
            )
            print(f"  {ceiling.result.summarize(ceiling.explainable)}")
            for note in ceiling.result.notes:
                print(f"  NOTE: {note}")

            if ceiling.result.n_usable:
                # Stacked onto the very R2 the ceiling was built from, not onto
                # whichever map has the closest filename.
                path = save_r2_ceiling_stack(
                    [
                        (xval_r2, "xval_R2"),
                        (ceiling.result.ceiling, "noise_ceiling"),
                        (ceiling.explainable, "explainable_R2"),
                        (ceiling.ncsnr_map, "ncsnr"),
                    ],
                    f"{args.prefix}_xval_r2{_nii_ext}",
                    vol_shape,
                    affine,
                    voxel_mask_np,
                    header=nifti_header,
                )
                print(f"  {path}")
                if ceiling.explainable_withheld_because:
                    print(f"  (no explainable_R2: {ceiling.explainable_withheld_because})")

    else:
        # ========== EXISTING OUTPUT MODE ==========
        voxel_mask_np = mask_flat if mask is not None else None

        # Save R² maps and optimal fractions
        save_volume_nifti(
            results.r2_initial,
            f"{args.prefix}_r2_initial{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_r2_initial{_nii_ext}")
        save_volume_nifti(
            results.r2,
            f"{args.prefix}_r2{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_r2{_nii_ext}")
        save_volume_nifti(
            results.xval_r2,
            f"{args.prefix}_xval_r2{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_xval_r2{_nii_ext}")
        save_volume_nifti(
            results.optimal_fracs,
            f"{args.prefix}_optimal_frac{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_optimal_frac{_nii_ext}")

        # Save single-trial betas (4D file)
        save_4d_nifti(
            results.betas_single_trial,
            f"{args.prefix}_betas_single_trial{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_betas_single_trial{_nii_ext}")

        # Save trial labels text file
        trial_labels_file = f"{args.prefix}_trial_labels.txt"
        with open(trial_labels_file, "w") as f:
            for label in results.trial_labels:
                f.write(f"{label}\n")
        print(f"  {trial_labels_file}")

        # Compute and save mean condition betas (average single-trial betas within each condition)
        print()
        print("Computing mean condition betas...")
        n_conditions = trial_condition_ids.max().item() + 1
        condition_betas = torch.zeros(n_voxels, n_conditions, device="cpu")
        for cond_idx in range(n_conditions):
            cond_mask = trial_condition_ids.cpu() == cond_idx
            if cond_mask.sum() > 0:
                condition_betas[:, cond_idx] = results.betas_single_trial[:, cond_mask].mean(dim=1)

        save_4d_nifti(
            condition_betas,
            f"{args.prefix}_betas_condition{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_betas_condition{_nii_ext}")

        # Save condition labels text file
        condition_labels_file = f"{args.prefix}_condition_labels.txt"
        with open(condition_labels_file, "w") as f:
            for label in condition_labels:
                f.write(f"{label}\n")
        print(f"  {condition_labels_file}")

        # Save R² per ridge fraction (4D file with one volume per fraction)
        save_4d_nifti(
            results.r2_by_frac,
            f"{args.prefix}_r2_by_frac{_nii_ext}",
            vol_shape,
            affine,
            voxel_mask_np,
            header=nifti_header,
        )
        print(f"  {args.prefix}_r2_by_frac{_nii_ext}")

        # Save fractions text file for reference
        fracs_file = f"{args.prefix}_ridge_fracs.txt"
        with open(fracs_file, "w") as f:
            for frac in fracs:
                f.write(f"{frac:.4f}\n")
        print(f"  {fracs_file}")

        # Save scaling violation mask if scaling was performed
        if args.do_scale and violations_mask is not None and scale_info is not None:
            # Sum violations across time to get count per voxel
            violation_counts = violations_mask.cpu().sum(dim=1).numpy()  # (n_voxels,)
            save_volume_nifti(
                torch.from_numpy(violation_counts),
                f"{args.prefix}_scale_violations{_nii_ext}",
                vol_shape,
                affine,
                voxel_mask_np,
                header=nifti_header,
            )
            print(f"  {args.prefix}_scale_violations{_nii_ext}")

        print()
        print("Output files created:")
        print(f"  {args.prefix}_r2_initial{_nii_ext} - Initial R² (minimal ridge, ~OLS)")
        print(f"  {args.prefix}_r2{_nii_ext} - Final R² (in-sample, at optimal ridge)")
        print(f"  {args.prefix}_xval_r2{_nii_ext} - Cross-validated R²")
        print(f"  {args.prefix}_optimal_frac{_nii_ext} - Optimal ridge fraction per voxel")
        print(
            f"  {args.prefix}_betas_single_trial{_nii_ext} - Single-trial betas (4D, {n_columns} volumes)"
        )
        print(f"  {args.prefix}_trial_labels.txt - Trial labels for single-trial betas")
        print(
            f"  {args.prefix}_betas_condition{_nii_ext} - Mean condition betas (4D, {n_conditions} volumes)"
        )
        print(f"  {args.prefix}_condition_labels.txt - Condition labels for condition betas")
        print(
            f"  {args.prefix}_r2_by_frac{_nii_ext} - CV R² per ridge fraction (4D, {len(fracs)} volumes)"
        )
        print(f"  {args.prefix}_ridge_fracs.txt - Ridge fraction values")
        if args.do_scale and violations_mask is not None:
            print(
                f"  {args.prefix}_scale_violations{_nii_ext} - Scaling violation counts per voxel"
            )
        print()
        print("Summary statistics:")
        print(f"  Median R² (initial, OLS): {results.r2_initial.median():.4f}")
        print(f"  Median R² (final, ridge): {results.r2.median():.4f}")
        print(f"  Median R² (xval): {results.xval_r2.median():.4f}")
        print(f"  Median optimal ridge fraction: {results.optimal_fracs.median():.4f}")

        print()
        print("=" * 70)
        print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)


if __name__ == "__main__":
    main()
