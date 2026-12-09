#!/usr/bin/env python3
"""
ffs_denoise - Fast cross-validated data-driven denoising using GPU acceleration

This tool implements adaptive denoising via noise pool PCA:
1. Identify noise pool voxels (low task R²) and criteria voxels (high task R²)
2. Extract PCs from noise pool as candidate nuisance regressors
3. Cross-validate to select optimal number of PCs that maximizes prediction
4. Train on denoised data but test on raw data to prevent overfitting

The key anti-overfitting strategy: we denoise training data but predict non-denoised
test data, ensuring we're improving signal recovery rather than just fitting noise removal.

Basic usage:
    ffs_denoise -input run1.nii.gz run2.nii.gz run3.nii.gz \\
                  -onsets cond1.txt cond2.txt \\
                  -durations 2.0 5.0 \\
                  -tr 2.0 \\
                  -prefix subject01_denoised

For help:
    ffs_denoise -help
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

try:
    import nibabel as nib  # noqa: F401
except ImportError:
    print("ERROR: nibabel is required. Install with: pip install nibabel")
    sys.exit(1)

# Import fastfuncstuff modules
try:
    from fastfuncstuff.cli_utils import (
        LoadResult,
        add_bids_events_args,
        add_cv_blur_arg,
        add_cv_metric_arg,
        add_cv_strategy_arg,
        add_device_arg,
        add_hrf_library_args,
        add_load_threads_arg,
        add_microtime_offset_arg,
        add_noise_ceiling_args,
        add_noise_comps_arguments,
        add_ortvec_arguments,
        add_paired_surface_args,
        add_round_onsets_arguments,
        add_single_trial_args,
        add_trim_args,
        add_verbose_arg,
        apply_onset_rounding,
        apply_trim_to_timing,
        auto_polort,
        bids_event_kwargs,
        blur_masked_data,
        check_bids_event_args,
        collect_noise_comp_blocks,
        collect_nuisance_blocks,
        load_and_preprocess_runs,
        load_hrf_index_for_input,
        load_hrfopt_library,
        microtime_offset_bins,
        parse_cv_strategy,
        parse_input_files,
        parse_prefix,
        preflight_check,
        resolve_cv_design,
        resolve_microtime_dt,
        resolve_microtime_offset,
        run_lengths_from_starts,
        save_4d_nifti,
        save_r2_ceiling_stack,
        setup_device,
        spinner,
        summarize_trial_repeats,
        trim_spec_from_args,
        validate_paired_surface_args,
    )
    from fastfuncstuff.denoise.sequential import (
        DenoiseResults,
        compute_full_brain_pc_loadings,
        compute_noise_pool_pca_scree_per_run,
        estimate_noise_component_caps_per_run,
        fit_denoising_model,
    )
    from fastfuncstuff.design.hrf_selection import load_nuisance_file  # noqa: F401
    from fastfuncstuff.design.stim_vec import (
        add_stim_vec_arguments,
        append_stim_vecs_to_single_trial_design,
        bucket_labels_from_groups,
    )
    from fastfuncstuff.glm.core import construct_polynomial_matrix
    from fastfuncstuff.io.afni import (
        load_afni_mask,  # noqa: F401 — availability check
        load_nifti,  # noqa: F401 — availability check
        save_nifti,
    )
    from fastfuncstuff.utils import (
        get_device,
        scale_to_percent_signal,
        to_tensor,  # noqa: F401
    )
except ImportError as e:
    print(f"ERROR: Could not import fastfuncstuff: {e}")
    print("Make sure fastfuncstuff is installed: pip install -e .")
    sys.exit(1)


def _r2_threshold_arg(v: str) -> str | float:
    if v.strip().lower() == "auto":
        return "auto"
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a number, got {v!r}") from None


def _resolve_r2_threshold(args, r2) -> None:
    """Turn ``-r2_threshold auto`` into a number from ``r2`` (once); downstream code reads
    ``args.r2_threshold`` as a float either way."""
    if not hasattr(args, "r2_threshold_mode"):
        args.r2_threshold_mode = "auto" if args.r2_threshold == "auto" else "fixed"
    if args.r2_threshold != "auto" or r2 is None:
        return
    from fastfuncstuff.stats.tail_threshold import tail_threshold

    thr, mus, sds = tail_threshold(r2.detach().float().cpu().numpy())
    args.r2_threshold = float(thr)
    print(
        f"  R² threshold (auto, two-Gaussian tail): {thr:.4f}"
        f"  [bulk {mus[0]:.4f} ± {sds[0]:.4f}, tail {mus[1]:.4f} ± {sds[1]:.4f}]"
    )


def create_parser():
    """Create argument parser"""
    parser = FfsArgumentParser(
        prog="ffs_denoise",
        description="ffs_denoise - GPU-accelerated cross-validated data-driven denoising",
        formatter_class=FfsHelpFormatter,
        epilog="""
Examples:
  # Basic denoising; the R2 threshold splits noise pool from criteria voxels
  ffs_denoise -input run*.nii.gz \\
              -onsets cond1.txt cond2.txt \\
              -durations 2.0 \\
              -tr 2.0 \\
              -prefix sub01_denoised

  # BIDS events, motion regressors, and the full diagnostic figure set
  ffs_denoise -input run*.nii.gz \\
              -events events.tsv \\
              -tr 2.0 \\
              -ortvec motion_all.1D motion \\
              -plots full \\
              -save_model_fit \\
              -prefix sub01_full

  # Masked, ICA components, and both timecourse and spatial PC outputs
  ffs_denoise -input run*.nii.gz \\
              -onsets stim.txt \\
              -durations 1.0 \\
              -tr 2.0 \\
              -mask brain_mask.nii.gz \\
              -noise ica \\
              -max_comps 30 \\
              -save_pcs both \\
              -prefix sub01_masked

  # Repeated runs (same stimulus every run): the model-free ceiling, plus the
  # per-PC R2 volume for checking whether a flat curve hides a local gain
  ffs_denoise -input run*.nii.gz \\
              -events events.tsv \\
              -tr 2.0 \\
              -noise_ceiling repeat \\
              -save_r2_by_pc \\
              -prefix sub01_ceiling

Outputs:
    Core outputs (always saved):
        {prefix}_noise_pool_mask.nii.gz       - Noise pool voxels (low task R²)
        {prefix}_criteria_mask.nii.gz         - Criteria voxels (high task R²)
        {prefix}_initial_r2.nii.gz            - Initial xval R² (task-only, 0 PCs).
                                                With -noise_ceiling, a 3-volume stack:
                                                initial_R2, noise_ceiling, explainable_R2.
        {prefix}_xval_r2_optimal.nii.gz       - Xval R² at the optimal PC count (|R²| > 1
                                                and invalid voxels zeroed). With
                                                -noise_ceiling, a 3-volume stack:
                                                xval_R2, noise_ceiling, explainable_R2.
        {prefix}_xval_r2_by_pc.nii.gz         - With -save_r2_by_pc: per-voxel xval R²
                                                at every tested PC count, sub-brik k =
                                                k PCs (labelled npc00..npcN). The
                                                selection curve is this file's median
                                                over criteria voxels.
        {prefix}_clean_reference_excess.nii.gz - With -diag_clean_reference: per-voxel
                                                excess over the null at every count,
                                                same npc00..npcN layout. Look at WHERE
                                                it lives: gray matter and task regions
                                                argue the PCs rescued task signal,
                                                edges/ventricles/sinuses argue the
                                                projection just took motion with it.

        Each stack carries the ceiling built at ITS OWN PC count, because the two
        R²s are scored on differently-projected data and a ceiling only bounds an
        R² with the same denominator. The sub-briks are:
          noise_ceiling  - largest xval R² this DESIGN could reach: the
                           reproducible fraction of held-out variance. NaN where
                           not estimable (too few runs to split in two).
                           With -noise_ceiling repeat it is instead what ANY
                           model could reach, from the correlation between runs
                           that share a design -- the one setting under which a
                           low explainable R² can mean the design is wrong.
          explainable_R2 - xval_R2 / noise_ceiling, the fraction of the ACHIEVABLE
                           variance captured. 1.0 = everything that reproduces at
                           all; slightly above 1 is noise in the ceiling, not a
                           better model. NaN where the ceiling is under 0.01 and
                           the fraction is undefined. This is the number to
                           compare ACROSS designs -- raw R² is not comparable when
                           the designs differ in what they can predict.
        {prefix}_xval_r2_by_npcs.npy          - CV R² for each number of PCs
        {prefix}_metadata.json                - Full metadata for reproducibility

  Always:
    {prefix}_run01_PCs.txt             - Every extracted component timecourse, in
                                         the order the figures number them

  With -save_pcs timecourse/both:
    {prefix}_noise_pcs.pt              - PC timecourses (.pt PyTorch file)

  With -save_pcs spatial/both/all:
    {prefix}_run01_pc_weights.nii.gz   - Component weight maps per run (4D NIfTI,
                                         sub-brik k = PC k+1, every component).
                                         Same maps the PC figures draw, in the
                                         space -component_map_space names.

  With -save_pcs all (and figures, with -plots all):
    {prefix}_run01_pc_weights_amplitude.nii.gz
                                       - The same components, amplitude-weighted
                                         instead of amplitude-free. A different
                                         picture, not more voxels: see
                                         -component_map_space.

  When the cross-validation selected at least one component:
    {prefix}_run01_selected_PCs.txt    - Just the selected ones, as regressors

  With -plots yes/full:
    {prefix}_denoising_summary.png     - CV performance summary
    {prefix}_component_diagnostics_PC01.png - Per-component diagnostic plots (full mode)
    {prefix}_component_diagnostics_amplitude_PC01.png - The amplitude-weighted set (all mode)

    With -save_model_fit:
        {prefix}_initial_betas.nii.gz      - Initial model betas (4D)
        {prefix}_denoised_betas.nii.gz     - Denoised model betas (4D)

Workflow:
  1. Fit initial GLM to compute R² for each voxel
  2. Select noise pool (R² < threshold) and criteria voxels (R² >= threshold)
  3. Extract PCs from noise pool voxels per run
  4. Cross-validate: train on denoised data, test on raw data
  5. Select optimal number of PCs that maximizes CV R²
  6. Save results and optimal denoising parameters

Notes:
  - At least 2 runs required for cross-validation
  - Noise pool must have sufficient voxels (default: min 100)
  - Training on denoised but testing on raw prevents overfitting
  - Polynomial drift is always included (auto-determined or via -polort)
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
    # Paired domains share one noise pool: components come from quiet voxels and
    # quiet vertices together, and every location is cleaned by them.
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
        help="Stimulus durations in seconds. Either single value or one per condition. "
        "Required when using -onsets; derived automatically from -events.",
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

    # One group per stage of the pipeline, in the order the stages run. The old
    # single "Denoising Options" list ran to 35 flags covering four unrelated
    # decisions, so nothing could be found in it.
    pool_opts = parser.add_argument_group(
        "Noise pool selection (which voxels the components come FROM)"
    )
    comp_opts = parser.add_argument_group(
        "Noise component extraction (getting components OUT of the pool)"
    )
    npc_opts = parser.add_argument_group("PC count selection (how many components to keep)")
    eval_opts = parser.add_argument_group(
        "Cross-validation and noise ceiling (how the count is judged)"
    )
    trial_opts = parser.add_argument_group("Single-trial betas")
    pool_opts.add_argument(
        "-r2_threshold",
        type=_r2_threshold_arg,
        default="auto",
        help="R² threshold splitting the brain in two (the R² of -pool_r2).\n"
        "  below     the NOISE POOL. The task does not explain these voxels, so whatever they"
        " share is nuisance, and the components are extracted from them.\n"
        "  at/above  the CRITERIA voxels, where denoising is judged.\n"
        "  auto      (default) learned per dataset: where a two-Gaussian mixture fitted to"
        " the R² of every voxel crosses 50/50 (GLMsingle's findtailthreshold). A fixed number"
        " moved the PC count from 8 to 0 between 0.05 and 0.0 on one session (12-06).\n"
        "Or a number on the 0-1 scale (0.05 was the old default).\n"
        "On unmasked data set -brainthresh, -mask or -automask FIRST: background voxels score"
        " R²≈0, fall below any threshold, and flood the pool.",
    )
    pool_opts.add_argument(
        "-pool_r2",
        choices=["onoff", "xval"],
        default="onoff",
        help="Which R² picks the noise pool and the criteria voxels.\n"
        "  onoff  (default) in-sample R² of one assumed response (the GLMsingle canonical)"
        " to every trial, nuisance projected out: GLMsingle's type-A model. Cheap, and it"
        " does not depend on how the conditions are split.\n"
        "  xval   cross-validated R² of the condition-level design (leave one run out).",
    )
    pool_opts.add_argument(
        "-zero_event",
        "-zero-event",
        type=str,
        choices=["zero", "nuisance"],
        default="zero",
        help="What to do with a condition whose events all fall inside a fold's held-out runs,"
        " leaving that fold with no beta for it.\n"
        "  zero      predict zero and charge its BOLD to the residual.\n"
        "  nuisance  drop it from both the held-out data and the prediction design, so the fold"
        " is not scored on what it could not have known.\n"
        "Not cosmetic: the R² this feeds is thresholded ABSOLUTELY to split noise pool from"
        " criteria, so under 'zero' a design with run-confined conditions shifts the whole R²"
        " distribution down and moves both masks. Identical either way when every condition"
        " appears in every run.",
    )
    comp_opts.add_argument(
        "-noise",
        type=str,
        choices=["pca", "ica", "dictionary"],
        default="pca",
        help="How to summarise the noise pool's shared structure.\n"
        "  pca         orthogonal components, ordered by variance explained.\n"
        "  ica         spatially independent components; slower, and see -ica_restarts.\n"
        "  dictionary  sparse dictionary learning: temporal atoms whose spatial maps are\n"
        "              sparse and may overlap; ordered by reconstruction energy. See\n"
        "              -dl_alpha. -auto_component_caps sets the atom count per run.",
    )
    comp_opts.add_argument(
        "-dl_alpha",
        type=float,
        default=0.3,
        help="-noise dictionary: sparsity, as a fraction of the penalty at which every "
        "spatial code would be zero. Up to ~0.03 the atoms ARE the PCs; from ~0.1 they rotate "
        "within the same noise subspace toward localised maps (0.3: each voxel uses ~1-2 "
        "of 20 atoms, close to a soft parcellation of the pool). On two subjects the R2 at "
        "the selected count did not depend on it; larger values made the count curve decline "
        "more gently, so a poorly chosen count costs less.",
    )
    comp_opts.add_argument(
        "-dl_iter",
        type=int,
        default=50,
        help="-noise dictionary: maximum alternating (code/dictionary) iterations per run.",
    )
    comp_opts.add_argument(
        "-nuisance_scope",
        choices=["both", "test"],
        default="both",
        help="Where the -ortvec* and -noise_comps regressors are projected out. Polynomials "
        "are always projected everywhere.\n"
        "  both  the initial fit, the training runs, the held-out runs and the noise pool:\n"
        "        the pool components are then whatever those regressors leave unexplained.\n"
        "  test  the HELD-OUT runs only: they clean the referee that scores the initial fit\n"
        "        and every component count, but the model, the noise pool and the\n"
        "        components never see them -- which components help is still learned from\n"
        "        the data.",
    )
    comp_opts.add_argument(
        "-max_comps",
        "-max_pcs",
        dest="max_comps",
        type=int,
        default=None,
        help="How many components to extract and sweep. The selection curve is evaluated at"
        " every count from 0 to this, so raising it costs time linearly. Alias: -max_pcs.\n"
        "Default: 20 for -noise pca, whose leading components do not depend on how many are\n"
        "extracted. For ica/dictionary they do, so under the automatic count (their default)\n"
        "the ceiling is -auto_component_estimate_max and each run extracts its own estimate.",
    )
    npc_opts.add_argument(
        "-pcstop",
        type=float,
        default=1.05,
        help="Where to stop on the selection curve. Parsimony rule, GLMdenoise-style.\n"
        "  >1   stop at the first count within (pcstop-1)*100%% of the peak, e.g. 1.05 = within"
        " 5%%. Prefers the smaller model when the curve has flattened.\n"
        "  =1   pure argmax: take the peak wherever it is.\n"
        "  <0   override: use exactly abs(pcstop) PCs and ignore the curve.\n"
        "The floor on whether there is ANY gain to chase is -pc_min_gain, not this.",
    )
    npc_opts.add_argument(
        "-pc_min_gain",
        "-pc-min-gain",
        dest="pc_min_gain",
        type=str,
        default="auto",
        help="How much the curve must rise above its 0-PC baseline before ANY component is"
        " kept. A flat, noise-only curve otherwise selects components for nothing.\n"
        "  auto   max(1%% of the baseline R², twice the curve's own step-to-step roughness).\n"
        "  FLOAT  an absolute floor in R² units.\n"
        "  0      accept any positive gain.\n"
        "Where to stop ONCE there is a gain is -pcstop.",
    )
    npc_opts.add_argument(
        "-pcR2cutoff",
        type=float,
        default=0.05,
        help="Which voxels the selection curve is a median OVER: only those whose R² exceeds"
        " this at some PC count. Matches GLMdenoise, and keeps voxels with no signal from"
        " flattening the curve.\n"
        "Use 0 to select on every voxel with any positive R². Note this is a selection on the"
        " plotted quantity, so compare against the all-voxel curve on the summary figure before"
        " trusting a small gain.",
    )
    npc_opts.add_argument(
        "-save_r2_by_pc",
        "-save-r2-by-pc",
        dest="save_r2_by_pc",
        action="store_true",
        help="Write per-voxel xval R² at EVERY tested count to {prefix}_xval_r2_by_pc.nii.gz,"
        " sub-brik k = k PCs (labelled npc00..npcN).\n"
        "This is the un-aggregated selection curve -- the curve is its median over criteria"
        " voxels -- so it is where you look to see whether a gain is real but confined to one"
        " region, or spread too thin to survive a median.",
    )
    pool_opts.add_argument(
        "-brainthresh",
        nargs=2,
        type=float,
        metavar=("PERCENTILE", "FRACTION"),
        default=None,
        help="Intensity floor for the noise pool, as PERCENTILE and FRACTION of it.\n"
        "  thresh = percentile(mean_volume, P) * F, on the RAW (unscaled) mean; voxels dimmer"
        " than that are excluded.\n"
        "  99 0.5   the GLMdenoise value, and what is used when none of -mask, -automask or"
        " -brainthresh is given -- otherwise background voxels (R²≈0) dominate the pool.\n"
        "  99 0.1   the GLMsingle value, more permissive.\n"
        "  0 0      disable.",
    )
    pool_opts.add_argument(
        "-noise_pool_exclude",
        action="append",
        metavar="MASK",
        default=None,
        help="Keep the voxels in MASK OUT of the noise pool, whatever their task R²."
        " For structure you do not want a component to describe: a vein mask, a task"
        " ROI the R² cut alone will not hold back, the edge of the slab.\n"
        "Resampled onto the data grid if it is on another one and thresholded at 0.5,"
        " so a probability map works. Repeat the flag to exclude several ROIs; they"
        " union.\n"
        "Restricts the pool only -- the voxels are still fitted, still scored and"
        " still written out. Volume input only.",
    )
    pool_opts.add_argument(
        "-noise_pool_mask",
        action="append",
        metavar="MASK",
        default=None,
        help="Restrict the noise pool to MASK, on top of the R² and intensity cuts."
        " The complement of -noise_pool_exclude: say where components MAY come from"
        " (white matter + CSF, say) rather than where they may not. Repeat the flag"
        " to intersect several ROIs.\n"
        "For components taken from a map directly, rather than from the R²-defined"
        " pool, see -noise_comps, which is the aCompCor-style path.",
    )
    pool_opts.add_argument(
        "-min_noise_voxels",
        type=int,
        default=100,
        help="Minimum voxels the noise pool must contain before components are extracted.",
    )
    pool_opts.add_argument(
        "-max_noise_fraction",
        type=float,
        default=0.95,
        help="Maximum fraction of voxels allowed into the noise pool. A pool at this ceiling"
        " usually means the R² threshold is too high or the brain was never masked.",
    )
    comp_opts.add_argument(
        "-variance_threshold",
        type=float,
        default=0.95,
        help="Stop extracting components once they explain this cumulative fraction of the"
        " noise pool's variance, even if -max_comps has not been reached.",
    )
    comp_opts.add_argument(
        "-auto_component_caps",
        action="store_true",
        help=(
            "Cap each run's component count from its own noise-pool spectrum, before and"
            " independently of the denoising CV, rather than extracting -max_comps everywhere."
            " ON by default for -noise ica and dictionary, whose components change with the"
            " count extracted; this flag turns it on for pca too."
        ),
    )
    comp_opts.add_argument(
        "-component_count",
        choices=["laplace", "spectrum"],
        default="laplace",
        help="How the automatic count is estimated, per run, from the noise pool alone.\n"
        "  laplace   ffs_ica's model order: the full eigenspectrum, adjusted for the noise-only\n"
        "            slope, capped by Marchenko-Pastur and chosen by Minka's Laplace evidence,\n"
        "            with the sample size corrected for spatial smoothness (ACF, as 3dFWHMx).\n"
        "  spectrum  the older heuristic (variance target blended with effective rank). It is\n"
        "            computed on a truncated spectrum, so it tracks its own search ceiling.",
    )
    comp_opts.add_argument(
        "-noise_pool_blur",
        type=float,
        default=0.0,
        metavar="FWHM_MM",
        help="Blur the noise pool by this FWHM (mm) before the automatic component COUNT,"
        " within the pool mask only -- no criteria voxel contributes (unlike -cv_blur, which"
        " blurs the whole selection stage). Extraction and the K-curve still use the unblurred"
        " pool. Off by default; 6 is the recommended value for -noise ica/dictionary, above"
        " all on NORDIC'd or otherwise spatially near-white data.\n"
        "Why it exists: on NORDIC'd data the pool is spatially near-white (ACF FWHM ~1.3"
        " voxels), and against the white-noise null the model order then finds no cutoff"
        " (Marchenko-Pastur passed ~337 of 350 dimensions on two subjects). Structured noise is"
        " spatially extended; at 6 mm the count was 18-30 per run, stable across runs and"
        " subjects, and from 8 mm the effective sample size reached its floor.",
    )
    comp_opts.add_argument(
        "-no_auto_component_caps",
        action="store_true",
        help="Extract -max_comps components in every run even for ica/dictionary.",
    )
    comp_opts.add_argument(
        "-auto_component_min",
        type=int,
        default=5,
        help="Floor on the per-run cap that -auto_component_caps estimates.",
    )
    comp_opts.add_argument(
        "-auto_component_var_threshold",
        type=float,
        default=0.90,
        help=(
            "Variance target for the -auto_component_caps estimator. Lower is more conservative."
        ),
    )
    comp_opts.add_argument(
        "-auto_component_estimate_max",
        type=int,
        default=None,
        help=(
            "Ceiling for the -auto_component_caps estimator; defaults to 2x -max_comps, or 40"
            " when -max_comps is left to default under the automatic count (then it is the"
            " sweep's ceiling as well)."
        ),
    )
    comp_opts.add_argument(
        "-auto_component_no_mp",
        action="store_true",
        help=(
            "Drop the soft Marchenko-Pastur prior from -auto_component_caps, for data"
            " whose noise is not plausibly white."
        ),
    )
    comp_opts.add_argument(
        "-ica_restarts",
        type=int,
        default=5,
        help=(
            "ICA restarts per run; the most non-Gaussian solution is kept. More restarts"
            " buy robustness with compute."
        ),
    )
    comp_opts.add_argument(
        "-ica_max_iter",
        type=int,
        default=1000,
        help="Maximum FastICA iterations per restart.",
    )
    comp_opts.add_argument(
        "-ica_tol",
        type=float,
        default=1e-6,
        help="FastICA convergence tolerance per restart.",
    )
    add_cv_strategy_arg(eval_opts)
    eval_opts.add_argument(
        "-n_perms",
        type=int,
        default=100,
        help="Cap on CV permutations for random (non-LORO) splits.",
    )
    eval_opts.add_argument(
        "-diag_clean_reference",
        action="store_true",
        help="Add a DIAGNOSTIC curve scoring each PC count against a held-out run that has had"
        " its own leading k PCs projected out, drawn alongside the real one. Never selects.\n"
        "The normal curve treats the held-out run as truth. That breaks when a subject breathes"
        " or moves in time with the task: the 0-PC model earns R² by fitting task-locked"
        " artifact, so every PC that removes it reads as a loss and you get 'no PCs for you' on"
        " a perfectly good noise pool. This asks the other question -- if the held-out run were"
        " denoised too, would the PCs help?\n"
        "What is plotted is the EXCESS over that same referee's 0-PC null, not the raw curve."
        " Projecting PCs out of the target raises R² on its own (it takes equally from ss_res"
        " and ss_tot), and on synthetic data that mechanical rise was 20x the real effect it"
        " was hiding -- the raw curves for task-locked and independent noise differed by 0.002,"
        " while their excesses differed by 0.22. The null subtraction cancels it exactly.\n"
        "Read it as: a clear positive excess means the PCs help even when the referee is"
        " denoised too, so the main curve is under-counting; an excess near zero means the main"
        " curve's verdict stands.\n"
        "Costs a second full CV sweep, so roughly double the CV time.",
    )
    add_cv_metric_arg(eval_opts)
    add_noise_ceiling_args(
        eval_opts,
        stage_note="The ceiling is built at the SELECTED PC count with those PCs "
        "in the nuisance, so it bounds the denoised R2 that is actually reported.",
    )
    eval_opts.add_argument(
        "-repeat_groups",
        "-repeat-groups",
        dest="repeat_groups",
        nargs="+",
        metavar="RUNS",
        default=None,
        help="For -noise_ceiling repeat: which runs are repeats of each other, as "
        "comma-separated 1-based run numbers, one group per argument "
        "(e.g. -repeat_groups 1,2,3 4,5,6). Default is to detect them by comparing "
        "the per-run design blocks; declare them when the designs are equivalent "
        "but not numerically equal (a rebuilt event file, a different microtime grid).",
    )
    add_single_trial_args(
        trial_opts,
        emit_help="Estimate and save one beta per trial (GLMsingle-style) instead "
        "of one beta per condition. By default the PC count is then chosen by "
        "beta-space CV; see -cv_design to select it on the condition-level "
        "design instead (required when conditions do not repeat across runs).",
    )
    trial_opts.add_argument(
        "-zscore_by_run",
        action="store_true",
        default=False,
        help="Z-score betas per run before CV using OLS normalization stats "
        "(GLMsingle default). Only applies with -cv_design single.",
    )

    # Processing options
    proc_opts = parser.add_argument_group("Processing Options")
    proc_opts.add_argument(
        "-mask",
        help="Mask file to restrict analysis to brain voxels",
    )
    proc_opts.add_argument(
        "-automask",
        action="store_true",
        help="Derive the brain mask from the mean EPI (AFNI-style automask, dilate=4), applied"
        " before -brainthresh. Mutually exclusive with -mask.",
    )
    proc_opts.add_argument(
        "-keep_constant_voxels",
        "-keep-constant-voxels",
        dest="keep_constant_voxels",
        action="store_true",
        help="Keep voxels that are flat (zero variance) in one or more runs. Off by "
        "default: such voxels are out-of-FoV background and score a meaningless R2=1.",
    )
    proc_opts.add_argument(
        "-hrf_opt",
        "-hrfopt_prefix",
        dest="hrf_opt",
        type=str,
        default=None,
        help="ffs_hrfopt output prefix. Loads {prefix}_hrf_index.nii.gz (.shape.gii for\n"
        "surface input; both when paired) and the {prefix}_hrf_library.pt the indices\n"
        "point into. -hrfopt_prefix is a synonym, as in ffs_reml.",
    )
    add_hrf_library_args(
        proc_opts,
        impulse_note="Used when the per-voxel HRF library is loaded for\ndenoising.",
        raw_note=("Match whichever form ffs_hrfopt used to produce the\nindices being loaded."),
    )
    proc_opts.add_argument(
        "-polort",
        type=int,
        default=None,
        help="Polynomial order for drift modeling (default: auto based on run length)",
    )
    add_ortvec_arguments(proc_opts)
    add_noise_comps_arguments(proc_opts)
    add_stim_vec_arguments(proc_opts)
    proc_opts.add_argument(
        "-microtime_dt",
        type=float,
        default=0.1,
        help="Microtime resolution the design is built at, in seconds, before decimation to\n"
        "the TR grid. Must divide the TR.",
    )
    proc_opts.add_argument(
        "-hrf_model",
        type=str,
        default="spmg1",
        help="Response shape the design is built from.\n"
        "  spmg1      the SPM canonical HRF alone.\n"
        "  spmg2      canonical + temporal derivative (2 basis functions).\n"
        "  spmg3      canonical + temporal + dispersion derivatives (3 basis functions).\n"
        "  glmsingle  the GLMsingle library HRF.\n"
        "  FIR, TENT  shape-free. The window is taken from the stimulus durations (stimulus +"
        " HRF tail) unless -fir_duration says otherwise.\n"
        "  TENT(bot,top,n)  an explicit window, e.g. TENT(0,15,6) for 6 tent bases over 0-15 s.",
    )
    proc_opts.add_argument(
        "-fir_duration",
        "-fir-duration",
        "-tent_duration",
        "-tent-duration",
        dest="fir_duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="FIR/TENT window length in seconds (0 to SECONDS), overriding the window "
        "estimated from the stimulus durations. -tent_duration is a synonym. "
        "Ignored for canonical HRF models.",
    )
    proc_opts.add_argument(
        "-canonical",
        type=str,
        default=None,
        help="DEPRECATED: Use -hrf_model instead. Kept for backwards compatibility.",
    )
    proc_opts.add_argument(
        "-do_scale",
        action="store_true",
        help="Scale each voxel per run to mean=100 (percent signal change)",
    )
    proc_opts.add_argument(
        "-do_blur",
        type=float,
        metavar="FWHM",
        default=None,
        help="Apply 3D Gaussian spatial smoothing with FWHM in mm (whole pipeline, "
        "including the saved betas). See -cv_blur to blur only the PC search.",
    )
    add_cv_blur_arg(
        proc_opts,
        stage_note=(
            "NOTE: blurring raises R² brain-wide, so -r2_threshold cuts the noise "
            "pool in a different place; check the reported noise-pool size."
        ),
    )
    add_microtime_offset_arg(proc_opts)
    add_device_arg(proc_opts)
    proc_opts.add_argument(
        "-keep_on_cpu",
        action="store_true",
        help="Load data to CPU and process in GPU chunks (for large datasets)",
    )
    add_load_threads_arg(proc_opts)
    add_trim_args(proc_opts)
    add_verbose_arg(proc_opts, default=0)
    proc_opts.add_argument(
        "-dry_run",
        action="store_true",
        help="Testing mode: load only the first run and synthesise the rest. The pipeline runs"
        " end to end in seconds; the results mean nothing.",
    )
    proc_opts.add_argument(
        "-R2method",
        type=str,
        choices=["auto", "fast", "slow"],
        default="auto",
        help="How held-out R² is accumulated.\n"
        "  auto  pick from the CV strategy. Leave it here.\n"
        "  fast  streaming sufficient statistics, ~3 MB against ~8 GB. LORO only, since it needs"
        " each timepoint scored exactly once.\n"
        "  slow  keep the full predicted timeseries. Required for overlapping (non-LORO) splits.",
    )

    # Output options
    out_opts = parser.add_argument_group("Output Options")
    out_opts.add_argument(
        "-plots",
        type=str,
        choices=["no", "yes", "full", "all"],
        default="no",
        help="Diagnostic figures to write.\n"
        "  no    none.\n"
        "  yes   the summary figure: selection curve, gain against the floor, R² distribution.\n"
        "  full  the summary plus one figure per component -- timecourse with the runs laid out"
        " left to right, and multi-planar cuts of its spatial weights under each run.\n"
        "  all   as full, but one set of component figures per map flavour: the amplitude-free"
        " maps and the amplitude-weighted ones, which show genuinely different things"
        " (see -component_map_space). The second set is suffixed _amplitude.",
    )
    out_opts.add_argument(
        "-no_scree_plot",
        dest="scree_plot",
        action="store_false",
        help=(
            "Disable default noise-pool PCA scree plot output. "
            "By default, scree is saved to {prefix}_figures/noise_pool_pca_scree.png"
        ),
    )
    out_opts.add_argument(
        "-scree_max_comps",
        type=int,
        default=None,
        help=(
            "Max PCA components per run for noise-pool scree computation. "
            "Default: auto (uses auto estimate max when available, else max(2x -max_comps, 60))."
        ),
    )
    out_opts.add_argument(
        "-plot_ax",
        type=str,
        choices=["x", "y", "z"],
        default="x",
        help="Slice axis for PC spatial maps: 'x' (sagittal), 'y' (coronal), 'z' (axial)",
    )
    out_opts.add_argument(
        "-save_pcs",
        type=str,
        choices=["no", "timecourse", "spatial", "both", "all"],
        default="timecourse",
        help="Which parts of the noise components to write out.\n"
        "  no          neither.\n"
        "  timecourse  the per-run component timecourses, as a .pt file.\n"
        "  spatial     the per-component weight maps, as NIfTI -- every extracted\n"
        "              component, sub-brik k = the PC{k+1} figure.\n"
        "  both        both of the above.\n"
        "  all         both, with the spatial maps written in BOTH flavours: the\n"
        "              amplitude-free maps and the amplitude-weighted ones\n"
        "              (see -component_map_space). The second set is suffixed\n"
        "              _amplitude.\n"
        "The per-run text files of the component timecourses are written either way.",
    )
    out_opts.add_argument(
        "-component_map_space",
        type=str,
        choices=["full", "full_amplitude", "noise_pool"],
        default="full",
        help=(
            "Which per-component spatial map to write. The two full-brain flavours are\n"
            "different pictures, not the same picture over more voxels.\n"
            "  full        refit each component's weights to every brain voxel, preparing"
            " every voxel the way the extraction prepared the noise pool (same nuisance"
            " projected out, each timeseries unit-normalized). Amplitude-free, so it is"
            " comparable across voxels, and it reproduces the noise_pool map exactly where"
            " the pool is -- the same map, filled in. This is the one to read for WHERE a"
            " component lives.\n"
            "  full_amplitude  the raw dot product with the unprepared data. A covariance:"
            " it scales with each voxel's own amplitude, so it is partly a picture of where"
            " the signal is big (correlates ~0.64 with plain voxel amplitude, and only ~0.7"
            " with the amplitude-free map on the very same voxels). Read it for HOW MUCH"
            " variance removing the component would cost.\n"
            "  noise_pool  show the extraction-space weights only. Cheaper, and the map is then"
            " blank outside the pool."
        ),
    )
    out_opts.add_argument(
        "-save_model_fit",
        action="store_true",
        help="Save initial and final (denoised) model fit outputs (betas, tstats) as NIfTI",
    )
    out_opts.add_argument(
        "-snr",
        action="store_true",
        help="Write SNR volumes before and after denoising, plus a scatter comparing them."
        " Residual-based always; bootstrap-based as well when -numboots > 0.",
    )
    out_opts.add_argument(
        "-numboots",
        type=int,
        default=0,
        help="Bootstrap iterations for beta standard errors. 0 disables it; 100-1000 gives a"
        " stable SE. Also enables the bootstrap-based SNR map when -snr is set.",
    )

    return parser


def _resolve_component_count(args) -> None:
    """Which components get stepped through.

    PCA is nested -- its first k components are the same however many are extracted
    -- so a fixed ceiling only bounds the sweep. ICA and dictionary components change
    with the count extracted, so that count is a modelling choice and defaults to the
    per-run estimate from the noise-pool spectrum (made without the denoising CV).
    """
    if args.auto_component_caps and args.no_auto_component_caps:
        print("ERROR: -auto_component_caps and -no_auto_component_caps are contradictory")
        sys.exit(1)
    auto_by_default = args.noise in ("ica", "dictionary") and not args.no_auto_component_caps
    args.auto_component_caps = bool(args.auto_component_caps or auto_by_default)
    if args.max_comps is None:
        if args.auto_component_caps and args.noise != "pca":
            if args.auto_component_estimate_max is None:
                args.auto_component_estimate_max = 40
            args.max_comps = args.auto_component_estimate_max
        else:
            args.max_comps = 20
    if args.noise != "pca":
        how = (
            f"per-run estimate from the noise-pool spectrum, up to {args.max_comps}"
            if args.auto_component_caps
            else f"fixed at {args.max_comps} per run"
        )
        print(f"Components extracted ({args.noise}): {how}")


def print_header(args):
    """Print program header"""
    from fastfuncstuff.cli_utils import print_cli_header

    print_cli_header("ffs_denoise", "GPU-accelerated cross-validated denoising")


def _select_design_for_visualization(
    task_design: torch.Tensor | None,
    designs_by_hrf: dict | None,
    hrf_library: torch.Tensor | None,
) -> tuple[torch.Tensor, int | None]:
    """Select task design to visualize.

    For per-voxel HRF mode, picks the middle HRF index (floor(n_hrfs/2)) when
    n_hrfs > 2. If that HRF is missing from designs_by_hrf, falls back to the
    nearest available HRF index.
    """
    if task_design is not None:
        return task_design, None

    if designs_by_hrf is None or len(designs_by_hrf) == 0:
        raise ValueError("No design matrix available for visualization")

    available_indices = sorted(int(k) for k in designs_by_hrf.keys())
    if hrf_library is not None and len(hrf_library) > 2:
        target_hrf_idx = int(len(hrf_library) // 2)
    else:
        target_hrf_idx = available_indices[len(available_indices) // 2]

    if target_hrf_idx in designs_by_hrf:
        selected_idx = target_hrf_idx
    else:
        selected_idx = min(available_indices, key=lambda x: abs(x - target_hrf_idx))

    return designs_by_hrf[selected_idx], selected_idx


def save_final_design_matrix_plot(
    output_prefix: str,
    task_design_to_plot: torch.Tensor,
    nuisance_per_run: list[torch.Tensor],
    run_starts: list[int],
    selected_hrf_idx: int | None = None,
) -> str:
    """Save high-resolution, non-blurry final design matrix image.

    Final design = [task design, block-diagonal nuisance], in TR-bin space.
    Time is shown vertically (rows), regressors horizontally (columns).
    """
    import matplotlib.pyplot as plt

    fig_dir = Path(f"{output_prefix}_figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(fig_dir / "final_design_matrix.png")

    task_cpu = task_design_to_plot.detach().cpu().float()
    nuisance_cpu = [n.detach().cpu().float() for n in nuisance_per_run]

    n_task_cols = int(task_cpu.shape[1])
    total_nuisance_cols = sum(int(n.shape[1]) for n in nuisance_cpu)

    if total_nuisance_cols > 0:
        nuisance_block = torch.block_diag(*nuisance_cpu)
        final_design = torch.cat([task_cpu, nuisance_block], dim=1)
    else:
        final_design = task_cpu

    design_np = final_design.numpy()
    abs_max = float(np.percentile(np.abs(design_np), 99.5))
    if not np.isfinite(abs_max) or abs_max <= 0:
        abs_max = 1.0

    n_tps, n_cols = design_np.shape
    fig_h = min(22, max(8, n_tps / 220))
    fig_w = min(24, max(10, n_cols / 12))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    im = ax.imshow(
        design_np,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-abs_max,
        vmax=abs_max,
        interpolation="nearest",
        origin="upper",
    )

    if n_task_cols < n_cols:
        ax.axvline(n_task_cols - 0.5, color="black", linewidth=1.0)
    for rs in run_starts[1:]:
        ax.axhline(rs - 0.5, color="black", linewidth=0.7, alpha=0.6)

    title = "Final design matrix (TR space): task + block-diagonal nuisance"
    if selected_hrf_idx is not None:
        title += f" | HRF index used: {selected_hrf_idx}"
    ax.set_title(title)
    ax.set_xlabel("Regressors")
    ax.set_ylabel("Time (TR)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return out_path


@dataclass
class ComponentMapSet:
    """One flavour of component spatial map, with where it is defined.

    `suffix` is what separates the files and figures of two flavours asked for in
    the same run; the primary one carries no suffix, so a single-flavour run keeps
    the names it has always had.
    """

    key: str
    suffix: str
    description: str
    maps_per_run: list[np.ndarray]
    mask_flat: np.ndarray | None
    pool_space: bool


def _resolve_component_maps(
    results: DenoiseResults,
    run_starts: list[int],
    volume_shape: tuple,
    voxel_mask_np: np.ndarray | None,
    data_for_component_maps: torch.Tensor | None,
    nuisance_per_run: list[torch.Tensor] | None,
    component_map_space: str,
    want_both: bool,
    needed: bool,
) -> list[ComponentMapSet]:
    """Build the component maps the requested modes call for.

    The two full-brain flavours answer different questions and look genuinely
    different -- see `sequential.py:compute_full_brain_pc_loadings`. `full` is
    amplitude-free and reproduces the pool loadings where the pool is; `amplitude`
    is the raw covariance, which is partly a picture of where the signal is big.
    """
    if not needed:
        return []

    def _pool_mask() -> np.ndarray:
        # The noise pool sits inside the brain mask, so the full-volume support is
        # the two-level scatter of both.
        noise_pool_np = results.noise_pool_mask.cpu().numpy()
        if voxel_mask_np is None:
            return noise_pool_np
        combined = np.zeros(int(np.prod(volume_shape)), dtype=bool)
        combined[np.where(voxel_mask_np)[0][noise_pool_np]] = True
        return combined

    def _pool_set(suffix: str = "") -> ComponentMapSet | None:
        if results.pc_loadings_per_run is None:
            return None
        return ComponentMapSet(
            key="noise_pool",
            suffix=suffix,
            description="extraction-space (noise pool) loadings",
            maps_per_run=[
                ld.cpu().numpy() if torch.is_tensor(ld) else ld
                for ld in results.pc_loadings_per_run
            ],
            mask_flat=_pool_mask(),
            pool_space=True,
        )

    def _full_set(match_extraction: bool, suffix: str) -> ComponentMapSet:
        return ComponentMapSet(
            key="full" if match_extraction else "amplitude",
            suffix=suffix,
            description=(
                "full-brain, prepared as the extraction was (amplitude-free)"
                if match_extraction
                else "full-brain, raw covariance (amplitude-weighted)"
            ),
            maps_per_run=[
                ld.numpy()
                for ld in compute_full_brain_pc_loadings(
                    data=data_for_component_maps,
                    noise_pcs_per_run=results.noise_pcs_per_run,
                    run_starts=run_starts,
                    brain_mask=None,
                    verbose=False,
                    nuisance_per_run=nuisance_per_run,
                    match_extraction=match_extraction,
                )
            ],
            mask_flat=voxel_mask_np,
            pool_space=False,
        )

    can_refit = data_for_component_maps is not None
    if want_both and can_refit:
        # The pair worth comparing: same components, same voxels, one amplitude-free
        # and one amplitude-weighted.
        return [_full_set(True, ""), _full_set(False, "_amplitude")]

    if component_map_space == "full" and can_refit:
        sets = [_full_set(True, "")]
    elif component_map_space == "full_amplitude" and can_refit:
        sets = [_full_set(False, "")]
    else:
        sets = []

    if not sets:
        pool = _pool_set()
        return [pool] if pool is not None else []
    return sets


def save_denoising_results(
    results: DenoiseResults,
    output_prefix: str,
    volume_shape: tuple,
    affine: np.ndarray,
    run_starts: list[int],
    tr: float,
    data_for_component_maps: torch.Tensor | None = None,
    nuisance_per_run: list[torch.Tensor] | None = None,
    voxel_mask: torch.Tensor | None = None,
    plots_mode: str = "no",
    slice_axis: str = "x",
    slice_figures: bool = True,
    component_map_space: str = "full",
    noise_method: str = "pca",
    save_pcs_mode: str = "timecourse",
    condition_labels: list[str] | None = None,
    save_scree_plot: bool = True,
    save_r2_by_pc: bool = False,
    nii_ext: str = ".nii.gz",
    nifti_header: object | None = None,
):
    """
    Save denoising results to disk

    Parameters
    ----------
    results : DenoiseResults
        Denoising results
    output_prefix : str
        Output file prefix
    volume_shape : tuple
        Shape of 3D volume
    affine : np.ndarray
        Affine matrix for NIfTI files
    run_starts : list of int
        Starting timepoint for each run
    tr : float
        Repetition time in seconds
    data_for_component_maps : torch.Tensor, optional
        Full data tensor (n_voxels, n_timepoints). Required for
        component_map_space='full' to refit spatial weights to all voxels.
    voxel_mask : torch.Tensor, optional
        Voxel mask (if brain mask was used)
    plots_mode : str
        'no', 'yes' (summary only), or 'full' (summary + per-PC)
    component_map_space : str
        Spatial map source for plots: 'full' (refit to all voxels) or
        'noise_pool' (use extraction-space loadings)
    noise_method : str
        Noise component method label ('pca' or 'ica') for logging/metadata.
    save_pcs_mode : str
        'no', 'timecourse', 'spatial', or 'both'
    condition_labels : list of str, optional
        Labels for task conditions

    Returns
    -------
    output_files : dict
        Dictionary of output file paths
    """
    output_files = {}
    voxel_mask_np = voxel_mask.cpu().numpy() if voxel_mask is not None else None

    # Note: Results already have extreme R² voxels excluded via valid_voxel_mask
    # All results tensors are in the same space as the input data (no reallocation was done)
    # So we can use voxel_mask directly without modification

    # Helper to reshape flat data to volume
    def to_volume(flat_data):
        if voxel_mask_np is not None:
            vol = np.zeros(voxel_mask_np.shape[0], dtype=flat_data.dtype)
            vol[voxel_mask_np] = flat_data
        else:
            vol = flat_data
        return vol.reshape(volume_shape)

    # 1. Noise pool mask
    noise_pool_vol = to_volume(results.noise_pool_mask.cpu().numpy().astype(np.float32))
    noise_pool_path = f"{output_prefix}_noise_pool_mask{nii_ext}"
    save_nifti(noise_pool_vol, output_path=noise_pool_path, affine=affine, header=nifti_header)
    output_files["noise_pool_mask"] = noise_pool_path

    # 2. Criteria mask
    criteria_vol = to_volume(results.criteria_mask.cpu().numpy().astype(np.float32))
    criteria_path = f"{output_prefix}_criteria_mask{nii_ext}"
    save_nifti(criteria_vol, output_path=criteria_path, affine=affine, header=nifti_header)
    output_files["criteria_mask"] = criteria_path

    # 3. The two R² stacks. Each one carries its R² map, the ceiling built at
    # that R²'s own PC count, and the ratio, as labelled sub-briks -- so a map is
    # never read without the ceiling that makes it interpretable, and the two
    # ceilings can never be swapped (they have different denominators).
    #
    # NaN, not 0, where the ceiling was not estimable: "no ceiling here" and
    # "nothing reproduces here" are different findings and must stay distinct.
    def _save_r2_stack(key: str, r2_map, ceiling, explainable, r2_label: str) -> None:
        output_files[key] = save_r2_ceiling_stack(
            [(r2_map, r2_label), (ceiling, "noise_ceiling"), (explainable, "explainable_R2")],
            f"{output_prefix}_{key}{nii_ext}",
            volume_shape,
            affine,
            mask_flat=voxel_mask_np,
            header=nifti_header,
        )

    _save_r2_stack(
        "initial_r2",
        results.noise_pool_r2,
        results.initial_noise_ceiling,
        results.initial_explainable_r2,
        "initial_R2",
    )

    # The cleaned map (|R²| > 1 and invalid voxels zeroed) is the one to look at;
    # the raw sibling it used to be written beside differed nowhere else.
    if results.xval_r2_optimal_full is not None:
        _save_r2_stack(
            "xval_r2_optimal",
            results.xval_r2_optimal_full,
            results.noise_ceiling,
            results.explainable_r2,
            "xval_R2",
        )

    # 3d. Per-fold xval R² at optimal PCs (4D)
    if results.xval_r2_optimal_per_fold is not None:
        fold_vols = []
        for fold_idx in range(results.xval_r2_optimal_per_fold.shape[0]):
            fold_vol = to_volume(results.xval_r2_optimal_per_fold[fold_idx].astype(np.float32))
            fold_vols.append(fold_vol)

        fold_4d = np.stack(fold_vols, axis=-1)
        fold_path = f"{output_prefix}_xval_r2_optimal_per_fold{nii_ext}"
        save_nifti(fold_4d, output_path=fold_path, affine=affine, header=nifti_header)
        output_files["xval_r2_optimal_per_fold"] = fold_path

    # 3e. Per-voxel xval R² at every tested PC count (4D, sub-brik k = k PCs).
    # The selection curve is the median of this over criteria voxels; a flat
    # curve can hide a real gain in a small region, and only this file shows it.
    if save_r2_by_pc and results.xval_r2_per_voxel is not None:
        r2_by_pc_path = f"{output_prefix}_xval_r2_by_pc{nii_ext}"
        save_4d_nifti(
            np.asarray(results.xval_r2_per_voxel, dtype=np.float32),
            r2_by_pc_path,
            volume_shape,
            affine,
            mask_flat=voxel_mask_np,
            header=nifti_header,
            brick_labels=[f"npc{k:02d}" for k in range(results.xval_r2_per_voxel.shape[1])],
        )
        output_files["xval_r2_by_pc"] = r2_by_pc_path

    # 3f. Per-voxel clean-reference excess, when the diagnostic ran. Saved
    # unconditionally with it rather than behind another flag: the aggregate
    # curve can say an excess exists but not whether it is task signal the PCs
    # rescued or motion the projection took with it, and that question is the
    # reason to have run the diagnostic at all.
    if results.clean_reference_excess_per_voxel is not None:
        excess_path = f"{output_prefix}_clean_reference_excess{nii_ext}"
        excess = np.asarray(results.clean_reference_excess_per_voxel, dtype=np.float32)
        save_4d_nifti(
            excess,
            excess_path,
            volume_shape,
            affine,
            mask_flat=voxel_mask_np,
            header=nifti_header,
            brick_labels=[f"npc{k:02d}" for k in range(excess.shape[1])],
        )
        output_files["clean_reference_excess"] = excess_path

    # 4. CV R² arrays
    xval_r2_path = f"{output_prefix}_xval_r2_by_npcs.npy"
    np.save(xval_r2_path, results.xval_r2_by_n_components)
    output_files["xval_r2_by_npcs"] = xval_r2_path

    xval_r2_folds_path = f"{output_prefix}_xval_r2_per_fold.npy"
    np.save(xval_r2_folds_path, results.xval_r2_per_fold)
    output_files["xval_r2_per_fold"] = xval_r2_folds_path

    # 5. Metadata
    metadata = {
        **results.metadata,
        "optimal_n_components": results.optimal_n_components,
        "baseline_r2": results.baseline_r2,
        "optimal_r2": results.optimal_r2,
        "improvement": results.improvement,
        "volume_shape": list(volume_shape),
        "tr": tr,
        "run_starts": run_starts,
        "component_map_space": component_map_space,
        "noise_method": noise_method,
    }
    if condition_labels:
        metadata["condition_labels"] = condition_labels

    metadata_path = f"{output_prefix}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    output_files["metadata"] = metadata_path

    # The component spatial maps, resolved once per requested flavour, so the
    # saved NIfTI and the per-PC figures are the same numbers. They used to be
    # built separately -- the file from the noise-pool loadings, the figure from a
    # full-brain refit -- which made the two impossible to compare.
    component_map_sets = _resolve_component_maps(
        results=results,
        run_starts=run_starts,
        volume_shape=volume_shape,
        voxel_mask_np=voxel_mask_np,
        data_for_component_maps=data_for_component_maps,
        nuisance_per_run=nuisance_per_run,
        component_map_space=component_map_space,
        want_both=save_pcs_mode == "all" or plots_mode == "all",
        needed=save_pcs_mode in ["spatial", "both", "all"] or plots_mode in ["full", "all"],
    )

    # 6. Noise PCs (based on save_pcs_mode)
    if save_pcs_mode in ["timecourse", "both"]:
        pcs_path = f"{output_prefix}_noise_pcs.pt"
        torch.save(
            {
                "noise_pcs_per_run": results.noise_pcs_per_run,
                "optimal_n_components": results.optimal_n_components,
                "run_starts": run_starts,
            },
            pcs_path,
        )
        output_files["noise_pcs_timecourse"] = pcs_path

    if save_pcs_mode in ["spatial", "both", "all"]:
        # Every extracted component, not optimal+3: the figures show all of them,
        # and a map you cannot open beside its figure is no use. Sub-brik k is
        # PC k+1, the same component the PC{k+1:02d} figure draws.
        if component_map_sets:
            for map_set in component_map_sets:
                n_runs = len(map_set.maps_per_run)
                for run_idx, loadings_np in enumerate(map_set.maps_per_run):
                    n_pcs = int(loadings_np.shape[1])
                    pc_path = (
                        f"{output_prefix}_run{run_idx + 1:02d}_pc_weights{map_set.suffix}{nii_ext}"
                    )
                    save_4d_nifti(
                        np.asarray(loadings_np, dtype=np.float32),
                        pc_path,
                        volume_shape,
                        affine,
                        mask_flat=map_set.mask_flat,
                        header=nifti_header,
                        brick_labels=[f"PC{k + 1:02d}" for k in range(n_pcs)],
                    )
                    output_files[f"run{run_idx + 1}_pc_weights{map_set.suffix}"] = pc_path

                n_saved = int(map_set.maps_per_run[0].shape[1])
                print(
                    f"  Saved {n_saved} component spatial maps per run for {n_runs} runs"
                    f" -- {map_set.description}"
                )
        else:
            print("  Warning: PC loadings not available (run with return_loadings=True)")

    # 6b. Component timecourses as text (one file per run)
    #
    # Two files, because they answer different questions. The `_PCs.txt` file is
    # every extracted component, in figure order, so a component can be plotted
    # against its figure -- it exists even when the selection kept none, which is
    # when you most want to look. The `_selected_PCs.txt` file is the regressor
    # set downstream tools read (cli_utils.py:load_denoise_regressors), so it is
    # written only when there is something in it; an empty file there is a
    # silently broken design, not an empty nuisance model.
    n_runs = len(results.noise_pcs_per_run)
    n_selected_total = 0
    for run_idx, pcs in enumerate(results.noise_pcs_per_run):
        pcs_np = pcs.cpu().numpy() if torch.is_tensor(pcs) else pcs
        n_all = int(pcs_np.shape[1])
        n_selected = min(results.optimal_n_components, n_all)
        n_selected_total = n_selected

        all_txt_path = f"{output_prefix}_run{run_idx + 1:02d}_PCs.txt"
        with open(all_txt_path, "w") as f:
            f.write(f"# All extracted noise components for run {run_idx + 1}\n")
            f.write(f"# n_components: {n_all} (selected by cross-validation: {n_selected})\n")
            f.write(f"# Shape: {pcs_np.shape[0]} timepoints x {n_all} PCs\n")
            f.write(f"# Columns: PC1, PC2, ..., PC{n_all}\n")
            np.savetxt(f, pcs_np, fmt="%.6f", delimiter="\t")
        output_files[f"run{run_idx + 1}_pcs_txt"] = all_txt_path

        if n_selected > 0:
            selected_pcs = pcs_np[:, :n_selected]
            pc_txt_path = f"{output_prefix}_run{run_idx + 1:02d}_selected_PCs.txt"
            with open(pc_txt_path, "w") as f:
                f.write(f"# Selected noise PCs for run {run_idx + 1}\n")
                f.write(f"# n_components: {n_selected}\n")
                f.write(f"# Shape: {selected_pcs.shape[0]} timepoints x {n_selected} PCs\n")
                f.write(f"# Columns: PC1, PC2, ..., PC{n_selected}\n")
                np.savetxt(f, selected_pcs, fmt="%.6f", delimiter="\t")
            output_files[f"run{run_idx + 1}_selected_pcs_txt"] = pc_txt_path

    print(f"  Saved all component timecourses as text files for {n_runs} runs")
    if n_selected_total > 0:
        print(f"  Saved selected PCs ({results.optimal_n_components} PCs) for {n_runs} runs")
    else:
        print("  No components were selected, so no *_selected_PCs.txt was written")

    # 6c. Noise-pool PCA scree plot (default on)
    if save_scree_plot:
        scree_ratio = results.metadata.get("noise_pool_pca_scree_ratio_per_run")
        if scree_ratio is not None and len(scree_ratio) > 0:
            try:
                import matplotlib.pyplot as plt

                from fastfuncstuff.visualization import plot_noise_pool_pca_scree

                fig_prefix = f"{output_prefix}_figures"
                Path(fig_prefix).mkdir(parents=True, exist_ok=True)
                scree_path = f"{fig_prefix}/noise_pool_pca_scree.png"
                scree_fig = plot_noise_pool_pca_scree(
                    scree_ratio_per_run=scree_ratio,
                    variance_threshold=results.metadata.get("auto_component_var_threshold", None),
                    output_path=scree_path,
                )
                plt.close(scree_fig)
                output_files["noise_pool_pca_scree_plot"] = scree_path
                print(f"  Saved: {scree_path}")
            except Exception as e:
                print(f"  Warning: Could not save noise-pool PCA scree plot: {e}")

    # 6d. Noise-PC / task-design overlap. Answers "is my noise pool
    # task-correlated at all?", which is the premise behind -diag_clean_reference
    # and behind every argument about whether these PCs should be removed.
    overlap = results.metadata.get("pc_task_overlap")
    if overlap is not None:
        try:
            import matplotlib.pyplot as plt

            from fastfuncstuff.visualization import plot_pc_task_overlap

            fig_prefix = f"{output_prefix}_figures"
            Path(fig_prefix).mkdir(parents=True, exist_ok=True)
            overlap_path = f"{fig_prefix}/pc_task_overlap.png"
            # Split across figures at 5 runs each: grouped bars over 20
            # components are unreadable once there are many runs.
            overlap_figs = plot_pc_task_overlap(
                overlap,
                optimal_n_components=results.optimal_n_components,
                output_path=overlap_path,
            )
            for fig_i, ov_fig in enumerate(overlap_figs):
                plt.close(ov_fig)
                saved = (
                    overlap_path
                    if len(overlap_figs) == 1
                    else f"{fig_prefix}/pc_task_overlap_{fig_i + 1:02d}.png"
                )
                key = "pc_task_overlap_plot" + (
                    "" if len(overlap_figs) == 1 else f"_{fig_i + 1:02d}"
                )
                output_files[key] = saved
                print(f"  Saved: {saved}")
        except Exception as e:
            print(f"  Warning: Could not save PC/task overlap plot: {e}")

    # 7. Plots (based on plots_mode)
    if plots_mode in ["yes", "full", "all"]:
        try:
            from fastfuncstuff.visualization import plot_denoising_pcs, plot_denoising_summary

            # create figure prefix
            fig_prefix = f"{output_prefix}_figures"
            Path(fig_prefix).mkdir(parents=True, exist_ok=True)

            # Summary plot
            r2_cpu = results.noise_pool_r2.cpu().numpy()
            summary_fig = plot_denoising_summary(
                xval_r2_by_n_components=results.xval_r2_by_n_components,
                xval_r2_per_fold=results.xval_r2_per_fold,
                optimal_n_components=results.optimal_n_components,
                initial_r2_distribution=r2_cpu,
                r2_threshold=results.metadata["r2_threshold"],
                n_noise_voxels=results.metadata["n_noise_voxels"],
                n_criteria_voxels=results.metadata["n_criteria_voxels"],
                xval_r2_all_voxels=results.metadata.get("xval_r2_all_voxels"),
                xval_r2_clean_reference_excess=results.metadata.get(
                    "xval_r2_clean_reference_excess"
                ),
                clean_reference_ss_tot_fraction=results.metadata.get(
                    "clean_reference_ss_tot_fraction"
                ),
                min_gain=results.metadata.get("pc_selection_min_gain"),
                n_cv_folds=results.metadata.get("n_runs"),
                output_path=f"{fig_prefix}/denoising_summary.png",
            )
            output_files["denoising_summary_plot"] = f"{fig_prefix}/denoising_summary.png"
            import matplotlib.pyplot as plt

            plt.close(summary_fig)

            # Per-PC plots (only for "full"/"all" mode)
            if plots_mode in ["full", "all"]:
                # Convert PC tensors to CPU for plotting
                pcs_cpu = (
                    [pc.cpu() for pc in results.noise_pcs_per_run]
                    if results.noise_pcs_per_run
                    else None
                )

                # One set of figures per map flavour, from the same maps that were
                # saved as NIfTI, so a figure and the volume beside it are the same
                # numbers. Only pool-space maps need the second-level mask.
                for map_set in component_map_sets:
                    print(
                        f"  Component diagnostics: method={noise_method.upper()},"
                        f" maps={map_set.description}"
                    )
                    figure_prefix = f"{fig_prefix}/component_diagnostics{map_set.suffix}"
                    plot_denoising_pcs(
                        noise_pcs_per_run=pcs_cpu,
                        run_starts=run_starts,
                        component_variance_ratio_per_run=results.metadata.get(
                            "ic_variance_ratio_per_run"
                        ),
                        pc_weights_per_run=map_set.maps_per_run if slice_figures else None,
                        volume_shape=volume_shape if slice_figures else None,
                        voxel_mask=voxel_mask_np,
                        noise_pool_mask=(
                            results.noise_pool_mask.cpu().numpy() if map_set.pool_space else None
                        ),
                        n_pcs_to_show=results.metadata.get(
                            "extraction_max_components", results.metadata.get("max_components", 0)
                        ),
                        n_slices=3,
                        slice_axis=slice_axis,
                        tr=tr,
                        optimal_n_pcs=results.optimal_n_components,
                        output_prefix=figure_prefix,
                        affine=affine,
                        return_figs=False,
                    )
                    output_files[f"component_diagnostic_plots{map_set.suffix}"] = (
                        f"{figure_prefix}_PC*.png"
                    )

                if component_map_sets:
                    output_files["pc_diagnostic_plots"] = output_files[
                        f"component_diagnostic_plots{component_map_sets[0].suffix}"
                    ]

        except ImportError as e:
            print(f"  Warning: Could not import visualization module: {e}")
        except Exception as e:
            print(f"  Warning: Error creating plots: {e}")

    return output_files


def compute_bootstrap_se(
    data: torch.Tensor,
    design: torch.Tensor,
    n_task: int,
    n_boots: int = 100,
    chunk_size: int | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
) -> np.ndarray:
    """
    Compute bootstrap standard errors for beta coefficients.

    Uses residual bootstrap: resample residuals, add to fitted values, refit.

    Parameters
    ----------
    data : torch.Tensor
        (n_voxels, n_timepoints) fMRI data
    design : torch.Tensor
        (n_timepoints, n_regressors) full design matrix
    n_task : int
        Number of task regressors (first n columns)
    n_boots : int
        Number of bootstrap iterations
    chunk_size : int, optional
        Voxels per batch; planned by the memory module when None.
    device : torch.device
        Compute device
    verbose : bool
        Print progress

    Returns
    -------
    bootstrap_se : np.ndarray
        (n_voxels, n_task) standard error for each task beta
    """
    if device is None:
        device = get_device()

    n_voxels, n_timepoints = data.shape
    n_regressors = design.shape[1]

    if chunk_size is None:
        from fastfuncstuff.memory import estimate_chunk_size

        chunk_size = estimate_chunk_size(
            n_voxels=n_voxels,
            n_timepoints=n_timepoints,
            n_regressors=n_regressors,
            device=device,
            operation="glm",
        )

    # Running mean / sum of squared deviations (Welford) instead of keeping
    # every replicate: an (n_boots, V, n_task) store is 100x the betas, tens of
    # GB for a single-trial design at whole-brain size.
    boot_mean = np.zeros((n_voxels, n_task), dtype=np.float64)
    boot_m2 = np.zeros((n_voxels, n_task), dtype=np.float64)

    # Compute original fit once
    design_gpu = design.to(device)
    _XtX_inv = plinalg.inv(
        design_gpu.T @ design_gpu + 1e-6 * torch.eye(n_regressors, device=device)
    )

    if verbose:
        from tqdm import tqdm

        boot_iter = tqdm(range(n_boots), desc="  Bootstrap iterations")
    else:
        boot_iter = range(n_boots)

    for boot_idx in boot_iter:
        # Resample timepoints with replacement
        resample_idx = torch.randint(0, n_timepoints, (n_timepoints,), device=device)

        design_boot = design_gpu[resample_idx, :]
        XtX_inv_boot = plinalg.inv(
            design_boot.T @ design_boot + 1e-6 * torch.eye(n_regressors, device=device)
        )

        # Process in chunks
        for chunk_start in range(0, n_voxels, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_voxels)

            data_chunk = data[chunk_start:chunk_end, :].to(device)
            data_boot = data_chunk[:, resample_idx]

            # OLS fit
            betas_boot = (XtX_inv_boot @ design_boot.T @ data_boot.T).T  # (chunk, n_regressors)
            x = betas_boot[:, :n_task].cpu().numpy().astype(np.float64)
            mean = boot_mean[chunk_start:chunk_end]
            delta = x - mean
            mean += delta / (boot_idx + 1)
            boot_m2[chunk_start:chunk_end] += delta * (x - mean)

    # SE = population std across bootstrap samples (np.std's ddof=0).
    return np.sqrt(boot_m2 / n_boots).astype(np.float32)  # (n_voxels, n_task)


def compute_snr(
    betas: np.ndarray,
    residual_std: np.ndarray | None = None,
    bootstrap_se: np.ndarray | None = None,
) -> dict:
    """
    Compute SNR metrics from betas and noise estimates.

    Parameters
    ----------
    betas : np.ndarray
        (n_voxels, n_task) beta coefficients
    residual_std : np.ndarray, optional
        (n_voxels,) residual standard deviation
    bootstrap_se : np.ndarray, optional
        (n_voxels, n_task) bootstrap standard errors

    Returns
    -------
    snr_dict : dict
        'snr_residual': (n_voxels,) max|beta| / residual_std
        'snr_bootstrap': (n_voxels,) max(|beta| / bootstrap_se)
    """
    result = {}

    # Max absolute beta across conditions (the "signal")
    max_abs_beta = np.max(np.abs(betas), axis=1)  # (n_voxels,)

    # Residual-based SNR: signal / noise_floor
    if residual_std is not None:
        snr_residual = max_abs_beta / (residual_std + 1e-10)
        result["snr_residual"] = snr_residual

    # Bootstrap-based SNR: max of per-condition SNR
    if bootstrap_se is not None:
        # Per-condition SNR
        per_cond_snr = np.abs(betas) / (bootstrap_se + 1e-10)  # (n_voxels, n_task)
        snr_bootstrap = np.max(per_cond_snr, axis=1)  # (n_voxels,)
        result["snr_bootstrap"] = snr_bootstrap

    return result


def save_snr_outputs(
    snr_initial: dict,
    snr_denoised: dict,
    output_prefix: str,
    volume_shape: tuple,
    affine: np.ndarray,
    voxel_mask: torch.Tensor | None = None,
    create_plots: bool = True,
    nii_ext: str = ".nii.gz",
    nifti_header: object | None = None,
) -> dict:
    """
    Save SNR volumes and create before/after comparison plots.
    """
    output_files = {}
    voxel_mask_np = voxel_mask.cpu().numpy() if voxel_mask is not None else None

    def to_volume(flat_data):
        if voxel_mask_np is not None:
            vol = np.zeros(voxel_mask_np.shape[0], dtype=flat_data.dtype)
            vol[voxel_mask_np] = flat_data
        else:
            vol = flat_data
        return vol.reshape(volume_shape)

    # Save residual-based SNR volumes
    if "snr_residual" in snr_initial:
        snr_vol = to_volume(snr_initial["snr_residual"].astype(np.float32))
        snr_path = f"{output_prefix}_snr_residual_initial{nii_ext}"
        save_nifti(snr_vol, output_path=snr_path, affine=affine, header=nifti_header)
        output_files["snr_residual_initial"] = snr_path

    if "snr_residual" in snr_denoised:
        snr_vol = to_volume(snr_denoised["snr_residual"].astype(np.float32))
        snr_path = f"{output_prefix}_snr_residual_denoised{nii_ext}"
        save_nifti(snr_vol, output_path=snr_path, affine=affine, header=nifti_header)
        output_files["snr_residual_denoised"] = snr_path

    # Save bootstrap-based SNR volumes
    if "snr_bootstrap" in snr_initial:
        snr_vol = to_volume(snr_initial["snr_bootstrap"].astype(np.float32))
        snr_path = f"{output_prefix}_snr_bootstrap_initial{nii_ext}"
        save_nifti(snr_vol, output_path=snr_path, affine=affine, header=nifti_header)
        output_files["snr_bootstrap_initial"] = snr_path

    if "snr_bootstrap" in snr_denoised:
        snr_vol = to_volume(snr_denoised["snr_bootstrap"].astype(np.float32))
        snr_path = f"{output_prefix}_snr_bootstrap_denoised{nii_ext}"
        save_nifti(snr_vol, output_path=snr_path, affine=affine, header=nifti_header)
        output_files["snr_bootstrap_denoised"] = snr_path

    # Create scatter plots
    if create_plots:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # Residual-based SNR scatter
            if "snr_residual" in snr_initial and "snr_residual" in snr_denoised:
                ax = axes[0]
                x = snr_initial["snr_residual"]
                y = snr_denoised["snr_residual"]

                # Subsample for plotting if too many points
                if len(x) > 10000:
                    idx = np.random.choice(len(x), 10000, replace=False)
                    x_plot, y_plot = x[idx], y[idx]
                else:
                    x_plot, y_plot = x, y

                ax.scatter(x_plot, y_plot, alpha=0.3, s=1, c="steelblue")
                max_val = max(np.percentile(x, 99), np.percentile(y, 99))
                ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="unity")
                ax.set_xlabel("SNR (initial)")
                ax.set_ylabel("SNR (denoised)")
                ax.set_title(f"Residual-based SNR\nMean: {x.mean():.2f} → {y.mean():.2f}")
                ax.set_xlim(0, max_val)
                ax.set_ylim(0, max_val)
                ax.legend()

            # Bootstrap-based SNR scatter
            if "snr_bootstrap" in snr_initial and "snr_bootstrap" in snr_denoised:
                ax = axes[1]
                x = snr_initial["snr_bootstrap"]
                y = snr_denoised["snr_bootstrap"]

                if len(x) > 10000:
                    idx = np.random.choice(len(x), 10000, replace=False)
                    x_plot, y_plot = x[idx], y[idx]
                else:
                    x_plot, y_plot = x, y

                ax.scatter(x_plot, y_plot, alpha=0.3, s=1, c="darkorange")
                max_val = max(np.percentile(x, 99), np.percentile(y, 99))
                ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="unity")
                ax.set_xlabel("SNR (initial)")
                ax.set_ylabel("SNR (denoised)")
                ax.set_title(f"Bootstrap-based SNR\nMean: {x.mean():.2f} → {y.mean():.2f}")
                ax.set_xlim(0, max_val)
                ax.set_ylim(0, max_val)
                ax.legend()
            else:
                axes[1].text(
                    0.5,
                    0.5,
                    "Bootstrap SNR\nnot computed\n(use -numboots)",
                    ha="center",
                    va="center",
                    transform=axes[1].transAxes,
                )
                axes[1].set_title("Bootstrap-based SNR")

            plt.tight_layout()
            plot_path = f"{output_prefix}_snr_comparison.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            output_files["snr_plot"] = plot_path

        except Exception as e:
            print(f"  Warning: Could not create SNR plots: {e}")

    return output_files


def save_model_fit_outputs(
    results,  # GLMResults
    output_prefix: str,
    volume_shape: tuple,
    affine: np.ndarray,
    model_type: str,  # "initial" or "denoised"
    condition_labels: list[str] | None = None,
    voxel_mask: torch.Tensor | None = None,
    n_timepoints: int | None = None,
    n_regressors: int | None = None,
    bootstrap_se: np.ndarray | None = None,
    nii_ext: str = ".nii.gz",
    nifti_header: object | None = None,
):
    """
    Save GLM model fit outputs (betas, tstats) as NIfTI files with AFNI labeling

    AFNI-style output: betas and tstats are interleaved in a single 4D file
    with sub-bricks ordered as: [beta1, tstat1, beta2, tstat2, ...]

    Sub-brick labels and t-stat DOF are written into the AFNI extension
    in-script by save_nifti (no 3drefit dependency).

    Parameters
    ----------
    results : GLMResults
        GLM results from fit_glm
    output_prefix : str
        Output file prefix
    volume_shape : tuple
        Shape of 3D volume
    affine : np.ndarray
        Affine matrix for NIfTI files
    model_type : str
        "initial" or "denoised"
    condition_labels : list of str, optional
        Labels for task conditions
    voxel_mask : torch.Tensor, optional
        Voxel mask (if brain mask was used)
    n_timepoints : int, optional
        Number of timepoints (for DOF calculation)
    n_regressors : int, optional
        Total number of regressors in model (for DOF calculation)
    bootstrap_se : np.ndarray, optional
        Bootstrap standard errors (n_voxels, n_task) if available

    Returns
    -------
    output_files : dict
        Dictionary of output file paths
    """
    output_files = {}
    voxel_mask_np = voxel_mask.cpu().numpy() if voxel_mask is not None else None

    def to_volume(flat_data):
        if voxel_mask_np is not None:
            vol = np.zeros(voxel_mask_np.shape[0], dtype=flat_data.dtype)
            vol[voxel_mask_np] = flat_data
        else:
            vol = flat_data
        return vol.reshape(volume_shape)

    # Get number of task regressors (first n columns, rest are nuisance)
    betas = results.betas.cpu().numpy() if torch.is_tensor(results.betas) else results.betas
    n_total_regs = betas.shape[1]
    n_task = len(condition_labels) if condition_labels else n_total_regs

    # Get tstats if available
    has_tstats = results.tstats is not None
    if has_tstats:
        tstats = results.tstats.cpu().numpy() if torch.is_tensor(results.tstats) else results.tstats

    # Calculate DOF for t-statistics
    dof = None
    if n_timepoints is not None and n_regressors is not None:
        dof = n_timepoints - n_regressors

    # Build AFNI-style bucket file: interleaved betas and tstats
    # Sub-brick order: [beta1, tstat1, beta2, tstat2, ...]
    bucket_vols = []
    sub_brick_labels = []
    sub_brick_types = []  # 'coef' or 'tstat' for 3drefit

    for reg_idx in range(n_task):
        label = condition_labels[reg_idx] if condition_labels else f"reg{reg_idx}"

        # Add beta
        beta_vol = to_volume(betas[:, reg_idx].astype(np.float32))
        bucket_vols.append(beta_vol)
        sub_brick_labels.append(f"{label}#0_Coef")
        sub_brick_types.append("coef")

        # Add tstat (if available)
        if has_tstats:
            tstat_vol = to_volume(tstats[:, reg_idx].astype(np.float32))
            bucket_vols.append(tstat_vol)
            sub_brick_labels.append(f"{label}#0_Tstat")
            sub_brick_types.append("tstat")

    # Add bootstrap SE sub-bricks if available
    if bootstrap_se is not None:
        for reg_idx in range(n_task):
            label = condition_labels[reg_idx] if condition_labels else f"reg{reg_idx}"
            se_vol = to_volume(bootstrap_se[:, reg_idx].astype(np.float32))
            bucket_vols.append(se_vol)
            sub_brick_labels.append(f"{label}#0_SE")
            sub_brick_types.append("se")

    # Stack into 4D
    bucket_4d = np.stack(bucket_vols, axis=-1)
    bucket_path = f"{output_prefix}_{model_type}_bucket{nii_ext}"

    # AFNI sub-brick labels + t-stat DOF written in-script by save_nifti (no
    # 3drefit round-trip): tag each 'tstat' sub-brick as fitt(dof).
    from fastfuncstuff.io.afni import stat_type_to_stataux

    brick_stataux: dict[int, tuple[int, tuple[float, ...]]] | None = None
    if dof is not None:
        brick_stataux = {
            i: stat_type_to_stataux("fitt", (dof,))
            for i, sbtype in enumerate(sub_brick_types)
            if sbtype == "tstat"
        }

    save_nifti(
        bucket_4d,
        output_path=bucket_path,
        affine=affine,
        header=nifti_header,
        brick_labels=sub_brick_labels,
        brick_stataux=brick_stataux or None,
    )
    output_files[f"{model_type}_bucket"] = bucket_path

    return output_files


def _denoise_output_extension(
    input_files: list[str],
    prefix: str,
    automask: bool = False,
    cv_blur: float | None = None,
    noise_pool_blur: float = 0.0,
    paired: bool = False,
) -> str:
    from fastfuncstuff.cli_utils import domain_prefix
    from fastfuncstuff.io.gifti import is_gifti

    surface = [is_gifti(str(path).split("[")[0]) for path in input_files]
    if any(value != surface[0] for value in surface):
        raise ValueError(
            "-input runs mix surface and volume; pass the GIfTI runs with -surface_input"
        )
    ext = parse_prefix(prefix).nifti_ext
    if surface[0] or paired:
        # These blur or erode on a voxel grid, which a mesh (or the paired
        # volume-then-vertices layout) does not have.
        what = "paired -surface_input data" if paired else "surface data"
        if automask:
            raise ValueError(f"-automask is volume-only; use -mask/-surface_mask for {what}")
        if cv_blur is not None:
            raise ValueError(f"-cv_blur is volume-only; not available for {what}")
        if noise_pool_blur:
            raise ValueError(f"-noise_pool_blur is volume-only; not available for {what}")
    if paired:
        if surface[0]:
            raise ValueError("With -surface_input, -input takes the volume runs")
        if ext.endswith(".gii"):
            raise ValueError("Paired outputs take a NIfTI -prefix; the surface half is GIfTI")
        return ext
    # One rule for which domain a -prefix may name, shared with ffs_pyrf and
    # ffs_varpart; the volume-only flag checks above are this tool's own.
    return domain_prefix(prefix, surface=surface[0], what="-input").nifti_ext


def main():
    parser = create_parser()

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args()
    _resolve_component_count(args)

    requested_prefix = args.prefix
    pfx = parse_prefix(args.prefix)
    args.prefix = pfx.stem  # overwrite with clean stem

    print_header(args)

    # Parse and validate inputs
    input_files = parse_input_files(args.input)
    from fastfuncstuff.io.gifti import is_gifti

    surface_input = is_gifti(str(input_files[0]).split("[")[0])
    n_runs = len(input_files)
    validate_paired_surface_args(parser, args, n_runs)
    try:
        _nii_ext = _denoise_output_extension(
            input_files,
            requested_prefix,
            args.automask,
            args.cv_blur,
            args.noise_pool_blur,
            paired=bool(args.surface_input),
        )
    except ValueError as exc:
        parser.error(str(exc))

    if n_runs < 2:
        print("ERROR: At least 2 runs required for cross-validation")
        sys.exit(1)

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

    # Parse onset metadata (condition labels and durations)
    from fastfuncstuff.cli_utils import parse_timing_spec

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

    # Parse CV strategy
    cv_strategy = parse_cv_strategy(args.cv_strategy)

    # 1-based on the command line, 0-based everywhere inside.
    repeat_groups: list[list[int]] | None = None
    if args.repeat_groups:
        repeat_groups = []
        for spec in args.repeat_groups:
            try:
                runs = [int(token) - 1 for token in spec.replace(" ", "").split(",") if token]
            except ValueError:
                parser.error(f"-repeat_groups expects comma-separated run numbers, got {spec!r}")
            if len(runs) < 2:
                parser.error(f"-repeat_groups group {spec!r} needs at least two runs")
            repeat_groups.append(runs)

    # "auto" stays None so the library can size the floor off the curve it computes.
    if str(args.pc_min_gain).strip().lower() == "auto":
        pc_min_gain = None
    else:
        try:
            pc_min_gain = float(args.pc_min_gain)
        except ValueError:
            parser.error(f"-pc_min_gain must be 'auto' or a float, got {args.pc_min_gain!r}")
    if args.verb >= 1:
        print(f"  CV strategy: {cv_strategy}")

    # Resolve -cv_design before any data is loaded: a design with no cross-run
    # condition repeats cannot be scored in beta space, and finding that out
    # after the PC sweep wastes the whole run.
    trial_repeats = summarize_trial_repeats(all_onsets)
    cv_design = resolve_cv_design(
        args.cv_design,
        args.single_trials,
        trial_repeats,
        parameter="PC count",
        manual_hint=(
            "Set the component count directly with -pcstop -N (e.g. -pcstop -5), or "
            "give -events a trial_type column that repeats across runs (-event_cols) "
            "so there is something to cross-validate against."
        ),
        # Always printed, even at -verb 0: a silent switch between selection
        # designs is exactly the kind of thing that gets misread later.
        verbose=True,
    )

    # Pre-flight checks (before slow data loading)
    preflight_check(
        input_files=input_files,
        onset_files=onset_files,
        ortvec_files=[(f, label) for f, label in args.ortvec] if args.ortvec else None,
        hrf_opt_prefix=args.hrf_opt or None,
    )

    # No TF32: the PC search's raw-scale products (BOLD in the thousands against designs
    # orthogonal to the run means) lost half its curve on CUDA (GLMsingle bench unit 6883).
    device = setup_device(args.device, tf32=False)
    print(f"  Device: {device}")

    # ==========================================================================
    # Load data
    # ==========================================================================

    print()

    # Load and preprocess data using unified utility
    paired = None
    if args.surface_input:
        from fastfuncstuff.io.paired import load_paired_runs

        paired = load_paired_runs(
            input_files,
            args.surface_input,
            tr=args.tr,
            volume_mask=args.mask,
            surface_mask=args.surface_mask,
            blur_fwhm=args.do_blur,
            device=device,
            force_cpu=args.keep_on_cpu,
            load_threads=args.load_threads,
            drop_first=args.drop_first,
            drop_last=args.drop_last,
            surface_ext=".func.gii",
        )
        load_result = paired.volume
    else:
        load_result: LoadResult = load_and_preprocess_runs(
            input_files=input_files,
            tr=args.tr,
            mask_file=args.mask,
            blur_fwhm=args.do_blur,
            do_scale=False,  # Scaling will be applied later if requested
            device=device,
            force_cpu=args.keep_on_cpu,
            dry_run=args.dry_run,
            verbose=True,
            load_threads=args.load_threads,
            drop_first=args.drop_first,
            drop_last=args.drop_last,
        )

    # Modify prefix for dry run mode
    if args.dry_run:
        args.prefix = f"dry_run_{args.prefix}"

    # Extract loaded data. Paired runs present one pseudo-grid whose header
    # splits every saved map back into its volume and surface files.
    run_starts = load_result.run_starts
    affine = load_result.affine
    voxel_sizes = load_result.voxel_sizes
    n_timepoints = load_result.n_timepoints
    n_runs = load_result.n_runs
    if paired is not None:
        data = paired.data
        nifti_header = paired.header
        volume_shape = paired.header.shape
        mask, mask_flat = paired.mask, paired.mask_flat
        n_voxels = data.shape[0]
        keep_on_cpu = paired.keep_on_cpu
    else:
        data = load_result.data
        nifti_header = load_result.nifti_header
        volume_shape = load_result.volume_shape
        mask, mask_flat = load_result.mask, load_result.mask_flat
        n_voxels = load_result.n_voxels
        keep_on_cpu = load_result.keep_on_cpu
    # Neither a mesh nor the paired volume-then-vertices layout has slices to draw.
    slice_figures = not surface_input and paired is None

    # Only checkable now that the runs are loaded. A silently out-of-range index
    # would index the wrong run rather than fail.
    if repeat_groups is not None:
        for group in repeat_groups:
            bad = [index + 1 for index in group if not 0 <= index < n_runs]
            if bad:
                parser.error(f"-repeat_groups names run(s) {bad}, but only {n_runs} were loaded")
    if args.noise_ceiling == "repeat" and n_runs < 2:
        parser.error("-noise_ceiling repeat needs at least two runs")

    # Update args.tr with loaded value (for later use)
    if args.tr is None:
        args.tr = load_result.tr

    # Drop the loader's handle now that every field is unpacked. It is the only
    # other reference to the full-volume (n_voxels, n_timepoints) tensor, so
    # holding it means the automask/restrict_voxels shrinks below free nothing --
    # the pre-mask copy stays resident for the whole run and the two live
    # side by side (7.2 GiB + 2.9 GiB on a 5-run 763k-voxel dataset).
    del load_result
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

    # Timing was parsed before the load, so the -drop_first shift lands here,
    # before the HRF/design machinery reads the onsets.
    trim = trim_spec_from_args(args, tr=args.tr)
    apply_trim_to_timing(
        timing,
        trim,
        run_lengths_tr=run_lengths_from_starts(run_starts, n_timepoints),
        n_runs=n_runs,
    )
    all_onsets = timing.all_onsets

    # HRF model parsing needs the TR (FIR/TENT derive their basis count from it),
    # so it has to wait until the header has been read.
    from fastfuncstuff.cli_utils import (
        parse_hrf_model_args,
        resolve_hrf_library_spec,
        validate_hrf_compatibility,
    )

    # A duration-convolved library carries the boxcar itself, so the design
    # must be built from impulses -- and that has to reach the design builder,
    # not just the onset construction (see cli_utils.resolve_hrf_library_spec).
    args.hrf_library, model_durations, _raw_library = resolve_hrf_library_spec(args, durations)

    hrf_info = parse_hrf_model_args(
        hrf_model_arg=args.hrf_model,
        canonical_arg=args.canonical,
        durations=model_durations,
        condition_labels=condition_labels,
        tr=args.tr,
        fir_window_s=args.fir_duration,
    )

    hrf_model_name = hrf_info["hrf_model_name"]
    _hrf_params = hrf_info["hrf_params"]
    is_fir_model = hrf_info["is_fir_model"]
    fir_bot = hrf_info["fir_bot"]
    fir_top = hrf_info["fir_top"]
    n_basis = hrf_info["n_basis"]
    _condition_labels_full = hrf_info["condition_labels_full"]

    validate_hrf_compatibility(
        is_fir_model=is_fir_model,
        single_trial=args.single_trials,
        hrf_opt=args.hrf_opt,
    )

    # Compute automask if requested (before scaling, before brainthresh)
    if args.automask:
        if args.mask:
            print("ERROR: -automask and -mask are mutually exclusive")
            sys.exit(1)

        from fastfuncstuff.cli_utils import apply_automask

        print()
        print("Computing automask from mean EPI...")

        data, mask, mask_flat, n_voxels = apply_automask(
            data=data,
            run_starts=run_starts,
            volume_shape=volume_shape,
            mask_flat=mask_flat,
            verbose=True,
        )
        # Saved after the constant-voxel filter below, so the file on disk is
        # the voxel set actually analysed rather than the pre-filter automask.

    print()

    # Compute brainthresh intensity mask BEFORE scaling
    # This excludes low-intensity voxels from the noise pool.
    # Unrestricted, the noise pool is "every voxel with low task R²", which is
    # mostly air; those PCs are noise/ghosting, not shared nuisance structure.
    # GLMdenoise's 99th-percentile x 0.5 is the reference default, so apply it
    # unless the user has already restricted the voxel set some other way.
    if args.brainthresh is None and args.mask is None and not args.automask:
        args.brainthresh = [99.0, 0.5]
        print()
        print("No -mask / -automask / -brainthresh given: defaulting to")
        print("  -brainthresh 99 0.5 so background voxels stay out of the noise pool.")
        print("  Pass '-brainthresh 0 0' to disable the intensity cut entirely.")

    pool_restrict = None
    if args.brainthresh is not None:
        percentile, fraction = args.brainthresh
        print()
        print(f"Computing intensity threshold (brainthresh={percentile}, {fraction})...")

        # Compute mean intensity per voxel (across time)
        mean_intensity = data.mean(dim=1)  # Shape: (n_voxels,)

        # Get the percentile value
        percentile_value = torch.quantile(mean_intensity, percentile / 100.0)
        threshold = percentile_value * fraction

        # Create mask: True for voxels ABOVE threshold (valid voxels)
        pool_restrict = mean_intensity > threshold
        n_above = pool_restrict.sum().item()

        print(f"  {percentile:.0f}th percentile intensity: {percentile_value:.2f}")
        print(f"  Threshold ({fraction:.2f} × {percentile_value:.2f}): {threshold:.2f}")
        print(
            f"  Voxels above threshold: {n_above:,} of {n_voxels:,} ({n_above / n_voxels * 100:.1f}%)"
        )

    # Drop voxels with zero/low variance in ANY run (out-of-FoV background, the
    # empty corners of an oblique-rotated volume, dead slices). Excluding them
    # from the noise pool alone is not enough: they still reach the R² maps,
    # where SS_res = SS_tot = 0 scores them a spurious 1.0.
    from fastfuncstuff.cli_utils import find_constant_voxels, restrict_voxels

    print()
    print("Filtering voxels with invalid data in any run...")
    valid_per_run_mask = find_constant_voxels(data, run_starts)
    n_valid = int(valid_per_run_mask.sum().item())
    n_invalid = n_voxels - n_valid

    if n_invalid > 0:
        if args.keep_constant_voxels:
            print(
                f"  {n_invalid:,} voxels are zero/constant in at least one run "
                "(kept: -keep_constant_voxels); excluded from the noise pool"
            )
            pool_restrict = (
                valid_per_run_mask if pool_restrict is None else pool_restrict & valid_per_run_mask
            )
        else:
            print(f"  Removed {n_invalid:,} voxels with zero/constant values in any run")
            print(f"  Valid voxels: {n_valid:,} ({n_valid / n_voxels * 100:.1f}%)")
            data, mask, mask_flat, n_voxels = restrict_voxels(
                data, valid_per_run_mask, volume_shape, mask_flat
            )
            if pool_restrict is not None:
                pool_restrict = pool_restrict[valid_per_run_mask.to(pool_restrict.device)]

    # ROI restrictions ride the same channel as the intensity floor: that is the
    # one path (`intensity_mask`) every noise-pool consumer already narrows by,
    # the single-trial branch included.  Loaded here, after the constant-voxel
    # restriction, because the row domain is only final once that has run.
    if args.noise_pool_exclude or args.noise_pool_mask:
        if paired is not None or surface_input:
            sys.exit(
                "ERROR: -noise_pool_exclude / -noise_pool_mask are volume-only; they read a "
                "3D ROI\n       on the data's grid, and surface input has no such grid. Use "
                "-surface_mask to\n       restrict the analysis, or -noise_comps for "
                "components from a volume ROI."
            )
        from fastfuncstuff.cli_utils import roi_mask_on_data_rows

        print()
        print("Restricting the noise pool by ROI...")
        for path in args.noise_pool_mask or []:
            keep = roi_mask_on_data_rows(
                path,
                input_file=input_files[0],
                mask_flat=mask_flat,
                n_voxels=n_voxels,
                flag="-noise_pool_mask",
                device=device,
            ).to(data.device)
            pool_restrict = keep if pool_restrict is None else pool_restrict & keep
        for path in args.noise_pool_exclude or []:
            drop = roi_mask_on_data_rows(
                path,
                input_file=input_files[0],
                mask_flat=mask_flat,
                n_voxels=n_voxels,
                flag="-noise_pool_exclude",
                device=device,
            ).to(data.device)
            pool_restrict = ~drop if pool_restrict is None else pool_restrict & ~drop
        assert pool_restrict is not None  # one of the two loops ran
        n_left = int(pool_restrict.sum().item())
        print(f"  Noise pool may draw from {n_left:,} of {n_voxels:,} voxels before the R² cut")
        if n_left < args.min_noise_voxels:
            sys.exit(
                f"ERROR: only {n_left:,} voxels survive the noise-pool ROIs, below "
                f"-min_noise_voxels ({args.min_noise_voxels}).\n"
                "       Check that the ROI is in the same space as the data, not just the "
                "same grid."
            )

    if args.automask and mask is not None:
        save_nifti(
            mask.astype(np.float32),
            output_path=f"{args.prefix}_automask{_nii_ext}",
            affine=affine,
            header=nifti_header,
        )
        print(f"  Saved: {args.prefix}_automask{_nii_ext}")

    # Optional scaling
    if args.do_scale:
        print()
        data, _, scale_info = scale_to_percent_signal(
            data=data,
            run_starts=run_starts,
            max_scale=200.0,
            verbose=True,
        )

    print(f"  Data shape: {data.shape} ({n_voxels:,} voxels × {n_timepoints} timepoints)")
    print(f"  Volume shape: {volume_shape}")
    print(f"  Runs: {n_runs} starting at {run_starts}")

    # ==========================================================================
    # Load per-voxel HRFs if provided
    # ==========================================================================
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

        # Show HRF distribution
        unique_hrfs, counts = torch.unique(hrf_indices, return_counts=True)
        print(f"  HRF distribution across {len(unique_hrfs)} unique HRFs:")
        for hrf_idx, count in zip(unique_hrfs[:5].tolist(), counts[:5].tolist(), strict=False):
            print(f"    HRF {hrf_idx}: {count:,} voxels ({count / n_voxels * 100:.1f}%)")
        if len(unique_hrfs) > 5:
            print(f"    ... and {len(unique_hrfs) - 5} more HRFs")

    # ==========================================================================
    # Build design matrix
    # ==========================================================================

    # Design matrix structure:
    # - TASK regressors: Shared across all runs (e.g., ring_01, ring_02, ...)
    #   Shape: (n_total_timepoints, n_task_predictors)
    #   No padding needed - same columns used by all runs
    #
    # - NUISANCE regressors: Run-specific (polynomial drift per run)
    #   Stored as list: nuisance_per_run[i] = (n_timepoints_run_i, n_nuisance_cols)
    #   Column padding needed: All runs padded to max # of nuisance columns
    #
    # Total model: Y = X_task @ beta_task + X_nuisance @ beta_nuisance + error
    # Columns: n_task (shared) + n_nuisance_padded (run-specific, column-padded)

    print()
    print("Building design matrix...")

    # Apply onset rounding (after TR is known from data load)
    all_onsets = apply_onset_rounding(
        args, all_onsets, args.tr, args.microtime_offset, verbose=True
    )

    # Build design matrix based on HRF model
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
        hrf_opt=args.hrf_opt,
        hrf_library=hrf_library,
        hrf_indices=hrf_indices,
        n_voxels=n_voxels,
        microtime_offset=args.microtime_offset,
    )

    # --- Continuous stimulus vectors (-stim_event_vec / -stim_vec) ---
    # These join the TASK block, not the nuisance block, which is what makes the
    # noise pool and the PC selection treat an oscillating background as signal
    # to be explained rather than noise to be removed.
    from fastfuncstuff.design.stim_vec import (
        append_stim_vecs_to_task_design,
        collect_stim_vec_blocks,
    )

    stim_vec_blocks = collect_stim_vec_blocks(
        args, run_starts, n_timepoints, trim=trim, verbose=(args.verb >= 1)
    )
    stim_vec_labels: list[str] = []
    # One label per task COLUMN (conditions, then any stim vectors).
    task_column_labels = list(condition_labels)
    if stim_vec_blocks:
        # build_task_design_from_args returns exactly one of the two.
        if task_design is not None:
            n_task_before_vec = int(task_design.shape[1])
        else:
            assert designs_by_hrf is not None
            n_task_before_vec = int(next(iter(designs_by_hrf.values())).shape[1])
        task_design, designs_by_hrf, stim_vec_labels, stim_vec_groups = (
            append_stim_vecs_to_task_design(
                stim_vec_blocks,
                task_design=task_design,
                designs_by_hrf=designs_by_hrf,
                hrf_library=hrf_library,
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
        # condition_labels itself must stay pristine -- it is the CONDITION list,
        # consumed by create_single_trial_design and save_single_trial_results,
        # which would mistake an extra entry for an extra condition. The bucket
        # writer instead wants one label per task COLUMN, and can only be
        # extended when the two already line up (they do not under FIR/TENT,
        # where a single label covers n_basis columns).
        if len(condition_labels) == n_task_before_vec:
            task_column_labels = list(condition_labels) + bucket_labels_from_groups(stim_vec_groups)
        else:
            print(
                "  NOTE: stim vector betas are fit but not labelled in the bucket "
                "(multi-basis design)"
            )

    # Build polynomial nuisance regressors PER RUN
    # -------------------------------------------
    # CRITICAL: Nuisance regressors are RUN-SPECIFIC (each run has its own drift)
    # Different runs can have different # of columns (different polort based on duration)
    # We'll pad all to max # columns so they can be concatenated during CV

    nuisance_per_run = []
    max_nuisance_cols = 0  # Track max columns across all runs

    for run_idx in range(n_runs):
        start_tp = run_starts[run_idx]
        end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
        run_length = end_tp - start_tp

        # Auto-determine polort if not specified (per-run basis)
        if args.polort is None:
            run_duration = run_length * args.tr
            polort = auto_polort(run_duration, formula="afni")
        else:
            polort = args.polort

        if polort >= 0:
            poly = construct_polynomial_matrix(run_length, polort, device=device)
        else:
            poly = torch.zeros((run_length, 0), device=device)

        nuisance_per_run.append(poly)
        max_nuisance_cols = max(max_nuisance_cols, poly.shape[1])

    poly_per_run = [p.clone() for p in nuisance_per_run]
    max_poly_cols = max_nuisance_cols

    # Add user-supplied nuisance blocks (any of -ortvec / -ortvec_run / -ortvec_glob).
    nuisance_blocks_user = collect_nuisance_blocks(
        args,
        run_starts,
        n_timepoints,
        verbose=(args.verb >= 1),
        trim=trim,
    )
    if nuisance_blocks_user:
        for run_idx in range(n_runs):
            start_tp = run_starts[run_idx]
            end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
            run_length = end_tp - start_tp
            for block in nuisance_blocks_user:
                if block.n_columns == 0:
                    continue
                m = block.get_run(run_idx, run_length).copy()
                col_mean = m.mean(axis=0, keepdims=True)
                if np.max(np.abs(col_mean)) > 1e-4:
                    m = m - col_mean
                m_t = torch.from_numpy(m).to(
                    device=device,
                    dtype=nuisance_per_run[run_idx].dtype,
                )
                nuisance_per_run[run_idx] = torch.cat(
                    [nuisance_per_run[run_idx], m_t],
                    dim=1,
                )
            max_nuisance_cols = max(max_nuisance_cols, nuisance_per_run[run_idx].shape[1])

    # Counted off the matrix, not off the blocks: a -ortvec_run block contributes
    # its columns to one run, so summing the blocks would report them per run.
    max_ortvec_cols = max_nuisance_cols - max_poly_cols

    # Tissue-map components come last: their PCA projects out the polynomials and
    # user blocks above, so they carry only what those leave unexplained. From here
    # they are ordinary nuisance -- projected out of the initial fit, the training
    # runs, the held-out runs and the noise pool alike.
    if args.noise_comps:
        for block in collect_noise_comp_blocks(
            args,
            input_files,
            run_starts,
            [n.clone() for n in nuisance_per_run],
            trim=trim,
            device=device,
            verbose=(args.verb >= 1),
        ):
            for run_idx in range(n_runs):
                start_tp = run_starts[run_idx]
                end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
                m_t = torch.from_numpy(block.get_run(run_idx, end_tp - start_tp)).to(
                    device=device, dtype=nuisance_per_run[run_idx].dtype
                )
                nuisance_per_run[run_idx] = torch.cat([nuisance_per_run[run_idx], m_t], dim=1)
                max_nuisance_cols = max(max_nuisance_cols, nuisance_per_run[run_idx].shape[1])

    # Pad all runs to have same number of columns (for CV concatenation compatibility)
    # -------------------------------------------
    # PADDING STRUCTURE:
    # - Task columns: NO padding (shared across runs)
    # - Nuisance columns: YES padding (run-specific, must match for concatenation)
    #
    # Example: Run 0 has 3 poly cols, Run 1 has 4 poly cols → pad Run 0 to 4
    # This allows clean concatenation during CV: concat([run1_nuisance, run2_nuisance])

    for run_idx in range(n_runs):
        n_cols = nuisance_per_run[run_idx].shape[1]
        if n_cols < max_nuisance_cols:
            # Pad with zeros on the right (extra polynomial terms this run doesn't need)
            padding = torch.zeros(
                (nuisance_per_run[run_idx].shape[0], max_nuisance_cols - n_cols), device=device
            )
            nuisance_per_run[run_idx] = torch.cat([nuisance_per_run[run_idx], padding], dim=1)

    # -nuisance_scope test: the user blocks clean only the held-out runs. The full
    # list becomes the referee's nuisance; everything that trains, extracts or fits
    # from here on sees the polynomials alone.
    if args.single_trials and args.noise == "dictionary":
        print("ERROR: -noise dictionary is not implemented for -single_trials yet")
        sys.exit(1)
    test_nuisance_per_run: list[torch.Tensor] | None = None
    if args.nuisance_scope == "test" and max_nuisance_cols > max_poly_cols:
        if args.single_trials:
            print("ERROR: -nuisance_scope test is not implemented for -single_trials")
            sys.exit(1)
        test_nuisance_per_run = nuisance_per_run
        nuisance_per_run = [
            torch.cat(
                [p, torch.zeros((p.shape[0], max_poly_cols - p.shape[1]), device=device)], dim=1
            )
            for p in poly_per_run
        ]
        print(
            f"  -nuisance_scope test: {max_nuisance_cols - max_poly_cols} user nuisance columns per run "
            "projected out of held-out runs only"
        )

    # "10 nuisance (polynomial drift)" reads as ten drift terms, which it almost
    # never is -- it is the drift plus the user's own regressors, and the split is
    # what tells you whether the count is the one you asked for.
    n_shown_cols = nuisance_per_run[0].shape[1]
    if n_shown_cols == max_poly_cols:
        nuisance_label = "polynomial drift"
    else:
        parts = [f"{max_poly_cols} polynomial drift"]
        if max_ortvec_cols:
            parts.append(f"{max_ortvec_cols} ortvec")
        n_comp_cols = n_shown_cols - max_poly_cols - max_ortvec_cols
        if n_comp_cols:
            parts.append(f"{n_comp_cols} noise_comps")
        nuisance_label = " + ".join(parts)

    # Summary
    if task_design is not None:
        if is_fir_model:
            # FIR: Show structure, not all labels (too many)
            print(
                f"  Task predictors: {task_design.shape[1]} ({n_conditions} conditions × {n_basis} lags)"
            )
        else:
            # Canonical: Show condition names
            print(f"  Task predictors: {task_design.shape[1]} ({', '.join(condition_labels)})")
        print(f"  Nuisance predictors per run: {nuisance_per_run[0].shape[1]} ({nuisance_label})")
        print(
            f"  Total columns per run: {task_design.shape[1]} task + {nuisance_per_run[0].shape[1]} nuisance = {task_design.shape[1] + nuisance_per_run[0].shape[1]}"
        )
        designs_by_hrf = None
    else:
        # Per-HRF mode: get shape from first design matrix.
        # build_task_design_from_args returns exactly one of (task_design, designs_by_hrf).
        assert designs_by_hrf is not None
        first_hrf_idx = list(designs_by_hrf.keys())[0]
        n_task_cols = designs_by_hrf[first_hrf_idx].shape[1]
        print(f"  Task predictors: {n_task_cols} ({', '.join(condition_labels)})")
        print(f"  Nuisance predictors per run: {nuisance_per_run[0].shape[1]} ({nuisance_label})")
        print(
            f"  Total columns per run: {n_task_cols} task + {nuisance_per_run[0].shape[1]} nuisance = {n_task_cols + nuisance_per_run[0].shape[1]}"
        )

    design_plot_path: str | None = None
    if args.plots == "full":
        try:
            design_for_plot, selected_hrf_idx = _select_design_for_visualization(
                task_design=task_design,
                designs_by_hrf=designs_by_hrf,
                hrf_library=hrf_library,
            )
            design_plot_path = save_final_design_matrix_plot(
                output_prefix=args.prefix,
                task_design_to_plot=design_for_plot,
                nuisance_per_run=nuisance_per_run,
                run_starts=run_starts,
                selected_hrf_idx=selected_hrf_idx,
            )
            print(f"  Saved final design matrix image: {design_plot_path}")
        except Exception as exc:
            print(f"  Warning: could not save final design matrix image: {exc}")

    # ==========================================================================
    # Fit denoising model
    # ==========================================================================

    print()
    print("=" * 70)
    print("Fitting cross-validated denoising model...")
    print("=" * 70)

    # Memory strategy:
    # - PCA needs noise pool voxels loaded (subset of data - can't chunk)
    # - GLM fitting chunks voxels automatically via chunk_size
    # - PCs are cached timecourses (tiny memory footprint)
    # - For 16GB GPU: chunk_size=None (auto) works for most datasets
    # - When keep_on_cpu=True: set preload_data_to_device=False to avoid GPU OOM

    # CPU machines can also be memory constrained; use the same planner on all
    # backends instead of assuming every CPU can materialise the whole fit.
    from fastfuncstuff.memory import estimate_chunk_size

    chunk_size = estimate_chunk_size(
        n_voxels=n_voxels,
        n_timepoints=n_timepoints,
        n_regressors=max(1, n_conditions + args.max_comps),
        device=device,
        operation="xval",
        max_chunk_size=n_voxels,
        verbose=args.verb >= 2,
    )

    # -cv_blur: everything the PC search touches (noise-pool R², component
    # extraction, the sweep) reads cv_data; the final refit and every saved beta
    # read `data`. Safe because the components are *timecourses* — where they
    # came from does not change their validity as regressors for unblurred data.
    cv_data = data
    if args.cv_blur is not None:
        cv_data = blur_masked_data(
            data,
            fwhm_mm=args.cv_blur,
            volume_shape=volume_shape,
            voxel_sizes=voxel_sizes,
            mask_flat=mask_flat,
            run_starts=run_starts,
            device=device,
            verbose=args.verb >= 1,
        )
        print(f"  Selection stage uses {args.cv_blur} mm blurred data; final fit does not.")

    # Noise pool / criteria R² and its threshold (-pool_r2, -r2_threshold auto)
    pool_r2_source = None
    if args.pool_r2 == "onoff":
        from fastfuncstuff.glm.onoff import onoff_r2

        onoff_design, _ = build_task_design_from_args(
            hrf_model_name="GLMSINGLE", is_fir_model=False, fir_bot=None, fir_top=None,
            n_basis=None, all_onsets=all_onsets, stim_durations=model_durations,
            n_conditions=n_conditions, n_timepoints=n_timepoints, run_starts=run_starts,
            tr=args.tr, microtime_dt=args.microtime_dt, device=device,
            microtime_offset=args.microtime_offset,
        )  # fmt: skip
        assert onoff_design is not None
        pool_r2_source = onoff_r2(cv_data, onoff_design.sum(1), nuisance_per_run, run_starts)
        print(f"On-off R² (noise pool / criteria): median {pool_r2_source.nanmedian().item():.4f}")
    _resolve_r2_threshold(args, pool_r2_source)
    if args.r2_threshold == "auto" and not args.single_trials:
        print("ERROR: -r2_threshold auto with -pool_r2 xval needs -single_trials; give a number")
        sys.exit(1)

    # Fit denoising model
    if args.single_trials:
        # ========== SINGLE-TRIAL BETA-SPACE CV PATH ==========
        from fastfuncstuff.denoise.sequential import (
            extract_noise_ics_per_run,
            extract_noise_pcs_per_run,
        )
        from fastfuncstuff.glm.core import fit_glm
        from fastfuncstuff.glm.outputs import save_single_trial_results
        from fastfuncstuff.glm.ridge import create_single_trial_design
        from fastfuncstuff.glm.xval import (
            compute_xval_r2,
            compute_xval_r2_single_trials,
            generate_cv_splits,
            metric_higher_is_better,
            project_out_nuisance_per_run,
            single_trial_cv_helper,
        )

        print()
        print("=" * 70)
        print("Using beta-space cross-validation for PC selection")
        print("=" * 70)
        print()

        # 1. Build single-trial design (with optional per-voxel HRFs and derivatives)
        print("Building single-trial design...")
        st_design, trial_labels, trial_cond_ids, trial_run_ids, cond_design = (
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
                n_basis=n_basis if not is_fir_model else 1,  # FIR incompatible with single-trial
                microtime_onset=microtime_onset_bin,
            )
        )
        # Companion table describing every single-trial volume, in design order.
        from fastfuncstuff.design.trial_table import write_single_trial_event_table

        write_single_trial_event_table(
            args.prefix,
            args.events,
            run_starts,
            args.tr,
            **bids_event_kwargs(args),
            n_runs=n_runs,
            n_basis=n_basis if not is_fir_model else 1,
        )

        # Stim vectors ride along as extra always-fit task columns so the trial
        # betas are estimated with the background accounted for. n_trial_cols is
        # captured BEFORE the append: everything trial-indexed downstream
        # (trial_cond_ids, the trial table, the saved beta series) must only
        # ever see the first n_trial_cols columns.
        n_trial_cols = int(st_design.shape[-1])
        st_design, _st_vec_labels = append_stim_vecs_to_single_trial_design(
            stim_vec_blocks,
            st_design,
            hrf_library=hrf_library,
            hrf_model_name=hrf_model_name,
            is_fir_model=is_fir_model,
            n_basis=n_basis if not is_fir_model else 1,
            n_timepoints=n_timepoints,
            tr=args.tr,
            microtime_dt=args.microtime_dt,
            run_starts=run_starts,
            device=device,
            verbose=True,
            microtime_onset=microtime_onset_bin,
        )
        n_stim_vec_cols = int(st_design.shape[-1]) - n_trial_cols

        per_voxel_st = st_design.ndim == 3  # (n_unique_hrfs, n_timepoints, n_trials * n_basis)
        n_columns = (
            trial_labels.__len__() if hasattr(trial_labels, "__len__") else len(trial_labels)
        )
        n_basis_actual = n_basis if not is_fir_model else 1
        n_trials_actual = n_columns // n_basis_actual

        print(f"  Single-trial design: {st_design.shape}")
        print(f"  Total columns: {n_columns} ({n_trials_actual} trials × {n_basis_actual} basis)")
        print(f"  Condition design: {cond_design.shape}")

        # Pre-compute HRF group info for per-voxel path (used in steps 2, 5, 7)
        if per_voxel_st:
            # per_voxel_st (3D st_design) only occurs when hrf_index_per_voxel was
            # passed to create_single_trial_design, i.e. hrf_indices is not None.
            assert hrf_indices is not None
            hrf_indices_dev = hrf_indices.to(data.device)
            unique_hrfs = torch.unique(hrf_indices_dev).tolist()
            n_conditions_st = int(trial_cond_ids.max().item()) + 1
            print(f"  Per-voxel HRF mode: {len(unique_hrfs)} unique HRFs")

        cv_splits = generate_cv_splits(n_runs, strategy=cv_strategy, n_perms=args.n_perms)

        # Condition-level design per HRF group, built once and reused across every
        # PC count in the sweep below (rebuilding it per count is pure waste).
        _cond_design_by_hrf: dict[int, torch.Tensor] = {}

        def _condition_design_for_hrf(hrf_idx: int) -> torch.Tensor:
            cached = _cond_design_by_hrf.get(hrf_idx)
            if cached is None:
                hrf_st_design = st_design[hrf_idx][:, :n_trial_cols]  # (n_tp, n_trials)
                cached = torch.zeros(n_timepoints, n_conditions_st, device=device)
                for c in range(n_conditions_st):
                    cond_mask = trial_cond_ids == c
                    if cond_mask.sum() > 0:
                        cached[:, c] = hrf_st_design[:, cond_mask].sum(dim=1)
                _cond_design_by_hrf[hrf_idx] = cached
            return cached

        def condition_xval_r2(
            extra_pcs_per_run: list[torch.Tensor] | None = None,
            metric: str = "cod",
            verbose: bool = False,
        ) -> torch.Tensor:
            """Per-voxel timeseries CV R² on the condition-level design.

            Serves both noise-pool selection (no extra PCs) and, under
            ``-cv_design condition``, the scoring of each candidate PC count.
            """
            nuis = nuisance_per_run
            if extra_pcs_per_run is not None:
                nuis = [
                    torch.cat([n, p], dim=1)
                    for n, p in zip(nuisance_per_run, extra_pcs_per_run, strict=True)
                ]

            if not per_voxel_st:
                # Standard path: single condition design for all voxels
                projected_data, projected_cond_design = project_out_nuisance_per_run(
                    data=cv_data,
                    design=cond_design,
                    nuisance_per_run=nuis,
                    run_starts=run_starts,
                    device=cv_data.device,
                )
                xval_out = compute_xval_r2(
                    data=projected_data,
                    design_matrix=projected_cond_design,
                    run_starts=run_starts,
                    stim_indices=list(range(cond_design.shape[1])),
                    nuisance_indices=[],
                    cv_splits=cv_splits,
                    metric=metric,
                    zero_event_strategy=args.zero_event,
                    device=device,
                    verbose=False,
                )
                r2_out = xval_out["r2"]
                assert isinstance(
                    r2_out, torch.Tensor
                )  # "r2" key is always a tensor, unlike n_splits etc.
                r2_out = r2_out.to(device)
                del projected_data, projected_cond_design
                return r2_out

            # Per-voxel HRF path: each group needs its own condition design
            # (matches denoise.py fit_denoising_model per-HRF initial R² logic)
            r2_all = torch.zeros(cv_data.shape[0], device=device)
            for hrf_idx in unique_hrfs:
                voxel_mask = hrf_indices_dev == hrf_idx
                proj_data, proj_design = project_out_nuisance_per_run(
                    data=cv_data[voxel_mask],
                    design=_condition_design_for_hrf(hrf_idx),
                    nuisance_per_run=nuis,
                    run_starts=run_starts,
                    device=cv_data.device,
                )
                xval_group = compute_xval_r2(
                    data=proj_data,
                    design_matrix=proj_design,
                    run_starts=run_starts,
                    stim_indices=list(range(n_conditions_st)),
                    nuisance_indices=[],
                    cv_splits=cv_splits,
                    metric=metric,
                    zero_event_strategy=args.zero_event,
                    device=device,
                    verbose=False,
                )
                r2_group = xval_group["r2"]
                assert isinstance(r2_group, torch.Tensor)  # "r2" key is always a tensor
                r2_all[voxel_mask] = r2_group.to(device)
                if verbose:
                    print(
                        f"    HRF {hrf_idx}: {voxel_mask.sum().item():,} voxels, "
                        f"median R²={r2_group.median().item():.4f}"
                    )
                del proj_data, proj_design
            return r2_all

        # 2. Compute initial cross-validated R² for noise pool selection
        # Project out nuisance (polynomials) from both data and design, then
        # cross-validate with condition-level design (same approach as non-single-trial path)
        if pool_r2_source is not None:
            initial_r2 = pool_r2_source.to(device)
        else:
            print()
            print(
                "Computing cross-validated R² with condition-level design for noise pool selection..."
            )
            print("  (project-first nuisance removal, per run)")
            if per_voxel_st:
                print(f"  Computing per-HRF-group R² ({len(unique_hrfs)} groups)...")
            initial_r2 = condition_xval_r2(verbose=per_voxel_st)
            print(
                f"  Initial xval R²: mean={initial_r2.nanmean():.4f}, median={initial_r2.nanmedian():.4f}"
            )
            _resolve_r2_threshold(args, initial_r2)

        # 3. Select noise pool (R² < threshold)
        print()
        print(f"Selecting noise pool (R² < {args.r2_threshold})...")
        noise_pool_mask = initial_r2 < args.r2_threshold

        # Apply intensity threshold if provided
        if pool_restrict is not None:
            noise_pool_mask = noise_pool_mask & pool_restrict.to(device)

        n_noise = noise_pool_mask.sum().item()
        n_total = noise_pool_mask.numel()
        noise_fraction = n_noise / n_total

        print(f"  Noise pool: {n_noise:,} voxels ({100 * noise_fraction:.1f}%)")

        if n_noise < args.min_noise_voxels:
            print(f"ERROR: Insufficient noise voxels ({n_noise} < {args.min_noise_voxels})")
            sys.exit(1)

        if noise_fraction > args.max_noise_fraction:
            print(
                f"WARNING: Noise fraction ({noise_fraction:.2f}) exceeds max ({args.max_noise_fraction})"
            )
            print("  Consider increasing -r2_threshold or using -mask")

        # 4. Extract noise PCs from noise pool
        print()
        component_caps_per_run = None
        extraction_max_comps = args.max_comps
        noise_pool_scree_ratio_per_run = None
        if args.auto_component_caps:
            print("Estimating independent per-run component caps...")
            estimate_max_comps = (
                args.auto_component_estimate_max
                if args.auto_component_estimate_max is not None
                else max(args.max_comps, 2 * args.max_comps)
            )
            cap_info = estimate_noise_component_caps_per_run(
                data=cv_data,
                run_starts=run_starts,
                noise_pool_mask=noise_pool_mask,
                max_components=estimate_max_comps,
                nuisance_per_run=nuisance_per_run,
                min_components=args.auto_component_min,
                variance_threshold=args.auto_component_var_threshold,
                use_mp_prior=not args.auto_component_no_mp,
                device=device,
                verbose=True,
            )
            component_caps_per_run = cap_info.per_run_caps
            component_caps_per_run = [
                int(max(1, min(args.max_comps, c))) for c in component_caps_per_run
            ]
            extraction_max_comps = args.max_comps
            print(f"  Per-run caps: {component_caps_per_run}")
            print(
                f"  Decomposition estimate ceiling: {estimate_max_comps}; denoising sweep cap: {args.max_comps}"
            )
            print("  Per-run search diagnostics:")
            for run_i, cap in enumerate(component_caps_per_run):
                mp_cap = cap_info.mp_caps[run_i]
                mp_txt = f"n/a[{cap_info.mp_reasons[run_i]}]" if mp_cap is None else str(mp_cap)
                print(
                    f"    Run {run_i + 1}: cap={cap}, "
                    f"search {cap_info.search_final_max_per_run[run_i]}/{cap_info.search_ceiling_per_run[run_i]} "
                    f"in {cap_info.search_iterations[run_i]} iter "
                    f"(var={cap_info.variance_caps[run_i]}, "
                    f"erank={cap_info.entropy_rank_caps[run_i]}, mp={mp_txt})"
                )

        if args.scree_plot:
            scree_eval_max = (
                args.scree_max_comps
                if args.scree_max_comps is not None
                else (
                    args.auto_component_estimate_max
                    if args.auto_component_estimate_max is not None
                    else max(args.max_comps * 2, 60)
                )
            )
            scree_eval_max = max(5, int(scree_eval_max))
            try:
                noise_pool_scree_ratio_per_run = compute_noise_pool_pca_scree_per_run(
                    data=cv_data,
                    run_starts=run_starts,
                    noise_pool_mask=noise_pool_mask,
                    max_components=scree_eval_max,
                    nuisance_per_run=nuisance_per_run,
                    device=device,
                )
                print(
                    f"  Computed noise-pool PCA scree spectra (up to {scree_eval_max} components per run)"
                )
            except Exception as e:
                print(f"  Warning: Failed to compute noise-pool PCA scree spectra: {e}")

        print(
            f"Extracting noise components via {args.noise.upper()} "
            f"(up to {extraction_max_comps} for decomposition)"
        )
        want_noise_pool_maps = args.plots == "full" and args.component_map_space == "noise_pool"
        component_loadings_per_run = None
        ic_variance_ratio_per_run = None
        if args.noise == "pca":
            if want_noise_pool_maps:
                noise_pcs_per_run, component_loadings_per_run = extract_noise_pcs_per_run(
                    data=cv_data,
                    run_starts=run_starts,
                    noise_pool_mask=noise_pool_mask,
                    max_components=extraction_max_comps,
                    variance_threshold=args.variance_threshold,
                    return_loadings=True,
                    nuisance_per_run=nuisance_per_run,
                    component_caps_per_run=component_caps_per_run,
                    device=device,
                    verbose=args.verb >= 1,
                )
            else:
                noise_pcs_per_run = extract_noise_pcs_per_run(
                    data=cv_data,
                    run_starts=run_starts,
                    noise_pool_mask=noise_pool_mask,
                    max_components=extraction_max_comps,
                    variance_threshold=args.variance_threshold,
                    nuisance_per_run=nuisance_per_run,
                    component_caps_per_run=component_caps_per_run,
                    device=device,
                    verbose=args.verb >= 1,
                )
        else:
            if want_noise_pool_maps:
                noise_pcs_per_run, component_loadings_per_run, ic_variance_ratio_per_run = (
                    extract_noise_ics_per_run(
                        data=cv_data,
                        run_starts=run_starts,
                        noise_pool_mask=noise_pool_mask,
                        max_components=extraction_max_comps,
                        return_loadings=True,
                        return_variance_ratio=True,
                        nuisance_per_run=nuisance_per_run,
                        component_caps_per_run=component_caps_per_run,
                        ica_restarts=args.ica_restarts,
                        ica_max_iter=args.ica_max_iter,
                        ica_tol=args.ica_tol,
                        device=device,
                        verbose=args.verb >= 1,
                    )
                )
            else:
                noise_pcs_per_run, ic_variance_ratio_per_run = extract_noise_ics_per_run(
                    data=cv_data,
                    run_starts=run_starts,
                    noise_pool_mask=noise_pool_mask,
                    max_components=extraction_max_comps,
                    return_variance_ratio=True,
                    nuisance_per_run=nuisance_per_run,
                    component_caps_per_run=component_caps_per_run,
                    ica_restarts=args.ica_restarts,
                    ica_max_iter=args.ica_max_iter,
                    ica_tol=args.ica_tol,
                    device=device,
                    verbose=args.verb >= 1,
                )

        # 5. Score every candidate PC count (0..max_comps).
        print()
        print(f"Optimizing component count (0 to {args.max_comps})...")
        n_voxels_st = data.shape[0]
        n_pc_counts = args.max_comps + 1
        _hib = metric_higher_is_better(args.cv_metric)
        _metric_label = args.cv_metric.upper()

        # Criteria voxels come from the initial R² (always COD, computed at step 2),
        # not from the optimization metric.  This is the GLMsingle/GLMdenoise
        # pattern: criteria voxels are those with meaningful task signal.
        criteria_mask = (initial_r2 > args.r2_threshold).cpu()
        n_criteria = criteria_mask.sum().item()
        print(
            f"  Criteria voxels (initial R² > {args.r2_threshold}): "
            f"{n_criteria:,} / {n_voxels_st:,}"
        )
        if n_criteria == 0:
            print("  WARNING: No voxels meet criteria! Using all voxels.")
            criteria_mask = torch.ones(n_voxels_st, dtype=torch.bool)
            n_criteria = n_voxels_st

        def _pcs_for_count(n_pcs: int) -> list[torch.Tensor] | None:
            if n_pcs <= 0:
                return None
            return [noise_pcs_per_run[run_idx][:, :n_pcs] for run_idx in range(n_runs)]

        if cv_design == "single":
            # Beta-space CV: fit the single-trial model at every PC count, then score
            # held-out trial betas against same-condition training-run betas.
            print("  Scoring in single-trial beta space (-cv_design single)")

            # Determine n_trials from the design
            n_trials_st = n_trial_cols  # stim vector columns are not trials

            # Collect all betas: (n_pc_counts, n_voxels, n_trials) on CPU
            all_st_betas = torch.zeros(n_pc_counts, n_voxels_st, n_trials_st)

            # Every PC count's single-trial betas. The nuisance sets are nested (one more
            # component per run each count), so they come from one fit per HRF group plus
            # rank-one updates (glm/nested_nuisance.py); an ill-conditioned design falls
            # back to refitting each count.
            from fastfuncstuff.glm.nested_nuisance import betas_over_nested_nuisance

            def _refit(n_pcs: int, design_2d: torch.Tensor, rows) -> torch.Tensor:
                blocks = []
                for run_idx in range(n_runs):
                    run_nuisance = nuisance_per_run[run_idx]
                    if n_pcs > 0:
                        # PCs live with the data (host memory when it does not fit
                        # the card); the drift block is built on the compute device.
                        pcs = noise_pcs_per_run[run_idx][:, :n_pcs].to(run_nuisance.device)
                        run_nuisance = torch.cat([run_nuisance, pcs], dim=1)
                    blocks.append(run_nuisance)
                full_design = torch.cat([design_2d, torch.block_diag(*blocks)], dim=1)
                glm_results = fit_glm(
                    cv_data if rows is None else cv_data[rows],
                    full_design,
                    tr=args.tr,
                    max_poly_degree=-1,  # block-diag nuisance already has per-run constants
                    device=device,
                    verbose=False,
                    task_indices=list(range(design_2d.shape[1])),  # trials + stim vectors
                )
                assert glm_results.betas is not None  # set by fit_glm above
                return glm_results.betas[:, :n_trials_st].cpu()

            groups = (
                [(st_design[h], hrf_indices_dev == h) for h in unique_hrfs]
                if per_voxel_st
                else [(st_design, None)]
            )
            n_refit = 0
            for design_2d, rows in tqdm(
                groups, desc="  Fitting PC counts", disable=not args.verb >= 1
            ):
                betas = betas_over_nested_nuisance(
                    cv_data if rows is None else cv_data[rows],
                    design_2d,
                    nuisance_per_run,
                    noise_pcs_per_run,
                    run_starts,
                    n_pc_counts,
                    n_trials_st,
                    device=device,
                )
                if betas is None:
                    n_refit += 1
                    betas = torch.stack([_refit(n, design_2d, rows) for n in range(n_pc_counts)])
                if rows is None:
                    all_st_betas[:] = betas
                else:
                    all_st_betas[:, rows.cpu()] = betas
            if n_refit:
                print(f"  {n_refit} HRF group(s) refit per count (ill-conditioned design)")

            # Batch beta-space CV across all PC counts at once
            print("  Computing beta-space CV R² for all PC counts (batch)...")
            xval = single_trial_cv_helper(
                all_st_betas,
                trial_cond_ids,
                trial_run_ids,
                cv_splits,
                metric=args.cv_metric,
                zscore_by_run=args.zscore_by_run,
                reference_variant_idx=0,  # 0 PCs = unregularized baseline for z-score stats
                device=device,
                verbose=False,
            )
            r2_maps_st = xval["r2"].T.cpu()  # (n_voxels, n_pc_counts)
            del all_st_betas
        else:
            # Condition-level timeseries CV.  The PC count is a property of the
            # noise, not of the task parcellation, so it can be learned from the
            # design with the most leverage and applied to the single-trial fit
            # below.  This is the only path that works when conditions do not
            # repeat across runs (a held-out trial would have no target).
            print("  Scoring on the condition-level design (-cv_design condition)")
            r2_maps_st = torch.zeros(n_voxels_st, n_pc_counts)
            for n_pcs in tqdm(
                range(n_pc_counts), desc="  Scoring PC counts", disable=not args.verb >= 1
            ):
                r2_maps_st[:, n_pcs] = condition_xval_r2(
                    extra_pcs_per_run=_pcs_for_count(n_pcs),
                    metric=args.cv_metric,
                ).cpu()

        r2_criteria = r2_maps_st[criteria_mask, :]  # (n_criteria, n_pc_counts)
        r2_by_pc = r2_criteria.median(dim=0).values  # (n_pc_counts,)

        # For SSE, negate to get "xvaltrend" (higher = better), matching GLMsingle's
        # convention: xvaltrend = -median(glmbadness).  This lets the same pcstop
        # logic work for both directions.
        if not _hib:
            xvaltrend = -r2_by_pc  # negate SSE so higher = better
        else:
            xvaltrend = r2_by_pc

        print(f"  Baseline (0 PCs): median {_metric_label} = {r2_by_pc[0].item():.4f}")
        if _hib:
            best_idx = int(xvaltrend.argmax().item())
        else:
            best_idx = int(xvaltrend.argmax().item())
        print(f"  Best ({best_idx} PCs): median {_metric_label} = {r2_by_pc[best_idx].item():.4f}")

        # 6. Select optimal PC count using pcstop criterion
        # xvaltrend is always in "higher = better" convention here
        print()
        if args.pcstop < 0:
            # User override: use exactly abs(pcstop) PCs
            optimal_pcs = int(abs(args.pcstop))
            print(f"User-specified PC count: {optimal_pcs}")
        elif args.pcstop == 1.0:
            optimal_pcs = int(xvaltrend.argmax().item())
            print(f"Optimal PC count (argmax): {optimal_pcs}")
        else:
            # GLMdenoise-style: walk forward, track best, stop when within
            # pcstop fraction of the eventual max.  Operates on xvaltrend
            # (always higher = better regardless of original metric).
            curve = xvaltrend - xvaltrend[0]  # starts at 0 for 0 PCs
            mx = curve.max().item()
            best = float("-inf")
            optimal_pcs = 0
            for p in range(len(curve)):
                if curve[p].item() > best:
                    optimal_pcs = p
                    best = curve[p].item()
                    if best * args.pcstop >= mx:
                        break
            print(f"Optimal PC count (pcstop={args.pcstop}): {optimal_pcs}")

        # 7. Refit with optimal PC count and save — on the UNBLURRED data.
        if cv_data is not data:
            del cv_data  # a full second copy of the timeseries; selection is done with it
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print()
        print("Refitting with optimal PC count...")
        nuisance_blocks = []
        for run_idx in range(n_runs):
            run_nuisance = nuisance_per_run[run_idx]
            if optimal_pcs > 0:
                pcs = noise_pcs_per_run[run_idx][:, :optimal_pcs].to(run_nuisance.device)
                run_nuisance = torch.cat([run_nuisance, pcs], dim=1)
            nuisance_blocks.append(run_nuisance)
        nuisance_design_final = torch.block_diag(*nuisance_blocks)

        if not per_voxel_st:
            # Standard 2D path
            full_design_final = torch.cat([st_design, nuisance_design_final], dim=1)
            task_indices_final = list(range(st_design.shape[1]))  # trials + stim vectors
            glm_results_final = fit_glm(
                data,
                full_design_final,
                tr=args.tr,
                max_poly_degree=-1,  # block-diagonal nuisance already has per-run constants
                device=device,
                verbose=args.verb >= 1,
                task_indices=task_indices_final,
            )
            final_betas = glm_results_final.betas
            # fit_glm always populates betas; the Optional is for callers that
            # request a stats-only fit, which this is not.
            assert final_betas is not None
            # Trial-indexed from here on: drop the stim vector columns.
            final_betas = final_betas[:, :n_trial_cols]
        else:
            # Per-voxel HRF path: group by HRF index
            print(f"  Fitting {len(unique_hrfs)} HRF groups...")
            final_betas = torch.zeros(n_voxels_st, n_trial_cols, device=data.device)
            task_indices_final = list(range(n_trial_cols + n_stim_vec_cols))
            for i_hrf, hrf_idx in enumerate(
                tqdm(unique_hrfs, desc="  HRF groups", disable=not args.verb >= 1)
            ):
                voxel_mask = hrf_indices_dev == hrf_idx
                group_design_2d = st_design[hrf_idx]  # (n_tp, n_trials)
                full_design_final = torch.cat([group_design_2d, nuisance_design_final], dim=1)

                # Diagnostic for first HRF group
                if i_hrf == 0:
                    cond_num = plinalg.cond(full_design_final).item()
                    print(f"  Design: {full_design_final.shape}, cond#={cond_num:.1f}")
                    # Per-run nuisance shape (verify polynomials present)
                    print(
                        f"  Nuisance per-run shape: {nuisance_per_run[0].shape} "
                        f"(block-diag total: {nuisance_design_final.shape})"
                    )
                    # Check per-run design energy
                    for run_idx in range(n_runs):
                        start_tp = run_starts[run_idx]
                        end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
                        run_trial_mask = trial_run_ids == run_idx
                        run_design = group_design_2d[start_tp:end_tp, :n_trial_cols][
                            :, run_trial_mask
                        ]
                        design_energy = run_design.abs().sum().item()
                        n_nonzero = (run_design.abs() > 1e-6).sum().item()
                        data_run = data[voxel_mask][:, start_tp:end_tp]
                        print(
                            f"    Run {run_idx + 1}: trials={run_trial_mask.sum()}, "
                            f"design energy={design_energy:.1f}, nonzero={n_nonzero}, "
                            f"data std={data_run.std().item():.2f}"
                        )

                glm_results_final = fit_glm(
                    data[voxel_mask],
                    full_design_final,
                    tr=args.tr,
                    max_poly_degree=-1,  # block-diagonal nuisance already has per-run constants
                    device=device,
                    verbose=False,
                    task_indices=task_indices_final,
                )
                assert glm_results_final.betas is not None  # set by fit_glm above
                # final_betas lives with the data (host memory when it does not fit
                # the card); the mask and the fit come back on the compute device.
                final_betas[voxel_mask.to(final_betas.device)] = glm_results_final.betas[
                    :, :n_trial_cols
                ].to(final_betas.device)
            assert glm_results_final.r2 is not None  # set by fit_glm above
            print(f"  Complete. Mean R² = {glm_results_final.r2.mean().item():.3f}")

        # Per-run beta diagnostics (detect runs with degenerate betas)
        print()
        print("  Per-run beta diagnostics:")
        for run_idx in range(n_runs):
            run_trial_mask = (trial_run_ids == run_idx).to(final_betas.device)
            n_run_trials = run_trial_mask.sum().item()
            run_betas = final_betas[:, run_trial_mask]
            run_mean = run_betas.mean().item()
            run_std = run_betas.std().item()
            run_absmax = run_betas.abs().max().item()
            print(
                f"    Run {run_idx + 1}: {n_run_trials} trials, "
                f"mean={run_mean:.4f}, std={run_std:.4f}, |max|={run_absmax:.2f}"
            )

        # Compute final beta-space cross-validation
        # Always compute COD R² for interpretability. If optimization metric
        # differs (e.g. SSE), also compute and save that separately.
        print()
        print("Evaluating with cross-validation...")
        final_xval_cod = compute_xval_r2_single_trials(
            final_betas,
            trial_cond_ids,
            trial_run_ids,
            cv_splits,
            metric="cod",
            device=device,
            verbose=False,
        )
        final_r2_cod = final_xval_cod["r2"]
        assert isinstance(final_r2_cod, torch.Tensor)  # "r2" key is always a tensor

        final_xval_metric = None
        final_r2_metric: torch.Tensor | None = None
        if args.cv_metric != "cod":
            final_xval_metric = compute_xval_r2_single_trials(
                final_betas,
                trial_cond_ids,
                trial_run_ids,
                cv_splits,
                metric=args.cv_metric,
                device=device,
                verbose=False,
            )
            final_r2_metric = final_xval_metric["r2"]
            assert isinstance(final_r2_metric, torch.Tensor)

        # Print CV summary
        n_folds = len(cv_splits)
        n_test_trials = final_r2_cod.numel()
        print(
            f"  Beta-space CV R² (COD): mean={final_r2_cod.mean():.4f}, "
            f"median={final_r2_cod.median():.4f} "
            f"({n_test_trials} trials across {n_folds} folds)"
        )
        if final_r2_metric is not None:
            _ml = args.cv_metric.upper()
            print(
                f"  Beta-space CV {_ml}: mean={final_r2_metric.mean():.4f}, "
                f"median={final_r2_metric.median():.4f}"
            )

        # 7b. Beta-space noise ceiling. This path scores held-out trial betas,
        # so the ceiling is the NSD one -- the timeseries ceiling written by the
        # condition path would be in the wrong units here.
        beta_ceiling = None
        if args.noise_ceiling in ("auto", "ncsnr"):
            from fastfuncstuff.stats.noise_ceiling import beta_space_ceiling

            beta_ceiling = beta_space_ceiling(
                betas=final_betas.cpu(),
                condition_ids=trial_cond_ids.cpu(),
                run_ids=trial_run_ids.cpu(),
                cv_splits=cv_splits,
                # final_r2_cod is always a coefficient of determination, whatever
                # -cv_metric selected for the PC search, so the ratio is on scale.
                xval_r2=final_r2_cod.cpu(),
                zscore_by_run=args.zscore_by_run,
                metric="cod",
            )
            print()
            print(
                f"Noise ceiling (beta space, m={beta_ceiling.n_train_repeats:.1f} "
                "training trials/condition):"
            )
            print(f"  {beta_ceiling.result.summarize(beta_ceiling.explainable)}")
            for note in beta_ceiling.result.notes:
                print(f"  NOTE: {note}")

        # 8. Save outputs
        print()
        print("Saving single-trial outputs...")

        # Prepare voxel_mask for saving
        voxel_mask = None
        if mask is not None:
            voxel_mask = torch.from_numpy(mask.flatten().astype(bool))

        output_files = save_single_trial_results(
            betas=final_betas,
            xval_r2=final_r2_cod,
            trial_labels=trial_labels,
            trial_condition_ids=trial_cond_ids,
            trial_run_ids=trial_run_ids,
            condition_labels=condition_labels,
            output_prefix=args.prefix,
            volume_shape=volume_shape,
            affine=affine,
            voxel_mask=voxel_mask,
            nifti_header=nifti_header,
            nii_ext=_nii_ext,
        )

        if beta_ceiling is not None and beta_ceiling.result.n_usable:
            # Rewrite the R2 map save_single_trial_results just wrote, now with
            # the ceiling built from THAT map beside it as labelled sub-briks.
            # Same path on purpose: one canonical filename, and no way to read
            # the R2 without the ceiling that makes it interpretable.
            output_files["single_trial_xval"] = save_r2_ceiling_stack(
                [
                    (final_r2_cod, "xval_R2"),
                    (beta_ceiling.result.ceiling, "noise_ceiling"),
                    (beta_ceiling.explainable, "explainable_R2"),
                    (beta_ceiling.ncsnr_map, "ncsnr"),
                ],
                output_files["single_trial_xval"],
                volume_shape,
                affine,
                mask_flat=voxel_mask.numpy() if voxel_mask is not None else None,
                header=nifti_header,
            )
            output_files["single_trial_xval_r2"] = output_files["single_trial_xval"]

        # Also save PC selection curve
        np.save(f"{args.prefix}_pc_selection_curve.npy", r2_by_pc.cpu().numpy())
        output_files["pc_selection_curve"] = f"{args.prefix}_pc_selection_curve.npy"

        # Save diagnostic masks and initial R²
        # These help understand which voxels were used for noise pool vs criteria
        print()
        print("Saving diagnostic masks...")

        # Need to map data voxels back to 3D volume for saving
        if mask_flat is not None:
            mask_flat_np = mask_flat.cpu().numpy() if torch.is_tensor(mask_flat) else mask_flat

            # Helper to map data voxels to full volume
            def map_to_volume(data_1d, mask_1d):
                vol = np.zeros(mask_1d.size, dtype=data_1d.dtype)
                vol[mask_1d] = data_1d
                return vol

            def _to_vol(data_1d):
                return map_to_volume(data_1d, mask_flat_np).reshape(volume_shape)
        else:
            # No mask — data already has all voxels, just reshape
            def _to_vol(data_1d):
                return data_1d.reshape(volume_shape)

        # Save noise pool mask (low R² voxels used for PC extraction)
        noise_pool_vol = _to_vol(noise_pool_mask.cpu().numpy().astype(np.float32))
        save_nifti(
            noise_pool_vol,
            output_path=f"{args.prefix}_noise_pool_mask{_nii_ext}",
            affine=affine,
            header=nifti_header,
        )
        output_files["noise_pool_mask"] = f"{args.prefix}_noise_pool_mask{_nii_ext}"
        print(f"  Saved: noise pool mask ({noise_pool_mask.sum().item():,} voxels)")

        # Save initial criteria mask (voxels above R² threshold in any PC count)
        initial_criteria_vol = _to_vol(criteria_mask.cpu().numpy().astype(np.float32))
        save_nifti(
            initial_criteria_vol,
            output_path=f"{args.prefix}_initial_criteria_mask{_nii_ext}",
            affine=affine,
            header=nifti_header,
        )
        output_files["initial_criteria_mask"] = f"{args.prefix}_initial_criteria_mask{_nii_ext}"
        print(f"  Saved: initial criteria mask ({criteria_mask.sum().item():,} voxels)")

        # Save the R² that picked the noise pool (before denoising)
        initial_r2_vol = _to_vol(initial_r2.cpu().numpy())
        _r2_key = f"initial_{args.pool_r2}_r2"
        save_nifti(
            initial_r2_vol,
            output_path=f"{args.prefix}_{_r2_key}{_nii_ext}",
            affine=affine,
            header=nifti_header,
        )
        output_files[_r2_key] = f"{args.prefix}_{_r2_key}{_nii_ext}"
        print(f"  Saved: {_r2_key}")

        # Save optimization metric map if different from COD
        if final_r2_metric is not None:
            _ml = args.cv_metric.lower()
            _metric_vol = _to_vol(final_r2_metric.cpu().numpy())
            _metric_path = f"{args.prefix}_xval_{_ml}{_nii_ext}"
            save_nifti(_metric_vol, output_path=_metric_path, affine=affine, header=nifti_header)
            output_files[f"xval_{_ml}"] = _metric_path
            print(f"  Saved: xval {_ml} map")

        # Save per-run selected PCs as text files (for ridge -denoise consumption)
        for run_idx in range(n_runs):
            pcs = noise_pcs_per_run[run_idx]
            # extract_noise_{pcs,ics}_per_run's return type is a bool-flag-dependent
            # union (list vs. tuple) that ty can't resolve through the branches above.
            pcs_np = pcs.cpu().numpy() if torch.is_tensor(pcs) else pcs
            n_selected = min(optimal_pcs, pcs_np.shape[1])  # ty: ignore[missing-union-attribute]
            selected_pcs = pcs_np[:, :n_selected]
            pc_txt_path = f"{args.prefix}_run{run_idx + 1:02d}_selected_PCs.txt"
            with open(pc_txt_path, "w") as f:
                f.write(f"# Selected noise PCs for run {run_idx + 1}\n")
                f.write(f"# n_components: {n_selected}\n")
                f.write(
                    f"# Shape: {selected_pcs.shape[0]} timepoints x {selected_pcs.shape[1]} PCs\n"
                )
                np.savetxt(f, selected_pcs, fmt="%.6f", delimiter="\t")
            output_files[f"run{run_idx + 1}_selected_pcs_txt"] = pc_txt_path
        print(f"  Saved: per-run selected PCs ({optimal_pcs} PCs) for {n_runs} runs")

        # Save metadata
        metadata = {
            "optimal_pcs": int(optimal_pcs),
            "r2_threshold": args.r2_threshold,
            "r2_threshold_mode": args.r2_threshold_mode,
            "pool_r2": args.pool_r2,
            "n_noise_voxels": int(n_noise),
            "noise_fraction": float(noise_fraction),
            "pc_selection_curve": r2_by_pc.cpu().tolist(),
            "final_median_r2": float(final_r2_cod.median()),
            "cv_metric": args.cv_metric,
            "cv_blur_fwhm": args.cv_blur,
            "do_blur_fwhm": args.do_blur,
            "cv_design": cv_design,
            "cv_design_requested": args.cv_design,
            "trial_repeats": {
                "n_trials": trial_repeats.n_trials,
                "n_conditions": trial_repeats.n_conditions,
                "n_repeated_conditions": trial_repeats.n_repeated_conditions,
                "predictable_fraction": trial_repeats.predictable_fraction,
                "trials_per_condition": trial_repeats.trials_per_condition,
                "runs_per_condition": trial_repeats.runs_per_condition,
            },
            "noise_method": args.noise,
            "auto_component_caps": bool(args.auto_component_caps),
            "auto_component_estimate_max": int(estimate_max_comps)
            if args.auto_component_caps
            else None,
            "extraction_max_components": int(extraction_max_comps),
            "auto_component_caps_per_run": component_caps_per_run,
            "auto_component_variance_caps": cap_info.variance_caps
            if args.auto_component_caps
            else None,
            "auto_component_effective_rank_caps": cap_info.entropy_rank_caps
            if args.auto_component_caps
            else None,
            "auto_component_mp_caps": cap_info.mp_caps if args.auto_component_caps else None,
            "auto_component_mp_reasons": cap_info.mp_reasons if args.auto_component_caps else None,
            "auto_component_search_iterations": cap_info.search_iterations
            if args.auto_component_caps
            else None,
            "auto_component_search_final_max_per_run": cap_info.search_final_max_per_run
            if args.auto_component_caps
            else None,
            "auto_component_search_ceiling_per_run": cap_info.search_ceiling_per_run
            if args.auto_component_caps
            else None,
            "auto_component_min": int(args.auto_component_min),
            "auto_component_var_threshold": float(args.auto_component_var_threshold),
            "auto_component_use_mp": bool(not args.auto_component_no_mp),
            "component_map_space": args.component_map_space,
            "ic_variance_ratio_per_run": [
                v.detach().cpu().tolist() if torch.is_tensor(v) else list(v)
                for v in ic_variance_ratio_per_run
            ]
            if ic_variance_ratio_per_run is not None
            else None,
            "noise_pool_pca_scree_ratio_per_run": [
                v.detach().cpu().tolist() if torch.is_tensor(v) else list(v)
                for v in noise_pool_scree_ratio_per_run
            ]
            if noise_pool_scree_ratio_per_run is not None
            else None,
        }
        with open(f"{args.prefix}_denoise_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        output_files["denoise_metadata"] = f"{args.prefix}_denoise_metadata.json"

        if args.scree_plot and noise_pool_scree_ratio_per_run is not None:
            try:
                import matplotlib

                from fastfuncstuff.visualization import plot_noise_pool_pca_scree

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                figs_dir = f"{args.prefix}_figures"
                Path(figs_dir).mkdir(parents=True, exist_ok=True)
                scree_fig = plot_noise_pool_pca_scree(
                    scree_ratio_per_run=noise_pool_scree_ratio_per_run,
                    variance_threshold=args.auto_component_var_threshold,
                    output_path=f"{figs_dir}/noise_pool_pca_scree.png",
                )
                output_files["noise_pool_pca_scree_plot"] = f"{figs_dir}/noise_pool_pca_scree.png"
                plt.close(scree_fig)
                print(f"  Saved: {output_files['noise_pool_pca_scree_plot']}")
            except Exception as e:
                print(f"  Warning: Failed to save noise-pool PCA scree plot: {e}")

        # 9. Generate diagnostic plots (if requested)
        if args.plots in ["yes", "full"]:
            try:
                import matplotlib

                from fastfuncstuff.visualization import (
                    plot_denoising_pcs,
                    plot_denoising_summary,
                )

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                print()
                print("Generating diagnostic plots...")

                # Create figures directory
                figs_dir = f"{args.prefix}_figures"
                Path(figs_dir).mkdir(parents=True, exist_ok=True)

                # Prepare masks and data for plotting
                # The data has already been masked (e.g., 311,522 voxels from original 870k)
                # For spatial plots, we need to map these voxels back to 3D volume positions.
                mask_mismatch = False
                if mask_flat is not None:
                    mask_flat_np = (
                        mask_flat.cpu().numpy() if torch.is_tensor(mask_flat) else mask_flat
                    )
                    if mask_flat_np.sum() == data.shape[0]:
                        # mask_flat.sum() matches data size - good, can map back to volume
                        voxel_mask_np = mask_flat_np
                    else:
                        # Can't safely map data voxels back to 3D volume
                        print(
                            f"  Warning: Cannot map {data.shape[0]} data voxels to volume positions"
                        )
                        print(
                            f"    mask_flat.sum() = {mask_flat_np.sum()}, will generate timecourse plots only"
                        )
                        voxel_mask_np = None
                        mask_mismatch = True
                else:
                    voxel_mask_np = None

                noise_pool_mask_np = noise_pool_mask.cpu().numpy()

                # Create summary plot (CV R² curve)
                # Note: r2_by_pc is already computed and contains median R² across PC counts
                # For compatibility with plot_denoising_summary, we need to format it correctly
                xval_r2_by_n = r2_by_pc.cpu().numpy()
                # Create a dummy per-fold array (single-trial mode uses beta-space CV)
                xval_r2_per_fold = xval_r2_by_n.reshape(1, -1)

                # Get initial R² distribution (computed during noise pool selection)
                initial_r2_np = initial_r2.cpu().numpy() if initial_r2 is not None else None

                summary_fig = plot_denoising_summary(
                    xval_r2_by_n_components=xval_r2_by_n,
                    xval_r2_per_fold=xval_r2_per_fold,
                    optimal_n_components=optimal_pcs,
                    initial_r2_distribution=initial_r2_np,
                    r2_threshold=args.r2_threshold,
                    n_noise_voxels=int(n_noise),
                    n_criteria_voxels=int(n_criteria),
                    n_cv_folds=n_runs,
                    output_path=f"{figs_dir}/denoising_summary.png",
                )
                output_files["denoising_summary_plot"] = f"{figs_dir}/denoising_summary.png"
                plt.close(summary_fig)
                print(f"  Saved: {output_files['denoising_summary_plot']}")

                # Per-PC plots (only for "full" mode)
                if args.plots == "full":
                    # Convert PC tensors to CPU for plotting.
                    # extract_noise_{pcs,ics}_per_run's return type is a bool-flag-dependent
                    # union (list vs. tuple) that ty can't resolve through the branches above.
                    pcs_cpu = [pc.cpu() for pc in noise_pcs_per_run]  # ty: ignore[missing-union-attribute]
                    print(
                        f"  Component diagnostics: method={args.noise.upper()}, map_space={args.component_map_space}"
                    )

                    # A cortical sheet cannot be displayed as axial/sagittal slices.
                    if mask_mismatch or not slice_figures:
                        # Skip spatial weight computation - just plot timecourses
                        loadings_cpu = None
                        noise_pool_mask_for_plot = None
                    else:
                        if args.component_map_space == "full":
                            # Refit component weights on all data voxels
                            pc_loadings_brain = compute_full_brain_pc_loadings(
                                data=data,
                                noise_pcs_per_run=noise_pcs_per_run,
                                run_starts=run_starts,
                                brain_mask=None,
                                device=device,
                                verbose=args.verb >= 1,
                            )
                            loadings_cpu = [ld.numpy() for ld in pc_loadings_brain]
                            noise_pool_mask_for_plot = None
                        else:
                            loadings_cpu = (
                                [ld.cpu().numpy() for ld in component_loadings_per_run]
                                if component_loadings_per_run is not None
                                else None
                            )
                            noise_pool_mask_for_plot = noise_pool_mask_np

                    # Show all extracted components up to configured cap
                    n_pcs_to_show = args.max_comps

                    plot_denoising_pcs(
                        noise_pcs_per_run=pcs_cpu,
                        run_starts=run_starts,
                        component_variance_ratio_per_run=ic_variance_ratio_per_run,
                        pc_weights_per_run=loadings_cpu,  # None = no spatial maps
                        volume_shape=volume_shape if slice_figures else None,
                        voxel_mask=voxel_mask_np,
                        noise_pool_mask=noise_pool_mask_for_plot,
                        n_pcs_to_show=n_pcs_to_show,
                        n_slices=3,
                        slice_axis=args.plot_ax,
                        tr=args.tr,
                        optimal_n_pcs=optimal_pcs,
                        output_prefix=f"{args.prefix}_figures/component_diagnostics",
                        affine=affine,  # Carries voxel size and orientation both
                        return_figs=False,
                    )
                    output_files["component_diagnostic_plots"] = (
                        f"{args.prefix}_figures/component_diagnostics_PC*.png"
                    )
                    output_files["pc_diagnostic_plots"] = output_files["component_diagnostic_plots"]
                    print(f"  Saved: {output_files['component_diagnostic_plots']}")

            except ImportError as e:
                print(f"  Warning: Could not import visualization module: {e}")
            except Exception as e:
                print(f"  Warning: Error creating plots: {e}")

        print()
        print("=" * 70)
        print("✅ ffs_denoise (single-trial mode) Complete!")
        print("=" * 70)
        print(f"  Optimal PCs: {optimal_pcs}")
        print(f"  Final median beta-space R²: {final_r2_cod.median():.4f}")
        print()
        for key, path in output_files.items():
            print(f"  {key}: {path}")
        print("=" * 70)

        return  # Exit early - don't run standard pipeline

    elif designs_by_hrf is not None:
        # Per-voxel HRF mode: pass designs_by_hrf + hrf_indices
        # fit_denoising_model handles the per-HRF logic internally
        print()
        print(f"Fitting denoising model with per-voxel HRFs ({len(designs_by_hrf)} unique HRFs)...")

        results = fit_denoising_model(
            initial_r2=pool_r2_source,
            data=cv_data,
            designs_by_hrf=designs_by_hrf,
            hrf_indices=hrf_indices,
            run_starts=run_starts,
            tr=args.tr,
            r2_threshold=args.r2_threshold,
            zero_event_strategy=args.zero_event,
            clean_reference_diagnostic=args.diag_clean_reference,
            compute_task_overlap=args.plots in ("yes", "full", "all"),
            intensity_mask=pool_restrict,
            max_components=args.max_comps,
            variance_threshold=args.variance_threshold,
            compute_noise_ceiling=args.noise_ceiling in ("auto", "loro", "df", "repeat"),
            ceiling_method=args.noise_ceiling,
            nuisance=nuisance_per_run,
            test_nuisance=test_nuisance_per_run,
            component_count_method=args.component_count,
            spatial_geometry=dict(
                volume_shape=volume_shape, voxel_sizes=voxel_sizes, mask_flat=mask_flat
            ),
            count_smooth_fwhm=args.noise_pool_blur,
            dl_alpha=args.dl_alpha,
            dl_iter=args.dl_iter,
            min_noise_voxels=args.min_noise_voxels,
            max_noise_fraction=args.max_noise_fraction,
            pcstop=args.pcstop,
            pc_min_gain=pc_min_gain,
            repeat_groups=repeat_groups,
            pcR2cutoff=args.pcR2cutoff,
            noise_method=args.noise,
            auto_component_caps=args.auto_component_caps,
            auto_component_estimate_max=args.auto_component_estimate_max,
            auto_component_min=args.auto_component_min,
            auto_component_var_threshold=args.auto_component_var_threshold,
            auto_component_use_mp=(not args.auto_component_no_mp),
            ica_restarts=args.ica_restarts,
            ica_max_iter=args.ica_max_iter,
            ica_tol=args.ica_tol,
            compute_noise_pool_pca_scree=args.scree_plot,
            scree_max_components=args.scree_max_comps,
            cv_strategy=cv_strategy,
            n_perms=args.n_perms,
            r2_method=args.R2method,
            chunk_size=chunk_size,
            preload_data_to_device=not keep_on_cpu,
            return_loadings=(args.save_pcs in ["spatial", "both"] or args.plots == "full"),
            device=device,
            verbose=args.verb >= 1,
        )

    else:
        # Single HRF for all voxels (standard pipeline)
        results = fit_denoising_model(
            initial_r2=pool_r2_source,
            data=cv_data,
            design_matrix=task_design,
            run_starts=run_starts,
            tr=args.tr,
            r2_threshold=args.r2_threshold,
            zero_event_strategy=args.zero_event,
            clean_reference_diagnostic=args.diag_clean_reference,
            compute_task_overlap=args.plots in ("yes", "full", "all"),
            intensity_mask=pool_restrict,
            max_components=args.max_comps,
            variance_threshold=args.variance_threshold,
            compute_noise_ceiling=args.noise_ceiling in ("auto", "loro", "df", "repeat"),
            ceiling_method=args.noise_ceiling,
            nuisance=nuisance_per_run,
            test_nuisance=test_nuisance_per_run,
            component_count_method=args.component_count,
            spatial_geometry=dict(
                volume_shape=volume_shape, voxel_sizes=voxel_sizes, mask_flat=mask_flat
            ),
            count_smooth_fwhm=args.noise_pool_blur,
            dl_alpha=args.dl_alpha,
            dl_iter=args.dl_iter,
            min_noise_voxels=args.min_noise_voxels,
            max_noise_fraction=args.max_noise_fraction,
            pcstop=args.pcstop,
            pc_min_gain=pc_min_gain,
            repeat_groups=repeat_groups,
            pcR2cutoff=args.pcR2cutoff,
            noise_method=args.noise,
            auto_component_caps=args.auto_component_caps,
            auto_component_estimate_max=args.auto_component_estimate_max,
            auto_component_min=args.auto_component_min,
            auto_component_var_threshold=args.auto_component_var_threshold,
            auto_component_use_mp=(not args.auto_component_no_mp),
            ica_restarts=args.ica_restarts,
            ica_max_iter=args.ica_max_iter,
            ica_tol=args.ica_tol,
            compute_noise_pool_pca_scree=args.scree_plot,
            scree_max_components=args.scree_max_comps,
            cv_strategy=cv_strategy,
            n_perms=args.n_perms,
            r2_method=args.R2method,
            chunk_size=chunk_size,
            preload_data_to_device=not keep_on_cpu,
            return_loadings=(args.save_pcs in ["spatial", "both"] or args.plots == "full"),
            device=device,
            verbose=args.verb >= 1,
        )

    if getattr(results, "metadata", None) is not None:
        results.metadata["cv_blur_fwhm"] = args.cv_blur
        results.metadata["do_blur_fwhm"] = args.do_blur

    if cv_data is not data:
        del cv_data  # selection is done; the fits below all read unblurred `data`
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ==========================================================================
    # Save outputs
    # ==========================================================================

    print()
    print("Saving outputs...")

    output_dir = Path(args.prefix).parent
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    voxel_mask = None
    if mask is not None:
        voxel_mask = torch.from_numpy(mask.flatten().astype(bool))

    with spinner("Writing denoising results"):
        output_files = save_denoising_results(
            results=results,
            output_prefix=args.prefix,
            volume_shape=volume_shape,
            affine=affine,
            run_starts=run_starts,
            tr=args.tr,
            data_for_component_maps=data,
            # The same nuisance the components were extracted against, so the
            # amplitude-free maps can reproduce that preparation.
            nuisance_per_run=nuisance_per_run,
            voxel_mask=voxel_mask,
            plots_mode=args.plots,
            slice_axis=args.plot_ax,
            slice_figures=slice_figures,
            component_map_space=args.component_map_space,
            noise_method=args.noise,
            save_pcs_mode=args.save_pcs,
            condition_labels=condition_labels,
            save_scree_plot=args.scree_plot,
            save_r2_by_pc=args.save_r2_by_pc,
            nii_ext=_nii_ext,
            nifti_header=nifti_header,
        )

    if design_plot_path is not None:
        output_files["final_design_matrix_plot"] = design_plot_path

    # ==========================================================================
    # Save initial and final model fits (if requested or needed for SNR)
    # ==========================================================================

    # We need model fits if either save_model_fit or snr is requested
    need_model_fits = args.save_model_fit or args.snr

    # Clear GPU memory after saving denoising results
    # The results object and plotting may have left tensors on GPU
    if device.type == "cuda":
        # Move results tensors to CPU to free GPU memory
        if hasattr(results, "noise_pcs_per_run") and results.noise_pcs_per_run is not None:
            results.noise_pcs_per_run = [
                pc.cpu() if torch.is_tensor(pc) else pc for pc in results.noise_pcs_per_run
            ]
        if hasattr(results, "pc_loadings_per_run") and results.pc_loadings_per_run is not None:
            results.pc_loadings_per_run = [
                ld.cpu() if torch.is_tensor(ld) else ld for ld in results.pc_loadings_per_run
            ]

        # CRITICAL: Move main data tensor to CPU if it's on GPU
        # This frees up the largest allocation before model fitting
        if torch.is_tensor(data) and data.device.type == "cuda":
            data = data.cpu()
            if args.verb >= 1:
                print("  Moved data tensor to CPU to free GPU memory")

        torch.cuda.empty_cache()
        if args.verb >= 1:
            print("  Cleared GPU cache before model fitting")

    initial_results = None
    final_results = None
    initial_bootstrap_se = None
    final_bootstrap_se = None

    # Per-HRF mode: Skip model fitting for now (requires per-HRF GLM fitting)
    if designs_by_hrf is not None:
        print()
        print("⚠️  Skipping model fitting in per-HRF mode (not yet implemented)")
        print("   Denoising outputs (PCs, masks, R² maps) have been saved.")
        need_model_fits = False

    if need_model_fits:
        print()
        print("Fitting initial model (no denoising)...")

        from fastfuncstuff.glm.core import fit_glm

        # need_model_fits is forced False above when designs_by_hrf is not None,
        # so task_design (the mutually-exclusive alternative) is set here.
        assert task_design is not None

        # Build zero-padded nuisance for concatenated fit
        n_total_timepoints = data.shape[1]
        nuisance_padded_list = []
        current_tp = 0
        for run_nuisance in nuisance_per_run:
            run_length = run_nuisance.shape[0]
            n_cols = run_nuisance.shape[1]
            padded = torch.zeros((n_total_timepoints, n_cols), device=device)
            padded[current_tp : current_tp + run_length, :] = run_nuisance
            nuisance_padded_list.append(padded)
            current_tp += run_length
        nuisance_concat = torch.cat(nuisance_padded_list, dim=1)

        # Full design for initial fit
        full_design_initial = torch.cat([task_design, nuisance_concat], dim=1)
        n_task_cols = task_design.shape[1]
        n_total_regs_initial = full_design_initial.shape[1]

        initial_results = fit_glm(
            data=data,
            design=task_design,
            tr=args.tr,
            extra_regressors=nuisance_concat,
            want_residuals=True,  # Need residuals for SNR
            chunk_size=chunk_size,  # CPU: all voxels, GPU: auto-detect
            preload_data_to_device=False,  # ALWAYS stream from CPU for model fits (safer)
            device=device,
            verbose=False,
        )

        # Bootstrap SE for initial model
        if args.numboots > 0:
            print(f"  Computing bootstrap SE ({args.numboots} iterations)...")
            initial_bootstrap_se = compute_bootstrap_se(
                data=data,
                design=full_design_initial,
                n_task=n_task_cols,
                n_boots=args.numboots,
                device=device,
                verbose=args.verb >= 1,
            )

        if args.save_model_fit:
            with spinner("Writing initial model-fit outputs"):
                initial_files = save_model_fit_outputs(
                    results=initial_results,
                    output_prefix=args.prefix,
                    volume_shape=volume_shape,
                    affine=affine,
                    model_type="initial",
                    condition_labels=task_column_labels,
                    voxel_mask=voxel_mask,
                    n_timepoints=n_timepoints,
                    n_regressors=n_total_regs_initial,
                    bootstrap_se=initial_bootstrap_se,
                    nii_ext=_nii_ext,
                    nifti_header=nifti_header,
                )
            output_files.update(initial_files)

        # Final fit (with optimal denoising)
        print(f"Fitting final model (with {results.optimal_n_components} noise PCs)...")

        # Build combined nuisance with noise PCs for final fit
        n_pcs_optimal = results.optimal_n_components
        if n_pcs_optimal > 0:
            pc_padded_blocks = []
            for run_idx in range(n_runs):
                start_tp = run_starts[run_idx]
                end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
                run_length = end_tp - start_tp
                pcs_run = results.noise_pcs_per_run[run_idx][:, :n_pcs_optimal]

                padded = torch.zeros((n_timepoints, n_runs * n_pcs_optimal), device=device)
                start_col = run_idx * n_pcs_optimal
                end_col = start_col + n_pcs_optimal
                padded[start_tp:end_tp, start_col:end_col] = pcs_run

                pc_padded_blocks.append(padded)

            pc_concat = sum(pc_padded_blocks)

            if nuisance_concat is not None:
                nuisance_with_pcs = torch.cat([nuisance_concat, pc_concat], dim=1)
            else:
                nuisance_with_pcs = pc_concat
        else:
            nuisance_with_pcs = nuisance_concat

        full_design_final = torch.cat([task_design, nuisance_with_pcs], dim=1)
        n_total_regs_final = full_design_final.shape[1]

        final_results = fit_glm(
            data=data,
            design=task_design,
            tr=args.tr,
            extra_regressors=nuisance_with_pcs,
            want_residuals=True,  # Need residuals for SNR
            chunk_size=chunk_size,  # CPU: all voxels, GPU: auto-detect
            preload_data_to_device=False,  # ALWAYS stream from CPU for model fits (safer)
            device=device,
            verbose=False,
        )

        # Bootstrap SE for final model
        if args.numboots > 0:
            print(f"  Computing bootstrap SE for denoised model ({args.numboots} iterations)...")
            final_bootstrap_se = compute_bootstrap_se(
                data=data,
                design=full_design_final,
                n_task=n_task_cols,
                n_boots=args.numboots,
                device=device,
                verbose=args.verb >= 1,
            )

        if args.save_model_fit:
            with spinner("Writing final model-fit outputs"):
                final_files = save_model_fit_outputs(
                    results=final_results,
                    output_prefix=args.prefix,
                    volume_shape=volume_shape,
                    affine=affine,
                    model_type="denoised",
                    condition_labels=task_column_labels,
                    voxel_mask=voxel_mask,
                    n_timepoints=n_timepoints,
                    n_regressors=n_total_regs_final,
                    bootstrap_se=final_bootstrap_se,
                    nifti_header=nifti_header,
                    nii_ext=_nii_ext,
                )
            output_files.update(final_files)

    # ==========================================================================
    # Compute and save SNR (if requested)
    # ==========================================================================

    if args.snr and initial_results is not None and final_results is not None:
        print()
        print("Computing SNR metrics...")

        # Get betas and residuals
        initial_betas = initial_results.betas[:, :n_conditions].cpu().numpy()
        final_betas = final_results.betas[:, :n_conditions].cpu().numpy()

        # Residual std from MSE
        initial_residual_std = (
            torch.sqrt(initial_results.mse).cpu().numpy()
            if hasattr(initial_results, "mse") and initial_results.mse is not None
            else None
        )
        final_residual_std = (
            torch.sqrt(final_results.mse).cpu().numpy()
            if hasattr(final_results, "mse") and final_results.mse is not None
            else None
        )

        # If MSE not available, compute from residuals
        if initial_residual_std is None and initial_results.residuals is not None:
            initial_residual_std = initial_results.residuals.std(dim=1).cpu().numpy()
        if final_residual_std is None and final_results.residuals is not None:
            final_residual_std = final_results.residuals.std(dim=1).cpu().numpy()

        # Compute SNR
        snr_initial = compute_snr(
            betas=initial_betas,
            residual_std=initial_residual_std,
            bootstrap_se=initial_bootstrap_se,
        )
        snr_denoised = compute_snr(
            betas=final_betas,
            residual_std=final_residual_std,
            bootstrap_se=final_bootstrap_se,
        )

        # Report improvement
        if "snr_residual" in snr_initial and "snr_residual" in snr_denoised:
            mean_initial = snr_initial["snr_residual"].mean()
            mean_denoised = snr_denoised["snr_residual"].mean()
            print(
                f"  Residual-based SNR: {mean_initial:.2f} → {mean_denoised:.2f} ({(mean_denoised / mean_initial - 1) * 100:+.1f}%)"
            )

        if "snr_bootstrap" in snr_initial and "snr_bootstrap" in snr_denoised:
            mean_initial = snr_initial["snr_bootstrap"].mean()
            mean_denoised = snr_denoised["snr_bootstrap"].mean()
            print(
                f"  Bootstrap-based SNR: {mean_initial:.2f} → {mean_denoised:.2f} ({(mean_denoised / mean_initial - 1) * 100:+.1f}%)"
            )

        # Save SNR outputs
        with spinner("Writing SNR outputs"):
            snr_files = save_snr_outputs(
                snr_initial=snr_initial,
                snr_denoised=snr_denoised,
                output_prefix=args.prefix,
                volume_shape=volume_shape,
                affine=affine,
                voxel_mask=voxel_mask,
                create_plots=True,
                nii_ext=_nii_ext,
                nifti_header=nifti_header,
            )
        output_files.update(snr_files)

    from fastfuncstuff.cli_utils import print_cli_footer, print_cli_section

    print_cli_section("Output files")
    for output_type, filepath in output_files.items():
        print(f"  {output_type}: {filepath}")

    # Print summary
    print_cli_section("Summary")
    print(f"  Noise pool: {results.metadata['n_noise_voxels']:,} voxels")
    print(f"  Criteria: {results.metadata['n_criteria_voxels']:,} voxels")
    print(f"  Baseline R²: {results.baseline_r2:.4f}")
    print(f"  Optimal R²: {results.optimal_r2:.4f}")
    print(f"  Improvement: {results.improvement:+.4f}")
    print(f"  Optimal PCs: {results.optimal_n_components}")
    print_cli_footer("ffs_denoise")


if __name__ == "__main__":
    main()
