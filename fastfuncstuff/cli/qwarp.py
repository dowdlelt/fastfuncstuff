"""Command-line interface for qwarp_torch.

Provides a CLI similar to AFNI's 3dQwarp with PyTorch/GPU acceleration.

Usage:
    # Standard: separate base and source
    qwarp -base base.nii.gz -source source.nii.gz -prefix warped.nii.gz

    # Timeseries: single 4D file, first volume = base, warp all others
    qwarp -base epi_4d.nii.gz -prefix corrected.nii.gz

    # Timeseries with temporal smoothing and mean base
    qwarp -base epi_4d.nii.gz -prefix corrected.nii.gz -chainwarp \\
          -base_method mean -base_navg 10 -tsmooth 2.0
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shlex
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_deterministic_arg,
    add_device_arg,
    add_preallineate_args,
    add_recipe_arg,
    add_verbose_arg,
    add_warp_movie_args,
    apply_recipe_preset,
    build_warp_movie_recorder,
    collect_batch_jobs,
    enable_determinism,
    parse_prefix,
    preallineate_outputs,
    render_warp_movie,
    resolve_movie_path,
    run_batch_jobs,
    run_with_preallineate,
    setup_device,
    spinner,
)
from fastfuncstuff.memory import plan_nonlinear_memory
from fastfuncstuff.processing.affine import base_into_source_frame, resample_to_base_grid
from fastfuncstuff.processing.interp import WARP_INTERP_MODES, warp_image, warp_image_linear
from fastfuncstuff.processing.io import (
    load_image,
    save_image,
    save_warp_field,
    save_warp_series,
)
from fastfuncstuff.processing.mask import automask
from fastfuncstuff.processing.nwarpforge import _regrid_to_dxyz, load_warp, prepare_warp_for_grid
from fastfuncstuff.processing.prefiltered_interp import PREFILTERED
from fastfuncstuff.processing.warp import (
    QWARP_RECIPES,
    Padding3D,
    QwarpConfig,
    _compute_support_padding,
    _crop_padding,
    _pad_volume_faces,
    _padding_faces,
    qwarp,
)
from fastfuncstuff.processing.weight import _gaussian_smooth_3d
from fastfuncstuff.units import (
    blur_arg,
    to_patch,
    to_radius,
    to_voxels,
    voxdims_from_affine,
    voxels_arg,
)
from fastfuncstuff.utils import REGISTRATION_TF32, cpu_if_mps

_EPILOG = """\
WHICH NONLINEAR BACKEND
-----------------------
  ffs_qwarp (this)  Overlapping polynomial patches, AFNI 3dQwarp semantics. The
                    sharpest at fine local detail once the pair is already close.
  ffs_formwarp      ANTs SyN: one dense symmetric field, free inverse and halfway
                    warps. Better for large smooth deformations (subject->template).
  ffs_optiwarp      Optical flow: SOLVES for the field instead of optimizing a cost.
                    Fast and good at FINDING a deformation; it can hand off to this
                    engine (-final_qwarp) for the last half-voxel.
All three assume the pair is already affinely aligned -- run ffs_allineate first.

HOW THE LEVELS WORK (read before tuning anything)
-------------------------------------------------
Level 0 warps the whole volume as a single patch. Every level after that multiplies
the patch size by 0.75 and tiles the volume with 50%-overlapping patches, stopping
once a patch would be smaller than -minpatch (default 25 voxels; floor 5, forced
odd). So -minpatch sets the FINEST spatial scale the warp can express, and -maxlev
caps the level count regardless of what -minpatch would allow.

Three coupled knobs gate over-warping, and they act in different regimes -- tune
them together rather than substituting one for another:
  -penfac 0.033          Jacobian-energy penalty added to the cost. Ramps with the
                         level as lev^0.333 (capped at 3.21x), so it bites hardest
                         at the fine levels.
  -penalty_first_level 3 Levels below this run unpenalized (half strength at N).
  -hfactor_q 1.0         Shrinks the per-patch displacement bound as patches get
                         small. This, not -penfac, is what stops fine-scale
                         rippling. 1.0 disables it.

NOT ENOUGH WARP (structures still visibly misaligned)
-----------------------------------------------------
  * Small features unchanged, big ones fine: -minpatch is too coarse. A structure
    only moves independently if a patch is about its size -- drop -minpatch (25 ->
    13 or 9). Cost grows fast; each extra level is more, smaller patches.
  * Everything is slightly short of the target: the patches are converging early.
    Lower -batch_tol (1e-4 -> 1e-5) and/or raise -batch_iters (60 -> 120); add
    -workhard 0 -1 to double-pass every level (or -workhard 0 2 for the coarse
    ones only). -quintic gives the final level a more flexible basis.
  * The whole warp looks damped: -penfac too high for the data, or -hfactor_q too
    small. Try -penfac 0.01 (AFNI's own "more visibly warped" territory is ~0.001)
    and/or -hfactor_q 0.8. Raising -penalty_first_level lets more coarse levels
    deform freely before regularization engages.
  * Displacements pinned at a round number: you set -maxdisp, or -axweight is
    holding an axis down.
  * The cost is being spent on background: the default weight is "nonzero voxels of
    the base". Use -autoweight (automask, soft-edged by -autoweight_blur) or supply
    -useweight to put the cost where you care.
  * Big offsets were never there to fix: qwarp is a refinement. If the misalignment
    is many voxels and global, fix it affinely (ffs_allineate) or start from a flow
    field (ffs_optiwarp -final_qwarp), not with a bigger -penfac budget.

TOO MUCH WARP (anatomy distorted, ripples, folding)
---------------------------------------------------
  * High-frequency ripple at the finest scale: lower -hfactor_q (1.0 -> 0.5) and/or
    raise -minpatch. This is the fine-level regime; -penfac helps less here.
  * Broad implausible deformation: raise -penfac (0.033 -> 0.1+), lower
    -penalty_first_level (3 -> 1) so the penalty engages earlier, cap with
    -maxdisp N voxels.
  * The last level or two makes things worse: -early_stop rolls back and stops at
    the first level that degrades the global cost (off by default -- AFNI runs every
    level). -maxlev N is the deterministic version once you know where it turns.
  * Noise being chased: -blur BASE SRC (FWHM voxels) or -pblur to blur proportionally
    to the patch size at each level.
  * Distortion correction only: turn off the axes that cannot physically move
    (-noXdis/-noZdis for an AP phase encode), or soften with -axweight; with a
    rotation in play, feed -motparams / -affine so the PE direction is projected
    per volume instead of held axis-aligned.

WRONG-LOOKING WARP / CROSS-MODAL PAIRS
--------------------------------------
The default cost (-cost pearclp, clipped Pearson) assumes the two images brighten
together. For contrast-inverted pairs (EPI to anat) use -cost lpc or -cost mind (on
synthetic EPI-to-T1 warps of known truth both recovered ~60% of the field); for
same-contrast but locally varying gain use -cost lpa. lpa is not for inverted pairs:
its Gauss-Newton step targets positive correlation, so there it does not move, and
made to optimise lpa faithfully it lands further off than not moving at all (its
optimum mixes the brain outline, which correlates positively, with inverted tissue).
lpc and lpa are both the AFNI blok local Pearson;
-cost lpa_alt is the older Gaussian/box-neighborhood version, tuned by -lpa_sigma /
-lpa_kernel. Beyond the AFNI set the engine also optimizes -cost lncc (windowed
local NCC, -cc_radius), mse, and the two cross-modal descriptors -cost ngf (gradient
orientation) and -cost mind / mindssc (neighborhood self-similarity, -mind_radius) --
structurally different evidence when a Pearson variant cannot see the alignment. A
globally "good" cost with a locally wrong warp usually means the weight, not the cost.

TOO SLOW
--------
  * -pyramid 2 (or 4) solves the coarse levels on a downsampled volume -- the
    coarse levels are the compute bottleneck on 1mm anatomicals. Opt-in: validate
    against a non-pyramid run.
  * Raise -minpatch / set -maxlev: the finest level is the most expensive one.
  * -final linear instead of wsinc5 if output sharpness does not matter; -interp is
    already linear during optimization and raising it buys nothing.
  * Timeseries: -chainwarp with -chain_inilev N reuses the previous volume's warp
    and skips its coarse levels; -lookback N picks the best of the last N.
  * -compile pays a warmup cost and only pays off on long runs; -memcheck prints
    the memory estimate and exits.

DIAGNOSING A BAD RUN
--------------------
-save_intermediates writes the warp and warped image after every level to
{prefix}_levels/, -partials concatenates the per-level warped images into one 4D
"movie", and -partial_warps saves the per-level fields. Scrub through them to see
which level introduced the damage, then cut there with -maxlev (or -early_stop).
"""


def _split_level_args(argv: list[str]) -> list[str]:
    """3dQwarp's ``-workhard:0:4`` (or ``:4``, from level 0) as ``-workhard 0 4``."""
    out = []
    for a in argv:
        m = re.fullmatch(r"(-workhard|-superhard)(?::(\d+))?:(\d+)", a)
        out += [m[1], m[2] or "0", m[3]] if m else [a]
    return out


def _level_range(levels: list[int] | None) -> tuple[int, int] | None:
    """-workhard's arguments as (first, last): none means every level, one means from 0."""
    if levels is None:
        return None
    return (0, -1) if not levels else (0, levels[0]) if len(levels) == 1 else (levels[0], levels[1])


def parse_args(
    argv: list[str] | None = None, namespace: argparse.Namespace | None = None
) -> argparse.Namespace:
    p = FfsArgumentParser(
        prog="qwarp",
        description=(
            "GPU-accelerated nonlinear image registration (PyTorch port of AFNI 3dQwarp).\n"
            "\n"
            "Two modes of operation:\n"
            "  Standard:    qwarp -base T1.nii.gz -source T2.nii.gz -prefix out\n"
            "  Timeseries:  qwarp -base epi_4d.nii.gz -prefix out  (omit -source)\n"
            "\n"
            "In timeseries mode, the 4D input is split into volumes. By default vol[0]\n"
            "is the base and vol[1:] are warped to it. Use -base_method to build a\n"
            "mean/median base instead. Per-volume warps are saved alongside the 4D output."
        ),
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )

    # ── Input / Output ──────────────────────────────────────────────────
    g_io = p.add_argument_group(
        "Input / Output",
        "Required arguments for specifying images and output location.",
    )
    g_io.add_argument(
        "-base",
        default=None,
        help="Base (target/reference) image (.nii/.nii.gz) [required unless -batch]. "
        "If 4D and -source is omitted, enters timeseries mode",
    )
    g_io.add_argument(
        "-source",
        default=None,
        help="Source (moving) image to warp to the base. "
        "Omit for timeseries mode with a single 4D -base file",
    )
    g_io.add_argument(
        "-base_index",
        type=int,
        default=None,
        metavar="N",
        help="When -base is 4D and -source is provided, use volume N "
        "(0-indexed) from -base as the reference. E.g. -base_index 0 "
        "uses the first volume. Without this, a 4D -base with -source "
        "is an error",
    )
    g_io.add_argument(
        "-prefix",
        default=None,
        help="Output prefix [required unless -batch]. Produces {prefix}.nii.gz "
        "(warped image) and {prefix}_WARP*.nii.gz (displacement fields)",
    )
    g_io.add_argument(
        "-warp_prefix",
        "-warp-prefix",
        default=None,
        help="Name the warp outputs off THIS stem instead of -prefix. For the case "
        "where several sources write their own warped image but share one warp -- "
        "naming both off -prefix would have them overwrite each other's field.",
    )
    g_io.add_argument(
        "-matrix",
        "-1Dmatrix",
        "-1Dmatrix_apply",
        default=None,
        help="An .aff12.1D affine (as ffs_allineate -1Dmatrix_save writes) taking the "
        "SOURCE to the base. Given this, the source is NOT expected to be pre-aligned: "
        "the matrix is inverted and the BASE is resampled (wsinc5) onto the source's "
        "own grid, and the warp is estimated there, so the source keeps every voxel it "
        "acquired. Outputs are then on the SOURCE grid; carry them to base space with "
        "the warp applied first: ffs_nwarp -source src.nii -nwarp 'matrix.aff12.1D "
        "out_WARP.nii' -master base.nii. Not available in timeseries mode.",
    )
    add_preallineate_args(g_io, "ffs_qwarp")
    add_batch_args(
        g_io,
        tool="ffs_qwarp",
        what="patch-warp registrations",
        example="-base ref.nii.gz -source run2.nii.gz -prefix run2_nl.nii.gz",
        skip_note="-prefix / -warp_prefix",
    )
    g_io.add_argument(
        "-dxyz",
        type=float,
        default=None,
        metavar="MM",
        help="Force isotropic output voxel size (mm). Resamples the warped "
        "output to cover the same FOV at the new resolution. "
        "E.g., -dxyz 1.0 for 1mm isotropic output. Warp field is "
        "still saved at the base resolution",
    )
    g_io.add_argument(
        "-save_warp",
        action="store_true",
        default=True,
        help="Save displacement warp field(s) [default: yes]",
    )
    g_io.add_argument(
        "-no_save_warp", action="store_true", help="Do not save displacement warp field(s)"
    )
    g_io.add_argument(
        "-warp_format",
        "-warp-format",
        choices=["5d", "folder"],
        default="folder",
        help="Timeseries warp on-disk format: 'folder' = {prefix}_warps/ of numbered "
        "4D files (default, unchanged); '5d' = one {prefix}_WARP file (nx,ny,nz,T,3). "
        "Both are consumed by ffs_nwarp -nwarp and ffs_util_pcwarp. (5d holds the "
        "whole series in RAM before writing.)",
    )
    add_verbose_arg(g_io, default=1)

    # ── Timeseries Options ──────────────────────────────────────────────
    g_ts = p.add_argument_group(
        "Timeseries Options (only used when -source is omitted)",
        "Control how volumes are selected, how the base is constructed,\n"
        "and post-hoc temporal smoothing of warp fields.",
    )
    g_ts.add_argument(
        "-tprange",
        type=str,
        default=None,
        metavar="START,STOP[,STEP]",
        help="Select a subset of timepoints before processing. "
        "Uses Python slice syntax: '0,10' = first 10 vols, "
        "'0,-1,5' = every 5th vol, '100,200' = vols 100-199",
    )
    g_ts.add_argument(
        "-base_method",
        choices=["first", "mean", "median"],
        default="first",
        help="How to construct the reference base volume. "
        "'first' uses vol[0] as-is (only vol[1:] are warped). "
        "'mean'/'median' computes the base from the first N vols "
        "(see -base_navg), and ALL volumes are then warped to it "
        "[default: %(default)s]",
    )
    g_ts.add_argument(
        "-base_navg",
        type=int,
        default=0,
        metavar="N",
        help="Number of volumes to average for mean/median base. "
        "0 = use all volumes. E.g. -base_navg 10 uses vol[0..9] "
        "[default: %(default)s]",
    )
    g_ts.add_argument(
        "-chainwarp",
        action="store_true",
        help="Initialize each volume's warp from the previous volume's "
        "result. Useful when consecutive volumes are similar (e.g. "
        "fMRI timeseries) -- can speed convergence and improve "
        "temporal consistency",
    )
    g_ts.add_argument(
        "-chain_inilev",
        type=int,
        default=0,
        metavar="N",
        help="When using -chainwarp, skip to level N for chained volumes "
        "(2nd onward). The first volume gets the full multi-level "
        "treatment; subsequent volumes start at level N since the "
        "chained warp already provides coarse structure. E.g. "
        "-chain_inilev 5 skips levels 0-4 for chained volumes. "
        "0 = no skipping (default) [default: %(default)s]",
    )
    g_ts.add_argument(
        "-lookback",
        type=int,
        default=1,
        metavar="N",
        help="When using -chainwarp, choose the best initialization warp "
        "from the previous N volumes (based on which minimizes initial "
        "cost). Useful when distortion is rhythmic and the immediately "
        "preceding warp isn't the best starting point. Requires keeping "
        "N warps in CPU RAM. 1 = use only the previous volume's warp "
        "(classic chainwarp behavior) [default: %(default)s]",
    )
    g_ts.add_argument(
        "-tsmooth",
        type=float,
        default=0.0,
        metavar="SIGMA",
        help="Temporal Gaussian smoothing of warp fields AFTER registration. "
        "SIGMA is the width of the Gaussian kernel in units of volumes "
        "(TRs). E.g. -tsmooth 2.0 blends each warp with its neighbors "
        "using a Gaussian with sigma=2 TRs (~6 TR effective window). "
        "Saves BOTH original and smoothed outputs: "
        "{prefix}.nii.gz (original), {prefix}_tsmooth.nii.gz (smoothed), "
        "plus per-volume _WARP_tXXX and _WARPsmooth_tXXX warp files. "
        "0 = off [default: %(default)s]",
    )
    g_ts.add_argument(
        "-n_pcs",
        type=int,
        default=0,
        metavar="N",
        help="Extract N principal components from the 4D warp fields "
        "for use as regressors of no interest. PCs are extracted "
        "per active displacement axis (i.e. axes not disabled by "
        "-noXdis/-noYdis/-noZdis). When multiple axes are active, "
        "their warps are concatenated before PCA. Output is saved "
        "as {prefix}_warps/{basename}_warpPCs.1D with N columns. "
        "0 = off [default: %(default)s]",
    )

    # ── Warp Initialization ─────────────────────────────────────────────
    g_init = p.add_argument_group(
        "Warp Initialization",
        "Start registration from an existing warp field.",
    )
    g_init.add_argument(
        "-iniwarp",
        default=None,
        metavar="WARP.nii.gz",
        help="Load an initial warp displacement field and refine from there. "
        "The warp should be on the unpadded source grid in mm units",
    )

    # ── Registration Control ────────────────────────────────────────────
    g_reg = p.add_argument_group(
        "Registration Control",
        "Multi-level patch refinement parameters. The image is iteratively\n"
        "subdivided into smaller patches until minpatch is reached. Larger\n"
        "minpatch = smoother/faster, smaller = more detail/slower.",
    )
    g_reg.add_argument(
        "-minpatch",
        type=voxels_arg,
        default=25,
        metavar="SIZE",
        help="Minimum patch size in voxels (must be odd, >= 5), or a length such as 25mm. "
        "Smaller values allow finer warp detail but take longer. "
        "For fMRI timeseries, 35-75 is often sufficient "
        "[default: %(default)s]",
    )
    g_reg.add_argument(
        "-maxlev",
        type=int,
        default=666,
        metavar="N",
        help="Maximum number of refinement levels. Caps how many times "
        "patches are subdivided, even if minpatch has not been reached. "
        "E.g. -maxlev 2 does at most the global warp + 2 subdivision "
        "levels. 666 = no cap (auto from minpatch) [default: %(default)s]",
    )
    g_reg.add_argument(
        "-inilev",
        type=int,
        default=0,
        metavar="N",
        help="Skip the first N refinement levels (start at coarser patches). "
        "Useful to skip the expensive global warp if -iniwarp provides "
        "a good starting point [default: %(default)s]",
    )
    g_reg.add_argument(
        "-workhard",
        nargs="*",
        type=int,
        default=None,
        metavar="LEV",
        help="Go over levels START..END twice, e.g. -workhard 0 2 for the first three; "
        "END < 0 means through the last level, and -workhard alone means every level. "
        "3dQwarp's -workhard:0:2 works too",
    )
    g_reg.add_argument(
        "-superhard",
        nargs="*",
        type=int,
        default=None,
        metavar="LEV",
        help="Like -workhard with each of the two passes run twice, as 3dQwarp's hidden "
        "option does. Needs -patch_sweep afni (on in -qwarp_recipe afni and anat)",
    )
    g_reg.add_argument(
        "-pyramid",
        nargs="?",
        type=int,
        const=2,
        default=1,
        metavar="FACTOR",
        help="Multi-octave coarse-to-fine resolution pyramid. Builds a "
        "halving scale ladder from FACTOR down to full res "
        "(4 => 4,2,1; 2 => 2,1): the global warp is solved at the "
        "coarsest scale (factor**3 less work -- microtime), and each "
        "finer octave is seeded by the previous one so it only refines "
        "a few levels with fast early stopping. Bare -pyramid uses "
        "factor 2. Opt-in; validate against the non-pyramid result "
        "[default: off]",
    )
    g_reg.add_argument(
        "-early_stop",
        "-early-stop",
        action="store_true",
        help="Roll back and stop as soon as a refinement level worsens "
        "the global cost. By default ffs_qwarp runs every level "
        "(AFNI-style) even if one degrades the fit; with this flag the "
        "most expensive, sometimes counterproductive finest levels are "
        "skipped [default: off]",
    )
    g_reg.add_argument(
        "-nopad",
        action="store_true",
        help="Disable internal zero-padding of images. Padding adds ~12%% "
        "border to allow warps near edges. Disabling saves memory but "
        "may cause edge artifacts",
    )
    g_reg.add_argument(
        "-work_margin",
        type=int,
        default=None,
        metavar="NVOX",
        help="Blank voxels to leave around the brain on every face of the "
        "internal work grid, cropping the faces that already have more air "
        "than that. The default rule leaves a fraction of the *matrix* blank, "
        "which normalises the brain to about three quarters of the box "
        "whatever came in -- so a large-FOV volume keeps a rind of air that "
        "every refinement level pays for. Cost and memory are both linear in "
        "work-grid voxels. Must be at least the largest displacement the warp "
        "needs to find, or source anatomy is pulled in from outside the grid",
    )
    g_reg.add_argument(
        "-save_intermediates",
        action="store_true",
        help="After each refinement level, save the running warp field and "
        "warped source image to {prefix}_levels/. Files are labelled "
        "_lev00, _lev01, ... so you can inspect how the warp grows "
        "level by level (useful to spot over-warping or where to cut "
        "with -maxlev). In timeseries mode, only the FIRST volume's "
        "intermediates are saved (the loop would otherwise produce "
        "one set per volume — a lot of files)",
    )
    g_reg.add_argument(
        "-partials",
        action="store_true",
        help="Concatenate the resampled (warped) source from each "
        "refinement level into a single 4D file "
        "{prefix}_partials.nii.gz -- a level-by-level 'movie' of the "
        "warp converging. With -pyramid, covers the full-resolution "
        "refine levels.",
    )
    g_reg.add_argument(
        "-partial_warps",
        action="store_true",
        help="Save the warp field after each refinement level, as "
        "{prefix}_WARP_lev00.nii.gz, _WARP_lev01, ... (zero-padded "
        "level next to the prefix). Combine with -partials to save "
        "both warped images and warps per level.",
    )

    # ── Basis Functions ─────────────────────────────────────────────────
    g_basis = p.add_argument_group(
        "Basis Functions",
        "Control the polynomial basis used for warp parameterization.",
    )
    g_basis.add_argument(
        "-quintic",
        "-Qfinal",
        action="store_true",
        help="Use quintic (5th order) Hermite basis at the final "
        "refinement level. More flexible but slower [default: cubic]",
    )
    g_basis.add_argument(
        "-Qonly",
        action="store_true",
        help="Use the quintic basis at every level. Needs -patch_sweep afni (on in "
        "-qwarp_recipe afni and anat)",
    )
    g_basis.add_argument(
        "-nolite",
        action="store_true",
        help="Use full (non-lite) basis function sets. Lite uses fewer "
        "parameters per patch for speed; nolite uses all cross-terms",
    )

    # ── Interpolation ───────────────────────────────────────────────────
    g_interp = p.add_argument_group(
        "Interpolation",
        "Image interpolation kernels. These resample the image; they are\n"
        "independent of the warp basis above.",
    )
    g_interp.add_argument(
        "-final",
        choices=list(WARP_INTERP_MODES),
        default="wsinc5",
        help="Interpolation for the final warped output (one pass over "
        "the source through the total warp). [default: wsinc5, like "
        "3dQwarp]. Use 'linear' for speed.",
    )
    g_interp.add_argument(
        "-interp",
        # an o-Moms source would be filtered again at every cost evaluation
        choices=[m for m in WARP_INTERP_MODES if m not in PREFILTERED],
        default="linear",
        help="Interpolation used while sampling the source during "
        "optimization (cost evaluation). [default: linear, like "
        "3dQwarp]. Higher orders cost more for ~no output-quality "
        "gain (output sharpness is set by -final); the fused per-patch "
        "inner loop stays linear regardless.",
    )

    # ── Displacement Constraints ────────────────────────────────────────
    g_disp = p.add_argument_group(
        "Displacement Constraints",
        "Restrict which axes can warp and set displacement limits.\n"
        "For EPI distortion correction, typically only one axis has\n"
        "distortion (e.g. -noYdis -noZdis for AP phase-encode).",
    )
    g_disp.add_argument(
        "-noXdis", action="store_true", help="Disable displacement along X (left-right)"
    )
    g_disp.add_argument(
        "-noYdis", action="store_true", help="Disable displacement along Y (anterior-posterior)"
    )
    g_disp.add_argument(
        "-noZdis", action="store_true", help="Disable displacement along Z (inferior-superior)"
    )
    g_disp.add_argument(
        "-axweight",
        nargs=3,
        type=float,
        default=None,
        metavar=("WX", "WY", "WZ"),
        help="Per-axis displacement weights (0.0-1.0). Soft version of "
        "-noXdis etc. E.g. -axweight 1.0 0.2 0.0 allows full X, "
        "reduced Y, no Z",
    )
    g_disp.add_argument(
        "-maxdisp",
        type=voxels_arg,
        default=0.0,
        metavar="VOXELS",
        help="Hard limit on maximum displacement in voxels, or a length such as 10mm. 0 = no limit [default: %(default)s]",
    )
    g_disp.add_argument(
        "-motparams",
        type=str,
        default=None,
        metavar="FILE.1D",
        help="Motion parameters from 3dvolreg (-1Dfile output). "
        "6 columns: roll pitch yaw dS dL dP (degrees, mm). "
        "Used with -noXdis/-noYdis/-noZdis to dynamically adjust "
        "per-axis displacement weights based on head rotation. "
        "The disabled axes define the phase-encode direction; as "
        "the head rotates, distortion projects onto other axes. "
        "E.g. with -noXdis -noZdis (PE along Y/AP), a pitch rotation "
        "projects some distortion onto Z. Requires timeseries mode",
    )
    g_disp.add_argument(
        "-affine",
        type=str,
        default=None,
        metavar="MAT.aff12.1D",
        help="Single affine matrix (12 or 16 numbers, row-major) that "
        "aligns source to base — e.g. output of "
        "'3dAllineate -1Dmatrix_save' or '3dvolreg -1Dmatrix_save'. "
        "Same purpose as -motparams but for a single static rotation: "
        "with -noXdis/-noYdis/-noZdis defining the PE direction, the "
        "rotation component is extracted (polar decomposition) and "
        "used to project distortion onto each axis. Useful in "
        "standard (non-timeseries) mode after rigid pre-alignment. "
        "Mutually exclusive with -motparams",
    )
    g_disp.add_argument(
        "-invert_affine",
        action="store_true",
        help="Treat the -affine matrix as base->source (i.e. estimated "
        "head motion rather than the correction). The rotation is "
        "inverted before projection. Use this if your matrix maps "
        "the base into the source frame",
    )

    # ── Cost Function ───────────────────────────────────────────────────
    g_cost = p.add_argument_group(
        "Cost Function",
        "Similarity metric for comparing base and warped source.\n"
        "Pearson correlation variants work well for same-modality images.",
    )
    g_cost.add_argument(
        "-cost",
        "-cost_method",
        dest="cost",
        default=None,
        choices=sorted(QWARP_COST_ALIASES),
        metavar="NAME",
        help="Similarity metric, by name. The engine supports more costs than "
        "the one-flag-each shorthands below expose: pearclp/pcl (clipped "
        "Pearson, the default), pearson/pear, lpa, lpc, lpa_alt, and the "
        "neighbourhood metrics lncc (local NCC, tuned by -cc_radius), mse, "
        "ngf (normalized gradient field -- cross-modal, edge-driven), and "
        "mind / mindssc (self-similarity descriptors, cross-modal, tuned by "
        "-mind_radius). Gauss-Newton covers pearclp/pearson/lpa/lpa_alt/lncc; "
        "the rest fall back to Adam. Overrides the shorthand flags",
    )
    g_cost.add_argument(
        "-pcl",
        action="store_true",
        default=True,
        help="Clipped Pearson correlation: standard Pearson with negative "
        "values clipped to zero. Good default for most cases",
    )
    g_cost.add_argument("-pear", action="store_true", help="Plain (unclipped) Pearson correlation")
    g_cost.add_argument(
        "-lpa",
        action="store_true",
        help="Local Pearson Absolute (AFNI-faithful): local Pearson over a "
        "single global truncated-octahedron blok lattice (the same "
        "GA_BLOK / GA_pearson_local machinery 3dQwarp uses), Fisher-Z "
        "transform + |.|. Captures fine local structure",
    )
    g_cost.add_argument(
        "-lpc",
        action="store_true",
        help="Local Pearson Correlation (AFNI-faithful, cross-modal): same "
        "blok local Pearson as -lpa but signed (negated), for "
        "contrast-inverted base/source (e.g. EPI-to-anat)",
    )
    g_cost.add_argument(
        "-lpa_alt",
        action="store_true",
        help="Older LPA: local Pearson via separable Gaussian/box "
        "convolution neighborhoods (not blok-based). Kept for "
        "comparison; tune with -lpa_sigma / -lpa_kernel",
    )
    g_cost.add_argument(
        "-lpa_sigma",
        type=voxels_arg,
        default=4.0,
        metavar="VOXELS",
        help="Kernel parameter for LPA local neighborhoods, in voxels or a length such as 4mm. "
        "For gauss: sigma (effective radius ~3x). "
        "For box: half-width radius (cube side = 2r+1). "
        "Use 0 with -lpa_kernel box to auto-size to ~500 voxels "
        "[default: %(default)s voxels]",
    )
    g_cost.add_argument(
        "-lpa_kernel",
        choices=["gauss", "box"],
        default="gauss",
        help="LPA neighborhood kernel: gauss=Gaussian weighting "
        "(default), box=uniform weighting (like AFNI's "
        "space-filling blocks)",
    )
    g_cost.add_argument(
        "-cc_radius",
        type=voxels_arg,
        default=4,
        metavar="VOXELS",
        help="Neighborhood half-width for -cost lncc, in voxels or a length such as 4mm. Clamped per level so the "
        "window fits inside the patch -- an oversized window makes every voxel "
        "see the same whole-patch statistics, silently turning the local "
        "metric into a global one [default: %(default)s]",
    )
    g_cost.add_argument(
        "-mind_radius",
        type=float,
        default=1.0,
        metavar="VOXELS",
        help="Patch radius for the -cost mind / mindssc descriptors [default: %(default)s]",
    )
    g_cost.add_argument(
        "-penfac",
        type=float,
        default=None,
        metavar="FACTOR",
        help="Warp distortion penalty factor (Jacobian-energy based). "
        "Prevents excessive warp folding / high-frequency rippling. "
        "AFNI's Hpen_fbase default is 0.033. Lower values (~0.001) "
        "produce more visibly warped outputs [default: 0.033; -qwarp_recipe anat: 0.004]",
    )
    g_cost.add_argument(
        "-penalty_first_level",
        type=int,
        default=3,
        metavar="N",
        help="Refinement level at which the warp penalty turns on; "
        "levels below N run unpenalized. AFNI uses 3. Increasing "
        "this lets coarse levels deform more freely before "
        "regularization engages [default: %(default)s]",
    )

    # ── Smoothing ───────────────────────────────────────────────────────
    g_blur = p.add_argument_group(
        "Image Smoothing",
        "Pre-blur base and/or source before registration.",
    )
    g_blur.add_argument(
        "-blur",
        nargs="+",
        type=blur_arg,
        default=None,
        metavar="FWHM",
        help="Registration-only blur FWHM in voxels, or a length such as 3mm. One value applies to both base "
        "and source; two set them separately. Negative values select AFNI's median "
        "filter [default: 2.345 2.345]",
    )
    g_blur.add_argument(
        "-pblur",
        nargs="*",
        type=float,
        default=None,
        metavar="FRACTION",
        help="Progressive blur fraction of geometric patch width. Zero, one, or two "
        "values are accepted like AFNI; bare -pblur means 0.09 0.09. Values above "
        "0.25 are clamped [default: off]",
    )

    # ── Weight Image ────────────────────────────────────────────────────
    g_wt = p.add_argument_group(
        "Weight Image",
        "Control which voxels contribute to the cost function.",
    )
    g_wt.add_argument(
        "-useweight",
        type=str,
        default=None,
        metavar="WEIGHT.nii.gz",
        help="3D weight image (same grid as base). Voxels with weight=0 "
        "are ignored. If omitted, a weight mask is auto-generated from "
        "the base image (nonzero voxels)",
    )
    g_wt.add_argument(
        "-coverage",
        action="store_true",
        help="Treat zero and non-finite voxels as missing data: ignored by the fit, and "
        "filled from the other image so their edge cannot attract the warp. Use it when "
        "either image covers only part of the brain; otherwise tissue is stretched into "
        "the missing slices (3dQwarp does this too). ffs_optiwarp and ffs_formwarp "
        "always do it. The background of a skull-stripped image still counts as a real "
        "edge. The output image is never filled.",
    )
    g_wt.add_argument(
        "-flatten",
        type=float,
        nargs="?",
        const=12.0,
        default=0.0,
        metavar="MM",
        help="Fit both images divided by their own local mean (a Gaussian of sigma MM; "
        "12 if no number is given), so that a smooth brightness difference between them, "
        "as between sessions or coils, is not mistaken for shape. Use it with -lpa: on its "
        "own it can do worse than nothing when the contrast itself differs. "
        "The output image keeps its own brightness. 0: off.",
    )
    g_wt.add_argument(
        "-background_band",
        type=int,
        default=None,
        metavar="VOXELS",
        help="Keep this many voxels of empty background around a skull-stripped "
        "base in the automatic weight, at the median brain weight, so tissue "
        "pushed past the template edge costs correlation. 0 disables it (AFNI's "
        "weight). No effect when the base background is not exactly zero or "
        f"with -useweight/-autoweight [default: "
        f"{QwarpConfig().background_band}; -qwarp_recipe afni or anat: 0]",
    )
    g_wt.add_argument(
        "-autoweight",
        action="store_true",
        help="Use automask of the base image (blurred) as the weight mask. "
        "Much tighter than the default nonzero-voxel weight — excludes "
        "noisy background. Overrides -useweight if both given.",
    )
    g_wt.add_argument(
        "-autoweight_blur",
        type=float,
        default=3.0,
        metavar="SIGMA",
        help="Gaussian blur sigma in voxels applied to the masked base "
        "image to create a soft-edged weight (default: 3.0). Only "
        "used with -autoweight.",
    )
    g_wt.add_argument(
        "-save_autoweight",
        type=str,
        default=None,
        metavar="FILE.nii.gz",
        help="Save the computed autoweight image to this file. Only used with -autoweight.",
    )

    # ── Optimizer Tuning ────────────────────────────────────────────────
    g_opt = p.add_argument_group(
        "Optimizer Tuning",
        "Advanced: control the batched Adam optimizer and warp parameter\n"
        "scaling. Defaults are tuned for typical neuroimaging data.",
    )
    g_opt.add_argument(
        "-batch_lr",
        type=float,
        default=0.008,
        metavar="LR",
        help="Learning rate for the batched Adam optimizer. Higher = faster "
        "convergence but may overshoot [default: %(default)s]",
    )
    g_opt.add_argument(
        "-batch_iters",
        type=int,
        default=60,
        metavar="N",
        help="Maximum optimizer iterations per checkerboard phase. "
        "More iters = better convergence per phase but slower "
        "[default: %(default)s]",
    )
    g_opt.add_argument(
        "-optimizer",
        choices=("adam", "gn", "hybrid"),
        default=None,
        help="Per-patch solver. 'adam' is autodiff and works with any cost. 'gn' is "
        "Levenberg-damped Gauss-Newton with an analytic image-gradient Jacobian: no "
        "backward pass, converges in single-figure iterations, and on a 193^3 T1-to-MNI "
        "fit it took -lpa from 96.7s to 15.9s while scoring slightly better. 'hybrid' "
        "runs gn then a short adam polish, reaching adam's answer at about 3x its "
        "speed. gn and hybrid need a cost with a least-squares form (the correlations, "
        "and lpa/lncc via locally normalised residuals) and fall back to adam for "
        f"anything else [default: {QwarpConfig().optimizer}]",
    )
    g_opt.add_argument(
        "-gn_stop",
        choices=("first_reject", "freeze"),
        default=None,
        help="When a Gauss-Newton phase stops. 'first_reject' ends it as soon as every "
        "patch was rejected or stalled in the same iteration, which with the few "
        "patches of level 0 and the coarse levels often happens after 2 iterations. "
        "'freeze' raises the damping and retries after a rejection, stopping a patch "
        "only on an accepted step that gains under the tolerance "
        f"[default: {QwarpConfig().gn_stop_rule}; -qwarp_recipe afni or anat: freeze]",
    )
    g_opt.add_argument(
        "-gn_iters_lev0",
        type=int,
        default=None,
        metavar="N",
        help="Gauss-Newton iterations per basis at level 0, the global patch. One "
        "iteration there is a single volume pass; AFNI gives its optimizer 8*npar+31 "
        "evaluations (experimental) [default: same as every other level, 8]",
    )
    g_opt.add_argument(
        "-ball",
        action="store_true",
        default=None,
        help="AFNI's ball constraint: from the first level whose patch has a side under "
        "15 voxels (19 quintic), bound each patch's parameters by an L2 ball instead of "
        "a per-parameter box, as 3dQwarp does (on in -qwarp_recipe afni and anat)",
    )
    g_opt.add_argument(
        "-weight_afni",
        action="store_true",
        default=None,
        help="3dQwarp's weight image and box: blur sigma 4.5 (not FWHM), AFNI's "
        "peel-and-redilate erosion, and its autobox of the weight for the patch "
        "ladder (on in -qwarp_recipe afni and anat)",
    )
    g_opt.add_argument(
        "-incor_afni",
        action="store_true",
        default=None,
        help="AFNI's INCOR scoring for pearclp/pearson: pearclp clips at THD_cliplevel "
        "and the 0.987 quantile with clipped voxels replaced past the clip and "
        "down-weighted, and both score atanh(r) instead of r (on in -qwarp_recipe afni and anat)",
    )
    g_opt.add_argument(
        "-gn_target",
        choices=("patch", "cost"),
        default=None,
        help="What Gauss-Newton steps towards, with -pcl or Pearson. 'patch': a better "
        "correlation inside the patch. 'cost': the score itself, which is the whole "
        "volume's correlation plus the penalty "
        f"[default: {QwarpConfig().gn_target}; -qwarp_recipe afni or anat: cost]",
    )
    g_opt.add_argument(
        "-penalty_carry",
        action="store_true",
        default=None,
        help="Add the penalty up as 3dQwarp does, patch by patch without refreshing the "
        "voxels around a patch. The total grows over a level, and a larger total makes "
        "new distortion cheaper (on in -qwarp_recipe afni and anat)",
    )
    g_opt.add_argument(
        "-noneg",
        nargs="?",
        const="all",
        default=None,
        choices=("all", "leftover", "off"),
        help="Set negative values in the base and source to zero first. Bare -noneg does "
        "what 3dQwarp's does (all of them); 'leftover' only acts on an image where they "
        "hold under 2%% of the total, as resampling leaves them. Like 3dQwarp, "
        "-incor_afni drops the clipped correlation for the plain one when a "
        "negative value remains [default: off; -qwarp_recipe anat: leftover]",
    )
    g_opt.add_argument(
        "-gn_step_search",
        action="store_true",
        help="Try each Gauss-Newton step at full, half and quarter length and keep the "
        "one with the lowest total cost, penalty included (experimental)",
    )
    g_opt.add_argument(
        "-lev0",
        choices=("ffs", "afni"),
        default=None,
        help="Global level-0 schedule. 'ffs': cubic_lite, cubic, quintic_lite under the "
        "box. 'afni': 3dQwarp's cubic_lite (box) then cubic, quintic_lite and quintic "
        "under its wider ball, after its opening SINCC pass "
        f"[default: {QwarpConfig().lev0_schedule}; -qwarp_recipe afni or anat: afni]",
    )
    g_opt.add_argument(
        "-patch_sweep",
        choices=("ffs", "afni"),
        default=None,
        help="Patch layout per level. 'afni': 3dQwarp's sweep -- alternating direction, "
        "a last patch near the edge stretched to it, pulled-back patches solved after "
        "the rest so overlapping patches never share a batch. 'ffs' can let two "
        "overlapping patches overwrite each other, leaving seams "
        f"[default: {QwarpConfig().patch_sweep}; -qwarp_recipe afni or anat: afni]",
    )
    g_opt.add_argument(
        "-qwarp_recipe",
        choices=tuple(QWARP_RECIPES),
        default="default",
        help="A tested bundle of settings; any flag given explicitly still wins. "
        "'default': ffs's tuning -- fastest on a GPU, Dice level with 3dQwarp, a slightly "
        "lower error between EPI runs, but a rougher warp on T1s (more voxels squeezed or "
        "stretched past 2x). 'anat': the best label overlap from T1 to T1 (3dQwarp's "
        "method with -penfac 0.004 -gn_iters 8 -noneg leftover). "
        "'afni': every 3dQwarp "
        "behaviour ffs reproduces (-patch_sweep afni -lev0 afni -ball -incor_afni "
        "-weight_afni -background_band 0 -gn_stop freeze -gn_target cost -gn_iters 6 "
        "-penalty_carry). On 12 brain pairs it gives 3dQwarp's Dice (0.571 vs 0.567), "
        "final score and smoothness, and on 15 EPI pairs its held-out error, in 12 s on an RTX 5070 Ti or 2 min on 6 CPU cores "
        "(3dQwarp: 13 min) "
        "[default: %(default)s]",
    )
    g_opt.add_argument(
        "-gn_iters",
        type=int,
        default=None,
        metavar="N",
        help="Gauss-Newton iteration ceiling per patch at every level after 0 "
        f"(experimental) [default: {QwarpConfig().gn_iters}; -qwarp_recipe afni: 6, anat: 8]",
    )
    g_opt.add_argument(
        "-polish_maxlev",
        type=int,
        default=None,
        metavar="LEV",
        help="With -optimizer hybrid, polish only levels 0..LEV; finer levels run "
        "Gauss-Newton alone. The polish is most of a hybrid run's time and earns its "
        "keep on the coarse levels [default: every level]",
    )
    g_opt.add_argument(
        "-polish_grad",
        choices=["autograd", "analytic"],
        default=None,
        help="Gradient for the -optimizer hybrid polish: backpropagation through the "
        "warp (slow: it switches the fused kernels off), or the Gauss-Newton Jacobian "
        "times the cost's per-voxel derivative plus the fused penalty gradient "
        f"[default: {QwarpConfig().polish_grad}]",
    )
    g_opt.add_argument(
        "-polish_iters",
        type=int,
        default=None,
        metavar="N",
        help="Adam steps per phase in the -optimizer hybrid polish "
        f"[default: {QwarpConfig().hybrid_polish_iters}]",
    )
    g_opt.add_argument(
        "-batch_tol",
        "-batch-tol",
        type=float,
        default=1e-4,
        metavar="TOL",
        help="Per-patch relative-improvement threshold below which a patch "
        "counts as 'stalled'. Lower = patches keep optimizing longer "
        "(more warp, slower) [default: %(default)s]",
    )
    g_opt.add_argument(
        "-batch_patience",
        "-batch-patience",
        type=int,
        default=5,
        metavar="N",
        help="Consecutive stalled steps before a patch is considered "
        "converged; the batch stops only once every patch has converged "
        "(or hits -batch_iters) [default: %(default)s]",
    )
    g_opt.add_argument(
        "-level_stop",
        type=float,
        default=0.0,
        metavar="TOL",
        help="Early stopping: if a refinement level improves cost by less "
        "than TOL fraction, skip all finer levels. E.g. -level_stop 0.0001 "
        "stops when improvement drops below 0.01%% of current cost. "
        "0 = disabled [default: %(default)s]",
    )
    g_opt.add_argument(
        "-hfactor_q",
        "-warpscale",
        type=float,
        default=QwarpConfig().hfactor_q,
        metavar="Q",
        help="AFNI-style Hfactor scaling on per-patch displacement bound. "
        "At the lev=1 (coarsest) patch size hfactor=1.0; at finer "
        "patches it shrinks toward Q, tightening param_max. "
        "1.0 disables the mechanism, matching AFNI's default; "
        "-warpscale is an AFNI-compatible alias. Range: 0.1-1.0 "
        "[default: %(default)s]",
    )

    # ── GPU / Hardware ──────────────────────────────────────────────────
    g_hw = p.add_argument_group(
        "GPU / Hardware",
        "Device selection and memory management.",
    )
    add_warp_movie_args(p)
    add_recipe_arg(p, "qwarp")
    add_deterministic_arg(g_hw)
    add_device_arg(
        g_hw,
        extra="On Apple Silicon -patch_sweep afni (on in -qwarp_recipe afni and anat) runs "
        "on the CPU, which beats Metal there.",
    )
    g_hw.add_argument(
        "-gpu_mem",
        type=float,
        default=None,
        metavar="GB",
        help="Optional user memory cap in GB for warnings. Actual safe memory is detected by "
        "the shared memory module.",
    )
    g_hw.add_argument(
        "-compile",
        action="store_true",
        help="Enable torch.compile for building-block functions (CUDA). "
        "Adds warmup overhead on first volume but may speed up "
        "large datasets. Off by default",
    )
    g_hw.add_argument(
        "-memcheck",
        action="store_true",
        help="Print GPU memory estimate for the input data and exit without running registration",
    )

    argv = _split_level_args(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(argv, namespace or argparse.Namespace())
    for name in ("workhard", "superhard"):
        if len(getattr(args, name) or []) > 2:
            p.error(f"-{name} takes at most two levels, START END")
    if args.Qonly or args.superhard is not None:
        if _recipe_value(args, "patch_sweep", "patch_sweep") != "afni":
            p.error("-Qonly and -superhard need -patch_sweep afni (or -qwarp_recipe afni)")
    if args.blur is not None and len(args.blur) not in (1, 2):
        p.error("-blur accepts one or two values")
    if args.pblur is not None and len(args.pblur) > 2:
        p.error("-pblur accepts zero, one, or two values")
    if args.polish_iters is not None and args.polish_iters < 1:
        p.error("-polish_iters must be at least 1")
    if args.gn_iters is not None and args.gn_iters < 1:
        p.error("-gn_iters must be at least 1")
    if args.background_band is not None and args.background_band < 0:
        p.error("-background_band must be non-negative")
    if not 0.1 <= args.hfactor_q <= 1.0:
        p.error("-hfactor_q/-warpscale must be in [0.1, 1.0]")
    # After parsing, so that "did the user type this flag" is answerable from
    # argv rather than guessed by comparing values against defaults.
    apply_recipe_preset(
        args,
        "qwarp",
        argv,
        verb=getattr(args, "verb", 1),
        image=getattr(args, "base", None),
    )
    return args


def _zeropad_width(n: int) -> int:
    """Minimum zero-pad width to represent indices up to n-1."""
    if n <= 0:
        return 3
    return max(3, int(math.log10(n)) + 1)


def _write_warp_timeseries(
    warps: list[tuple[Tensor, Tensor, Tensor]],
    *,
    as_5d: bool,
    prefix: str,
    warp_dir: str,
    warp_basename: str,
    indices: list[int],
    zpad: int,
    base_info: dict,
    warp_padding: Padding3D | None,
    tag: str = "WARP",
    verb: int = 1,
) -> str:
    """Write a per-volume warp series as one 5D file or a folder of 4D frames.

    ``warps`` is frame-ordered ``(xd, yd, zd)`` padded-grid displacements; ``indices``
    are the per-frame source indices used to name the folder files. Returns the path
    (5D file) or ``{warp_dir}/`` (folder). Both are consumed by ffs_nwarp / pcwarp.
    """
    if as_5d:
        xs = torch.stack([w[0] for w in warps])
        ys = torch.stack([w[1] for w in warps])
        zs = torch.stack([w[2] for w in warps])
        out = f"{prefix}_{tag}.nii.gz"
        save_warp_series(
            xs, ys, zs, out, as_5d=True, header_info=base_info, padding=warp_padding, units="mm"
        )
        if verb >= 1:
            print(f"Saved {len(warps)} warps -> {out} (5D)")
        return out

    os.makedirs(warp_dir, exist_ok=True)
    for (xd, yd, zd), idx in zip(warps, indices, strict=True):
        save_warp_field(
            xd,
            yd,
            zd,
            os.path.join(warp_dir, f"{warp_basename}_{tag}_t{idx:0{zpad}d}.nii.gz"),
            header_info=base_info,
            padding=warp_padding,
            units="mm",
        )
    if verb >= 1:
        print(f"Saved {len(warps)} warps to {warp_dir}/")
    return f"{warp_dir}/"


# The engine's cost vocabulary, plus the spellings other tools use for the same
# thing. `ffs_tunewarp` renders reproduce commands from the recipe's cost name,
# which is the allineate spelling ("ls"), so the CLI has to accept it.
QWARP_COST_ALIASES: dict[str, str] = {
    "pcl": "pearclp",
    "pearclp": "pearclp",
    "ls": "pearclp",
    "pear": "pearson",
    "pearson": "pearson",
    "lpa": "lpa",
    "lpc": "lpc",
    "lpa_alt": "lpa_alt",
    "lncc": "lncc",
    "mse": "mse",
    "ngf": "ngf",
    "mind": "mind",
    "mindssc": "mindssc",
}


def _resolve_cost(args) -> str:
    """Cost method from -cost, else from the legacy one-flag-each shorthands."""
    if args.cost is not None:
        return QWARP_COST_ALIASES[args.cost]
    if args.lpc:
        return "lpc"
    if args.lpa:
        return "lpa"
    if args.lpa_alt:
        return "lpa_alt"
    if args.pear:
        return "pearson"
    return "pearclp"


def _read_motion_params(filepath: str) -> list[tuple[float, float, float, float, float, float]]:
    """Read a 3dvolreg -1Dfile motion parameter file.

    Format: one row per volume, 6 columns:
        roll  pitch  yaw  dS  dL  dP
    Rotations in degrees, translations in mm.
    Lines starting with '#' are comments. Blank lines are skipped.

    Returns:
        List of (roll, pitch, yaw, dS, dL, dP) tuples.
    """
    params = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = line.split()
            if len(vals) < 6:
                continue
            floats = [float(v) for v in vals[:6]]
            params.append((floats[0], floats[1], floats[2], floats[3], floats[4], floats[5]))
    return params


def _pe_direction_from_flags(
    noXdis: bool, noYdis: bool, noZdis: bool
) -> tuple[float, float, float]:
    """Determine phase-encode direction unit vector from displacement flags.

    The PE direction is the axis that IS enabled (not disabled).
    E.g. -noXdis -noZdis means PE is along Y: (0, 1, 0).
    """
    pe = [1.0, 1.0, 1.0]
    if noXdis:
        pe[0] = 0.0
    if noYdis:
        pe[1] = 0.0
    if noZdis:
        pe[2] = 0.0
    # Normalize (should already be a unit vector if exactly 1 axis is enabled)
    mag = math.sqrt(sum(v * v for v in pe))
    if mag < 1e-10:
        return (0.0, 0.0, 0.0)
    return (pe[0] / mag, pe[1] / mag, pe[2] / mag)


def _rotation_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[list[float]]:
    """Build 3x3 rotation matrix from 3dvolreg parameters.

    Convention (from 3dvolreg.c):
        roll  = rotation about I-S axis (Z) — shaking head 'no'
        pitch = rotation about R-L axis (X) — nodding 'yes'
        yaw   = rotation about A-P axis (Y) — ear to shoulder

    Returns R = Rz(roll) @ Rx(pitch) @ Ry(yaw), matching AFNI's DICOM order.
    """
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    # Rz(roll)
    rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]
    # Rx(pitch)
    rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
    # Ry(yaw)
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]

    # R = Rz @ Rx @ Ry
    def matmul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return matmul(matmul(rz, rx), ry)


def _load_affine_rotation(filepath: str, invert: bool = False) -> list[list[float]]:
    """Load an affine matrix from a .1D / .aff12.1D file and return its rotation.

    Accepts whitespace-separated numbers (comments with '#' ignored). Uses the
    first 12 (row-major 3x4) or 16 (row-major 4x4) numbers found; falls back
    to a 3x3 form if exactly 9 are provided. The rotation component of the 3x3
    linear part is extracted by polar decomposition (R = U @ V^T from SVD,
    with sign correction to enforce det=+1).

    Args:
        filepath: Path to text file with the matrix.
        invert: If True, return R^T (i.e. treat the input as the inverse
            direction of what we want — e.g. estimated motion rather than
            applied correction).

    Returns:
        3x3 rotation matrix as a nested list.
    """
    import numpy as np

    vals: list[float] = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for tok in line.split():
                try:
                    vals.append(float(tok))
                except ValueError:
                    continue
            # Stop reading once we have enough; first matrix in the file wins
            if len(vals) >= 16:
                break

    if len(vals) >= 16:
        m = np.array(vals[:16], dtype=np.float64).reshape(4, 4)
        linear = m[:3, :3]
    elif len(vals) >= 12:
        m = np.array(vals[:12], dtype=np.float64).reshape(3, 4)
        linear = m[:3, :3]
    elif len(vals) >= 9:
        linear = np.array(vals[:9], dtype=np.float64).reshape(3, 3)
    else:
        raise ValueError(
            f"Affine file {filepath} has only {len(vals)} numbers; "
            f"expected 9 (3x3), 12 (3x4), or 16 (4x4)"
        )

    # Polar decomposition: drop scale/shear, keep rotation.
    U, _, Vt = np.linalg.svd(linear)
    R = U @ Vt
    # Enforce det=+1 (proper rotation, no reflection)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    if invert:
        R = R.T

    return [[float(R[i, j]) for j in range(3)] for i in range(3)]


def _compute_axis_weights_from_rotation(
    R: list[list[float]],
    pe_dir: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Project the PE direction through rotation R; return |components|.

    Identical math to _compute_axis_weights_from_motion but with the
    rotation supplied directly (e.g. extracted from an affine).
    """
    rx = sum(R[0][j] * pe_dir[j] for j in range(3))
    ry = sum(R[1][j] * pe_dir[j] for j in range(3))
    rz = sum(R[2][j] * pe_dir[j] for j in range(3))
    return (abs(rx), abs(ry), abs(rz))


def _compute_axis_weights_from_motion(
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    pe_dir: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute per-axis displacement weights from rotation + PE direction.

    After rigid-body motion correction, the distortion that was along the PE
    direction gets projected by the rotation matrix. The component magnitudes
    of the rotated PE vector give the appropriate axis weights.

    Args:
        roll_deg, pitch_deg, yaw_deg: Rotation from 3dvolreg (degrees).
        pe_dir: Unit vector of the phase-encode direction at rest.

    Returns:
        (wx, wy, wz) axis weights in [0, 1].
    """
    R = _rotation_matrix(roll_deg, pitch_deg, yaw_deg)

    # Rotated PE direction = R @ pe_dir
    rx = sum(R[0][j] * pe_dir[j] for j in range(3))
    ry = sum(R[1][j] * pe_dir[j] for j in range(3))
    rz = sum(R[2][j] * pe_dir[j] for j in range(3))

    return (abs(rx), abs(ry), abs(rz))


class _LevelDumper:
    """Per-level warp/image dump callback for ffs_qwarp, with three independent
    outputs selected at construction:

    - ``folder`` (-save_intermediates): per-level warp + warped image written to
      ``{prefix}_levels/`` as ``{base}_WARP_lev00.nii.gz`` / ``{base}_lev00.nii.gz``.
    - ``warp_files`` (-partial_warps): per-level warp field written beside the
      prefix as ``{prefix}_WARP_lev00.nii.gz``.
    - ``movie`` (-partials): the warped image at each level is accumulated and
      written once at :meth:`finalize` as a single 4D file
      ``{prefix}_partials.nii.gz`` -- a level-by-level "movie" of the warp.

    Used as the qwarp level callback (it is callable); call :meth:`finalize`
    after the run to flush the movie.
    """

    def __init__(
        self,
        prefix: str,
        base_info: dict,
        padding: Padding3D | None,
        nx: int,
        ny: int,
        nz: int,
        *,
        folder: bool,
        warp_files: bool,
        movie: bool,
    ):
        self.prefix = prefix
        self.basename = os.path.basename(prefix)
        self.base_info = base_info
        self.padding = padding
        self.nx, self.ny, self.nz = nx, ny, nz
        self.folder = folder
        self.warp_files = warp_files
        self.movie = movie
        self.frames: list[Tensor] = []
        self.levels_dir = f"{prefix}_levels"
        if folder:
            os.makedirs(self.levels_dir, exist_ok=True)

    def _crop(self, warped: Tensor) -> Tensor:
        warped = warped.detach().cpu()
        padding = self.padding if self.padding is not None else (0, 0, 0)
        return _crop_padding(warped, padding, (self.nz, self.ny, self.nx))

    def __call__(self, level: int, xd: Tensor, yd: Tensor, zd: Tensor, warped: Tensor) -> None:
        from fastfuncstuff.processing.io import save_image, save_warp_field

        lev_tag = f"lev{level:02d}"
        if self.folder:
            save_warp_field(
                xd.detach().cpu(),
                yd.detach().cpu(),
                zd.detach().cpu(),
                os.path.join(self.levels_dir, f"{self.basename}_WARP_{lev_tag}.nii.gz"),
                header_info=self.base_info,
                padding=self.padding,
                units="mm",
            )
            save_image(
                self._crop(warped),
                os.path.join(self.levels_dir, f"{self.basename}_{lev_tag}.nii.gz"),
                header_info=self.base_info,
            )
        if self.warp_files:
            save_warp_field(
                xd.detach().cpu(),
                yd.detach().cpu(),
                zd.detach().cpu(),
                f"{self.prefix}_WARP_{lev_tag}.nii.gz",
                header_info=self.base_info,
                padding=self.padding,
                units="mm",
            )
        if self.movie:
            self.frames.append(self._crop(warped))

    def finalize(self) -> None:
        """Write the accumulated per-level warped images as one 4D movie."""
        if not (self.movie and self.frames):
            return
        from fastfuncstuff.processing.io import save_image

        movie = torch.stack(self.frames, dim=0)  # (n_levels, nz, ny, nx)
        save_image(movie, f"{self.prefix}_partials.nii.gz", header_info=self.base_info)
        self.frames.clear()


def _build_timeseries_base(
    data_4d: Tensor,
    method: str,
    navg: int,
    verb: int,
) -> Tensor:
    """Construct a 3D base volume from a 4D timeseries.

    Args:
        data_4d: (nt, nz, ny, nx) full timeseries.
        method: 'first', 'mean', or 'median'.
        navg: Number of volumes to use (0=all).
        verb: Verbosity level.

    Returns:
        (nz, ny, nx) base volume.
    """
    nt = data_4d.shape[0]

    if method == "first":
        if verb >= 1:
            print("  Base: vol[0]")
        return data_4d[0].clone()

    n = min(navg, nt) if navg > 0 else nt
    subset = data_4d[:n]

    if method == "mean":
        if verb >= 1:
            print(f"  Base: mean of vol[0]..vol[{n - 1}] ({n} volumes)")
        return subset.float().mean(dim=0)

    if method == "median":
        if verb >= 1:
            print(f"  Base: median of vol[0]..vol[{n - 1}] ({n} volumes)")
        return subset.float().median(dim=0).values

    raise ValueError(f"Unknown base method: {method}")


def _temporal_smooth_warps(
    warp_list: list[tuple[Tensor, Tensor, Tensor]],
    sigma: float,
    verb: int,
) -> list[tuple[Tensor, Tensor, Tensor]]:
    """Apply Gaussian temporal smoothing to a list of warp fields.

    Args:
        warp_list: List of (xd, yd, zd) tuples, each (nz, ny, nx) on padded grid.
        sigma: Gaussian sigma in volumes (temporal units).
        verb: Verbosity level.

    Returns:
        List of temporally smoothed (xd, yd, zd) tuples.
    """
    T = len(warp_list)
    if T < 3 or sigma <= 0:
        return warp_list

    if verb >= 1:
        print(f"Temporal smoothing: sigma={sigma:.1f} volumes, {T} warp fields")

    # Build 1D Gaussian kernel
    radius = int(3.0 * sigma + 0.5)
    radius = min(radius, T - 1)  # can't be wider than the data
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    klen = kernel.shape[0]

    # Stack into (T, nz, ny, nx) per component
    xd_stack = torch.stack([w[0] for w in warp_list])  # (T, nz, ny, nx)
    yd_stack = torch.stack([w[1] for w in warp_list])
    zd_stack = torch.stack([w[2] for w in warp_list])

    smoothed = []
    for stack in [xd_stack, yd_stack, zd_stack]:
        # Reshape to (N, 1, T) where N = nz*ny*nx for 1D conv along T
        shape = stack.shape  # (T, nz, ny, nx)
        flat = stack.permute(1, 2, 3, 0).reshape(-1, 1, T)  # (N, 1, T)

        # Pad temporally with replicate (edge values)
        padded = F.pad(flat, (radius, radius), mode="replicate")

        # Convolve
        k = kernel.reshape(1, 1, klen)
        out = F.conv1d(padded, k)  # (N, 1, T)

        # Reshape back
        out = out.reshape(shape[1], shape[2], shape[3], T).permute(3, 0, 1, 2)
        smoothed.append(out)

    result = []
    for t in range(T):
        result.append((smoothed[0][t], smoothed[1][t], smoothed[2][t]))

    if verb >= 1:
        # Report how much smoothing changed things
        delta = 0.0
        for t in range(T):
            for c in range(3):
                orig = warp_list[t][c]
                smth = result[t][c]
                delta += (orig - smth).abs().mean().item()
        delta /= T * 3
        print(f"  Mean warp change from smoothing: {delta:.4f} voxels")

    return result


def _apply_warp_to_volume(
    source: Tensor,
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    padding: Padding3D,
    device: torch.device,
    interp: str = "wsinc5",
) -> Tensor:
    """Apply a padded-grid warp to a source volume, returning cropped result.

    Args:
        source: (nz, ny, nx) original unpadded source volume (CPU).
        xd, yd, zd: (nz_pad, ny_pad, nx_pad) displacement fields in voxels (CPU).
        padding: Symmetric or per-face padding amounts.
        device: GPU device for computation.

    Returns:
        (nz, ny, nx) warped and cropped result (CPU).
    """
    nz, ny, nx = source.shape
    source_p = _pad_volume_faces(source.float().to(device), padding)
    xd_gpu = xd.float().to(device)
    yd_gpu = yd.float().to(device)
    zd_gpu = zd.float().to(device)
    warped_full = warp_image(source_p, xd_gpu, yd_gpu, zd_gpu, mode=interp)
    warped = _crop_padding(warped_full, padding, (nz, ny, nx))
    result = warped.cpu()
    del source_p, xd_gpu, yd_gpu, zd_gpu, warped_full, warped
    return result


def _extract_warp_pcs(
    all_warps_raw: list[tuple[Tensor, Tensor, Tensor]],
    n_pcs: int,
    do_x: bool,
    do_y: bool,
    do_z: bool,
    padding: Padding3D,
    nx: int,
    ny: int,
    nz: int,
    out_path: str,
    verb: int = 1,
) -> None:
    """Extract temporal PCs from 4D warp fields and save as .1D regressor file.

    Concatenates active axes' 3D warps (unpadded) into a (n_vols, n_voxels)
    matrix, runs PCA to get temporal PCs, and writes them as columns.
    Uses the project's PCA class (covariance-trick SVD for efficiency).
    """
    from fastfuncstuff.decomposition.pca import PCA

    n_vols = len(all_warps_raw)
    if n_vols < 3:
        if verb >= 1:
            print(f"WARNING: Only {n_vols} volumes, need >= 3 for warp PCA — skipping")
        return

    n_pcs = min(n_pcs, n_vols - 1)

    # Collect active axis warps, cropping padding
    axis_labels = []
    vol_vecs = []
    for t in range(n_vols):
        xd, yd, zd = all_warps_raw[t]
        parts = []
        if do_x:
            crop = _crop_padding(xd, padding, (nz, ny, nx))
            parts.append(crop.reshape(-1))
            if t == 0:
                axis_labels.append("X")
        if do_y:
            crop = _crop_padding(yd, padding, (nz, ny, nx))
            parts.append(crop.reshape(-1))
            if t == 0:
                axis_labels.append("Y")
        if do_z:
            crop = _crop_padding(zd, padding, (nz, ny, nx))
            parts.append(crop.reshape(-1))
            if t == 0:
                axis_labels.append("Z")
        vol_vecs.append(torch.cat(parts))

    if not axis_labels:
        if verb >= 1:
            print("WARNING: No active displacement axes for warp PCA — skipping")
        return

    # (n_vols, n_voxels_concat) matrix — PCA class handles centering + covariance trick
    mat = torch.stack(vol_vecs).float()
    del vol_vecs

    pca = PCA(n_components=n_pcs)
    scores = pca.fit_transform(mat)  # (n_vols, n_pcs)

    # Normalize scores to unit variance for use as regressors
    sc_std = scores.std(dim=0, keepdim=True).clamp(min=1e-10)
    pcs = scores / sc_std

    var_explained = pca.explained_variance_ratio_[:n_pcs]

    if verb >= 1:
        axes_str = "+".join(axis_labels)
        var_pct = [f"{v * 100:.1f}%" for v in var_explained.tolist()]
        print(
            f"Warp PCs ({axes_str}, {n_vols} vols): extracted {n_pcs} PCs, "
            f"var explained: {', '.join(var_pct)}"
        )

    # Write .1D file (AFNI-style: space-separated columns, one row per volume)
    with open(out_path, "w") as f:
        f.write("# Warp displacement PCs from ffs_qwarp\n")
        f.write(f"# Active axes: {'+'.join(axis_labels)}, {n_vols} volumes, {n_pcs} PCs\n")
        f.write(
            f"# Variance explained: {' '.join(f'{v * 100:.2f}%' for v in var_explained.tolist())}\n"
        )
        for row in pcs.cpu().numpy():
            f.write("  ".join(f"{v: .6f}" for v in row) + "\n")

    if verb >= 1:
        print(f"Saved: {out_path}")


def _warp_stem(args: argparse.Namespace, pfx) -> str:
    """Stem the warp outputs hang off: ``-warp_prefix`` when given, else ``-prefix``."""
    wp = getattr(args, "warp_prefix", None)
    return parse_prefix(wp).stem if wp else pfx.stem


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    """Concrete output paths a solo run of ``args`` would write, for -batch_skip.

    The 3D path only. A timeseries run writes a folder (or a 5D file) whose name
    depends on the mode it resolves to at load time, so such a job is never
    skipped -- safe, and the pipeline's nonlinear stages are all 3D anyway."""
    pfx = parse_prefix(args.prefix)
    outs = [pfx.as_file()]
    if not args.no_save_warp or args.allineate:
        # The warp is written .nii.gz regardless of the prefix's own extension.
        outs.append(f"{_warp_stem(args, pfx)}_WARP.nii.gz")
    if args.allineate:
        outs += preallineate_outputs(pfx.stem, pfx.nifti_ext, _warp_stem(args, pfx))
    movie = resolve_movie_path(args)
    if movie is not None:
        outs.append(movie)
    return outs


def _validate_batch_run(run_args: argparse.Namespace) -> None:
    """Per-run validation for a batch job: needs -base/-prefix (source may be
    omitted, which is qwarp's single-file timeseries mode)."""
    missing = [f for f in ("base", "prefix") if getattr(run_args, f, None) is None]
    if missing:
        raise ValueError("run is missing " + ", ".join("-" + m for m in missing))


def _batch_dispatch(run_args: argparse.Namespace, device: torch.device) -> None:
    """Batch adapter: turn a nonzero return into an exception so the shared runner
    records the job as failed."""
    rc = _dispatch_run(run_args, device)
    if rc != 0:
        raise ValueError(f"run failed (exit {rc})")


def _recipe_value(args: argparse.Namespace, dest: str, field: str):
    """An explicit flag, else the -qwarp_recipe's value, else QwarpConfig's default.

    Resolved here rather than in parse_args so batch mode works: a job line re-parses
    on top of the top-level namespace, and an unset flag must still read as unset there
    for that line's own -qwarp_recipe to apply."""
    value = getattr(args, dest, None)
    if value is not None:
        return value
    recipe = QWARP_RECIPES[getattr(args, "qwarp_recipe", "default") or "default"]
    return recipe.get(field, getattr(QwarpConfig(), field))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "deterministic", False):
        enable_determinism(getattr(args, "verb", 1))

    if args.batch is not None or args.batch_run:
        # One process, many registrations: CUDA context and warmup are paid once.
        run_batch_jobs(
            tool="ffs_qwarp",
            jobs=collect_batch_jobs(args.batch, args.batch_run),
            device=_select_device(args),
            parse_line=lambda line, base: parse_args(shlex.split(line), base),
            defaults=args,
            dispatch=_batch_dispatch,
            validate=_validate_batch_run,
            is_nested=lambda ra: ra.batch is not None or ra.batch_run is not None,
            expected_outputs=_expected_outputs,
            skip_existing=args.batch_skip,
            verb=args.verb,
        )
        return 0

    missing = [f for f in ("base", "prefix") if getattr(args, f, None) is None]
    if missing:
        print(
            "ERROR: " + ", ".join("-" + m for m in missing) + " required "
            "(or use -batch FILE / -batch_run ARGS)."
        )
        return 1

    return _dispatch_run(args, _select_device(args))


def _select_device(args: argparse.Namespace) -> torch.device:
    """Device for a run or a whole batch: the accelerator, except where the CPU wins."""
    device = setup_device(args.device, tf32=REGISTRATION_TF32)
    afni = _recipe_value(args, "patch_sweep", "patch_sweep") == "afni"
    if cpu_if_mps(device, "qwarp_registration_afni" if afni else "qwarp_registration") != device:
        print("ffs_qwarp: the CPU beats Metal on -patch_sweep afni; running there.")
        device = setup_device("cpu", tf32=REGISTRATION_TF32)
    if device.type == "cpu":
        from fastfuncstuff.utils import keep_freed_memory_in_process

        keep_freed_memory_in_process()
    if (
        device.type == "cpu"
        and args.device is None
        and args.verb >= 1
        and not torch.backends.mps.is_available()
    ):
        print("WARNING: No accelerator available, running on CPU (will be slow)")
    return device


def _build_config(
    args: argparse.Namespace, voxdims: Sequence[float] = (1.0, 1.0, 1.0)
) -> QwarpConfig:
    """The engine settings a command line means (shared with ``synth.adapters``).
    ``voxdims``: (dx, dy, dz) in mm, for lengths given in mm."""
    warp_flags = 0
    if args.noXdis:
        warp_flags |= 1
    if args.noYdis:
        warp_flags |= 2
    if args.noZdis:
        warp_flags |= 4
    elif args.noYdis and args.qwarp_recipe == "afni":
        # Its z parameters are switched by the y flag (HCwarp_setup_basis and the others).
        warp_flags |= 4
        print("-noYdis: 3dQwarp switches z off as well, and so does -qwarp_recipe afni")

    axis_weights = (1.0, 1.0, 1.0)
    if args.axweight is not None:
        axis_weights = tuple(max(0.0, min(1.0, w)) for w in args.axweight)

    # Auto-size box radius if requested
    lpa_sigma_val = to_voxels(args.lpa_sigma, voxdims)
    if args.lpa_kernel == "box" and lpa_sigma_val <= 0:
        from fastfuncstuff.processing.cost import auto_box_radius

        lpa_sigma_val = float(auto_box_radius(500))
        if args.verb >= 1:
            side = 2 * int(lpa_sigma_val) + 1
            print(f"Auto box radius: {int(lpa_sigma_val)} ({side}³ = {side**3} voxels)")

    config = QwarpConfig(
        minpatch=to_patch(args.minpatch, voxdims),
        work_margin=args.work_margin,
        max_level=args.maxlev,
        start_level=args.inilev,
        use_quintic=args.quintic,
        use_lite=not args.nolite,
        quintic_only=args.Qonly,
        noneg=_recipe_value(args, "noneg", "noneg"),
        workhard=_level_range(args.workhard),
        superhard=_level_range(args.superhard),
        cost_method=_resolve_cost(args),
        penalty_factor=_recipe_value(args, "penfac", "penalty_factor"),
        coverage=args.coverage,
        flatten_sigma=tuple(args.flatten / d for d in voxdims) if args.flatten > 0 else None,
        background_band=_recipe_value(args, "background_band", "background_band"),
        penalty_first_level=args.penalty_first_level,
        warp_flags=warp_flags,
        axis_weights=axis_weights,
        verb=args.verb,
        optimizer=_recipe_value(args, "optimizer", "optimizer"),
        polish_grad=_recipe_value(args, "polish_grad", "polish_grad"),
        gn_stop_rule=_recipe_value(args, "gn_stop", "gn_stop_rule"),
        gn_iters_lev0=args.gn_iters_lev0,
        # one ceiling for every level: the coarse taper stays off
        gn_iters=_recipe_value(args, "gn_iters", "gn_iters"),
        gn_iters_coarse=_recipe_value(args, "gn_iters", "gn_iters"),
        gn_target=_recipe_value(args, "gn_target", "gn_target"),
        penalty_carry=_recipe_value(args, "penalty_carry", "penalty_carry"),
        ball_constraint=_recipe_value(args, "ball", "ball_constraint"),
        lev0_schedule=_recipe_value(args, "lev0", "lev0_schedule"),
        patch_sweep=_recipe_value(args, "patch_sweep", "patch_sweep"),
        gn_step_search=args.gn_step_search,
        incor_afni=_recipe_value(args, "incor_afni", "incor_afni"),
        weight_afni=_recipe_value(args, "weight_afni", "weight_afni"),
        batch_optimizer_lr=args.batch_lr,
        batch_optimizer_iters=args.batch_iters,
        batch_optimizer_tol=args.batch_tol,
        batch_optimizer_patience=args.batch_patience,
        hfactor_q=args.hfactor_q,
        maxdisp=to_voxels(args.maxdisp, voxdims),
        lpa_sigma=lpa_sigma_val,
        lpa_kernel=args.lpa_kernel,
        cc_radius=to_radius(args.cc_radius, voxdims),
        mind_radius=args.mind_radius,
        level_stop_tol=args.level_stop,
        compile=args.compile,
        pyramid_factor=args.pyramid,
        reject_worse_levels=args.early_stop,
        interp=args.interp,
        final_interp=args.final,
    )
    if args.polish_iters is not None:
        config = replace(config, hybrid_polish_iters=args.polish_iters)
    if args.polish_maxlev is not None:
        config = replace(config, hybrid_polish_maxlev=args.polish_maxlev)

    if args.blur is not None:
        config.blur_base = to_voxels(args.blur[0], voxdims)
        config.blur_source = to_voxels(args.blur[-1], voxdims)
    if args.pblur is not None:
        pblur = args.pblur or [0.09]
        config.pblur_base = min(0.25, max(0.0, pblur[0]))
        config.pblur_source = min(0.25, max(0.0, pblur[-1]))
    return config


def _dispatch_run(args: argparse.Namespace, device: torch.device) -> int:
    """Register one self-contained job (the entire per-pair body).

    Both the standalone path and every batch job go through here, so a manifest
    line reproduces a solo invocation bit-for-bit."""
    if args.allineate:
        pfx = parse_prefix(args.prefix)
        ws = _warp_stem(args, pfx)
        return run_with_preallineate(
            args,
            device,
            _dispatch_run,
            image_stem=pfx.stem,
            ext=pfx.nifti_ext,
            warp_stem=ws,
            warp_path=f"{ws}_WARP.nii.gz",
            final_interp=args.final,
        )
    if args.verb >= 1:
        print(
            f"ffs_qwarp\n  device: {device}\n"
            "  interpolation kernels:\n"
            f"    deformation estimation: {args.interp}\n"
            f"    final data resampling: {args.final}\n"
        )

    # Load images
    t0 = time.time()
    with spinner(f"Loading {Path(args.base).name}"):
        base_data, base_info = load_image(args.base, device=torch.device("cpu"))

    # Determine mode: timeseries (single 4D) vs standard (separate base+source)
    # Also treat base + 4D source as timeseries (warp each source vol to base)
    timeseries_mode = args.source is None
    source_is_4d = False

    if not timeseries_mode:
        with spinner(f"Loading {Path(args.source).name}"):
            source_data, source_info = load_image(args.source, device=torch.device("cpu"))
        if source_data.ndim == 4 and source_data.shape[0] > 1:
            # 4D source: fold into timeseries mode with external base
            source_is_4d = True
            timeseries_mode = True

    # -matrix: solve in the source's own frame instead of expecting a pre-aligned
    # source. Only the 3D path -- in timeseries mode "the source" is a series with
    # its own per-volume alignment, which one matrix cannot describe.
    if args.matrix is not None:
        if timeseries_mode:
            print("ERROR: -matrix is not available in timeseries mode.")
            return 1
        src_shape = tuple(source_data.shape)
        with spinner(f"Resampling base onto the {Path(args.source).name} grid"):
            base_data, base_info = base_into_source_frame(
                base_data, base_info, src_shape, source_info, args.matrix, device
            )
        if args.verb >= 1:
            print(f"Base resampled into source space: grid {src_shape[::-1]}")

    if timeseries_mode:
        if source_is_4d:
            # External base + 4D source: use source_data as the timeseries
            nt_full, nz, ny, nx = source_data.shape
            if base_data.ndim == 4:
                if args.base_index is not None:
                    base_3d = base_data[args.base_index]
                else:
                    base_3d = base_data[0]
            else:
                base_3d = base_data
            # All source volumes get warped; base_data is replaced by source_data
            # so the timeseries loop can index into it
            base_data = source_data
            source_indices = list(range(0, nt_full))
            nt = nt_full
            if args.verb >= 1:
                print(f"Timeseries mode (external base): {nt_full} source volumes, {nx}x{ny}x{nz}")
        else:
            if base_data.ndim != 4:
                print("ERROR: -base must be 4D when -source is omitted")
                return 1
            nt_orig = base_data.shape[0]

            # Apply timepoint range selection
            if args.tprange is not None:
                parts = [int(x) for x in args.tprange.split(",")]
                if len(parts) == 1:
                    sl = slice(0, parts[0])
                elif len(parts) == 2:
                    sl = slice(parts[0], parts[1] if parts[1] != -1 else None)
                elif len(parts) == 3:
                    stop = parts[1] if parts[1] != -1 else None
                    sl = slice(parts[0], stop, parts[2])
                else:
                    print("ERROR: -tprange expects 1-3 comma-separated ints (start,stop[,step])")
                    return 1
                base_data = base_data[sl]
                if args.verb >= 1:
                    print(
                        f"Timepoint selection: {nt_orig} -> {base_data.shape[0]} volumes (slice {sl})"
                    )

            nt_full, nz, ny, nx = base_data.shape
            if nt_full < 2:
                print("ERROR: 4D -base must have at least 2 volumes after -tprange")
                return 1

            if args.verb >= 1:
                print(f"Timeseries mode: {nt_full} volumes, {nx}x{ny}x{nz}")

            # Build base from timeseries
            base_3d = _build_timeseries_base(
                base_data,
                args.base_method,
                args.base_navg,
                args.verb,
            )

            # Determine which volumes to warp
            if args.base_method == "first":
                # vol[0] is the base, warp vol[1:]
                source_indices = list(range(1, nt_full))
            else:
                # mean/median base: warp ALL volumes (including vol[0])
                source_indices = list(range(0, nt_full))

            nt = len(source_indices)
            if args.verb >= 1:
                if args.base_method == "first":
                    print(f"  Warping vol[1]..vol[{nt_full - 1}] -> base ({nt} volumes)")
                else:
                    print(f"  Warping all {nt} volumes -> {args.base_method} base")
                if args.tsmooth > 0:
                    print(f"  Temporal warp smoothing: sigma={args.tsmooth:.1f} volumes")
    else:
        # Standard mode: 3D source (already loaded above)
        # Extract base volume from 4D if needed
        if base_data.ndim == 4:
            if args.base_index is not None:
                if args.base_index < 0 or args.base_index >= base_data.shape[0]:
                    print(
                        f"ERROR: -base_index {args.base_index} out of range "
                        f"(0..{base_data.shape[0] - 1})"
                    )
                    return 1
                base_3d = base_data[args.base_index]
                if args.verb >= 1:
                    print(
                        f"Using base vol[{args.base_index}] from 4D ({base_data.shape[0]} volumes)"
                    )
            else:
                base_3d = base_data[0]
                if args.verb >= 1:
                    print(
                        "WARNING: 4D base with -source; using vol[0]. "
                        "Use -base_index to select a specific volume"
                    )
        else:
            base_3d = base_data

        if source_data.ndim == 4:
            nt, nz, ny, nx = source_data.shape
        else:
            nz, ny, nx = base_3d.shape
            nt = 1

    if args.verb >= 1:
        if not timeseries_mode:
            print(f"Base: {nx}x{ny}x{nz}, Source: {nx}x{ny}x{nz} x {nt}t")
        print(f"Loaded in {time.time() - t0:.1f}s")

    initial_warp = None
    if args.iniwarp is not None:
        ini = prepare_warp_for_grid(
            load_warp(args.iniwarp, device=torch.device("cpu"), units="mm"),
            tuple(base_3d.shape),
            base_info["affine"],
            torch.device("cpu"),
            verb=args.verb,
        )
        initial_warp = (ini.xd, ini.yd, ini.zd)
        if args.verb >= 1:
            print(f"Loaded initial warp: {args.iniwarp}")

    use_pad = not args.nopad
    warp_margin = (args.work_margin,) * 3 if args.work_margin is not None else None
    warp_padding = (
        _compute_support_padding(
            base_3d,
            initial_warp=initial_warp,
            margin_xyz=warp_margin,
            afni_box=_recipe_value(args, "weight_afni", "weight_afni"),
        )
        if use_pad
        else None
    )
    padding: Padding3D = warp_padding if warp_padding is not None else (0, 0, 0)

    px0, px1, py0, py1, pz0, pz1 = _padding_faces(padding)
    padded_shape = (nz + pz0 + pz1, ny + py0 + py1, nx + px0 + px1)
    predicted, available = plan_nonlinear_memory(padded_shape, device, "qwarp")
    if args.gpu_mem is not None:
        available = min(available, int(args.gpu_mem * 2**30))

    # Memory check
    if args.memcheck:
        print(f"qwarp padded grid: {padded_shape[2]}x{padded_shape[1]}x{padded_shape[0]}")
        print(f"Estimated peak: {predicted / 2**30:.2f} GiB")
        print(f"Safe available budget: {available / 2**30:.2f} GiB")
        if nt > 1:
            print(f"Timeseries source storage: {nx * ny * nz * nt * 4 / 2**30:.2f} GiB")
        return 0

    if args.verb >= 1:
        print(f"Estimated qwarp peak per volume: {predicted / 2**30:.2f} GiB")

    if predicted > available:
        print(
            f"WARNING: estimated {predicted / 2**30:.1f} GiB exceeds the "
            f"{available / 2**30:.1f} GiB safe memory budget"
        )

    config = _build_config(args, voxdims_from_affine(base_info["affine"]))

    # Load motion parameters for dynamic axis weighting
    motion_params = None
    pe_direction = None
    if args.motparams is not None and args.affine is not None:
        print("ERROR: -motparams and -affine are mutually exclusive")
        return 1
    if args.motparams is not None:
        if not timeseries_mode:
            print("ERROR: -motparams requires timeseries mode (omit -source)")
            return 1
        motion_params = _read_motion_params(args.motparams)
        pe_direction = _pe_direction_from_flags(args.noXdis, args.noYdis, args.noZdis)
        if sum(pe_direction) < 0.5:
            print("ERROR: -motparams requires -noXdis/-noYdis/-noZdis to define PE direction")
            return 1
        if args.verb >= 1:
            pe_labels = []
            if pe_direction[0] > 0.5:
                pe_labels.append("X(RL)")
            if pe_direction[1] > 0.5:
                pe_labels.append("Y(AP)")
            if pe_direction[2] > 0.5:
                pe_labels.append("Z(IS)")
            print(
                f"Motion-projected distortion: PE along {'+'.join(pe_labels)}, "
                f"{len(motion_params)} motion parameter rows"
            )
        # When using motparams, clear warp_flags -- axis_weights will do the work
        config = replace(config, warp_flags=0)

    # Single-affine static axis projection (works in both modes)
    if args.affine is not None:
        pe_direction = _pe_direction_from_flags(args.noXdis, args.noYdis, args.noZdis)
        if sum(pe_direction) < 0.5:
            print("ERROR: -affine requires -noXdis/-noYdis/-noZdis to define PE direction")
            return 1
        R = _load_affine_rotation(args.affine, invert=args.invert_affine)
        aw = _compute_axis_weights_from_rotation(R, pe_direction)
        # Merge with any user-supplied -axweight (multiplicative)
        merged = tuple(
            max(0.0, min(1.0, a * b)) for a, b in zip(aw, config.axis_weights, strict=True)
        )
        if args.verb >= 1:
            pe_labels = []
            if pe_direction[0] > 0.5:
                pe_labels.append("X(RL)")
            if pe_direction[1] > 0.5:
                pe_labels.append("Y(AP)")
            if pe_direction[2] > 0.5:
                pe_labels.append("Z(IS)")
            dir_str = "base->source (inverted)" if args.invert_affine else "source->base"
            print(
                f"Affine-projected distortion: PE along {'+'.join(pe_labels)}, "
                f"matrix direction={dir_str}, "
                f"axis_weights=[{merged[0]:.3f},{merged[1]:.3f},{merged[2]:.3f}]"
            )
        # Clear warp_flags -- axis_weights now carry the PE info
        config = replace(config, warp_flags=0, axis_weights=merged)

    # Load or compute weight
    weight = None
    if args.autoweight:
        # Automask base, apply mask to base, then smooth for soft-edged weight.
        # automask is pure conv3d/tensor ops; run it on the user's device --
        # forcing CPU here ran hundreds of conv3d passes single-threaded and
        # dominated startup on large (e.g. 1mm anatomical) volumes.
        base_dev = base_3d.float().to(device)
        mask_bin = automask(base_dev, device=device)
        masked_base = base_dev * mask_bin.float()
        weight = _gaussian_smooth_3d(masked_base, sigma=args.autoweight_blur)
        # Normalize to [0, 1]
        w_max = weight.max()
        if w_max > 0:
            weight = weight / w_max
        if args.verb >= 1:
            n_nonzero = (weight > 0).sum().item()
            n_total = weight.numel()
            print(
                f"Autoweight: automask + smooth base(sigma={args.autoweight_blur:.1f}), "
                f"{n_nonzero}/{n_total} nonzero voxels "
                f"({100 * n_nonzero / n_total:.1f}%)"
            )
        if args.save_autoweight is not None:
            with spinner(f"Writing {Path(args.save_autoweight).name}"):
                save_image(weight, args.save_autoweight, header_info=base_info)
            if args.verb >= 1:
                print(f"Saved autoweight: {args.save_autoweight}")
    elif args.useweight is not None:
        with spinner(f"Loading {Path(args.useweight).name}"):
            weight, _ = load_image(args.useweight, device=torch.device("cpu"))

    # Output prefix (strip extension; -prefix out.nii.zst requests zstd-compressed output)
    pfx = parse_prefix(args.prefix)
    prefix, nii_ext = pfx.stem, pfx.nifti_ext
    # The warped image keeps -prefix; only the fields follow -warp_prefix.
    warp_stem = _warp_stem(args, pfx)

    pad_x, pad_x_hi, pad_y, pad_y_hi, pad_z, pad_z_hi = _padding_faces(padding)

    # Per-level dump callback:
    #   -save_intermediates -> warp + image files in {prefix}_levels/
    #   -partial_warps      -> per-level warp files beside the prefix
    #   -partials           -> warped images concatenated into one 4D movie
    #                          {prefix}_partials.nii.gz (flushed after the run)
    # In timeseries mode only the first volume dumps (warned below).
    # -movie records the first registration only, like the per-level dumps.
    movie_rec = None

    level_cb = None
    if args.save_intermediates or args.partials or args.partial_warps:
        level_cb = _LevelDumper(
            prefix,
            base_info,
            warp_padding,
            nx,
            ny,
            nz,
            folder=args.save_intermediates,
            warp_files=args.partial_warps,
            movie=args.partials,
        )
        if args.verb >= 1:
            outs = []
            if args.save_intermediates:
                outs.append(f"warp+image files in {prefix}_levels/")
            if args.partial_warps:
                outs.append(f"per-level warps {prefix}_WARP_lev##.nii.gz")
            if args.partials:
                outs.append(f"warped-image movie {prefix}_partials.nii.gz")
            print("Per-level output: " + "; ".join(outs))
            if timeseries_mode:
                print("  NOTE: timeseries mode — only volume 0 dumps per-level output")

    # --- Process volumes ---
    # Enable TF32 matmul precision on Ampere+ GPUs (free perf, ~1e-5 precision)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    all_warped = []

    if timeseries_mode:
        # For 'first' base method (internal base only): prepend unwarped base to output
        if args.base_method == "first" and not source_is_4d:
            all_warped.append(base_3d.clone())

        zpad = _zeropad_width(nt_full)
        do_tsmooth = args.tsmooth > 0
        do_warp_pcs = args.n_pcs > 0
        as_5d = args.warp_format == "5d"
        # 5D output writes one file after the loop, so it must hold every frame's
        # warp in RAM (like tsmooth/PC extraction already do). Folder mode streams
        # each warp to disk and only retains them when tsmooth/PCs need them.
        collect_warps = do_tsmooth or do_warp_pcs or as_5d
        # In 5D mode the per-frame files aren't written (one 5D file instead), and
        # the warp indices are recorded so the 5D frames stay in timeseries order.
        stream_files = not args.no_save_warp and not as_5d

        # Create warp output directory (folder mode, or for the PC .1D output).
        warp_dir = f"{warp_stem}_warps"
        if (not args.no_save_warp and not as_5d) or do_warp_pcs:
            os.makedirs(warp_dir, exist_ok=True)
            if args.verb >= 1 and not as_5d:
                print(f"Warp output directory: {warp_dir}/")
        # Base name for warp files inside the directory
        warp_basename = os.path.basename(warp_stem)

        # Keep raw voxel-unit warps in CPU RAM when temporal smoothing / PCs / 5D need them.
        all_warps_raw: list[tuple[Tensor, Tensor, Tensor]] = []
        warp_indices: list[int] = []  # per-frame source index, parallel to all_warps_raw

        # For 'first' base method (internal base only): write an identity (zero) warp for vol 0
        # so the warp file count matches the timeseries length.
        if args.base_method == "first" and not source_is_4d:
            padded_shape = (nz + pad_z + pad_z_hi, ny + pad_y + pad_y_hi, nx + pad_x + pad_x_hi)
            zero_xd = torch.zeros(padded_shape)
            zero_yd = torch.zeros(padded_shape)
            zero_zd = torch.zeros(padded_shape)
            if stream_files:
                save_warp_field(
                    zero_xd,
                    zero_yd,
                    zero_zd,
                    os.path.join(warp_dir, f"{warp_basename}_WARP_t{0:0{zpad}d}.nii.gz"),
                    header_info=base_info,
                    padding=warp_padding,
                    units="mm",
                )
            if collect_warps:
                all_warps_raw.append((zero_xd, zero_yd, zero_zd))
                warp_indices.append(0)
            del zero_xd, zero_yd, zero_zd

        # Track previous warps for chaining (-chainwarp / -lookback)
        chain_warps = args.chainwarp
        lookback_n = max(1, args.lookback) if chain_warps else 1
        # Ring buffer of (unpadded_warp, source_index) for lookback
        warp_buffer: deque[tuple[tuple[Tensor, Tensor, Tensor], int]] = deque(
            maxlen=lookback_n,
        )
        # Seed with initial_warp if provided
        if initial_warp is not None and chain_warps:
            warp_buffer.append((initial_warp, -1))

        if chain_warps and args.verb >= 1:
            chain_msg = "Chaining warps: each volume initialized from previous result"
            if lookback_n > 1:
                chain_msg += f", lookback={lookback_n}"
            if args.chain_inilev > 0:
                chain_msg += f", skipping to level {args.chain_inilev} for chained vols"
            print(chain_msg)

        for i, src_idx in enumerate(source_indices):
            src_vol = base_data[src_idx]

            # Per-volume config: chain_inilev and/or motion-projected axis weights
            vol_config = config
            vol_overrides = {}
            if chain_warps and i > 0 and args.chain_inilev > 0:
                vol_overrides["start_level"] = args.chain_inilev
            if motion_params is not None and pe_direction is not None:
                if src_idx < len(motion_params):
                    roll, pitch, yaw = motion_params[src_idx][:3]
                    aw = _compute_axis_weights_from_motion(roll, pitch, yaw, pe_direction)
                    vol_overrides["axis_weights"] = aw
                    if args.verb >= 2:
                        print(
                            f"  Motion-projected weights: "
                            f"X={aw[0]:.4f} Y={aw[1]:.4f} Z={aw[2]:.4f} "
                            f"(roll={roll:.2f} pitch={pitch:.2f} yaw={yaw:.2f})"
                        )
            # First volume only: attach per-level intermediate callback
            if level_cb is not None and i == 0:
                vol_overrides["level_callback"] = level_cb
            if args.movie is not None and i == 0:
                movie_rec = build_warp_movie_recorder(
                    args, base_3d, src_vol, base_info["affine"], device, "qwarp", mask=weight
                )
                vol_overrides["movie_recorder"] = movie_rec
            if vol_overrides:
                vol_config = replace(config, **vol_overrides)

            # Choose best init warp from lookback buffer
            chosen_warp = None
            chosen_label = ""
            if chain_warps and len(warp_buffer) > 0:
                if len(warp_buffer) == 1:
                    chosen_warp, chosen_src = warp_buffer[-1]
                    chosen_label = f"vol[{chosen_src}]" if chosen_src >= 0 else "iniwarp"
                else:
                    # Evaluate each candidate: compute pearson corr with base
                    # after applying the candidate warp to this source volume
                    best_cost = float("inf")
                    base_gpu = base_3d.float().to(device)
                    src_gpu = src_vol.float().to(device)
                    for cand_warp, cand_src in warp_buffer:
                        # Pad source and warp, apply, crop, compute cost
                        src_p = _pad_volume_faces(src_gpu, padding)
                        cxd = cand_warp[0].float().to(device)
                        cyd = cand_warp[1].float().to(device)
                        czd = cand_warp[2].float().to(device)
                        # Pad the unpadded warp to padded grid for application
                        cxd_p = _pad_volume_faces(cxd, padding)
                        cyd_p = _pad_volume_faces(cyd, padding)
                        czd_p = _pad_volume_faces(czd, padding)
                        warped_test = warp_image_linear(src_p, cxd_p, cyd_p, czd_p)
                        # Crop to unpadded and compute correlation with base
                        wt = _crop_padding(warped_test, padding, (nz, ny, nx))
                        # Simple global Pearson correlation
                        bf = base_gpu.reshape(-1)
                        wf = wt.reshape(-1)
                        bm = bf - bf.mean()
                        wm = wf - wf.mean()
                        cost = -(bm * wm).sum() / ((bm * bm).sum() * (wm * wm).sum()).sqrt()
                        cost_val = cost.item()
                        del src_p, cxd, cyd, czd, cxd_p, cyd_p, czd_p, warped_test, wt
                        if cost_val < best_cost:
                            best_cost = cost_val
                            chosen_warp = cand_warp
                            chosen_src = cand_src
                    chosen_label = f"vol[{chosen_src}]" if chosen_src >= 0 else "iniwarp"
                    if args.verb >= 1:
                        print(
                            f"  Lookback: best init from {chosen_label} "
                            f"(cost={best_cost:.5f}, {len(warp_buffer)} candidates)"
                        )
                    del base_gpu, src_gpu
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            if args.verb >= 1:
                init_str = ""
                if chain_warps and chosen_warp is not None:
                    init_str = f", init from {chosen_label} warp"
                    if args.chain_inilev > 0:
                        init_str += f", inilev={args.chain_inilev}"
                elif initial_warp is not None and i == 0:
                    init_str = ", init from -iniwarp"
                if motion_params is not None and "axis_weights" in vol_overrides:
                    aw = vol_overrides["axis_weights"]
                    init_str += f", axwt=[{aw[0]:.3f},{aw[1]:.3f},{aw[2]:.3f}]"
                print(f"\n=== Warping vol[{src_idx}] -> base ({i + 1}/{nt}){init_str} ===")

            base_gpu = base_3d.float().to(device)
            src_gpu = src_vol.float().to(device)
            w_gpu = weight.float().to(device) if weight is not None else None

            warped, xd, yd, zd = qwarp(
                base_gpu,
                src_gpu,
                weight=w_gpu,
                initial_warp=chosen_warp if chain_warps else initial_warp,
                config=vol_config,
                device=device,
                padding=padding,
                pad=use_pad,
            )

            all_warped.append(warped.cpu())

            # Move warps to CPU
            xd_cpu, yd_cpu, zd_cpu = xd.cpu(), yd.cpu(), zd.cpu()

            # Save per-volume warp (original, unsmoothed) — folder mode streams to
            # disk here; 5D mode collects and writes one file after the loop.
            if stream_files:
                save_warp_field(
                    xd_cpu,
                    yd_cpu,
                    zd_cpu,
                    os.path.join(warp_dir, f"{warp_basename}_WARP_t{src_idx:0{zpad}d}.nii.gz"),
                    header_info=base_info,
                    padding=warp_padding,
                    units="mm",
                )

            # Keep raw warps for temporal smoothing, PC extraction, or 5D output.
            if collect_warps:
                all_warps_raw.append((xd_cpu, yd_cpu, zd_cpu))
                warp_indices.append(src_idx)

            # Chain: crop padded warp back to unpadded size, add to buffer
            if chain_warps:
                unpadded_warp = tuple(
                    _crop_padding(comp, padding, (nz, ny, nx)) for comp in (xd_cpu, yd_cpu, zd_cpu)
                )
                warp_buffer.append((unpadded_warp, src_idx))
            elif not collect_warps:
                del xd_cpu, yd_cpu, zd_cpu

            # Free GPU tensors (caching allocator reuses memory for next volume)
            del warped, xd, yd, zd, base_gpu, src_gpu, w_gpu

        # Save original (unsmoothed) 4D warped timeseries
        warped_4d = torch.stack(all_warped, dim=0)
        with spinner(f"Writing {Path(prefix).name}{nii_ext}"):
            save_image(warped_4d, f"{prefix}{nii_ext}", header_info=base_info)
        if args.verb >= 1:
            print(f"\nSaved: {prefix}{nii_ext} ({warped_4d.shape[0]} volumes)")

        # 5D warp output (folder mode already streamed the per-frame files above).
        if as_5d and not args.no_save_warp and all_warps_raw:
            _write_warp_timeseries(
                all_warps_raw,
                as_5d=True,
                prefix=prefix,
                warp_dir=warp_dir,
                warp_basename=warp_basename,
                indices=warp_indices,
                zpad=zpad,
                base_info=base_info,
                warp_padding=warp_padding,
                verb=args.verb,
            )

        # --- Temporal warp smoothing ---
        if do_tsmooth and all_warps_raw:
            smoothed_warps = _temporal_smooth_warps(
                all_warps_raw,
                args.tsmooth,
                args.verb,
            )

            # 5D smoothed-warp output (smoothed_warps is frame-ordered like all_warps_raw).
            if as_5d and not args.no_save_warp and smoothed_warps:
                _write_warp_timeseries(
                    smoothed_warps,
                    as_5d=True,
                    prefix=prefix,
                    warp_dir=warp_dir,
                    warp_basename=warp_basename,
                    indices=warp_indices,
                    zpad=zpad,
                    base_info=base_info,
                    warp_padding=warp_padding,
                    tag="WARPsmooth",
                    verb=args.verb,
                )

            # Save smoothed warps and recompute warped 4D
            all_warped_smooth = []
            if args.base_method == "first" and not source_is_4d:
                all_warped_smooth.append(base_3d.clone())

            # When base_method=="first" (internal base), all_warps_raw has an identity warp
            # prepended at index 0, so smoothed_warps is offset by 1 from
            # source_indices.
            warp_offset = 1 if (args.base_method == "first" and not source_is_4d) else 0

            for i, src_idx in enumerate(source_indices):
                sxd, syd, szd = smoothed_warps[i + warp_offset]

                # Save smoothed warp (folder mode; 5D was written above in one file).
                if stream_files:
                    save_warp_field(
                        sxd,
                        syd,
                        szd,
                        os.path.join(
                            warp_dir, f"{warp_basename}_WARPsmooth_t{src_idx:0{zpad}d}.nii.gz"
                        ),
                        header_info=base_info,
                        padding=warp_padding,
                        units="mm",
                    )

                # Recompute warped volume from smoothed warp
                src_vol = base_data[src_idx]
                warped_smooth = _apply_warp_to_volume(
                    src_vol,
                    sxd,
                    syd,
                    szd,
                    padding,
                    device,
                    interp=args.final,
                )
                all_warped_smooth.append(warped_smooth)

            # Save temporally smoothed 4D
            warped_4d_smooth = torch.stack(all_warped_smooth, dim=0)
            with spinner(f"Writing {Path(prefix).name}_tsmooth{nii_ext}"):
                save_image(warped_4d_smooth, f"{prefix}_tsmooth{nii_ext}", header_info=base_info)
            if args.verb >= 1:
                print(
                    f"Saved: {prefix}_tsmooth{nii_ext} ({warped_4d_smooth.shape[0]} volumes, smoothed)"
                )

        # --- Extract warp PCs as regressors of no interest ---
        if do_warp_pcs and all_warps_raw:
            _extract_warp_pcs(
                all_warps_raw,
                args.n_pcs,
                do_x=not args.noXdis,
                do_y=not args.noYdis,
                do_z=not args.noZdis,
                padding=padding,
                nx=nx,
                ny=ny,
                nz=nz,
                out_path=os.path.join(warp_dir, f"{warp_basename}_warpPCs.1D"),
                verb=args.verb,
            )

    else:
        # Standard mode: separate base and source
        all_xd, all_yd, all_zd = [], [], []

        for t in range(nt):
            if nt > 1:
                src_vol = source_data[t]
                if args.verb >= 1:
                    print(f"\n=== Timepoint {t + 1}/{nt} ===")
            else:
                src_vol = source_data if source_data.ndim == 3 else source_data[0]

            base_gpu = base_3d.float().to(device)
            src_gpu = src_vol.float().to(device)
            w_gpu = weight.float().to(device) if weight is not None else None

            # Attach intermediate-save callback only on first timepoint
            t_config = config
            if level_cb is not None and t == 0:
                t_config = replace(config, level_callback=level_cb)
                if nt > 1 and args.verb >= 1:
                    print("  (saving intermediates for this timepoint only)")
            if args.movie is not None and t == 0:
                movie_rec = build_warp_movie_recorder(
                    args, base_3d, src_vol, base_info["affine"], device, "qwarp", mask=weight
                )
                t_config = replace(t_config, movie_recorder=movie_rec)
                if nt > 1 and args.verb >= 1:
                    print("  (-movie records this timepoint only)")

            warped, xd, yd, zd = qwarp(
                base_gpu,
                src_gpu,
                weight=w_gpu,
                initial_warp=initial_warp,
                config=t_config,
                device=device,
                padding=padding,
                pad=use_pad,
            )

            all_warped.append(warped.cpu())
            all_xd.append(xd.cpu())
            all_yd.append(yd.cpu())
            all_zd.append(zd.cpu())

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Save results
        if nt > 1:
            warped_4d = torch.stack(all_warped, dim=0)
            with spinner(f"Writing {Path(prefix).name}{nii_ext}"):
                save_image(warped_4d, f"{prefix}{nii_ext}", header_info=base_info)
            if not args.no_save_warp:
                _write_warp_timeseries(
                    [(all_xd[t], all_yd[t], all_zd[t]) for t in range(nt)],
                    as_5d=args.warp_format == "5d",
                    prefix=prefix,
                    warp_dir=f"{warp_stem}_warps",
                    warp_basename=os.path.basename(warp_stem),
                    indices=list(range(nt)),
                    zpad=_zeropad_width(nt),
                    base_info=base_info,
                    warp_padding=warp_padding,
                    verb=args.verb,
                )

            # Extract warp PCs if requested
            if args.n_pcs > 0 and nt > 1:
                warp_dir = f"{warp_stem}_warps"
                os.makedirs(warp_dir, exist_ok=True)
                warp_basename = os.path.basename(warp_stem)
                all_warps_raw = [(all_xd[t], all_yd[t], all_zd[t]) for t in range(nt)]
                _extract_warp_pcs(
                    all_warps_raw,
                    args.n_pcs,
                    do_x=not args.noXdis,
                    do_y=not args.noYdis,
                    do_z=not args.noZdis,
                    padding=padding,
                    nx=nx,
                    ny=ny,
                    nz=nz,
                    out_path=os.path.join(warp_dir, f"{warp_basename}_warpPCs.1D"),
                    verb=args.verb,
                )
        else:
            with spinner(f"Writing {Path(prefix).name}{nii_ext}"):
                save_image(all_warped[0], f"{prefix}{nii_ext}", header_info=base_info)
            if not args.no_save_warp:
                save_warp_field(
                    all_xd[0],
                    all_yd[0],
                    all_zd[0],
                    f"{warp_stem}_WARP.nii.gz",
                    header_info=base_info,
                    padding=warp_padding,
                    units="mm",
                )

    # Post-hoc resample to requested voxel size
    if args.dxyz is not None:
        import numpy as np

        old_vox = np.sqrt((base_info["affine"][:3, :3] ** 2).sum(axis=0))
        base_shape_zyx = (nz, ny, nx)
        new_shape, new_affine = _regrid_to_dxyz(base_shape_zyx, base_info["affine"], args.dxyz)
        if args.verb >= 1:
            print(
                f"\n-dxyz {args.dxyz} mm: ({nz},{ny},{nx}) @ "
                f"{old_vox[0]:.2f}mm -> {new_shape} @ {args.dxyz:.2f}mm"
            )
        dxyz_info = {"affine": new_affine, "header": base_info["header"].copy()}
        out_path = f"{prefix}{nii_ext}"
        with spinner(f"Loading {Path(out_path).name}"):
            warped_data, _ = load_image(out_path, device=torch.device("cpu"))
        if warped_data.dim() == 4:
            resampled = torch.stack(
                [
                    resample_to_base_grid(vol, new_shape, base_info["affine"], new_affine)
                    for vol in warped_data
                ]
            )
        else:
            resampled = resample_to_base_grid(
                warped_data, new_shape, base_info["affine"], new_affine
            )
        with spinner(f"Writing {Path(out_path).name}"):
            save_image(resampled, out_path, header_info=dxyz_info)
        if args.verb >= 1:
            print(f"Resampled output to {args.dxyz}mm: {out_path}")

    # Flush the per-level warped-image movie (-partials), if requested.
    if level_cb is not None:
        n_movie = len(level_cb.frames)
        level_cb.finalize()
        if args.verb >= 1 and args.partials and n_movie:
            print(f"Per-level movie: {prefix}_partials.nii.gz ({n_movie} levels)")

    render_warp_movie(movie_rec, args, args.verb)

    elapsed = time.time() - t0
    if args.verb >= 1:
        print(f"\nDone. Total time: {elapsed:.1f}s")
        print(f"Output: {prefix}{nii_ext}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
