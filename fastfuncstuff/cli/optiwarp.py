"""Command-line interface for ffs_optiwarp — GPU optical-flow nonlinear registration.

The third nonlinear-registration backend, alongside ``ffs_qwarp`` (AFNI 3dQwarp patch
optimization) and ``ffs_formwarp`` (ANTs SyN). This one solves the optical-flow
brightness-constancy equation for a dense 3-D displacement field — the same idea
``ffs_locomoco`` applies to residual EPI motion, here as a general image-to-image warper.
The output warp is in the same on-disk format ``ffs_nwarp`` consumes.

It assumes the two images already agree affinely (run ``ffs_allineate`` first) and solves
for the residual deformation: anat -> MNI, ses-01 -> ses-12, EPI -> fieldmap.

Usage:
    # Same-modality subtle warp, save the moving->fixed warp
    ffs_optiwarp -base fixed.nii.gz -source moving.nii.gz -prefix warped.nii.gz -save_warp

    # Anat -> template (same contrast, different scanner/bias): localnorm is the default
    ffs_optiwarp -base MNI152_T1.nii.gz -source anat.nii.gz -prefix anat2mni.nii.gz \\
        -force lk -shrink 8x4x2x1 -smooth 3x2x1x0 -iters 150x100x70x40 -save_warp

    # Genuinely cross-modal (EPI -> T1): register edges, which are sign-free
    ffs_optiwarp -base T1.nii.gz -source epi.nii.gz -prefix epi2anat.nii.gz \\
        -match gradmag -automask -save_warp

    # Flow for the global fit, then hand off to the qwarp engine for fine detail
    ffs_optiwarp -base fixed.nii.gz -source moving.nii.gz -prefix out.nii.gz \\
        -final_qwarp -minpatch 13 -save_warp

    # Distortion-style: restrict the deformation to the Y (phase-encode) axis
    ffs_optiwarp -base b0.nii.gz -source epi.nii.gz -prefix corr.nii.gz -noXdis -noZdis
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from fastfuncstuff.cli_help import KERNEL_HELP, FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_coverage_args,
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
    frame_coverage,
    parse_prefix,
    preallineate_outputs,
    render_warp_movie,
    resolve_movie_path,
    run_batch_jobs,
    run_with_preallineate,
    sanitize_volume,
    setup_device,
    spinner,
    warp_support,
)
from fastfuncstuff.processing.affine import base_into_source_frame
from fastfuncstuff.processing.formwarp import METRICS
from fastfuncstuff.processing.interp import WARP_INTERP_MODES
from fastfuncstuff.processing.io import load_image, save_image, save_warp_field, save_warp_series
from fastfuncstuff.processing.optiwarp import (
    FORCES,
    MATCH_MODES,
    NO_X_DISP,
    NO_Y_DISP,
    NO_Z_DISP,
    STEP_MODES,
    OptiwarpConfig,
    optiwarp,
)
from fastfuncstuff.processing.warp import QwarpConfig
from fastfuncstuff.units import (
    parse_schedule,
    parse_shrink,
    to_patch,
    to_radius,
    to_voxels,
    voxdims_from_affine,
    voxels_arg,
)
from fastfuncstuff.utils import REGISTRATION_TF32


def _fmt_schedule(values) -> str:
    """A schedule tuple as the ANTs-style ``4x2x1`` string argparse shows as default."""
    return "x".join(f"{v:g}" for v in values)


# Argparse defaults are READ FROM the engine's config dataclass, never re-typed
# here. A default that lives in two places drifts, and it did: the iteration
# ceiling was raised in the engine after measuring that the old one starved the
# finest level, and this CLI kept passing the old value, so every command-line
# run silently kept the schedule the change existed to fix. The dataclass is the
# single source of truth; this is a view of it.
# Which PRESETS family `-type` should look up for this tool. The optiwarp
# force models share a parameter set, so one entry covers all three.
# Only the fallback now: which engine a recipe means is the recipe's to say.
_PRESET_BACKEND = "optiwarp_demons"

_D = OptiwarpConfig()


def _int_list(spec: str) -> tuple[int, ...]:
    """Parse an ANTs-style ``4x2x1`` (or ``4,2,1``) spec into a tuple of ints."""
    return tuple(int(p) for p in spec.replace(",", "x").split("x") if p != "")


_EPILOG = """\
THE FLOW MODELS (-force)
------------------------
The models start from brightness constancy under a local displacement, so for
the currently warped source image W and the fixed
image F, the displacement increment d must satisfy

    d . grad(W)  +  (W - F)  =  0

That is ONE equation per voxel in THREE unknowns -- the aperture problem. You can
infer displacement across an edge but not along it. The models supply additional
information through spatial support, regularity, or gradient constancy.

  demons  Take the minimum-norm solution, which lies along the gradient:
              d = -(W-F) * grad(W) / ( |grad(W)|^2 + (W-F)^2 / K^2 )
          The first denominator term is the plain least-squares one and blows up
          where the image is flat. The second (K = -demons_noise) is the Thirion /
          Cachier regularizer: where the two images disagree strongly -- noise, or
          no true correspondence at all -- it dominates and shrinks the step
          instead of trusting a bad linearization. Bounds any single step near
          K/2 voxels. One pass over the volume, no solve: the cheapest model, and
          the default. Weakness: motion tangential to an edge is invisible to it,
          so it leans on the regularizer to fill in.

  lk      Lucas-Kanade. Assume d is CONSTANT over a (2*-lk_radius+1)^3 window and
          least-squares the resulting 3x3 system per voxel:
              [ sum g g^T ] d  =  -[ sum g * (W-F) ]
          Spatial support, not a prior, is what closes the aperture problem, so
          this is the model that recovers displacement ALONG an edge -- as long as
          the window contains some structure with a second orientation.
          -lk_reg ridges the 3x3 (relative to its mean trace) for the directions
          that are still degenerate. Costs a 3x3 solve per voxel; the sharpest
          choice when the anatomy has corners and junctions rather than long
          smooth boundaries.

  hs      Horn-Schunck. Close the system GLOBALLY: minimize the brightness error
          plus -hs_alpha times the gradient of the flow field, over the whole
          volume at once, by -hs_iters Jacobi sweeps. Each voxel relaxes toward
          its neighbours' average and is then corrected along the gradient.
          Information propagates from textured regions into flat ones, which
          neither of the others do. The smoothest and slowest-moving; raise
          -hs_alpha for more rigidity.

  gradient  Experimental LK with brightness AND gradient constancy. Each local
          3x3 system combines intensity and boundary-shape evidence, weighted by
          -gradient_weight. Uses -lk_radius/-lk_reg. Updates are capped locally
          before smoothing so an ambiguous neighbourhood cannot throttle the
          whole field. Intended for testing; no tuned preset yet.

Rule of thumb: start with demons. Switch to lk if the warp looks like it is
sliding along boundaries instead of across them. Use hs when large homogeneous
regions need to be carried by their edges.

MATCHING ACROSS CONTRAST (-match)
---------------------------------
Brightness constancy is a statement about MODALITY, and -match is how far it is
relaxed. -match localnorm (the default) locally z-scores both images, removing
bias fields, shading and any spatially varying gain -- the right choice across
sessions or scanners at the same contrast. It does NOT survive a contrast
inversion: the local z-score of an inverted image is the negated map, so the
force points backwards everywhere. For genuinely cross-modal pairs (T1 vs T2,
EPI vs anat) use -match gradmag, which registers locally normalized gradient
magnitude: edges sit in the same place with the same sign in every modality.

KEEPING THE FIELD HONEST
------------------------
Nothing in the flow equation knows about topology, so by default each update is
exponentiated (scaling-and-squaring) and composed rather than added. The fold
guard checks the candidate on the discrete grid and rejects illegal updates;
pyramid transfers are checked too. -save_jacobian records the determinant;
values <= 0 are folded voxels. -step_mode additive uses addition with the same
guard. -final_qwarp then hands the converged field to the ffs_qwarp
engine for a fine-scale, pure image-match polish: flow is good at FINDING the
deformation, patch optimization is good at nailing the last half-voxel.

WHICH NONLINEAR BACKEND
-----------------------
  ffs_optiwarp (this)  Solves for the field from brightness constancy. The fastest
                       way to FIND a deformation; loosest on its own.
  ffs_qwarp            AFNI 3dQwarp overlapping polynomial patches; sharpest at fine
                       local detail. Reachable from here with -final_qwarp.
  ffs_formwarp         ANTs SyN dense symmetric field; free inverse and halfway
                       warps, the steadiest for large smooth deformations.
All three assume the pair is already affinely aligned -- run ffs_allineate first.
This tool requires base and source to be on the SAME GRID.

HOW A LEVEL RUNS
----------------
-shrink/-smooth/-iters are per-level, coarse to fine (default 4x2x1 / 2x1x0 /
100x70x40). Each iteration: prep intensities (-match), solve the flow equation
(-force), smooth the update by -update_sigma (fluid), clamp the largest
displacement to -max_step voxels, compose (or add) it, then smooth the accumulated
field by -total_sigma (elastic). The BEST-metric field is always what gets
returned, so a long -iters can never hand back a worse warp than the minimum it
saw; -conv_window / -conv_thresh only decide when to stop early.

NOT ENOUGH WARP (structures still visibly misaligned)
-----------------------------------------------------
  * Stopped too early: raise -iters, lower -conv_thresh (1e-6 -> 1e-8), or
    -conv_window 0 to run the full budget (still best-restored).
  * Total travel is bounded by -max_step x iterations. Raise -max_step (1.0 -> 2.0)
    for a big deformation, or add iterations at the coarse levels.
  * Detail smoothed away: -total_sigma 1.0 is elastic smoothing of the ACCUMULATED
    field and is the strongest brake on fine detail -- try 0.5 or 0. -update_sigma
    is the gentler one to keep.
  * Motion along a boundary is being missed (the warp slides instead of crossing):
    that is the demons aperture blind spot by construction. Switch -force lk (raise
    -lk_radius 2 -> 3 if it is noisy, lower -lk_reg for a sharper solve).
  * Large homogeneous regions do not move at all: nothing inside them constrains the
    flow. -force hs propagates displacement inward from the edges; lower -hs_alpha
    to let it move more, raise -hs_iters so it propagates farther per solve.
  * Steps damped everywhere with -force demons: raise -demons_noise (1.0 -> 2.0).
    It is the intensity difference, in prepped units (~1 sigma after localnorm), at
    which the force is deliberately shrunk.
  * The last half-voxel never lands: that is what -final_qwarp is for. Flow finds
    the deformation; patches nail the residual (-minpatch controls how fine).

TOO MUCH WARP (anatomy distorted, ripples, folding)
---------------------------------------------------
  * Check before you tune: -save_jacobian writes the determinant map, and any value
    <= 0 is a folded voxel. In the default -step_mode diffeo folding cannot happen
    by construction; if you switched to additive, switch back.
  * Raise -total_sigma (elastic) first, then -update_sigma (fluid).
  * Lower -max_step so each iteration commits less.
  * Drop the finest level (-shrink 4x2 -smooth 2x1 -iters 100x70) -- full resolution
    is where implausible deformation is bought.
  * -force lk over-warps where a window has no second orientation: raise -lk_reg
    (1e-2 -> 1e-1) to ridge the degenerate directions, or raise -lk_radius.
  * Distortion-only: -noXdis / -noYdis / -noZdis zero that component of every update.
  * The polish specifically: the qwarp hand-off runs with reject-worse-levels ON, so
    it can only improve the cost it inherits; -qwarp_penfac raises the patch penalty
    and -minpatch raises the finest scale it is allowed to touch.

WRONG-LOOKING WARP / CROSS-MODAL PAIRS
--------------------------------------
If the warp diverges or pushes structures the wrong way on a cross-contrast pair,
the cause is almost always -match, not the regularization: localnorm's local
z-score NEGATES under a contrast inversion, so the force points backwards in every
voxel. Use -match gradmag for T1/T2/EPI-to-anat. It is blinder inside homogeneous
tissue (only boundaries survive), which is a fair trade for a defined force. The
-metric is only the referee that picks the best iterate -- pair it with the data
(lpc for inverted contrast) but do not expect it to fix a wrong -match.

Clipped FoV: the tissue/nothing cliff is the strongest gradient in the volume and
-match gradmag registers gradients, so leave the coverage handling on (-void_guard,
-coverage_erode) rather than relying on a brain mask.

TOO SLOW
--------
  * -force demons is one pass with no solve; lk costs a 3x3 solve per voxel and hs
    costs -hs_iters Jacobi sweeps per iteration. Try demons + more iterations before
    a fancier force.
  * Shorten the finest level's -iters; coarse levels are nearly free.
  * -final_qwarp is a full qwarp run on top -- raise -minpatch if it dominates.
  * 4D -source registers every volume independently; that cost scales linearly.
"""


def parse_args(
    argv: list[str] | None = None, namespace: argparse.Namespace | None = None
) -> argparse.Namespace:
    p = FfsArgumentParser(
        prog="ffs_optiwarp",
        description="GPU optical-flow (demons / Lucas-Kanade / Horn-Schunck) "
        "nonlinear registration.",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )

    # I/O
    p.add_argument("-base", default=None, help="Fixed/target image (3D) [required unless -batch].")
    p.add_argument(
        "-source",
        default=None,
        help="Moving image to deform (3D or 4D series) [required unless -batch].",
    )
    p.add_argument(
        "-prefix", default=None, help="Output path for the warped image [required unless -batch]."
    )
    add_batch_args(
        p,
        tool="ffs_optiwarp",
        what="optical-flow registrations",
        example="-base ref.nii.gz -source run2.nii.gz -prefix run2_nl.nii.gz -save_warp",
        skip_note="-prefix / -warp_prefix",
    )
    p.add_argument(
        "-warp_prefix",
        "-warp-prefix",
        default=None,
        help="Name the warp/inverse/Jacobian outputs off THIS stem instead of "
        "-prefix. For the case where several runs write their own warped image but "
        "share one warp -- naming both off -prefix would have them overwrite each "
        "other's field.",
    )
    p.add_argument(
        "-matrix",
        "-1Dmatrix",
        "-1Dmatrix_apply",
        default=None,
        help="An .aff12.1D affine (as ffs_allineate -1Dmatrix_save writes) taking the "
        "SOURCE to the base. Given this, the source is NOT expected to be pre-aligned: "
        "the matrix is inverted and the BASE is resampled (wsinc5) onto the source's "
        "own grid, and the flow is estimated there. The source is never resampled, so "
        "it keeps every voxel it acquired. Everything written out -- warped image and "
        "warp fields -- is then on the SOURCE grid; carry it to base space with the "
        "warp applied to the source first: "
        "ffs_nwarp -source src.nii -nwarp 'matrix.aff12.1D out_WARP.nii' -master base.nii. "
        "NOTE: this does not recover a clipped FoV, it relocates it -- the base is what "
        "falls out of frame now, and the fixed image is the one interpolated.",
    )
    add_preallineate_args(p, "ffs_optiwarp")
    p.add_argument(
        "-save_warp",
        "-save-warp",
        action="store_true",
        help="Save the moving->fixed warp ({prefix}_WARP.nii.gz).",
    )
    p.add_argument(
        "-save_inverse",
        "-save-inverse",
        action="store_true",
        help="Save the fixed->moving inverse warp ({prefix}_WARPINV.nii.gz).",
    )
    p.add_argument(
        "-save_jacobian",
        "-save-jacobian",
        action="store_true",
        help="Save the Jacobian determinant map ({prefix}_JAC.nii.gz). <=0 marks folding.",
    )
    p.add_argument(
        "-warp_format",
        "-warp-format",
        choices=["5d", "folder"],
        default="5d",
        help="Timeseries mode only (4D -source): warp on-disk format. '5d' = one "
        "{prefix}_WARP file (nx,ny,nz,T,3, default); 'folder' = {prefix}_WARP/ of "
        "numbered 4D frames. Both are consumed by ffs_nwarp -nwarp / ffs_util_pcwarp.",
    )

    # Flow model
    flow = p.add_argument_group("optical-flow model")
    flow.add_argument(
        "-force",
        choices=FORCES,
        default="demons",
        help="How to close the aperture problem (see the FLOW MODELS section below). "
        "demons: step along the gradient, damped where the images disagree - cheapest, "
        "blind to motion along an edge. lk: least-squares a 3x3 system over a "
        "neighbourhood - sees motion along edges, needs local structure. hs: global "
        "smoothness prior by Jacobi relaxation - propagates flow from textured regions "
        "into flat ones, smoothest and slowest. gradient: experimental local LK flow "
        "using brightness and gradient constancy, with locally capped updates.",
    )
    flow.add_argument(
        "-asymmetric_force",
        "-asymmetric-force",
        action="store_true",
        help="Use only the moving image's gradient in the flow equation instead of the "
        "symmetric (grad_moving + grad_fixed)/2 default.",
    )
    flow.add_argument(
        "-match",
        choices=MATCH_MODES,
        default="localnorm",
        help="Intensity prep before the flow solve: localnorm (local z-score; removes "
        "bias fields and gain, the cross-session default), gradmag (locally normalized "
        "gradient magnitude; the only mode that survives a contrast inversion, so use "
        "it for cross-modal T1/T2/EPI pairs), meanstd (global z-score), none (raw). "
        "Estimation only; the saved image is warped from the raw source.",
    )
    flow.add_argument(
        "-match_sigma",
        "-match-sigma",
        type=voxels_arg,
        default=_D.match_sigma,
        help="Neighborhood sigma (voxels) for -match localnorm. Or a length such as 3mm.",
    )
    flow.add_argument(
        "-demons_noise",
        "-demons-noise",
        type=float,
        default=_D.demons_noise,
        help="Demons normalization K: intensity difference (in prepped units) at which "
        "the force is damped. Smaller = more conservative.",
    )
    flow.add_argument(
        "-lk_radius",
        "-lk-radius",
        type=voxels_arg,
        default=_D.lk_radius,
        help="Lucas-Kanade neighborhood half-width in voxels (window (2r+1)^3). Or a length such as 2mm.",
    )
    flow.add_argument(
        "-lk_reg",
        "-lk-reg",
        type=float,
        default=_D.lk_reg,
        help="Ridge on the LK structure tensor, relative to its mean trace.",
    )
    flow.add_argument(
        "-gradient_weight",
        type=float,
        default=_D.gradient_weight,
        help="-force gradient: relative weight of gradient constancy (0 = brightness "
        "only). Uses -lk_radius and -lk_reg. Experimental; no tuned preset yet.",
    )
    flow.add_argument(
        "-hs_alpha", "-hs-alpha", type=float, default=1.0, help="Horn-Schunck smoothness weight."
    )
    flow.add_argument(
        "-hs_iters",
        "-hs-iters",
        type=int,
        default=_D.hs_iters,
        help="Horn-Schunck Jacobi iterations per flow solve.",
    )

    # Stepping and regularization
    reg = p.add_argument_group("stepping and regularization")
    reg.add_argument(
        "-step_mode",
        "-step-mode",
        choices=STEP_MODES,
        default="diffeo",
        help="diffeo: exponentiate each update (scaling-and-squaring) and compose, so "
        "the field cannot fold. additive: classic demons, faster and unguarded.",
    )
    reg.add_argument(
        "-max_step",
        "-max-step",
        type=voxels_arg,
        default=_D.max_step,
        help="Cap on the largest per-iteration displacement, in voxels. Or a length such as 1mm.",
    )
    reg.add_argument(
        "-update_sigma",
        "-update-sigma",
        type=voxels_arg,
        default=_D.update_sigma,
        help="Fluid regularization: update-field Gaussian sigma (voxels; 0=off). Or a length such as 1mm.",
    )
    reg.add_argument(
        "-jac_floor",
        "-jac-floor",
        type=float,
        default=_D.jac_floor,
        help="Prospective det(J) below which the local anti-fold damping intervenes.\n"
        "0 lets a step fold. This is deliberately above the fold threshold: the\n"
        "guard exists to stop inversion mid-fit, not to grade the result.",
    )
    reg.add_argument(
        "-total_sigma",
        "-total-sigma",
        type=voxels_arg,
        default=_D.total_sigma,
        help="Elastic/diffusion regularization: total-field Gaussian sigma (voxels; "
        "0=off, which lets the field get loose at small scales). Or a length such as 1mm.",
    )
    reg.add_argument(
        "-invert_iters",
        "-invert-iters",
        type=int,
        default=_D.invert_iters,
        help="Fixed-point iterations for displacement-field inversion.",
    )

    # Multiresolution
    mr = p.add_argument_group("multiresolution")
    mr.add_argument(
        "-shrink",
        type=str,
        default="4x2x1",
        help="Per-level isotropic shrink factors, e.g. 4x2x1. 4x2x1mm instead gives the "
        "voxel size each level should work at, whatever the data's own.",
    )
    mr.add_argument(
        "-smooth",
        type=str,
        default=_fmt_schedule(_D.smoothing_sigmas),
        help="Per-level Gaussian pre-smoothing sigmas in voxels, e.g. 2x1x0. 2x1x0mm gives them in mm.",
    )
    mr.add_argument(
        "-iters",
        type=str,
        default=_fmt_schedule(_D.iterations),
        help="Per-level max iteration counts, e.g. 100x70x40 (an upper bound; a level "
        "usually stops earlier via convergence).",
    )
    mr.add_argument(
        "-conv_window",
        "-conv-window",
        type=int,
        default=_D.convergence_window,
        help="Trailing-window size for convergence/early-stopping. <=0 disables it "
        "(run the full -iters). The best-metric warp is always returned, so running "
        "to exhaustion never over-warps.",
    )
    mr.add_argument(
        "-conv_thresh",
        "-conv-thresh",
        type=float,
        default=_D.convergence_threshold,
        help="Convergence slope threshold; larger stops sooner.",
    )

    # Monitoring metric (referee, not the driver)
    met = p.add_argument_group("monitoring metric")
    met.add_argument(
        "-metric",
        # From the shared registry, not a second hand-maintained list: a metric
        # declared differentiable there is optimisable here by construction.
        choices=METRICS,
        default="cc",
        help="Metric used to pick the best iterate and detect convergence. The flow "
        "equation drives the update; this decides which iterate to keep.",
    )
    met.add_argument(
        "-cc_radius",
        "-cc-radius",
        type=voxels_arg,
        default=_D.cc_radius,
        help="CC neighborhood half-width in voxels (window (2r+1)^3). Or a length such as 4mm.",
    )
    met.add_argument(
        "-lpa_sigma",
        "-lpa-sigma",
        type=voxels_arg,
        default=_D.lpa_sigma,
        help="Neighborhood size (voxels) for the lpa/lpc metrics. Or a length such as 3mm.",
    )
    met.add_argument(
        "-lpa_kernel",
        "-lpa-kernel",
        choices=("gauss", "box"),
        default="gauss",
        help="Neighborhood kernel for lpa/lpc.",
    )

    # Axis constraints (match qwarp/formwarp)
    ax = p.add_argument_group("axis constraints")
    ax.add_argument("-noXdis", "-noxdis", action="store_true", help="No x-displacement.")
    ax.add_argument("-noYdis", "-noydis", action="store_true", help="No y-displacement.")
    ax.add_argument("-noZdis", "-nozdis", action="store_true", help="No z-displacement.")

    # qwarp hand-off
    qw = p.add_argument_group("qwarp hand-off")
    qw.add_argument(
        "-final_qwarp",
        "-final-qwarp",
        action="store_true",
        help="After the flow levels converge, refine with the 3dQwarp engine "
        "initialized from the flow field (fine-scale pure image match).",
    )
    qw.add_argument(
        "-minpatch",
        type=voxels_arg,
        default=25,
        help="-final_qwarp: smallest qwarp patch size in voxels (3dQwarp -minpatch). Or a length such as 13mm.",
    )
    qw.add_argument(
        "-qwarp_start_patch",
        "-qwarp-start-patch",
        type=voxels_arg,
        default=0,
        help="-final_qwarp: patch width (voxels) the polish starts at, skipping every "
        "coarser level. The ladder normally opens on a whole-volume patch, which "
        "re-solves the global deformation the flow has already found -- and re-solving "
        "it worse is what ends the hand-off before a fine level ever runs. Set this "
        "near -minpatch to spend the polish only where patches beat flow. "
        "0 = the full ladder. Or a length such as 25mm.",
    )
    qw.add_argument(
        "-qwarp_cost",
        "-qwarp-cost",
        type=str,
        default="pearclp",
        help="-final_qwarp: qwarp cost function (e.g. pearclp, pcl, lpa, lpc).",
    )
    qw.add_argument(
        "-qwarp_penfac",
        "-qwarp-penfac",
        type=float,
        default=0.033,
        help="-final_qwarp: qwarp deformation penalty factor (3dQwarp -penfac).",
    )
    qw.add_argument(
        "-qwarp_keep_worse",
        "-qwarp-keep-worse",
        action="store_true",
        help="-final_qwarp: run every qwarp level even if one makes the global cost "
        "worse (AFNI's behaviour). By default the polish stops at the last level that "
        "improved, so the hand-off can only help.",
    )

    # Weight / mask
    p.add_argument("-weight", help="Weight image emphasizing the metric (overrides automask).")
    add_coverage_args(
        p,
        automask_help="Restrict the metric and the flow force to the automask of BOTH "
        "images (unioned; see -automask_intersect). Independent of the data-coverage "
        "restriction below.",
    )

    # Output interpolation
    p.add_argument(
        "-final_interp",
        "-final-interp",
        choices=WARP_INTERP_MODES,
        default="wsinc5",
        help="Interpolation for the final warped image. " + KERNEL_HELP,
    )

    add_warp_movie_args(p)

    add_recipe_arg(p, "optiwarp")
    add_deterministic_arg(p)
    add_device_arg(
        p,
        extra="On Apple Silicon, MPS is useful for LK/HS on full-size volumes; CPU is often as fast for demons.",
    )
    add_verbose_arg(p)
    args = p.parse_args(argv, namespace or argparse.Namespace())
    # After parsing, so that "did the user type this flag" is answerable from argv
    # rather than guessed by comparing values against defaults.
    # Which force model the recipe meant, unless the caller named one. The three
    # engines are separate backends with separate presets, so a recipe that is
    # silent about -force would otherwise land on whichever one was hardcoded
    # here -- and that was demons, from a search hs has since beaten.
    from fastfuncstuff.processing.tunespec import preferred_backend

    typed_force = any(t.lstrip("-").replace("-", "_") == "force" for t in (argv or sys.argv[1:]))
    backend = (
        f"optiwarp_{args.force}"
        if typed_force or not args.recipe
        else preferred_backend(args.recipe, "optiwarp", _PRESET_BACKEND)
    )
    apply_recipe_preset(
        args,
        backend,
        argv,
        verb=getattr(args, "verb", 1),
        image=getattr(args, "base", None),
    )
    return args


def _build_config(
    args: argparse.Namespace, voxdims: Sequence[float] | None = None
) -> OptiwarpConfig:
    """``voxdims`` (dx, dy, dz) in mm converts the lengths typed in mm; None = 1 mm."""

    def vox(v):
        return to_voxels(v, voxdims)

    warp_flags = 0
    if args.noXdis:
        warp_flags |= NO_X_DISP
    if args.noYdis:
        warp_flags |= NO_Y_DISP
    if args.noZdis:
        warp_flags |= NO_Z_DISP

    qcfg = None
    if args.final_qwarp:
        qcfg = QwarpConfig(
            minpatch=to_patch(args.minpatch, voxdims),
            start_patch=to_patch(args.qwarp_start_patch, voxdims),
            cost_method=args.qwarp_cost,
            penalty_factor=args.qwarp_penfac,
            warp_flags=warp_flags,
            final_interp=args.final_interp,
            reject_worse_levels=not args.qwarp_keep_worse,
            verb=args.verb,
        )

    return OptiwarpConfig(
        force=args.force,
        symmetric_force=not args.asymmetric_force,
        match=args.match,
        match_sigma=vox(args.match_sigma),
        demons_noise=args.demons_noise,
        lk_radius=to_radius(args.lk_radius, voxdims),
        lk_reg=args.lk_reg,
        gradient_weight=args.gradient_weight,
        hs_alpha=args.hs_alpha,
        hs_iters=args.hs_iters,
        step_mode=args.step_mode,
        max_step=vox(args.max_step),
        jac_floor=args.jac_floor,
        update_sigma=vox(args.update_sigma),
        total_sigma=vox(args.total_sigma),
        shrink_factors=parse_shrink(args.shrink, voxdims),
        smoothing_sigmas=parse_schedule(args.smooth, voxdims),
        iterations=_int_list(args.iters),
        metric=args.metric,
        cc_radius=to_radius(args.cc_radius, voxdims),
        lpa_sigma=vox(args.lpa_sigma),
        lpa_kernel=args.lpa_kernel,
        convergence_window=args.conv_window,
        convergence_threshold=args.conv_thresh,
        invert_iters=args.invert_iters,
        void_guard=args.void_guard,
        warp_flags=warp_flags,
        final_qwarp=args.final_qwarp,
        qwarp_config=qcfg,
        final_interp=args.final_interp,
        verb=args.verb,
    )


def _select_device(args: argparse.Namespace) -> torch.device:
    """Device for a run or a whole batch (prefer CUDA > CPU, honour explicit MPS)."""
    device = setup_device(args.device, tf32=REGISTRATION_TF32)
    if device.type == "cpu" and args.device is None and args.verb >= 1:
        print("WARNING: no GPU available, running on CPU")
    return device


def _warp_stem(args: argparse.Namespace, pfx) -> str:
    """Stem the warp outputs hang off: ``-warp_prefix`` when given, else ``-prefix``."""
    wp = getattr(args, "warp_prefix", None)
    return parse_prefix(wp).stem if wp else pfx.stem


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    """Concrete output paths a solo run of ``args`` would write, for -batch_skip.

    Mirrors what ``_dispatch_run`` actually saves, warp files included, or a
    re-run would skip a job whose warp was never written. A timeseries run with
    ``-warp_format folder`` writes directories under these stems rather than
    files, so such a job is simply never skipped -- safe."""
    pfx = parse_prefix(args.prefix)
    prefix, ext = _warp_stem(args, pfx), pfx.nifti_ext
    outs: list[str] = [pfx.as_file()]
    if args.save_warp or args.allineate:
        outs.append(f"{prefix}_WARP{ext}")
    if args.allineate:
        outs += preallineate_outputs(pfx.stem, ext, prefix)
    if args.save_inverse:
        outs.append(f"{prefix}_WARPINV{ext}")
    if args.save_jacobian:
        outs.append(f"{prefix}_JAC{ext}")
    movie = resolve_movie_path(args)
    if movie is not None:
        outs.append(movie)
    return outs


def _validate_batch_run(run_args: argparse.Namespace) -> None:
    """Per-run validation for a batch job: needs -base/-source/-prefix."""
    missing = [f for f in ("base", "source", "prefix") if getattr(run_args, f, None) is None]
    if missing:
        raise ValueError("run is missing " + ", ".join("-" + m for m in missing))


def _batch_dispatch(run_args: argparse.Namespace, device: torch.device) -> None:
    """Batch adapter: turn a nonzero return (a grid mismatch, say) into an
    exception so the shared runner records the job as failed."""
    rc = _dispatch_run(run_args, device)
    if rc != 0:
        raise ValueError(f"run failed (exit {rc})")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "deterministic", False):
        enable_determinism(getattr(args, "verb", 1))

    if args.batch is not None or args.batch_run:
        # One process, many registrations: the fixed costs (CUDA context,
        # torch.compile warmup on the resampler) are paid once, not per pair.
        run_batch_jobs(
            tool="ffs_optiwarp",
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

    missing = [f for f in ("base", "source", "prefix") if getattr(args, f, None) is None]
    if missing:
        print(
            "ERROR: " + ", ".join("-" + m for m in missing) + " required "
            "(or use -batch FILE / -batch_run ARGS)."
        )
        return 1

    return _dispatch_run(args, _select_device(args))


def _dispatch_run(args: argparse.Namespace, device: torch.device) -> int:
    """Register one self-contained base/source pair (the entire per-pair body).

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
            warp_path=f"{ws}_WARP{pfx.nifti_ext}",
            final_interp=args.final_interp,
        )
    if args.verb >= 1:
        print(
            f"ffs_optiwarp\n  device: {device}\n"
            f"  final data resampling kernel: {args.final_interp}\n"
        )

    t0 = time.time()
    with spinner(f"Loading {Path(args.base).name}"):
        base, base_info = load_image(args.base, device=torch.device("cpu"))
    with spinner(f"Loading {Path(args.source).name}"):
        source, source_info = load_image(args.source, device=torch.device("cpu"))

    base = sanitize_volume(base, "-base", args.verb)
    source = sanitize_volume(source, "-source", args.verb)

    if base.ndim == 4:
        if args.verb >= 1:
            print("WARNING: 4D -base; using vol[0] as the fixed target")
        base = base[0]

    timeseries = source.ndim == 4
    src_shape = tuple(source.shape[1:]) if timeseries else tuple(source.shape)

    # -matrix: solve in the source's own frame instead of expecting a pre-aligned
    # source. Everything after this point is identical to the pre-aligned path --
    # the only difference is which grid "the grid" means, hence which header the
    # outputs carry.
    out_info = base_info
    if args.matrix is not None:
        with spinner(f"Resampling base onto the {Path(args.source).name} grid"):
            base, out_info = base_into_source_frame(
                base, base_info, src_shape, source_info, args.matrix, device
            )
        if args.verb >= 1:
            print(f"Base resampled into source space: grid {src_shape[::-1]}")

    if src_shape != tuple(base.shape):
        print(
            f"ERROR: base {tuple(base.shape)} and source {src_shape} must be on the "
            "same grid (resample first with ffs_allineate, or pass that alignment "
            "as -matrix)."
        )
        return 1

    nz, ny, nx = base.shape
    if args.verb >= 1:
        print(f"Base/source: {nx}x{ny}x{nz}, loaded in {time.time() - t0:.1f}s")

    weight = None
    if args.weight is not None:
        with spinner(f"Loading {Path(args.weight).name}"):
            weight, _ = load_image(args.weight, device=torch.device("cpu"))
        weight = weight.float().to(device)

    voxdims = voxdims_from_affine(out_info["affine"])
    weight, mask, base_cover, src_cover = warp_support(args, base, source, weight, device, voxdims)

    config = _build_config(args, voxdims)
    pfx = parse_prefix(args.prefix)
    warp_stem, nii_ext = _warp_stem(args, pfx), pfx.nifti_ext

    if timeseries:
        if args.movie is not None and args.verb >= 1:
            print("WARNING: -movie records a single 3D registration; ignored for a 4D -source")
        return _run_timeseries(
            args,
            base,
            source,
            weight,
            mask,
            base_cover,
            config,
            out_info,
            pfx.stem,
            warp_stem,
            nii_ext,
            device,
            t0,
        )

    recorder = build_warp_movie_recorder(
        args, base, source, out_info["affine"], device, "optiwarp", mask=mask
    )
    res = optiwarp(
        base,
        source,
        weight=weight,
        mask=mask,
        fixed_cover=base_cover,
        moving_cover=src_cover,
        config=config,
        device=device,
        recorder=recorder,
    )

    warped_path = pfx.as_file()
    with spinner(f"Writing {Path(warped_path).name}"):
        save_image(res.warped, warped_path, header_info=out_info)
    if args.verb >= 1:
        print(f"Saved warped image: {warped_path}")

    def _save_warp(triple, path: str, label: str) -> None:
        with spinner(f"Writing {Path(path).name}"):
            save_warp_field(
                triple[0].cpu(),
                triple[1].cpu(),
                triple[2].cpu(),
                path,
                header_info=out_info,
                units="mm",
            )
        if args.verb >= 1:
            print(f"Saved {label}: {path}")

    if args.save_warp:
        _save_warp(res.fwd, f"{warp_stem}_WARP{nii_ext}", "moving->fixed warp")
    if args.save_inverse:
        _save_warp(res.inv, f"{warp_stem}_WARPINV{nii_ext}", "fixed->moving inverse warp")
    if args.save_jacobian:
        jac_path = f"{warp_stem}_JAC{nii_ext}"
        with spinner(f"Writing {Path(jac_path).name}"):
            save_image(res.jacobian.cpu(), jac_path, header_info=out_info)
        if args.verb >= 1:
            print(f"Saved Jacobian map: {jac_path}")

    render_warp_movie(recorder, args, args.verb)

    if args.verb >= 1:
        print(f"Done in {time.time() - t0:.1f}s")
    return 0


def _run_timeseries(
    args,
    base,
    source,
    weight,
    mask,
    base_cover,
    config,
    out_info,
    prefix,
    warp_stem,
    nii_ext,
    device,
    t0,
) -> int:
    """Register every volume of a 4D source to the 3D base (per-volume optical flow).

    Writes the 4D warped series and, with -save_warp/-save_inverse, a per-volume warp
    series in the chosen -warp_format (one 5D file or a folder of 4D frames).
    """
    from tqdm import tqdm

    n_t = source.shape[0]
    if args.verb >= 1:
        print(f"Timeseries mode: {n_t} volumes -> base (per-volume optical flow)")

    per_vol_cfg = replace(config, verb=0) if config.verb else config
    warped_frames: list[torch.Tensor] = []
    fwd_frames: list[tuple] = []
    inv_frames: list[tuple] = []
    min_jac = float("inf")
    for t in tqdm(range(n_t), desc="optiwarp", disable=args.verb < 1, leave=True):
        cover_t = frame_coverage(source[t], args, device)
        res = optiwarp(
            base,
            source[t],
            weight=weight,
            mask=mask,
            fixed_cover=base_cover,
            moving_cover=cover_t,
            config=per_vol_cfg,
            device=device,
        )
        warped_frames.append(res.warped.cpu())
        min_jac = min(min_jac, res.min_jacobian)
        if args.save_warp:
            fwd_frames.append(tuple(c.cpu() for c in res.fwd))
        if args.save_inverse:
            inv_frames.append(tuple(c.cpu() for c in res.inv))

    if args.verb >= 1:
        print(f"Worst per-volume min Jacobian: {min_jac:.4f}")

    warped_path = f"{prefix}{nii_ext}"
    with spinner(f"Writing {Path(warped_path).name}"):
        save_image(torch.stack(warped_frames), warped_path, header_info=out_info)
    if args.verb >= 1:
        print(f"Saved warped series: {warped_path} ({n_t} volumes)")

    def _save_series(frames, tag: str, label: str) -> None:
        as_5d = args.warp_format == "5d"
        xs = torch.stack([f[0] for f in frames])
        ys = torch.stack([f[1] for f in frames])
        zs = torch.stack([f[2] for f in frames])
        dest = f"{warp_stem}_{tag}{nii_ext}" if as_5d else f"{warp_stem}_{tag}"
        with spinner(f"Writing {Path(dest).name}"):
            out = save_warp_series(xs, ys, zs, dest, as_5d=as_5d, header_info=out_info, units="mm")
        if args.verb >= 1:
            fmt = "5D" if as_5d else "folder"
            print(f"Saved {label} ({fmt}): {out}")

    if args.save_warp:
        _save_series(fwd_frames, "WARP", "moving->fixed warp series")
    if args.save_inverse:
        _save_series(inv_frames, "WARPINV", "fixed->moving inverse warp series")

    if args.verb >= 1:
        print(f"Done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
