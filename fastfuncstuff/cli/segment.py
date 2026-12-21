"""``ffs_segment`` — GPU Unified Segmentation (SPM ``spm_preproc8`` / New Segment).

One EM fit that **jointly** estimates, from a single structural (or EPI) volume:
  * a **bias field** (smooth multiplicative intensity inhomogeneity / INU),
  * **tissue classes** (a Gaussian mixture: GM, WM, CSF, … as many as the TPM has),
  * a **deformation** aligning a tissue-probability template (TPM) to the subject.

Because the three are estimated together, each helps the others: the bias field
lets the mixture see true tissue intensities, the warped TPM tells the mixture where
each tissue is likely to be, and the tissue labels drive the warp. This is the
principled, bias-aware successor to the ``ffs_bbr -target tissue`` synthesis cost.

Method + validation: ``../fmri_wiki/concepts/Unified Segmentation.md``. Library:
``processing/segment.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, suggest

# What -pe_axis accepts: a voxel axis or an anatomical direction code. Offered
# rather than enforced, since resolve_pe_axis is case- and sign-tolerant.
PE_AXIS_WORDS = ("x", "y", "z", "i", "j", "k", "AP", "PA", "LR", "RL", "IS", "SI")
from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.cli_utils import add_device_arg, setup_device, spinner
from fastfuncstuff.io.dsetinfo import obliquity_deg, read_info
from fastfuncstuff.processing.affine import load_matrix_chain, save_matrix_1D
from fastfuncstuff.processing.io import load_image, save_image, save_warp_field
from fastfuncstuff.processing.locomoco import normalize_axis_argv, resolve_pe_axis
from fastfuncstuff.processing.rbr import invert_displacement_field
from fastfuncstuff.processing.segment import (
    autobox_bounds,
    cast_template_to_input,
    crop_affine,
    embed_in_full,
    fit_segment,
    full_resolution_warp,
    input_in_template,
    load_tpm,
    plot_intensity_fit,
    segment_apply,
    undistort_input,
)
from fastfuncstuff.processing.segment_affine import AFFINE_REG_TYPES, affine_to_tpm

_IMG_EXTS = (".nii.gz", ".nii.zst", ".nii", ".HEAD", ".BRIK.gz", ".BRIK")


_step = spinner  # stage announcements are just the shared spinner


def _dither_step(header_info, mode: str) -> float:
    """Quantisation step to dither an integer-stored image by (SPM's ``scrand``).

    ``spm_preproc8.m:212-217`` takes ``V.pinfo(1)`` — the NIfTI scaling slope — for
    integer datatypes and 0 otherwise, then adds uniform noise of one step to the sampled
    intensities. An int16 image has its intensities on a lattice of that slope, and a
    Gaussian will happily collapse onto one of those spikes, leaving the bias field an
    aliasing pattern to chase. ``mode`` is ``auto`` (SPM's rule), ``off``, or a literal step.
    """
    if mode == "off":
        return 0.0
    if mode != "auto":
        return float(mode)
    try:
        hdr = header_info["header"]
        if np.issubdtype(np.dtype(hdr.get_data_dtype()), np.integer):
            slope, _ = hdr.get_slope_inter()
            return float(slope) if slope else 1.0
    except Exception:  # odd/absent header — dithering is a refinement, not a requirement
        return 0.0
    return 0.0


def _strip_ext(prefix: str) -> str:
    """Drop a trailing image extension from a prefix so ``t1_seg.nii.gz`` →
    ``t1_seg`` and outputs are named ``t1_seg_c1.nii.gz`` (not
    ``t1_seg.nii.gz_c1``)."""
    for ext in _IMG_EXTS:
        if prefix.endswith(ext):
            return prefix[: -len(ext)]
    return prefix


def _output_ext(prefix: str) -> str:
    """The NIfTI extension to honor on outputs, taken from ``-prefix`` (so
    ``-prefix seg.nii.zst`` writes ``seg_c1.nii.zst``). Non-NIfTI or bare
    prefixes default to ``.nii.gz``."""
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if prefix.endswith(ext):
            return ext
    return ".nii.gz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(
        prog="ffs_segment",
        description=(
            "Unified Segmentation: joint bias-field correction + tissue classification\n"
            "+ TPM-driven spatial normalisation, in one GPU EM fit. Reproduces SPM's\n"
            "New Segment (spm_preproc8) — GM/WM tissue maps validated to Dice >0.92 —\n"
            "in seconds rather than minutes."
        ),
        formatter_class=FfsHelpFormatter,
        epilog=(
            "WHAT THE KNOBS DO (all have sensible SPM defaults; touch these only to\n"
            "steer a specific behaviour):\n"
            "\n"
            "  -ngaus g1 g2 ...   How many Gaussians model each tissue's intensity\n"
            "                     histogram. One per class is enough for a clean\n"
            "                     unimodal tissue (GM, WM); give more where a class\n"
            "                     spans several intensities (bone+marrow, air+scanner\n"
            "                     background). Length MUST equal the number of TPM\n"
            "                     classes. Default matches SPM: 1 1 2 3 4 2 for the\n"
            "                     6-class MNI TPM (GM WM CSF bone soft air).\n"
            "\n"
            "  -biasfwhm MM       Spatial scale (FWHM, mm) of the bias field. LARGER =\n"
            "                     smoother, gentler shading correction (safe, the\n"
            "                     default 60 mm); SMALLER = the field can follow finer\n"
            "                     intensity variation but risks eating real anatomy.\n"
            "                     Drop toward 30-40 for strong surface-coil shading.\n"
            "  -biasreg R         How hard to penalise a wiggly bias field. HIGHER =\n"
            "                     stiffer/flatter field (default 1e-4). Raise it if the\n"
            "                     bias correction looks like it's chasing tissue.\n"
            "\n"
            "  -reg A M B L1 L2   Deformation stiffness = SPM's (absolute, membrane,\n"
            "                     bending, linear-elastic-1, linear-elastic-2) penalties.\n"
            "                     Membrane resists stretch, bending resists folding, the\n"
            "                     linear-elastic pair penalises compression + shear; HIGHER\n"
            "                     = stiffer warp. Default 0 0 0.1 0.01 0.04 (SPM). Pass 3\n"
            "                     values for bending-only. Auto-scaled by the -fwhm fudge\n"
            "                     factor so stiffness tracks -samp as in SPM.\n"
            "\n"
            "  -samp MM           Voxel sampling step (mm) for the fit. This is a\n"
            "                     SPEED/accuracy dial, not a quality knob: 3 mm (default)\n"
            "                     matches SPM and is plenty; 2 mm is slower and slightly\n"
            "                     finer. Outputs are always written at full resolution.\n"
            "  -niter N           Max outer EM iterations (default 30, as SPM); it\n"
            "                     early-stops on convergence, so this is just a ceiling.\n"
            "                     Each outer iteration runs up to -inner rounds of\n"
            "                     [GMM, bias] before the deformation step, and -min_iter\n"
            "                     (10) iterations must pass before it may stop at all —\n"
            "                     the warp's heavy-to-light schedule needs them.\n"
            "  -no_warp           Skip the deformation entirely (bias + tissue only).\n"
            "                     Use when the subject is already in template space or\n"
            "                     you only want bias correction + a quick classification.\n"
            "  -mrf M             Markov-random-field cleanup strength on the final\n"
            "                     tissue maps. Pulls each voxel toward the class its\n"
            "                     neighbours agree on — removes speckle and fills small\n"
            "                     holes. Default 1 (SPM); 0 turns it off (rawer, noisier\n"
            "                     posteriors); raise for smoother, more contiguous labels.\n"
            "                     On very high-res data (<=0.8 mm) try 0.5 to avoid\n"
            "                     eroding thin cortex.\n"
            "  -cleanup L         Morphological brain extraction of GM/WM/CSF: grows a\n"
            "                     brain mask from WM and strips dura/skull/eyeball voxels\n"
            "                     misclassified as brain tissue (so c1/c2/c3 are usable\n"
            "                     as masks). 0=off, 1=default, 2=stricter. Needs a TPM\n"
            "                     with >3 classes (GM WM CSF + others).\n"
            "\n"
            "AFFINE INIT (aligns the input into the TEMPLATE's space):\n"
            "  -1Dmatrix M ...    The .aff12.1D that aligns your INPUT to the TEMPLATE —\n"
            "                     i.e. exactly what ffs_allineate/3dAllineate writes with\n"
            "                     -base <template> -source <input>. (In AFNI's base->source\n"
            "                     convention that matrix maps template->input; you do NOT\n"
            "                     invert it — pass it as-is.) Stack several base-side->\n"
            "                     source-side (AFNI -nwarp order). WITHOUT it the input is\n"
            "                     assumed already in template space (identity) — fine for\n"
            "                     AC-PC'd anatomicals, risky otherwise.\n"
            "  -matrix_base D     The dataset that matrix's -base WAS, if it is not the\n"
            "                     -tpm grid (e.g. an autobox crop of the anat the TPM sits\n"
            "                     on). An .aff12.1D lives in its base's CARDINAL mm frame,\n"
            "                     and that frame keeps the grid's own origin — so on an\n"
            "                     OBLIQUE base, a crop is a different frame and the matrix\n"
            "                     silently lands the data mm away. Required when the TPM\n"
            "                     grid is oblique.\n"
            "\n"
            "EPI / PE-MODE (distortion correction, the novel use):\n"
            "  Segment the EPI itself with -pe_axis set to the phase-encode axis. The\n"
            "  deformation is then constrained to that ONE axis, so it IS the EPI's PE\n"
            "  distortion field (composable, like ffs_rbr/ffs_medic). Feed the subject's\n"
            "  own native tissue maps as a 4-D -tpm (stack c1..cN) and the anat->epi\n"
            "  affine as -1Dmatrix, and one fit gives: EPI bias correction + EPI-space\n"
            "  tissue maps + the PE warp. See the PE example below.\n"
            "\n"
            "OUTPUTS (prefix_*); note which SPACE each lives in:\n"
            "  INPUT space (the -input grid): c1..cN (tissue posteriors); biascorrected;\n"
            "    biasfield; undistorted (deformation removed, PE-mode = the corrected EPI\n"
            "    in its own grid — analysis-ready).\n"
            "  TEMPLATE space (the -tpm grid; = the ANAT in EPI mode, so these overlay the\n"
            "    anat): in_template_initial (affine only) and in_template (affine + warp) —\n"
            "    the input cast into template space, a before/after pair like ffs_rbr's\n"
            "    initial_epi_in_anat / epi_in_anat.\n"
            "  invwarp: THE CORRECTION — the warp to give ffs_nwarp. A SOURCE-SIDE\n"
            "    (EPI-space) pull warp like MEDIC/RBR: it undistorts the EPI in its own\n"
            "    space (ffs_nwarp -nwarp invwarp reproduces _undistorted), THEN the\n"
            "    affine(s) normalise. In a chain it goes with the other EPI-space\n"
            "    corrections (fieldmap, moco), to the RIGHT of the epi->anat affines\n"
            "    (applied before them), NOT as the final warp:\n"
            "      ffs_nwarp -source raw_ts -master anat -prefix ts_in_anat \\\n"
            "        -nwarp 'ref2anat.aff12.1D epi2ref.aff12.1D epi_seg_invwarp.nii.gz \\\n"
            "                fieldmap_warp.nii moco.aff12.1D'\n"
            "    (segment the fieldmap-corrected epi_mean so the PE warp is a residual and\n"
            "    doesn't double-correct with the fieldmap). This is what ffs_autoproc\n"
            "    chains. Written by default; skip with -no_invwarp.\n"
            "  warp: the fitted deformation itself, which places the TEMPLATE on the\n"
            "    input (prior(p) = TPM(affine(p + warp(p)))) — so it is minus the\n"
            "    correction. Given to ffs_nwarp as a pull warp it applies the distortion\n"
            "    a second time. Use it to pull undistorted/template-space data into the\n"
            "    input's own (distorted/EPI) frame. Skipped with -no_warp.\n"
            "\n"
            "Anatomical -> MNI:\n"
            "  ffs_allineate -base MNI_T1.nii -source T1.nii -1Dmatrix_save t1_to_mni.aff12.1D\n"
            "  ffs_segment -input T1.nii -tpm TPM.nii -1Dmatrix t1_to_mni.aff12.1D -prefix t1_seg\n"
            "\n"
            "EPI distortion correction (PE = y/AP), native TPMs as template:\n"
            "  ffs_segment -input epi_mean.nii -tpm subj_native_c1to6.nii \\\n"
            "              -1Dmatrix anat2epi.aff12.1D -pe_axis y -prefix epi_seg\n"
        ),
    )
    req = p.add_argument_group("required inputs")
    req.add_argument(
        "-input",
        required=True,
        nargs="+",
        help="Structural (or EPI) volume(s) to segment. Give ONE image, or SEVERAL "
        "co-registered channels (e.g. T1 T2 PD) for multi-spectral segmentation — they "
        "must already be on the same grid. Each channel gets its own bias field; the "
        "tissue mixture is joint across channels (as SPM's New Segment).",
    )
    req.add_argument(
        "-tpm",
        help="4-D tissue-probability template (e.g. SPM's tpm/TPM.nii). The number of "
        "classes is read from its 4th dimension — any count works. Default: $FFS_TPM, "
        "else the one ffs_util_config recorded.",
    )
    req.add_argument("-prefix", required=True, help="Output prefix for all written files")

    aff = p.add_argument_group("affine initialisation")
    aff.add_argument(
        "-1Dmatrix",
        dest="matrix",
        nargs="+",
        default=None,
        metavar="AFF",
        help="The .aff12.1D aligning input->template (as written by ffs_allineate "
        "-base template -source input); pass as-is, base-side->source-side. Omit to "
        "register the input to the TPM itself (-affreg).",
    )
    aff.add_argument(
        "-matrix_base",
        "-matrix-base",
        default=None,
        metavar="DSET",
        help="The dataset -1Dmatrix's leftmost matrix was fitted against (its -base), "
        "when that is NOT the -tpm grid — e.g. the anat autobox, where the TPM is on the "
        "uncropped anat. An .aff12.1D is in its base's CARDINAL mm frame, which keeps that "
        "grid's origin, so on an oblique base a crop of it is a different frame and the "
        "matrix lands the data mm away (6.6 mm on a 5-degree anat). Required when "
        "-1Dmatrix is given and the TPM grid is oblique; pass the -tpm itself if the "
        "matrix really was fitted on that grid.",
    )
    aff.add_argument(
        "-affreg",
        default="mni",
        choices=(*AFFINE_REG_TYPES, "off"),
        help="When no -1Dmatrix is given, find the input->template affine the way SPM "
        "Segment does (spm_maff8): register the image to the TPM itself by maximising the "
        "mutual information between intensity and the tissue class the TPM expects, from "
        "two starts (header origin, FoV centre). The value is the prior on zooms/shears: "
        "'mni' (default, adult brains), 'eastern' (East Asian brains), 'subj' "
        "(inter-subject), 'rigid' (almost rigid), 'none' (unregularised). 'off' skips it "
        "and assumes the input already sits in template space. The result is written as "
        "prefix_affine.aff12.1D, reusable as -1Dmatrix.",
    )
    suggest(
        aff.add_argument(
            "-pe_axis",
            default=None,
            metavar="AXIS",
            help="Phase-encode axis for EPI PE-mode: constrain the deformation to this voxel "
            "axis so the warp is the 1-D EPI distortion field (like ffs_rbr). Accepts axis "
            "letters x/y/z or i/j/k, or direction codes AP/PA/LR/RL/IS/SI. Omit for a "
            "full 3-D deformation (anatomicals).",
        ),
        PE_AXIS_WORDS,
    )
    aff.add_argument(
        "-pe_reverse",
        nargs="+",
        default=None,
        metavar="FILE",
        help="Reverse-phase-encode EPI (opposite blip, same grid) for DUAL-echo distortion "
        "correction (requires -pe_axis). It images the same anatomy with the opposite "
        "distortion, so its correcting warp is exactly the inverse of the forward's; passing "
        "it drives the single PE warp with BOTH echoes at once (like TOPUP using both blips) "
        "instead of discarding the reverse. Give one image, or several co-registered channels "
        "matching -input.",
    )
    aff.add_argument(
        "-tpm_source",
        default=None,
        help="A template-space image (3-D or 4-D; e.g. the anat or native tissue maps the "
        "TPM came from) to resample into the INPUT's space via the fitted warp+affine, "
        "written as prefix_tpm_source_in_epi, plus prefix_tpm_source_in_epi_initial "
        "(affine only, before the warp) as a before/after baseline. QC / anat-in-EPI.",
    )

    knobs = p.add_argument_group("model knobs (SPM defaults)")
    knobs.add_argument(
        "-ngaus",
        type=int,
        nargs="+",
        default=None,
        help="Gaussians per tissue class (length = #TPM classes). Default 1 1 2 3 4 2 "
        "for a 6-class TPM.",
    )
    knobs.add_argument(
        "-biasfwhm", type=float, default=60.0, help="Bias field FWHM in mm (default 60)"
    )
    knobs.add_argument(
        "-biasreg", type=float, default=1e-4, help="Bias field regularisation (default 1e-4)"
    )
    knobs.add_argument(
        "-bias_solver",
        default="gn",
        choices=("gn", "adam"),
        help="Bias-field optimiser. 'gn' (default) = SPM's analytic Gauss-Newton on the DCT "
        "coefficients (closed-form gradient/Hessian, Armijo line search): recovers the field "
        "far more accurately than the gradient-descent fallback and is faster. 'adam' = "
        "autograd gradient descent (-bias_lr), kept as a fallback / for comparison.",
    )
    knobs.add_argument(
        "-bias_iters",
        type=int,
        default=1,
        help="Gauss-Newton bias sweeps per INNER round (default 1, as SPM; -bias_solver gn "
        "only). With -inner 8 that is 8 sweeps per outer iteration. Each sweep costs a full "
        "E-step pass per line-search probe, so raising this is expensive.",
    )
    knobs.add_argument(
        "-reg",
        type=float,
        nargs="+",
        default=(0.0, 0.0, 0.1, 0.01, 0.04),
        metavar="W",
        help="Deformation regularisation, SPM's full vector: (absolute, membrane, bending, "
        "linear-elastic-1, linear-elastic-2). Default 0 0 0.1 0.01 0.04. Membrane resists "
        "stretch, bending resists folding, the two linear-elastic terms penalise volume "
        "change (compression) and shear; HIGHER = stiffer, more conservative warp. Pass 3 "
        "values for bending-only (le1=le2=0). Both this and -biasreg are scaled internally "
        "by SPM's -fwhm fudge factor so their strength tracks -samp as in SPM.",
    )
    knobs.add_argument(
        "-fwhm",
        type=float,
        default=0.0,
        help="Assumed image smoothness (FWHM, mm) — feeds SPM's fudge factor that inflates "
        "the bias and warp regularisation to account for spatially-correlated noise. 0 "
        "(default) for MRI; ~5 for PET/SPECT or pre-smoothed data.",
    )
    knobs.add_argument(
        "-samp",
        type=float,
        default=3.0,
        help="Voxel sampling step in mm for the fit (default 3, matching SPM). This is a "
        "speed/accuracy dial: smaller sees finer detail (helps a thin distortion feature) "
        "but is slower. Memory is bounded by chunking, so a fine samp no longer OOMs.",
    )
    knobs.add_argument(
        "-fit_chunk",
        type=int,
        default=None,
        metavar="N",
        help="Samples processed per chunk during the fit (bounds VRAM). Default: sized "
        "automatically from free memory. Lower it if you still hit OOM at a very fine "
        "-samp; it does not change the result, only peak memory.",
    )
    knobs.add_argument(
        "-niter", type=int, default=30, help="Max outer EM iterations (default 30, as SPM)"
    )
    knobs.add_argument(
        "-inner",
        "-n_inner",
        dest="n_inner",
        type=int,
        default=8,
        help="Rounds of [GMM x20, bias] per outer iteration before the deformation step "
        "(default 8, as SPM). Each round re-fits the mixture under the updated bias; they "
        "stop early once the log-likelihood stops improving. 1 = the old, under-converged "
        "behaviour.",
    )
    knobs.add_argument(
        "-min_iter",
        type=int,
        default=10,
        help="Floor on outer iterations before the convergence test can stop the fit "
        "(default 10, as SPM). The heavy-to-light warp schedule only relaxes the bending "
        "term to its target at iteration 10, so stopping earlier leaves the deformation "
        "clamped and effectively unfitted. Do not lower this to 'speed things up'.",
    )
    knobs.add_argument(
        "-tol",
        type=float,
        default=1e-4,
        help="Convergence tolerance (SPM's tol1, default 1e-4): stop when the log-likelihood "
        "gain drops below tol x n_samples. Larger = stop sooner/rougher.",
    )
    knobs.add_argument(
        "-tpm_bottom",
        type=float,
        default=5.0,
        help="Discard fit samples the affine places within this many mm of the BOTTOM of "
        "the TPM (default 5, as SPM) - on a whole-head T1 that is the neck and shoulders, "
        "which are outside the template and otherwise contaminate the soft-tissue/bone/air "
        "Gaussians. 0 keeps every voxel (use when the template covers the whole volume).",
    )
    knobs.add_argument(
        "-tpm_fov",
        type=float,
        default=None,
        metavar="MM",
        help="Discard voxels lying more than MM outside the TPM box on ANY axis (default: "
        "off; -tpm_bottom only guards the inferior direction, as SPM does). Because the "
        "subject->template affine is supplied, 'outside the template' is a known fact about "
        "the geometry: with this set, neck/shoulder voxels neither train the model nor come "
        "back carrying brain-tissue probability. Try 0 or a small margin like 10.",
    )
    knobs.add_argument(
        "-no_mask_outside_tpm",
        action="store_true",
        help="Do NOT apply the -tpm_bottom/-tpm_fov field-of-view rule to the OUTPUT maps. "
        "By default the same rule that excludes a voxel from the fit also stops it being "
        "classified, so tissue maps stay inside the template's coverage.",
    )
    knobs.add_argument(
        "-add_background",
        choices=("auto", "yes", "no"),
        default="auto",
        help="Append a synthesised background class holding 1 - sum(TPM) when the supplied "
        "template does not explain all the probability mass (default auto). A limited-"
        "coverage TPM (GM/WM/CSF only) needs this: without it the model must force air, "
        "skull and scalp into a tissue class. No-op for a complete template like SPM's "
        "TPM.nii, whose 6 classes already sum to 1.",
    )
    knobs.add_argument(
        "-gm_class",
        type=int,
        nargs="+",
        default=[1],
        metavar="N",
        help="Which output class(es) are GREY MATTER, 1-based (default 1). Used by the "
        "morphological cleanups so they are not hardwired to SPM's c1/c2/c3 order. Accepts "
        "several (e.g. -gm_class 1 7 for cortical + subcortical GM).",
    )
    knobs.add_argument(
        "-wm_class",
        type=int,
        nargs="+",
        default=[2],
        metavar="N",
        help="Which output class(es) are WHITE MATTER, 1-based (default 2).",
    )
    knobs.add_argument(
        "-csf_class",
        type=int,
        nargs="+",
        default=[3],
        metavar="N",
        help="Which output class(es) are CSF, 1-based (default 3). Give the OUTER/"
        "subarachnoid shell only - that is the compartment the cleanups reason about.",
    )
    knobs.add_argument(
        "-background_class",
        type=int,
        default=-1,
        metavar="N",
        help="Which class holds 'outside the template', 1-based; -1 (default) = the last "
        "class. Voxels failing the -tpm_fov/-tpm_bottom test are assigned wholly to it.",
    )
    knobs.add_argument(
        "-warp_interp",
        default="bspline3",
        choices=("bspline3", "linear"),
        help="Kernel used to expand the fitted deformation from the -samp grid to full "
        "resolution. 'bspline3' (default) is SPM's degree-3 B-spline; 'linear' is trilinear, "
        "which facets the field on the coarse lattice (at -samp 3 on 0.7mm data this is a 4x "
        "upsample, so it matters).",
    )
    knobs.add_argument(
        "-fit_prior_interp",
        default="bspline2",
        choices=("bspline2", "linear"),
        help="TPM interpolation used INSIDE the fit. 'bspline2' (default) is SPM's own "
        "degree-2 B-spline on unprefiltered data - an approximating, mildly low-pass "
        "kernel. 'linear' is trilinear: faster (one grid_sample vs 27 gathers) but a "
        "sharper prior with a piecewise-constant gradient.",
    )
    knobs.add_argument(
        "-warp_smooth",
        type=float,
        default=0.8,
        help="Deformation smoothing (grid-node sigma) applied each iteration to keep the "
        "warp smooth, not speckly (default 0.8; 0 = off). Raise for a smoother warp; "
        "LOWER to let more data-driven displacement survive (warps more, but risks speckle).",
    )
    knobs.add_argument(
        "-warp_solver",
        default="gn",
        choices=("gn", "adam"),
        help="Deformation optimiser. 'gn' (default) = SPM's Gauss-Newton (per-node GN "
        "Hessian + conjugate-gradient solve + Armijo backtracking): no learning rate, and "
        "it CONVERGES to a stable warp — the deformation stops growing once the fit settles, "
        "so more -niter is safe (matches SPM). 'adam' = autograd + Sobolev smoothing "
        "(-warp_lr/-warp_smooth/-warp_focus apply), but it accumulates displacement across "
        "iterations rather than converging, so the warp keeps growing with -niter and can "
        "drag the tissue priors out of place — use it only for short runs or special cases.",
    )
    knobs.add_argument(
        "-warp_lr",
        type=float,
        default=1.0,
        help="How AGGRESSIVELY the deformation moves overall (Adam step size, default 1.0). "
        "Raise (2-4) if the warp isn't stretching enough in general; too high oscillates. "
        "This is the main global-aggressiveness dial (vs -warp_focus, which is local).",
    )
    knobs.add_argument(
        "-warp_iters",
        type=int,
        default=None,
        help="Warp sub-iterations per EM iteration (default: 3 for -warp_solver gn, 8 for "
        "adam). GN converges in ~3 (each is a full CG solve + line search, so more is mostly "
        "wasted); for adam, more = the warp makes more progress per EM iteration.",
    )
    knobs.add_argument(
        "-dither",
        default="auto",
        metavar="auto|off|STEP",
        help="Add one quantisation step of uniform noise to integer-stored inputs (SPM's "
        "'scrand'). An int16 image has its intensities on a lattice of the NIfTI scaling "
        "slope, and a Gaussian can collapse onto one of those spikes, leaving the bias "
        "field an aliasing pattern to chase. 'auto' (default) applies SPM's rule — the "
        "slope for integer datatypes, nothing for float. 'off', or give an explicit step.",
    )
    knobs.add_argument(
        "-split_after",
        type=int,
        default=2,
        help="[GMM, bias] rounds before each tissue's single Gaussian is expanded to "
        "-ngaus (default 2; SPM splits after 1). SPM's first round fits the GMM to the "
        "UNCORRECTED image, so every covariance is still inflated by the bias field, and "
        "splitting from it lets one child expand onto the intensity tails and become an "
        "outlier-catcher instead of modelling the tissue — it costs a Gaussian and makes "
        "-ngaus behave unintuitively. Waiting one round lands on SPM's own fitted "
        "Gaussians. Use 1 for SPM's literal schedule.",
    )
    knobs.add_argument(
        "-warp_cg_iters",
        type=int,
        default=32,
        help="Preconditioned conjugate-gradient iterations per GN warp step (default 32). "
        "The DCT preconditioner inverts the stiff regularisation operator exactly, so this "
        "converges by ~8 and 32 is headroom; raise only if a very fine -samp or an unusual "
        "-reg leaves the warp under-moving. (Without the preconditioner the same solve needs "
        "hundreds of iterations and a short run yields a spiky warp — see the wiki note.)",
    )
    knobs.add_argument(
        "-blur_tpms",
        type=float,
        default=0.0,
        metavar="SIGMA",
        help="Coarse-to-fine warp: blur the tissue priors by SIGMA (TPM voxels) for a "
        "first pass, then refine with the sharp TPM. Widens the warp's capture range so "
        "it doesn't miss boundaries when the input still carries large residual "
        "distortion (an under-corrected EPI). Default 0 (off); try 2-4 to start.",
    )
    knobs.add_argument(
        "-blur_frac",
        type=float,
        default=0.4,
        help="Fraction of the iterations spent in the -blur_tpms coarse pass before "
        "switching to the sharp TPM (default 0.4). Ignored unless -blur_tpms is set.",
    )
    knobs.add_argument(
        "-warp_focus",
        type=float,
        default=0.0,
        metavar="S",
        help="Make the warp work harder on localised misfit (0..1). Each iteration the "
        "worst-fitting region — where the TPM prior disagrees most with the intensity, "
        "i.e. a stretched peninsula of leftover distortion — has its smoothing relaxed by "
        "up to S (1 = deform freely there, 0 = off/default), while the rest of the field "
        "stays stiff. Use when the warp under-corrects one spot but the whole is fine.",
    )
    knobs.add_argument(
        "-focus_quantile",
        type=float,
        default=0.9,
        help="Only nodes above this quantile of the misfit distribution get the "
        "-warp_focus relaxation (default 0.9 = the worst 10%%). Lower to widen the "
        "focused region. Ignored unless -warp_focus is set.",
    )
    knobs.add_argument(
        "-no_warp", action="store_true", help="Skip the deformation (bias + tissue only)"
    )
    knobs.add_argument(
        "-no_invwarp",
        dest="invwarp",
        action="store_false",
        help="Skip writing _invwarp, the fixed-point inverse of the fitted deformation. "
        "That inverse is the CORRECTION -- the warp an ffs_nwarp chain needs to undistort "
        "the input (_warp is the deformation that places the template on the input, and "
        "re-distorts it). No effect with -no_warp.",
    )
    knobs.add_argument(
        "-no_warp_anneal",
        dest="warp_anneal",
        action="store_false",
        help="Disable SPM's heavy-to-light warp schedule (on by default): normally the "
        "bending penalty is stiffened early and relaxed to target by iteration 10, so the "
        "warp can't over-commit before the intensity model settles. Turn off to warp "
        "aggressively from iteration 1.",
    )
    knobs.add_argument(
        "-wp_reg",
        type=float,
        default=100.0,
        help="Tissue-weight regularisation toward uniform (SPM wp_reg, default 100). The "
        "mixing weights use SPM's self-correcting observed/expected update; a LOW value "
        "lets one tissue's weight run away over many iterations and inflate past its "
        "boundary ('growing brains'). Keep it high; lower only to let weights adapt more.",
    )
    knobs.add_argument(
        "-mrf",
        type=float,
        default=1.0,
        help="MRF cleanup strength on the tissue maps (default 1; 0 off)",
    )
    knobs.add_argument(
        "-cleanup",
        type=int,
        default=1,
        choices=(0, 1, 2),
        help="Morphological GM/WM/CSF brain extraction (0 off, 1 default, 2 strict)",
    )
    knobs.add_argument(
        "-debridge",
        type=int,
        default=0,
        metavar="R",
        help="Strip thin GM 'bridges' / peripheral sheets that are really mislabelled "
        "dura, via a morphological opening (radius R voxels) of the GM map: structures "
        "thinner than ~2R vanish, thick cortex stays, and the removed probability falls "
        "back to the other classes. 0 off (default); try 1 for ~1-2 voxel dura. Unlike "
        "-cleanup this also removes bridges that TOUCH cortex. Watch tight sulci at high R.",
    )
    knobs.add_argument(
        "-dura_clean",
        type=float,
        default=0.0,
        metavar="MM",
        help="Principled dura removal from GM (c1): grow a front from WM through brain tissue, "
        "BLOCKED by CSF (the moat), out to MM mm of cortical thickness; GM the front can't "
        "reach (dura beyond a CSF moat / far from any WM) is demoted. Unlike -debridge's blind "
        "morphological opening this keeps thin true cortex (a gyral crown is tissue-connected to "
        "WM through the gyrus) and only removes GM that is genuinely detached from the WM sheet. "
        "Beyond SPM's cleanup. 0 off (default); try 6 (removes ~0.7%% of GM, all >4mm from WM).",
    )
    knobs.add_argument(
        "-dura_method",
        default="geodesic",
        choices=("geodesic", "csf_gap"),
        help="How -dura_clean finds dura. 'geodesic' (default, validated to match SPM's dura "
        "level): grow a front from WM blocked by CSF; demote GM it can't reach. 'csf_gap': the "
        "inverted view — the dura is a HOLE in the outer CSF sheet ('present..gap..present'); "
        "demote outer-shell GM whose CSF is essentially absent but flanked on both sides by CSF "
        "present at a LIGHT threshold, reassigning it to CSF. The light threshold matters: the "
        "subarachnoid sheet wrapping the dura is thin (~0.02-0.1), so a confident sheet test "
        "finds nothing to flank and the dura (itself very-low-prob CSF) survives as a hole. "
        "csf_gap is more robust when the inner subarachnoid CSF is thin (a weak barrier the "
        "geodesic front leaks through).",
    )
    knobs.add_argument(
        "-brain",
        nargs="?",
        type=float,
        const=0.95,
        default=None,
        metavar="THR",
        help="Also write a skull strip from the tissue maps: prefix_brainmask (GM+WM+CSF "
        "posterior sum > THR, default 0.95; largest cluster, holes filled), prefix_brain "
        "(bias-corrected input inside it) and prefix_brain_raw (the input as given inside "
        "it, bias field kept). Follows the tissue model, so it survives bias fields that "
        "defeat an intensity-surface strip (7T).",
    )
    knobs.add_argument(
        "-save_precleanup",
        action="store_true",
        help="Also write the tissue maps as they were BEFORE the -mrf/-debridge/-cleanup "
        "post-passes (as prefix_cN_precleanup), so you can see/undo what cleanup changed.",
    )
    knobs.add_argument(
        "-save_histogram",
        nargs="?",
        const="__auto__",
        default=None,
        metavar="PATH.png",
        help="Write an intensity-histogram diagnostic: the bias-corrected data with the "
        "fitted Gaussian-mixture overlaid, one panel per input channel, tissues coloured "
        "and labelled with their %% mass. Where the grey data rises above the black total "
        "model, the fit missed that intensity. Two rows: top scaled to the full data max, "
        "bottom scaled to the 2nd peak so the tissue structure is legible while the air "
        "spike runs off-scale. Bare flag → prefix_histogram.png; or give a path. Needs "
        "matplotlib.",
    )
    knobs.add_argument(
        "-tissue_names",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Labels for the histogram legend, one per TPM class in order (default: SPM "
        "GM WM CSF bone 'soft tissue' air). Quote names with spaces.",
    )
    knobs.add_argument(
        "-prior_interp",
        default="bspline2",
        choices=("bspline2", "linear", "cubic", "quintic", "heptic", "wsinc5"),
        help="Interpolation used to sample the low-res TPM for the full-res outputs. "
        "'bspline2' (default) is SPM's own degree-2 B-spline; 'cubic' and above are "
        "smoother Lagrange kernels; 'linear' is faster but blockier.",
    )

    other = p.add_argument_group("execution")
    other.add_argument(
        "-autobox",
        action="store_true",
        help="Automask the head, zero the background noise outside a padded mask, and crop "
        "the empty margin before fitting — a speed step. Every output is written back at the "
        "ORIGINAL dimensions and alignment (geometrically invisible). MR background noise "
        "isn't zero, so this needs the automask (a bare bounding box wouldn't trim anything); "
        "the removed noise is also no longer modelled, which SPM's segmentation handles fine. "
        "Best when the FoV has a lot of empty space / noise around the head.",
    )
    other.add_argument(
        "-autobox_pad",
        type=int,
        default=4,
        metavar="VOX",
        help="Safe margin around the head: dilate the automask by this many voxels before "
        "cropping/masking, so the crop never clips real anatomy (default 4).",
    )
    add_device_arg(
        other,
        extra="Use CPU on Mac: required float64 geometry and 3-D backward operations are unsupported on MPS.",
    )
    other.add_argument(
        "-fit_dtype",
        default="float32",
        choices=("float32", "float64"),
        help="Precision of the fit hot path (interp, bias/warp autograd, likelihood). "
        "float32 (default) is much faster, especially on consumer GPUs where float64 "
        "runs at a fraction of the rate; the covariance factorisation and moment "
        "reduction stay float64 internally regardless. Use float64 for parity checks.",
    )
    other.add_argument(
        "-quiet",
        action="store_true",
        help="Suppress the fit report, per-iteration log-likelihood, and progress bar.",
    )
    raw = sys.argv[1:] if argv is None else argv
    raw = normalize_axis_argv(raw, {"-pe_axis"})
    args = p.parse_args(raw)
    if args.tpm is None:
        from fastfuncstuff.site_config import configured

        args.tpm = configured("tpm")
        if args.tpm is None:
            p.error("no tissue template: pass -tpm FILE, or run ffs_util_config once")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # float64 geometry and a 3-D backward pass, so never Metal.
    device = setup_device(args.device, float64_only="ffs_segment")
    verbose = not args.quiet
    Path(args.prefix).parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"ffs_segment on {device}: {args.input}")

    with _step("Loading input + TPM", enabled=verbose):
        channels = []
        dither_steps: list[float] = []
        hdr = None
        for path in args.input:  # one or several co-registered channels
            ch, ch_hdr = load_image(path, device=device)
            dither_steps.append(_dither_step(ch_hdr, args.dither))
            if hdr is None:
                hdr = ch_hdr
            elif ch.shape != channels[0].shape or not np.allclose(
                ch_hdr["affine"], hdr["affine"], atol=1e-3
            ):
                raise SystemExit(
                    f"-input channels must be aligned (same grid + affine); {path} differs. "
                    "Reslice them onto a common grid first."
                )
            channels.append(ch)
        subj_affine = torch.as_tensor(hdr["affine"], dtype=torch.float64, device=device)
        log_prior, tpm_affine, bg_low, bg_high, _added_bg = load_tpm(
            args.tpm, add_background=args.add_background, device=device
        )
        reverse_channels = None
        if args.pe_reverse:  # dual-echo distortion correction (opposite blip)
            if not args.pe_axis:
                raise SystemExit("-pe_reverse requires -pe_axis (the ± warp relation is PE-only)")
            reverse_channels = [load_image(p, device=device)[0] for p in args.pe_reverse]
            if reverse_channels[0].shape != channels[0].shape:
                raise SystemExit("-pe_reverse must be on the same grid as -input")
    n_tissue = log_prior.shape[0]

    # SPM registers the raw first channel (before any autobox masking), so do it here.
    world_affine: torch.Tensor | None = None
    if not args.matrix and args.affreg != "off":
        with _step(f"Affine registration to the TPM ({args.affreg})", enabled=verbose):
            aff_np = affine_to_tpm(
                channels[0],
                np.asarray(hdr["affine"], dtype=np.float64),
                log_prior,
                np.asarray(tpm_affine.cpu(), dtype=np.float64),
                bg_low,
                bg_high,
                samp=args.samp,
                fwhm=args.fwhm,
                regtype=args.affreg,
                dither=dither_steps[0],
                verbose=verbose,
            )
        world_affine = torch.as_tensor(aff_np, dtype=torch.float64, device=device)
        # in the -1Dmatrix convention (base=template -> source=input, voxel map inverted)
        tpm_to_input = np.linalg.inv(
            np.linalg.inv(np.asarray(tpm_affine.cpu(), dtype=np.float64))
            @ aff_np
            @ np.asarray(hdr["affine"], dtype=np.float64)
        )
        save_matrix_1D(
            torch.as_tensor(tpm_to_input, dtype=torch.float32),
            f"{_strip_ext(args.prefix)}_affine.aff12.1D",
            base_affine=np.asarray(tpm_affine.cpu()),
            source_affine=np.asarray(hdr["affine"]),
            header="ffs_segment -affreg: template -> input (pass as -1Dmatrix)",
        )

    # Autobox: automask the head, zero the background noise outside a padded mask, then
    # crop the now-empty margin — a speed step. Outputs are re-embedded at the ORIGINAL
    # dims/alignment (the box is remembered). `subj_affine` is shifted to the cropped grid
    # (used by the fit + affine init); `hdr["affine"]` stays original for saving. Masking
    # (unlike the crop) does change the fit: the removed background noise is no longer
    # modelled — SPM's New Segment is designed to work on masked/skull-stripped input.
    full_shape = tuple(channels[0].shape)  # original (nz, ny, nx)
    box_slices = None
    if args.autobox:
        from fastfuncstuff.processing.mask import automask

        with _step("Autobox (automask + crop)", enabled=verbose):
            # MR background noise isn't zero, so a bare bounding box wouldn't trim anything;
            # automask finds the head, dilated by -autobox_pad for a safe margin.
            mask = automask(channels[0], dilate_extra=args.autobox_pad, device=device)
            mask_f = mask.to(channels[0].dtype)
            channels = [ch * mask_f for ch in channels]  # zero the outside-head noise
            box_slices, offset_xyz = autobox_bounds(channels, pad=0)  # dilation is the margin
            channels = [ch[box_slices].contiguous() for ch in channels]
            subj_affine = crop_affine(subj_affine, offset_xyz)
            if reverse_channels is not None:  # crop the reverse echo to the same box
                reverse_channels = [
                    (ch * mask_f)[box_slices].contiguous() for ch in reverse_channels
                ]
        if verbose:
            print(
                f"  autobox: {full_shape} -> {tuple(channels[0].shape)} (mask + pad {args.autobox_pad})"
            )
    volume = channels[0] if len(channels) == 1 else channels
    # affine of the grid the fit runs on (cropped if autoboxed) — used for the affine init
    fit_affine_np = np.asarray(subj_affine.cpu())

    def _save_input(arr: torch.Tensor, path: str, *, fill: float = 0.0) -> None:
        """Save an INPUT-space output, re-embedding it into the original dims if autoboxed."""
        if box_slices is not None:
            arr = embed_in_full(arr, full_shape, box_slices, fill=fill)
        save_image(arr, path, header_info=hdr, affine=hdr["affine"])

    if args.ngaus is not None and len(args.ngaus) != n_tissue:
        # -ngaus describes the classes the USER supplied; the auto background class is ours,
        # so fill it in rather than making them count our bookkeeping.
        if _added_bg and len(args.ngaus) == n_tissue - 1:
            args.ngaus = [*args.ngaus, 4]
            print(
                f"  -ngaus extended to {args.ngaus} — 4 Gaussians for the synthesised "
                "background class (air, skull, scalp and neck are not one population)"
            )
        else:
            raise SystemExit(
                f"-ngaus has {len(args.ngaus)} entries but the TPM has {n_tissue} classes"
                + (" (including the auto-added background class)" if _added_bg else "")
            )

    # Affine init: build the subject-voxel -> TPM-voxel map. A template->input
    # .aff12.1D chain gives template_vox -> input_vox (base=template); we want its
    # inverse. Without one, -affreg already set world_affine (or "off": identity).
    vox2vox: torch.Tensor | None = None
    if args.matrix:
        tpm_affine_np = np.asarray(tpm_affine.cpu(), dtype=np.float64)
        # The matrix was fitted against SOME base grid and SOME source grid, and both
        # ends can differ from the grids we read it against: -matrix_base names a base
        # that is not the TPM (an autobox crop of the anat), and -autobox moves the
        # source grid under us. Either is invisible in true sform space and a hard
        # offset in the cardinal mm frame the .aff12.1D lives in, so name both ends.
        matrix_base_np = tpm_affine_np
        if args.matrix_base:
            info = read_info(args.matrix_base)  # header only: all we want is its grid
            if not info.exists:
                raise SystemExit(f"-matrix_base not found: {args.matrix_base}")
            matrix_base_np = np.asarray(info.affine, dtype=np.float64)
        elif obliquity_deg(tpm_affine_np) > 0.0005:
            raise SystemExit(
                "-1Dmatrix on an oblique template needs -matrix_base: the TPM grid is "
                f"{obliquity_deg(tpm_affine_np):.3f} deg oblique, and an .aff12.1D is read in "
                "its base grid's CARDINAL mm frame, which keeps that grid's own origin. If "
                "the matrix's -base was a different grid from the -tpm (an autobox crop of "
                "the same anat, say), the two frames disagree by a pure shift and the fit "
                "starts that far off with nothing to show it. Pass -matrix_base <the "
                "dataset that matrix's -base was>, or -matrix_base <the -tpm> if it really "
                "was fitted on the TPM grid."
            )
        tpm_to_input = (
            load_matrix_chain(
                args.matrix,
                base_affine=tpm_affine_np,
                source_affine=fit_affine_np,
                fitted_base_affine=matrix_base_np,
                fitted_source_affine=np.asarray(hdr["affine"], dtype=np.float64),
            )
            .to(device=device)
            .to(torch.float64)
        )
        vox2vox = plinalg.inv(tpm_to_input)  # input(subject) vox -> tpm vox
    elif world_affine is None:
        world_affine = torch.eye(4, dtype=torch.float64, device=device)

    fit = fit_segment(
        volume,
        subj_affine,
        log_prior,
        tpm_affine,
        bg_low,
        bg_high,
        world_affine,
        vox2vox=vox2vox,
        ngaus=args.ngaus,
        biasreg=args.biasreg,
        biasfwhm=args.biasfwhm,
        reg=tuple(args.reg),
        fwhm=args.fwhm,
        samp=args.samp,
        n_iter=args.niter,
        n_inner=args.n_inner,
        min_iter=args.min_iter,
        tol=args.tol,
        tpm_bottom_mm=args.tpm_bottom,
        tpm_fov_mm=args.tpm_fov,
        fit_prior_interp=args.fit_prior_interp,
        fit_warp=not args.no_warp,
        warp_anneal=args.warp_anneal,
        pe_axis=resolve_pe_axis(args.pe_axis) if args.pe_axis else None,
        reverse_volume=(
            (reverse_channels[0] if len(reverse_channels) == 1 else reverse_channels)
            if reverse_channels
            else None
        ),
        blur_tpms=args.blur_tpms,
        blur_frac=args.blur_frac,
        warp_focus=args.warp_focus,
        focus_quantile=args.focus_quantile,
        wp_reg=args.wp_reg,
        bias_solver=args.bias_solver,
        bias_iters=args.bias_iters,
        warp_solver=args.warp_solver,
        warp_lr=args.warp_lr,
        warp_iters=args.warp_iters,
        warp_cg_iters=args.warp_cg_iters,
        split_after=args.split_after,
        dither=dither_steps,
        warp_smooth=args.warp_smooth,
        fit_chunk=args.fit_chunk,
        dtype=torch.float32 if args.fit_dtype == "float32" else torch.float64,
        device=device,
        verbose=not args.quiet,
    )

    if verbose:
        print("Applying model at full resolution + cleanup:")
    out = segment_apply(
        volume,
        log_prior,
        bg_low,
        bg_high,
        fit,
        mrf=args.mrf,
        cleanup=args.cleanup,
        debridge=args.debridge,
        dura_clean=args.dura_clean,
        dura_method=args.dura_method,
        prior_kernel=args.prior_interp,
        warp_kernel=args.warp_interp,
        mask_outside_tpm=not args.no_mask_outside_tpm,
        gm_class=tuple(i - 1 for i in args.gm_class),
        wm_class=tuple(i - 1 for i in args.wm_class),
        csf_class=tuple(i - 1 for i in args.csf_class),
        background_class=(
            args.background_class if args.background_class < 0 else args.background_class - 1
        ),
        save_precleanup=args.save_precleanup,
        device=device,
        verbose=verbose,
    )
    prefix = _strip_ext(args.prefix)
    ext = _output_ext(args.prefix)  # honor -prefix ext on all image outputs
    n_chan = len(channels)
    ref = channels[0]  # reference channel for the shared-geometry outputs
    with _step("Writing tissue maps + bias", enabled=verbose):
        for t in range(n_tissue):
            _save_input(out["posteriors"][t], f"{prefix}_c{t + 1}{ext}")
            if "posteriors_precleanup" in out:
                _save_input(out["posteriors_precleanup"][t], f"{prefix}_c{t + 1}_precleanup{ext}")
        # bias-corrected + bias field, per channel (suffix _chN only when multi-channel).
        # The autobox margin gets bias=1 (neutral / no correction), corrected=0.
        for c in range(n_chan):
            suffix = "" if n_chan == 1 else f"_ch{c + 1}"
            corr_c = out["corrected"] if n_chan == 1 else out["corrected"][c]
            bias_c = out["bias"] if n_chan == 1 else out["bias"][c]
            _save_input(corr_c, f"{prefix}_biascorrected{suffix}{ext}")
            _save_input(bias_c, f"{prefix}_biasfield{suffix}{ext}", fill=1.0)
        if args.brain is not None:
            from fastfuncstuff.processing.segment import brain_mask_from_tissues

            classes = tuple(i - 1 for i in (*args.gm_class, *args.wm_class, *args.csf_class))
            brain = brain_mask_from_tissues(out["posteriors"], classes, args.brain)
            _save_input(brain.to(torch.uint8), f"{prefix}_brainmask{ext}")
            for c in range(n_chan):
                suffix = "" if n_chan == 1 else f"_ch{c + 1}"
                corr_c = out["corrected"] if n_chan == 1 else out["corrected"][c]
                bf = brain.to(corr_c.device, corr_c.dtype)
                _save_input(corr_c * bf, f"{prefix}_brain{suffix}{ext}")
                raw = channels[c].to(bf.device, bf.dtype)
                _save_input(raw * bf, f"{prefix}_brain_raw{suffix}{ext}")

    if args.save_histogram is not None:
        hist_path = (
            f"{prefix}_histogram.png" if args.save_histogram == "__auto__" else args.save_histogram
        )
        if args.tissue_names is not None and _added_bg and len(args.tissue_names) == n_tissue - 1:
            args.tissue_names = [*args.tissue_names, "background"]  # the class we synthesised
        if args.tissue_names is not None and len(args.tissue_names) != n_tissue:
            raise SystemExit(
                f"-tissue_names has {len(args.tissue_names)} entries but the TPM has "
                f"{n_tissue} classes"
                + (" (including the auto-added background class)" if _added_bg else "")
            )
        with _step(f"Writing histogram diagnostic ({hist_path})", enabled=verbose):
            # prefer the pre-cleanup posteriors (the raw GMM fit) so morphological cleanup
            # doesn't bias the tissue masses; fall back to the final maps if not retained
            hist_post = out.get("posteriors_precleanup", out["posteriors"])
            plot_intensity_fit(
                fit,
                out["corrected"],
                hist_post,
                tissue_names=args.tissue_names,
                path=hist_path,
            )

    extra = []
    if "posteriors_precleanup" in out:
        extra.append(", _cN_precleanup")
    if args.brain is not None:
        extra.append(", _brainmask, _brain, _brain_raw")
    if args.save_histogram is not None:
        extra.append(", _histogram.png")
    norm_step = _step("Writing normalisation outputs (warp + template space)", enabled=verbose)
    norm_step.__enter__()
    # ── input resampled into TEMPLATE space (overlays the anat/template) ──
    # tpl_shape/tpl_aff = the -tpm grid; in EPI mode that IS the anat space.
    tpl_shape = tuple(log_prior.shape[1:])
    tpl_aff = np.asarray(tpm_affine.cpu())
    initial_in_tpl = input_in_template(
        ref, fit, tpl_shape, use_warp=False, kernel=args.prior_interp, device=device
    )
    save_image(initial_in_tpl, f"{prefix}_in_template_initial{ext}", affine=tpl_aff)
    extra.append(", _in_template_initial")

    if not args.no_warp:
        warp = full_resolution_warp(
            fit, tuple(ref.shape), kernel=args.warp_interp, device=device
        )  # (nz,ny,nx,3) vox disp
        wx, wy, wz = warp[..., 0], warp[..., 1], warp[..., 2]
        if box_slices is not None:  # re-embed the cropped displacement into the full grid
            wx = embed_in_full(wx, full_shape, box_slices)
            wy = embed_in_full(wy, full_shape, box_slices)
            wz = embed_in_full(wz, full_shape, box_slices)
        save_warp_field(
            wx, wy, wz,
            f"{prefix}_warp{ext}",
            header_info=hdr,
            affine=hdr["affine"],
            units="mm",
        )  # fmt: skip
        if args.invwarp:
            # Fixed-point inverse of the SAME voxel-displacement field, inverted on
            # the ref grid the forward was fit on (then embedded identically), so the
            # mm-save x/y round-trip flip lands on both fields the same way. The fit's
            # disp places the TPM on the input, so the correction is volume(p - disp):
            # this inverse, not the forward, is the pull warp that undistorts.
            fwd = torch.stack([warp[..., 0], warp[..., 1], warp[..., 2]], dim=0)  # (3,nz,ny,nx)
            inv = invert_displacement_field(fwd)
            ix, iy, iz = inv[0], inv[1], inv[2]
            if box_slices is not None:
                ix = embed_in_full(ix, full_shape, box_slices)
                iy = embed_in_full(iy, full_shape, box_slices)
                iz = embed_in_full(iz, full_shape, box_slices)
            save_warp_field(
                ix, iy, iz,
                f"{prefix}_invwarp{ext}",
                header_info=hdr,
                affine=hdr["affine"],
                units="mm",
            )  # fmt: skip
            extra.append(", _invwarp")
        # geometry-corrected input in its OWN space (PE-mode: the undistorted EPI)
        undist = undistort_input(ref, fit, device=device)
        _save_input(undist, f"{prefix}_undistorted{ext}")
        # corrected input in TEMPLATE space (affine + warp) — aligns with the anat
        corrected_in_tpl = input_in_template(
            ref, fit, tpl_shape, kernel=args.prior_interp, device=device
        )
        save_image(corrected_in_tpl, f"{prefix}_in_template{ext}", affine=tpl_aff)
        extra += [", _warp", ", _undistorted", ", _in_template"]

    if args.tpm_source is not None:
        src, src_hdr = load_image(args.tpm_source, device=device)
        src_affine = torch.as_tensor(src_hdr["affine"], dtype=torch.float64, device=device)
        shape = tuple(ref.shape)
        # affine-only "initial" cast (before the nonlinear warp) — a before/after baseline
        initial = cast_template_to_input(
            src,
            src_affine,
            tpm_affine,
            fit,
            shape,
            use_warp=False,
            kernel=args.prior_interp,
            device=device,
        )
        save_image(
            initial,
            f"{prefix}_tpm_source_in_epi_initial{ext}",
            header_info=hdr,
            affine=hdr["affine"],
        )
        extra.append(", _tpm_source_in_epi_initial")
        if not args.no_warp:
            final = cast_template_to_input(
                src, src_affine, tpm_affine, fit, shape, kernel=args.prior_interp, device=device
            )
            save_image(
                final, f"{prefix}_tpm_source_in_epi{ext}", header_info=hdr, affine=hdr["affine"]
            )
            extra.append(", _tpm_source_in_epi")

    norm_step.__exit__(None, None, None)
    if verbose:
        print(f"wrote {prefix}_c1..c{n_tissue}, _biascorrected, _biasfield" + "".join(extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
