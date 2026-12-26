"""``ffs_locomoco`` — residual non-linear motion correction via GPU optical flow.

Estimates the frame-to-frame residual displacement that rigid motion correction
leaves behind in EPI — the part that lives along the encode axes and so is not a
rigid body move — by treating the time course as a movie and registering each frame
to a reference with batched optical flow, phase correlation, cross correlation or
qwarp patches.

Up to TWO encode axes are corrected:

  * ``-pe_dir1`` the PRIMARY phase encode. In-plane distortion, NOT echo-time
    dependent (every echo shifts alike). Slicewise unless ``-is_3depi``.
  * ``-pe_dir2`` the PARTITION / 2nd phase encode of a 3-D EPI. Echo-time DEPENDENT
    (echo ``e`` shifts by ``TE_e/TE_1`` times the shared field).

Given both, they are solved simultaneously and independently — no ratio between them
is assumed, since the two artifacts plausibly have different physical sources — and
their measured relationship is written out as a diagnostic rather than presumed.

Writes the corrected series, the equivalent per-frame warp for ``ffs_nwarp``, a
signed flow map per encode axis, and (for two axes) the separability and coupling
diagnostics. Run ``ffs_locomoco -h`` for the case table and the full output guide;
see ``processing/locomoco.py`` for the method.
"""

from __future__ import annotations

import argparse
import math
import os
import shlex
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.cli.task_events import (
    psc_betas,
    save_labelled_map,
    save_task_fit,
    save_task_map,
    task_design_from_events,
)
from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_bids_events_args,
    add_device_arg,
    check_bids_event_args,
    collect_batch_jobs,
    entity_stem,
    print_cli_footer,
    print_cli_header,
    print_cli_section,
    print_cli_subsection,
    run_batch_jobs,
    setup_device,
)
from fastfuncstuff.io.headers import header_tr
from fastfuncstuff.utils import REGISTRATION_TF32


def _axis_from_token(tok: str) -> int:
    m = {"x": 0, "y": 1, "z": 2, "i": 0, "j": 1, "k": 2, "0": 0, "1": 1, "2": 2}
    key = tok.strip().lstrip("-").lower()
    if key not in m:
        raise argparse.ArgumentTypeError(f"axis must be x/y/z, i/j/k or 0/1/2, got '{tok}'")
    return m[key]


def _split_prefix(prefix: str) -> tuple[str, str]:
    """Split an output prefix into (stem, nii_ext); default .nii.gz if none given."""
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if prefix.endswith(ext):
            return prefix[: -len(ext)], ext
    return prefix, ".nii.gz"


_EPILOG = """\
WHICH CASE ARE YOU IN?  — set the encode axes; the rest has working defaults.

  what you are correcting                        flags
  ----------------------------------------------------------------------------
  2-D multi-slice, primary-PE distortion         -pe_dir1 AP
  2-D multi-slice MULTI-ECHO, primary PE         -pe_dir1 AP -me_flat_scaling
      (one shift per slice; every echo sees          -echo_times ...   (2+ -input)
       the same one, so the echoes are extra
       evidence for it -- the MEDIC-comparable
       case, from magnitude alone)
  3-D EPI, primary-PE distortion                 -pe_dir1 AP -is_3depi
  3-D multi-echo, primary-PE distortion          -pe_dir1 AP -me_3depi -me_flat_scaling
      (same shift on every echo)                     -echo_times ...
  3-D EPI, partition wiggle, single echo         -pe_dir2 IS
  3-D multi-echo, partition wiggle               -pe_dir2 IS -me_3depi -echo_times ...
      (shift scales with TE)
  3-D EPI, BOTH, single echo                     -pe_dir1 AP -pe_dir2 IS
  3-D multi-echo, BOTH                           -pe_dir1 AP -pe_dir2 IS -me_3depi
      (flat on PE, TE-scaled on partition)           -echo_times ...

  Multi-echo is triggered by passing several -input with -echo_times. 2-D multi-slice
  is the default there, exactly as on the single-echo path; -me_3depi / -is_3depi opts
  into the 3-D solve. Any echo count from 2 upward works on every path.

THE TWO ENCODE AXES

  -pe_dir1  PRIMARY phase encode (a.k.a. -pe_dir / -pe). In-plane distortion.
            NOT echo-time dependent — every echo shifts by the same amount.
            Slicewise unless -is_3depi (or -not_slicewise on 2-D data).
  -pe_dir2  PARTITION / 2nd phase encode (a.k.a. -partition_dir). 3-D EPI only,
            so it implies -is_3depi. Echo-time DEPENDENT — echo e shifts by
            TE_e/TE_1 times the shared field. Can be given ALONE (e.g. MEDIC or a
            fieldmap already fixed the primary axis), or with -pe_dir1.

  Given both, the two fields are solved SIMULTANEOUSLY and INDEPENDENTLY. No ratio
  between them is assumed, because the two artifacts plausibly arise from different
  physical sources. Whether they nonetheless move together is something this tool
  MEASURES rather than presumes — see _locomoco_coupling.txt below.

  How well the two axes can be told apart differs by case. MULTI-ECHO is the easy
  one: the axes scale differently with TE (primary PE flat, partition TE-scaled), so
  the echo axis itself separates them — which is also why -me_flat_scaling with two
  axes warns: it makes both laws identical and throws that advantage away.
  SINGLE-ECHO has only image structure to go on — the two shifts separate where the
  local neighbourhood holds edges of more than one orientation, and go ambiguous
  along a locally straight edge. _locomoco_sep maps exactly that, per voxel
  (1 = cleanly separable, 0 = ambiguous). Read the two flow maps with it open.

  `-pe_dir AP IS` (two values) is shorthand for `-pe_dir1 AP -pe_dir2 IS`, and
  like it implies 3-D: 2-D multi-slice data has one phase-encode axis, corrected
  slicewise (default) or as one 3-D field with -not_slicewise.

READING THE OUTPUTS  (3D = one value/voxel, 4D = a time series)

 the deliverable —

  _locomoco.nii.gz   (4D)  THE CORRECTED SERIES. The residual non-linear motion that
      rigid moco left behind is resampled out. This is what you want if you just want
      corrected images. With -jacobian the intensities are also signal-conserved
      (stretched regions dim, compressed brighten); without it, geometry only.
      Skip with -no_corrected.

  _locomoco_mean.nii.gz  [-save_mean]  Temporal mean of the corrected series — a
      sharp, motion-reduced registration target.

  _locomoco_max / _min.nii.gz  [-save_max / -save_min]  Coverage images: max is the
      union of every voxel ever imaged (edges the mean dims because motion took them
      out of the FoV), min is 0 wherever any single volume lost the voxel.

  _locomoco_median.nii.gz  [-save_median]  Temporal median: the mean's target, but a
      few spiking or badly corrected volumes do not move it.

 the transform —

  _warp / _warp.nii.gz     The SAME correction as a per-frame DICOM-mm displacement
      field for ffs_nwarp, instead of pre-resampled data. Use it to fold this step
      into ONE interpolation with your other transforms, e.g.
      ffs_nwarp -nwarp 'sub_warp moco.aff12.1D' = rigid-then-nonlinear in a single
      resample (less blur than applying _locomoco to already-resampled data). 5-D
      (nx,ny,nz,T,3) by default, or per-frame 4-D files with -warp_format folder.
      With two encode axes both components ride in the one 5-D file. You want EITHER
      this or _locomoco, rarely both. Skip with -no_warp.

 the diagnostics —

  _flow.nii.gz       (4D)  SIGNED residual displacement per frame, in VOXELS; sign =
      direction along the encode axis. This is literally how much motion rigid moco
      MISSED, per voxel per frame. Scrub it like a series.
      QC: it should be spatially STRUCTURED (largest at tissue/air boundaries and
      where PE distortion lives), coherent frame-to-frame, and ~0 in static tissue —
      not salt-and-pepper. Big coherent values = real residual motion caught;
      noise-like everywhere = little to correct (or SNR too low to trust). It is NOT
      the warp (voxels vs DICOM-mm) — don't feed it to ffs_nwarp. Skip with -no_flow.

  _flow_pe1 / _flow_pe2.nii.gz  (4D)  With TWO encode axes, _flow splits into one
      signed map per axis: pe1 = primary phase encode, pe2 = partition. Two signed
      maps rather than a magnitude/angle pair, because these are two distinct
      artifacts along two named axes, not two halves of one vector.

  _locomoco_sep.nii.gz  (4D)  [two axes, -backend flow]  Per-voxel SEPARABILITY of
      the two axes: 1 where their gradients are orthogonal over the pooling window
      (the split between axes is well determined), 0 on a straight edge (the split is
      arbitrary and the regulariser picked it). Low sep is not a failure — it is the
      map telling you where not to believe the per-axis split.

  _locomoco_coupling.txt / _coupling_r.nii.gz / _coupling_r.1D  [two axes]
      THE COUPLING MEASUREMENT. Correlation r between the two fields, the free
      least-squares ratio kappa (d2 ~ kappa*d1) with its R2, plus r per voxel (3D)
      and per frame (1D). High |r| with high kappa R2 = evidence the primary-PE and
      partition wiggles share one off-resonance source seen through two effective
      dwell times; low |r| = separate mechanisms. Computed only over voxels that
      moved AND were separable, so it reports a finding rather than the regulariser.

  _taskr_pe1.nii.gz / _taskrms_pe1.nii.gz / _taskr_data.nii.gz +
  _locomoco_taskcoupling.txt   [-task_qc]  IS THE FIELD READING BOLD AS MOTION?
      Every backend closes a brightness-constancy data term, so a strong block design
      hands it an intensity change on the very edges it tracks. _taskr leads with
      full_model_R -- the multiple correlation of the WHOLE design, which is the "how
      well does this fit the model" number -- then the field's SIGNED marginal
      correlation with each condition (conditions on the 4th axis); _taskrms is the
      task-explained part in VOXELS. Both are DESCRIPTIVE -- a
      few blocks is ~2 degrees of freedom, so no surrogate can make one voxel's r
      significant, and the report says so rather than pretending otherwise.

      THE VERDICT IS kappa, in the report: a brightness-constancy estimator explains
      an intensity change dI by a shift d with g*d = dI, so if it is absorbing BOLD
      then (PE gradient x beta_field) should EQUAL beta_data across voxels. kappa near
      +/-1 with a real R2 = contamination; near 0 = the field's task response is not
      the BOLD response, i.e. real task-correlated motion you must NOT remove. Unlike
      a correlation, kappa survives negative BOLD and the gradient flipping across an
      edge -- both cancel in the ratio.

      Add -detask to ACT on it: the task-locked part is removed from the field and
      every output (warp, corrected series, flow, PCs, movie) is derived from the
      cleaned field, with the removed part written as _flow_*_taskpart. Drift is fitted
      but NOT subtracted -- a drifting displacement is real motion. The diagnosis above
      always measures the ORIGINAL field, so the report and the fix read as one story.

  _flow.mp4 / .gif   THE QUICK-LOOK — contact-sheet movie of _flow, colored by a
      circular-phase wheel (hue = direction, brightness = magnitude). Fastest QC
      there is: coherent within-brain flow pulsing with the time course vs. random
      speckle. mp4 via system ffmpeg if present, else gif. Skip with -no_movie.

  _locomoco_pcs.1D   [-want_pcs N]  DENOISING REGRESSORS — top-N temporal PCs of the
      warp (unit variance; variance-explained in the header). Add them as nuisance
      columns in your GLM.

  legacy 2-D dual-PE (two in-plane axes on multi-slice data): the two components ARE
      one in-plane vector there, so they are written as _flowmag.nii.gz (voxels) +
      _flowang.nii.gz (degrees 0-360) instead of _flow_pe1/_flow_pe2.

  Note: -backend flow/phase/xcorr changes precision and speed, not WHICH files you
  get. -jacobian only changes _locomoco intensities, never the warp/flow geometry.

BACKENDS  (all estimate the SAME residual shift — pick on speed/quality; numbers are
mean |err| recovering known shifts on a 0.8 mm real brain)

  flow   pyramidal Lucas-Kanade optical flow. Most precise (~0.006 vox), slowest.
         The only backend with a 3-D two-axis joint solve and a _sep map.
         reads: -full_2d -levels -iters -window
  phase  phase-correlation searchlight — shift from the FFT phase-ramp along PE.
         Fastest, near-flow accuracy on real tissue (~0.013 vox). 2-D only.
         reads: -patch -stride -iters -max_shift
  xcorr  magnitude cross-correlation searchlight — slide along PE, peak local corr.
         Robust, single-shot (~0.028 vox). Two axes are searched separably.
         reads: -window -max_shift -xcorr_step
  qwarp  fine nonlinear patches own the whole field. Two encode axes are solved as
         ONE coupled Gauss-Newton system per patch (not two independent fits).
         reads: -qwarp_minpatch -qwarp_levels -qwarp_iters -qwarp_cost -qwarp_optimizer

which flag feeds which backend:

  flag           flow   phase  xcorr   meaning
  -ref            *      *      *       reference frame (all)
  -do_blur        *      *      *       pre-blur noisy frames (all)
  -hpf_spatial    *      *      *       estimate on spatial high-pass (all, experimental)
  -match          *      *      -       gain-invariant estimation (xcorr already is)
  -full_2d        *      -      -       2-D vs PE-only flow
  -levels         *      -      -       optical-flow pyramid levels
  -iters          *      *      -       flow: LK passes / phase: warp-refine passes
  -window         *      -      *       flow: LK window / xcorr: searchlight radius
  -max_shift      -      *      *       search bound (voxels)
  -xcorr_step     -      -      *       xcorr trial spacing (sub-voxel knob)
  -patch          -      *      -       phase FFT patch side
  -stride         -      *      -       phase patch spacing

TUNING  (turning the knobs)

  -window     up = smoother, more robust, but blurs fine local shifts; down =
              sharper, follows small structure, noisier. 2 is a good middle.
  -max_shift  set just above the biggest residual shift you expect (this data is
              sub- to a few voxels). Smaller = faster xcorr (fewer trials) + a
              tighter phase no-wrap band; too small clips real motion. With two
              axes it is also the flow solver's trust region.
  -patch      bigger = less phase leakage per pass (needs fewer -iters), coarser
              field; smaller = finer field but wants more -iters. 16 default.
  -stride     smaller = denser, smoother field, more FFTs; ~patch/2 = NORDIC-style
              overlap. 8 default.
  -iters      more = better convergence for larger motion (flow AND phase), linear
              cost; xcorr ignores it (single-shot). 8 default.
  -xcorr_step xcorr's sub-voxel knob (its answer to -iters): 0.5 default; 0.25 doubles
              the trials for a bit more precision. Peak is always 5-point-parabola fit.
  -levels     more pyramid levels handle bigger motion but risk aliasing on thin
              slices.

ACCURACY  (trade time for exactness — all backends)

  -warp_interp bicubic   faithful resampler for the estimation iterations (removes
                         bilinear damping); helped flow on local-field tests, neutral
                         for phase/xcorr. Final warp is wsinc5 via ffs_nwarp regardless.
                         lanczos is 1-D only, so it is unavailable with two axes.
  -refine N              rebuild the reference from the corrected series (sharp, motion
                         removed) and re-register N more times; converges the template
                         out of its bias (measurably tighter frame alignment). 1 default.
  -jacobian              conserve PE signal — stretched regions dim, compressed brighten
                         (J = det(I+grad disp)). Off by default; for data with real B0
                         pile-up, not a purely geometric shift.
  -workhard / -superhard presets: -workhard = 4 pyramid levels + finer search;
                         -superhard = 16 iters, 3 refines, 5 levels, finest search (~1.5-2x
                         time for ~1% tSNR, measured at 3 levels). Explicit flags win.

EXAMPLES

  # 2-D multi-slice, optical flow, PE-only, automask on
  ffs_locomoco -input moco.nii.gz -prefix sub -pe_dir1 AP

  # 3-D EPI: primary PE and partition solved together, single echo
  ffs_locomoco -i moco.nii.gz -o sub -pe_dir1 AP -pe_dir2 IS -refine 2

  # partition only — MEDIC already corrected the primary axis
  ffs_locomoco -i medic_out.nii.gz -o sub -pe_dir2 IS

  # 2-D multi-slice multi-echo: one per-slice PE field, pooled over echoes
  ffs_locomoco -i e1.nii.gz e2.nii.gz e3.nii.gz -o sub -pe_dir1 AP \\
      -echo_times 12 30 48 -me_flat_scaling -refine 2

  # multi-echo 3-D EPI, TE-scaled partition wiggle
  ffs_locomoco -i e1.nii.gz e2.nii.gz e3.nii.gz -o sub -pe_dir2 IS \\
      -me_3depi -echo_times 12 30 48

  # multi-echo, BOTH axes — the well-posed case: flat on PE, TE-scaled on partition
  ffs_locomoco -i e1.nii.gz e2.nii.gz e3.nii.gz -o sub -pe_dir1 AP -pe_dir2 IS \\
      -me_3depi -echo_times 12 30 48 -refine 2

  # phase backend, denser field + more refine passes
  ffs_locomoco -i moco.nii.gz -o sub -pe AP -backend phase -patch 12 -stride 4 -iters 6

  # xcorr, tighter search + smaller searchlight for sharp local distortion
  ffs_locomoco -i moco.nii.gz -o sub -pe AP -backend xcorr -max_shift 2 -window 1.5

  # progressive reference + blur first for noisy data
  ffs_locomoco -i moco.nii.gz -o sub -pe AP -ref first_mean -do_blur 2

  # two axes with a fine nonlinear polish (Gauss-Newton is the default optimizer)
  ffs_locomoco -i moco.nii.gz -o sub -pe_dir1 AP -pe_dir2 IS -final_qwarp

  # let qwarp own the whole two-axis field instead of the searchlight
  ffs_locomoco -i moco.nii.gz -o sub -pe_dir1 AP -pe_dir2 IS \\
      -backend qwarp -qwarp_levels 4 -qwarp_minpatch 9
"""


# Appended to every flag that accepts one value per encode axis. One sentence, written
# once: two-axis runs would otherwise need a separate -pe2_ twin of each of these flags,
# and the help would say the same thing six times.
PERAXIS = (
    "\nTakes 1 or 2 values: one applies to BOTH encode axes, two set the primary PE and "
    "the partition separately (a 3-D EPI's partition field is small, local and patchy "
    "where the primary PE field is smooth, so they want different scales). On a "
    "partition-only run (-pe_dir2 alone) a pair still means PE1 PE2, and the second "
    "value is the one used."
)


# (dest, flag spelling, cast) for every flag that takes one value per encode axis.
_AXIS_FLAGS = (
    ("levels", "-levels", int),
    ("window", "-window", float),
    ("max_shift", "-max_shift", float),
    ("xcorr_step", "-xcorr_step", float),
    ("reg_sigma", "-reg_sigma", float),
    ("qwarp_minpatch", "-qwarp_minpatch", int),
)


def _axis_txt(vals) -> str:
    """``2`` or ``2/4`` — a per-axis flag value as it should read in a settings line."""
    v = list(vals) if isinstance(vals, (list, tuple)) else [vals]
    out = "/".join(f"{x:g}" for x in v)
    return out


def _resolve_axis_flags(args, n_axes: int, partition_only: bool) -> int | None:
    """Collapse every per-axis flag to exactly one value per encode axis, in place.

    Done once, here, so that no estimator has to re-decide what a bare ``-window 2``
    means: from this point on every one of these flags is a list as long as the run's
    encode-axis list, in the same order.
    """
    for dest, flag, cast in _AXIS_FLAGS:
        raw = getattr(args, dest)
        vals = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        if not 1 <= len(vals) <= 2:
            print(f"❌ {flag} takes 1 or 2 values (PE1 [PE2]), got {len(vals)}.", file=sys.stderr)
            return 2
        if len(vals) == 1:
            vals = vals * n_axes
        elif n_axes == 1:
            # A pair always reads PE1 PE2, even when only one of them is being solved:
            # a -pe_dir2-only run IS the partition, so it takes the second value. Said
            # out loud, because silently dropping half of what the user typed is how a
            # run ends up tuned for the axis it isn't correcting.
            keep = 1 if partition_only else 0
            print(
                f"   ⚠ {flag} was given two values but this run solves one encode axis; "
                f"using the {'partition' if partition_only else 'primary PE'} value "
                f"({vals[keep]:g})."
            )
            vals = [vals[keep]]
        setattr(args, dest, [cast(v) for v in vals])
    return None


def create_parser() -> argparse.ArgumentParser:
    p = FfsArgumentParser(
        prog="ffs_locomoco",
        description="Residual non-linear (PE-axis) motion correction via GPU optical "
        "flow, phase-correlation, or cross-correlation searchlights. See the notes below "
        "for how to read each output, which -flag applies to which -backend, and how to "
        "tune each.",
        formatter_class=FfsHelpFormatter,
        epilog=_EPILOG,
    )
    io = p.add_argument_group("Input/Output")
    io.add_argument(
        "-input",
        "-i",
        nargs="+",
        help="4D motion-corrected NIfTI series [required unless -batch]. Pass ONE for normal single-echo use; pass "
        "SEVERAL (with -me_3depi and -echo_times) for multi-echo 3-D EPI — the echoes are "
        "jointly corrected by one shared partition-direction field scaled per echo.",
    )
    io.add_argument(
        "-raw_input",
        "-raw",
        default=None,
        help="Pre-moco RAW 4D series (same grid as -input). Giving this AND -moco_matrix "
        "switches on the rotation-aware estimator: residual distortion is measured in "
        "each frame's native orientation (PE genuinely axis-aligned) and reprojected to "
        "the reference frame by the head rotation, so a head tilt's off-PE-axis leakage "
        "is recovered. -input is still the moco'd series (used for the drift anchor, "
        "reusing moco's resample). Without these two flags the plain estimator runs.",
    )
    io.add_argument(
        "-moco_matrix",
        "-moco_mat",
        default=None,
        help="Per-volume moco matrices (.aff12.1D, one 12-value row per frame, DICOM — "
        "e.g. ffs_moco -1Dmatrix_save). Required with -raw_input for rotation-aware mode.",
    )
    io.add_argument(
        "-prefix",
        "-o",
        help="Output stem [required unless -batch]. A trailing .nii.gz/.nii.zst/.nii is stripped and sets the "
        "output format for the NIfTI outputs (default .nii.gz).",
    )
    io.add_argument(
        "-pe_dir",
        "-pe_dir1",
        "-pe",
        default=None,
        nargs="+",
        metavar="DIR",
        dest="pe_dir",
        help="PRIMARY phase-encode direction: AP/PA/LR/RL/IS/SI or an axis letter x/y/z. "
        "This is the in-plane distortion axis, and it is NOT echo-time dependent (every "
        "echo shifts by the same amount). Giving TWO directions here is shorthand for "
        "'-pe_dir1 A -pe_dir2 B'.",
    )
    io.add_argument(
        "-pe_dir2",
        "-partition_dir",
        "-partition",
        default=None,
        metavar="DIR",
        dest="pe_dir2",
        help="PARTITION (2nd phase-encode) direction, for 3-D EPI. Implies -is_3depi. The "
        "partition wiggle is echo-time DEPENDENT (echo e shifts by TE_e/TE_1 times the "
        "shared field) — that is what distinguishes it from -pe_dir1, and with multiple "
        "echoes it is what lets the two be told apart. Can be given alone (e.g. after "
        "MEDIC has already corrected the primary axis) or together with -pe_dir1 to solve "
        "both at once. One of -pe_dir1 / -pe_dir2 is required.",
    )
    io.add_argument(
        "-slice_axis",
        "-slice",
        default="z",
        type=_axis_from_token,
        help="Through-plane (slice-select) axis to cut the movie along (x/y/z). Must "
        "differ from the PE axis; default z suits axial EPI. Ignored for dual -pe_dir "
        "(the slice axis is fixed to the one axis not phase-encoded), and only a display "
        "hint under -is_3dacq (no slicing is done).",
    )
    io.add_argument(
        "-is_3dacq",
        "-is_3depi",
        "-3d",
        "-not_slicewise",
        action="store_true",
        dest="is_3dacq",
        help="Estimate ONE 3-D PE field (3-D pooling + through-plane regularisation) "
        "instead of slice-by-slice. Right for 3-D-acquired EPI, which has no per-slice "
        "fields. On 2-D multi-slice data (spell it -not_slicewise) it pools more data into "
        "each solve at the cost of ignoring that slices were acquired separately; slicewise "
        "stays the default there. Works for the flow and xcorr backends (phase has no 3-D "
        "path yet), plain and rotation-aware.",
    )
    me = p.add_argument_group("Multi-echo 3-D EPI (-me_3depi)")
    me.add_argument(
        "-me_3depi",
        "-me",
        action="store_true",
        help="Multi-echo 3-D EPI: pass one 4D series per echo to -input and the matching TEs "
        "to -echo_times. The partition-direction wiggle is one shared field w(r,t) whose "
        "magnitude scales per echo (echo e is warped by alpha_e·w), so all echoes are jointly "
        "estimated and land back on a common grid ('a voxel is a voxel across echoes'). Writes "
        "a per-echo warp + corrected series, and the learned alpha vs echo-time diagnostic. "
        "Implies a single 3-D solve along -pe_dir; backend flow or xcorr.",
    )
    me.add_argument(
        "-echo_times",
        "-tes",
        nargs="+",
        type=float,
        default=None,
        help="Echo times in ms, one per -input (multi-echo only). Seeds the per-echo scaling "
        "and is the reference for the linear-in-TE diagnostic.",
    )
    me.add_argument(
        "-me_shared_warp",
        action="store_true",
        help="Write ONE warp and one set of flow maps -- the shared field, echo 1's "
        "(alpha 1 on every axis) -- under the run's names ({prefix}_warp, _flow*) instead "
        "of one per echo. Every echo's field is the shared one with the partition axis "
        "scaled by its alpha (written to {prefix}_locomoco_alpha.1D), so apply echo e as "
        "ffs_nwarp 'VSCALE:1,1,alpha_e:{prefix}_warp' (k the partition axis). At 1.25 mm "
        "each per-echo warp was 3.1 GB and ~27 s to write. The corrected series stay "
        "per echo.",
    )
    me.add_argument(
        "-me_fixed_scaling",
        action="store_true",
        help="Enforce TE-linearity (alpha_e = TE_e/TE_1, not learned) while pooling ALL echoes "
        "into ONE informed search for the shared field — the best-of-both: every echo's SNR, "
        "the hard linear constraint, no cross-echo compromise. flow: image-space pooled LK; "
        "xcorr: a shared-parameter searchlight (every echo trial-shifted by alpha_e·s at once, "
        "SNR-weighted). Use when linearity is already established; omit (default) to instead LEARN "
        "alpha and data-check the scaling.",
    )
    me.add_argument(
        "-me_flat_scaling",
        "-me_flat",
        action="store_true",
        help="Like -me_fixed_scaling but FLAT: every echo shifts the SAME amount "
        "(alpha_e = 1, not TE-scaled) while still pooling all echoes' signal into one "
        "informed search. For acquisitions whose partition wiggle is TE-independent. "
        "Combine with -me_estimate_from to apply one echo's field unchanged to the rest.",
    )
    me.add_argument(
        "-me_interecho",
        "-me_ie",
        action="store_true",
        help="Inter-echo mode: align the echo STACK within each TR instead of aligning each "
        "echo across time. Registers every echo to its lower-TE neighbour (nearest contrast, a "
        "short ΔTE-sized reach — no temporal template), pools all adjacent pairs per TR under the "
        "linear-in-TE scaling, and corrects each echo onto echo 1's frame. Echo 1 (shortest TE) is "
        "the assumed-undistorted anchor. Does NOT remove echo 1's own residual wiggle — follow "
        "with a temporal pass if needed. Ignores the -me_*_scaling / -me_estimate_from flags. "
        "Registers echoes to each other WITHIN a TR, so it needs no temporal template and can run "
        "BEFORE motion correction (unlike the temporal modes, which require moco'd input).",
    )
    me.add_argument(
        "-me_interecho_refine",
        "-me_ie_refine",
        nargs="?",
        type=int,
        const=1,
        default=0,
        metavar="N",
        help="After -me_interecho, run a TEMPORAL joint pass on the inter-echo-corrected "
        "stack (N internal -refine rounds; bare flag = 1). Recovers what the inter-echo pass "
        "cannot see: its per-pair dropout masks are eroded and gated, so the brain RIM — where "
        "the late echo has dropped out but the early ones have not — gets no estimate, and a "
        "dimming rim can even read as shrinkage. The second pass has a temporal template "
        "instead of a cross-echo one, needs no dropout mask, and any leftover rim shift is now "
        "a large error in the EARLY echoes, which is what lets it pull the edges back. It also "
        "removes the leftover TE_1·g that inter-echo leaves on EVERY echo (it only ever "
        "removed the differences between echoes). ONE combined solve over the whole stack — "
        "pooled searchlight / pooled LK — per scaling law; see -me_refine_scaling. Uses "
        "the SAME backend / -window / -max_shift / -xcorr_step as the first pass, plus -ref "
        "(which the plain inter-echo mode ignores). The two fields are composed (not summed) "
        "and the output is resampled once from the raw data.",
    )
    me.add_argument(
        "-me_refine_scaling",
        choices=("affine", "step", "flat", "te", "learn"),
        default="affine",
        help="[-me_interecho_refine] Per-echo scaling model for the refine pass.\n"
        "What inter-echo leaves behind has TWO parts, and they scale with TE differently:\n"
        "  (a) TE_1·g — echo 1's OWN distortion. Inter-echo aligns the echoes to each other,"
        " never to undistorted anatomy, so this survives identically on every echo. FLAT.\n"
        "  (b) (TE_e−TE_1)·delta — the ladder error, e.g. the pass found 1.0 vox where the"
        " truth was 1.5. The shortfall grows with TE and is zero at the anchor. STEP.\n"
        "  affine  run both as two pooled solves, spanning the whole family.\n"
        "  step    the ladder law alone.\n"
        "  flat    echo 1's own distortion alone.\n"
        "  te      plain TE-proportional.\n"
        "  learn   fit alpha from the data. The only mode that is NOT a single pooled solve —"
        " rank-1 factoring needs every echo estimated separately first — and the way to"
        " data-check which law actually dominates.",
    )
    me.add_argument(
        "-me_match",
        choices=("none", "meanstd", "localnorm", "gradmag", "ngf"),
        default="localnorm",
        help="[-me_interecho -backend flow] Intensity matching applied to each ECHO PAIR before"
        " the LK solve. The cross-TE counterpart of -match (which matches frames over TIME, and"
        " is ignored on the multi-echo path).\n"
        "Optical flow assumes brightness constancy, which consecutive echoes violate by"
        " construction — T2* dims the later echo everywhere. Unmatched, that decay step is read"
        " as displacement and the field diverges.\n"
        "  none       the raw residual.\n"
        "  localnorm  local z-score both sides.\n"
        "  ngf        BETA. Signed unit-gradient component along the encode axis,\n"
        "             invariant to a local multiplicative gain (drift 0.09%% under a\n"
        "             1.25x gain, against 3.32%% for localnorm). It did NOT reduce task\n"
        "             contamination on 0.8mm data: gradient orientation is preserved\n"
        "             only where the response varies slowly against the anatomy, and at\n"
        "             submillimetre it varies on the same scale. See -match_eta_q\n"
        "             before concluding. 3-D solve only.\n"
        "  gradmag    locally-normalized gradient magnitude — edges only, the most"
        " contrast-agnostic.\n"
        "  meanstd    one global rescale.\n"
        "Neighbourhood size is -me_match_sigma. Inert for -backend xcorr (correlation is"
        " already scale-invariant).",
    )
    me.add_argument(
        "-me_match_sigma",
        type=float,
        default=2.0,
        metavar="VOX",
        help="[-me_match localnorm/gradmag] Gaussian sigma, in VOXELS, of the neighbourhood the"
        " local mean and scale are measured over.\n"
        "A CONTRAST scale, independent of the motion scale -window: matching finishes on the"
        " echo pair before the LK solve starts, which then pools gradients over -window on the"
        " matched data.\n"
        "Much tighter than -match_sigma (6) on purpose. -match cancels a smooth"
        " illumination-like drift, so it wants a wide mean; the T2* difference between two"
        " echoes tracks tissue and follows anatomy closely, so the mean has to be local enough"
        " to follow it. Widen it if the late echo has dropped out over a region larger than the"
        " window.",
    )
    me.add_argument(
        "-me_estimate_from",
        "-me_from",
        default=None,
        help="RECOMMENDED once TE-linearity is established. Estimate the shared field on ONE"
        " echo and scale to the rest by the TE ratio — no joint solve, no per-echo passes.\n"
        "  last   the largest TE, whose shifts are the easiest to detect.\n"
        "  mid    the middle echo.\n"
        "  first  the shortest TE.\n"
        "  <N>    a 1-based echo index.\n"
        "Runs the full single-echo -is_3dacq estimator on that echo (-refine / -superhard and"
        " the rest all apply); every other echo's warp is (TE_e/TE_k)·w. Much faster and often"
        " steadier than the joint solve. Omit it and use the joint path only when you also want"
        " to DATA-CHECK the scaling.",
    )
    mp = p.add_argument_group("EXPERIMENTAL: magnitude + phase partition estimate (-phase)")
    mp.add_argument(
        "-phase",
        nargs="+",
        default=None,
        metavar="PHASE",
        help="EXPERIMENTAL. One UNWRAPPED phase series per echo, same order and grid as -input,"
        " resampled with exactly the transforms the magnitude got (one resample; wrapped phase"
        " must never be interpolated). A real partition displacement moves the complex image,"
        " so it shows in the phase too; in Hz a field change is the same at every echo while"
        " the displacement grows with TE, so the phase enters FIELD-BLIND (one echo-constant"
        " term per voxel and frame is fitted out) and needs no high-pass. Solves one shared"
        " field from both channels with the TE law FIXED (alpha_e = TE_e/TE_1), noise-weighted"
        " per voxel. Needs -me_3depi, 2+ echoes, -backend flow. Also writes the corrected phase"
        " ({prefix}.echo-N.part-phase_locomoco, input units) and the per-voxel phase share of the"
        " information ({prefix}_phase_share).\n"
        "Getting the input: ffs_medic -save_unwrapped_phase -save_warp (per-echo Hz field),"
        " ffs_moco on the MAGNITUDE with -1Dmatrix_save, then ffs_nwarp each"
        " {medic}.echo-N_unwrapped_fieldmap with -nwarp 'mc.aff12.1D {medic}_warp' -- the same"
        " single resample as the magnitude.",
    )
    mp.add_argument(
        "-phase_units",
        choices=("hz", "rad"),
        default="hz",
        help="[-phase] Units of the unwrapped phase: hz (a field map, e.g. ffs_medic"
        " -save_unwrapped_phase) or rad (converted with each echo's TE). Wrapped or raw"
        " scanner phase is refused by a wrap check.",
    )
    mp.add_argument(
        "-phase_hpf",
        type=float,
        default=None,
        metavar="MM",
        help="[-phase] Gaussian sigma (mm) of a mask-aware spatial high-pass applied to the"
        " phase inside its support before the solve: removes the smooth field fluctuation,"
        " keeps tissue-scale texture. Default: 8 mm for a SINGLE echo, where it is required"
        " (no TE law, so nothing else stops a field change reading as shift; not field-blind"
        " for structured field changes, e.g. at the sinuses), off with several echoes (the"
        " per-voxel field term already handles it; set it to add both).",
    )
    mp.add_argument(
        "-phase_mag_nuisance",
        choices=("auto", "none", "s0", "s0r2"),
        default="auto",
        help="[-phase] What the MAGNITUDE may change by in place at each voxel and frame,"
        " fitted out before it contributes:\n"
        "  none  nothing (the magnitude behaves as in the plain estimator).\n"
        "  s0    an echo-constant change (inflow, coil gain).\n"
        "  s0r2  that plus a change proportional to TE (BOLD / R2*), so the task cannot"
        " masquerade as displacement. Costs magnitude most of its information (the"
        " displacement's leading footprint is also proportional to TE); the phase then"
        " carries the estimate. Needs 3+ echoes. Measured to leave slab-end wiggle that"
        " 'none' removes; for task blindness use -detask instead.\n"
        "  auto  none.",
    )
    mp.add_argument(
        "-phase_field_nuisance",
        choices=("auto", "flat", "flat_offset"),
        default="auto",
        help="[-phase] What the PHASE may change by in place at each voxel and frame:\n"
        "  flat         a field change (the same in Hz at every echo): field-blind.\n"
        "  flat_offset  that plus a change of the receiver phase at TE 0, which in Hz falls"
        " as 1/TE and would otherwise read as a TE-dependent shift. Needs 3+ echoes;"
        " noisier local flow (27-50%% in 4 of 8 pilot runs), so opt-in: worth a try when a"
        " run's receiver offset drifts a lot.\n"
        "  auto         flat.",
    )
    mp.add_argument(
        "-phase_weight",
        choices=("noise", "romeo"),
        default="noise",
        help="[-phase, EXPERIMENTAL] How much each voxel's PHASE is trusted:\n"
        "  noise  by its frame-to-frame noise alone.\n"
        "  romeo  that times ROMEO's voxel quality (neighbour phase coherence, echo"
        " agreement, magnitude), from the inputs' temporal means. It only re-balances"
        " phase against magnitude where BOTH carry information; where the magnitude has"
        " none the weight cancels in the update and the phase still sets the field. No"
        " measured benefit on the 1.25 mm test run. Needs 2+ echoes and warpkit.",
    )
    est = p.add_argument_group("Estimation — all backends")
    est.add_argument(
        "-backend",
        default="flow",
        choices=("flow", "phase", "xcorr", "qwarp"),
        help="Displacement estimator. All four measure the same PE shift.\n"
        "  flow   pyramidal Lucas-Kanade optical flow. Most precise, slowest."
        " Tuned by -levels / -iters / -window.\n"
        "  phase  phase-correlation searchlight (FFT phase ramp along PE). Fastest, and close"
        " to flow in accuracy. Its window is -patch, not -window.\n"
        "  xcorr  magnitude cross-correlation searchlight: slide along PE, take the peak local"
        " correlation. Robust and single-shot; already scale-invariant, so the"
        " intensity-matching flags are inert for it.\n"
        "  qwarp  no flow estimate at all — the joint TE-scaled qwarp owns the whole field."
        " Its per-patch ncc is invariant to an affine intensity change inside the patch, so"
        " it needs none of the -match machinery;"
        " registering the raw frames to a temporal reduction of themselves (-ref picks the"
        " reduction, -refine rebuilds it from the corrected series and re-solves). For input"
        " that is ALREADY motion corrected; for residual motion use -backend flow"
        " -final_qwarp.\n"
        "See the epilog for tuning.",
    )
    est.add_argument(
        "-ref",
        default=None,
        help="[all] What every frame is registered TO. Three families:\n"
        "  STATIC  mean | median | max | first | <frame index> — one template for the whole"
        " run. 'max' takes the temporal maximum, which fills slices that later frames rotate"
        " out of the FoV and is a high-signal target.\n"
        "  PROGRESSIVE  first_mean | first_median — frame t registers to the running"
        " mean/median of the already-corrected EARLIER frames (a bootstrapped template, frame"
        " 0 the seed). Sequential, so slower.\n"
        "  CONDITION-PAIRED  paired | paired_mean | paired_median — needs -events and a TR."
        " Frames are binned by predicted BOLD state and each registers to the template of its"
        " OWN bin, so the task response is common-mode within the pair and cancels. This is"
        " PREVENTION for the contamination -detask cures, with no HRF fit and nothing assumed"
        " about how the response enters; see -task_bin_width. 3-D solve only, and not with"
        " -backend qwarp. 'max' has no paired form — a max over one bin's frames is a noise"
        " envelope, not a template.\n"
        "Also selects the aggregation for -refine, and (when given explicitly) the qwarp"
        " template. Default: max for rotation-aware mode, median otherwise.",
    )
    est.add_argument(
        "-first_n",
        "-first-n",
        type=int,
        default=None,
        metavar="N",
        help="[all] Build the -ref aggregate (mean/median/max) from only the FIRST N "
        "frames, not the whole run. The best-of-both for a run whose later frames drift "
        "(e.g. a slow time-stretch): the SNR/FoV-fill of an aggregate without the bad late "
        "frames polluting the template. Honoured for the initial AND every refine "
        "reference. Default: all frames.",
    )
    est.add_argument(
        "-do_blur",
        type=float,
        default=0.0,
        metavar="FWHM_MM",
        help="[all] In-plane Gaussian blur (FWHM mm) applied to frames BEFORE "
        "estimation only, for robustness on noisy data; 0 = off. All three backends "
        "tested noise-robust to ~15%%, so usually leave at 0. Never blurs the output.",
    )
    est.add_argument(
        "-hpf_spatial",
        "-hpf-spatial",
        type=float,
        default=0.0,
        metavar="MM",
        help="[all, EXPERIMENTAL] Spatial high-pass (Gaussian sigma, mm) applied to the "
        "ESTIMATION frames only: subtracts a blurred copy so smooth non-motion "
        "intensity changes (drift, the respiration B0 modulation riding along with a "
        "sub-voxel PE shift) stay out of the flow, while the edges that encode the "
        "shift survive — a more purely geometric target. The correction still "
        "resamples the RAW series (true intensities preserved). Works for slicewise, "
        "3-D-acq, and -me_3depi paths. 0 = off. Not supported with rotation-aware mode. "
        "No clear advantage over the plain path observed yet — a knob to experiment with.",
    )
    est.add_argument(
        "-match",
        "-tmatch",
        choices=("none", "meanstd", "localnorm", "gradmag", "ngf"),
        default="none",
        help="[flow, phase] Intensity matching applied to the ESTIMATION frames only, before"
        " -hpf_spatial and -do_blur. The corrected output still resamples the RAW series"
        " either way.\n"
        "Reach for this when frame intensity varies OVER THE RUN: the pre-steady-state ramp"
        " (first frames brighter until T1 saturation settles), or any other non-motion"
        " fluctuation. Optical flow assumes a voxel keeps its intensity as it moves, so it"
        " reads a brightness change as displacement — on one 1.2 mm run the LK field for"
        " frame 0 came out 4.5x the steady-state median and spatially incoherent.\n"
        "  none       the raw residual.\n"
        "  localnorm  local z-score both sides. Cancels a MULTIPLICATIVE gain, which"
        " -hpf_spatial cannot (it only subtracts). The usual choice.\n"
        "  ngf        signed unit-gradient component along the encode axis. Invariant\n"
        "             to a local multiplicative gain, so a BOLD response cannot enter\n"
        "             the solve as brightness through the INTERIOR of a responding\n"
        "             region; its boundary is still an edge no intensity transform\n"
        "             removes. 3-D solve only.\n"
        "  gradmag    locally-normalized gradient magnitude — edges only, the most"
        " contrast-agnostic.\n"
        "  meanstd    one global rescale per frame. Near-useless for the ramp, whose gain"
        " varies 0.94-1.39 across tissue.\n"
        "Neighbourhood size is -match_sigma; it does not interact with -window.\n"
        "This is really a FLOW fix. LK works from the raw residual moving−fixed, so a gain"
        " enters the solve as if it were displacement and there is nothing in the cost to"
        " remove it. The correlation-based estimators are already immune, because a Pearson"
        " r is invariant to any affine intensity change within its window: -backend xcorr"
        " normalizes inside its own searchlight, and the qwarp paths (-final_qwarp,"
        " -backend qwarp) score ncc per patch on the RAW data and never see this flag."
        " -backend phase is in between — the phase-only normalization handles a global"
        " gain, but not one that varies across the volume.\n"
        "Applies to single-echo AND multi-echo runs (each echo is matched against itself,"
        " over TIME). The cross-TE counterpart is -me_match. Not supported with"
        " rotation-aware mode.",
    )
    est.add_argument(
        "-est_lev_fwhm",
        action="store_true",
        help="[diagnostic] Estimate the spatial smoothness (3dFWHMx ACF FWHM, mm) of the "
        "series at every refine sweep, and print the ladder. Uncorrected first, then one "
        "per sweep.\n"
        "This is the sharpness number the temporal sd of -save_refine_templates cannot "
        "give you. Motion leaves spatially correlated structure — a shifted brain differs "
        "from its mean by something shaped like the anatomy's gradient, smooth at the "
        "scale of the anatomy — so uncorrected motion INFLATES the FWHM and taking it out "
        "walks the estimate back toward the thermal-noise floor. A sweep that lowers the "
        "FWHM did real work; one that leaves it alone did not.\n"
        "Detrended first at twice AFNI's usual polort (see -fwhm_polort): the comparison "
        "is between sweeps of the same run, so drift is pure nuisance — it is spatially "
        "smooth, it inflates the ACF, and left in it would let a sweep that only changed "
        "the drift look like one that changed the smoothness.\n"
        "Costs one FWHMx pass per sweep, which is why it is off by default.",
    )
    est.add_argument(
        "-fwhm_polort",
        type=int,
        default=None,
        metavar="N",
        help="[diagnostic] Detrend degree for -est_lev_fwhm. Default is twice AFNI's "
        "1 + floor(run_seconds/150), computed from the header TR (or -tr).",
    )
    est.add_argument(
        "-save_refine_templates",
        action="store_true",
        help="[diagnostic] Write the mean, median and temporal sd of the series at every "
        "refine sweep, as {prefix}_reftmpl{N}_{mean,median,std}. N=00 is the UNCORRECTED "
        "input, N=01 is after the initial estimate, then one per refine pass -- a "
        "before/after ladder you can flip through.\n"
        "This is the direct way to see whether a pass did real work, rather than inferring "
        "it from step sizes: a pass that removed motion sharpens the mean AND drops the sd "
        "together. An sd that falls while the mean BLURS is the series being smoothed into "
        "agreement with itself, which is the failure this is worth watching for. Compare "
        "the same statistic across N at a fixed intensity scale.\n"
        "Written before -detask and the later field corrections, so it reflects the "
        "estimator's own passes. Diagnostic only.",
    )
    est.add_argument(
        "-inject_jitter",
        type=float,
        nargs="+",
        default=None,
        metavar="AMP",
        help="[validation] Inject a KNOWN random displacement of AMP voxels rms into the "
        "series before estimating, then report how much of it came back. The injected "
        "field is smoothed white noise (see -inject_smooth), independent across frames "
        "and independent of whatever residual motion the run already carries -- so that "
        "motion cannot bias the recovery, it only lowers the correlation.\n"
        "This is the way to answer 'is the estimator finding signal or fitting noise?' on "
        "YOUR data rather than on a phantom: sweep -iters (or -window, or -levels) and "
        "watch the recovered slope. A setting that is genuinely working recovers more of "
        "the injection; one that is fitting noise leaves the slope flat while the field it "
        "produces grows. The corrected series written under this flag has the injection "
        "in it and is for inspection only, never for analysis." + PERAXIS,
    )
    est.add_argument(
        "-inject_smooth",
        type=float,
        nargs="+",
        default=[6.0],
        metavar="SIGMA",
        help="[validation] Spatial scale in voxels of the injected field (-inject_jitter). "
        "Small values give the patchy, LOCAL displacement this tool usually hunts; large "
        "values approach a bulk shift, which is easy and will flatter the estimator. Match "
        "it to the scale you actually care about." + PERAXIS,
    )
    est.add_argument(
        "-inject_seed",
        type=int,
        default=0,
        metavar="N",
        help="[validation] Seed for the injected field, so a sweep over -iters compares "
        "runs against the SAME injection rather than a fresh one each time.",
    )
    est.add_argument(
        "-pe_null",
        "-pe-null",
        default=None,
        metavar="DIR",
        help="BETA — read it, do not trust it to fix anything yet.\n"
        "Solves the UN-ENCODED axis alongside the encode axes as a null channel: an EPI\n"
        "residual cannot be displaced along the readout direction, so whatever is\n"
        "estimated there is spurious, measured on the same voxels and the same\n"
        "estimator as the encode axes. The part of each encode axis that the null\n"
        "predicts over TIME is then regressed out per voxel. The null field is never\n"
        "applied to the data; it is written as {prefix}_flow_null.\n"
        "WHAT ACTUALLY HAPPENS on real data: the 3-axis solve is markedly less\n"
        "determined than the 2-axis one (separability 0.978 -> 0.880 on a 0.8mm run),\n"
        "so real encode-plane motion leaks into the null through the aperture — it came\n"
        "out 5x LARGER than the encode axes, the refine loop diverged a pass earlier,\n"
        "and the correction moved task coupling only 8.9x -> 7.8x. Treat the written\n"
        "field as a diagnostic of what the estimator invents; the regression is not\n"
        "yet a reliable fix.\n"
        "The direction cannot be assumed (a partition-only run leaves two candidates),\n"
        "so name it: -pe_null RL for a readout along x. 3-D single-echo path only.",
    )
    est.add_argument(
        "-pe_null_skip",
        "-pe-null-skip",
        type=int,
        default=0,
        metavar="N",
        help="[-pe_null] Drop the first N frames from the SLOPE FIT (they are still\n"
        "corrected). Pre-steady-state frames are outliers in the null and the encode\n"
        "axes at once, and a least-squares slope is dominated by outliers, so a few\n"
        "such frames set the coefficient for the whole run. Measured on a 0.8mm run:\n"
        "frame 0 sat 11%% above the run mean with a per-voxel gain against steady state\n"
        "of 0.856-1.454, and the flow rms there was 1.86x the steady-state level,\n"
        "decaying over ~6 frames. -match localnorm reduces this and cannot remove it —\n"
        "the gain is tissue-dependent, so it varies at tissue boundaries, which is\n"
        "sub-window structure a local z-score leaves behind. Try 5-10.",
    )
    est.add_argument(
        "-pe_null_min_r2",
        "-pe-null-min-r2",
        type=float,
        default=0.0,
        metavar="R2",
        help="[-pe_null] Leave a voxel alone unless the null channel explains this\n"
        "fraction of the encode axis's variance over time. 0 corrects everywhere.\n"
        "Raise it when the null channel is noisy: a slope fitted to noise injects the\n"
        "displacement the flag exists to remove.",
    )
    est.add_argument(
        "-match_eta_q",
        "-match-eta-q",
        type=float,
        default=0.5,
        metavar="Q",
        help="[-match ngf] Quantile of the volume's own squared gradient magnitude that\n"
        "sets the eta floor. The knob that decides what counts as an edge: normalising\n"
        "promotes EVERY gradient to unit length, so a floor taken from the median of a\n"
        "mostly-flat volume hands noise-level structure the same weight LK gives a real\n"
        "boundary. Raise it toward 0.9 when ngf comes out noisier than localnorm.",
    )
    est.add_argument(
        "-match_sigma",
        "-match-sigma",
        type=float,
        default=6.0,
        metavar="VOX",
        help="[-match localnorm/gradmag] Gaussian sigma, in VOXELS, of the neighbourhood the"
        " local mean and scale are measured over.\n"
        "This is a CONTRAST scale, not a motion scale. It wants to be wide enough that the"
        " local mean tracks the illumination-like drift you are cancelling rather than the"
        " anatomy you are trying to match: too small and the z-score flattens the very edges"
        " the estimator tracks, too large and it stops following a spatially varying gain."
        " The default is deliberately wider than the flow -window.\n"
        "It does NOT interact with -window. Matching runs to completion on the frames first;"
        " the estimator then pools gradients over -window on the already-matched data. Two"
        " independent knobs on two different stages.",
    )

    flow = p.add_argument_group("Optical-flow backend (-backend flow)")
    flow.add_argument(
        "-full_2d",
        action="store_true",
        help="[flow only] Estimate full 2-D flow. Default is PE-only (1 DOF along the "
        "PE axis, more robust) — the correction and warp use only the PE component "
        "either way, so 2-D mainly enriches the direction movie.",
    )
    flow.add_argument(
        "-levels",
        type=int,
        nargs="+",
        default=None,
        help="[flow only] Coarse-to-fine pyramid levels (default 3). The flow is solved on a stack "
        "of images each halved in size; the coarsest catches large displacements "
        "(1 px there = 2^(levels-1) px full-res), finer levels refine. More = handles "
        "bigger motion, but risks aliasing on thin slices.\n"
        "Per axis this is the number of levels, COUNTING FROM THE COARSEST, that the axis "
        "stays in the joint solve: the pyramid is as deep as the larger value, and the "
        "axis with the smaller one drops out of the 2x2 normal equations below it and "
        "keeps the field it had. `-levels 2 4` refines both down two levels, then "
        "refines the partition alone on the two finest — which is what you want when the "
        "primary PE field has no structure left at that scale and fitting it there just "
        "leaks noise into the axis that does." + PERAXIS,
    )

    tune = p.add_argument_group("Shared tuning (applies to the backends tagged below)")
    tune.add_argument(
        "-iters",
        type=int,
        default=None,
        help="[flow, phase] Refinement iterations INSIDE one estimate (not the outer"
        " -refine reference loop).\n"
        "  flow   LK warp-and-update passes per pyramid level.\n"
        "  phase  whole-field warp-and-re-read passes, which cancel the single-patch"
        " leakage bias.\n"
        "  xcorr  ignores it; it is single-shot.\n"
        "Default 8: coarse levels settle in 5-7 and the finest only circles at ~0.01 vox; "
        "16 changes the corrected data by ~1%% tSNR, and on near-zero motion more "
        "iterations mostly fit noise.\n"
        "More = better convergence for larger motion, at linear cost.\n"
        "The flow backend reports whether it settled, per pyramid level and coarsest "
        "first: `4 iters, conv @ 2,4,3` settled inside the cap; a starred level (`2,4*,3`) "
        "did not, and prints the step it was still taking.\n"
        "Read a star as DESCRIPTION, not as advice to raise this. Measured: on a real "
        "1-voxel displacement the recovered field is flat from 2 iterations to 48, while "
        "on a near-zero-motion series the field GROWS with iterations (0.02 vox at 2, 0.07 "
        "at 48, against a truth of zero) -- LK descends on a cost built from two noisy "
        "frames and settles into ITS minimum, not onto zero. So a level that stays starred "
        "on an already-corrected run means there is noise left to fit, and the lever is "
        "-window or the mask rather than more iterations.",
    )
    tune.add_argument(
        "-window",
        type=float,
        nargs="+",
        default=[2.0],
        metavar="SIGMA",
        help="[flow, xcorr] Neighbourhood Gaussian sigma, in VOXELS, over which the"
        " DISPLACEMENT is pooled.\n"
        "  flow   the LK gradient-pooling window — the scale over which flow is assumed"
        " locally constant.\n"
        "  xcorr  the searchlight radius the local correlation is measured over.\n"
        "  phase  ignores it; its window is -patch.\n"
        "Larger = smoother and more robust, but blurs fine local shifts; smaller = sharper"
        " and noisier. This is a MOTION scale, and is independent of the contrast scales"
        " -match_sigma / -me_match_sigma: intensity matching finishes before the estimator"
        " runs, and the estimator then pools over -window on the matched data." + PERAXIS,
    )

    guard = p.add_argument_group(
        "EXPERIMENTAL: keep noise out of the field (-noise_guard; -backend flow, one echo)"
    )
    guard.add_argument(
        "-noise_guard",
        choices=("brake", "groups", "blend"),
        default=None,
        help="EXPERIMENTAL. Share evidence between volumes instead of fitting each alone. The"
        " plain solve at -window 2 mostly fits thermal noise: on 7 ordinary single-echo runs it"
        " lowered the variance of the columns it was fitted to and raised it in the columns"
        " next to them. Off by default; nothing else changes the plain solve.\n"
        "  brake   steps the window from wide to narrow and scales each finer correction, voxel"
        " by voxel, by how far two independent halves of the image columns agree on it. Best"
        " of the three so far, and the only one for 3-D EPI. Saves _locomoco_trust.\n"
        "  groups  compares every volume with every other, warps the mean image of each group,"
        " then repeats in smaller overlapping patches, down to single volumes.\n"
        "  blend   like groups, but each volume is a mix of the few patterns that both halves"
        " of the columns share.\n"
        "None of them can tell a task response from a shift. Needs many volumes (tested on 138"
        " and up). -window is ignored; see -guard_windows. Use -holdout to check a run.",
    )
    guard.add_argument(
        "-guard_windows",
        type=float,
        nargs="+",
        default=None,
        metavar="SIGMA",
        help="[-noise_guard] Pooling windows in voxels. brake: the ladder, wide to narrow"
        " (default 16 12 8 6 4 3 2; 3-D 8 6 4 3 2). groups / blend: one window (default 4).",
    )
    guard.add_argument(
        "-guard_groups",
        type=int,
        nargs=2,
        default=(8, 4),
        metavar=("SLAB", "PATCH"),
        help="[-noise_guard groups] How many groups of volumes over the whole slab, and"
        " within one patch.",
    )
    guard.add_argument(
        "-guard_patches",
        type=int,
        nargs="*",
        default=(64, 32),
        metavar="VOX",
        help="[-noise_guard groups, blend] Patch sizes in voxels, largest first. Give the flag"
        " with no value to stop after the whole-slab step.",
    )
    guard.add_argument(
        "-holdout",
        action="store_true",
        help="EXPERIMENTAL. Also refit on every 4th image column and report the variance change"
        " in those columns and in columns the fit never saw. Works with -backend flow, phase"
        " and xcorr, with or without -noise_guard. If the unseen columns get worse, the field"
        " is mostly noise. Does not show task contamination. Adds a short extra solve and"
        " writes _locomoco_holdout.txt.",
    )
    search = p.add_argument_group("Searchlight backends (-backend phase / xcorr)")
    search.add_argument(
        "-max_shift",
        type=float,
        nargs="+",
        default=[3.0],
        metavar="VOX",
        help="Largest PE shift to allow (voxels). Set just above the biggest residual "
        "shift you expect (sub- to a few voxels here). Smaller = faster xcorr (fewer "
        "trial offsets) and a tighter phase no-wrap band; too small clips real motion. "
        "phase and xcorr search within it; flow clamps its accumulated field to it, "
        "which is what stops a textureless slab-end slice random-walking to hundreds "
        "of voxels. All three also use it as the refine divergence threshold." + PERAXIS,
    )
    search.add_argument(
        "-search_min_steps",
        "-search-min-steps",
        type=int,
        default=5,
        metavar="N",
        help="[xcorr 3-D first-peak] Minimum trial-offset samples swept per side before the "
        "adaptive early-stop can fire — enough points to know a voxel is really rising (one "
        "point at ±0.5 vox isn't). Clamped to the search range, so a tiny -max_shift / coarse "
        "-xcorr_step just searches what's there. Default 5.",
    )
    search.add_argument(
        "-argmax",
        action="store_true",
        help="[xcorr 3-D] Use the classic global-argmax peak over the full ±max_shift grid "
        "instead of the default first-peak finder. The first-peak finder sweeps outward "
        "from zero, takes the first real peak nearest zero (no-shift-biased, ignores "
        "later oscillation humps, never rails), and stops once no voxel is still rising — "
        "usually faster and cleaner. Flip to -argmax to compare or if a peak is genuinely "
        "far from zero and multi-modal.",
    )
    search.add_argument(
        "-xcorr_step",
        type=float,
        nargs="+",
        default=None,
        metavar="VOX",
        help="[xcorr only] Trial-offset spacing (voxels) of the correlation search — "
        "xcorr's sub-voxel knob, like -iters is for the others. The peak is fit by a "
        "5-point parabola either way; a finer step (e.g. 0.25) samples the curve more "
        "densely for a touch more accuracy at ~2× the trials. 0.5 (the default) is the sweet "
        "spot." + PERAXIS,
    )
    search.add_argument(
        "-reg_sigma",
        "-reg-sigma",
        type=float,
        nargs="+",
        default=[1.5],
        metavar="VOX",
        help="[xcorr] Confidence-weighted spatial smoothing of the searchlight field "
        "(Gaussian sigma, voxels). The displacement field is physically smooth, so each "
        "voxel borrows from its high-confidence neighbours (peak quality × prominence "
        "over no-shift); high-confidence voxels keep their own estimate. Fixes lone "
        "railed/spurious peaks without blurring real structure. 0 = off. Default 1.5." + PERAXIS,
    )
    search.add_argument(
        "-noshift_margin",
        "-noshift-margin",
        type=float,
        default=0.0,
        metavar="CORR",
        help="[xcorr] Optional HARD no-shift guard: a peak beating the zero-shift "
        "correlation by less than this (normalised-corr units) is zeroed outright and "
        "filled from neighbours via -reg_sigma. OFF by default (0), because residual "
        "motion is itself small — its prominence over no-shift is small, so a hard guard "
        "risks zeroing real sub-voxel shifts. The no-shift prior is already applied SOFTLY "
        "(confidence ∝ prominence weights the -reg_sigma smoother). Enable (e.g. 0.03) "
        "only on very noisy data where you would rather drop uncertain voxels.",
    )
    search.add_argument(
        "-patch",
        type=int,
        default=16,
        help="[phase only] Side (voxels) of the square searchlight FFT'd along PE. "
        "Bigger = less boundary leakage per pass (needs fewer -iters), coarser field; "
        "smaller = finer field but wants more -iters.",
    )
    search.add_argument(
        "-stride",
        type=int,
        default=None,
        help="[phase only] Spacing (voxels) between patch centres (default 8); < patch gives "
        "NORDIC-style overlap. Smaller = denser, smoother field, more FFTs (slower); "
        "~patch/2 is a good overlap.",
    )

    qw = p.add_argument_group(
        "Nonlinear qwarp (-final_qwarp polish / -backend qwarp)",
        "A PE-only nonlinear warp under the joint TE-scaled objective. It either POLISHES\n"
        "the residual a flow/phase/xcorr estimate could not resolve (-final_qwarp; the\n"
        "total field is w+r), or OWNS the whole field on its own (-backend qwarp, no flow\n"
        "pass at all). Every -qwarp_* knob below applies to both.",
    )
    qw.add_argument(
        "-final_qwarp",
        action="store_true",
        help="After a flow/xcorr/phase estimate, POLISH the residual with a few fine PE-only "
        "nonlinear qwarp levels under the joint TE-scaled objective (one shared residual field "
        "r, every echo scored at alpha_e·r). Removes the sub-voxel wiggle the search can't "
        "resolve; total field is w+r. Configured by the -qwarp_* flags below. Needs the "
        "corrected series (not compatible with -no_corrected). Use -backend qwarp instead to "
        "let qwarp own the whole field. Works single-echo too; for 2-D multi-slice data the "
        "patches are 2-D slicewise (see -qwarp_3d).",
    )
    qw.add_argument(
        "-qwarp_3d",
        "-qwarp-3d",
        action="store_true",
        dest="qwarp_3d",
        help="Use isotropic 3-D qwarp patches on 2-D multi-slice data. By default (2-D "
        "acquisition, no -is_3dacq) the patches are 2-D and one slice thick, matching the "
        "slicewise estimator: each slice is acquired at its own instant, so a 3-D patch would "
        "smooth the residual field across acquisition times. Set this only if you know the "
        "residual field really is smooth through plane. Implied by -is_3dacq / -me_3depi.",
    )
    qw.add_argument(
        "-qwarp_minpatch",
        "-final_qwarp_minpatch",
        type=int,
        nargs="+",
        default=[7],
        dest="qwarp_minpatch",
        help="Finest qwarp patch size (voxels), in-plane only when the patches are 2-D "
        "slicewise.\n"
        "The default suits the -final_qwarp polish; try 9 for -backend qwarp, which has the"
        " whole field to find rather than a residual.\n"
        "Per axis this is the FINEST patch that axis is still solved at: it drops out of "
        "the coupled per-patch Gauss-Newton system below its own value while the other "
        "keeps refining. `-qwarp_minpatch 13 7` stops the smooth primary-PE field at 13 "
        "and takes the partition down to 7." + PERAXIS,
    )
    qw.add_argument(
        "-qwarp_levels",
        "-final_qwarp_levels",
        type=int,
        default=2,
        dest="qwarp_levels",
        help="Number of qwarp levels; the coarsest is ~minpatch/0.75^(n-1).\n"
        "The default suits the -final_qwarp polish; try 4 for -backend qwarp, which needs more"
        " reach starting from scratch.",
    )
    qw.add_argument(
        "-qwarp_iters",
        "-final_qwarp_iters",
        type=int,
        default=10,
        dest="qwarp_iters",
        help="Per-patch optimizer iterations. The GN solver converges in a few steps, so this"
        " is a generous cap, not a dial.",
    )
    qw.add_argument(
        "-qwarp_cost",
        default="ncc",
        choices=("ncc", "lpa", "lpc"),
        help="qwarp patch cost.\n"
        "  ncc  weighted Pearson. Right for the same-contrast job this is, and the only cost"
        " the Gauss-Newton optimizer supports.\n"
        "  lpa  AFNI-faithful blok-local Pearson, absolute value. Autodiff Adam only.\n"
        "  lpc  AFNI-faithful blok-local Pearson, signed. Autodiff Adam only.",
    )
    qw.add_argument(
        "-qwarp_optimizer",
        default="gn",
        choices=("gn", "adam"),
        help="qwarp per-patch optimizer.\n"
        "  gn    Gauss-Newton with an analytic image-gradient Jacobian. No autograd, and it"
        " converges in a few steps (~5x faster). Needs -qwarp_cost ncc, and falls back to adam"
        " otherwise.\n"
        "  adam  the autodiff optimizer. Required for the lpa/lpc costs.",
    )
    qw.add_argument(
        "-qwarp_compile",
        "-qwarp-compile",
        action="store_true",
        dest="qwarp_compile",
        help="Experimental (CUDA only, off by default): torch.compile the per-frame qwarp "
        "building blocks. The plan geometry is identical across frames, so the compile "
        "warmup is paid once and amortized over the whole series. Applies to both the "
        "-final_qwarp polish and -backend qwarp. Benchmark before trusting on a new box; "
        "falls back to eager if inductor is unavailable.",
    )
    qw.add_argument(
        "-qwarp_uncut",
        "-qwarp-uncut",
        action="store_true",
        dest="qwarp_uncut",
        help="[-detask fit/filter] Let qwarp register the UNCUT frames. By default it sees "
        "the same task-cut copy the flow/xcorr estimate does: qwarp's ncc is invariant to a "
        "patch-wide gain but not to a response that varies inside the patch, so a task "
        "response left in is one more thing it can read as displacement. Either way the "
        "corrected series is resampled from the untouched input. Inert without "
        "-detask fit/filter.",
    )
    acc = p.add_argument_group("Accuracy (trade time for exactness)")
    acc.add_argument(
        "-warp_interp",
        default="auto",
        choices=("auto", "bilinear", "bicubic", "lanczos"),
        help="[all] Resampler for the estimation iterations and the correction.\n"
        "  auto      Lanczos for 1-D/2-D PE warps, bicubic for rotation-aware 3-D.\n"
        "  bilinear  cheapest, and damps the signal it moves.\n"
        "  bicubic   removes the bilinear damping bias, so the iterations converge to the true"
        " shift. Biggest gain on smooth data; costs a little more per warp.\n"
        "  lanczos   separable windowed sinc over the active PE axis/axes (half-width"
        " -warp_radius): 1-D for single PE, 2-D for dual PE on CUDA. Preserves sub-voxel signal"
        " that trilinear blurs out of the CORRECTED output and the refine template. ~2x per"
        " warp, and it passes more thermal noise — verify on your data.\n"
        "Rotation-aware runs correct with a general 3-D displacement, which the PE shifters"
        " cannot take: there bicubic means AFNI's cubic and lanczos its wsinc5.\n"
        "This is about OUTPUT fidelity, not shift accuracy: the shift estimate itself is set by"
        " the pooling window (-window), not by the resampler.",
    )
    acc.add_argument(
        "-warp_radius",
        type=int,
        default=3,
        metavar="A",
        help="[all] Lanczos half-width for -warp_interp lanczos (taps = 2·A): 3 = "
        "Lanczos-3, 5 ≈ wsinc5, 7 ≈ heptic. Larger = sharper but more noise/ringing on "
        "thermal-noise data. Ignored unless -warp_interp lanczos.",
    )
    acc.add_argument(
        "-refine",
        type=int,
        default=None,
        metavar="ROUNDS",
        help="[plain path + -backend qwarp] Outer reference-refinement rounds (the cap when "
        "-converge is set). The first reference is built from frames that still carry the "
        "motion, so it is blurred and biases the displacement LOW; each round rebuilds it "
        "from the corrected series (aggregated per -ref) and re-registers the original "
        "frames. Default 1; on real runs the second round moved the estimate by < 0.01 vox. "
        "0 = off. Each round prints its step (RMS displacement change, in-brain). Under "
        "-backend qwarp it sets the qwarp passes instead (default: two, as no flow pass "
        "runs there); the -final_qwarp polish is always one pass.",
    )
    acc.add_argument(
        "-converge",
        type=float,
        default=0.0,
        metavar="VOX",
        help="[plain path and -phase] Stop the -refine loop early once a pass's step size (RMS "
        "displacement change vs the previous pass, in-brain voxels) falls below this — so "
        "you spend passes only while they still move the estimate. 0 = off (run all "
        "-refine rounds). Try ~0.02; the printed per-pass Δ tells you where it plateaus.",
    )
    acc.add_argument(
        "-converge_rel",
        "-converge-rel",
        type=float,
        default=0.0,
        metavar="FRAC",
        help="[plain path only] RELATIVE convergence: stop the -refine loop once a pass "
        "shrinks the step by less than this fraction of the previous pass (the improvement "
        "itself has plateaued — 'changing by about the same amount each time'), even if the "
        "absolute step is still non-trivial. e.g. 0.05 = stop when a pass gains <5%% over "
        "the last. Either -converge or -converge_rel can fire. 0 = off.",
    )
    acc.add_argument(
        "-jacobian",
        action="store_true",
        help="[not rotation-aware] Modulate the corrected series by the PE Jacobian to conserve "
        "signal: where distortion stacked voxels (compression) the correction stretches "
        "them and dims accordingly, and vice-versa. Off by default (pure geometric "
        "correction); affects the corrected image, not the saved warp geometry. Multi-echo: "
        "each echo from its own TE-scaled field, so later echoes are modulated more.",
    )
    acc.add_argument(
        "-workhard",
        action="store_true",
        help="Preset: one more pyramid level (4) for flow, a finer xcorr step and phase "
        "stride; iterations and refine stay at the defaults. Explicit flags still "
        "override, even when they equal a default.",
    )
    acc.add_argument(
        "-superhard",
        action="store_true",
        help="Preset: 16 iterations, 3 refine rounds, 5 pyramid levels, finest search. "
        "Measured with 3 levels (before presets applied their levels): ~1.5-2x the "
        "default's time for ~1%% tSNR (2 mm and 1.25 mm, 3-5 echoes), rarely worth it. "
        "Explicit flags still override, even when they equal a default.",
    )

    rot = p.add_argument_group("Rotation-aware residual motion (needs -raw_input + -moco_matrix)")
    rot.add_argument(
        "-fuse",
        choices=("auto", "on", "off"),
        default="auto",
        help="How the absolute per-frame anchor pins the neighbour-differential chain: "
        "'auto' engages the per-voxel smoother only when the measured chain-vs-anchor "
        "drift exceeds -fuse_thresh; 'on' always; 'off' uses the chain alone (the anchor "
        "just fixes its per-voxel DC level). The drift is always printed as a diagnostic.",
    )
    rot.add_argument(
        "-fuse_thresh",
        type=float,
        default=0.05,
        metavar="VOX",
        help="Drift (RMS chain−anchor, in-brain, voxels) above which -fuse auto engages "
        "the smoother. Below it the sequential chain is trusted on its own.",
    )
    rot.add_argument(
        "-fuse_weight",
        type=float,
        default=1.0,
        metavar="W",
        help="Anchor weight in the smoother when engaged (relative to the unit-weighted "
        "differentials): higher = trust the absolute anchor more, less high-frequency detail.",
    )

    mask = p.add_argument_group("Masking")
    mask.add_argument(
        "-no_automask",
        action="store_true",
        help="Disable brain-mask soft-gating of the flow. By default the flow is "
        "multiplied by a dilated, feathered automask of the time-mean so optical "
        "flow's wild guesses in the pure-noise air outside the head fade to zero "
        "(they don't corrupt the data, they just look bad and jump around).",
    )
    mask.add_argument(
        "-automask_dilate",
        type=int,
        default=4,
        metavar="VOX",
        help="Dilate the automask by this many voxels before feathering — a safety "
        "margin so real motion at the brain edge is kept.",
    )
    mask.add_argument(
        "-automask_sigma",
        type=float,
        default=3.0,
        metavar="SIGMA_VOX",
        help="Gaussian feather (voxels) on the dilated mask, so the flow decays "
        "smoothly to zero near the edge instead of at a hard boundary; 0 = hard edge.",
    )
    mask.add_argument(
        "-nocoverage",
        "-no_coverage",
        "-no-coverage",
        dest="nocoverage",
        action="store_true",
        help="Disable the temporal data-coverage restriction. By default the gate also "
        "excludes voxels that are not acquired in EVERY frame — the zero wedge that "
        "rigid motion correction leaves at the FoV edge sits in a different place each "
        "frame, and a voxel that is bright in one frame and exactly zero in the next "
        "makes a shift estimator invent an enormous displacement to explain it.",
    )
    mask.add_argument(
        "-coverage_erode",
        "-coverage-erode",
        type=int,
        default=1,
        metavar="VOX",
        help="Voxels to peel off the data-coverage boundary (default 1), dropping the "
        "ramp of partial-value voxels that interpolation leaves just inside the empty "
        "wedge. The feather width is peeled on top of this automatically.",
    )

    task = p.add_argument_group("Task design (-events) and the task-coupling QC (-task_qc)")
    add_bids_events_args(
        task,
        events_help="BIDS *_events.tsv for THIS run. On its own it only supplies the "
        "design that -detask, -ref paired and -reject need; add -task_qc for the "
        "task-coupling diagnostic described here. Every backend here closes a brightness-constancy data term, so a "
        "strong block design gives it an intensity change it cannot distinguish from a "
        "sub-voxel shift. This measures how much of the estimated field the task "
        "explains (over a circular-shift null), and whether that lands on top of the "
        "BOLD response — which is what separates 'BOLD leaked into the estimate' from "
        "'the subject moved with the task'.\n"
        "Every map leads with full_model_R: the multiple correlation of the WHOLE "
        "design, which is what 'does this fit the model' means and the only statistic "
        "here a multi-condition run does not cap. A per-condition MARGINAL r is fitted "
        "against one regressor with the other K-1 responses left in the residual, so "
        "it converges to corr(x_k, sum_j x_j) — on a measured 8-condition run a voxel "
        "carrying a noiseless copy of the full task response reads 0.11..0.31 per "
        "condition and 1.000 on the full model.\n"
        "Writes, per encode axis, {prefix}_taskr_pe1/pe2 — full_model_R then the "
        "field's SIGNED marginal correlation per condition, tagged fico so AFNI "
        "thresholds it (marginal is right on this side: 'does the field follow THIS "
        "regressor' is the contamination question) — and _taskrms_*, its "
        "task-explained part in voxels.\n"
        "For the DATA it writes {prefix}_taskfit_data and, on the corrected series, "
        "{prefix}_taskfit_data_after: one bucket each, full_model_R then {cond}_Coef "
        "(percent signal change) and {cond}_Correl alternating, so you view the "
        "amplitude and threshold on the sub-brick after it. Those two come from ONE "
        "JOINT fit over the whole design — betas and partial correlations you can read "
        "the way you read 3dDeconvolve's. Both are written whenever -events is given, "
        "fix or no fix. Inspect the after fit to judge the impact of contamination — "
        "changes in the amplitude of the response, or blurring.\n"
        "The fico p is NOMINAL — no autocorrelation correction — so it is there to "
        "threshold and colour the maps, not to be reported.\n"
        "Diagnostic only: nothing about the correction changes.",
    )
    task.add_argument(
        "-task_qc",
        action="store_true",
        help="Run the task-coupling diagnostic described under -events (needs -events).\n"
        "Off by default: it fits the whole design to the data and to every encode axis "
        "of the field, writes the maps, and runs the -task_comps ICA scan, which is the "
        "slow part. -detask field / -detask ica / -reject still compute the active mask "
        "they act on, but skip the measure-only scan unless this is given.",
    )
    task.add_argument(
        "-tr",
        type=float,
        default=None,
        metavar="SEC",
        help="Repetition time for the task design. Default: the NIfTI header pixdim[4].",
    )
    task.add_argument(
        "-task_comps",
        "-task-comps",
        default="auto",
        metavar="N|auto|off",
        help="[-task_qc] Rank for the ICA SCAN of the field: which independent "
        "components of the warp follow the task. Runs with -task_qc and changes nothing; "
        "'off' skips it.\n"
        "It is not redundant with the enrichment above it. PCA orders by variance, so "
        "contamination worth a fraction of a percent of the field cannot surface in any "
        "principal component — measured on a real 0.8mm run, no PC exceeded 1.25x while "
        "the best INDEPENDENT component reached 2.8-3.0x with a time course correlating "
        "0.68 with the design. Independence is not variance.\n"
        "'auto' searches for the rank the way -detask ica does, because the rank has an "
        "interior optimum and no variance rule finds it (20 components missed the source "
        "at 1.75x, 60 found it at 2.79x, 119 over-split it back to 2.27x). An integer "
        "forces one rank and costs a single fit instead of the sweep.\n"
        "-detask ica is what ACTS on what this reports.",
    )
    task.add_argument(
        "-task_polort",
        "-task-polort",
        type=int,
        default=None,
        metavar="DEG",
        help="Legendre drift degree removed from the field AND the design before the "
        "fit, so the R2 is partial and a slow drift in the field cannot be charged to a "
        "long block. Default: AFNI's 1 + floor(run_seconds/150).",
    )
    task.add_argument(
        "-task_bin_width",
        "-task-bin-width",
        type=float,
        default=0.2,
        metavar="FRAC",
        help="[-ref paired] Bin size as a fraction of each condition's peak-to-peak "
        "swing. 0.2 (default) gives five levels: baseline, three slope steps, peak. "
        "Narrower bins match the state more tightly but thin the average that suppresses "
        "the residual field — that average is what makes the template cleaner than the "
        "frames it came from, so this is the real trade.",
    )
    task.add_argument(
        "-task_bins",
        "-task-bins",
        type=int,
        default=None,
        metavar="N",
        help="[-ref paired] Explicit level count per condition; overrides -task_bin_width.",
    )
    task.add_argument(
        "-task_min_frames",
        "-task-min-frames",
        type=int,
        default=4,
        metavar="N",
        help="[-ref paired] Bins with fewer frames than this are merged into the nearest "
        "bin in state space. A template averaged over two frames suppresses the residual "
        "field by only 1/sqrt(2) and hands its own noise to every frame registered "
        "against it. Default 4.",
    )
    task.add_argument(
        "-write_pc_maps",
        "-write-pc-maps",
        nargs="?",
        type=int,
        const=-1,
        default=None,
        metavar="N",
        help="Write the warp PCs' SPATIAL loadings for eyeballing: one 4-D file per\n"
        "encode axis ({prefix}_pcmap_pe1 / _pcmap_pe2), component on the 4th axis.\n"
        "Bare = every component; N = the top N by variance.\n"
        "One file PER AXIS because the temporal basis is shared but each component has\n"
        "its own loading on each axis — sub-brick k of the two files is the same\n"
        "component seen two ways. Loadings are raw and signed; the brick label carries\n"
        "the variance share, and the task enrichment too when the task stage runs\n"
        "(-task_qc, or a -detask / -reject that acts on it).\n"
        "Works without -events (unscored). The temporal side is -want_pcs, which writes\n"
        "the matching time courses as .1D.",
    )
    task.add_argument(
        "-warp_recon",
        "-warp-recon",
        default=None,
        metavar="SPEC",
        help="BETA. REBUILD the field from its principal components before any output is\n"
        "derived. SPEC: 'pcs' (all components — lossless, identity on its own),\n"
        "'pcs:N' (top N by variance), 'pcs:0.F' (components reaching that FRACTION of\n"
        "the variance). Independent of -want_pcs, which only chooses how many PC time\n"
        "courses are WRITTEN.\n"
        "This is DENOISING by truncation. To REJECT task-loaded components, use\n"
        "-detask ica: it projects them out of the full-rank field, which is a\n"
        "de-tasking operation and lives with the other -detask modes.\n"
        "PCA cannot find contamination on its own, and this is a property of the\n"
        "method rather than a tuning problem: it orders by VARIANCE, and on a real\n"
        "contaminated run the task part was 0.7%% of the field's — no principal\n"
        "component exceeded 1.25x enrichment while the field itself was 8.8x at the\n"
        "tail. Multi-echo rebuilds echo 1 only (truncation has no shared time courses\n"
        "to reuse across echoes) and says so.",
    )
    task.add_argument(
        "-reject",
        nargs="?",
        type=float,
        const=2.0,
        default=None,
        metavar="E",
        help="[-warp_recon] Also drop any component whose SPATIAL weights are more than\n"
        "E-fold concentrated on activated tissue (default %(default)s when given bare,\n"
        "1.0 = spread like the brain). Needs -events.\n"
        "Scored on WHERE the weights live, not on correlation with the design: a block\n"
        "design is ~2 degrees of freedom, so a temporal correlation cannot be\n"
        "thresholded, while an energy share against the active mask has a no-relation\n"
        "value of 1.0 by construction. Per COMPONENT PER AXIS — the temporal basis is\n"
        "shared but each component loads separately on each encode axis.",
    )
    task.add_argument(
        "-reject_surrogates",
        "-reject-surrogates",
        type=int,
        default=2000,
        metavar="N",
        help="[-detask ica] Phase-randomised surrogates for the TEMPORAL criterion's\n"
        "null. More is a tighter familywise threshold and a better effective-DoF\n"
        "estimate; the cost is negligible next to the decomposition. [default: %(default)s]",
    )
    task.add_argument(
        "-detask",
        nargs="?",
        const="field",
        default=None,
        metavar="MODE",
        help="MODE is 'field' (bare -detask), 'filter[:N]' or 'fit[:D]'.\n\n"
        "  filter[:N]  NOTCH the design's frequency band out of the images the\n"
        "              ESTIMATOR sees, before it runs, then resample the raw input with\n"
        "              the resulting field — so the field is never contaminated and\n"
        "              nothing bleeds through the solve into other frames. The band is\n"
        "              every line carrying at least 1%% of the strongest; N widens it by\n"
        "              N bins either side (for amplitude drift across blocks, NOT for\n"
        "              HRF width — a wider HRF narrows the design's band).\n"
        "              THE WORKING FIX, and only for a near-periodic BLOCK design.\n"
        "              Onset jitter past ~0.5s of a 20s period costs bins fast (1 bin\n"
        "              at 0.25s, 7 at 1s, 14 at 2s), the run needs a whole number of\n"
        "              cycles, over 15%% of the spectrum warns and over 50%% is refused.\n"
        "              A jittered event-related design is broadband and cannot be\n"
        "              notched — that is a limit of the METHOD, not evidence such a\n"
        "              design is free of the contamination. Nothing here establishes\n"
        "              that; use -events without -detask to measure it first.\n"
        "              Several conditions are fine: the cost scales with the number of\n"
        "              distinct PERIODS, not conditions. Multi-echo is supported: one\n"
        "              basis notches every echo, since the band is a property of the\n"
        "              DESIGN and the echoes pool into one shared field.\n\n"
        "  fit[:D]     PROJECT THE DESIGN out of the images the ESTIMATOR sees, then\n"
        "              resample the raw input with the resulting field — same place in\n"
        "              the pipeline as 'filter', but the cut is made in DESIGN space\n"
        "              instead of frequency space. Costs ONE degree of freedom per\n"
        "              regressor rather than two per notched line: on a real 5-condition\n"
        "              18s-block run the notch took 43 bins = 86 DoF where the design\n"
        "              spans 5. No periodicity requirement, so this is the only\n"
        "              estimator-side option for a JITTERED or broadband design.\n"
        "              D adds that many time derivatives of every regressor (1 = the\n"
        "              temporal derivative, absorbing a few hundred ms of latency\n"
        "              mismatch; 2 adds curvature) at one more DoF per regressor each.\n"
        "              WHAT IT DOES NOT DO: only the part of the response the canonical\n"
        "              shape explains is removed, so latency/width mismatch leaves task\n"
        "              variance behind — and a contamination bad enough to matter also\n"
        "              distorts the very fit being projected out, leaving a share of the\n"
        "              artifact proportional to how bad the problem was. A mitigation,\n"
        "              not a proof: read the enrichment diagnostic afterwards.\n\n"
        "  ica[:N]     DECOMPOSE the field into independent components and PROJECT the\n"
        "              task-loaded ones out of the FULL-RANK field. Rejection is\n"
        "              implied — that is the whole operation. Bare 'ica' SWEEPS for the\n"
        "              rank (it has an interior optimum: 20 components missed the task\n"
        "              source, 60 found it, the full 119 over-split it again); ica:N\n"
        "              or ica:0.F fixes it.\n"
        "              TWO criteria, and a component failing EITHER is dropped:\n"
        "                SPATIAL   — its weights are >E-fold concentrated on activated\n"
        "                            tissue (-reject E, default 2.0). No null needed:\n"
        "                            1.0 is 'spread like the brain' by construction.\n"
        "                            Blind to a task-locked component driving FEW\n"
        "                            voxels, whose energy lives elsewhere.\n"
        "                TEMPORAL  — the design explains its TIME COURSE better than\n"
        "                            its own phase-randomised surrogates do (omnibus\n"
        "                            R² on the whole design, familywise-corrected\n"
        "                            across components; -reject_surrogates sets N).\n"
        "                            This is what catches the sparse case.\n"
        "              The temporal test MEASURES its own effective DoF and DECLINES\n"
        "              when it has no power, saying so — a component whose own spectrum\n"
        "              coincides with the design's can fit it by accident. Measured:\n"
        "              broadband components vs a periodic block design give ~195 DoF\n"
        "              (usable), narrowband ones at that frequency give ~5 (declines).\n"
        "              Multi-echo: ONE decomposition on the shared field, projected per\n"
        "              echo — exact, since the projection is linear in the field.\n\n"
        "  field       REMOVE the task-locked part of the field, keeping drift and everything "
        "else, and derive EVERY output from the cleaned field — warp, corrected series, "
        "flow maps, PCs, movie. The diagnostic above still measures the ORIGINAL field "
        "(measuring the fix's own output would always say 'no task'), and the part that "
        "was removed is written as {prefix}_flow_*_taskpart so nothing is hidden. "
        "Polynomials go into the fit but NOT the subtraction — a slowly drifting "
        "displacement is real residual motion, and the warp PCs routinely carry a "
        "poly-like component that IS that motion. The corrected series is re-resampled "
        "from the RAW input, never from the already-corrected one. Not wired for the "
        "multi-echo path (one shared field scaled per echo).",
    )
    task.add_argument(
        "-task_thresh",
        "-task-thresh",
        type=float,
        default=None,
        metavar="R",
        help="Absolute cut on the DATA's full-model R that defines 'where the task is'. "
        "The headline number is then how much of the FIELD's task-locked displacement "
        "falls inside that mask, against the share of voxels it occupies — 1.0x means "
        "the field's task coupling is spread like the brain and has nothing to do with "
        "where the task is. Default: use -task_top_frac instead.",
    )
    task.add_argument(
        "-task_top_frac",
        "-task-top-frac",
        type=float,
        default=0.1,
        metavar="FRAC",
        help="Fraction of voxels, ranked by the DATA's own FULL-MODEL R, that count as "
        "'where the data responds' — the stratum the report headlines and the verdict "
        "is judged on. A whole-brain median is mostly non-responding tissue and buries "
        "a real effect confined to active cortex. Default 0.1.",
    )

    out = p.add_argument_group("Outputs")
    out.add_argument("-no_warp", action="store_true", help="Skip the per-frame warp file.")
    out.add_argument(
        "-warp_format",
        "-warp-format",
        choices=["5d", "folder"],
        default="5d",
        help="Warp on-disk format: '5d' = one {prefix}_warp file (nx,ny,nz,T,3); "
        "'folder' = a {prefix}_warp/ directory of per-frame 4D files. Both are "
        "consumed by ffs_nwarp -nwarp. [default: %(default)s]",
    )
    out.add_argument("-no_corrected", action="store_true", help="Skip the corrected series.")
    out.add_argument(
        "-allow_neg",
        action="store_true",
        help="Keep negative values in the corrected series/mean. By default they are clamped "
        "to 0 (fMRI magnitude data is non-negative; wsinc5/lanczos resampling rings negative "
        "near sharp edges). Does not affect the signed flow/warp/PC outputs.",
    )
    out.add_argument(
        "-want_pcs",
        "-want-pcs",
        nargs="?",
        type=int,
        const=5,
        default=None,
        metavar="N",
        help="Also save the top-N temporal PCs of the warp as {prefix}_locomoco_pcs.1D — "
        "structured residual-motion regressors that are strong denoising nuisances (the "
        "same thing ffs_util_pcwarp extracts post-hoc, here in-line). Bare flag = 5 PCs; "
        "give a number for more/fewer. Default: off.\n"
        "On a two-axis run this is ONE basis fitted to both encode axes' fields "
        "concatenated, and the per-axis accounting is printed with it: what share of "
        "the warp's variance each axis holds, how much of each axis the shared basis "
        "explains, and what an axis-only basis would explain. The difference is the "
        "price of sharing at the N you asked for — which is where it matters, since a "
        "shared basis has to spend N components on the UNION of the two fields.\n"
        "With -events the task fit is then RE-RUN with these PCs carried in the model "
        "and written as {prefix}_taskfit_data_after_wpcs, so one run shows the "
        "correction's effect on the response and the regressors' effect on it in the "
        "same units. |r| rising while the amplitude holds is the components removing "
        "noise; an amplitude that falls with them is task variance being spent on the "
        "nuisance columns. The dof they cost goes into that map's fico ORT count.",
    )
    out.add_argument(
        "-pcs_per_axis",
        "-pcs-per-axis",
        action="store_true",
        help="Fit -want_pcs SEPARATELY per encode axis: {prefix}_locomoco_pcs_pe1.1D "
        "and _pe2.1D, N components each, instead of one shared {prefix}_locomoco_pcs.1D. "
        "Right when the two fields are driven by different things — the primary PE "
        "field is smooth and largely respiratory, the partition field is local and "
        "patchy — and the shared basis is measurably spending its budget on their "
        "union. Read the balance lines the shared run prints before reaching for this: "
        "it DOUBLES the regressor count, which is real GLM degrees of freedom, so the "
        "honest comparison is against the same total budget (2N shared vs N+N).\n"
        "SCOPE: the -want_pcs regressors and -detask ica. ICA is the case where "
        "separating matters most: FastICA whitens on a PCA reduction allocated by "
        "POOLED variance, so pooling lets the louder axis take most of the retained "
        "components and leaves ICA hunting for sources in a space that barely contains "
        "the other one. Per axis, each gets its own whitening, rank and components — "
        "and its own familywise correction, so the two runs together test twice as "
        "many components at the same per-family alpha.\n"
        "-warp_recon pcs and -write_pc_maps stay pooled: their rejection is already "
        "per component PER AXIS (a component can be dropped on one axis and kept on "
        "the other), so a shared basis barely constrains them.",
    )
    out.add_argument(
        "-save_mean",
        "-save-mean",
        action="store_true",
        help="Also write the temporal mean of the corrected series "
        "({prefix}_locomoco_mean), e.g. for use as a registration target. "
        "Independent of -no_corrected.",
    )
    out.add_argument(
        "-save_max",
        "-save-max",
        dest="save_max",
        action="store_true",
        help="Also write the temporal MAX of the corrected series "
        "({prefix}_locomoco_max): motion carries edge voxels out of the FoV, where "
        "the resampler leaves 0, so the max is the union of everything ever imaged "
        "— a fuller alignment target than the mean, which dims those edges.",
    )
    out.add_argument(
        "-save_min",
        "-save-min",
        dest="save_min",
        action="store_true",
        help="Also write the temporal MIN of the corrected series "
        "({prefix}_locomoco_min): 0 wherever ANY volume lost the voxel, so >0 is "
        "exactly the region with complete data at every timepoint.",
    )
    out.add_argument(
        "-save_median",
        dest="save_median",
        action="store_true",
        help="Also write the temporal MEDIAN of the corrected series "
        "({prefix}_locomoco_median): like the mean, but a few spiking or badly "
        "corrected volumes do not move it.",
    )
    out.add_argument(
        "-save_first_last",
        "-save-first-last",
        dest="save_first_last",
        action="store_true",
        help="Save the first & last corrected volumes as one switchable file "
        "({prefix}_locomoco_firstlast) — flip between them in a viewer to see how "
        "well the correction worked.",
    )
    out.add_argument(
        "-save_first_last_diff",
        "-save-first-last-diff",
        dest="save_first_last_diff",
        action="store_true",
        help="Like -save_first_last but the file also carries a third volume, the "
        "difference (last - first): {prefix}_locomoco_firstlastdiff. The signed "
        "difference is kept un-clamped.",
    )
    out.add_argument(
        "-save_tsnr",
        "-save-tsnr",
        dest="save_tsnr",
        action="store_true",
        help="Save a temporal-SNR map (temporal mean / temporal std) of the "
        "corrected series ({prefix}_locomoco_tsnr) — a QC map of where the "
        "correction left clean signal.",
    )
    out.add_argument(
        "-save_echo_corr",
        "-save-echo-corr",
        dest="save_echo_corr",
        action="store_true",
        help="[multi-echo, QC] Write {prefix}_echocorr: per echo pair, the voxelwise\n"
        "inter-echo r over time on the input (_orig), on the output, and the change\n"
        "(_delta). For eyeballing. Motion is shared across echoes, so removing it can\n"
        "LOWER this r -- a drop is not by itself damage. Standalone: ffs_util_tcorr.",
    )
    out.add_argument(
        "-save_initial",
        "-save-initial",
        dest="save_initial",
        action="store_true",
        help="Also emit the requested QC files (first/last, diff, tSNR) for the "
        "ORIGINAL uncorrected data ({prefix}_orig_firstlast, {prefix}_orig_tsnr), "
        "for a before/after comparison. Defaults to plain first/last when no other "
        "QC flag is given.",
    )
    out.add_argument(
        "-save_confidence",
        "-save-confidence",
        action="store_true",
        help="[xcorr] Also write the searchlight confidence map "
        "({prefix}_locomoco_confidence, 4-D) — per-voxel peak quality × prominence, the "
        "weight the field-regularizer (-reg_sigma) trusts. High where the shift is "
        "well-determined, ~0 in dropout/noise. A diagnostic for where the warp is real.",
    )
    out.add_argument(
        "-save_corr_curve",
        "-save-corr-curve",
        nargs="?",
        type=int,
        const=-1,
        default=None,
        metavar="FRAME",
        help="[xcorr] Also write the full per-voxel correlation-vs-offset "
        "SEARCH LANDSCAPE for one frame ({prefix}_locomoco_corrcurve, 4-D: x,y,z,offset). "
        "The 4th axis is the trial shift from -max_shift to +max_shift (step -xcorr_step); "
        "scrub it like a timeseries to see each voxel's correlation curve and judge whether "
        "the peak is clean/unimodal. Bare flag = middle frame; give a frame index to pick. "
        "The offsets are printed and written to {prefix}_locomoco_corrcurve_offsets.1D.",
    )
    out.add_argument("-no_movie", action="store_true", help="Skip the flow movie.")
    out.add_argument(
        "-no_flow",
        action="store_true",
        help="Skip the 4-D signed PE flow map (voxels; sign = direction).",
    )
    out.add_argument(
        "-movie_format",
        default=None,
        choices=("gif", "mp4"),
        help="Flow-movie container. Default: mp4 if a system ffmpeg is on PATH "
        "(small h264), else gif.",
    )
    out.add_argument("-fps", type=int, default=10, help="Flow-movie frame rate.")
    out.add_argument(
        "-flow_max",
        type=float,
        default=None,
        metavar="VOX",
        help="Fix the magnitude→color scaling (voxels); default = 99th percentile.",
    )

    hw = p.add_argument_group("Hardware")
    add_device_arg(
        hw,
        extra="On Apple Silicon, auto prefers CPU for small single-axis 2-D flow jobs "
        "and Metal for larger ones.",
    )
    add_batch_args(
        p,
        tool="ffs_locomoco",
        what="residual-motion estimates",
        example="-input run1.nii.gz -prefix nlmoco_run1.nii.gz -pe_dir y",
        skip_note="-prefix (its _warp and any -save_mean/-save_max/-save_min/-save_median images)",
    )
    return p


# Presets bump the levers that helped on spatially-varying (local stretch/squish)
# field tests: bicubic warp (better for flow, neutral elsewhere), more convergence
# iterations, reference-refinement rounds, and denser search.
# Effort knobs default to None so "not given" is told apart from "given the default
# value": a preset fills only what the user left unset (a typed `-refine 1` beside
# -superhard stays 1), and list-valued knobs (-levels, -xcorr_step) compare like any
# other -- comparing [3] against 3 used to mean a preset never set them.
_PRESET_DEFAULTS = {
    "iters": 8,
    "levels": [3],
    "stride": 8,
    "xcorr_step": [0.5],
    "refine": 1,
}
_PRESETS = {
    "workhard": {
        "levels": [4],
        "stride": 4,
        "xcorr_step": [0.25],
    },
    "superhard": {
        "iters": 16,
        "levels": [5],
        "stride": 2,
        "xcorr_step": [0.25],
        "refine": 3,
    },
}


def _slice_flow_device(
    device: torch.device, requested: str | None, shape: tuple[int, ...], slice_axis: int
) -> torch.device:
    """Static 2-D flow batches all frames of one slice per solver call."""
    from fastfuncstuff.utils import cpu_if_mps

    if requested and requested.lower() != "auto":
        return device
    # Stay below the smallest measured tie and keep Metal on thread-limited jobs.
    batch = math.prod(n for axis, n in enumerate(shape) if axis != slice_axis)
    if batch <= 64 * 64 * 12 and torch.get_num_threads() >= 10:
        return cpu_if_mps(device, "locomoco_small_slice")
    return device


def _resolve_warp_interp(requested: str, *, rotaware: bool) -> str:
    """Resolve the CLI's geometry-aware high-fidelity default."""
    if requested != "auto":
        return requested
    return "bicubic" if rotaware else "lanczos"


def _warp_kernel_label(interp: str, radius: int, *, rotaware: bool = False) -> str:
    """User-facing name for the actual correction resampler."""
    if rotaware and interp != "bilinear":
        # A general 3-D displacement: AFNI's separable kernels, not the PE shifters.
        return {"bicubic": "cubic", "lanczos": "wsinc5"}[interp] + " (3-D)"
    return f"Lanczos-{radius}" if interp == "lanczos" else interp


def _apply_preset(args) -> str | None:
    """Resolve the effort knobs: what the user typed wins, then -workhard/-superhard,
    then the default. Every knob is concrete afterwards (idempotent; run once per run).
    Returns the preset name (or None)."""
    name = "superhard" if args.superhard else "workhard" if args.workhard else None
    preset = _PRESETS[name] if name else {}
    for knob, default in _PRESET_DEFAULTS.items():
        if getattr(args, knob, None) is None:
            setattr(args, knob, preset.get(knob, default))
    return name


def _resolve_tr(args, img) -> float | None:
    """TR for the task design: -tr wins, else the header's TR (pixdim[4] in its unit).

    Returns None (with a message) rather than guessing — a wrong TR misaligns every
    block, and the failure is silent in the worst way: the design still builds, still
    fits, and reports "no coupling".

    An implausible header value is REFUSED rather than used. Plenty of real EPI headers
    carry a pixdim[4] in the wrong units or left at a slice time (0.0534 on the run that
    exposed this), which would make a 120-frame run 6.4 seconds long and push every
    event past the end of it.
    """
    if args.tr is not None:
        return float(args.tr)
    tr = header_tr(img) or 0.0

    def _refuse(why: str) -> None:
        print(f"  ⚠️  task coupling skipped: {why}")
        if args.detask_field:
            # Never let a requested FIX vanish quietly just because the diagnostic
            # could not run — the outputs would silently be the uncleaned field.
            print("  ⚠️  -detask NOT applied — the outputs below are the ORIGINAL field.")

    if tr <= 0:
        _refuse("no TR in the header — pass -tr SEC.")
        return None
    if not 0.1 <= tr <= 20.0:
        _refuse(
            f"header TR is {tr:g}s, which is not a plausible fMRI TR (expected "
            "0.1-20 s). 3-D EPI often puts the shot time in pixdim[4] rather than the "
            "volume TR — pass -tr SEC explicitly."
        )
        return None
    return tr


def parse_ref_mode(ref: str) -> tuple[bool, str, str]:
    """Split ``-ref`` into ``(paired?, within-reference statistic, display label)``.

    ``-ref`` names two independent things: WHICH frames form a reference, and WHAT
    statistic reduces them. ``paired[_mean|_median]`` follows the compound-name shape
    the progressive ``first_mean`` / ``first_median`` modes already established, so the
    CLI stays one flag while the library keeps taking a plain ``ref_mode`` alongside an
    orthogonal ``paired_bins``.

    The label is returned separately because every banner must keep the name the user
    typed: reporting the split-off statistic as ``ref=median`` would hide that the run
    was paired at all.

    There is deliberately no ``paired_max``. A temporal max fills FoV dropout across a
    whole run; over one bin's ~15 frames it is a noise envelope, not a template.
    """
    paired = ref.startswith("paired")
    if not paired:
        return False, ref, ref
    return True, ("median" if ref.endswith("_median") else "mean"), ref


def _paired_bins_for(args, n_timepoints: int, tr: float, device):
    """Per-frame task-state bins for ``-ref paired``, or None with a printed reason.

    Built BEFORE the estimation, because the bins choose the reference each frame is
    registered against — unlike the diagnostic, which only reads the field afterwards.
    """
    from fastfuncstuff.design.binning import design_state_bins, format_bin_report

    design, labels = task_design_from_events(args, n_timepoints, tr, device)
    bin_of, info = design_state_bins(
        design,
        bin_width=args.task_bin_width,
        n_bins=args.task_bins,
        min_frames=args.task_min_frames,
    )
    print(format_bin_report(info, labels))
    if info["n_bins"] < 2:
        print(
            "  ⚠️  -ref paired: every frame landed in ONE bin, which is just the plain "
            "reference. Widen the design or lower -task_bin_width."
        )
        return None
    return bin_of


def parse_detask(value):
    """``-detask`` MODE -> ``(clean_field, notch_widen, fit_deriv)``.

    ``None`` -> (False, None, None); ``field`` -> (True, None, None); ``filter`` /
    ``filter:N`` -> (False, N, None); ``fit`` / ``fit:D`` -> (False, None, D). The
    modes are alternatives, not a pipeline: both estimator-side cuts (filter, fit)
    remove the task before the estimator runs, so there is nothing left for the field
    projection to take out, and running two would only spend the degrees of freedom
    twice.
    """
    if value is None:
        return False, None, None
    text = str(value).strip().lower()
    if text == "field":
        return True, None, None
    if text == "ica" or text.startswith("ica:"):
        # Validated here so a bad rank fails at parse time alongside the other modes;
        # the spec itself is re-read by parse_detask_ica where it is used.
        parse_detask_ica(text)
        return False, None, None
    if text == "filter":
        return False, 0, None
    if text.startswith("filter:"):
        tail = text.split(":", 1)[1]
        try:
            widen = int(tail)
        except ValueError:
            raise ValueError(
                f"-detask filter:N needs an integer widening in bins, got {tail!r}"
            ) from None
        if widen < 0:
            raise ValueError(f"-detask filter:N needs N >= 0, got {widen}")
        return False, widen, None
    if text == "fit":
        return False, None, 0
    if text.startswith("fit:"):
        tail = text.split(":", 1)[1]
        try:
            deriv = int(tail)
        except ValueError:
            raise ValueError(
                f"-detask fit:D needs an integer derivative count, got {tail!r}"
            ) from None
        if deriv < 0:
            raise ValueError(f"-detask fit:D needs D >= 0, got {deriv}")
        return False, None, deriv
    raise ValueError(
        f"-detask MODE must be 'field', 'filter[:N]', 'fit[:D]' or 'ica[:N]', got {value!r}"
    )


def parse_detask_ica(value):
    """``-detask ica`` SPEC -> ``(n_components, variance_fraction)`` or ``("sweep", None)``.

    Lives beside :func:`parse_detask` rather than inside it because the ICA mode is the
    only one whose parameter is a RANK, and the rank has an interior optimum: measured,
    20 components missed the task source (1.75x enrichment), 60 found it (2.79x), and
    the full 119 over-split it back down (2.27x). Bare ``ica`` therefore SEARCHES for
    the rank instead of guessing one -- a variance fraction was the original default
    and is a bad one, resolving to 105 of 119 components on a real run, deep in the
    over-splitting regime.
    """
    text = str(value).strip().lower()
    _, _, tail = text.partition(":")
    if tail in ("", "sweep", "all"):
        return "sweep", None
    try:
        num = float(tail)
    except ValueError:
        raise ValueError(
            f"-detask ica:N needs an integer rank, a variance fraction below 1, or "
            f"'sweep', got {tail!r}"
        ) from None
    if num <= 0:
        raise ValueError(f"-detask ica:N needs a positive value, got {tail!r}")
    if num < 1:
        return None, num
    if float(num).is_integer():
        return int(num), None
    raise ValueError(f"-detask ica:N needs an integer rank or a fraction, got {tail!r}")


def _detask_pre_estimation(args) -> bool:
    """Is a mode active that changes what the ESTIMATOR is shown (rather than the field)?

    Both ``filter`` and ``fit`` cut the task out of the images before the solve, so
    every site that re-derives the corrected series from the untouched input has to
    fire for either of them. Keeping the test in one place is what stops a third mode
    from being wired into three of the four gates.
    """
    return args.detask_widen is not None or args.detask_fit is not None


def _detask_mode_name(args) -> str:
    """Which estimator-side mode is active, for messages that must name it."""
    return "fit" if args.detask_fit is not None else "filter"


def _qwarp_sees_cut(args) -> bool:
    """Does the qwarp stage register the task-cut frames (the default under -detask)?"""
    return _detask_pre_estimation(args) and not args.qwarp_uncut


def _qwarp_detask_note(args) -> str:
    """One banner line saying which frames the qwarp stage registers."""
    if _qwarp_sees_cut(args):
        return "   🔇 qwarp registers the same task-cut frames (-qwarp_uncut to opt out)."
    return "   ⚠️  -qwarp_uncut: the qwarp stage registers UNCUT intensities."


def _pe_axis_name(label: str, axis: int, args) -> str:
    """``pe1 (primary PE AP, axis 1)`` — the filename stem first, then what it means.

    Every task-coupling number is reported twice, once per encode axis, and the two
    blocks used to be headed "PE displacement" and "partition displacement" with the
    ``pe1``/``pe2`` suffix that names the files on disk appearing nowhere. Lead with
    the suffix so a block and a ``_taskr_pe2.nii.gz`` are obviously the same thing.
    """
    letter = "xyz"[axis] if 0 <= axis < 3 else "?"
    # A -pe_dir2-only run still labels its single field "pe1" (pe_displacements has no
    # second axis to report), but that field IS the partition -- the same case the
    # setup path handles by resolving pe_axis from pe_dir2. Calling it "primary PE"
    # here would name it the one thing it is not.
    partition_only = not args.pe_dir and args.pe_dir2 is not None
    if label == "pe1" and not partition_only:
        direction = args.pe_dir[0] if args.pe_dir else None
        kind = "primary PE"
    else:
        direction = args.pe_dir2 or (
            args.pe_dir[1] if args.pe_dir and len(args.pe_dir) > 1 else None
        )
        kind = "partition"
    dir_txt = f" {direction}" if direction else ""
    return f"{label} ({kind}{dir_txt}, axis {axis} = {letter})"


def _write_task_diagnostics(result, data, stem, ext, affine, args, tr):
    """Measure how task-locked the estimated field is, and whether that is BOLD.

    The statistic, the null and the strata are explained in
    :mod:`fastfuncstuff.stats.task_coupling`. Shared by the single- and multi-echo
    paths: both expose ``pe_displacements()``, so each encode axis is scored on its
    own — the primary-PE and partition fields can be contaminated to different
    degrees and one pooled number would hide it.
    """
    import numpy as np
    import torch

    from fastfuncstuff.processing.locomoco import _brain_mask_from
    from fastfuncstuff.stats.task_coupling import (
        co_location,
        contamination_slope,
        default_polort,
        enrichment_curve,
        format_task_coupling_report,
        pe_gradient,
        responding_mask,
        task_coupling,
        task_enrichment,
    )

    n_t = data.shape[3]
    design, labels = task_design_from_events(args, n_t, tr, torch.device("cpu"))
    polort = args.task_polort if args.task_polort is not None else default_polort(n_t, tr)
    print(
        f"  Task coupling: {len(labels)} condition(s) ({', '.join(labels)}), "
        f"TR {tr:g}s, polort {polort}"
    )

    series = torch.as_tensor(np.ascontiguousarray(data))
    reference = series.mean(dim=3)
    mask = _brain_mask_from(reference.abs())

    kwargs = dict(polort=polort, mask=mask, labels=labels)
    # The BOLD response itself, measured the same way — the reference the field's
    # coupling is compared AGAINST, and what defines "where the data responds".
    data_tc = task_coupling(series, design, **kwargs)
    # r_full, not the per-condition r: "where does the data respond to the TASK" is a
    # whole-model question, and the per-condition marginal r cannot answer it -- with
    # K conditions in a run the other K-1 responses stay in the residual and cap it.
    resp, quiet, cut = responding_mask(
        data_tc.r_full, mask, args.task_top_frac, thresh=args.task_thresh
    )
    how = "cut" if args.task_thresh is not None else f"top {args.task_top_frac * 100:.0f}%"
    print(
        f"  Active mask: {int(resp.sum())} voxels with data R > {cut:.3f} ({how}) "
        f"= {100 * int(resp.sum()) / max(1, int((mask > 0).sum())):.1f}% of the brain"
    )

    report: list[str] = []
    pending: list[tuple] = []
    for label, axis, field in result.pe_displacements():
        tc = task_coupling(field, design, **kwargs)
        coloc = co_location(tc.r_full, data_tc.r_full, mask)
        r_sum, q_sum = tc.summarize(resp), tc.summarize(quiet)
        name = _pe_axis_name(label, axis, args)
        # The gradient must be along THIS axis: a partition-direction displacement
        # produces an intensity change through the partition-direction gradient, and
        # using the primary-PE gradient for it would test the wrong relation.
        conds = r_sum.get("conditions") or []
        if not conds:
            raise ValueError("no voxel in the active mask carries temporal variance in the field")
        best_k = max(range(len(conds)), key=lambda k: conds[k]["abs_rj_median"])
        slope = contamination_slope(
            tc.beta, data_tc.beta, pe_gradient(reference, axis), resp, condition=best_k
        )
        enrich = task_enrichment(tc, resp, mask)
        curve = enrichment_curve(tc, resp, mask)
        report.append(
            format_task_coupling_report(
                tc,
                data_tc,
                coloc,
                units="voxels",
                label=name,
                responding=r_sum,
                quiet=q_sum,
                data_responding=data_tc.summarize(resp),
                top_frac=args.task_top_frac,
                slope=slope,
                enrichment=enrich,
                active_thresh=cut,
                curve=curve,
            )
        )
        best = r_sum["conditions"][best_k]
        tail = curve[-1] if curve else None
        tail_txt = (
            f"tail enrichment {tail['enrichment']:.2f}x of {tail['ceiling']:.0f}x "
            f"(field |r| > {tail['r_cut']:.2f})"
            if tail
            else f"enrichment {enrich['enrichment']:.2f}x"
        )
        # Each axis gets its own banner: the two findings lines per axis ran together
        # into one block, and pe1 vs pe2 is the first thing a reader is looking for.
        print_cli_subsection(name)
        print(
            f"  {tail_txt}, full-model R {r_sum['r_full_median']:.3f} med, "
            f"joint |r| {best['abs_rj_median']:.3f} med in the active mask "
            f"({best['label']}), kappa {slope['kappa']:+.3f}"
        )
        # The verdict sentence, and only that. The full stratum table goes to the .txt:
        # it was echoed here in full for every axis, which buried the one line that
        # actually says what to do.
        print(f"  {report[-1].rstrip().splitlines()[-1].strip()}")
        # One 4-D file per axis, conditions on the 4th axis — a viewer scrubs the
        # conditions, and one file per condition would flood the output directory.
        # Queued, not written here: the findings above are what a reader scans, and
        # interleaving file names between them is what made this block unreadable.
        pending += [
            (f"{stem}_taskr_{label}{ext}", tc, labels, polort),
            (f"{stem}_taskrms_{label}{ext}", tc.task_rms, [f"{label} task rms (vox)"], None),
        ]

    Path(f"{stem}_locomoco_taskcoupling.txt").write_text(("\n" + "-" * 70 + "\n\n").join(report))
    print()
    for path, arr, brick_labels, stat_polort in pending:
        if stat_polort is None:  # the rms map: map units, no stat to attach
            save_labelled_map(path, arr, brick_labels, affine)
        else:
            save_task_map(path, arr, brick_labels, affine, n_ort=stat_polort + 1, n_t=n_t)
    # The data side: the task response as it stands BEFORE any correction, as one
    # bucket of alternating amplitude and stat. `r` says where the response is, the PSC
    # beta says how big it is, and the amplitude is the half that moves when a
    # contaminated field drags a responding voxel toward the mean or blurs it.
    psc_before = psc_betas(data_tc, design, reference, mask)
    save_task_fit(f"{stem}_taskfit_data{ext}", data_tc, psc_before, labels, affine, polort + 1, n_t)
    args._task_labels = labels
    # Everything the data-side "after" needs, so it can run at the point the corrected
    # series already exists rather than paying for a second 4-D warp to get one.
    args._task_after = {
        "design": design,
        "polort": polort,
        "resp": resp,
        "mask": mask,
        "labels": labels,
        "before": data_tc,
        "before_psc": psc_before,
        "reference": reference,
        "affine": affine,
        "ext": ext,
    }
    return design, polort, resp, mask


def _pc_task_correlation(components, design, polort) -> float:
    """|corr| of the top temporal PC of the field with the drift-residualized task.

    The number that says whether the nuisance regressors are safe to use. Measured
    against the DETRENDED regressor because the GLM these PCs enter carries
    polynomials too, so the slow component the task shares with drift is not the
    task's to claim.
    """
    import torch

    from fastfuncstuff.glm.core import construct_polynomial_matrix
    from fastfuncstuff.stats.task_coupling import _orthonormal_basis

    n_t = components[0][1].shape[-1]
    m = torch.cat([c.reshape(-1, n_t) for _, c in components], dim=0).double()
    m = m - m.mean(dim=1, keepdim=True)
    keep = m.norm(dim=1) > 0
    if not bool(keep.any()):
        return 0.0
    pc = plinalg.svd(m[keep], full_matrices=False)[2][0]
    q_n = _orthonormal_basis(
        construct_polynomial_matrix(n_t, polort, device=pc.device, dtype=torch.float64)
    )
    x = torch.as_tensor(design, dtype=torch.float64)[:, 0]
    x = x - q_n @ (q_n.T @ x)
    denom = float(pc.norm() * x.norm())
    return abs(float(pc.dot(x) / denom)) if denom > 0 else 0.0


def parse_warp_recon(value):
    """``-warp_recon`` SPEC -> ``(count, variance_fraction, method)``.

    ``pcs`` keeps every principal component (exact), ``pcs:N`` the top N, ``pcs:0.8``
    however many reach 80% of the variance. ``ica`` runs FastICA over a PCA reduction
    that defaults to 95% of the variance, ``ica:N`` / ``ica:0.F`` set that rank
    explicitly.

    A value below 1 is read as a FRACTION, which is unambiguous because a count below
    1 is meaningless, and it is the more portable request -- the number of components
    worth keeping is a property of the run, not a constant.
    """
    if value is None:
        return None, None, None
    text = str(value).strip().lower()
    method, _, tail = text.partition(":")
    if method == "ica":
        raise ValueError(
            "-warp_recon ica moved to '-detask ica' (rejection implied). -warp_recon "
            "reconstructs from principal components; ICA never reconstructed at all — "
            "it PROJECTS the task-loaded time courses out of the full-rank field, "
            "which is a de-tasking operation and belongs with the other three."
        )
    if method != "pcs":
        raise ValueError(f"-warp_recon SPEC must start with 'pcs', got {value!r}")
    # ICA has no natural "all": it needs a rank to reduce to, and the full rank
    # over-splits (measured: 60 components found the task source, 119 lost it again).
    if tail == "sweep":
        raise ValueError("-warp_recon sweep is only defined for -detask ica")
    if tail in ("", "all"):
        return None, None, method
    try:
        num = float(tail)
    except ValueError:
        raise ValueError(
            f"-warp_recon {method}:N needs an integer, a variance fraction below 1, or "
            f"'all', got {tail!r}"
        ) from None
    if num <= 0:
        raise ValueError(f"-warp_recon {method}:N needs a positive value, got {tail!r}")
    if num < 1:
        return None, num, method
    if float(num).is_integer():
        return int(num), None, method
    raise ValueError(
        f"-warp_recon {method}:{tail} is ambiguous: below 1 is a variance fraction, "
        "1 or more must be a whole number of components."
    )


def _free_device_cache(device) -> None:
    """Hand the caching allocator's unused blocks back before a large allocation.

    Freeing a tensor returns it to PyTorch's pool, not to the driver, so a later
    allocation of a DIFFERENT size can still fail with plenty nominally free. The warp
    decomposition and the projection that follows are both whole-field sized, which is
    exactly the case where this matters -- see [[VRAM debugging]].
    """
    if device is not None and getattr(device, "type", None) == "cuda":
        torch.cuda.empty_cache()


def _report_vram(device, where: str) -> None:
    """One line of device memory, so an OOM can be attributed rather than guessed at."""
    if device is None or getattr(device, "type", None) != "cuda":
        return
    free_b, total_b = torch.cuda.mem_get_info(device)
    gb = 1024.0**3
    print(
        f"  VRAM {where}: {(total_b - free_b) / gb:.1f} GB used of {total_b / gb:.1f} GB "
        f"({free_b / gb:.1f} GB free; torch reserves "
        f"{torch.cuda.memory_reserved(device) / gb:.1f} GB)"
    )


def _ica_rank_sweep(comps, resp, mask, ranks, device):
    """Best ICA rank by peak task enrichment — the rank is not guessable a priori.

    Measured on one real field: 20 components missed the task source entirely (1.75x),
    60 found it (2.79x), 105 and 119 lost it again to over-splitting (1.42x, 2.27x).
    There is an interior optimum and no variance rule locates it -- 95% of the variance
    landed on 105, deep in the failing regime -- so it is searched for instead.

    Coarse grid then a local refine rather than a trisection: the criterion is not
    guaranteed unimodal, and one ICA fit is seconds, so a grid that cannot be fooled is
    cheaper than a bisection that can.

    The grid is weighted toward LOW ranks and self-extends when the winner lands on an
    edge. An argmax on the boundary means the optimum was never searched, not that the
    boundary is optimal -- seen on a real run, where the old 0.15 floor (rank 33) won
    outright with enrichment falling monotonically above it.

    A bias worth knowing when reading the numbers. ``peak`` is a MAX over the k
    components, so a larger k gets more draws and is favoured by chance alone -- the
    criterion is biased UPWARD in rank. So a sweep in which enrichment *falls* with rank
    is stronger evidence for a low optimum than it looks, because the bias points the
    other way. It also means peak enrichment is not comparable across ranks in absolute
    terms; it is used to rank candidates, not to quantify contamination. The enrichment
    reported in the diagnostic, which is computed on the field rather than on a
    max-over-components, is the number to quote.
    """
    from fastfuncstuff.processing.locomoco import warp_ica_basis
    from fastfuncstuff.stats.task_coupling import map_enrichment

    def score(rank):
        got = warp_ica_basis(comps, n_components=rank, pca_components=rank, device=device)
        # Each fit builds TWO (T, S) copies of the whole field on the device -- 5.2 GB
        # at 160x160x114x225 in float32 -- and the returned basis/loadings are already
        # on the CPU. Without this the caching allocator holds every rank's working set
        # until the process exits, and the sweep alone can fill a 16 GB card.
        _free_device_cache(device)
        if got is None:
            return 0.0, None
        basis, loadings, means, var = got
        k = basis.shape[1]
        peak = max(
            map_enrichment(load[..., i], resp, mask)["enrichment"]
            for _ax, load in loadings
            for i in range(k)
        )
        return peak, (basis, loadings, means, var)

    seen: dict[int, float] = {}
    best_rank, best_peak, best_got = ranks[0], -1.0, None

    def _try(rank, tag=""):
        nonlocal best_rank, best_peak, best_got
        if rank in seen or rank < 2:
            return
        peak, got = score(rank)
        seen[rank] = peak
        print(f"    rank {rank:4d}: peak enrichment {peak:.2f}x{tag}")
        if peak > best_peak:
            best_rank, best_peak, best_got = rank, peak, got

    for rank in ranks:
        _try(rank)

    # An argmax on the EDGE of the grid means the grid is wrong, not that the edge is
    # optimal -- the optimum is outside what was searched. Extend outward until the
    # winner is interior or the bound is reached. Measured on a real run this mattered:
    # the grid floor (rank 33 of a 0.15-0.8 span) won outright with enrichment falling
    # monotonically above it, so the true optimum was never in the search at all.
    #
    # Extending DOWN is nearly free -- a low-rank ICA is the fastest fit and the
    # smallest allocation -- which is the other reason not to just widen the fixed grid
    # and pay for the high ranks that were already losing.
    for _ in range(5):
        order = sorted(seen)
        if best_rank == order[0] and best_rank > 2:
            cand = max(2, best_rank // 2)
        elif best_rank == order[-1] and best_rank < ranks[-1]:
            cand = min(ranks[-1], best_rank + max(1, best_rank - order[-2]))
        else:
            break
        if cand in seen:
            break
        _try(cand, "  (edge)")

    # One refine pass halfway to each neighbour of the winner.
    order = sorted(seen)
    i = order.index(best_rank)
    refine = []
    if i > 0:
        refine.append((order[i - 1] + best_rank) // 2)
    if i < len(order) - 1:
        refine.append((best_rank + order[i + 1]) // 2)
    for rank in refine:
        _try(rank, "  (refine)")
    edge = " — AT THE GRID EDGE, treat as a lower bound" if best_rank == min(seen) else ""
    print(f"    → rank {best_rank} wins at {best_peak:.2f}x{edge}")
    return best_rank, best_got


def _write_task_after(result, design, polort, resp, mask, stem, ext, affine, args):
    """Re-measure task coupling on the FIXED field and write the after maps.

    The diagnostic above deliberately measures the field AS ESTIMATED -- scoring the
    fix's own output would always report success. But that leaves nothing to compare
    against, so the same measurement is repeated on the cleaned field and written with
    an ``_after`` suffix. Two ``_taskr`` maps of the same run, before and after, are
    what actually answer "did it work".
    """
    from fastfuncstuff.stats.task_coupling import (
        enrichment_curve,
        task_coupling,
        task_enrichment,
    )

    print_cli_subsection("TASK COUPLING AFTER THE FIX")
    pending: list[tuple] = []
    for label, axis, field in result.pe_displacements():
        name = _pe_axis_name(label, axis, args)
        tc = task_coupling(field, design, polort=polort, mask=mask, labels=args._task_labels)
        summary = tc.summarize(resp)
        curve = enrichment_curve(tc, resp, mask)
        tail = curve[-1] if curve else None
        best = max(summary["conditions"], key=lambda c: c["abs_rj_median"])
        tail_txt = (
            f"tail enrichment {tail['enrichment']:.2f}x of {tail['ceiling']:.0f}x"
            if tail
            else f"enrichment {task_enrichment(tc, resp, mask)['enrichment']:.2f}x"
        )
        print_cli_subsection(name)
        print(
            f"  {tail_txt}, full-model R {summary['r_full_median']:.3f} med, "
            f"joint |r| {best['abs_rj_median']:.3f} med in the active mask"
        )
        pending.append((f"{stem}_taskr_{label}_after{ext}", tc))
    print()
    n_t = int(np.asarray(design).shape[0])
    for path, arr in pending:
        save_task_map(path, arr, args._task_labels, affine, n_ort=polort + 1, n_t=n_t)


def _write_data_task_after(corrected, stem, args, pc_scores=None, pc_note=""):
    """Re-measure the task fit on the CORRECTED DATA, before/after.

    The field-side ``_after`` above answers "did the fix clean the field". This measures
    what the whole correction did to the task response itself. It runs whenever
    ``-events`` is given, with or without a fix: the comparison is a diagnostic either
    way, and it is how damage becomes visible rather than inferred.

    Both halves are reported because they are not redundant. A contaminated field drags
    responding voxels toward the mean and blurs; both cut the AMPLITUDE while ``|r|``
    can barely move. The maps are written as one paired bucket per state so the two can
    be compared voxel-wise, not just as the medians printed here.

    ``pc_scores`` adds a THIRD state: the same fit with the warp PCs carried in the
    model as nuisance regressors. Every other diagnostic here describes the regressors
    -- what share of the data they explain, how much they overlap the design -- and
    stops one step short of the thing a user actually wants to know, which is what
    happens to the response when they are used. This runs that model. ``|r|`` should
    RISE if the components are removing noise (less unexplained variance under the same
    task fit) while the amplitude holds; an amplitude that falls with them is task
    variance being spent on the nuisance columns. The dof they cost travels into the
    written map's ``fico`` ORT count, so AFNI does not credit this fit with the dof of
    one that spent nothing.
    """
    st = getattr(args, "_task_after", None)
    if st is None:
        return
    if corrected is None:
        print(
            "  ⚠️  task fit AFTER not measured: no corrected series was materialized "
            "(-no_corrected)."
        )
        return

    from fastfuncstuff.stats.task_coupling import task_coupling

    print_cli_subsection("TASK FIT BEFORE → AFTER (data, medians in the active mask)")
    ext, affine, resp = st["ext"], st["affine"], st["resp"]
    series = torch.as_tensor(np.ascontiguousarray(np.asarray(corrected))).float()
    after = task_coupling(
        series,
        st["design"],
        polort=st["polort"],
        mask=st["mask"],
        labels=st["labels"],
    )
    # PSC is referenced to the ORIGINAL mean, not the corrected one: a changed baseline
    # would move every percentage without any response having changed.
    psc_after = psc_betas(after, st["design"], st["reference"], st["mask"])
    psc_before = st["before_psc"]
    n_t = int(np.asarray(st["design"]).shape[0])

    sel = resp > 0
    for k, lb in enumerate(st["labels"]):
        r0 = st["before"].r[..., k][sel].abs()
        r1 = after.r[..., k][sel].abs()
        b0 = psc_before[..., k][sel].abs()
        b1 = psc_after[..., k][sel].abs()
        d_r = float(r1.median()) - float(r0.median())
        d_b = float(b1.median()) - float(b0.median())
        pct = 100.0 * d_b / float(b0.median()) if float(b0.median()) > 0 else 0.0
        print(
            f"  {lb}: |r| {float(r0.median()):.3f} → {float(r1.median()):.3f} "
            f"({d_r:+.3f}), amplitude {float(b0.median()):.3f} → "
            f"{float(b1.median()):.3f} %sig ({pct:+.1f}%)",
            flush=True,
        )
    save_task_fit(
        f"{stem}_taskfit_data_after{ext}",
        after,
        psc_after,
        st["labels"],
        affine,
        st["polort"] + 1,
        n_t,
    )
    if pc_scores is None:
        return

    n_pc = int(np.asarray(pc_scores).shape[1])
    with_pcs = task_coupling(
        series,
        st["design"],
        polort=st["polort"],
        mask=st["mask"],
        labels=st["labels"],
        nuisance=pc_scores,
    )
    psc_pcs = psc_betas(with_pcs, st["design"], st["reference"], st["mask"])
    print(f"  ...and with the {n_pc} warp PC(s){pc_note} carried in the model:")
    for k, lb in enumerate(st["labels"]):
        r1 = after.r[..., k][sel].abs()
        r2 = with_pcs.r[..., k][sel].abs()
        b1 = psc_after[..., k][sel].abs()
        b2 = psc_pcs[..., k][sel].abs()
        base = float(b1.median())
        pct = 100.0 * (float(b2.median()) - base) / base if base > 0 else 0.0
        print(
            f"  {lb}: |r| {float(r1.median()):.3f} → {float(r2.median()):.3f} "
            f"({float(r2.median()) - float(r1.median()):+.3f}), amplitude "
            f"{base:.3f} → {float(b2.median()):.3f} %sig ({pct:+.1f}%)",
            flush=True,
        )
    save_task_fit(
        f"{stem}_taskfit_data_after_wpcs{ext}",
        with_pcs,
        psc_pcs,
        st["labels"],
        affine,
        st["polort"] + 1 + n_pc,
        n_t,
    )


def _warp_recon_one(result, data, args, resp, mask, device, design, polort, comps, tag):
    """Rebuild the field from a warp decomposition, dropping task-loaded components.

    ``resp``/``mask`` come from the task diagnostic, so ``-reject`` inherits exactly the
    active mask the coupling report was computed on -- the alternative, a second
    threshold chosen here, would let the report and the fix disagree about where the
    task is.
    """
    import numpy as np

    from fastfuncstuff.processing.locomoco import (
        warp_ica_basis,
        warp_pc_basis,
        warp_project_out,
        warp_reconstruct,
    )
    from fastfuncstuff.stats.task_coupling import map_enrichment

    scan_only = bool(getattr(args, "_task_scan_only", False))
    if scan_only:
        # Measure only: the SAME decomposition and the same two criteria the fix uses,
        # so what is reported here is exactly what -detask ica would then act on. A
        # separate scoring path would let the report and the fix disagree.
        n_pcs, var_frac, method = args._task_scan_rank, None, "ica"
    elif args.detask_ica:
        n_pcs, var_frac = parse_detask_ica(args.detask)
        method = "ica"
    else:
        n_pcs, var_frac, method = parse_warp_recon(args.warp_recon)
    label_of = {ax: lbl for lbl, ax, _ in result.pe_displacements()}

    if method == "ica" and n_pcs == "sweep":
        if resp is None:
            print("  ⚠️  -detask ica sweep needs -events to score ranks; using 60.")
            n_pcs, got = 60, warp_ica_basis(comps, 60, 60, device=device)
        else:
            n_t = comps[0][1].shape[-1]
            top = max(4, n_t - 1)
            # Weighted toward LOW ranks: over-splitting is the failure mode that has
            # actually been observed (60 found the task source, 119 lost it), the
            # optimum has landed on the old 0.15 floor on real data, and a low-rank fit
            # is both the fastest and the smallest allocation. The edge-extension below
            # covers whatever this still misses.
            grid = sorted({max(2, int(top * f)) for f in (0.05, 0.1, 0.15, 0.3, 0.5, 0.75)})
            print_cli_subsection("ICA RANK SWEEP — peak task enrichment over components")
            n_pcs, got = _ica_rank_sweep(comps, resp, mask, grid, device)
    elif method == "ica":
        got = warp_ica_basis(
            comps,
            n_components=n_pcs,
            pca_components=n_pcs if var_frac is None else var_frac,
            device=device,
        )
    else:
        got = warp_pc_basis(comps, n_pcs=None if var_frac is not None else n_pcs, device=device)
    if got is None:
        print("  ⚠️  the warp is empty — nothing to decompose.")
        return result
    basis, loadings, means, var = got

    if method == "pcs" and var_frac is not None:
        # Cumulative over the FULL basis, so the fraction means what it says rather
        # than a fraction of some earlier truncation.
        n_pcs = int(torch.searchsorted(torch.cumsum(var, 0), float(var_frac)).item()) + 1
        n_pcs = max(1, min(n_pcs, basis.shape[1]))
        basis, var = basis[:, :n_pcs].contiguous(), var[:n_pcs]
        loadings = [(ax, load[..., :n_pcs].contiguous()) for ax, load in loadings]
        print(
            f"  -warp_recon pcs:{var_frac:g} → {n_pcs} component(s) reach "
            f"{float(var.sum()):.1%} of the variance"
        )
    k = basis.shape[1]
    _print_component_axis_share(loadings, label_of, method)

    # ── the TEMPORAL criterion, scored once on the SHARED basis ──────────────────
    # The time courses are shared across encode axes, so this is one test per
    # component, not one per component per axis. It complements the spatial score
    # rather than replacing it: an energy share cannot see a task-locked component
    # that drives few voxels (its energy lives elsewhere), and a temporal fit cannot
    # see a widespread component that is not time-locked. Either firing is enough.
    temporal = None
    reject_on = args.reject is not None or args.detask_ica or scan_only
    if reject_on and design is not None:
        from fastfuncstuff.stats.task_coupling import component_task_fit

        try:
            temporal = component_task_fit(
                basis, design, polort=polort, n_surrogates=args.reject_surrogates
            )
        except ValueError as exc:
            print(f"  ⚠️  temporal criterion unavailable: {exc}")
    if temporal is not None:
        if temporal["informative"]:
            print(
                f"  temporal criterion: {temporal['eff_dof']:.0f} effective DoF, a "
                f"component needs R²>{temporal['r2_needed']:.3f} to be flagged "
                f"(familywise α={temporal['alpha']:g} over {k} components, "
                f"{temporal['n_surrogates']} surrogates)"
            )
        else:
            # Saying WHY beats printing "none flagged", which a reader would take as
            # evidence of a clean field rather than an absent measurement.
            print(f"  ⚠️  temporal criterion declines: {temporal['uninformative_reason']}.")
            print("      The spatial criterion below is carrying the decision alone.")

    keep, dropped, best = {}, {}, 0.0
    temporal_bad = set(temporal["flagged"]) if temporal else set()
    for axis, load in loadings:
        idx = list(range(k))
        if reject_on and resp is not None:
            cut = args.reject if args.reject is not None else 2.0
            scores = [map_enrichment(load[..., i], resp, mask)["enrichment"] for i in range(k)]
            best = max(best, max(scores, default=0.0))
            bad = {i for i in range(k) if scores[i] > cut} | temporal_bad
            # In scan mode `dropped` means FLAGGED: the components are scored and
            # named, and every one of them stays in the field.
            idx = list(range(k)) if scan_only else [i for i in range(k) if i not in bad]
            dropped[axis] = [(i, scores[i]) for i in sorted(bad)]
        keep[axis] = idx

    # The tag names the axis when each is decomposed on its own; without it two
    # identical banners scroll past and the numbers under them look contradictory.
    where = f" [{tag.lstrip('_')}]" if tag else ""
    verb, nothing = ("flagged", "nothing flagged") if scan_only else ("dropped", "nothing dropped")
    if scan_only:
        head = f"WARP TASK SCAN{where} — ICA rank {k}, from the FULL-rank field (measure only)"
    elif method == "ica":
        head = f"WARP TASK REJECTION{where} — ICA rank {k}, from the FULL-rank field"
    else:
        span = f"top {k}" if n_pcs is not None else f"all {k}"
        head = f"WARP RECONSTRUCTION{where} — {span} principal components"
    print_cli_subsection(head)
    cut_txt = f"{args.reject:g}" if args.reject is not None else "2"
    for axis, _load in loadings:
        lbl = label_of.get(axis, f"axis{axis}")
        drops = dropped.get(axis, [])
        if not reject_on:
            print(f"  • {lbl}: {len(keep[axis])} of {k} components kept")
        elif drops:
            # WHICH criterion fired, per component. The two find different things, so
            # collapsing them into one count would hide the fact that (say) every drop
            # came from the temporal test and the spatial one saw nothing -- which is
            # the expected picture for a sparse response and worth reading directly.
            def _tag(i: int, e: float) -> str:
                sp = e > (args.reject if args.reject is not None else 2.0)
                tp = i in temporal_bad
                if sp and tp:
                    return f"#{i} ({e:.1f}x, R²={float(temporal['r2'][i]):.2f})"
                if sp:
                    return f"#{i} ({e:.1f}x)"
                return f"#{i} (R²={float(temporal['r2'][i]):.2f})"

            det = ", ".join(_tag(i, e) for i, e in drops[:6])
            # The index is into the SHARED basis, so the same number on both axes is one
            # component scoring differently through two spatial loadings, not two finds.
            more = f" +{len(drops) - 6} more" if len(drops) > 6 else ""
            n_sp = sum(1 for i, e in drops if e > (args.reject if args.reject is not None else 2.0))
            n_tp = sum(1 for i, _e in drops if i in temporal_bad)
            print(
                f"  • {lbl}: {verb} {len(drops)} task-loaded component(s) "
                f"({n_sp} spatial >{cut_txt}x, {n_tp} temporal) — {det}{more}"
            )
        else:
            both = (
                "either criterion"
                if temporal_bad or (temporal and temporal["informative"])
                else f">{cut_txt}x"
            )
            print(f"  • {lbl}: no component met {both} — {nothing}")

    if reject_on and not any(dropped.values()):
        # A no-op here is a RESULT, not silence. PCA maximises variance, so a
        # contamination that is a small share of the field's energy cannot dominate any
        # component -- measured on a 0.8mm checkerboard run, the contaminated voxels
        # were 0.65% of the mask carrying 0.70% of the field's energy, and no principal
        # component scored above 1.25x while the field itself was 8.8x enriched at the
        # tail. ICA is not variance-ordered and does better on that run (2.8-3.0x), so
        # it is the thing to try before giving up on a decomposition.
        extra = (
            " Try -detask ica, which is not variance-ordered and reached 2.8-3.0x "
            "where PCA reached 1.25x on a real contaminated run, and which also applies "
            "the TEMPORAL criterion a sparse component can still trip."
            if method == "pcs"
            else ""
        )
        print(
            f"    ⓘ  no component's weights are concentrated on active tissue "
            f"(strongest {best:.2f}x vs the {cut_txt}x cut). If the diagnostic "
            "above says CONTAMINATION, the response is likely too SPARSE to isolate: "
            "it is a small share of the field's variance." + extra + " Otherwise use "
            "-detask filter (block designs) or -detask field."
        )
    if reject_on and any(dropped.values()) and resp is not None:
        # The design correlation of what was dropped, as corroboration. It cannot be
        # thresholded (a block design is ~2 DoF) but a dropped component whose time
        # course tracks the design is much easier to believe.
        design = getattr(args, "_task_design", None)
        if design is not None:
            x = np.asarray(design)[:, 0]
            x = x - x.mean()
            for axis, drops in dropped.items():
                if not drops:
                    continue
                lbl = label_of.get(axis, f"axis{axis}")
                cs = []
                for i, _e in drops[:4]:
                    tc = basis[:, i].numpy()
                    tc = tc - tc.mean()
                    d = np.linalg.norm(tc) * np.linalg.norm(x)
                    cs.append(f"#{i} |r|={abs(float(tc @ x / d)) if d > 0 else 0:.2f}")
                print(f"    {lbl} {verb} components vs the design: {', '.join(cs)}")

    if any(dropped.values()):
        design = getattr(args, "_task_design", None)
        cols, names = [], []
        if design is not None:
            d = np.asarray(design)[:, 0].astype(float)
            cols.append((d - d.mean()) / max(d.std(), 1e-12))
            names.append("design")
        # ONE column per component, not per (component, axis). The temporal basis is
        # shared across the encode axes -- only the spatial loading differs -- so a
        # component rejected on both axes has the SAME time course twice, and writing
        # it twice reads as two findings when it is one.
        who: dict[int, list[str]] = {}
        for axis, drops in dropped.items():
            for i, _e in drops:
                who.setdefault(i, []).append(label_of.get(axis, f"axis{axis}"))
        for i in sorted(who):
            tc = basis[:, i].numpy().astype(float)
            cols.append((tc - tc.mean()) / max(tc.std(), 1e-12))
            names.append(f"ic{i:02d}_{'+'.join(sorted(who[i]))}")
        rpath = f"{args._stem}_locomoco_{'taskcomps' if scan_only else 'rejected'}{tag}.1D"
        # z-scored, and the design shipped in column 1: the reason to plot this is to
        # see whether what was removed tracks the task, and that comparison is unreadable
        # if the columns sit at different scales or the reference lives in another file.
        header = (
            "# z-scored; column 1 is the task design for comparison\n"
            "# one column per COMPONENT (the temporal basis is shared across encode\n"
            "# axes; the suffix names the axes it was rejected from)\n# "
            + "  ".join(f"{n:>12s}" for n in names)
        )
        np.savetxt(rpath, np.stack(cols, axis=1), fmt="%12.6f", header=header, comments="")

    if scan_only:
        # Measure only. The components stay in the field and every output below this
        # point describes the field as estimated -- -detask ica is what acts on this.
        print("    DIAGNOSTIC ONLY -- nothing removed; -detask ica is what acts on this")
        return None, keep, None

    if method == "ica":
        # Reject by PROJECTION on the full-rank field, not by rebuilding from the kept
        # components: an ICA rank is fixed before the rotation, so a reconstruction
        # discards whatever the PCA reduction dropped even when nothing is rejected --
        # measured, 21.5% of a real field's rms for zero benefit. The decomposition's
        # only job is to name the bad time courses.
        bad_tc = {
            axis: basis[:, [i for i, _e in dropped.get(axis, [])]] for axis, _load in loadings
        }
        if any(v.shape[1] for v in bad_tc.values()):
            # The decomposition is done and its outputs live on the CPU; the projection
            # that follows is whole-field sized. Give the pool back first.
            _free_device_cache(device)
            if os.environ.get("FFS_DEBUG_VRAM"):
                _report_vram(device, "before the task projection")
            rebuilt = warp_project_out(comps, bad_tc, device=device)
        else:
            rebuilt = [(ax, f.float()) for ax, f in comps]
    else:
        rebuilt = warp_reconstruct(basis, loadings, means, keep)
    # What actually left the field, measured rather than inferred from a variance
    # ratio. Under ica this is purely what was rejected -- the projection touches
    # nothing else. Under pcs it also carries the truncation loss, which is why the two
    # are labelled differently rather than sharing one number a reader would misread.
    what = "removed" if method == "ica" else "removed + truncated away"
    for (axis, new_f), (_, old_f) in zip(rebuilt, comps, strict=True):
        lbl = label_of.get(axis, f"axis{axis}")
        o = old_f.float()
        resid = float((new_f - o).pow(2).mean().sqrt())
        print(
            f"    {lbl}: rms {float(o.std()):.4f} → {float(new_f.std()):.4f} vox; "
            f"{what} {resid:.4f} vox "
            f"({resid / max(float(o.std()), 1e-9) * 100:.1f}% of the field's rms)"
        )

    # The bad time courses travel back to the caller so a MULTI-ECHO run can apply the
    # SAME rejection to every echo without decomposing each one. The projection is
    # linear and each echo's field is a scaled copy of the shared field, so projecting
    # per echo with one shared set of time courses is exactly equivalent to cleaning
    # the shared field and rescaling -- and far cheaper than E decompositions that
    # would each find slightly different components.
    return rebuilt, keep, (bad_tc if method == "ica" else None)


def _task_stage_on(args) -> bool:
    """Does the post-estimation task stage run?

    For -task_qc, which asks for the diagnostic, and for the modes that act on the
    estimated field and need its active mask (-detask field / ica, -warp_recon,
    -reject, and -write_pc_maps, whose per-component enrichment IS that mask's
    measurement). -events alone does not: it may be there only for a pre-estimation
    -detask filter/fit or -ref paired, which are done by the time the field exists.
    """
    if not args.events:
        return False
    return bool(
        args.task_qc
        or args.detask_field
        or args.detask_ica
        or args.warp_recon
        or args.reject is not None
        or args.write_pc_maps is not None
    )


def _task_scan_rank(args):
    """``-task_comps`` -> the rank the measure-only ICA scan should use, or None.

    None means do not scan: either the user turned it off, or a mode that ACTS on the
    same decomposition is already on and would run it anyway -- scanning first would
    decompose the field twice and print the same table twice.
    """
    if args.warp_recon or args.detask_ica:
        return None
    text = str(args.task_comps).strip().lower()
    if text == "off":
        return None
    if text == "auto":
        return "sweep"
    try:
        k = int(text)
    except ValueError:
        raise ValueError(
            f"-task_comps takes an integer, 'auto' or 'off', got {args.task_comps!r}"
        ) from None
    if k < 2:
        raise ValueError(f"-task_comps needs at least two components, got {k}")
    return k


def _run_task_scan(result, data, args, resp, mask, device, design, polort) -> None:
    """Score the field's independent components against the task, and change nothing.

    The spatial enrichment printed above is computed on the FIELD, and it is the number
    to quote for how contaminated the field is. It cannot say WHICH part of the field
    carries the task, and a component that is task-locked but drives few voxels does not
    move it at all. That is what this answers, and it is the same decomposition and the
    same two criteria ``-detask ica`` acts on -- so the report is the evidence for that
    decision rather than a separate opinion about it.
    """
    rank = _task_scan_rank(args)
    if rank is None:
        return
    args._task_scan_only = True
    args._task_scan_rank = rank
    try:
        _warp_recon_stage(result, data, args, resp, mask, device, design=design, polort=polort)
    except (ValueError, RuntimeError, torch.cuda.OutOfMemoryError) as exc:
        # A measurement nobody asked for must never take a finished fit down with it.
        print(f"  ⚠️  component scan skipped: {exc}")
    finally:
        args._task_scan_only = False


def _warp_recon_stage(result, data, args, resp, mask, device, design=None, polort=2):
    """Decompose the warp and drop task-loaded components — once, or once per axis.

    ``-pcs_per_axis`` makes the ICA path decompose each encode axis SEPARATELY. That is
    not cosmetic for ICA the way it is for a PC regressor set. FastICA whitens on a PCA
    reduction of whatever matrix it is handed, and that reduction is allocated by POOLED
    variance: hand it both axes at once and an axis holding most of the variance takes
    most of the retained components, leaving ICA to hunt for independent sources in a
    space that barely contains the other axis. One decomposition per axis gives each its
    own whitening, its own rank, and its own components.

    The cost is that the familywise correction in the temporal criterion is applied
    within each axis rather than across both, so the two runs together test twice as
    many components at the same per-family alpha. Reported per axis, and the rejected
    time courses are written per axis too — component #0 of pe1 is not component #0 of
    pe2 once the bases are separate, and one file would imply it was.

    PCA is left pooled either way: its rejection is already per component per axis (a
    component can be dropped on one axis and kept on the other), so a shared basis
    barely constrains it.
    """
    from fastfuncstuff.processing.locomoco import pc_reconstruct_result

    comps = [(ax, f) for _, ax, f in result.pe_displacements()]
    label_of = {ax: lbl for lbl, ax, _ in result.pe_displacements()}
    per_axis = bool(getattr(args, "pcs_per_axis", False)) and args.detask_ica and len(comps) > 1
    groups = (
        [([c], f"_{label_of.get(c[0], f'axis{c[0]}')}") for c in comps]
        if per_axis
        else [(comps, "")]
    )
    if per_axis:
        print(
            f"  -pcs_per_axis: decomposing {len(comps)} encode axes SEPARATELY "
            "(each gets its own whitening, rank and components)"
        )

    scan_only = bool(getattr(args, "_task_scan_only", False))
    rebuilt: list = []
    keep: dict = {}
    bad_tc: dict = {}
    for grp, tag in groups:
        r_g, k_g, b_g = _warp_recon_one(
            result, data, args, resp, mask, device, design, polort, grp, tag
        )
        if scan_only:
            # Nothing was rejected, so there is nothing to rebuild and no per-group
            # field to accumulate: the field the caller holds already IS the answer.
            # Reconstructing an identical one would still cost an interpolation and a
            # truncation loss for no change.
            continue
        rebuilt += r_g
        keep.update(k_g)
        if b_g:
            bad_tc.update(b_g)

    if scan_only:
        return result, None
    out, note = pc_reconstruct_result(
        result,
        data,
        keep,
        rebuilt=rebuilt,
        warp_interp=args.warp_interp,
        warp_radius=args.warp_radius,
        device=device,
    )
    if note:
        print(f"  ⚠️  component decomposition: {note}")
    return out, (bad_tc or None)


def _me_task_stage(result, datas, echo_mean, stem, ext, affine, args, tr, device):
    """Diagnose the shared multi-echo field, then optionally hand back a de-tasked one.

    The multi-echo counterpart of :func:`_task_stage`, and it runs BEFORE the outputs
    are written for the same reason that one does: the diagnostic must see the field as
    estimated, while any fix has to land before the warps, corrected series, flow maps
    and PCs are derived from it.

    Why the fix can be applied per echo at all, which is what the "not wired" refusal
    this replaces assumed it could not be. Echo ``e``'s field is ``alpha_e * w`` (or, on
    a composed run, an affine-in-TE combination of two shared fields), and every de-task
    here is a LINEAR operator applied along time. So ``P(alpha_e * w) = alpha_e * P(w)``
    exactly: projecting each echo's own field with the shared operator is identical to
    cleaning ``w`` and rescaling, with no approximation. What would be wrong is
    DECOMPOSING each echo separately -- E decompositions find E slightly different
    component sets -- so the decomposition happens once, on echo 1 (whose alpha is 1 on
    both axes, making its per-echo fields the shared fields), and only the resulting
    time courses are reused.

    The corrected series is re-derived from each echo's RAW input, never from the series
    the estimator already warped, so nothing stacks a second interpolation.
    """
    from fastfuncstuff.processing.locomoco import (
        detask_result,
        pc_reconstruct_result,
        warp_project_out,
    )

    try:
        design, polort, resp, mask = _write_task_diagnostics(
            result.per_echo[0], echo_mean, stem, ext, affine, args, tr
        )
    except (ValueError, RuntimeError) as exc:
        # A diagnostic must never destroy a finished fit -- the estimation above can be
        # many minutes of GPU time. Any requested fix is refused loudly rather than
        # skipped silently.
        print(f"  ⚠️  task coupling skipped: {exc}")
        for flag, on in (
            ("-detask", args.detask_field),
            ("-detask ica", args.detask_ica),
            ("-warp_recon", bool(args.warp_recon)),
        ):
            if on:
                print(f"  ⚠️  {flag} NOT applied — the outputs below are the ORIGINAL field.")
        return result

    args._task_design = design
    args._stem = stem
    if args.write_pc_maps is not None:
        _write_pc_maps(result.per_echo[0], stem, ext, affine, args, resp, mask, device)

    # The field is shared across echoes, so one scan of echo 1's covers the set.
    if args.task_qc:
        _run_task_scan(result.per_echo[0], datas[0], args, resp, mask, device, design, polort)

    # ── component rejection / reconstruction, decomposed ONCE on the shared field ──
    if args.warp_recon or args.detask_ica:
        cleaned0, bad_tc = _warp_recon_stage(
            result.per_echo[0], datas[0], args, resp, mask, device, design=design, polort=polort
        )
        result.per_echo[0] = cleaned0
        if bad_tc is not None and any(v.shape[1] for v in bad_tc.values()):
            for j in range(1, len(result.per_echo)):
                res_j = result.per_echo[j]
                comps_j = [(ax, f) for _, ax, f in res_j.pe_displacements()]
                rebuilt = warp_project_out(comps_j, bad_tc, device=device)
                out_j, note = pc_reconstruct_result(
                    res_j,
                    datas[j],
                    {},  # ignored when `rebuilt` is supplied
                    rebuilt=rebuilt,
                    warp_interp=args.warp_interp,
                    warp_radius=args.warp_radius,
                    device=device,
                )
                if note:
                    print(f"  ⚠️  echo {j + 1}: {note}")
                result.per_echo[j] = out_j
            print(
                f"  applied the same rejection to all {len(result.per_echo)} echoes "
                "(one shared decomposition, projected per echo)"
            )
        elif args.warp_recon and len(result.per_echo) > 1:
            # -warp_recon pcs TRUNCATES rather than projecting, so there is no shared
            # time-course set to reuse and the other echoes would silently keep their
            # full-rank fields. Refusing beats shipping a mixed-rank result.
            print(
                "  ⚠️  -warp_recon pcs rebuilt echo 1 only — truncation has no shared "
                "time courses to reuse. Use -detask ica for a multi-echo rejection."
            )

    if not args.detask_field:
        if args.warp_recon or args.detask_ica:
            _write_task_after(
                result.per_echo[0], design, polort, resp, mask, stem, ext, affine, args
            )
        return result

    print_cli_subsection("DE-TASKING — every output below comes from the CLEANED field")
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti

    for j, res_j in enumerate(result.per_echo):
        cleaned, removed, note = detask_result(
            res_j,
            datas[j],
            design,
            polort,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )
        if note:
            print(f"  ⚠️  echo {j + 1}: {note}")
        if j == 0:
            # Only echo 1's removed part is written: the others are its alpha-scaled
            # copies by construction, so E files would be one finding shown E times.
            for (label, _, _new), (_, _, task_part) in zip(
                cleaned.pe_displacements(), removed, strict=True
            ):
                path = f"{stem}_flow_{label}_taskpart{ext}"
                with spinner(f"Writing {Path(path).name}"):
                    save_nifti(task_part.float().numpy(), path, affine=affine)
        result.per_echo[j] = cleaned

    _write_task_after(result.per_echo[0], design, polort, resp, mask, stem, ext, affine, args)
    return result


def _print_component_axis_share(loadings, label_of, method) -> None:
    """How many components are single-axis, when the decomposition ran on both at once.

    The decomposition sees the two encode axes' fields side by side in one matrix, so
    every component gets a loading on BOTH — but a component that is really a PE1 mode
    just takes a near-zero loading on PE2, and vice versa. This counts which is which:
    the share of a component's loading energy that sits on its dominant axis.

    It matters more for ICA than for PCA. FastICA whitens on a PCA reduction of the
    POOLED matrix, so ``pca_components`` is a fraction of the POOLED variance: when one
    axis holds most of it, the cut can keep almost none of the other axis's own
    subspace, and ICA then hunts for independent sources in a space that barely contains
    it. A run where nearly every component is single-axis, or where one axis owns them
    all, is the shape that finding would take. The per-axis explained variance printed
    by -want_pcs / -write_pc_maps says whether the quiet axis survives that cut.
    """
    if len(loadings) < 2:
        return
    import torch

    energy = torch.stack(
        [load.reshape(-1, load.shape[-1]).pow(2).sum(dim=0) for _ax, load in loadings]
    )  # (n_axes, k)
    share = energy / energy.sum(dim=0, keepdim=True).clamp(min=1e-30)
    dom_share, dom_axis = share.max(dim=0)
    names = [label_of.get(ax, f"axis{ax}") for ax, _ in loadings]
    single = int((dom_share > 0.9).sum())
    owned = "  ".join(f"{names[i]} {int((dom_axis == i).sum())}" for i in range(len(loadings)))
    print(
        f"  {method.upper()} components by axis: {owned} (of {share.shape[1]}); "
        f"{single} are >90% one axis"
    )


def _print_pc_balance(balance, label_of, k, indent="  ") -> None:
    """Is one shared temporal basis serving both encode axes, or only the louder one?

    The SVD sees an UNWEIGHTED concatenation, so the axis with more variance sets the
    basis — and per-axis tuning changes which axis that is. Reported at the k actually
    requested, because that is where sharing is or is not free: with a large budget a
    mode that lives on one axis just takes a near-zero loading on the other, but a
    5-component regressor request spends five on the UNION of two processes where a
    per-axis basis would spend five on each.
    """
    if len(balance) < 2:
        return
    total = sum(b["energy"] for b in balance) or 1.0
    for b in balance:
        lbl = label_of.get(b["axis"], f"axis{b['axis']}")
        i = min(k, len(b["shared_ev"])) - 1
        sh, so = float(b["shared_ev"][i]), float(b["solo_ev"][i])
        print(
            f"{indent}{lbl}: {100 * b['energy'] / total:.0f}% of the warp's variance; "
            f"the shared {i + 1}-PC basis explains {sh:.3f} of it "
            f"({lbl}-only basis {so:.3f}, so sharing costs {so - sh:.3f})"
        )


def _write_pc_maps(result, stem, ext, affine, args, resp, mask, device):
    """Write the warp PCs' SPATIAL loadings, one 4-D file per encode axis.

    One file per axis, not one shared file: the temporal basis is common but every
    component carries its own loading on each encode axis, and those are the maps that
    differ. Sub-brick k of ``_pcmap_pe1`` and of ``_pcmap_pe2`` are the same temporal
    component seen on the two axes, so they can be scrubbed side by side.

    Loadings are written RAW and signed, not normalised per component: the amplitude is
    the information -- it says which components carry the motion -- and a viewer scales
    each sub-brick on its own anyway. The variance share rides in the brick label.
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti
    from fastfuncstuff.processing.locomoco import warp_pc_basis
    from fastfuncstuff.stats.task_coupling import map_enrichment

    want = args.write_pc_maps
    got = warp_pc_basis(
        [(ax, f) for _, ax, f in result.pe_displacements()],
        n_pcs=None if want in (None, -1) else want,
        device=device,
        with_balance=True,
    )
    if got is None:
        print("  ⚠️  -write_pc_maps: the warp is empty — no components to write.")
        return
    _u, loadings, _means, var, balance = got
    k = loadings[0][1].shape[-1]
    label_of = {ax: lbl for lbl, ax, _ in result.pe_displacements()}

    _print_pc_balance(balance, label_of, k)

    scored = resp is not None and mask is not None
    rows = []
    for axis, load in loadings:
        lbl = label_of.get(axis, f"axis{axis}")
        scores = (
            [map_enrichment(load[..., i], resp, mask)["enrichment"] for i in range(k)]
            if scored
            else [float("nan")] * k
        )
        rows.append((lbl, scores))
        names = [
            f"PC{i:02d} {var[i]:.1%}" + (f" {scores[i]:.2f}x" if scored else "") for i in range(k)
        ]
        path = f"{stem}_pcmap_{lbl}{ext}"
        with spinner(f"Writing {Path(path).name}"):
            save_nifti(load.float().numpy(), path, affine=affine, brick_labels=names)

    if scored:
        # A companion table so a map can be matched to its number without reading
        # brick labels one at a time.
        tpath = f"{stem}_pcmap_scores.1D"
        share_of = {b["axis"]: b["share"] for b in balance}
        share_cols = [
            (label_of.get(ax, f"axis{ax}"), share_of[ax]) for ax, _ in loadings if ax in share_of
        ]
        header = (
            "# component  variance  "
            + "  ".join(f"{lbl}_enrich" for lbl, _ in rows)
            + "  "
            + "  ".join(f"{lbl}_share" for lbl, _ in share_cols)
        )
        lines = [
            "# enrich = task-enrichment of this component's loading on that axis",
            "# share  = fraction of the component's energy carried by that axis",
            header,
        ]
        for i in range(k):
            cells = "  ".join(f"{sc[i]:8.3f}" for _, sc in rows)
            shares = "  ".join(f"{float(sh[i]):8.3f}" for _, sh in share_cols)
            lines.append(f"{i:9d}  {float(var[i]):8.5f}  {cells}  {shares}")
        Path(tpath).write_text("\n".join(lines) + "\n")


def _task_stage(result, data, stem, ext, affine, args, tr, device):
    """Diagnose the ORIGINAL field, then optionally hand back a de-tasked one.

    Ordering is the whole point of this function existing. The diagnostic must see the
    field as estimated — measuring after the fix would report the fix's own output and
    always say "no task" — while ``-detask`` has to land BEFORE the warp, corrected
    series, flow maps, PCs and movie are written, so that every output describes one
    field rather than a mix of cleaned and uncleaned.
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti
    from fastfuncstuff.processing.locomoco import detask_result

    try:
        design, polort, resp, mask = _write_task_diagnostics(
            result, data, stem, ext, affine, args, tr
        )
    except (ValueError, RuntimeError) as exc:
        # A diagnostic must never destroy a finished fit. The estimation above can be
        # minutes of GPU time; losing it to a bad -tr or an empty mask is the wrong
        # trade. -detask is refused loudly, because silently skipping the fix the user
        # asked for would be worse than the crash.
        print(f"  ⚠️  task coupling skipped: {exc}")
        if args.detask_field:
            print("  ⚠️  -detask NOT applied — the outputs below are the ORIGINAL field.")
        if args.warp_recon or args.detask_ica:
            print(
                "  ⚠️  the component decomposition was NOT applied — the outputs below "
                "are the ORIGINAL field."
            )
        return result

    args._task_design = design
    args._stem = stem
    if args.write_pc_maps is not None:
        _write_pc_maps(result, stem, ext, affine, args, resp, mask, device)

    # Measure-only, and skipped when a mode that acts on the same decomposition is on.
    if args.task_qc:
        _run_task_scan(result, data, args, resp, mask, device, design, polort)

    # PC reconstruction runs BEFORE -detask: it rebuilds the field, so a field
    # projection afterwards acts on what was actually kept.
    if args.warp_recon or args.detask_ica:
        result, _bad_tc = _warp_recon_stage(
            result, data, args, resp, mask, device, design=design, polort=polort
        )

    if not args.detask_field:
        if args.warp_recon or args.detask_ica:
            _write_task_after(result, design, polort, resp, mask, stem, ext, affine, args)
        return result

    print_cli_subsection("DE-TASKING — every output below comes from the CLEANED field")
    raw_components = [(ax, f) for _, ax, f in result.pe_displacements()]
    cleaned, removed, note = detask_result(
        result,
        data,
        design,
        polort,
        warp_interp=args.warp_interp,
        warp_radius=args.warp_radius,
        device=device,
    )

    for (label, _, new_field), (_, _, task_part) in zip(
        cleaned.pe_displacements(), removed, strict=True
    ):
        path = f"{stem}_flow_{label}_taskpart{ext}"
        with spinner(f"Writing {Path(path).name}"):
            save_nifti(task_part.float().numpy(), path, affine=affine)
        raw = dict(raw_components)[
            next(ax for lbl, ax, _ in result.pe_displacements() if lbl == label)
        ]
        rms_before = float((raw**2).mean().sqrt())
        rms_after = float((new_field**2).mean().sqrt())
        pct = 100 * (1 - rms_after / rms_before) if rms_before > 0 else 0.0
        print(
            f"  • {label}: rms {rms_before:.4f} -> {rms_after:.4f} vox ({pct:.1f}% removed); "
            f"drift KEPT (polort {polort} fitted, not subtracted)"
        )
        print(f"    removed component: {path}")

    if args.want_pcs is not None:
        before = _pc_task_correlation(raw_components, design, polort)
        after = _pc_task_correlation(
            [(ax, f) for _, ax, f in cleaned.pe_displacements()], design, polort
        )
        print(
            f"  • top warp PC vs task: |r| {before:.3f} -> {after:.3f}  "
            "(a task-correlated nuisance regressor removes real BOLD in a GLM)"
        )
    if note:
        print(f"  ⚠️  {note}; the flow/warp/PCs below ARE cleaned.")
    else:
        print("    corrected series re-resampled from the RAW input with the cleaned field.")
    return cleaned


def _qwarp_template_args(args, qwarp_backend: bool) -> tuple[str, int]:
    """``(ref_mode, refine)`` for the qwarp template — the two knobs it used to pin.

    The template was hard-wired to a temporal median built once. ``-ref`` now reaches it,
    but only when the user actually typed one: the resolved default is ``mean`` (``max``
    rotation-aware) and a median template is the more robust choice for registration, so
    defaulting to ``args.ref`` would silently change every existing command. ``-refine``
    drives the qwarp passes under ``-backend qwarp``, where no flow pass runs and it is
    otherwise inert; the ``-final_qwarp`` polish is always one pass, since the flow refine
    already sharpened the template it registers against.
    """
    ref_mode = args.ref if getattr(args, "ref_explicit", False) else "median"
    refine = max(0, int(args.refine)) if qwarp_backend else 0
    return ref_mode, refine


def _brain_mask_for_coupling(data, shape) -> torch.Tensor | None:
    """Binary (nx,ny,nz) brain mask from the mean volume, or None if it can't be built.

    The coupling statistics need a mask of where the DATA is, not of where the estimated
    flow happens to be large — the two disagree badly, because the feathered gate leaves
    more residual flow outside the head than inside it. Built on the CPU: it is one
    automask over a mean volume, next to nothing beside the solve that just ran.
    """
    if data is None:
        return None
    try:
        from fastfuncstuff.processing.mask import automask

        ref = torch.from_numpy(np.ascontiguousarray(np.asarray(data).mean(axis=3))).float()
        if tuple(ref.shape) != tuple(shape):
            return None
        m = automask(ref.permute(2, 1, 0).contiguous(), dilate_extra=1, device=torch.device("cpu"))
        return m.permute(2, 1, 0).contiguous().bool()
    except Exception:
        # A diagnostic mask is never worth failing the run over; fall back to the caller's.
        return None


def _write_dual_axis_diagnostics(result, stem: str, ext: str, affine, args, data=None) -> None:
    """Write the two-encode-axis extras: the separability map and the coupling report.

    Both exist to answer the question the joint solve deliberately does NOT assume an
    answer to. The two fields are estimated with no ratio tying them together, so:

    * ``_sep`` says WHERE the data could tell the axes apart at all (an aperture-
      ambiguous voxel's split between the axes is arbitrary, and a coupling measured
      over such voxels would be an artifact of the regulariser, not a finding).
    * ``_coupling.txt`` / ``_coupling_r.1D`` say whether, where they COULD be told
      apart, they nonetheless moved together — which is the evidence for or against the
      two artifacts sharing a physical source.
    """
    if result.pe_axis2 is None:
        return
    import numpy as np

    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti

    if result.sep_map is not None:
        spath = f"{stem}_locomoco_sep{ext}"
        with spinner(f"Writing {Path(spath).name}"):
            save_nifti(result.sep_map.numpy(), spath, affine=affine)

    # Restrict the coupling stats to BRAIN. This used to gate on displacement energy
    # ("voxels that actually moved"), which is backwards on real data: the feathered
    # automask leaves more residual flow in air and at the FoV edge than the brain's
    # genuinely sub-voxel wiggle, so a 10%-of-max energy threshold kept 59% of air and
    # only 39% of brain on a 2 mm ME run — it selected the noise it meant to exclude.
    comps = result.pe_displacements()
    d1, d2 = comps[0][2], comps[1][2]
    mask = _brain_mask_for_coupling(data, d1.shape[:3])
    if mask is None:
        energy = (d1.abs() + d2.abs()).mean(dim=3)
        mask = energy > 0.1 * float(energy.max()) if float(energy.max()) > 0 else None
    if result.sep_map is not None and mask is not None:
        # and to voxels where the split between axes was actually determined
        mask = mask & (result.sep_map.mean(dim=3) > 0.2)
    if mask is not None and not bool(mask.any()):
        mask = None
    c = result.coupling(mask)
    if c is None:
        return

    rpath = f"{stem}_locomoco_coupling_r{ext}"
    # Unmeasured voxels are NaN, not 0: r = 0 is a legitimate result ("measured, and the
    # two fields are unrelated here"), so filling the out-of-mask half with zeros made a
    # perfectly ordinary map look like it had failed over half the volume.
    r_vox = c["r_per_voxel"].clone()
    if mask is not None:
        r_vox[~mask] = float("nan")
    with spinner(f"Writing {Path(rpath).name}"):
        save_nifti(r_vox.numpy(), rpath, affine=affine)
    frame_path = f"{stem}_locomoco_coupling_r.1D"
    np.savetxt(
        frame_path,
        c["r_per_frame"].numpy(),
        fmt="%.6f",
        header="per-frame spatial correlation between the primary-PE and partition fields",
    )
    txt = (
        f"ffs_locomoco two-axis coupling report\n"
        f"  primary PE axis : {comps[0][1]}   rms {c['rms1']:.4f} vox\n"
        f"  partition axis  : {comps[1][1]}   rms {c['rms2']:.4f} vox\n"
        f"  correlation r   : {c['r']:+.4f}\n"
        f"  ratio kappa     : {c['kappa']:+.4f} vox/vox   (R2 {c['kappa_r2']:.4f})\n"
        f"\n"
        f"  The two fields were solved INDEPENDENTLY -- no ratio was imposed. A high |r|\n"
        f"  with a high kappa R2 is evidence the primary-PE and partition wiggles share\n"
        f"  one off-resonance source seen through two effective dwell times. A low |r|\n"
        f"  says they are separate mechanisms. Read it alongside the _sep map: voxels\n"
        f"  where the axes were not separable were excluded from these statistics.\n"
    )
    cpath = f"{stem}_locomoco_coupling.txt"
    Path(cpath).write_text(txt)
    cov = (
        f"{int(mask.sum())} voxels ({100.0 * float(mask.float().mean()):.1f}% of the FoV);"
        " elsewhere NaN"
        if mask is not None
        else "whole FoV"
    )
    # Say WHOSE coupling this is. It reads as the task-coupling report (which needs
    # -events and is not printed without them), and a run with no events file that
    # prints an r and a kappa anyway is a fair thing to be confused by.
    print(f"    two-axis coupling ({comps[0][1]} vs {comps[1][1]} fields; no task involved)")
    print(f"    coverage: {cov}")
    print(
        f"    r = {c['r']:+.4f}, kappa = {c['kappa']:+.4f} vox/vox (R² {c['kappa_r2']:.3f})"
        f"  [{'coupled' if abs(c['r']) > 0.5 else 'largely independent'}]"
    )


def _write_xcorr_diagnostics(result, stem, ext, affine, args) -> None:
    """Write -save_confidence / -save_corr_curve maps — shared by single- and multi-echo.

    Both LocomocoResult and MultiEchoLocomocoResult carry ``confidence`` / ``corr_curve``
    / ``corr_offsets`` (populated only by the xcorr searchlight), so one writer serves
    every path. No-ops with an explanatory note when the running backend produced none.
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti

    if args.save_confidence:
        conf = getattr(result, "confidence", None)
        if conf is not None:
            p = f"{stem}_locomoco_confidence{ext}"
            with spinner(f"Writing {Path(p).name}"):
                save_nifti(conf.numpy(), p, affine=affine)
        else:
            print(
                "  • -save_confidence: no map — needs -backend xcorr (the flow/phase "
                "backends and the learn-alpha joint solve have no per-voxel search quality)."
            )

    if args.save_corr_curve is not None:
        cc = getattr(result, "corr_curve", None)
        co = getattr(result, "corr_offsets", None)
        if cc is not None and co is not None:
            p = f"{stem}_locomoco_corrcurve{ext}"
            with spinner(f"Writing {Path(p).name}"):
                save_nifti(cc.numpy(), p, affine=affine)
            offs = co.tolist()
            op = f"{stem}_locomoco_corrcurve_offsets.1D"
            with open(op, "w") as f:
                f.write("# ffs_locomoco corr-curve trial offsets (voxels)\n")
                f.write("  " + "  ".join(f"{o:g}" for o in offs) + "\n")
            off_str = ", ".join(f"{o:g}" for o in offs)
            print(f"    offset axis (vox): [{off_str}]  → also {op}")
        else:
            print("  • -save_corr_curve: no landscape — needs -backend xcorr.")


def _pc_variance_table(scores, var, data, args, label, stem):
    """Per-PC: share of the WARP, of the DATA, and of the data's TASK variance.

    The warp spectrum answers "how much of the field is this component", which is not
    what a nuisance regressor is judged on. ``data%`` is what it explains in the images
    it will be regressed against, and ``task%`` is how much of the data's task-explained
    variance it would take with it -- the number that says whether adding this column
    costs real BOLD. Printed and written; nothing is computed twice.
    """
    from fastfuncstuff.stats.task_coupling import component_variance_in_data

    st = getattr(args, "_task_after", None)
    design = st["design"] if st else None
    polort = st["polort"] if st else 2
    mask = st["mask"] if st else None
    try:
        got = component_variance_in_data(scores, data, polort=polort, design=design, mask=mask)
    except (ValueError, RuntimeError) as exc:
        print(f"      ⚠️  PC variance table unavailable: {exc}")
        return

    k = scores.shape[1]
    vd, vt, tf = got["var_data"], got["var_task"], got["task_frac"]
    n_t = scores.shape[0]
    n_k = 1 if design is None else int(np.asarray(design).reshape(n_t, -1).shape[1])
    # What ONE component unrelated to anything would score. Without it a reader has no
    # scale: five orthonormal regressors take k/(T-polort-1) of the variance by
    # construction, and the same fraction of the task subspace.
    df = max(1, n_t - polort - 1)
    chance_data, chance_task = 1.0 / df, n_k / df

    head = f"{'PC':>4}  {'warp%':>7}  {'data%':>7}"
    if vt is not None:
        head += f"  {'task%':>7}  {'design':>7}"
    rows = [head]
    for i in range(k):
        row = f"{i:>4}  {100 * float(var[i]):7.2f}  {100 * float(vd[i]):7.3f}"
        if vt is not None:
            row += f"  {100 * float(vt[i]):7.3f}  {float(tf[i]):7.3f}"
        rows.append(row)
    for r in rows:
        print(f"      {r}")
    # The per-component shares are MARGINAL, so they overlap where components correlate.
    # The joint figure is the one to quote for "what these k regressors remove".
    # The joint chance level is k times the per-component one, NOT the same number: k
    # directions capture k/(T-polort-1) of any fixed direction by construction. Without
    # it a joint task share is unreadable -- 4% of the task in a 5-component span is
    # exactly nothing when the floor is 4.3%.
    joint = (
        f"all {k} together: data {100 * got['joint_var_data']:.2f}% "
        f"(chance {100 * k * chance_data:.2f}%)"
    )
    if got["joint_var_task"] is not None:
        joint += f", task {100 * got['joint_var_task']:.2f}% (chance {100 * k * chance_task:.2f}%)"
    print(f"      {joint}")
    print("      marginal shares above are per component and overlap; the joint is the span")
    note = (
        f"      chance per component: data {100 * chance_data:.3f}%, "
        f"task {100 * chance_task:.3f}% (T={n_t}, polort={polort})"
    )
    if vt is None:
        note = f"      chance per component: data {100 * chance_data:.3f}% (task% needs -events)"
    print(note)
    if vt is not None:
        # `design` IS the statistic -detask ica / -reject already threshold temporally
        # (component_task_fit's omnibus r2), on a readable scale and without the
        # surrogate null. Not independent evidence -- and with one condition it is not
        # even independent of task%, since a one-dimensional task subspace makes the
        # share of the data's task variance equal the share of the component in it.
        same = " and, with one condition, identical to task%" if n_k == 1 else ""
        print(f"      (design is the temporal criterion's R²{same})")

    suffix = f"_{label}" if label else ""
    path = f"{stem}_locomoco_pcs{suffix}_variance.1D"
    with open(path, "w") as f:
        f.write("# ffs_locomoco warp PC variance accounting\n")
        f.write("# warp%   share of the WARP field's variance (the PC spectrum)\n")
        f.write("# data%   share of the corrected data's drift-residualized variance\n")
        f.write(f"# chance per component: data {100 * chance_data:.3f}%")
        if vt is not None:
            f.write(f", task {100 * chance_task:.3f}%")
        f.write(f"  (T={n_t}, polort={polort})\n")
        if vt is not None:
            f.write("# task%   share of the data's TASK-explained variance\n")
            f.write("# design  the temporal criterion's omnibus R² (not independent evidence)\n")
            if n_k == 1:
                f.write("# one condition: task% and design are the same quantity\n")
        f.write(
            f"# all {k} together: data {100 * got['joint_var_data']:.2f}% "
            f"(chance {100 * k * chance_data:.2f}%)"
        )
        if got["joint_var_task"] is not None:
            f.write(
                f", task {100 * got['joint_var_task']:.2f}% (chance {100 * k * chance_task:.2f}%)"
            )
        f.write("\n# per-component shares are marginal and overlap; the joint is the span\n")
        f.write("\n".join("# " + r if i == 0 else r for i, r in enumerate(rows)) + "\n")


def _write_pc_1d(path, scores, var, title, labels) -> str:
    """One .1D of unit-variance PC regressors, with a labelled column header."""
    var_pct = " ".join(f"{v * 100:.2f}%" for v in var.tolist())
    with open(path, "w") as f:
        f.write(f"# ffs_locomoco {title} — {scores.shape[1]} PCs, unit variance\n")
        f.write(f"# Variance explained: {var_pct}\n")
        f.write("# " + "  ".join(f"{lb:>9s}" for lb in labels) + "\n")
        for row in scores.numpy():
            f.write("  ".join(f"{v: .6f}" for v in row) + "\n")
    return var_pct


def _pc_axis_labels(result, args):
    """``{nifti_axis: 'pe1'}`` for whichever encode axes this run actually solved."""
    try:
        return {ax: lbl for lbl, ax, _ in result.pe_displacements()}
    except (AttributeError, TypeError):
        return {}


def _write_warp_pcs(
    components, stem, n_pcs, *, per_axis=False, label_of=None, data=None, args=None, device=None
):
    """Write the top-N temporal warp PCs as {stem}_locomoco_pcs*.1D.

    Recomputed from the in-memory warp, so it is independent of -no_warp (the warp need
    not be written to disk to extract its denoising regressors). ``components`` is the
    ``[(nifti_axis, disp)]`` list — from ``result.warp_components()`` for a single echo,
    or ``[(pe_axis, w_field)]`` for the shared multi-echo field (every echo's warp is a
    scalar multiple of it, so they share these temporal PCs).

    Default is ONE basis over the axes concatenated, with the per-axis accounting
    printed alongside it: the shared basis is only free if it is actually serving both
    axes, and at the k a regressor request uses (5, typically) that is not guaranteed.
    ``per_axis`` writes a separate basis per encode axis instead — twice the regressors,
    so compare at equal total budget.

    Returns ``(scores (T, k), note)`` — the regressor set as it would enter a GLM, so
    the caller can fit the task WITH it and show what using these columns costs. Under
    ``per_axis`` the axes' sets are concatenated, because that IS the set a GLM would
    take. ``(None, "")`` if the warp is empty.
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.processing.locomoco import warp_pc_axis_bases, warp_pc_basis

    label_of = label_of or {}

    def _name(axis):
        return label_of.get(axis, f"axis{axis}")

    if per_axis:
        with spinner("Computing warp PCs (per axis)"):
            bases = warp_pc_axis_bases(components, n_pcs=n_pcs, device=device)
        if not bases:
            print("  • warp PCs: skipped (warp is all-zero)")
            return None, ""
        collected = []
        for axis, scores, var in bases:
            lbl = _name(axis)
            k = scores.shape[1]
            vp = _write_pc_1d(
                f"{stem}_locomoco_pcs_{lbl}.1D",
                scores,
                var,
                f"warp temporal PCs, {lbl} only",
                [f"{lbl}_PC{i:02d}" for i in range(k)],
            )
            print(f"    warp PCs [{lbl}]: {k} components, var {vp}")
            collected.append((lbl, scores))
            if data is not None and args is not None:
                _pc_variance_table(scores, var, data, args, lbl, stem)
        note = " (" + " + ".join(f"{n} {lbl}" for lbl, sc in collected for n in [sc.shape[1]]) + ")"
        return torch.cat([sc for _lbl, sc in collected], dim=1), note

    with spinner("Computing warp PCs"):
        got = warp_pc_basis(
            components, n_pcs=n_pcs, device=device, with_balance=True, with_loadings=False
        )
    if got is None:
        print("  • warp PCs: skipped (warp is all-zero)")
        return None, ""
    u, _loadings, _means, var, balance = got
    scores = (u / u.std(dim=0, keepdim=True).clamp(min=1e-10)).float()
    k = scores.shape[1]
    vp = _write_pc_1d(
        f"{stem}_locomoco_pcs.1D",
        scores,
        var,
        "warp temporal PCs (shared across encode axes)",
        [f"PC{i:02d}" for i in range(k)],
    )
    print(f"    warp PCs: {k} components, var {vp}")
    _print_pc_balance(balance, label_of, k, indent="    ")
    if data is not None and args is not None:
        _pc_variance_table(scores, var, data, args, "", stem)
    return scores, ""


def _neg_clip(arr: np.ndarray, allow_neg: bool) -> np.ndarray:
    """Clamp negatives in a magnitude image unless -allow_neg (sinc resampling rings).

    Clipped straight into file (F) order: a series bound for save_nifti would otherwise
    be clipped into one full copy and then transposed into a second.
    """
    if allow_neg:
        return arr
    from fastfuncstuff.io.afni import fill_layout

    out = np.empty(arr.shape, dtype=arr.dtype, order="F")
    fill_layout(out, arr, clip_min=0.0)
    return out


def _save_echo_corr(datas, corrected, stem, ext, affine, args, tr, device) -> None:
    """``-save_echo_corr``: one bucket of inter-echo r, input / output / change, per pair."""
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti
    from fastfuncstuff.processing.locomoco import _brain_mask_from
    from fastfuncstuff.stats.paired_correlation import pair_list, paired_voxel_correlation
    from fastfuncstuff.stats.task_coupling import default_polort

    n_t = datas[0].shape[3]
    tr = args.tr if args.tr is not None else tr
    # Same detrend on both sides, so the change stays fair without a usable TR.
    polort = default_polort(n_t, tr) if tr is not None and 0.1 <= tr <= 20.0 else 2
    pairs = pair_list(len(datas), "all")
    brain = _brain_mask_from(torch.from_numpy(np.abs(datas[0]).mean(axis=3)))

    def corr(series):
        return paired_voxel_correlation(
            series, pairs, polort=polort, mask=brain, device=device, verbose=False
        )

    before, after = corr(datas), corr(corrected)
    maps, labels, stataux = [], [], {}
    for k, (a, b) in enumerate(pairs):
        for tag, m in (("_orig", before), ("", after), ("_delta", after - before)):
            if tag != "_delta":
                stataux[len(maps)] = (2, (n_t, 1, polort + 1))
            maps.append(m[..., k])
            labels.append(f"e{a + 1}-e{b + 1}{tag}")
    path = f"{stem}_echocorr{ext}"
    with spinner(f"Writing {Path(path).name}"):
        save_nifti(
            torch.stack(maps, -1).numpy(),
            path,
            affine=affine,
            brick_labels=labels,
            brick_stataux=stataux,
        )


def _want_qc(args) -> bool:
    """True if any QC-output flag (first/last, diff, tSNR, initial) was requested."""
    return bool(
        args.save_first_last or args.save_first_last_diff or args.save_tsnr or args.save_initial
    )


def _want_corrected_qc(args) -> bool:
    """True if a QC output needs the corrected series (not just the raw data)."""
    return bool(args.save_first_last or args.save_first_last_diff or args.save_tsnr)


def _save_tsnr(series, out_stem, ext, affine) -> None:
    """Write a temporal-SNR map (mean / temporal std over T) for QC.

    ``series`` is ``(nx, ny, nz, T)`` with time on the LAST axis. Voxels with
    zero temporal std map to 0 (rather than inf/nan).
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti

    if series.ndim != 4 or series.shape[3] < 2:
        print(f"  ⚠️  tSNR skipped ({Path(out_stem).name}): need 4-D with ≥2 volumes")
        return

    mean = series.mean(axis=-1)
    std = series.std(axis=-1)
    tsnr = np.divide(mean, std, out=np.zeros_like(mean), where=std > 0)
    path = f"{out_stem}{ext}"
    with spinner(f"Writing {Path(path).name}"):
        save_nifti(tsnr, path, affine=affine)


def _save_first_last(series, out_stem, ext, affine, *, include_diff, allow_neg) -> None:
    """Write a switchable first/last (and optional difference) 4-D file.

    ``series`` is ``(nx, ny, nz, T)`` with time on the LAST axis; ``out_stem`` is
    the full path stem (extension added here). The difference volume (last-first)
    is signed and never neg-clamped so a diverging map reads both directions.
    """
    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti

    if series.ndim != 4 or series.shape[3] < 2:
        print(f"  ⚠️  first/last skipped ({Path(out_stem).name}): need 4-D with ≥2 volumes")
        return

    vols = [_neg_clip(series[..., 0], allow_neg), _neg_clip(series[..., -1], allow_neg)]
    if include_diff:
        vols.append(series[..., -1] - series[..., 0])
    stack = np.stack(vols, axis=-1)
    path = f"{out_stem}{ext}"
    with spinner(f"Writing {Path(path).name}"):
        save_nifti(stack, path, affine=affine)


def _write_qc_diag(args, corrected, original, corr_stem, orig_stem, ext, affine) -> None:
    """Write the requested QC files (first/last, difference, tSNR) for one series.

    ``corrected`` / ``original`` are ``(nx, ny, nz, T)`` numpy arrays (corrected
    vs pre-correction). ``corr_stem`` / ``orig_stem`` are their path stems.
    """
    want_plain = args.save_first_last
    want_diff = args.save_first_last_diff

    if want_plain:
        _save_first_last(
            corrected,
            f"{corr_stem}_firstlast",
            ext,
            affine,
            include_diff=False,
            allow_neg=args.allow_neg,
        )
    if want_diff:
        _save_first_last(
            corrected,
            f"{corr_stem}_firstlastdiff",
            ext,
            affine,
            include_diff=True,
            allow_neg=args.allow_neg,
        )
    if args.save_tsnr:
        _save_tsnr(corrected, f"{corr_stem}_tsnr", ext, affine)

    if args.save_initial:
        # -save_initial mirrors whichever QC output(s) are active onto the raw
        # data; alone it means plain first/last on the raw data.
        if want_plain or not (want_diff or args.save_tsnr):
            _save_first_last(
                original,
                f"{orig_stem}_firstlast",
                ext,
                affine,
                include_diff=False,
                allow_neg=args.allow_neg,
            )
        if want_diff:
            _save_first_last(
                original,
                f"{orig_stem}_firstlastdiff",
                ext,
                affine,
                include_diff=True,
                allow_neg=args.allow_neg,
            )
        if args.save_tsnr:
            _save_tsnr(original, f"{orig_stem}_tsnr", ext, affine)


def _pe_label(args) -> str:
    """How to name the solved axis in a banner: the direction the user actually gave.

    ``-pe_dir2`` alone collapses onto ``pe_axis`` upstream, so ``args.pe_dir`` is None
    there and printing it reads as "PE None".
    """
    if args.pe_dir:
        return " ".join(args.pe_dir)
    return f"{args.pe_dir2} (partition)"


def _notch_estimation_data(datas, args, tr, *, phases=None):
    """Band-filtered copies of the series for estimation, a line describing the cut, and
    the same cut applied to ``phases`` (the -phase fields in Hz) or None.

    The phase gets the SAME basis as the magnitude: the joint solve reads one displacement
    from both channels, so a task band left in either one lets task-locked change back
    into the field. Voxel-frames with no phase value (0 / non-finite) keep it, so the
    solver's phase support is unchanged by the cut.

    Raises ValueError with the reason if the design has no line to notch or is too
    broadband -- both are the tool declining to run rather than notching the data.
    """
    import numpy as np
    import torch

    from fastfuncstuff.stats.task_coupling import (
        default_polort,
        design_fit_basis,
        design_notch_bins,
        notch_basis,
    )

    n_t = datas[0].shape[3]
    design, labels = task_design_from_events(args, n_t, tr, torch.device("cpu"))
    polort = args.task_polort if args.task_polort is not None else default_polort(n_t, tr)
    if args.detask_fit is not None:
        basis = design_fit_basis(design, polort, n_deriv=args.detask_fit)
        out = [_cut(d, basis) for d in datas]
        deriv = "" if not args.detask_fit else f" + {args.detask_fit} time derivative(s)"
        note = (
            f"-detask fit: projected the {len(labels)}-condition design{deriv} out of "
            f"the estimation data ({basis.shape[1]} DoF of {n_t - polort - 1}). "
            "Latency/width mismatch leaves task variance behind — read the enrichment "
            "diagnostic below rather than assuming the cut worked."
        )
        return out, note, _cut_phases(phases, basis)
    bins, info = design_notch_bins(design, polort, widen=args.detask_widen)
    basis = notch_basis(n_t, bins, polort)
    freqs = np.fft.rfftfreq(n_t, d=float(tr))
    out = [_cut(d, basis) for d in datas]
    if info.get("warning"):
        print(f"   ⚠️  -detask filter: {info['warning']}")
    hz = ", ".join(f"{freqs[b]:.4f}" for b in bins)
    note = (
        f"-detask filter: notched {len(bins)} line(s) at {hz} Hz "
        f"({info['spectrum_frac'] * 100:.1f}% of the spectrum, {basis.shape[1]} DoF) "
        f"from the estimation data; {len(labels)} condition(s), polort {polort}"
    )
    return out, note, _cut_phases(phases, basis)


def _cut(d, basis):
    import numpy as np
    import torch

    from fastfuncstuff.stats.task_coupling import filter_task_band

    return filter_task_band(torch.from_numpy(np.ascontiguousarray(d)), basis).numpy()


def _cut_phases(phases, basis):
    if phases is None:
        return None
    import numpy as np

    out = []
    for p in phases:
        c = _cut(np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0), basis)
        hole = ~np.isfinite(p) | (p == 0)
        c[hole] = p[hole]
        out.append(c)
    return out


def _magphase_arg_error(args, *, dual: bool, slicewise: bool) -> str | None:
    """Why the -phase (mag+phase) solve cannot run with these flags, or None."""
    n = len(args.input) if isinstance(args.input, list) else 1
    if len(args.phase) != n:
        return f"{len(args.phase)} phase series for {n} magnitude -input series."
    if not args.echo_times or len(args.echo_times) != n:
        return (
            "needs -echo_times with one TE (ms) per echo: the wrap check needs each echo's "
            "wrap period, and -phase_units rad needs it to convert to Hz."
        )
    if dual or slicewise:
        return (
            "is a 3-D solve (-is_3dacq / -me_3depi): one partition axis, optionally with the "
            "in-plane -pe_dir beside it -- not the 2-D two-in-plane-axis or slicewise modes."
        )
    clashes = [
        (args.backend != "flow", "-backend " + args.backend),
        (args.me_interecho, "-me_interecho"),
        (args.me_flat_scaling, "-me_flat_scaling"),
        (args.me_estimate_from is not None, "-me_estimate_from"),
        (args.final_qwarp, "-final_qwarp"),
        (args.raw_input is not None or args.moco_matrix is not None, "rotation-aware mode"),
    ]
    bad = [name for hit, name in clashes if hit]
    if bad:
        return (
            f"not combined with {', '.join(bad)} yet (experimental: it is its own flow solve, "
            "with the TE law fixed when there are several echoes)."
        )
    nuis = _magphase_mag_nuisance(args)
    if n == 1 and nuis != "none":
        return "a single echo has no per-voxel magnitude nuisance to fit; -phase_mag_nuisance none."
    if nuis == "s0r2" and n < 3:
        return "-phase_mag_nuisance s0r2 fits two terms per voxel and needs 3+ echoes."
    if args.phase_field_nuisance == "flat_offset" and n < 3:
        return "-phase_field_nuisance flat_offset fits two terms per voxel and needs 3+ echoes."
    if n == 1 and args.phase_weight == "romeo":
        return "-phase_weight romeo scores echo agreement and needs 2+ echoes."
    if args.phase_weight == "romeo":
        try:  # say so before loading the data, not after
            from fastfuncstuff.processing.phase_unwrap import warpkit_core

            warpkit_core()
        except ImportError:
            return "-phase_weight romeo needs warpkit (ROMEO's voxel quality)."
    if n == 1 and args.phase_field_nuisance != "auto":
        return "a single echo has no per-voxel field term; leave -phase_field_nuisance at auto."
    if n == 1 and args.phase_hpf is not None and args.phase_hpf <= 0:
        return (
            "a single echo needs -phase_hpf > 0: without the TE law the smooth field "
            "fluctuation is indistinguishable from displacement."
        )
    return None


def _estimator_wants_corrected(args) -> bool:
    """Whether an estimator must keep the corrected series: written, or read by a
    reduction (-save_mean/max/min), the task-fit "after", the PC table or the QC maps.
    Passing ``not args.no_corrected`` alone left those outputs reading an empty series
    under -no_corrected (all-zero _locomoco_mean in the multi-echo path)."""
    return bool(
        not args.no_corrected
        or args.save_mean
        or args.save_max
        or args.save_min
        or args.save_median
        or (_want_qc(args) and _want_corrected_qc(args))
        or getattr(args, "_task_after", None) is not None
        or args.want_pcs is not None
    )


def _magphase_mag_nuisance(args) -> str:
    if args.phase_mag_nuisance != "auto":
        return args.phase_mag_nuisance
    return "none"


def _magphase_hpf_vox(args, affine, n_echoes: int) -> float:
    """-phase_hpf in voxels: auto = 8 mm for a single echo, off with several."""
    import numpy as np

    mm = args.phase_hpf if args.phase_hpf is not None else (8.0 if n_echoes == 1 else 0.0)
    return mm / float(np.mean(np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)))


def _load_magphase(args, datas) -> list:
    """-phase as per-echo arrays in INPUT units, refusing anything that is not an unwrapped
    field co-registered with the magnitude. Convert with :func:`_magphase_hz`."""
    import numpy as np
    import torch

    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.processing.mask import automask
    from fastfuncstuff.processing.phase_input import phase_input_problem, wrap_period

    out = []
    for j, path in enumerate(args.phase):
        with spinner(f"Loading {Path(path).name}"):
            ph = _read_phase(path)
        if ph.shape != datas[j].shape:
            raise ValueError(f"{path} is {ph.shape}, its magnitude is {datas[j].shape}.")
        out.append(ph)
    mid = datas[0].shape[3] // 2
    vol = torch.from_numpy(np.ascontiguousarray(datas[0][..., mid].transpose(2, 1, 0)))
    brain = automask(vol.float()).numpy().transpose(2, 1, 0).astype(bool)
    periods = [wrap_period(args.phase_units, te) for te in args.echo_times]
    problem = phase_input_problem([p[..., mid] for p in out], periods, brain)
    if problem:
        raise ValueError(
            f"{problem} Unwrap first (ffs_medic -save_unwrapped_phase, or ROMEO for a single "
            "echo) and check -phase_units."
        )
    return out


def _read_phase(path):
    """One -phase series in input units, exactly as :func:`_load_magphase` reads it."""
    import numpy as np

    from fastfuncstuff.io.afni import load_nifti

    return np.asarray(load_nifti(path).get_fdata(dtype=np.float32))


def _magphase_quality(args, mags, phases_hz):
    """-phase_weight romeo: ROMEO's voxel quality of the inputs, else None."""
    if args.phase_weight != "romeo":
        return None
    import numpy as np

    from fastfuncstuff.processing.phase_unwrap import romeo_voxel_quality

    # Temporal means first (the score reads only those): converting every full series to
    # radians would copy each echo's whole phase stack just to average it.
    mean_mag = [np.asarray(m, np.float32).mean(axis=3, keepdims=True) for m in mags]
    mean_rad = [
        2 * np.pi * (te / 1000.0) * np.asarray(p, np.float32).mean(axis=3, keepdims=True)
        for p, te in zip(phases_hz, args.echo_times, strict=True)
    ]
    return romeo_voxel_quality(mean_mag, mean_rad, args.echo_times)


def _magphase_hz(args, phases) -> list:
    from fastfuncstuff.processing.phase_input import phase_to_hz

    return [
        phase_to_hz(p, te, args.phase_units) for p, te in zip(phases, args.echo_times, strict=True)
    ]


def _write_magphase_outputs(
    flow, args, components, phases, stem, ext, affine, out_tr, device, *, single=False
) -> None:
    """Corrected phase (input units) and the per-voxel phase share of the information.

    ``components`` are each echo's FINAL warp components, ``[(axis, field), ...]`` (one
    axis, or in-plane + partition), after any -detask change, so the phase moves exactly
    as the written magnitude did. ``phases`` are the input-unit arrays the run held --
    the injected copy under -inject_jitter, the file as given otherwise.
    """
    import numpy as np

    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import save_nifti
    from fastfuncstuff.processing.locomoco import _resample_once

    share_path = f"{stem}_phase_share{ext}"
    share = np.where(flow.brain.numpy(), flow.phase_share.numpy(), 0.0).astype(np.float32)
    with spinner(f"Writing {Path(share_path).name}"):
        save_nifti(share, share_path, affine=affine)
    if args.no_corrected:
        return
    for j, (ph, comps) in enumerate(zip(phases, components, strict=True)):
        corrected = _resample_once(
            ph,
            [f for _ax, f in comps],
            [ax for ax, _f in comps],
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
            desc=f"resample phase e{j + 1}",
        )
        out_path = entity_stem(stem, echo=None if single else j + 1, phase=True) + f"_locomoco{ext}"
        with spinner(f"Writing {Path(out_path).name}"):
            save_nifti(corrected.numpy(), out_path, affine=affine, tr=out_tr)


def _run_multiecho(
    args, pe_axis, slice_axis, dual, device, stem, ext, *, pe_axis2=None, slicewise=False
) -> int:
    """Multi-echo 3-D EPI: joint shared-field estimate, per-echo warp + corrected out."""
    import numpy as np

    if args.paired_ref:
        # The shared field is solved jointly across echoes against one reference per
        # echo; per-bin templates would have to be built per echo too. Refusing beats
        # silently reverting to the plain reference the user did not ask for.
        print(
            "❌ -ref paired is not wired for the multi-echo path (one shared field "
            "scaled per echo, so the templates would have to be per echo as well).",
            file=sys.stderr,
        )
        return 2

    from fastfuncstuff.cli_utils import spinner
    from fastfuncstuff.io.afni import load_nifti, save_nifti
    from fastfuncstuff.processing.locomoco import estimate_residual_flow_multiecho

    if dual:
        print("❌ -me_3depi is single phase-encode only (one -pe_dir).", file=sys.stderr)
        return 2
    if args.backend == "phase":
        print("❌ -me_3depi has no 'phase' backend; use -backend flow or xcorr.", file=sys.stderr)
        return 2
    if args.raw_input is not None or args.moco_matrix is not None:
        print("❌ -me_3depi is not compatible with the rotation-aware path yet.", file=sys.stderr)
        return 2
    if not args.echo_times:
        print("❌ -me_3depi requires -echo_times (one TE in ms per -input).", file=sys.stderr)
        return 2
    if len(args.echo_times) != len(args.input):
        print(
            f"❌ -echo_times has {len(args.echo_times)} values but {len(args.input)} inputs.",
            file=sys.stderr,
        )
        return 2
    if args.me_interecho_refine and not args.me_interecho:
        print(
            "❌ -me_interecho_refine is the second pass of -me_interecho; add -me_interecho "
            "(or use -refine for the plain temporal solve).",
            file=sys.stderr,
        )
        return 2
    if args.me_interecho_refine < 0:
        print("❌ -me_interecho_refine takes a non-negative round count.", file=sys.stderr)
        return 2
    # Argument-only -backend qwarp checks: fire BEFORE the (slow) data load, not after.
    if args.backend == "qwarp":
        if args.me_interecho:
            print(
                "❌ -backend qwarp needs a temporal reference; not valid with -me_interecho.",
                file=sys.stderr,
            )
            return 2
        if args.no_corrected:
            print(
                "❌ -backend qwarp builds its reference from the corrected series; drop -no_corrected.",
                file=sys.stderr,
            )
            return 2
        if args.final_qwarp:
            print(
                "❌ -backend qwarp already owns the field; -final_qwarp is redundant. Pick one.",
                file=sys.stderr,
            )
            return 2
    if args.phase:
        # a 3-D two-axis run (-pe_dir + -pe_dir2) is fine: in-plane + partition
        err = _magphase_arg_error(args, dual=False, slicewise=slicewise)
        if err:
            print(f"❌ -phase: {err}", file=sys.stderr)
            return 2

    datas = []
    affine = None
    for path in args.input:
        with spinner(f"Loading {Path(path).name}"):
            img = load_nifti(path)
            d = np.asarray(img.get_fdata(dtype=np.float32))
        if d.ndim != 4:
            print(f"❌ -input {path} must be 4D, got shape {d.shape}", file=sys.stderr)
            return 2
        if affine is None:
            affine = img.affine.copy()
            tr_sec = _resolve_tr(args, img) if args.events else None
            # Not gated on -events: every OUTPUT this run writes is on the source
            # series' own clock, whether or not the task-coupling design ran.
            out_tr = header_tr(img) or 0.0
        datas.append(d)

    # -detask filter/fit: cut the task out of the images the ESTIMATOR sees. The raw
    # `datas` are kept untouched -- the corrected series is re-resampled from them after
    # the solve, so the only thing the cut changes is what the estimator was allowed to
    # look at.
    phases_in = phases_hz = None
    if args.phase:
        try:
            phases_in = _load_magphase(args, datas)
        except ValueError as exc:
            print(f"❌ -phase: {exc}", file=sys.stderr)
            return 2
        phases_hz = _magphase_hz(args, phases_in)
        # Only the corrected-phase write needs the input-unit arrays, and the multi-echo
        # path never alters them (no -inject_jitter here): re-read each echo then rather
        # than hold the whole stack through the solve -- next to its Hz copy in rad
        # units, and next to its task-cut copy under -detask.
        phases_in = None

    est_datas, notch_note = datas, None
    if _detask_pre_estimation(args):
        # One notch basis for every echo. The band is a property of the DESIGN, not of
        # the data, and the estimator pools the echoes into one shared field -- so
        # filtering them with anything but the same basis would let the task back in
        # through whichever echo was treated differently.
        try:
            est_datas, notch_note, est_phases = _notch_estimation_data(
                datas, args, tr_sec, phases=phases_hz
            )
        except ValueError as exc:
            print(f"❌ -detask {_detask_mode_name(args)}: {exc}", file=sys.stderr)
            return 2
        if est_phases is not None:
            phases_hz = est_phases
            notch_note += "; the -phase fields got the same cut"
        print(f"   🔇 {notch_note}")
        if args.final_qwarp or args.backend == "qwarp":
            print(_qwarp_detask_note(args))

    smooth_sigma = 0.0
    hpf_sigma = 0.0
    if args.do_blur > 0 or args.hpf_spatial > 0:
        vox = np.linalg.norm(affine[:3, :3], axis=0)
        in_plane = [a for a in (0, 1, 2) if a != slice_axis]
        inplane_mm = float(np.mean([vox[in_plane[0]], vox[in_plane[1]]]))
        # -do_blur is FWHM (÷2.355 → σ); -hpf_spatial is already a σ (the removed scale).
        smooth_sigma = (args.do_blur / 2.35482) / max(inplane_mm, 1e-6) if args.do_blur > 0 else 0.0
        hpf_sigma = args.hpf_spatial / max(inplane_mm, 1e-6) if args.hpf_spatial > 0 else 0.0

    # Correlation-curve frame: bare -save_corr_curve (const -1) → middle frame.
    corr_curve_frame = None
    if args.save_corr_curve is not None:
        nt = datas[0].shape[3]
        corr_curve_frame = nt // 2 if args.save_corr_curve == -1 else args.save_corr_curve

    automask = not args.no_automask
    # main() already resolved the default; ref_explicit tells us whether the user chose it.
    if args.me_interecho and args.ref_explicit and not args.me_interecho_refine:
        print(
            f"   ℹ️  -ref '{args.ref_label}' is ignored under -me_interecho: there is no temporal "
            "template — each echo registers to its adjacent lower-TE echo at the same TR. "
            "(-me_interecho_refine adds a temporal pass, which does use it.)"
        )
    if args.me_fixed_scaling and args.me_flat_scaling:
        print(
            "❌ choose one of -me_fixed_scaling (TE ratio) or -me_flat_scaling (alpha=1).",
            file=sys.stderr,
        )
        return 2
    te_str = ", ".join(f"{t:g}" for t in args.echo_times)

    # Resolve -me_estimate_from (None → joint solve across all echoes).
    est_idx = None
    if args.me_estimate_from is not None:
        sel = str(args.me_estimate_from).lower()
        if sel == "last":
            est_idx = len(datas) - 1
        elif sel in ("mid", "middle"):
            est_idx = len(datas) // 2
        elif sel == "first":
            est_idx = 0
        else:
            try:
                est_idx = int(sel) - 1  # 1-based index
            except ValueError:
                print(
                    f"❌ -me_estimate_from must be last|mid|first|<index>, got {args.me_estimate_from!r}.",
                    file=sys.stderr,
                )
                return 2
        if not 0 <= est_idx < len(datas):
            print(
                f"❌ -me_estimate_from index resolves to echo {est_idx + 1}, outside 1..{len(datas)}.",
                file=sys.stderr,
            )
            return 2

    # -me_flat_scaling and -me_estimate_from CONTRADICT the inter-echo model (which is
    # linear-in-TE by construction, and estimates from every adjacent pair). -me_fixed_scaling
    # does not: it asks for exactly what inter-echo already imposes, so accept it — under
    # -me_interecho_refine it usefully carries that constraint into the temporal pass too.
    if args.me_interecho and (est_idx is not None or args.me_flat_scaling):
        which = "-me_estimate_from" if est_idx is not None else "-me_flat_scaling"
        print(
            f"❌ {which} contradicts -me_interecho: inter-echo pools every adjacent pair under "
            "a linear-in-TE scaling anchored at echo 1. Drop one.",
            file=sys.stderr,
        )
        return 2
    if args.me_interecho and args.me_fixed_scaling:
        note = (
            "; the refine pass has its own model (-me_refine_scaling, default affine)"
            if args.me_interecho_refine
            else " (no-op here)"
        )
        print(f"   ℹ️  -me_fixed_scaling is what -me_interecho already imposes{note}.")
    if args.me_refine_scaling != "affine" and not args.me_interecho_refine:
        print(
            "❌ -me_refine_scaling only applies to the -me_interecho_refine pass.",
            file=sys.stderr,
        )
        return 2

    # -backend qwarp: a flow -refine pass builds the refined median reference, then the
    # joint TE-scaled qwarp owns the whole field (raw echoes -> reference). The arg-only
    # validity checks already ran before the data load.
    qwarp_backend = args.backend == "qwarp"
    qwarp_ref_mode, qwarp_refine = _qwarp_template_args(args, qwarp_backend)
    # The estimator that runs is the reference-building pass (flow for the qwarp backend).
    prepass_backend = "flow" if qwarp_backend else args.backend

    print_cli_header("ffs_locomoco", "Residual nonlinear motion correction")
    print_cli_section("Configuration", leading_blank=False)
    print(
        f"   multi-echo ({'2-D slicewise' if slicewise else '3-D'}): "
        f"{len(datas)} echoes, shape={datas[0].shape}, device={device}"
    )
    print(f"   data resampling kernel: {_warp_kernel_label(args.warp_interp, args.warp_radius)}")
    if args.jacobian:
        print("   jacobian: on, per echo from its own TE-scaled field")
    if args.me_interecho:
        mode, scaling = "inter-echo (align stack per TR)", "linear-in-TE (anchor=echo1)"
        if args.me_interecho_refine:
            mode += f" + temporal refine ×{args.me_interecho_refine}"
            scaling += f" → refine {args.me_refine_scaling}"
    else:
        mode = f"scaled from echo {est_idx + 1}" if est_idx is not None else "joint solve"
        if args.me_flat_scaling:
            scaling = "flat(alpha=1)"
        elif args.me_fixed_scaling or est_idx is not None:
            scaling = "fixed(TE)"
        else:
            scaling = "learned"
    if args.match != "none":
        if qwarp_backend:
            # No flow estimate runs, and qwarp registers raw data under a per-patch
            # correlation that is already invariant to a smooth gain.
            print(
                f"   ⚠️  -match {args.match} needs a flow/phase estimate; -backend qwarp "
                "registers the RAW frames, so it is IGNORED."
            )
        elif args.me_interecho and not args.me_interecho_refine:
            # The inter-echo pass registers echo to echo, never frame to frame, so there
            # is no cross-TIME comparison for -match to fix; -me_match is its knob.
            print(
                f"   ⚗️  cross-TE intensity match: {args.me_match} "
                f"(σ={args.me_match_sigma:g}vox) — -match {args.match} is inert without "
                "-me_interecho_refine (the inter-echo pass has no temporal reference)."
            )
        else:
            print(
                f"   ⚗️  estimation intensity match: {args.match} "
                f"(σ={args.match_sigma:g}vox, cross-TIME, per echo)"
            )
    if pe_axis2 is not None:
        # Two axes carry two DIFFERENT laws, and only the partition one is settable:
        # the primary PE row is pinned alpha=1 by construction. A bare "scaling=fixed(TE)"
        # reads as if it applied to both, so name the axis each law belongs to.
        scaling = f"primary PE flat(alpha=1) / partition {scaling}"
    # ref / refine are temporal-template knobs — inert under inter-echo unless its
    # temporal refine pass runs, which is a genuine template-based solve.
    ie_only = args.me_interecho and not args.me_interecho_refine
    ref_note = "ref=n/a" if ie_only else f"ref={args.ref_label}"
    if ie_only:
        refine_note = "refine=n/a"
    elif args.me_interecho:
        refine_note = f"refine={args.me_interecho_refine} (temporal pass)"
    else:
        refine_note = f"refine={args.refine}"
    if qwarp_backend:
        # qwarp owns the whole field and the reference is a plain median of the raw
        # echoes (no flow estimation), so the flow-tuning / ref / refine flags don't apply.
        print(
            f"   TEs [{te_str}] ms, PE {_pe_label(args)} (axis {pe_axis}), backend=qwarp "
            f"(no flow pass), template={qwarp_ref_mode} of the echoes, "
            f"refine={qwarp_refine}, scaling={scaling}, "
            f"automask={'on' if automask else 'off'}"
        )
        print(
            f"   🪄 qwarp field: minpatch={_axis_txt(args.qwarp_minpatch)}, "
            f"levels={args.qwarp_levels}, "
            f"iters={args.qwarp_iters}, cost={args.qwarp_cost}, optimizer={args.qwarp_optimizer}"
        )
    else:
        print(
            f"   TEs [{te_str}] ms, PE {_pe_label(args)} (axis {pe_axis}), backend={args.backend}, "
            f"{ref_note}, mode={mode}, scaling={scaling}, "
            f"levels={_axis_txt(args.levels)}, iters={args.iters}, {refine_note}, "
            f"automask={'on' if automask else 'off'}"
        )
    if hpf_sigma > 0:
        print(f"   ⚗️  estimation spatial high-pass: {args.hpf_spatial}mm (σ={hpf_sigma:.2f}vox)")
    # The inter-echo mode has no temporal reference, so the refine bias warning is moot.
    # The qwarp backend has its own template-refine loop and its own note below.
    if qwarp_backend and qwarp_refine == 0:
        print(
            f"   ℹ️  qwarp refine=0: the template ('{qwarp_ref_mode}' of the uncorrected echoes) still "
            "carries the distortion, so it is blurred by it and biases the field LOW — add "
            "-refine 1 (the default) or more to rebuild it from the corrected series."
        )
    if args.refine == 0 and not args.me_interecho and not qwarp_backend:
        print(
            f"   ℹ️  refine=0: the reference ('{args.ref_label}') is built from the un-corrected "
            "frames, so it still carries the wiggle and biases displacement LOW — add "
            "-refine 2/-superhard for full magnitude."
        )

    # What qwarp registers: the estimator's task-cut copy unless -qwarp_uncut. The
    # output is always resampled from `datas`.
    qwarp_datas = est_datas if _qwarp_sees_cut(args) else datas
    magphase_flow = None
    if phases_hz is not None:
        from fastfuncstuff.processing.locomoco_magphase import (
            estimate_partition_flow_magphase,
            magphase_me_result,
        )

        # Two axes: pe_axis is the in-plane PE (the same at every echo), pe_axis2 the
        # TE-scaled partition. -pe_dir2 alone has already been collapsed onto pe_axis.
        part_axis, ip_axis = (pe_axis2, pe_axis) if pe_axis2 is not None else (pe_axis, None)
        # Estimated from the (possibly task-cut) copies; magphase_me_result below
        # resamples the untouched `datas`, so no detask re-derivation is needed after.
        magphase_flow = estimate_partition_flow_magphase(
            est_datas,
            phases_hz,
            args.echo_times,
            part_axis,
            inplane_axis=ip_axis,
            window_sigma=float(args.window[0]),
            n_iters=args.iters,
            refine_rounds=args.refine,
            mag_nuisance=_magphase_mag_nuisance(args),
            phase_nuisance=args.phase_field_nuisance,
            phase_hpf_sigma=_magphase_hpf_vox(args, affine, len(datas)),
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            phase_quality=_magphase_quality(args, est_datas, phases_hz),
            converge=args.converge,
            device=device,
        )
        del phases_hz
        result = magphase_me_result(
            datas,
            magphase_flow,
            args.echo_times,
            part_axis,
            slice_axis,
            want_corrected=_estimator_wants_corrected(args),
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )
    elif qwarp_backend:
        # qwarp owns the whole field, so the flow ESTIMATION is skipped entirely: the
        # reference is a plain temporal median of the raw echoes (correct when the inputs
        # are already moco'd/NORDIC'd). Use -backend flow -final_qwarp for flow refinement.
        from fastfuncstuff.processing.locomoco import make_raw_reference_me_result

        result = make_raw_reference_me_result(
            qwarp_datas,
            args.echo_times,
            pe_axis,
            slice_axis,
            flat_scaling=args.me_flat_scaling,
        )
    elif args.me_interecho:
        from fastfuncstuff.processing.locomoco import estimate_residual_flow_me_interecho

        result = estimate_residual_flow_me_interecho(
            est_datas,
            args.echo_times,
            pe_axis,
            slice_axis,
            backend=prepass_backend,
            smooth_sigma=smooth_sigma,
            n_levels=args.levels,
            n_iters=args.iters,
            window_sigma=args.window,
            max_shift=args.max_shift,
            trial_step=args.xcorr_step,
            automask=automask,
            automask_sigma=args.automask_sigma,
            noshift_margin=args.noshift_margin,
            reg_sigma=args.reg_sigma,
            peak_mode="argmax" if args.argmax else "first_peak",
            search_min_steps=args.search_min_steps,
            save_corr_curve=corr_curve_frame,
            hpf_sigma=hpf_sigma,
            match=args.me_match,
            match_sigma=args.me_match_sigma,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )
        if args.me_interecho_refine:
            from fastfuncstuff.processing.locomoco import refine_interecho_temporally

            result = refine_interecho_temporally(
                result,
                est_datas,
                args.echo_times,
                pe_axis,
                slice_axis,
                refine_rounds=args.me_interecho_refine,
                ref_mode=args.ref,
                backend=prepass_backend,
                smooth_sigma=smooth_sigma,
                n_levels=args.levels,
                n_iters=args.iters,
                window_sigma=args.window,
                max_shift=args.max_shift,
                trial_step=args.xcorr_step,
                converge=args.converge,
                converge_rel=args.converge_rel,
                first_n=args.first_n,
                automask=automask,
                automask_dilate=args.automask_dilate,
                automask_sigma=args.automask_sigma,
                coverage_erode=None if args.nocoverage else args.coverage_erode,
                scaling=args.me_refine_scaling,
                match=args.match,
                match_sigma=args.match_sigma,
                ngf_eta_q=args.match_eta_q,
                noshift_margin=args.noshift_margin,
                reg_sigma=args.reg_sigma,
                peak_mode="argmax" if args.argmax else "first_peak",
                search_min_steps=args.search_min_steps,
                warp_interp=args.warp_interp,
                warp_radius=args.warp_radius,
                hpf_sigma=hpf_sigma,
                want_corrected=_estimator_wants_corrected(args),
                device=device,
            )
    elif est_idx is not None:
        from fastfuncstuff.processing.locomoco import estimate_residual_flow_me_scaled

        result = estimate_residual_flow_me_scaled(
            est_datas,
            args.echo_times,
            est_idx,
            pe_axis,
            slice_axis,
            ref_mode=args.ref,
            backend=prepass_backend,
            smooth_sigma=smooth_sigma,
            n_levels=args.levels,
            n_iters=args.iters,
            window_sigma=args.window,
            max_shift=args.max_shift,
            trial_step=args.xcorr_step,
            refine_rounds=args.refine,
            converge=args.converge,
            converge_rel=args.converge_rel,
            first_n=args.first_n,
            automask=automask,
            automask_dilate=args.automask_dilate,
            automask_sigma=args.automask_sigma,
            coverage_erode=None if args.nocoverage else args.coverage_erode,
            flat_scaling=args.me_flat_scaling,
            noshift_margin=args.noshift_margin,
            reg_sigma=args.reg_sigma,
            peak_mode="argmax" if args.argmax else "first_peak",
            search_min_steps=args.search_min_steps,
            match=args.match,
            match_sigma=args.match_sigma,
            ngf_eta_q=args.match_eta_q,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            hpf_sigma=hpf_sigma,
            device=device,
        )
    else:
        result = estimate_residual_flow_multiecho(
            est_datas,
            args.echo_times,
            pe_axis,
            slice_axis,
            ref_mode=args.ref,
            backend=prepass_backend,
            smooth_sigma=smooth_sigma,
            n_levels=args.levels,
            n_iters=args.iters,
            window_sigma=args.window,
            max_shift=args.max_shift,
            trial_step=args.xcorr_step,
            refine_rounds=args.refine,
            converge=args.converge,
            converge_rel=args.converge_rel,
            first_n=args.first_n,
            automask=automask,
            automask_dilate=args.automask_dilate,
            automask_sigma=args.automask_sigma,
            coverage_erode=None if args.nocoverage else args.coverage_erode,
            learn_scaling=not args.me_fixed_scaling,
            flat_scaling=args.me_flat_scaling,
            noshift_margin=args.noshift_margin,
            reg_sigma=args.reg_sigma,
            peak_mode="argmax" if args.argmax else "first_peak",
            search_min_steps=args.search_min_steps,
            save_corr_curve=corr_curve_frame,
            want_corrected=_estimator_wants_corrected(args),
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            hpf_sigma=hpf_sigma,
            match=args.match,
            match_sigma=args.match_sigma,
            ngf_eta_q=args.match_eta_q,
            pe_axis2=pe_axis2,
            slicewise=slicewise,
            device=device,
        )

    if qwarp_backend or args.final_qwarp:
        if args.final_qwarp and args.me_interecho:
            raise SystemExit(
                "-final_qwarp needs a temporal reference; not supported with -me_interecho."
            )
        if args.final_qwarp and args.no_corrected:
            raise SystemExit("-final_qwarp polishes the corrected series; drop -no_corrected.")
        from fastfuncstuff.processing.locomoco import polish_me_result, resample_from_raw

        if args.final_qwarp and qwarp_datas is not est_datas:
            # -qwarp_uncut: the polish moves the corrected series, which the estimator
            # resampled from its task-cut copy. Rebuild it from the uncut input.
            for j, res_j in enumerate(result.per_echo):
                result.per_echo[j] = resample_from_raw(
                    res_j,
                    datas[j],
                    warp_interp=args.warp_interp,
                    warp_radius=args.warp_radius,
                    device=device,
                    desc=f"uncut resample e{j + 1}",
                )
        if qwarp_backend:
            print(
                f"🪄 qwarp backend: registering echoes to their {qwarp_ref_mode} "
                f"template ({qwarp_refine + 1} pass{'es' if qwarp_refine else ''})..."
            )
        else:
            print("🪄 Polishing residual with joint TE-scaled qwarp...")
        result = polish_me_result(
            result,
            minpatch=args.qwarp_minpatch,
            n_levels=args.qwarp_levels,
            iters=args.qwarp_iters,
            cost=args.qwarp_cost,
            optimizer=args.qwarp_optimizer,
            compile=args.qwarp_compile,
            full=qwarp_backend,
            ref_mode=qwarp_ref_mode,
            refine=qwarp_refine,
            slicewise=False,  # -me_3depi is 3-D-acquired: through-plane continuity is real
            raw_datas=datas,
            source_datas=qwarp_datas,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )

    # qwarp already resampled its output from `datas`; so did the mag+phase result.
    if (
        _detask_pre_estimation(args)
        and not (qwarp_backend or args.final_qwarp)
        and magphase_flow is None
    ):
        # The estimator was shown task-cut images (notched or design-projected), so the
        # series it warped carries that cut too. Re-derive it from the untouched input
        # with the same field.
        from fastfuncstuff.processing.locomoco import resample_from_raw

        # EVERY echo, not just the first. Each per-echo series was warped from the
        # task-cut copy the estimator saw, so re-deriving only echo 1 would ship one
        # raw-derived echo alongside E-1 cut ones.
        for j, res_j in enumerate(result.per_echo):
            result.per_echo[j] = resample_from_raw(
                res_j,
                datas[j],
                warp_interp=args.warp_interp,
                warp_radius=args.warp_radius,
                device=device,
                desc=f"detask resample e{j + 1}",
            )

    # Two-axis extras. Echo 1 carries alpha = 1 on BOTH axes (primary PE is flat by
    # construction, and the partition law is normalised to echo 1), so its per-echo
    # fields ARE the shared fields — the coupling measured on it is the shared-field
    # coupling, not one echo's view of it.
    # The echo MEAN, for the same reason the task diagnostic below uses it: the brain
    # mask this derives is a tissue mask, and the shortest echo gives the weakest
    # contrast to build it from.
    from fastfuncstuff.processing.locomoco import echo_mean as _echo_mean

    echo_mean = _echo_mean(datas)
    _write_dual_axis_diagnostics(result.per_echo[0], stem, ext, affine, args, echo_mean)

    if _task_stage_on(args) and tr_sec:
        result = _me_task_stage(result, datas, echo_mean, stem, ext, affine, args, tr_sec, device)

    print_cli_section("Outputs")
    as_5d = args.warp_format == "5d"
    # The task-fit "after" is measured on the echo MEAN, because the "before" was
    # (echo_mean above): comparing a single echo against a mean would mostly report the
    # contrast difference between them. Accumulated in the loop that already
    # materializes each echo's corrected series rather than a second pass over all of
    # them.
    corr_sum = None
    echo_corrected: list[torch.Tensor] = []
    for j, res in enumerate(result.per_echo):
        estem = entity_stem(stem, echo=j + 1)
        # -me_shared_warp: the fields are written once, from echo 1 (alpha 1), under the
        # run's own names; every other echo's is that one scaled by its alpha.
        fstem = stem if args.me_shared_warp else estem
        write_fields = j == 0 or not args.me_shared_warp
        if not args.no_warp and write_fields:
            from fastfuncstuff.processing.medic import save_medic_warp

            # EVERY component, exactly as the single-echo path does. A dual-encode or
            # rotation-aware result carries 2-3 axes, and writing only the first ships a
            # warp that silently omits one of them -- the corrected series would be
            # right while the saved warp, the thing applied to other data, is not.
            (primary_axis, primary_disp), *rest = res.warp_components()
            with spinner(f"Writing {Path(fstem).name}_warp{ext}"):
                save_medic_warp(
                    primary_disp,
                    primary_axis,
                    affine,
                    fstem,
                    nii_ext=ext,
                    as_5d=as_5d,
                    extra_components=[(d, a) for a, d in rest],
                )
        # Materialized once per echo for both the write and the QC maps below --
        # see the single-echo block for why the repeat call is not free.
        want_corrected = (
            not args.no_corrected
            or (_want_qc(args) and _want_corrected_qc(args))
            # The echo mean feeds the task-fit "after" (measured on the same echo mean
            # the "before" was) and the per-PC data-variance table.
            or getattr(args, "_task_after", None) is not None
            or args.want_pcs is not None
            or args.save_echo_corr
            or (j == 0 and (args.save_mean or args.save_max or args.save_min or args.save_median))
        )
        corrected_series = res.corrected_series() if want_corrected else None
        if corrected_series is not None and args.jacobian:
            from fastfuncstuff.processing.locomoco import apply_pe_jacobian

            # Each echo from its OWN field, alpha_e*w: a later echo is displaced further,
            # so its Jacobian departs further from 1. Before the echo mean, so the
            # task-fit "after" and the PC table see the series that is written.
            apply_pe_jacobian(res, corrected_series)
        if corrected_series is not None and (
            getattr(args, "_task_after", None) is not None or args.want_pcs is not None
        ):
            corr_sum = corrected_series.clone() if corr_sum is None else corr_sum + corrected_series
        if not args.no_corrected:
            assert corrected_series is not None
            corr_path = f"{estem}_locomoco{ext}"
            with spinner(f"Writing {Path(corr_path).name}"):
                save_nifti(
                    _neg_clip(corrected_series.numpy(), args.allow_neg),
                    corr_path,
                    affine=affine,
                    tr=out_tr,
                )
        if j == 0 and corrected_series is not None:
            # Echo 1's reductions under the single-echo names: it is the echo the rest
            # of a pipeline registers from (ffs_autoproc aligns from _locomoco_mean).
            from fastfuncstuff.processing.censor import afni_median

            for want, which, reduce in (
                (args.save_mean, "mean", lambda s: s.mean(dim=-1)),
                (args.save_max, "max", lambda s: s.amax(dim=-1)),
                (args.save_min, "min", lambda s: s.amin(dim=-1)),
                (args.save_median, "median", lambda s: afni_median(s, dim=-1)),
            ):
                if want:
                    out_path = f"{stem}_locomoco_{which}{ext}"
                    with spinner(f"Writing {Path(out_path).name}"):
                        save_nifti(
                            _neg_clip(reduce(corrected_series).numpy(), args.allow_neg),
                            out_path,
                            affine=affine,
                        )
        if not args.no_flow and write_fields:
            if res.pe_axis2 is not None:
                for label, _axis, field in res.pe_displacements():
                    fpath = f"{fstem}_flow_{label}{ext}"
                    with spinner(f"Writing {Path(fpath).name}"):
                        save_nifti(field.numpy(), fpath, affine=affine, tr=out_tr)
            else:
                flow_path = f"{fstem}_flow{ext}"
                with spinner(f"Writing {Path(flow_path).name}"):
                    save_nifti(res.pe_displacement().numpy(), flow_path, affine=affine, tr=out_tr)
        if _want_qc(args):
            corrected = (
                corrected_series.numpy()
                if corrected_series is not None and _want_corrected_qc(args)
                else None
            )
            _write_qc_diag(
                args, corrected, datas[j], f"{estem}_locomoco", f"{estem}_orig", ext, affine
            )
        if args.save_echo_corr:
            # Held after the Jacobian, so the QC measures the series that was written.
            echo_corrected.append(corrected_series)
        del corrected_series

    if args.save_echo_corr:
        _save_echo_corr(datas, echo_corrected, stem, ext, affine, args, out_tr, device)
    del echo_corrected

    echo_mean_corr = None if corr_sum is None else corr_sum / len(result.per_echo)
    del corr_sum
    pc_scores, pc_note = (None, "")

    # Shared scaling diagnostic: learned alpha vs echo time, and the linearity r².
    alpha_path = f"{stem}_locomoco_alpha.1D"
    with open(alpha_path, "w") as f:
        f.write("# ffs_locomoco multi-echo per-echo scaling (alpha_e · shared field)\n")
        f.write(f"# linear-in-TE r² = {result.linearity_r2:.6f}\n")
        f.write(f"# echo_TE_ms   {result.alpha_label}\n")
        for te_v, a_v in zip(result.echo_times.tolist(), result.alpha.tolist(), strict=True):
            f.write(f"  {te_v:10.4f}  {a_v:12.6f}\n")

    if args.want_pcs is not None:
        # PCs of the SHARED fields: every echo's warp is alpha_e·(shared field), so all
        # echoes share these temporal regressors. Taken from echo 1, whose alpha is 1 on
        # BOTH axes -- so its per-echo fields ARE the shared ones, and a two-axis run
        # contributes both. Passing w_field alone, as this did, silently dropped the
        # primary-PE field from a dual multi-echo run's regressors. In memory regardless
        # of -no_warp.
        pc_scores, pc_note = _write_warp_pcs(
            [(ax, f) for _, ax, f in result.per_echo[0].pe_displacements()],
            stem,
            args.want_pcs,
            per_axis=args.pcs_per_axis,
            label_of=_pc_axis_labels(result.per_echo[0], args),
            data=echo_mean_corr,
            args=args,
            device=device,
        )
    if echo_mean_corr is not None:
        _write_data_task_after(echo_mean_corr, stem, args, pc_scores, pc_note)
    elif getattr(args, "_task_after", None) is not None:
        _write_data_task_after(None, stem, args)
    del echo_mean_corr

    _write_xcorr_diagnostics(result, stem, ext, affine, args)
    if magphase_flow is not None:
        # One echo at a time, both sides: an echo's components are scaled copies of the
        # shared field, and its phase is re-read from disk.
        _write_magphase_outputs(
            magphase_flow,
            args,
            (res.warp_components() for res in result.per_echo),
            (_read_phase(path) for path in args.phase),
            stem,
            ext,
            affine,
            out_tr,
            device,
        )

    print_cli_footer("ffs_locomoco")
    return 0


def _parse(argv: list[str], namespace: argparse.Namespace | None = None) -> argparse.Namespace:
    """Parse one ffs_locomoco command line. Shared by the solo path and by every
    -batch manifest line, so a batched run is byte-identical to a solo one."""
    from fastfuncstuff.processing.locomoco import normalize_axis_argv

    args = create_parser().parse_args(
        normalize_axis_argv(
            argv,
            {
                "-pe_dir",
                "-pe_dir1",
                "-pe",
                "-pe_dir2",
                "-partition_dir",
                "-partition",
                "-slice_axis",
                "-slice",
            },
        ),
        namespace or argparse.Namespace(),
    )
    check_bids_event_args(args)
    return args


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    """Concrete output paths a solo run of ``args`` would write, for -batch_skip.

    The warp is the estimate itself; the lane reductions are checked alongside it
    because a working directory from before those flags existed has the warp but
    not the images the next stage reads."""
    if not args.prefix:
        return []
    stem, ext = _split_prefix(args.prefix)
    inputs = args.input if isinstance(args.input, list) else [args.input]
    if (args.me_3depi or len(inputs) > 1) and not getattr(args, "me_shared_warp", False):
        # multi-echo writes one warp per echo (each TE-scaled), none for the run
        outs = [entity_stem(stem, echo=j + 1) + f"_warp{ext}" for j in range(len(inputs))]
    else:
        outs = [f"{stem}_warp{ext}"]
    for which in ("mean", "max", "min", "median"):
        if getattr(args, f"save_{which}", False):
            outs.append(f"{stem}_locomoco_{which}{ext}")
    return outs


def _guard_options(args: argparse.Namespace):
    if not args.noise_guard:
        return None
    from fastfuncstuff.processing.locomoco_guard import GuardOptions

    return GuardOptions(
        args.noise_guard,
        windows=args.guard_windows,
        groups=args.guard_groups[0],
        patch_groups=args.guard_groups[1],
        patches=tuple(args.guard_patches),
    )


def _report_holdout(solve, data, pe_axes: list[int], slice_axis: int, stem: str) -> bool:
    """Print and save the unseen-column check for the estimator ``solve``."""
    from fastfuncstuff.processing.locomoco_guard import holdout_score, split_axis_for

    def fit(columns):
        res = solve(
            columns,
            verbose=False,
            save_corr_curve=None,
            save_refine_templates=False,
            est_lev_fwhm=False,
        )
        return [(axis, field) for _, axis, field in res.pe_displacements()]

    print_cli_section("Unseen-column check (-holdout, EXPERIMENTAL)")
    try:
        split = split_axis_for(pe_axes, None if len(pe_axes) == 2 else slice_axis)
        score = holdout_score(data, fit, split)
    except ValueError as exc:
        print(f"❌ -holdout: {exc}", file=sys.stderr)
        return False
    lines = [
        "Refit on every 4th image column; variance change over time (drift removed):",
        f"  columns it was fitted to   {score['fitted']:+7.2f} %",
        f"  columns it never saw       {score['unseen']:+7.2f} %",
    ]
    if score["unseen"] > 0:
        lines.append("  The unseen columns got WORSE: most of this field is noise.")
    print("\n".join("   " + ln for ln in lines))
    Path(f"{stem}_locomoco_holdout.txt").write_text("\n".join(lines) + "\n")
    return True


def _guard_arg_error(
    args: argparse.Namespace, *, me_mode: bool, rotaware: bool, dual: bool
) -> str | None:
    """Why this run cannot take ``-noise_guard`` / ``-holdout``, or None."""
    if not (args.noise_guard or args.holdout):
        return None
    flag = "-noise_guard" if args.noise_guard else "-holdout"
    blockers = {
        "several echoes": me_mode,
        "rotation-aware mode": rotaware,
        "-phase": bool(args.phase),
        "-backend qwarp": args.backend == "qwarp",
        "-final_qwarp": args.final_qwarp,
        "-ref paired": args.paired_ref,
    }
    if args.noise_guard:
        blockers |= {
            f"-backend {args.backend}": args.backend != "flow",
            f"-ref {args.ref}": args.ref in ("first_mean", "first_median"),
            "-full_2d": args.full_2d,
            "two in-plane encode axes on a 2-D run": dual,
            "-pe_null": args.pe_null is not None,
            "-do_blur": args.do_blur > 0,
            "-hpf_spatial": args.hpf_spatial > 0,
            "-match": args.match != "none",
            "-save_refine_templates": args.save_refine_templates,
            "-est_lev_fwhm": args.est_lev_fwhm,
        }
    clash = [name for name, on in blockers.items() if on]
    if clash:
        return f"{flag} is experimental and does not work with {', '.join(clash)} yet."
    if args.noise_guard in ("groups", "blend") and args.is_3dacq:
        return f"-noise_guard {args.noise_guard} is 2-D multi-slice only; use brake for 3-D EPI."
    windows = args.guard_windows
    if windows and (min(windows) <= 0 or list(windows) != sorted(windows, reverse=True)):
        return "-guard_windows must be positive and go from wide to narrow."
    if min(args.guard_groups) < 2 or any(p < 8 for p in args.guard_patches):
        return "-guard_groups needs at least 2, and -guard_patches at least 8 voxels."
    return None


def _validate_batch_run(run_args: argparse.Namespace) -> None:
    """Per-run validation for a batch job: needs -input/-prefix."""
    missing = [f for f in ("input", "prefix") if not getattr(run_args, f, None)]
    if missing:
        raise ValueError("run is missing " + ", ".join("-" + m for m in missing))


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    args = _parse(raw)

    if args.batch is not None or args.batch_run:
        # A locomoco run is a real chunk of GPU work, but the flow backend's
        # torch.compile warmup is paid per PROCESS — over a session's worth of
        # runs that dominates. One process warms up once and reuses the kernels.
        run_batch_jobs(
            tool="ffs_locomoco",
            jobs=collect_batch_jobs(args.batch, args.batch_run),
            device=setup_device(args.device, tf32=REGISTRATION_TF32),
            parse_line=lambda line, base: _parse(shlex.split(line), base),
            defaults=args,
            # _dispatch_run reports bad requests with a nonzero return, not an
            # exception; the batch runner only counts raises, so translate.
            dispatch=_dispatch_raising,
            validate=_validate_batch_run,
            is_nested=lambda ra: ra.batch is not None or ra.batch_run is not None,
            expected_outputs=_expected_outputs,
            skip_existing=args.batch_skip,
        )
        return 0

    try:
        _validate_batch_run(args)
    except ValueError as exc:
        print(
            f"❌ {exc} (or use -batch FILE / -batch_run ARGS).",
            file=sys.stderr,
        )
        return 2

    return _dispatch_run(args, None)


def _dispatch_raising(args: argparse.Namespace, device: torch.device) -> None:
    rc = _dispatch_run(args, device)
    if rc:
        raise ValueError(f"run exited {rc}")


def _dispatch_run(args: argparse.Namespace, device: torch.device | None) -> int:
    """Estimate one dataset's residual motion (the whole per-input body).

    ``device`` is None on the solo path (resolve it here) and pre-resolved by the
    batch runner, so the batch chooses a device once for all of its runs."""
    preset = _apply_preset(args)

    # -detask has nothing to key on without a design, and the task stage it lives in is
    # gated on -events — so a lone -detask is a silent no-op all the way through. Say so
    # here rather than let a run finish looking de-tasked.
    try:
        args.detask_field, args.detask_widen, args.detask_fit = parse_detask(args.detask)
        args.detask_ica = bool(args.detask) and str(args.detask).strip().lower().startswith("ica")
        parse_warp_recon(args.warp_recon)
        # Resolved here only to reject a bad value up front; the scan re-reads it.
        _task_scan_rank(args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2
    if args.reject is not None and str(args.task_comps).strip().lower() == "off":
        print(
            "❌ -reject sets the SPATIAL threshold for a component decomposition, and "
            "-task_comps off turns off the only one that would run. Drop -task_comps "
            "off, or pass -detask ica / -warp_recon pcs.",
            file=sys.stderr,
        )
        return 2
    if args.reject is not None and not args.events:
        print(
            "❌ -reject needs -events: it scores each component against WHERE the task "
            "response is, which the design defines.",
            file=sys.stderr,
        )
        return 2
    if args.task_qc and not args.events:
        print(
            "❌ -task_qc needs -events: the diagnostic fits the design they define.",
            file=sys.stderr,
        )
        return 2
    if args.detask and not args.events:
        print(
            "❌ -detask needs -events (the task-locked part is defined by the design); "
            "nothing would be removed.",
            file=sys.stderr,
        )
        return 2

    # Multi-echo 3-D EPI is a single 3-D-acquired solve, so (like -is_3dacq) the PE
    # direction is allowed to coincide with the slice axis.
    me_mode = args.me_3depi or len(args.input) > 1
    if args.me_shared_warp and not me_mode:
        print("❌ -me_shared_warp shares one field across echoes; it needs multi-echo input.",
              file=sys.stderr)  # fmt: skip
        return 2

    # Rotation-aware mode (both raw + matrices) defaults its reference to the temporal
    # MAX (fills FoV dropout, high-signal anchor); the plain path stays on the mean.
    rotaware = args.raw_input is not None or args.moco_matrix is not None
    # Stash explicitness BEFORE defaulting: the multi-echo path runs later and can only
    # tell "the user asked for this reference" from "nobody set one" via this flag.
    args.ref_explicit = args.ref is not None
    if args.ref is None:
        args.ref = "max" if rotaware else "median"
    # "paired[_stat]" selects the BINS; the statistic within a bin is an independent
    # axis, so it is split off here and the library keeps taking a plain ref_mode.
    # Same compound-name shape as the existing first_mean / first_median.
    args.paired_ref, args.ref, args.ref_label = parse_ref_mode(args.ref)

    from fastfuncstuff.io.afni import load_nifti, save_nifti
    from fastfuncstuff.processing.locomoco import estimate_residual_flow, resolve_pe_axis

    # ── which encode axes are we solving? ────────────────────────────────────
    # -pe_dir1 is the PRIMARY (in-plane) phase encode; -pe_dir2 the PARTITION. Two values
    # on -pe_dir is shorthand for both. The explicit -pe_dir2 flag implies 3-D acquisition
    # (a partition direction is a 3-D concept), and so does the two-value shorthand: 2-D
    # multi-slice data has ONE phase-encode axis, corrected slicewise or with -not_slicewise.
    if not args.pe_dir and args.pe_dir2 is None:
        print(
            "❌ give at least one encode direction: -pe_dir1 (primary phase encode) "
            "and/or -pe_dir2 (partition).",
            file=sys.stderr,
        )
        return 2
    null_axis = resolve_pe_axis(args.pe_null) if args.pe_null else None
    pe1_list = [resolve_pe_axis(d) for d in (args.pe_dir or [])]
    if len(pe1_list) > 2:
        print(f"❌ -pe_dir takes 1 or 2 directions, got {len(pe1_list)}.", file=sys.stderr)
        return 2
    if len(pe1_list) == 2 and args.pe_dir2 is not None:
        print(
            "❌ give EITHER two directions to -pe_dir (shorthand) OR -pe_dir2, not both.",
            file=sys.stderr,
        )
        return 2
    partition_only = False
    if len(pe1_list) == 2:
        pe_axis, pe_axis2 = pe1_list
        args.is_3dacq = True
    elif not pe1_list:
        # -pe_dir2 alone: a single-axis solve along the PARTITION direction (e.g. the
        # primary axis is already corrected, by MEDIC or a fieldmap). Downstream this is
        # an ordinary one-axis run; only the labelling and the multi-echo scaling law
        # differ, so collapse it onto pe_axis and remember which axis it really is.
        pe_axis = resolve_pe_axis(args.pe_dir2)
        pe_axis2 = None
        partition_only = True
        args.is_3dacq = True
    else:
        pe_axis = pe1_list[0]
        pe_axis2 = resolve_pe_axis(args.pe_dir2) if args.pe_dir2 is not None else None
        if pe_axis2 is not None:
            args.is_3dacq = True
    two_axes = pe_axis2 is not None
    if two_axes and pe_axis == pe_axis2:
        print(
            f"❌ the primary PE and partition directions must differ, both resolved to "
            f"axis {pe_axis}.",
            file=sys.stderr,
        )
        return 2
    # `dual` = the LEGACY 2-D multi-slice two-in-plane-axis mode (one in-plane vector).
    # `dual3d` = the 3-D joint solve: two physically distinct artifacts, solved
    # simultaneously and independently.
    dual = two_axes and not args.is_3dacq
    dual3d = two_axes and args.is_3dacq
    pe_axes = [pe_axis, pe_axis2] if two_axes else [pe_axis]
    if (rc := _resolve_axis_flags(args, len(pe_axes), partition_only)) is not None:
        return rc
    args.warp_interp = _resolve_warp_interp(args.warp_interp, rotaware=rotaware)

    if me_mode:
        if two_axes and (args.me_interecho or args.me_estimate_from is not None):
            which = "-me_interecho" if args.me_interecho else "-me_estimate_from"
            print(
                f"❌ {which} is single encode-axis only; drop -pe_dir2 (or the second "
                f"-pe_dir) to use it.",
                file=sys.stderr,
            )
            return 2
        me_is_3d = args.me_3depi or args.is_3dacq
        if me_is_3d and args.pe_dir2 is None and not two_axes and not args.me_flat_scaling:
            # -pe_dir used to mean the PARTITION axis under -me_3depi. It now means the
            # primary PE axis everywhere. Remapping silently would point an existing
            # command line at a different physical axis and still produce plausible
            # output, so make the rename explicit instead. -me_flat_scaling is exempt:
            # it explicitly asks for a TE-INDEPENDENT solve, which is what the primary
            # PE axis is, so `-pe_dir X -me_flat_scaling` is an unambiguous request.
            print(
                f"❌ -me_3depi: -pe_dir now means the PRIMARY phase-encode axis "
                f"(it used to mean the partition axis). For the TE-scaled partition "
                f"wiggle this tool has always corrected, say:\n"
                f"      -pe_dir2 {args.pe_dir[0]}      (or -partition_dir {args.pe_dir[0]})\n"
                f"   For a TE-INDEPENDENT primary-PE solve across echoes, keep -pe_dir "
                f"and add -me_flat_scaling.",
                file=sys.stderr,
            )
            return 2

    slice_axis = args.slice_axis
    if args.is_3dacq and args.backend == "phase":
        print(
            "❌ -is_3dacq has no 'phase' backend yet; use -backend flow or xcorr.", file=sys.stderr
        )
        return 2
    if two_axes:
        # Both encode axes must lie in the display plane, so we cut along the third.
        # For dual3d this is only a display/movie choice (the solve is one 3-D pass and
        # re-derives the same axis itself); for the legacy 2-D dual it is structural.
        third = next(a for a in (0, 1, 2) if a not in pe_axes)
        if slice_axis != third:
            which = "-pe_dir1/-pe_dir2" if dual3d else "dual -pe_dir"
            print(
                f"ℹ️  {which}: forcing -slice_axis to {third} (the un-encoded axis) so "
                f"both encode axes lie in the slice plane.",
            )
        slice_axis = third
    # Under -is_3dacq / -me_3depi the slice axis is only a display hint, PE==slice ok.
    elif pe_axis == slice_axis and not args.is_3dacq and not me_mode:
        print(
            f"❌ PE axis ({pe_axis}) and -slice_axis ({slice_axis}) coincide. The PE "
            "direction must lie in the slice plane — pick a different -slice_axis.",
            file=sys.stderr,
        )
        return 2

    if device is None:
        device = setup_device(args.device, tf32=REGISTRATION_TF32)

    stem, ext = _split_prefix(args.prefix)

    from fastfuncstuff.cli_utils import spinner

    if (err := _guard_arg_error(args, me_mode=me_mode, rotaware=rotaware, dual=dual)) is not None:
        print(f"❌ {err}", file=sys.stderr)
        return 2

    # Multi-echo: several inputs, one shared field per encode axis, scaled per echo.
    # 2-D multi-slice is the default; -me_3depi / -is_3depi opts into the 3-D solve,
    # exactly as -is_3depi does on the single-echo path.
    if (args.save_refine_templates or args.est_lev_fwhm) and not (args.is_3dacq or dual3d):
        print(
            "❌ -save_refine_templates / -est_lev_fwhm are wired for the 3-D solve "
            "(-is_3dacq, or two "
            "encode axes). The 2-D slicewise and multi-echo paths run the same refine "
            "loop but aggregate their series differently, and the hook is not on them yet.",
            file=sys.stderr,
        )
        return 2
    if me_mode and args.inject_jitter is not None:
        print(
            "❌ -inject_jitter is wired for the single-echo path only. The multi-echo "
            "solve shares one field across echoes with a per-echo scaling, so a faithful "
            "injection has to be applied per echo at that echo's alpha -- not yet built.",
            file=sys.stderr,
        )
        return 2
    if args.save_echo_corr and not me_mode:
        print("   ⚠️  -save_echo_corr needs several echoes; skipped on a single-echo run.")
    if args.phase and not me_mode:
        err = _magphase_arg_error(args, dual=dual, slicewise=not args.is_3dacq)
        if err:
            print(f"❌ -phase: {err}", file=sys.stderr)
            return 2
    if me_mode:
        return _run_multiecho(
            args,
            pe_axis,
            slice_axis,
            dual,
            device,
            stem,
            ext,
            pe_axis2=pe_axis2 if dual3d else None,
            slicewise=not (args.me_3depi or args.is_3dacq),
        )

    # Single-echo qwarp: same idea as ME with E=1 -- no echo scaling, just register each
    # frame to the refined median via ncc. -backend qwarp lets qwarp own the field;
    # -final_qwarp polishes the estimator's residual.
    qwarp_backend = args.backend == "qwarp"
    if qwarp_backend or args.final_qwarp:
        which = "backend" if qwarp_backend else "polish"
        if rotaware:
            print(f"❌ qwarp {which} is not supported with rotation-aware mode.", file=sys.stderr)
            return 2
        if args.no_corrected:
            print(
                f"❌ qwarp {which} builds its reference from the corrected series; drop -no_corrected.",
                file=sys.stderr,
            )
            return 2
    qwarp_ref_mode, qwarp_refine = _qwarp_template_args(args, qwarp_backend)
    # The estimator that runs is the reference-building pass (flow for the qwarp backend).
    prepass_backend = "flow" if qwarp_backend else args.backend
    # -backend qwarp owns the whole field, so the flow estimation is skipped (qwarp+dual
    # / qwarp+rotaware already errored above, so reaching here means neither is set).
    skip_flow_qwarp = qwarp_backend and not rotaware
    if len(args.input) != 1:
        print(
            f"❌ single-echo mode takes ONE -input (got {len(args.input)}); use -me_3depi for "
            "multi-echo.",
            file=sys.stderr,
        )
        return 2
    args.input = args.input[0]

    with spinner(f"Loading {Path(args.input).name}"):
        img = load_nifti(args.input)
        data = np.asarray(img.get_fdata(dtype=np.float32))
    if data.ndim != 4:
        print(f"❌ -input must be 4D, got shape {data.shape}", file=sys.stderr)
        return 2
    if (
        args.backend == "flow"
        and not (dual or rotaware or args.is_3dacq or args.phase or args.final_qwarp)
        and args.ref == "median"
        and args.warp_interp == "lanczos"
        and args.warp_radius == 3
    ):
        device = _slice_flow_device(device, args.device, data.shape, slice_axis)
    affine = img.affine.copy()
    tr_sec = _resolve_tr(args, img) if args.events else None
    # Not gated on -events: every OUTPUT this run writes is on the source series'
    # own clock, whether or not the task-coupling design ran. Downstream tools
    # (ffs_nwarp's -source, ffs_reml without an explicit -TR) read pixdim[4] off
    # this file, so a wrong value here silently mis-times the whole rest of the
    # pipeline -- see ../fmri_wiki/log.md 2026-09-03.
    out_tr = header_tr(img) or 0.0

    phases_in = None
    if args.phase:
        try:
            phases_in = _load_magphase(args, [data])
        except ValueError as exc:
            print(f"❌ -phase: {exc}", file=sys.stderr)
            return 2

    # -inject_jitter: put a KNOWN displacement in before anything else sees the series, so
    # the estimator, the refine loop and the correction are all working on the injected
    # data exactly as they would on real motion.
    injected_fields = None
    if args.inject_jitter is not None:
        from fastfuncstuff.processing.locomoco import (
            apply_jitter,
            axis_params,
            make_jitter_fields,
        )

        amp = [float(v) for v in axis_params(args.inject_jitter, len(pe_axes), "-inject_jitter")]
        sm = [float(v) for v in axis_params(args.inject_smooth, len(pe_axes), "-inject_smooth")]
        injected_fields = make_jitter_fields(data.shape, pe_axes, amp, sm, args.inject_seed, device)
        data = apply_jitter(
            data,
            injected_fields,
            pe_axes,
            device,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
        )
        axis_txt = ", ".join(
            f"{lbl} {a:.3f} vox rms (σ {t:g})"
            for lbl, a, t in zip(("PE1", "PE2")[: len(pe_axes)], amp, sm, strict=True)
        )
        print(f"   💉 injected jitter: {axis_txt}, seed {args.inject_seed}")
        print("      the corrected series will contain the injection — inspection only.")
        if phases_in is not None:
            # A displacement moves the complex image, so the phase gets the same field;
            # injecting the magnitude alone would test a physically impossible scene.
            phases_in = [
                apply_jitter(
                    phases_in[0],
                    injected_fields,
                    pe_axes,
                    device,
                    warp_interp=args.warp_interp,
                    warp_radius=args.warp_radius,
                )
            ]
            print("      (injected into the phase too: one displacement of the complex image)")

    # -detask filter/fit: the estimator sees a task-cut copy, `data` stays raw so the
    # corrected series can be re-derived from it after the solve.
    est_data, est_phase = data, None
    if _detask_pre_estimation(args):
        try:
            (est_data,), note, est_phase = _notch_estimation_data(
                [data],
                args,
                tr_sec,
                phases=None if phases_in is None else _magphase_hz(args, phases_in),
            )
        except ValueError as exc:
            print(f"❌ -detask {_detask_mode_name(args)}: {exc}", file=sys.stderr)
            return 2
        if est_phase is not None:
            note += "; the -phase field got the same cut"
        print(f"   🔇 {note}")
        if args.final_qwarp or args.backend == "qwarp":
            print(_qwarp_detask_note(args))

    paired_bins = None
    if args.paired_ref:
        if not (args.is_3dacq or dual3d):
            print(
                "❌ -ref paired needs the 3-D solve: pass -is_3dacq, or two encode axes "
                "(-pe_dir1/-pe_dir2). The 2-D slicewise path builds its reference per "
                "slice and has not been converted.",
                file=sys.stderr,
            )
            return 2
        if qwarp_backend:
            print(
                "❌ -ref paired does not apply to -backend qwarp, which owns the field "
                "and registers to a median of the raw series. Use -backend flow/xcorr "
                "(optionally with -final_qwarp).",
                file=sys.stderr,
            )
            return 2
        if not (args.events and tr_sec):
            print(
                "❌ -ref paired needs -events and a usable TR to know each frame's task state.",
                file=sys.stderr,
            )
            return 2
        try:
            paired_bins = _paired_bins_for(args, data.shape[3], tr_sec, torch.device("cpu"))
        except ValueError as exc:
            print(f"❌ -ref paired: {exc}", file=sys.stderr)
            return 2

    # Correlation-curve frame (xcorr diagnostics): bare -save_corr_curve (const -1) → middle.
    corr_curve_frame = None
    if args.save_corr_curve is not None:
        corr_curve_frame = (
            data.shape[3] // 2 if args.save_corr_curve == -1 else args.save_corr_curve
        )

    # -est_lev_fwhm needs mm per axis to report mm, and a detrend degree. AFNI's rule
    # wants the run duration, so it needs a TR: -tr wins, else the header, else the rule
    # falls back to a fixed 4 (= double AFNI's degree-2 for a typical ~5 min run) rather
    # than guessing a duration.
    voxdims_mm = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
    fwhm_polort = args.fwhm_polort
    if args.est_lev_fwhm and fwhm_polort is None:
        from fastfuncstuff.stats.task_coupling import default_polort

        tr_for_polort = float(args.tr) if args.tr is not None else (header_tr(img) or 0.0)
        if 0.05 < tr_for_polort < 20.0:
            fwhm_polort = 2 * default_polort(data.shape[3], tr_for_polort)
        else:
            fwhm_polort = 4
            print(
                f"   ⚠️  -est_lev_fwhm: header TR {tr_for_polort:g}s is not usable for "
                "AFNI's polort rule; detrending at 4. Pass -tr or -fwhm_polort to set it."
            )
        print(f"   📐 -est_lev_fwhm detrend polort {fwhm_polort} (2x AFNI's rule)")

    # -do_blur is FWHM in mm (repo convention); convert to an in-plane voxel sigma
    # for the pre-flow Gaussian. In-plane voxel size = mean of the two non-slice axes.
    smooth_sigma = 0.0
    hpf_sigma = 0.0
    if args.do_blur > 0 or args.hpf_spatial > 0:
        vox = np.linalg.norm(affine[:3, :3], axis=0)  # per-axis mm
        in_plane = [a for a in (0, 1, 2) if a != slice_axis]
        inplane_mm = float(np.mean([vox[in_plane[0]], vox[in_plane[1]]]))
        # -do_blur is FWHM (÷2.355 → σ); -hpf_spatial is already a σ (the smoothing
        # scale removed by the unsharp subtraction), so no FWHM conversion.
        smooth_sigma = (args.do_blur / 2.35482) / max(inplane_mm, 1e-6) if args.do_blur > 0 else 0.0
        hpf_sigma = args.hpf_spatial / max(inplane_mm, 1e-6) if args.hpf_spatial > 0 else 0.0

    if args.match != "none" and rotaware:
        raise SystemExit(
            "❌ -match is not supported with rotation-aware mode yet.",
        )
    if args.hpf_spatial > 0 and rotaware:
        print(
            "❌ -hpf_spatial is not supported with rotation-aware mode yet.",
            file=sys.stderr,
        )
        return 2

    pe_only = not args.full_2d
    automask = not args.no_automask
    cover_desc = "no coverage" if args.nocoverage else f"coverage erode {args.coverage_erode}"
    mask_desc = (
        f"on (dilate {args.automask_dilate}, σ {args.automask_sigma:.1f} vox, {cover_desc})"
        if automask
        else "off"
    )
    if dual3d:
        mode = f"2-axis joint {args.backend}"
    elif dual:
        mode = "2-D dual-PE"
    elif args.backend == "flow":
        mode = f"{'1-D PE' if pe_only else '2-D'} flow"
    else:
        mode = args.backend
    acc_desc = f"refine={args.refine}, jacobian={'on' if args.jacobian else 'off'}"
    if preset:
        acc_desc = f"[{preset}] " + acc_desc
    print_cli_header("ffs_locomoco", "Residual nonlinear motion correction")
    print_cli_section("Configuration", leading_blank=False)
    print(f"   input: {args.input}, shape={data.shape}, device={device}")
    print(
        f"   data resampling kernel: {_warp_kernel_label(args.warp_interp, args.warp_radius, rotaware=rotaware)}"
    )
    if dual3d:
        axes_desc = (
            f"primary PE {args.pe_dir[0]} (axis {pe_axis}) + partition "
            f"{args.pe_dir2 or args.pe_dir[1]} (axis {pe_axis2})"
        )
    elif dual:
        axes_desc = f"dual in-plane PE {args.pe_dir} (axes {pe_axes})"
    elif partition_only:
        axes_desc = f"partition {args.pe_dir2} (axis {pe_axis}), primary PE assumed corrected"
    else:
        axes_desc = f"PE {args.pe_dir[0]} (axis {pe_axis})"
    print(
        f"   {axes_desc}, slice axis={slice_axis}, backend={args.backend}, "
        f"ref={args.ref_label}, do_blur={args.do_blur}mm (σ={smooth_sigma:.2f}vox), "
        f"{mode}, automask={mask_desc}"
    )
    if hpf_sigma > 0:
        print(f"   ⚗️  estimation spatial high-pass: {args.hpf_spatial}mm (σ={hpf_sigma:.2f}vox)")
    if args.match != "none":
        note = " — inert here, qwarp scores ncc on the RAW data" if qwarp_backend else ""
        print(f"   ⚗️  estimation intensity match: {args.match} (σ={args.match_sigma:g}vox){note}")
    print(f"   accuracy: {acc_desc}")
    if qwarp_backend:
        print(
            f"   🪄 qwarp field (E=1, ncc to {qwarp_ref_mode} template, refine={qwarp_refine}, "
            f"no flow pass): "
            f"minpatch={_axis_txt(args.qwarp_minpatch)}, levels={args.qwarp_levels}, "
            f"iters={args.qwarp_iters}, optimizer={args.qwarp_optimizer}"
        )

    # What qwarp registers: the estimator's task-cut copy unless -qwarp_uncut. The
    # output is always resampled from `data`.
    qwarp_data = est_data if _qwarp_sees_cut(args) else data
    magphase_flow = None
    if phases_in is not None:
        from fastfuncstuff.processing.locomoco_magphase import (
            estimate_partition_flow_magphase,
            magphase_me_result,
        )

        part_axis, ip_axis = (pe_axis2, pe_axis) if pe_axis2 is not None else (pe_axis, None)
        magphase_flow = estimate_partition_flow_magphase(
            [est_data],
            est_phase if est_phase is not None else _magphase_hz(args, phases_in),
            args.echo_times,
            part_axis,
            inplane_axis=ip_axis,
            window_sigma=float(args.window[0]),
            n_iters=args.iters,
            refine_rounds=args.refine,
            mag_nuisance="none",
            phase_hpf_sigma=_magphase_hpf_vox(args, affine, 1),
            converge=args.converge,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )
        result = magphase_me_result(
            [data],
            magphase_flow,
            args.echo_times,
            part_axis,
            slice_axis,
            want_corrected=_estimator_wants_corrected(args),
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        ).per_echo[0]
    elif rotaware:
        if args.raw_input is None or args.moco_matrix is None:
            print(
                "❌ rotation-aware mode needs BOTH -raw_input and -moco_matrix.",
                file=sys.stderr,
            )
            return 2
        if dual:
            print(
                "❌ rotation-aware mode is single phase-encode only (one -pe_dir).", file=sys.stderr
            )
            return 2
        # Rotation-aware converges via the anchor/fuse, not reference-refinement, so only
        # -refine / -jacobian (and the refine rounds inside the presets) are inert here.
        # The presets' extra iters / levels / search density DO feed the estimator.
        if args.refine not in (0, 1) or args.jacobian or preset:
            print(
                "ℹ️  rotation-aware: -refine and -jacobian (and the refine rounds inside "
                "-workhard/-superhard) don't apply — convergence is the anchor/fuse. The "
                "presets' extra iters/levels/search DO apply; tune further with -fuse / -iters."
            )
        from fastfuncstuff.processing.affine import dicom_matrix_to_voxel
        from fastfuncstuff.processing.locomoco import estimate_residual_flow_rotaware

        with spinner(f"Loading raw {Path(args.raw_input).name}"):
            raw = np.asarray(load_nifti(args.raw_input).get_fdata(dtype=np.float32))
        if raw.shape != data.shape:
            print(
                f"❌ -raw_input {raw.shape} must match -input {data.shape} (same grid, same T).",
                file=sys.stderr,
            )
            return 2
        # Load per-volume DICOM matrices (reference→raw), derive the voxel-space stack.
        lines = [
            l.strip()
            for l in Path(args.moco_matrix).read_text().splitlines()
            if l.strip() and not l.startswith("#")
        ]
        m12 = np.array([[float(x) for x in ln.split()[:12]] for ln in lines], dtype=np.float32)
        if m12.shape != (data.shape[3], 12):
            print(
                f"❌ -moco_matrix has {m12.shape[0]} rows of {m12.shape[1] if m12.ndim > 1 else '?'}; "
                f"expected {data.shape[3]} rows of 12.",
                file=sys.stderr,
            )
            return 2
        mats_dicom = torch.eye(4).repeat(data.shape[3], 1, 1)
        mats_dicom[:, :3, :] = torch.from_numpy(m12.reshape(-1, 3, 4))
        mats_vox = dicom_matrix_to_voxel(mats_dicom, affine, affine)
        print(
            f"   rotation-aware: raw={args.raw_input}, fuse={args.fuse} (thresh {args.fuse_thresh} vox)"
        )
        result = estimate_residual_flow_rotaware(
            raw,
            est_data,
            mats_vox,
            mats_dicom,
            affine,
            pe_axis,
            slice_axis,
            ref_mode=args.ref,
            backend=args.backend,
            smooth_sigma=smooth_sigma,
            n_levels=args.levels,
            n_iters=args.iters,
            window_sigma=args.window,
            pe_only=pe_only,
            max_shift=args.max_shift,
            trial_step=args.xcorr_step,
            patch=args.patch,
            stride=args.stride,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            fuse=args.fuse,
            fuse_thresh=args.fuse_thresh,
            fuse_weight=args.fuse_weight,
            first_n=args.first_n,
            is_3dacq=args.is_3dacq,
            automask=automask,
            automask_dilate=args.automask_dilate,
            automask_sigma=args.automask_sigma,
            coverage_erode=None if args.nocoverage else args.coverage_erode,
            noshift_margin=args.noshift_margin,
            reg_sigma=args.reg_sigma,
            peak_mode="argmax" if args.argmax else "first_peak",
            search_min_steps=args.search_min_steps,
            device=device,
        )
    elif skip_flow_qwarp:
        # -backend qwarp owns the whole field, so skip the flow estimation entirely: the
        # reference is a plain temporal median of the raw series (correct for already
        # moco'd/NORDIC'd input). Use -backend flow -final_qwarp for flow refinement.
        from fastfuncstuff.processing.locomoco import make_raw_reference_result

        result = make_raw_reference_result(
            qwarp_data, pe_axis, slice_axis, is_3dacq=args.is_3dacq, dual=dual
        )
    else:
        solve = partial(
            estimate_residual_flow,
            pe_axis=pe_axis,
            slice_axis=slice_axis,
            ref_mode=args.ref,
            backend=prepass_backend,
            smooth_sigma=smooth_sigma,
            n_levels=args.levels,
            n_iters=args.iters,
            window_sigma=args.window,
            pe_only=pe_only,
            dual=dual,
            null_axis=null_axis,
            null_min_r2=args.pe_null_min_r2,
            null_skip=args.pe_null_skip,
            max_shift=args.max_shift,
            trial_step=args.xcorr_step,
            patch=args.patch,
            stride=args.stride,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            refine_rounds=args.refine,
            converge=args.converge,
            converge_rel=args.converge_rel,
            first_n=args.first_n,
            is_3dacq=args.is_3dacq,
            pe_axis2=pe_axis2 if dual3d else None,
            automask=automask,
            automask_dilate=args.automask_dilate,
            automask_sigma=args.automask_sigma,
            coverage_erode=None if args.nocoverage else args.coverage_erode,
            noshift_margin=args.noshift_margin,
            reg_sigma=args.reg_sigma,
            peak_mode="argmax" if args.argmax else "first_peak",
            search_min_steps=args.search_min_steps,
            save_corr_curve=corr_curve_frame,
            save_refine_templates=args.save_refine_templates,
            est_lev_fwhm=args.est_lev_fwhm,
            fwhm_polort=fwhm_polort,
            voxdims=voxdims_mm,
            hpf_sigma=hpf_sigma,
            match=args.match,
            match_sigma=args.match_sigma,
            ngf_eta_q=args.match_eta_q,
            paired_bins=paired_bins,
            guard=_guard_options(args),
            device=device,
        )
        result = solve(est_data)
        if args.holdout and not _report_holdout(solve, est_data, pe_axes, slice_axis, stem):
            return 2

    if qwarp_backend or args.final_qwarp:
        # Reuse the joint machinery at E=1 (alpha=[1], no scaling): wrap the single result,
        # register raw frames (backend) or the corrected series (polish) to its median.
        from fastfuncstuff.processing.locomoco import (
            MultiEchoLocomocoResult,
            polish_me_result,
            resample_from_raw,
        )

        if args.final_qwarp and qwarp_data is not est_data:
            # -qwarp_uncut: the polish moves the corrected series, which the estimator
            # resampled from its task-cut copy. Rebuild it from the uncut input.
            result = resample_from_raw(
                result,
                data,
                warp_interp=args.warp_interp,
                warp_radius=args.warp_radius,
                device=device,
                desc="uncut resample",
            )
        print(
            f"🪄 qwarp backend: registering frames to their {qwarp_ref_mode} "
            f"template ({qwarp_refine + 1} pass{'es' if qwarp_refine else ''})..."
            if qwarp_backend
            else "🪄 Polishing residual with qwarp..."
        )
        # On the skip-flow path there is no estimated field (the placeholder canonical
        # tensors make pe_displacement() invalid); qwarp owns the field, so seed zeros.
        if skip_flow_qwarp:
            w_seed = torch.zeros(result.orig_shape)
            w_seed1 = torch.zeros(result.orig_shape) if dual3d else None
        elif dual3d:
            comps = result.pe_displacements()
            w_seed1, w_seed = comps[0][2], comps[1][2]
        else:
            w_seed, w_seed1 = result.pe_displacement(), None
        wrapped = MultiEchoLocomocoResult(
            per_echo=[result],
            alpha=torch.tensor([1.0]),
            echo_times=torch.tensor([1.0]),
            w_field=w_seed,
            # Single echo: pe_axis names the axis the (trivial) scaling law applies to,
            # which for a two-axis run is the partition — matching the ME convention.
            pe_axis=pe_axis2 if dual3d else result.pe_axis,
            linearity_r2=1.0,
            w_field_pe1=w_seed1,
            pe_axis1=pe_axis if dual3d else None,
        )
        polished = polish_me_result(
            wrapped,
            minpatch=args.qwarp_minpatch,
            n_levels=args.qwarp_levels,
            iters=args.qwarp_iters,
            cost=args.qwarp_cost,
            optimizer=args.qwarp_optimizer,
            compile=args.qwarp_compile,
            full=qwarp_backend,
            ref_mode=qwarp_ref_mode,
            refine=qwarp_refine,
            # 2-D multi-slice: each slice is its own acquisition instant, so the qwarp
            # patches stay 2-D like the estimator. -is_3dacq is one shot -> 3-D patches.
            slicewise=not (args.is_3dacq or args.qwarp_3d),
            # The output is `data` resampled once by the total field with -warp_interp,
            # never qwarp's own resample of the already-corrected series.
            raw_datas=[data],
            source_datas=[qwarp_data],
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
        )
        result = polished.per_echo[0]

    # qwarp already resampled its output from `data`; so did the mag+phase result.
    if (
        _detask_pre_estimation(args)
        and not (qwarp_backend or args.final_qwarp)
        and magphase_flow is None
    ):
        # The estimator was shown task-cut images (notched or design-projected), so the
        # series it warped carries that cut too. Re-derive it from the untouched input
        # with the same field.
        from fastfuncstuff.processing.locomoco import resample_from_raw

        result = resample_from_raw(
            result,
            data,
            warp_interp=args.warp_interp,
            warp_radius=args.warp_radius,
            device=device,
            desc="detask resample",
        )

    if injected_fields is not None:
        from fastfuncstuff.processing.locomoco import _brain_mask_from, jitter_recovery

        print_cli_section("Injected-jitter recovery")
        brain = _brain_mask_from(torch.from_numpy(np.abs(data).mean(axis=3)))
        by_axis = {ax: f for _, ax, f in result.pe_displacements()}
        for lbl, ax, inj in zip(
            ("pe1", "pe2")[: len(pe_axes)], pe_axes, injected_fields, strict=True
        ):
            est = by_axis.get(ax)
            if est is None:
                continue
            slope, r = jitter_recovery(est, inj.cpu(), brain)
            print(f"   {lbl}: recovered slope {slope:+.3f}, r {r:+.3f}  (in-brain)")
        print(
            "   slope = fraction of the KNOWN displacement returned (1.0 = perfect, 0.0 = "
            "blind to it);\n"
            "   r is capped below 1 by the run's own residual motion, which is in the "
            "estimate but not\n"
            "   in the injection. Sweep -iters / -window / -levels and compare SLOPES: a "
            "setting that is\n"
            "   genuinely working recovers more, one that is fitting noise leaves the slope "
            "flat."
        )

    print_cli_section("Outputs")

    # Task coupling runs BEFORE any output: it must measure the ORIGINAL field (running
    # it after -detask would report the fix's own output and always say "no task"), and
    # -detask has to replace the field before the warp/corrected series are written.
    if _task_stage_on(args) and tr_sec:
        result = _task_stage(result, data, stem, ext, affine, args, tr_sec, device)
    elif args.write_pc_maps is not None:
        # Without -events there is no active mask, so the maps go out unscored. Looking
        # at them is the point; the score is the optional part.
        _write_pc_maps(result, stem, ext, affine, args, None, None, device)

    if result.refine_fwhms:
        print("   spatial smoothness per sweep (3dFWHMx ACF):")
        for n, f in enumerate(result.refine_fwhms):
            tag = "uncorrected" if n == 0 else ("initial" if n == 1 else f"refine {n - 1}")
            # The step-to-step change, not just the level: four places because a sweep
            # that did nothing and a sweep that did a little print the same three.
            delta = "" if n == 0 else f"  ({f - result.refine_fwhms[n - 1]:+.4f})"
            print(f"      {tag:>12}: FWHM {f:.4f} mm{delta}")

    refine_tmpls = result.refine_templates
    if refine_tmpls:
        for n, stats in enumerate(refine_tmpls):
            for name, vol in stats.items():
                tpath = f"{stem}_reftmpl{n:02d}_{name}{ext}"
                with spinner(f"Writing {Path(tpath).name}"):
                    save_nifti(vol.numpy(), tpath, affine=affine)
        # The headline the volumes are there to support, so a sweep that changed nothing is
        # visible without loading anything. Sharpness is deliberately NOT summarised: any
        # scalar for it is a proxy nobody agreed on, and looking at the mean is the point
        # of writing it out.
        from fastfuncstuff.processing.locomoco import _brain_mask_from

        bmask = _brain_mask_from(torch.from_numpy(np.abs(data).mean(axis=3)))
        print(f"   {len(refine_tmpls)} refine templates -> {Path(stem).name}_reftmpl*")
        for n, stats in enumerate(refine_tmpls):
            tag = "uncorrected" if n == 0 else ("initial" if n == 1 else f"refine {n - 1}")
            sd = float(stats["std"][bmask].mean())
            print(f"      {tag:>12}: in-brain temporal sd {sd:.5f}")

    if not args.no_warp:
        from fastfuncstuff.processing.medic import save_medic_warp

        comps = result.warp_components()  # [(nifti_axis, disp), ...]
        (primary_axis, primary_disp), *rest = comps
        as_5d = args.warp_format == "5d"
        with spinner(f"Writing {Path(stem).name}_warp{ext}"):
            save_medic_warp(
                primary_disp,
                primary_axis,
                affine,
                stem,
                nii_ext=ext,
                as_5d=as_5d,
                extra_components=[(d, a) for a, d in rest],
            )

    # One materialization for every consumer below. On the estimator paths that
    # hold the series in canonical axis order, corrected_series() is a permute +
    # contiguous -- a full copy of the 4-D series (a GB for a long single-echo
    # run), so calling it once per output is what made writing cost more than
    # estimating. _neg_clip is out-of-place, so sharing one tensor is exact.
    want_corrected = (
        not args.no_corrected
        or args.save_mean
        or args.save_max
        or args.save_min
        or args.save_median
        or (_want_qc(args) and _want_corrected_qc(args))
        # The task-fit "after" measures the corrected DATA, so it needs the series even
        # under -no_corrected. One warp, and it is what answers whether the correction
        # helped or hurt the thing the scan was collected for.
        or getattr(args, "_task_after", None) is not None
        # The PC table scores each component against the CORRECTED images, which is
        # what the regressors will actually be used on.
        or args.want_pcs is not None
    )
    corrected_series = result.corrected_series() if want_corrected else None
    if corrected_series is not None and args.jacobian and not rotaware:
        from fastfuncstuff.processing.locomoco import apply_pe_jacobian

        # From the FINAL field, after every re-derivation from raw (-detask, -warp_recon,
        # qwarp) -- each of which would otherwise drop it. In place: this is the one
        # materialisation every output below shares.
        apply_pe_jacobian(result, corrected_series)

    # PCs BEFORE the task-fit report: each is scored against the data it will be
    # regressed on, and the report then fits the task with them in the model, so one
    # run shows the correction's effect and the regressors' effect in the same units.
    pc_scores, pc_note = (None, "")
    if args.want_pcs is not None:
        pc_scores, pc_note = _write_warp_pcs(
            result.warp_components(),
            stem,
            args.want_pcs,
            per_axis=args.pcs_per_axis,
            label_of=_pc_axis_labels(result, args),
            data=corrected_series,
            args=args,
            device=device,
        )
    _write_data_task_after(corrected_series, stem, args, pc_scores, pc_note)

    if not args.no_corrected:
        assert corrected_series is not None
        corr_path = f"{stem}_locomoco{ext}"
        with spinner(f"Writing {Path(corr_path).name}"):
            save_nifti(
                _neg_clip(corrected_series.numpy(), args.allow_neg),
                corr_path,
                affine=affine,
                tr=out_tr,
            )

    # Temporal reductions of the corrected series ((nx, ny, nz, T) -> over T).
    # max/min are coverage images, not contrast images — see the -save_max help.
    from fastfuncstuff.processing.censor import afni_median

    for want, which, reduce in (
        (args.save_mean, "mean", lambda s: s.mean(dim=-1)),
        (args.save_max, "max", lambda s: s.amax(dim=-1)),
        (args.save_min, "min", lambda s: s.amin(dim=-1)),
        (args.save_median, "median", lambda s: afni_median(s, dim=-1)),
    ):
        if not want:
            continue
        assert corrected_series is not None
        out_path = f"{stem}_locomoco_{which}{ext}"
        with spinner(f"Writing {Path(out_path).name}"):
            save_nifti(
                _neg_clip(reduce(corrected_series).numpy(), args.allow_neg),
                out_path,
                affine=affine,
            )

    if _want_qc(args):
        # Works even with -no_corrected; only the QC maps that read the corrected
        # series get it.
        corrected = (
            corrected_series.numpy()
            if corrected_series is not None and _want_corrected_qc(args)
            else None
        )
        _write_qc_diag(args, corrected, data, f"{stem}_locomoco", f"{stem}_orig", ext, affine)
    del corrected_series

    if not args.no_flow:
        if result.pe_axis2 is not None:
            # Two physically distinct artifacts: write each as its OWN signed map. The
            # magnitude/angle pair below is for the legacy in-plane-vector case, where the
            # two components really are one vector; here they are not.
            for label, _axis, field in result.pe_displacements():
                fpath = f"{stem}_flow_{label}{ext}"
                with spinner(f"Writing {Path(fpath).name}"):
                    save_nifti(field.numpy(), fpath, affine=affine, tr=out_tr)
            if result.null_field is not None:
                # The un-encoded axis, as estimated and BEFORE it was regressed out.
                # It is the diagnostic the whole flag rests on: an axis that cannot
                # physically move, so whatever is here is what the estimator invented.
                npath = f"{stem}_flow_null{ext}"
                with spinner(f"Writing {Path(npath).name}"):
                    save_nifti(result.null_field.numpy(), npath, affine=affine, tr=out_tr)
        elif dual:
            # No single signed scalar holds a 2-D vector — split into magnitude + angle.
            mag_path, ang_path = f"{stem}_flowmag{ext}", f"{stem}_flowang{ext}"
            with spinner(f"Writing {Path(mag_path).name}"):
                save_nifti(result.flow_magnitude().numpy(), mag_path, affine=affine, tr=out_tr)
            with spinner(f"Writing {Path(ang_path).name}"):
                save_nifti(result.flow_angle().numpy(), ang_path, affine=affine, tr=out_tr)
        else:
            flow_path = f"{stem}_flow{ext}"
            with spinner(f"Writing {Path(flow_path).name}"):
                save_nifti(result.pe_displacement().numpy(), flow_path, affine=affine, tr=out_tr)
            print(
                f"  • signed PE flow 4D (voxels, ± = direction; scrub like a series): {flow_path}"
            )

    _write_dual_axis_diagnostics(result, stem, ext, affine, args, data)

    if result.guard_trust is not None:
        trust_path = f"{stem}_locomoco_trust{ext}"
        with spinner(f"Writing {Path(trust_path).name}"):
            save_nifti(result.guard_trust.numpy(), trust_path, affine=affine)
        print(f"  • brake trust, one volume per window (0 = noise, 1 = kept): {trust_path}")

    _write_xcorr_diagnostics(result, stem, ext, affine, args)

    if not args.no_movie:
        from fastfuncstuff.viz.encode import default_movie_format, write_movie

        fmt = args.movie_format or default_movie_format()
        frames = result.flow_movie(max_mag=args.flow_max)
        movie_path = f"{stem}_flow.{fmt}"
        with spinner(f"Writing {Path(movie_path).name}"):
            write_movie(frames, movie_path, args.fps, fmt)

    if magphase_flow is not None:
        _write_magphase_outputs(
            magphase_flow,
            args,
            [result.warp_components()],
            phases_in,
            stem,
            ext,
            affine,
            out_tr,
            device,
            single=True,
        )

    print_cli_footer("ffs_locomoco")
    return 0


if __name__ == "__main__":
    sys.exit(main())
