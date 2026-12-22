"""Default per-stage option strings for ffs_autoproc.

Each ``-<stage>_opts`` CLI flag *replaces* the corresponding default string
here; ``--help`` prints the default so the user knows what they're overriding
(afni_proc.py style). Keep these as the flags a hand-written script would use —
they are the pipeline's opinion, not a minimal set.

The nonlinear-edge-safety requirement (don't let a cut-off FOV drive phantom
stretching) is realized through the registration defaults: ``-source_automask
-autoweight`` on every linear step, which weights brain over the empty/near-zero
FOV. Callers wanting a harder zero-weight threshold override via ``-*_opts``.
"""

from __future__ import annotations

import sys

# Per-stage op strings. Every key here gets a ``-<key>_opts`` CLI flag (see
# STAGE_OPT_KEYS); structural flags (-input/-prefix/-device/paths the emitter
# computes) are NOT in these strings and cannot be overridden this way.
DEFAULT_OPTS: dict[str, str] = {
    # NORDIC denoise. -nordic = the NORDIC (not MPPCA) threshold rule.
    "nordic": "-nordic -verbose",
    "physio": "",
    # slice timing (-slicetiming_method first). tzero 0 = shift to the first
    # slice's acquisition instant, matching what the integrate path assumes.
    "tshift": "-tzero 0",
    # motion correction (per run). wls = batched Gauss-Newton, the fast default and
    # the right cost for within-run same-contrast rigid moco (lpa forces a slow
    # per-volume optimizer — do NOT use it here). -twopass = coarse-blur then fine
    # pass for robustness to larger motion; independent of the cost, stays batched.
    "moco": "-cost wls -twopass",
    # residual PE-axis nonlinear motion (locomoco). One refine pass at 8 iterations
    # against a median reference: on the 1.25 mm 3-echo run and on A01D, 16 iterations
    # with 2-3 refines (-superhard) changed the corrected data by ~1% tSNR and nothing in
    # partition wiggle; the later refine passes moved the estimate < 0.01 voxel. The
    # median reference made no measurable difference and is the safer one to outliers.
    "locomoco": "-backend flow -refine 1 -iters 8 -ref median -no_movie -want_pcs 3",
    # fieldmap distortion (blipflip). workhard: unsmoothed, knots to two voxels, -estmov.
    "blip": "-workhard",
    # measured GRE fieldmap (b0fmap). Defaults are the tool's own — the field
    # conditioning was tuned there against real sinus gradients, so overriding it
    # here would silently diverge from what the tool was validated with.
    "b0fmap": "",
    # cross-run linear: rigid lpa to the fmap/first-run reference. -final wsinc5:
    # these aligned means feed the grandmean, so a sharper single resample avoids
    # accumulating interpolation blur down the chain (applies to every allineate).
    "xrun": "-rigid -cost lpa -source_automask -autoweight -final wsinc5",
    # cross-run linear with -xrun_method moco: every run's mean registered to its
    # anchor as one short series (ffs_moco -stack). -twopass: runs can sit several
    # voxels apart, beyond a single fine pass's capture range.
    "xrun_moco": "-twopass",
    # cross-run nonlinear refinement (formwarp/SyN residual). -final_interp wsinc5
    # for the same reason (sharper warped mean). Every *_nl step here pins
    # -style legacy: these settings were validated against formwarp before its
    # ANTs-parity defaults (2026-11-26), and -update_var 4 is the old sigma 2 in the
    # variance units the flag now takes.
    "xrun_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-07",
    # cross-fmap linear/nonlinear (align non-ref fmap groups to the ref fmap).
    "xfmap": "-rigid -cost lpa -source_automask -autoweight -smallrange -final wsinc5",
    "xfmap_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-05",
    # cross-family linear: a child acquisition family's corrected anchor onto the
    # root family's, both in anat space — same contrast, so lpa, not the anat's lpc.
    "xfam": "-rigid -cost lpa -source_automask -autoweight -smallrange -final wsinc5",
    # cross-family nonlinear (-xfam_nonlin): the child's corrected grandmean onto the
    # root's corrected anchor pulled back onto the child's grid, PE axis only (the
    # emitter adds the -no?dis flags). Same-contrast, so the cross-run settings.
    "xfam_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-05",
    # cross-session linear/nonlinear (session grandmean → ref session).
    "xses": "-rigid -cost lpa -source_automask -autoweight -smallrange -final wsinc5",
    "xses_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-05",
    # anat nonlinear by registration (-anat_nonlin_method register): the anat
    # anchor refined onto the anat in the anchor's own frame, PE axis only (the
    # emitter adds the -no?dis flags from the runs' PE direction).
    "anat_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-05",
    # anat linear (cross-modal EPI→anat) — lpc with EPI masked to brain. lpc+ZZ was
    # tried as default (11-28, for ds003357's skull-edge fit) and lost 23 of 597 bench
    # units against 3 gained, 4x slower on CPU (epyc5 vs epyc6).
    "anat": "-rigid -cost lpc -source_automask -autoweight -interp cubic -cmass -fast -final wsinc5",
    # anat nonlinear (ffs_segment). Two tunings: the FS-derived TPM has 8
    # hard-edge classes, so it needs its own ngaus/cleanup; an SPM-style TPM
    # uses the plain one. Which applies is set by -suma/-tpm, not by the user.
    "segment": "-niter 2000 -samp 1.5",
    "segment_fstpm": "-ngaus 1 1 1 1 1 2 3 4 -cleanup 0 -samp 1.5",
    # The anat's own segmentation against an SPM-style group TPM, whose posteriors
    # become the subject TPM when there is no FreeSurfer run to build one from.
    # SPM's published defaults are exactly the settings this case was validated
    # with (a T1 head against tpm/TPM.nii), so only the unused output is dropped:
    # nothing reads the inverse of an anat-space warp we never compose.
    "anat_tpm": "-no_invwarp",
    # -ref_anat: the final anat → the same-scanner ref anat, rigid (one head, two
    # scanners: anything past pose is gradient nonlinearity, which the warp after
    # it is for). lpa: both sides are T1-weighted, just differently.
    "ref_anat": "-rigid -cost lpa -source_automask -autoweight -cmass -final wsinc5",
    # ...its nonlinear half by ffs_segment: the ref head segmented against the anat's
    # subject TPM, full 3-D. Its invwarp is the chain link and its posteriors become
    # the ref-space TPM for -anat_nonlin. SPM's defaults, as for anat_tpm: a T1 head
    # against priors made from a T1 head. (Not -no_warp: that drops the deformation
    # itself, not just the forward-warp file.)
    "ref_anat_seg": "",
    # ...or by registration (-ref_anat_nonlin_method register), in the ref's frame.
    "ref_anat_nl": "-style legacy -metric lpa -cc_radius 4 -update_var 4 -final_interp wsinc5 "
    "-iters 1000x1000x1000 -smooth 0x0x0 -conv_thresh 1e-05",
    # T2w → T1w before a two-channel segmentation. Rigid: one head, one session,
    # so anything past pose is contrast, not motion. lpc because the two are
    # different contrasts, and -smallrange because a cross-modal cost over a wide
    # search finds scalp-on-brain minima (see the allineate cross-modal note).
    "anat_t2": "-rigid -cost lpc -source_automask -autoweight -cmass -smallrange -final wsinc5",
    # -do_mni: the anat → MNI template affine. 12 DoF (a brain is not the
    # template's size), lpa because both sides are T1, and a wide -tbest because
    # this is a one-shot alignment whose failure costs the whole output space.
    "mni": "-affine -cost lpa -source_automask -autoweight -cmass -tbest 16 -final wsinc5",
    # ...and its nonlinear half, on whichever engine -mni_use names. -type is the
    # tuned-preset registry: MNI_T1a is what ffs_tunewarp measured on NIREP16 →
    # MNI152_2009 against manual cortical labels, and all three engines carry it.
    "mni_nonlin": "-type MNI_T1a",
    # T1w-to-T1w alignment before averaging repeats of one acquisition. Rigid:
    # same subject, same acquisition, so anything beyond pose is the scanner
    # drifting and not something to fit away. -cmass because two sessions can put
    # the head in quite different places on the table.
    "anat_avg": "-rigid -cost lpa -source_automask -autoweight -cmass -final wsinc5",
    # skull stripping (-anat_skull yes). FreeSurfer's mri_synthstrip, NOT an ffs
    # tool — needs FreeSurfer >= 8 on $PATH. --no-csf trims the outer CSF rim: the
    # anat is an alignment target for cross-modal lpc, and a bright CSF collar is
    # the part of the head an EPI has no counterpart for.
    "synthstrip": "--no-csf",
    # MP2RAGE inv1/inv2/uni → MPRAGEised head (ffs_util_presurf), which the strip
    # then reads instead of UNI. Its own masks are written but not used: synthstrip
    # is the one brain mask, whatever the contrast. -no_classes because nothing
    # reads the 12 posterior maps -- except -phasereg's vein mask, which drops it.
    "presurf": "-no_classes",
    # final compose+resample (ffs_nwarp).
    "nwarp": "-interp wsinc5 -no_neg",
    # phase unwrapping (-phase_proc), ffs_phase_unwrap.
    "unwrap": "",
}

# ---------------------------------------------------------------------------
# Nonlinear backends for the cross-run / cross-fmap / cross-session refinements.
#
# The engines are interchangeable to the *pipeline* -- every one of them takes
# -matrix, -warp_prefix and the -batch trio, which is what a stage addresses a
# backend by -- and different in what they compute and in the knobs that shape
# it, which is what the per-stage `-<key>_opts` string carries.
#
# The registry itself is tunespec's, not a second copy: ffs_tunewarp measures
# these same backends, and a name that means one thing to the tuner and another
# to the pipeline is how a tuned setting ends up applied to the wrong engine.
# ---------------------------------------------------------------------------
NL_STAGE_KEYS: tuple[str, ...] = (
    "xrun_nl",
    "xfmap_nl",
    "xses_nl",
    "anat_nl",
    "ref_anat_nl",
    "xfam_nl",
)
DEFAULT_NL_BACKEND = "optiwarp_demons"
_FORMWARP_OPTS = {key: DEFAULT_OPTS[key] for key in NL_STAGE_KEYS}


def nl_backends() -> tuple[str, ...]:
    from fastfuncstuff.processing.tunespec import BACKENDS

    return tuple(BACKENDS)


# Other people's engines (fastfuncstuff/external.py). A nonlinear one goes through
# ffs_util_extwarp, and only between images of one contrast on one grid: the stages that
# restrict the warp to an axis or fit in the source's frame need our own.
EXTERNAL_NL_BACKENDS = ("fireants", "3dQwarp", "ants", "synthmorph")
EXTERNAL_NL_STAGES = ("xrun_nl", "xfmap_nl", "xses_nl")
# Of those, the one fitted to a template: trained on whole heads of many people
EXTERNAL_MNI_BACKENDS = ("synthmorph",)
MOCO_BACKENDS = ("ffs", "3dvolreg", "niimath")
# Not offered for EPI to anat, where niimath's cortex boundary score was .55-.61 against
# our .90 and AFNI's .83 on the same units (benchmark, 2026-12).
LIN_BACKENDS = ("ffs", "3dAllineate", "niimath", "fireants", "synthmorph")
LIN_BACKEND_STAGES = ("xrun", "xfmap", "xses")
# EPI to anat, asked for by name only. SynthMorph passed the tissue-boundary check on all 10
# whole-brain EPIs tried, 1 to 3 mm from ours, which scored better on 9 (2026-12-22). On thin
# slabs it was 100 mm off or failed the check, so those are refused.
ANAT_BACKENDS = ("ffs", "synthmorph")
ANAT_ENGINE_MIN_MM = 100.0
# these fit on the CPU whatever the device
CPU_ENGINES = ("3dvolreg", "3dAllineate", "niimath", "3dQwarp", "ants", "synthmorph", "tedana")
MICARE_BACKENDS = ("ffs", "tedana")


def engine_opts(backend: str, stage: str) -> str:
    """The default op string of a moco or linear stage when another program estimates."""
    if stage == "moco":
        return ""
    # 3dAllineate takes our options by the same names
    return DEFAULT_OPTS[stage] if backend == "3dAllineate" else "-rigid -final wsinc5"


def nl_command(backend: str) -> str:
    """The executable for a backend, plus whatever fixes its identity.

    ``-force demons`` is not a tunable knob, it is *which engine this is* -- the
    three optical-flow backends are one command told apart by it.
    """
    if backend in EXTERNAL_NL_BACKENDS:
        return f"ffs_util_extwarp -engine {backend}"
    from fastfuncstuff.processing.tunespec import BACKEND_FIXED_ARGS, BACKENDS

    return " ".join([BACKENDS[backend].command, *BACKEND_FIXED_ARGS.get(backend, [])])


# Baseline op string per backend: the pipeline's own opinion, not a tuning result.
# Judge on lpa (same modality, same brain) and resample sharply, because these
# means feed the grandmean and a soft kernel compounds down the chain.
NL_BACKEND_OPTS: dict[str, str] = {
    "optiwarp_demons": "-metric lpa -final_interp wsinc5",
    "optiwarp_lk": "-metric lpa -final_interp wsinc5",
    "optiwarp_hs": "-metric lpa -final_interp wsinc5",
    "optiwarp_gradient": "-metric lpa -final_interp wsinc5",
    "qwarp": "-cost lpa -final wsinc5",
}


def nl_stage_opts(backend: str, stage: str) -> str:
    """The default op string for one nonlinear stage under one backend."""
    if backend in EXTERNAL_NL_BACKENDS:
        return "-final_interp wsinc5"
    if backend == "formwarp":
        return _FORMWARP_OPTS[stage]
    if backend == "optiwarp_demons" and stage in ("xrun_nl", "xfmap_nl", "xses_nl"):
        # EPI-to-EPI refinement settings that worked well on real runs (2026-12): an
        # exception to the baseline-only rule above, kept as the default on purpose.
        # Not a measured optimum for every acquisition; a hires vs 3T split may want
        # its own set later. -<stage>_opts replaces this whole string.
        return (
            NL_BACKEND_OPTS[backend]
            + " -total_sigma 0.5 -update_sigma 0.6 -max_step 1.6 -conv_window 2 -conv_thresh 6e-6"
        )
    return NL_BACKEND_OPTS[backend]


for _stage in NL_STAGE_KEYS:
    DEFAULT_OPTS[_stage] = nl_stage_opts(DEFAULT_NL_BACKEND, _stage)


# Stages exposed as ``-<key>_opts`` on the CLI, in pipeline order. Anything in
# DEFAULT_OPTS should be here — the emitter reads DEFAULT_OPTS, so an unlisted
# key is a stage the user silently cannot tune. The grid utilities
# (autobox/resample/automask/3dmath) are deliberately absent: their flags define
# the output grid the rest of the chain assumes, so they are not free knobs.
STAGE_OPT_KEYS: tuple[str, ...] = tuple(DEFAULT_OPTS)

# Working / final / GLM output extensions. Gzip is portable across tools.
# Compression suffix appended AFTER ".nii" in filenames (templates are "...nii$FMT"):
# ".zst" → .nii.zst, ".gz" → .nii.gz, "" → .nii.
DEFAULT_FMT = ".gz"
DEFAULT_FINAL_FMT = ".gz"
DEFAULT_GLM_FMT = ".gz"

# A CUDA box keeps the loud failure when the card goes missing. A Mac has no card to
# name, and each stage's own auto-detection already picks Metal or the CPU per op.
DEFAULT_DEVICE = "auto" if sys.platform == "darwin" else "cuda"


def nvidia_driver_present() -> bool:
    """Whether this machine has an NVIDIA driver, checked without importing torch."""
    import os
    import shutil

    return os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi") is not None


def default_device() -> str:
    """The DEVICE an unflagged script gets: cuda only where a card exists.

    A box with no NVIDIA driver at all (a CPU server, a container without GPU
    passthrough) would fail every stage on ``cuda`` within seconds, so it gets
    ``auto`` instead. That is still CUDA if the script is later run on a GPU
    node, but without the loud failure when a card goes missing.
    """
    if DEFAULT_DEVICE == "cuda" and not nvidia_driver_present():
        return "auto"
    return DEFAULT_DEVICE


DEFAULT_FINAL_INTERP = "wsinc5"


# ---------------------------------------------------------------------------
# GLM nuisance regressors, by name. `-glm_ortvec motion motion_deriv locomoco`
# selects from here; each entry becomes one [[nuisance]] block in the design
# TOML. Adding a source (CSF PCs, physio, censor-derived spikes) is one entry
# plus whatever stage writes the .1D — nothing in the emitter changes.
#
#   pattern    glob over per-run .1D files, {task} substituted. The run index is
#              inferred from the filename (see cli_utils._RUN_INDEX_PATTERNS).
#   transform  per-run transform applied before the block enters the design
#              (see cli_utils.NUISANCE_TRANSFORMS); "deriv" = 1d_tool.py's.
#   requires   an Options field that must be truthy, else the entry is skipped
#              with a warning (asking for locomoco PCs without locomoco).
# ---------------------------------------------------------------------------
GLM_ORTVEC: dict[str, dict[str, str]] = {
    "denoise": {
        "pattern": "stage11.denoise.task-{task}_run*_selected.1D",
        "transform": "none",
        "requires": "denoise",
        "note": "Noise PCs selected by cross-validation per task",
    },
    "micare": {
        "pattern": "stage10.micare.*task-{task}*.rejected.1D",
        "transform": "none",
        "requires": "micare_nuisance",
        "requires_hint": "-micare in regressors mode",
        "note": "Rejected multi-echo ICA time courses, separately per run",
    },
    "motion": {
        "pattern": "stage02.moco.*task-{task}*.motion.1D",
        "transform": "none",
        "note": "6 rigid-body parameters from ffs_moco, per run",
    },
    "motion_deriv": {
        "pattern": "stage02.moco.*task-{task}*.motion.1D",
        "transform": "deriv",
        "note": "temporal derivative of the same file (1d_tool.py -derivative)",
    },
    "locomoco": {
        "pattern": "stage03.nlmoco.*task-{task}*_locomoco_pcs.1D",
        "transform": "none",
        "requires": "locomoco",
        "note": "top-N temporal PCs of the residual nonlinear motion warp",
    },
    "motsim": {
        "pattern": "stage02.moco.*task-{task}*.motsim.1D",
        "transform": "none",
        "requires": "motsim",
        "note": "temporal PCs of the simulated motion-induced signal changes "
        "(Patriat 2017); models the SIGNAL motion caused rather than the "
        "parameters, so it replaces motion/motion_deriv rather than joining them",
    },
    "physio": {
        "pattern": "stage00.physio.*task-{task}*.regs.nuisance.1D",
        "transform": "none",
        "requires": "physio_nuisance",
        "requires_hint": "-physio with -physio_mode nuisance",
        "note": "RVT (5 lags) + cardiac and respiratory RETROICOR from the data (ffs_physio), "
        "evaluated at tzero -- the instant every voxel stands for after the "
        "slice-timed final resample; cardiac only when a heartbeat was found",
    },
}
# What a bare `-glm_ortvec` (or a recipe asking for nuisance) selects. Entries
# whose `requires` is unmet are dropped silently here — this is the default set,
# not an explicit request.
DEFAULT_GLM_ORTVEC = ("motion", "motion_deriv", "locomoco", "physio")


def apply_motsim_default(names: list[str]) -> list[str]:
    """Swap the motion parameters for MotSim in a set that came from a default.

    MotSim replaces ``motion``/``motion_deriv`` rather than joining them. Its PCs
    are derived FROM those same parameters, so carrying both spends 18 degrees of
    freedom to say what 12 already said; [[Patriat 2017]] compares the two as
    alternatives and never stacks them. Only applied to a set the user did not
    spell out -- naming both by hand is a deliberate choice and is honoured.
    """
    if "motsim" in names:
        return names
    out = [n for n in names if n not in ("motion", "motion_deriv")]
    return ["motsim", *out] if len(out) != len(names) else out


# ---------------------------------------------------------------------------
# Recipes: named bundles of defaults so users hit the ground running. Each maps
# to a dict of Options-field overrides; explicit CLI flags still win over these.
# A recipe only sets the *baseline* — future versions may tune more params.
# ---------------------------------------------------------------------------
RECIPES: dict[str, dict] = {
    # moco (to first-run/sbref) + GLM, in EPI space. Fast, minimal inputs.
    "bare_bones": {
        "go_to_anat": False,
        "distortion": False,
        "slicetiming_method": "none",
        "run_glm": True,
    },
    # slice timing (if present) + distortion + moco + xrun + linear anat + GLM.
    "simple": {
        "go_to_anat": True,
        "distortion": True,
        "slicetiming_method": "integrate",
        "run_glm": True,
    },
    # + nonlinear cross-run refinement.
    "simple_nonlin": {
        "go_to_anat": True,
        "distortion": True,
        "slicetiming_method": "integrate",
        "xrun_nonlin": True,
        "run_glm": True,
    },
    # + nonlinear anat (ffs_segment) — needs an anat and a subject TPM.
    "complete": {
        "go_to_anat": True,
        "distortion": True,
        "slicetiming_method": "integrate",
        "xrun_nonlin": True,
        "anat_nonlin": True,
        "run_glm": True,
    },
    # everything + locomoco (residual NL motion); its warp-PCs join motion and
    # motion-derivative as GLM nuisance (see GLM_ORTVEC).
    "extreme": {
        "go_to_anat": True,
        "distortion": True,
        "slicetiming_method": "integrate",
        "xrun_nonlin": True,
        "anat_nonlin": True,
        "locomoco": True,
        "glm_ortvec": list(DEFAULT_GLM_ORTVEC),
        "run_glm": True,
    },
}
RECIPES["legacy_extreme"] = RECIPES["extreme"]
RECIPES["minimal"] = {**RECIPES["bare_bones"], "glm_ortvec": ["motion"]}
RECIPES["standard"] = {**RECIPES["simple"], "anat_nonlin": True, "glm_ortvec": ["motion"]}
RECIPES["thorough"] = {
    **RECIPES["standard"],
    "xrun_nonlin": True,
    "xfmap_nonlin": True,
    "xses_nonlin": True,
    "glm_ortvec": ["motion", "motion_deriv"],
}
RECIPES["extreme"] = {
    **RECIPES["thorough"],
    "locomoco": True,
    "glm_ortvec": ["motion", "motion_deriv", "locomoco"],
}
ADAPTIVE_RECIPES = ("minimal", "standard", "thorough", "extreme")

# simple_linear is a spelling alias of simple.
RECIPES["simple_linear"] = RECIPES["simple"]

# One-line, stage-wise summary of each recipe (shown in --help). Order matters.
RECIPE_SUMMARY: dict[str, str] = {
    "minimal": "EPI space, motion correction and rigid alignment. GLM with motion.",
    "standard": "Default. Add slice timing, fieldmap correction and nonlinear anatomical alignment when available.",
    "thorough": "Add nonlinear run, fieldmap group and session alignment, plus motion derivatives.",
    "extreme": "Add locomoco and its nuisance PCs to thorough.",
    "bare_bones": "moco (→sbref/first vol) + GLM, in EPI space. No slice-timing, distortion, or anat. Fast.",
    "simple": "slice-timing (if present) + distortion (if fmaps) + moco + cross-run align + LINEAR anat + GLM.",
    "simple_linear": "alias of simple.",
    "simple_nonlin": "= simple, plus nonlinear cross-run refinement.",
    "complete": "= simple_nonlin, plus NONLINEAR anat (ffs_segment; needs -anat/-suma and a TPM, or -suma).",
    "legacy_extreme": "= complete, plus locomoco (residual NL motion); GLM nuisance = motion + "
    "motion deriv + locomoco warp-PCs.",
}


def recipe_help() -> str:
    """Formatted recipe list for the CLI epilog."""
    lines = ["recipes (stage defaults; any explicit flag overrides the recipe):"]
    lines += [f"  {name:<14} {RECIPE_SUMMARY[name]}" for name in RECIPE_SUMMARY]
    return "\n".join(lines)
