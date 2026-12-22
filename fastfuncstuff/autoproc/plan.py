"""Processing plan: reference resolution + per-run warp-chain composition.

Turns a scanned :class:`~fastfuncstuff.autoproc.bids.Subject` plus the user's
options into a :class:`Plan` — the fully-resolved description the emitter walks
to write bash. All alignment *policy* lives here (which session/fmap/run is the
reference, which transform links a given run needs); the emitter only turns
tokens into filenames.

Warp-chain token order (output/anat space → native source; the same order
``ffs_nwarp -nwarp`` consumes, leftmost acting first on the output coordinate)::

    mni_nl mni_lin  refanat_lin refanat_nl  anat_lin  xref_nl xref_lin  anat_nl  xses_nl xses_lin
        xfmap_nl xfmap_lin  blip_half  wxrun_nl wxrun_lin  locomoco  moco

Verified against both reference ffs scripts and the AFNI final-apply block:
  * own-anat, single session (floc):   anat_lin  anat_nl  blip_half  wxrun*  ...
  * grand-reference (primary→floc):    anat_lin(borrowed)  xref_lin  anat_nl  blip_half  wxrun*  ...
``anat_nl`` (an ffs_segment invwarp computed on the *current* data) sits just
below the anat/xref block in both. It is estimated on the *grandmean* — which
lives in the reference session's space — so it must act on data that xses has
already brought there; listing it above ``xses_*`` is what does that (bug of
record: multi-session runs had it acting in session-native space). The
per-level lin/nl order is deliberately
*not* uniform (anat is lin-then-nl; the cross-* levels are nl-then-lin) — it
mirrors how each tool stores its warp, and matches the reference scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from fastfuncstuff.autoproc import config
from fastfuncstuff.autoproc.bids import BoldRun, FmapGroup, Session, Subject
from fastfuncstuff.autoproc.family import Family, detect_families, link_families


@dataclass
class Options:
    """Resolved autoproc options relevant to plan/warp-chain construction.

    Populated from the CLI Namespace; kept as a plain dataclass so plan tests
    can construct it directly without argparse.
    """

    recipe: str | None = None  # named preset (for the header/provenance only)
    stage_overrides: dict[str, str] = field(default_factory=dict)

    def stage_opts(self, key: str) -> str:
        engine = self.engine(key)
        if engine != "ffs":
            own = self.stage_overrides.get(key, config.engine_opts(engine, key))
            return f"-engine {engine} {own}".strip()
        if key in self.stage_overrides:
            return self.stage_overrides[key]
        if key in config.NL_STAGE_KEYS:
            return config.nl_stage_opts(getattr(self, key + "_backend"), key)
        if key == "mni_nonlin" and self.mni_backend in config.EXTERNAL_MNI_BACKENDS:
            return config.nl_stage_opts(self.mni_backend, key)
        return config.DEFAULT_OPTS[key]

    def engine(self, stage: str) -> str:
        """Whose program estimates a moco or linear stage: "ffs" unless set."""
        if stage in ("moco", "anat", *config.LIN_BACKEND_STAGES):
            return getattr(self, f"{stage}_backend")
        return "ffs"

    rest_analysis: list[str] = field(default_factory=list)
    rest_tasks: list[str] = field(default_factory=lambda: ["rest", "resting"])
    fc_atlas: list[str] = field(default_factory=list)
    fc_seed_1d: list[str] = field(default_factory=list)
    fc_opts: str = ""
    ica_opts: str = ""
    ica_blur: float | None = None

    hrfopt: bool = False
    hrfopt_opts: str = ""
    denoise: bool = False
    denoise_opts: str = ""
    micare: bool = False
    micare_mode: str = "regressors"
    micare_opts: str = ""
    micare_backend: str = "ffs"  # whose multi-echo ICA: ours or tedana itself

    @property
    def micare_nuisance(self):
        return self.micare and self.micare_mode == "regressors"

    want_nordic: bool = False
    # Data-derived physio (ffs_physio) from the raw slices. Single-echo 2-D.
    physio: bool = False
    # "nuisance": regressors at tzero as a GLM nuisance (-glm_ortvec physio) on the
    # resampled data. "clean": regressed out of the raw slices before slice timing,
    # moco and the final resample (afni_proc's ricor order).
    physio_mode: str = "nuisance"
    # Carry the phase timeseries through the pipeline: unwrap it up front
    # (after NORDIC when NORDIC runs), then ride it along the magnitude's warp
    # chain at the final resample. Nothing between those two points touches it.
    phase_proc: bool = False
    phase_drift: bool = True  # -phase_proc: ffs_phasedrift after the unwrap
    # MEDIC (multi-echo, -phase_proc): the per-frame field map from the unwrap stage is
    # the distortion correction -- moco reads the undistorted echoes, the chain carries
    # the time-varying warp, and fieldmaps are not used.
    medic: bool = False
    # Phase regression after stage10, into phasereg_NN/ (and a GLM on its output).
    phasereg: bool = False
    phasereg_opts: str = ""
    # Multi-echo phase regression. "per_echo": each echo against its own phase, then the
    # corrected echoes are combined. "field": the optimal combination against ONE
    # frequency-shift series fitted from every echo's phase (ffs_t2smap -field_hz).
    phasereg_me: str = "per_echo"
    # "auto": sPR restricted to ffs_veinmask's candidates when tissue maps exist.
    phasereg_veins: str = "off"
    # Temporal deveining after stage10, into hrftdv_NN/: per-column early/late HRF
    # pairs (ffs_hrftdv) from each task's design TOML, and that model fit with them.
    # "pair": {cond}_early + {cond}_late; "pooled_late": early per condition + one
    # late -dsort column per voxel.
    hrftdv: bool = False
    hrftdv_model: str = "pair"
    hrftdv_opts: str = ""
    tissue: list[str] | None = None  # GM/WM/CSF fractions in anat space
    # 3-D (slab/partition-encoded) vs 2-D multi-slice EPI. Decides whether
    # anything per-slice (ffs_phasedrift) has acquired slices to work on.
    acq_3d: bool = False
    noise_vols: int = 0
    # {task: N} from -cut_task_vols: every run of that task keeps its first N
    # volumes (a shorter run is left alone). Applied as a sub-brick selector on the
    # source in the data table, so NORDIC, moco and the final resample all read the
    # same cut series. A cut task is taken to have NO noise volumes (see
    # run_noise_vols): a run that needs cutting was usually stopped early, before
    # the noise scans were acquired.
    cut_task_vols: dict[str, int] = field(default_factory=dict)
    # {task: label} from -family: these tasks form the named family whatever their
    # acquisition signatures say (see family.detect_families).
    family_overrides: dict[str, str] = field(default_factory=dict)
    # -family_ref: which family the others align to (a family.ROOT_MODES mode or a
    # label); "anat" (the default) aligns every family to the anat on its own.
    # Families can differ a great deal (slab vs whole brain, 7T vs 3T-like
    # readouts), and each is best aligned to the anat by its own anat_lin/anat_nl
    # rather than through a root; they meet at the anat, whose chain they share.
    family_ref: str = "anat"
    # -family_link LABEL root|anat: per-child override of the overlap decision.
    family_links: dict[str, str] = field(default_factory=dict)
    # -xfam_min_overlap: least fraction of a child's FoV the root must cover.
    xfam_min_overlap: float = 0.5
    # -xfam_nonlin: after the rigid cross-family link, a warp along the child's own
    # PE axis onto the root, fitted in the child's EPI frame.
    xfam_nonlin: bool = False
    # Set by build_plan on a child family's own plan, never by the user: its chain
    # carries xfam_lin, the rigid link onto the root family's corrected anchor.
    xfam_link: bool = False
    # ffs_nordic -task_rescue MODE, verbatim. Off by default for the same reason
    # locomoco_detask is: the stage00 -task_qc diagnostic MEASURES how much of the task
    # went out with the noise, and this ACTS on it. Read the report first.
    nordic_task_rescue: str | None = None
    # Carry NORDIC's per-voxel component count through the warp chain and charge it
    # against the GLM's degrees of freedom. ON by default: without it a NORDIC run's
    # t/F stats are labelled with the model dof the GLM thinks it has, which is not the
    # dof the data has left, and the comparison against a non-NORDIC run is then a
    # comparison of two differently-optimistic p-values rather than of two denoisings.
    nordic_dof_adjust: bool = True
    # The per-run task QC (ffs_nordic / ffs_locomoco -task_qc). Both default OFF: they
    # change nothing in the output and are slow (design fits on data and field plus an
    # ICA sweep per run). Events still reach a stage that ACTS on them (-task_rescue,
    # -detask, -ref paired) without these.
    nordic_task_qc: bool = False
    locomoco_task_qc: bool = False
    slicetiming_method: str = "integrate"  # integrate (fold into final resample) | first | none
    # Within-TR time (s) slice timing aligns every slice to; the GLM samples its
    # model there (ffs_reml -microtime_offset).  0 = the first slice.
    tzero: float = 0.0
    # One slice-timing file (text, one offset per slice in seconds, or a JSON with
    # SliceTiming) used for EVERY run, in place of each run's BIDS sidecar. For
    # data whose sidecars carry no SliceTiming. None → per-run sidecar.
    slicetiming_file: str | None = None
    # Volume TR (seconds) for every run, overriding the sidecar/header value. 3D
    # acquisitions often store the per-partition time in the header, not the
    # volume TR, which is the number slice timing and the GLM actually need.
    tr: float | None = None
    distortion: bool = True  # apply fieldmap distortion correction when fmaps exist
    run_glm: bool = True  # emit the GLM stage enabled (else behind FFS_RUN_GLM)
    # Named nuisance sources for the GLM, keys of config.GLM_ORTVEC (e.g.
    # ["motion", "motion_deriv", "locomoco"]). Empty = no nuisance regressors.
    glm_ortvec: list[str] = field(default_factory=list)
    # Continuous stimulus vectors for the GLM: (LABEL[:mod], path-or-glob) pairs,
    # each becoming one [[stim_vec]] block. `{task}` in the path is substituted
    # per task. Unlike glm_ortvec these are user-supplied files -- nothing in the
    # pipeline produces them -- so they are named directly rather than by key.
    glm_stim_vec: list[tuple[str, str]] = field(default_factory=list)
    # Extra ffs_reml flags appended to the GLM command, as one string.
    glm_opts: str = ""
    # TRs dropped from each end of every run at GLM time (ffs_reml
    # -drop_first/-drop_last). Dropping leading TRs shifts the event timing back
    # by N*TR automatically -- the design is compiled against the trimmed runs.
    glm_drop_first: int = 0
    glm_drop_last: int = 0
    # Spatial smoothing FWHM (mm) applied inside the GLM (ffs_reml -do_blur), or
    # None for none. Smoothing at GLM time rather than as a preprocessing stage
    # keeps stage10 unsmoothed: the blurred fit is a *parameter of the model*, so
    # its buckets carry a `blur<FWHM>` token (naming.blur_tag) and a re-run at a
    # different FWHM neither re-does preprocessing nor clobbers the first fit.
    glm_blur: float | None = None
    # Per-task override of the above (``-glm_blur 6 ImgStim``): a task in here is
    # smoothed at its own FWHM, everything else at ``glm_blur``. Spatial scale is
    # a property of the EFFECT being looked for -- a retinotopy run and a
    # whole-brain localiser of the same session do not want the same kernel --
    # and the tag keeps the buckets apart, so this needs no second pipeline.
    sep_glm_blur: dict[str, float] = field(default_factory=dict)
    # Free-form token naming this model variant, sharing the blur tag's slot
    # (``stage12.fir.stats-reml.task-X.nii.gz``). What it means is the user's
    # business -- a different nuisance set, a different HRF, a hand-edited TOML;
    # all the pipeline knows is that two variants must not share a bucket name.
    glm_label: str | None = None
    # Which stage10b mask the GLM is fit inside: "none" (every voxel in the
    # dataset, the default -- a mask is an analysis decision, and an over-tight
    # one drops voxels from the stats with nothing to show for it), "epi" (what
    # was acquired), "anat" (what is brain) or "brain" (both — the intersection,
    # stage10.mask_brain). The masks
    # themselves are always built; this only decides which one ffs_reml is given.
    glm_mask: str = "none"
    # Attach Monte-Carlo cluster-size tables to the stat buckets (ffs_reml
    # -clustsim). Opt-in: the inputs are all there and it costs ~100 s a task,
    # but a cluster-correction table is a statistical claim, not a default.
    clustsim: bool = False
    # The null behind -clustsim / -surface_clustsim: "acf" (3dClustSim-compatible,
    # the safe default) or "resid" (the residuals' own spatial covariance; recommended,
    # and all but required with a blur that varies smoothness on purpose).
    clustsim_null: str = "acf"
    # Smoothing TO a target instead of BY a kernel (exclusive with glm_blur): a FWHM
    # (-blur_to_fwhm, spatially varying with glm_blur_local) or a residual tSNR
    # (-blur_to_tsnr, capped at glm_blur_max_fwhm). Dataset-wide, not per task.
    glm_blur_to: float | None = None
    glm_blur_local: bool = False
    glm_blur_tsnr: float | None = None
    glm_blur_max_fwhm: float | None = None
    glm_blur_nbhd: float | None = None
    # Write the design TOML even if one is already there (an edited spec is
    # otherwise never clobbered — that is the whole point of generating it).
    glm_spec_overwrite: bool = False
    # Column names inside the events TSVs: (onset, duration, trial_type). None =
    # the BIDS defaults. ``spec_event_cols`` applies to every task;
    # ``sep_spec_event_cols`` maps a task name to its own triple and wins for
    # that task — one non-BIDS task in a session does not force the others to
    # be spelled out. A requested column that is not in the file falls back to
    # the defaults for that task, with a warning.
    spec_event_cols: tuple[str, str, str] | None = None
    sep_spec_event_cols: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    # Trial types left out of the model entirely (ffs_reml -event_ignore, written
    # as [meta].drop_trial_types). None = the spec's own default list; a given
    # list REPLACES it, and an empty list models every trial type.
    # ``sep_event_ignore`` wins for the task it names.
    event_ignore: list[str] | None = None
    sep_event_ignore: dict[str, list[str]] = field(default_factory=dict)
    # Event-time rounding written into every [[events]] block: decimal places
    # (0 = nearest second) or "TR". Same wide + per-task split as glm_blur. The
    # common reason is duration jitter: from_events splits a condition into one
    # column per EXACT duration, which can make a design singular.
    round_onsets: int | str | None = None
    sep_round_onsets: dict[str, int | str] = field(default_factory=dict)
    round_durations: int | str | None = None
    sep_round_durations: dict[str, int | str] = field(default_factory=dict)
    # {task: [EventFilter]} from -event_filter_in/-event_filter_out, written to that
    # task's [meta].event_filters. A filtered design is a model variant, so it must
    # carry -glm_label, which also names its TOML (see glm.spec_path).
    event_filters: dict[str, list] = field(default_factory=dict)
    # {task: [path]} from -prebuilt_contrasts: TOML fragments of [[contrasts]]
    # validated against the design's labels and appended verbatim to its TOML.
    prebuilt_contrasts: dict[str, list[str]] = field(default_factory=dict)
    # ffs_moco -motsim SPEC, verbatim ("both,12", "forward,0.95", ...). None =
    # off. Estimated inside stage02 rather than as a stage of its own: the base
    # volume and the matrices are already there, and the backward variant's
    # re-registration then inherits the settings of the correction that ran.
    # Feeds the GLM through GLM_ORTVEC["motsim"].
    motsim: str | None = None
    # TR censoring limits (ffs_moco -censor_motion / -censor_outliers); None = off.
    # stage02 writes a per-run keep mask, stage12 concatenates each task's and
    # hands it to ffs_reml -censor (the gap-aware path, not spike regressors).
    censor_motion: float | None = None
    censor_outliers: float | None = None
    locomoco: bool = False
    # ffs_locomoco -detask MODE, verbatim. Off by default and deliberately so: it
    # CHANGES the field the correction applies, where the -events diagnostic the
    # locomoco stage always emits only measures the contamination. Read that first.
    locomoco_detask: str | None = None
    # Phase INTO locomoco (ffs_locomoco -phase, the joint magnitude+phase solve) is an
    # experiment that did not hold up: on the hardest 3-D run (1.25 mm, 3 echoes) it left
    # 2-4x more partition wiggle than magnitude alone at the later echo. Opt-in only.
    locomoco_phase: bool = False
    # -medic corrects in-plane distortion frame by frame, so by default locomoco does not
    # also solve the in-plane axis: 3-D keeps only the TE-scaled partition shift, and 2-D
    # (no partition axis) skips locomoco altogether. True keeps the in-plane solve on top.
    medic_inplane_locomoco: bool = False
    # Cross-run linear engine: "allineate" (each run to its anchor, one pair at a
    # time) or "moco" (each anchor's runs registered as one short series with
    # ffs_moco -stack; aligned ds004539's thin slabs better). Same matrices out.
    xrun_method: str = "allineate"
    # The image that estimates cross-run and cross-session alignment (the
    # "primary lane"): "auto" = the SBRef when every run's is the moco base, else
    # the post-moco max; or a fixed sbref / mean / max / min / median.
    xrun_ref: str = "auto"
    xrun_nonlin: bool = False
    xfmap_nonlin: bool = False
    xses_nonlin: bool = False
    # Estimate the nonlinear refinement in the SOURCE's own frame instead of the
    # base's: hand ffs_formwarp the linear stage's matrix and its *un*-allineated
    # input, and it inverts the matrix, pulls the base onto the source grid, and
    # solves there. The source is never resampled. Per stage, because the trade
    # depends on which image has the fuller FoV -- see ../fmri_wiki/concepts/SyN.md,
    # where the default (base-frame) arrangement measured better at a clipped edge.
    xrun_nonlin_in_source: bool = False
    xfmap_nonlin_in_source: bool = False
    xses_nonlin_in_source: bool = False
    # Another program for the motion (3dvolreg, niimath) or the cross-run/fmap/session
    # matrices (3dAllineate, niimath, fireants). It only estimates; our tool runs it.
    moco_backend: str = "ffs"
    xrun_backend: str = "ffs"
    xfmap_backend: str = "ffs"
    xses_backend: str = "ffs"
    anat_backend: str = "ffs"  # EPI to anat: ffs | synthmorph
    # Runs of a stage at a time on the CPU -> JOBS (auto | N | NxT); a GPU goes one by one.
    jobs: str = "auto"
    # Which engine estimates each nonlinear refinement. Per stage because the
    # stages are different problems: cross-run is a small residual between two
    # images of one head minutes apart, cross-session can be a different day and
    # a different shim. `-nl_backend` sets all three; the per-stage flags exist
    # because a study that measured them separately should be able to say so.
    xrun_nl_backend: str = config.DEFAULT_NL_BACKEND
    xfmap_nl_backend: str = config.DEFAULT_NL_BACKEND
    xses_nl_backend: str = config.DEFAULT_NL_BACKEND
    anat_nl_backend: str = config.DEFAULT_NL_BACKEND
    ref_anat_nl_backend: str = config.DEFAULT_NL_BACKEND
    xfam_nl_backend: str = config.DEFAULT_NL_BACKEND
    # -anat_nonlin by ffs_segment (TPM-driven) or by registering the anat anchor
    # to the anat along the PE axis with the anat_nl backend.
    anat_nonlin_method: str = "segment"
    ref_ses: str | None = None
    fmap_ref: list[str] | None = None
    # -ref_image: which EPI-contrast image REPRESENTS a level. One vocabulary at
    # two levels — it picks each session's cross-session alignment source AND
    # (unless -anat_source overrides it) the image the anat step aligns. They are
    # the same question: "what stands in for this data in the space above it?".
    # None → the historical behaviour, i.e. the session mean for xses.
    ref_image: str | None = None
    go_to_anat: bool = True  # False → final space is the EPI grandmean
    final_dxyz: str | None = None  # final output voxel size (mm); None → input EPI res
    anat_nonlin: bool = False  # segment/rbr nonlinear anat refinement
    # -do_mni: one more affine+nonlinear pair at the head of every chain, taking
    # the anat (and so the whole dataset) to an MNI template. Applied in the same
    # single resample as everything else — see plan.py's chain order.
    do_mni: bool = False
    mni_template: str | None = None  # the template dataset (AFNI's MNI SSW [0])
    mni_backend: str = "optiwarp_hs"  # engine for the nonlinear half (-mni_use)
    anat_path: str | None = None  # T1w to align to (baked into the script if found)
    # Further T1w of the SAME acquisition (extra runs, other sessions). Aligned to
    # anat_path and averaged with it before anything else touches the anat.
    anat_extra: list[str] = field(default_factory=list)
    # -anat_skull yes: the anat still has a skull, so strip it in-script with
    # mri_synthstrip before anything aligns to it.
    anat_skull: bool = False
    # MP2RAGE through ffs_util_presurf before the average and the strip: one
    # (uni, inv2, inv1-or-None) per anat input, in [anat_path, *anat_extra] order.
    # Empty = the anat inputs are used as they are.
    presurf: list[tuple[str, str, str | None]] = field(default_factory=list)
    presurf_denoise: str = "off"  # off | reg | mprage (ffs_util_presurf -denoise)
    presurf_tpm: str | None = None
    moco_ref: str = "sbref"  # moco base: sbref|first|last|<int>  (sbref → sbref if present)
    # Which EPI-contrast image the anat linear step aligns to. All choices live on
    # the SAME grid (the reference fmap's undistorted space) — see
    # ``effective_anat_source``; they differ only in SNR/sharpness/contrast.
    # auto = sbmean where the SBRef lane exists, else grandmean (see
    # ``effective_anat_source``).
    anat_source: str = "auto"  # auto | grandmean | sbmean | ref_fmap | mean_fmap
    anat_nonlin_input: str = "auto"  # ffs_segment input: + blipfor | blip_pair
    # -grand_reference: path to ANOTHER autoproc results dir whose anat matrix
    # this run borrows; this data's grandmean is aligned to that ref (xref_*).
    # This is how a filtered `primary`-only script anchors on a floc run.
    grand_reference: str | None = None
    grand_reference_nonlin: bool = False
    tpm: str | None = None  # subject tissue-probability template for ffs_segment
    tpm_source: str | None = None  # QC anat-in-EPI source for ffs_segment
    fs_tpm: bool = False  # build the TPM in-script from FreeSurfer (SUMA) outputs
    # Build the TPM in-script by segmenting the anat (head, skull and all) against
    # spm_tpm — the no-FreeSurfer path to subject priors.
    anat_tpm: bool = False
    spm_tpm: str | None = None  # SPM-style group TPM (tpm/TPM.nii) the builds read
    anat_t2: str | None = None  # T2w second channel for the anat_tpm segmentation
    suma_dir: str | None = None  # FreeSurfer SUMA dir (aseg.auto + SurfVol for the TPM)
    # -fs_subject with neither -suma nor -anat: the anat and the FreeSurfer priors
    # come from the subject's own mri/ volumes, converted to NIfTI in the work dir
    # by the anat prep (emit.py:FS_STAGED_VOLUMES). suma_dir then names that staged
    # folder, so every FreeSurfer-priors path downstream is the -suma path.
    fs_staged: bool = False
    # -surface_target: also sample every run onto this cortical mesh (ffs_nwarp -surf),
    # same chain minus the MNI links, master = the anat. fs_subject holds surf/.
    surface_target: list[str] | None = None
    fs_subject: str | None = None
    # -surface_qc: ffs_nwarp -surf_qc on every run (samples, voxel volume, blur map).
    surface_qc: bool = False
    # -surface_glm: stage12s, every task's model fit on every surface target and
    # hemisphere (same spec, censoring, TR, drop and -glm_opts as stage12; its own
    # smoothing, cluster tables and mask -- the cross-run stage10s mask).
    surface_glm: bool = False
    surface_glm_blur: float | None = None  # heat smoothing BY this FWHM (-do_blur)
    surface_glm_blur_to: float | None = None  # ... or TO it (-blur_to_fwhm)
    surface_glm_blur_local: bool = False  # ... spatially varying (-blur_to_local)
    surface_glm_blur_tsnr: float | None = None  # ... or to a residual tSNR (-blur_to_tsnr)
    surface_glm_blur_max_fwhm: float | None = None  # its cap (-blur_tsnr_max_fwhm)
    surface_glm_blur_nbhd: float | None = None  # local-estimate neighbourhood (-blur_to_nbhd)
    surface_clustsim: bool = False  # SurfClustSim area tables (-clustsim on vertices)
    surface_clustsim_niter: int | None = None
    surface_glm_opts: str = ""  # extra ffs_reml flags for the surface fits only
    events: list[str] | None = None  # events TSV(s) passed directly (bids format)
    # Explicit reference override (alternative to -grand_reference DIR): an EPI
    # contrast image to align to, the nwarp-order matrices mapping it to anat, and
    # the anat itself (copied in; used as ffs_segment tpm-space / QC).
    ref_file: str | None = None
    ref_transforms: list[str] | None = None
    ref_file_anat: str | None = None
    # -ref_anat: an anat from the EPI's own scanner (same gradients, usually the same
    # session) that the EPI aligns to -- anat_lin and anat_nl both land on it -- and
    # that is then taken rigid + full-3D nonlinear onto -anat, which stays the final
    # space. The ref→anat warp comes from ffs_segment against the anat's subject TPM
    # (segment) or from the ref_anat_nl backend (register).
    ref_anat: str | None = None
    ref_anat_nonlin_method: str = "segment"
    # (uni, inv2, inv1-or-None) when -ref_anat is an MP2RAGE UNI: presurfer's
    # MPRAGEised head stands in for it from the first step on.
    ref_presurf: tuple[str, str, str | None] | None = None
    # Emit the ``stageNN.QC.*`` stacks: at every level, the set of images that
    # stage claims to have brought into one space, concatenated along time into a
    # single 4-D file. Cheap (one temporal concat per group) and it is what makes
    # a misregistration visible instead of inferred.
    qc: bool = True
    # Batched stages (moco, final resample) skip already-complete runs by default
    # (via each tool's -batch_skip). True forces every run to re-process.
    batch_overwrite: bool = False
    # Output compression suffixes appended after ``.nii`` (emitted as FMT /
    # FINAL_FMT / GLM_FMT). "" = uncompressed .nii, ".gz", or ".zst". Working
    # intermediates default to .zst (read many times); final + GLM to .gz
    # (portable). See config.DEFAULT_*_FMT.
    fmt: str = config.DEFAULT_FMT
    final_fmt: str = config.DEFAULT_FINAL_FMT
    glm_fmt: str = config.DEFAULT_GLM_FMT
    # Compute device handed to every ffs_* stage as ``-device $DEVICE``
    # (cuda | mps | cpu | auto, plus the "cuda,0" / "cpu,8" forms every ffs CLI
    # parses). Emitted as the DEVICE variable so it stays editable in the script.
    device: str = config.DEFAULT_DEVICE
    # Opt-in: start a job-scoped fork daemon (ffs_daemon) at the top of the
    # emitted script so repeated ffs_* stages skip Python/torch/numba imports.
    use_daemon: bool = False

    @property
    def physio_nuisance(self) -> bool:
        """-physio writes a GLM nuisance (the -glm_ortvec physio source)."""
        return self.physio and self.physio_mode == "nuisance"

    @property
    def physio_clean(self) -> bool:
        """-physio regresses the raw slices before anything else reads them."""
        return self.physio and self.physio_mode == "clean"

    @property
    def has_grand_ref(self) -> bool:
        """True when a reference anchor is set (either the results-dir or the
        explicit ref_file form)."""
        return self.grand_reference is not None or self.ref_file is not None


# Canonical chain order, reference-side first. Each token carries the level it
# belongs to so the drop rules read cleanly.
_CHAIN_ORDER = (
    # -do_mni: anat → MNI template, estimated on the (skull-stripped) anat itself
    # and therefore acting last on the data — which in this leftmost-acts-first
    # order puts it at the very head. The pair is (nl, lin) like every other
    # "affine then warp" level: the warp was estimated FROM the affine result.
    "mni_nl",
    "mni_lin",
    # A child family's rigid link onto the root family's corrected anchor. Both
    # anchors are in anat space, so it acts on the output coordinate before this
    # family's own anat_lin does — and below MNI, which is estimated on the anat.
    "xfam_lin",
    # -ref_anat: the final anat → the same-scanner ref anat the EPI was aligned to.
    # Lin-then-nl like anat_*: the warp is fitted in the ref anat's own frame
    # (ffs_segment's source-side invwarp, or a backend run in-source), so it acts
    # after the matrix on the output coordinate. Below xfam_lin, which links two
    # anchors that are already in the final anat's space.
    "refanat_lin",
    "refanat_nl",
    "anat_lin",
    "xref_nl",
    "xref_lin",
    # -xfam_nonlin: the child's PE-axis refinement onto the root. Fitted in the
    # child's EPI frame, the one anat_lin lands in and anat_nl acts in, so it sits
    # between the two — along the same axis as anat_nl, never on the anat grid,
    # where that axis is a diagonal.
    "xfam_nl",
    # anat_nl is estimated on the grandmean (reference-session space), so the
    # data must already be there when it acts — i.e. AFTER xses, which in this
    # leftmost-acts-first order means it is listed BEFORE the xses tokens.
    "anat_nl",
    "xses_nl",
    "xses_lin",
    "xfmap_nl",
    "xfmap_lin",
    "blip_half",
    "wxrun_nl",
    "wxrun_lin",
    "locomoco",
    "moco",
    # MEDIC acts on the raw frame, before moco: moco was estimated on its output.
    "medic",
)


# Every link at or above anat_nl acts in anat (or reference) space and is estimated
# FROM the grandmean, so none of it can act on the way TO the grandmean. Derived
# from the order, not listed, so a new head link cannot be left out (bug of record:
# xfam_lin/xfam_nl reached stage08's gmrun chain before stage09 had made them).
ABOVE_GRANDMEAN: frozenset[str] = frozenset(_CHAIN_ORDER[: _CHAIN_ORDER.index("anat_nl") + 1])


@dataclass
class PlanRun:
    bold: BoldRun
    fmap: FmapGroup | None
    is_ref_session: bool
    is_ref_fmap: bool
    is_ref_run: bool  # only meaningful in first-run-anchored (no-fmap) mode
    # The DISTORTED forward image of this run's fmap group (its blip_up input) —
    # the xrun base, since blip_half undistorts *after* xrun in the chain.
    fmap_forward: str | None = None
    # The run fmap_forward was borrowed from, when that is its raw 4D BOLD (no
    # SBRef). The emitter then uses this run's post-moco image instead, so the
    # field, the xrun base and the run's own moco all share one frame (raw volume 0
    # or a median of the uncorrected series do not).
    fmap_forward_donor: PlanRun | None = field(default=None, repr=False, compare=False)
    # The session's reference fmap id — the common (undistorted) grid that the
    # cross-fmap alignment and the per-run premeans land on. Set for EVERY run of
    # a session that has fieldmaps, including one with no fieldmap of its own:
    # that run still has to land on this grid or it drops out of the session mean
    # (bug of record: an unclaimed run aligned to the session's first run instead,
    # so its runmean sat on a different grid AND was never undistorted).
    ref_fmap_id: str | None = None
    # Kind of that reference group, which decides which stage04 output is its
    # forward image: a pepolar pair's is sub-brick 0 of ``_unwarped``, a GRE
    # group's is its ``_mean`` (one warped run rep — there is no pair to average).
    ref_fmap_is_b0: bool = False
    # This run was not claimed by any fieldmap's IntendedFor / acquisition time and
    # inherited the session's reference group. Header-note only.
    fmap_inherited: bool = False
    warp_chain: list[str] = field(default_factory=list)
    # This run's SBRef is usable as an alignment source: it exists, and the moco
    # base IS that SBRef — which is what puts it in the run's post-moco space
    # with no transform of its own (see ``run_average_chain``).
    use_sbref: bool = False
    # Label of this run's acquisition family (see family.py).
    family: str | None = None


@dataclass
class Plan:
    subject: str
    options: Options
    runs: list[PlanRun]
    ref_session: str | None
    multi_session: bool
    families: list[Family] = field(default_factory=list)
    # With more than one family: each family's own plan, built from only its runs.
    # The script runs each in its own folder (family.family_dir), so every family
    # gets its own grandmean, anat alignment, anat_nl, output grid and mask.
    family_plans: list[tuple[Family, Plan]] = field(default_factory=list)
    # On a child family's plan linked to the root: the root family and its plan,
    # whose corrected anchor xfam aligns this family's onto.
    xfam_root: tuple[Family, Plan] | None = None
    # On a family's plan: its anat-only prep (strip, autobox, TPM, MNI link) is
    # built once in the parent folder and linked in, not redone here.
    shared_anat: bool = False

    @property
    def use_sbref(self) -> bool:
        """True when the SBRef lane is available for the *whole* dataset.

        All-or-nothing on purpose: the lane's value is that every run's image is
        directly comparable to every other's, and a sesmean silently mixing SBRef
        and BOLD-mean contrast would be worse than either lane alone. A dataset
        that has SBRefs at all normally has one per BOLD run.
        """
        return bool(self.runs) and all(pr.use_sbref for pr in self.runs)


def task_cut(pr: PlanRun, opt: Options) -> tuple[int, int] | None:
    """``(raw volumes, kept volumes)`` when -cut_task_vols shortens this run, else
    None: its task has no cut, or the run is already at or below it."""
    n_keep = opt.cut_task_vols.get(pr.bold.task)
    if n_keep is None:
        return None
    from fastfuncstuff.design.spec import bold_header

    n_raw, _ = bold_header(pr.bold.mag_path)
    return (n_raw, n_keep) if n_raw > n_keep else None


def run_noise_vols(pr: PlanRun, opt: Options) -> int:
    """Trailing noise volumes in this run: -noise_vols, or 0 for a -cut_task_vols task.

    The whole task, not just the runs the cut shortens: a task that needs cutting
    was stopped early at least once, so its trailing volumes cannot be trusted to
    be noise scans in any of its runs, and trimming "noise" off an early-stopped
    run would throw away task volumes and hand them to NORDIC as noise.
    """
    return 0 if pr.bold.task in opt.cut_task_vols else opt.noise_vols


def run_average_chain(pr: PlanRun) -> list[str]:
    """The run's chain minus the tokens that describe *within-run* motion.

    The chain for anything whose space is the run as a whole rather than one
    volume of it: the SBRef (it IS the moco base, so ``moco`` would be a double
    correction), and any per-run summary map estimated across every frame, such
    as NORDIC's ``_numcomps`` dof map.

    ``locomoco`` goes for the same reason one step out: it converges to the mean
    of the rigid-corrected series, and its per-volume PE wiggles average to
    roughly nothing over a run, so that mean and the moco base describe the same
    space to within the accuracy locomoco itself is correcting.

    Both tokens are time-varying, so applying them to a 3-D image does not even
    pose the intended question: ffs_nwarp resolves a time-varying transform at
    frame 0, and there is nothing special about the first volume's pose.

    ``medic`` stays, although it is time-varying too: the images this chain serves
    under -medic (NORDIC's dof map; the SBRef is not used then) are in the raw,
    distorted space, and most of a frame's distortion is the static field, so its
    frame-0 warp undistorts them far better than leaving them distorted would. The
    moco/locomoco lane images are the opposite -- already undistorted, because moco
    registered MEDIC's output -- which is why the grandmean chain drops it.
    """
    return [tok for tok in pr.warp_chain if tok not in ("moco", "locomoco")]


def ref_anchor(plan: Plan) -> PlanRun | None:
    """The run carrying the *reference* fieldmap of the *reference* session — the
    group whose undistorted mean defines the space everything else lands on.

    ``None`` when no run has a fieldmap (``-no_distortion``, or no fmaps scanned),
    which is what makes the fmap-based anat sources unreachable.
    """
    with_fmap = [pr for pr in plan.runs if pr.fmap is not None]
    for pr in with_fmap:
        if pr.is_ref_session and pr.is_ref_fmap:
            return pr
    # Reference session has no fmap of its own: fall back to any ref-fmap group.
    for pr in with_fmap:
        if pr.is_ref_fmap:
            return pr
    return with_fmap[0] if with_fmap else None


def session_fmap_ids(plan: Plan, session: str | None) -> list[str]:
    """Fieldmap ids in one session, that session's reference first — the groups
    whose aligned means its ``mean_fmap`` representative averages."""
    ids: list[str] = []
    ref_id: str | None = None
    for pr in plan.runs:
        if pr.fmap is None or pr.bold.session != session:
            continue
        if pr.fmap.fmap_id not in ids:
            ids.append(pr.fmap.fmap_id)
        if pr.is_ref_fmap:
            ref_id = pr.fmap.fmap_id
    if ref_id in ids:
        ids.remove(ref_id)
        ids.insert(0, ref_id)
    return ids


def effective_ref_image(plan: Plan, session: str | None, requested: str) -> str:
    """Resolve a representative-image request against what ONE session can supply.

    ``ref_fmap`` / ``mean_fmap`` need fieldmaps in *that* session; without them its
    own mean is the only image there is. ``mean_fmap`` with a single group
    degenerates to ``ref_fmap`` — averaging one image is just that image.
    ``sbmean`` needs the SBRef lane (dataset-wide, by construction).
    """
    # "grandmean" names the level's OWN mean of the data — the session mean at the
    # session level, THE grandmean at the top. One token, because it is one idea.
    if requested == "grandmean":
        return requested
    if requested == "sbmean":
        return requested if plan.use_sbref else "grandmean"
    ids = session_fmap_ids(plan, session)
    if not ids:
        return "grandmean"
    if requested == "mean_fmap" and len(ids) == 1:
        return "ref_fmap"
    return requested


def session_ref_mode(plan: Plan, session: str | None) -> str:
    """Which representative image stands in for ``session`` at the cross-session
    alignment, resolved against what that session has. Defaults to the session's
    own mean, which is what the pipeline always used."""
    return effective_ref_image(plan, session, plan.options.ref_image or "grandmean")


def effective_anat_source(plan: Plan, requested: str | None = None) -> str:
    """Resolve an anat-source request against what the data can actually supply.

    Same vocabulary as ``-ref_image``, resolved against the *anchor* session —
    with one extra condition the per-session resolver cannot know about: the anat
    step aligns an image that must live in **grandmean space**, i.e. the reference
    session's. When the reference session has no fieldmap of its own, ``ref_anchor``
    falls back to some other session's group, whose undistorted mean is NOT in that
    space (it only gets there through xses, which is estimated downstream). Taking
    it would estimate the anat matrix in the wrong frame, so the fieldmap-based
    choices degrade to the grandmean there (bug of record).
    """
    mode = requested if requested is not None else plan.options.anat_source
    # "auto" = use the SBRefs when they exist. They already lead every other
    # alignment (``emit._primary_lane`` estimates xrun/xses from the SBRef lane),
    # and the anat step is the one cross-modal ``lpc`` fit in the pipeline — the
    # place a sharp, single-interpolation, single-band image matters MOST. Falling
    # back to the BOLD grandmean there wasted the very images the rest of the
    # pipeline is anchored on.
    if mode == "auto":
        mode = "sbmean" if plan.use_sbref else "grandmean"
    if mode == "grandmean":
        return mode
    if mode == "sbmean":
        return mode if plan.use_sbref else "grandmean"
    anchor = ref_anchor(plan)
    if anchor is None or anchor.bold.session != plan.ref_session:
        return "grandmean"
    return effective_ref_image(plan, anchor.bold.session, mode)


def _resolve_ref_session(subject: Subject, opt: Options) -> str | None:
    """The session everything else is aligned to (its reference fieldmap defines
    the final EPI space).

    An unrecognised ``-ref_ses`` raises rather than quietly falling back to the
    first session: the reference is the one choice that changes every warp chain
    in the script, and a typo'd label would produce a plausible-looking pipeline
    anchored on the wrong session.
    """
    labels = [s.session for s in subject.sessions]
    if opt.ref_ses is not None:
        want = opt.ref_ses[len("ses-") :] if opt.ref_ses.startswith("ses-") else opt.ref_ses
        if want in labels:
            return want
        have = ", ".join(str(lab) for lab in labels) or "(none scanned)"
        raise ValueError(f"-ref_ses {opt.ref_ses!r}: no such session in scope. Scanned: {have}")
    return labels[0] if labels else None


def _resolve_ref_fmap(session_fmaps: list[FmapGroup], opt: Options) -> FmapGroup | None:
    """Reference fmap group for a session: user-named id, else the first."""
    if not session_fmaps:
        return None
    if opt.fmap_ref:
        wanted = set(opt.fmap_ref)
        for fg in session_fmaps:
            if fg.fmap_id in wanted:
                return fg
    return session_fmaps[0]


def _pe_compatible(run: BoldRun, fg: FmapGroup) -> bool:
    """True when ``fg``'s displacement field is applicable to ``run`` — same phase-
    encode axis AND polarity. An unknown direction on either side is permissive
    (the scan is quirk-tolerant; the common case is a sidecar that omits it).

    Polarity matters as much as the axis: applying an AP field to a PA run doubles
    the distortion instead of removing it. For a GRE group the constraint is on the
    *warp*, not the measurement — the Hz field has no polarity — so a b0 group has
    already been split per polarity by :func:`split_b0_by_polarity` and ``pe_dir``
    reports which split this one is.
    """
    a, b = run.pe_dir, fg.pe_dir
    return not a or not b or a == b


def split_b0_by_polarity(fmaps: list[FmapGroup], bold_runs: list[BoldRun]) -> list[FmapGroup]:
    """Give each PE polarity a GRE group serves its own group (and hence its own
    warp), leaving reverse-PE groups untouched.

    A measured GRE field is polarity-free: the same Hz map corrects AP and PA runs
    alike. The *displacement* it implies is not — it flips sign — so one group
    cannot own one warp for both. Splitting here rather than emitting two warps per
    group keeps the rest of the pipeline's "one fmap_id, one blip stem" invariant,
    and the two halves land in different undistorted spaces, which cross-fmap
    alignment (stage05) already exists to reconcile.

    Groups whose runs are all one polarity (the overwhelmingly common case) come
    back unchanged apart from ``pe_override``, so no ids churn.
    """
    pe_by_run = {(r.task, r.run): r.pe_dir for r in bold_runs}
    out: list[FmapGroup] = []
    for fg in fmaps:
        if not fg.is_b0:
            out.append(fg)
            continue
        by_pe: dict[str | None, list[tuple[str, str]]] = {}
        for key in fg.intended_runs:
            by_pe.setdefault(pe_by_run.get(key), []).append(key)
        multi = len([pe for pe in by_pe if pe]) > 1
        for pe, keys in by_pe.items():
            # A suffix only when there is something to disambiguate; PE strings
            # carry a '-' that would read as a separator in the filename fragment.
            tag = (pe or "").replace("-", "neg") if multi else ""
            out.append(
                replace(
                    fg,
                    fmap_id=f"{fg.fmap_id}-{tag}" if tag else fg.fmap_id,
                    intended_runs=keys,
                    pe_override=pe,
                )
            )
    return out


def _fmap_for_run(
    run: BoldRun, session_fmaps: list[FmapGroup], ref_fmap: FmapGroup | None = None
) -> tuple[FmapGroup | None, bool]:
    """This run's fieldmap group, and whether it was inherited rather than claimed.

    ``IntendedFor`` (resolved in bids.py) is authoritative. A run no group claims
    falls back to the session's *reference* group when that group's field is
    applicable — one unclaimed run is far more likely to be a sidecar omission
    than a run genuinely acquired with no usable fieldmap, and the alternative
    (no fieldmap at all) strands it off the session's common grid. A run whose PE
    direction rules the reference field out gets no group: it still lands on the
    common grid (see ``_xrun_base``), just without undistortion.
    """
    # intended_runs holds (task, run) pairs, so this is collision-proof across
    # tasks that share run numbers (rest/run-01 vs skilled/run-01).
    for fg in session_fmaps:
        if (run.task, run.run) in fg.intended_runs:
            return fg, False
    if ref_fmap is not None and _pe_compatible(run, ref_fmap):
        return ref_fmap, True
    # A GRE field measured for this session applies to this run whatever its
    # polarity; only the warp differs, and the polarity split already built one
    # per direction. So an unclaimed run whose PE rules the reference split out
    # can still inherit its sibling instead of going uncorrected.
    if ref_fmap is not None and ref_fmap.is_b0:
        for fg in session_fmaps:
            if fg.is_b0 and _pe_compatible(run, fg):
                return fg, True
    return None, False


def _borrowed_forward(fg: FmapGroup, bold_runs: list[BoldRun]) -> BoldRun | None:
    """The run whose image stands in as this fieldmap's forward (blip-up) image.

    The one it was acquired NEXT TO in time — the nearest run at-or-after the
    fieldmap (a fieldmap is normally run just before the block it covers, the
    same convention :func:`bids._assign_by_time` claims runs by), else the
    nearest one at all. Not the first one in scan order.
    The pair is only a pair to the extent the head did not move between them:
    the field is estimated from forward-vs-reverse difference, so any motion in
    that gap is written straight into the field, and everything the group
    corrects inherits it. Session order is task-then-run, which in a session that
    interleaves tasks put the borrowed image tens of minutes from the fieldmap
    (bug of record: sub-3001's LR-run1 borrowed a run 16 minutes later when one
    2.5 minutes later was in the same group).

    Falls back to the first intended run when the sidecars carry no
    ``AcquisitionTime`` — there is nothing better to order by then.
    """
    mine = [b for b in bold_runs if (b.task, b.run) in fg.intended_runs]
    if not mine:
        return None
    ft = fg.acq_time
    timed = [b for b in mine if b.acq_time is not None]
    if ft is not None and timed:
        following = [b for b in timed if b.acq_time >= ft]  # type: ignore[operator]
        pool = following or timed
        return min(pool, key=lambda b: abs(b.acq_time - ft))  # type: ignore[operator]
    return mine[0]


def build_warp_chain(pr: PlanRun, opt: Options, multi_session: bool) -> list[str]:
    """Compose the ordered transform tokens for one run, applying drop rules.

    Drop rules:
      * no anat target → drop ``anat_*`` (final space = EPI grandmean).
      * reference session (or single session) → drop ``xses_*``.
      * reference fmap group (or no fmaps) → drop ``xfmap_*``.
      * no fmap for this run → drop ``blip_half`` and ``xfmap_*``.
      * first-run-anchored mode, reference run → drop ``wxrun_*``.
      * nonlinear links present only when the matching ``*_nonlin`` opt is set.
      * ``locomoco`` present only with ``-locomoco``.
    """
    has_fmap = pr.fmap is not None
    grand_ref = opt.has_grand_ref
    include = {
        "mni_lin": opt.go_to_anat and opt.do_mni,
        "mni_nl": opt.go_to_anat and opt.do_mni,
        "anat_lin": opt.go_to_anat,
        "refanat_lin": opt.go_to_anat and opt.ref_anat is not None,
        "refanat_nl": opt.go_to_anat and opt.ref_anat is not None,
        "xfam_lin": opt.go_to_anat and opt.xfam_link,
        "xfam_nl": opt.go_to_anat and opt.xfam_link and opt.xfam_nonlin,
        # xref: align this data's grandmean to the external reference's grandmean.
        "xref_lin": opt.go_to_anat and grand_ref,
        "xref_nl": opt.go_to_anat and grand_ref and opt.grand_reference_nonlin,
        "anat_nl": opt.go_to_anat and opt.anat_nonlin,
        "xses_lin": multi_session and not pr.is_ref_session,
        "xses_nl": multi_session and not pr.is_ref_session and opt.xses_nonlin,
        "xfmap_lin": has_fmap and not pr.is_ref_fmap,
        "xfmap_nl": has_fmap and not pr.is_ref_fmap and opt.xfmap_nonlin,
        "blip_half": has_fmap,
        # fmap-anchored: every run aligns to its fmap ref (always present).
        # first-run-anchored (no fmap): drop for the reference run.
        "wxrun_lin": has_fmap or not pr.is_ref_run,
        "wxrun_nl": (has_fmap or not pr.is_ref_run) and opt.xrun_nonlin,
        "locomoco": opt.locomoco,
        "moco": True,
        "medic": opt.medic and pr.bold.is_multiecho and pr.bold.phase_path is not None,
    }
    toks = [tok for tok in _CHAIN_ORDER if include.get(tok, False)]
    return _apply_in_source_swaps(toks, opt)


# Which option flips which (nonlinear, linear) pair. _CHAIN_ORDER is written
# leftmost-acts-first *on coordinates*, i.e. rightmost-acts-first on the data, so
# the default "affine then warp" reads as (nl, lin). Estimating the warp in the
# source frame makes it act on the data BEFORE the affine, which is the other order.
_IN_SOURCE_PAIRS = (
    ("xses_nonlin_in_source", "xses_nl", "xses_lin"),
    ("xfmap_nonlin_in_source", "xfmap_nl", "xfmap_lin"),
    ("xrun_nonlin_in_source", "wxrun_nl", "wxrun_lin"),
)


def _apply_in_source_swaps(tokens: list[str], opt) -> list[str]:
    """Swap each in-source stage's nonlinear link past its own affine.

    Only the pair moves; every other link keeps its place, because only that one
    warp changed the space it lives in.
    """
    out = list(tokens)
    for attr, nl, lin in _IN_SOURCE_PAIRS:
        if not getattr(opt, attr, False):
            continue
        if nl not in out or lin not in out:
            continue
        i, j = out.index(nl), out.index(lin)
        out[i], out[j] = out[j], out[i]
    return out


def medic_owns_inplane(opt: Options) -> bool:
    """-medic takes the in-plane axis from locomoco (unless asked to keep it)."""
    return bool(opt.medic and opt.locomoco and not opt.medic_inplane_locomoco)


def build_plan(subject: Subject, opt: Options) -> Plan:
    """Resolve references and build every run's warp chain."""
    if medic_owns_inplane(opt) and not opt.acq_3d:
        # 2-D: in-plane is MEDIC's and there is no partition axis, so locomoco has
        # nothing left to estimate. Off here, once, so the chain, the lanes, stage03 and
        # the GLM's locomoco regressors all agree (preflight makes every run -medic's).
        opt = replace(opt, locomoco=False)
    ref_session = _resolve_ref_session(subject, opt)
    multi_session = len([s for s in subject.sessions if s.session is not None]) > 1

    runs: list[PlanRun] = []
    for sess in subject.sessions:
        # Do this before anything reads sess.fmaps: the split can change fmap_ids,
        # and the reference group must be chosen from the post-split list.
        sess.fmaps = split_b0_by_polarity(sess.fmaps, sess.bold_runs)
        ref_fmap = _resolve_ref_fmap(sess.fmaps, opt)
        # -distortion off (e.g. bare_bones): treat as no fmaps → no blip/xfmap,
        # xrun falls back to first-run anchoring.
        # -medic: the per-frame field IS the distortion correction, so a fieldmap would
        # correct the same distortion twice.
        has_fmaps = bool(sess.fmaps) and opt.distortion and not opt.medic
        # First run of the session anchors xrun when there are no fmaps. Identity
        # is the BoldRun itself, not its `run` entity: a session whose runs are
        # distinguished by TASK (task-bar1/bar2/... with no run- entity) has
        # run=None everywhere, so comparing `run` made every run the reference and
        # dropped xrun alignment entirely (bug of record).
        session_first_run = sess.bold_runs[0] if sess.bold_runs else None
        # Each fmap group's DISTORTED forward = the image stage04 estimates the
        # field against, and hence the xrun base for that group: the fmap's own
        # matched-PE mate when it has one (self-contained AP/PA pair), else the
        # borrowed rep of one of its runs — which is always the case for a GRE
        # fieldmap, since a GRE acquisition is not an EPI and has no distorted
        # mate at all.
        forward_by_fmap: dict[str, str] = {}
        donor_by_fmap: dict[str, BoldRun] = {}
        if has_fmaps:
            for fg in sess.fmaps:
                if fg.forward_path is not None:
                    forward_by_fmap[fg.fmap_id] = str(fg.forward_path)
                    continue
                borrowed = _borrowed_forward(fg, sess.bold_runs)
                if borrowed is not None:
                    forward_by_fmap[fg.fmap_id] = str(borrowed.rep)
                    if borrowed.sbref_path is None:
                        donor_by_fmap[fg.fmap_id] = borrowed
        ref_fmap_id = ref_fmap.fmap_id if ref_fmap is not None else None
        session_runs: list[PlanRun] = []
        for bold in sess.bold_runs:
            fmap, inherited = (
                _fmap_for_run(bold, sess.fmaps, ref_fmap) if has_fmaps else (None, False)
            )
            pr = PlanRun(
                bold=bold,
                fmap=fmap,
                is_ref_session=(sess.session == ref_session),
                is_ref_fmap=(
                    fmap is not None and ref_fmap is not None and fmap.fmap_id == ref_fmap.fmap_id
                ),
                is_ref_run=(not has_fmaps and bold is session_first_run),
                fmap_forward=(forward_by_fmap.get(fmap.fmap_id) if fmap else None),
                # Every run of a fieldmap session shares the session's common grid,
                # whether or not it has a fieldmap of its own.
                ref_fmap_id=(ref_fmap_id if has_fmaps else None),
                ref_fmap_is_b0=(has_fmaps and ref_fmap is not None and ref_fmap.is_b0),
                fmap_inherited=inherited,
                # Only ``-moco_ref sbref`` makes the SBRef the post-moco space; any
                # other base leaves it an unregistered image with no transform of
                # its own, so the lane is off.
                # -medic: no per-frame field exists for the SBRef, so it cannot share
                # the undistorted space moco works in.
                use_sbref=(
                    bold.sbref_path is not None and opt.moco_ref == "sbref" and not opt.medic
                ),
            )
            pr.warp_chain = build_warp_chain(pr, opt, multi_session)
            session_runs.append(pr)
        by_bold = {id(pr.bold): pr for pr in session_runs}
        for pr in session_runs:
            donor = donor_by_fmap.get(pr.fmap.fmap_id) if pr.fmap is not None else None
            pr.fmap_forward_donor = by_bold[id(donor)] if donor is not None else None
        runs += session_runs

    if opt.xrun_ref == "sbref" and not (runs and all(pr.use_sbref for pr in runs)):
        raise ValueError(
            "-xrun_ref sbref needs an SBRef for every run, used as the moco base "
            "(-moco_ref sbref, no -medic); pick mean, median, max or min instead."
        )
    families = detect_families([pr.bold for pr in runs], opt.family_overrides)
    label_of = {m: fam.label for fam in families for m in fam.members}
    for pr in runs:
        pr.family = label_of[(pr.bold.session, pr.bold.task, pr.bold.run)]

    family_plans: list[tuple[Family, Plan]] = []
    # Separate families meet only at the anat. Without one they would land in
    # unrelated EPI spaces, so they stay one pipeline, linked by cross-fmap alignment.
    if len(families) > 1 and opt.go_to_anat:
        rep = {
            fam.label: next(pr.bold.mag_path for pr in runs if pr.family == fam.label)
            for fam in families
        }
        # A borrowed anat link (-grand_reference / -ref_file) already puts every
        # family on the one external reference; there is no root of our own to use.
        mode = "anat" if opt.has_grand_ref else opt.family_ref
        root = link_families(families, rep, mode, opt.family_links, opt.xfam_min_overlap)
        # The root runs first: its children read its corrected anchor.
        order = [root, *(f for f in families if f is not root)] if root else families
        root_plan: Plan | None = None
        for fam in order:
            sub = family_subject(subject, fam)
            fopt = replace(_family_options(sub, opt), xfam_link=fam.link == "xfam")
            fplan = build_plan(sub, fopt)
            fplan.shared_anat = not opt.has_grand_ref
            if fam is root:
                root_plan = fplan
            elif fam.link == "xfam" and root is not None and root_plan is not None:
                fplan.xfam_root = (root, root_plan)
            family_plans.append((fam, fplan))

    return Plan(
        subject=subject.subject,
        options=opt,
        runs=runs,
        ref_session=ref_session,
        multi_session=multi_session,
        families=families,
        family_plans=family_plans,
    )


def family_subject(subject: Subject, fam: Family) -> Subject:
    """``subject`` cut down to one family's runs and the fieldmaps that serve them.

    A fieldmap is kept when it claims any of the family's runs, so one serving two
    families is estimated in both (same inputs, same field). Sessions the family
    never appears in are dropped, which also makes its reference session the first
    one it has.
    """
    members = set(fam.members)
    sessions: list[Session] = []
    for sess in subject.sessions:
        bold = [b for b in sess.bold_runs if (b.session, b.task, b.run) in members]
        if not bold:
            continue
        keys = {(b.task, b.run) for b in bold}
        fmaps = [fg for fg in sess.fmaps if keys & set(fg.intended_runs)]
        sessions.append(replace(sess, bold_runs=bold, fmaps=fmaps))
    return Subject(subject.subject, sessions)


def _family_options(sub: Subject, opt: Options) -> Options:
    """-ref_ses names a session for the whole subject; a family that was not
    acquired there takes its own first session instead of failing the plan."""
    try:
        _resolve_ref_session(sub, opt)
    except ValueError:
        return replace(opt, ref_ses=None)
    return opt
