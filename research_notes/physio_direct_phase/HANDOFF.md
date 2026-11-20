# Physio discovery handoff — 2026-11-18

## Start here

**Remain experimental.** We recovered real misses, but we also produced a false
cardiac acceptance with a new variant. The main unresolved task is discovering
and selecting the correct clock from noisy magnitude data without a recording
or a template. Improving a clock that was already good is not the stopping point.

Read this file, [README.md](README.md), and the result JSONs before restarting
experiments. The last new direction is phase-aware, delay-aware blind separation,
possibly complex/convolutive ICA. It has **not** been implemented or tested here.

The strongest remaining targets are **ds002547 sub-04 and sub-06**. Their recorded
phases reveal substantial vascular signal and pass the confirmation diagnostics;
blind discovery still fails. The most important adverse control is **Rockland
A00027167 FLU1 CAP**, where joint fundamental/harmonic fitting falsely accepts a
clock near 40/min instead of the recorded 87/min.

User requirements and steering:

- Data-driven, **no template**. No anatomical vessel atlas or external pulse-shape
  template. Waveforms, weights and delays may be learned from the run.
- TASKFORCE recordings are local and provide evaluation ground truth. Never feed
  them into estimation, seed generation, fitting, or candidate selection.
- The user can see the vasculature in recording-driven fits: investigate blind
  recovery rather than explaining away the hard cases as absent signal.
- Do not focus on NORDIC. The user considers that a separate issue; it may help.
- **Defer the regression suite until the end.** A broad CPU run was far too slow
  and was explicitly stopped. Do not restart it during the research loop.
- Preserve the unrelated autoproc commit on this branch; the user explicitly
  accepts it being here and merging the work together later.
- The user explicitly says the progress does not justify leaving experimental mode.

## Repository and saved state

Checkout: `/home/logan/Dropbox/Resources/code/fastfuncstuff`

Branch: `research/physio-direct-phase`.

Python used throughout:

```bash
PHYSIO_PY=/home/logan/miniconda3/envs/py314_ffs/bin/python
```

CPU experiments use `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2` and explicitly set
Torch to two CPU threads. No research GPU fits or GPU test suite were run.

Relevant commits before this handoff:

| Commit | Work |
|---|---|
| `73c5d4c9` | Continuous-phase research fitter, TASKFORCE pilot, initial regression tests |
| `d8415a41` | Correct independent crossed-phase 2*pi origins before smoothing |
| `f8083eed` | Pilot results, figure, harmonic diagnostics, interrupted-test status |
| `1c5104cf` | Audit five TASKFORCE misses; recover two through actual acceptance rules |
| `e22ef6c5` | **Other work:** autoproc DEVICE default fix; preserve it |
| `1c752e34` | All five TASKFORCE miss ablations, timing/impostor controls, baseline provenance |
| `e8867bdc` | Two genuine long-TR recoveries, joint-fit false acceptance, oracle audits, alias experiments |

The handoff commit also saves the final window-discovery scripts and results.
Production `fastfuncstuff/processing/physio.py` was not changed by this research.
All new methods are in research runners, with temporary hooks restored on exit.
No PR, push, merge, or deployment was performed.

Read the project working agreement. In particular, a production version needs
existing device parsing, memory planners, policy_linalg, progress reporting and
appropriate numerical precision. These small CPU prototypes are not a ready
GPU/CPU production implementation.

## Existing method and why it misses

Primary sources in this checkout:

- `docs/physio.md`
- `fastfuncstuff/processing/physio.py`
- `fastfuncstuff/cli/physio.py`
- `tests/test_physio.py`
- Wiki: `../fmri_wiki/concepts/Physiological noise from the data.md`
- Wiki: `../fmri_wiki/concepts/Slice-time alignment of the heartbeat.md`
- Wiki: `../fmri_wiki/concepts/Continuous cardiac phase refinement.md`

The baseline builds excitation-rate magnitude and phase traces. Magnitude supplies
cardiac candidates; MR phase is useful for respiration. Magnitude-only datasets
remain important. A voxel series itself is sampled once per TR; the collection of
excitations provides the higher-rate observations.

Cardiac candidates come from the mean and spatial ICA within each excitation.
Eight passes fit voxel sine/cosine coefficients, select the best-fitting vessel
voxels, rebuild a trace, and re-extract its phase. Weights transfer across alternate
20 s blocks. The phase is crossed between odd/even excitation sets afterward.

An alias is chosen by doubled-angle alignment of vessel coefficients under actual
slice times. A candidate must beat slice-time derangements and show second-harmonic
alignment above 21 non-harmonic phase multiples. Up to four distinct-rate answers
receive shuffle tests, with an additional multiple-answer shuffle floor.

Important limits in that implementation:

1. `cycle_phase` uses the **median** tracked rate to set a broad Hilbert band. It
   does not directly constrain phase to follow the rate trajectory.
2. Noisy reconstructed traces can lead to poor phase even at the correct rate.
3. Frequency exclusions can remove the true heartbeat before it is considered.
4. Strong fit/prediction alone does not establish cardiac identity.
5. Crossing is done after all-excitation refinement; it is not complete independent
   training/test separation from initialisation onward.
6. `_alias_offsets` uses fixed integer steps `-3..3` and rounded-rate dictionary
   keys. This is incomplete at long TR and can collapse distinct mirrored paths.
7. A harmonic used in fitting cannot subsequently be treated as independent
   confirmation on the same fitting observations.

Baseline counts in the docs are rate-based, not a guarantee of accurate beat phase.
The 66-run evaluation informed the harmonic rule and is no longer a pristine
held-out set. Do not equate a close median heart rate with a recovered clock.

## What was learned

### A. Direct phase refinement genuinely helps, but does not identify physiology

`direct_phase.py` fits one smooth phase at actual acquisition times while solving
each voxel's free sine/cosine coefficients by variable projection. The initial
candidate supplies the alias and basin. Natural cubic splines have 2/4/8 s knots.
There is a smoothing-only control. No pulse recording is passed to the fitter.

The initial pilot used ten valid TASKFORCE starts and one deliberately wrong start.
The image-prediction criterion selected the 2 s direct fit in all eleven runs.
All ten valid starts improved in pulse phase locking: median 0.9672 -> 0.9734,
median paired gain 0.0067. Two weaker starts improved 0.9223 -> 0.9731 and
0.9145 -> 0.9742. Smoothing alone was slightly better in three easy cases.

The wrong start remained unrelated to the pulse: 0.0129 -> 0.0060, while its image
prediction score improved 0.3350 -> 0.4488. This is a useful counterexample against
selecting the heartbeat by reconstruction quality alone.

Scope: the pilot compares the **crossed phase used by the detector**, not the emitted
nuisance columns. One run used the full ICA search; the other pilot baselines used
the current mean-start path. Initialisation and voxel selection saw the whole run.
The spatial prediction check is conditional refinement validation, not independent
end-to-end validation. Even/odd x voxels can share noise.

The temporal coefficient-transfer scores condition on whole-run preprocessing.
Do not present them as fully fold-local LORO/CV inference or calibrated significance.

### B. All five prior TASKFORCE misses were recovered in targeted ablations

The audit is in `miss_audit.json`, sourced from the previous default-library results.
Four misses already had good candidates (locking roughly 0.91–0.97) but failed the
harmonic check. The fifth lacked a useful candidate.

| Previously missed run | Experimental change | New decision | New pulse locking |
|---|---|---|---:|
| s01 rest/1 | Direct refinement of every crossed candidate before judging | Found | 0.9731 |
| s01 mvpsA/7 | Same | Found | 0.9777 |
| s09 mdtb/11 | Same | Found | 0.9127 |
| s09 mdtb/5 | Same | Found | 0.9423 |
| s02 mvpsA/4 | Admit respiratory-sideband frequencies; original phase fitter | Found | 0.9682 |

For s02 mvpsA/4, recorded median HR is 96.77/min and the forbidden respiratory
sideband is **97.07 +/- 1.8/min**. The exclusion hid the actual heartbeat. Removing
it lets the existing search find 97.15/min with good phase and acceptance evidence.

These are **not** a unified-configuration 19/19 evaluation. Four retain the old
exclusions with new phase fitting; one removes the exclusions with the old fitter.
The remaining fourteen baseline positives were not all rerun with one combined method.

### C. Two actual long-TR misses were recovered

The baseline table is `baseline_long_tr.json`, taken from the default library,
not from the older constant-rate grid experiment.

| ds002547 run, TR 2 s | Baseline | New configuration | New result |
|---|---|---|---|
| sub-08 | Not found; already had a good candidate | Direct phase fit, exclusions retained | Found, locking 0.9384; 78.12/min vs 78.52 recorded |
| sub-09 | Not found; wrong candidate | Direct fit, respiratory exclusions removed | Found, locking 0.8610; 55.22/min vs 55.42 recorded |

**Do not count sub-02 or sub-07 as rescued misses.** They were already found by the
default library, with locking 0.8425 and 0.9597. Their new values, 0.8894 and 0.9684,
are positive controls. Their earlier grid experiment had failed; I initially
confused that with the default-library baseline and explicitly corrected the claim.

### D. Joint harmonic fitting has a serious counterexample

The `joint` phase mode fits the fundamental and second harmonic together. Each voxel
has free coefficients for both: no fixed waveform is supplied. This improved one
hard Rockland case but also created a false acceptance in another.

| Rockland CAP case, TR 2.5 s | Observation |
|---|---|
| A00018030 FLU1 | Old v1 found a wrong rate; current baseline rejects. Direct/no-respiratory-exclusion finds the right candidate (84.82 vs 85.23/min, locking 0.8541), but fails final shuffle floor: alignment 0.3597 vs 0.3704. |
| A00018030 FLU1, joint mode | Locking improves to 0.8964 and the existing rule accepts. |
| A00027167 FLU1, joint mode | **False acceptance:** about 40.29/min vs 87.21 recorded, locking 0.0038. |
| A00027167 FLU1, direct mode | Rejects the wrong clock; harmonic 0.0604 < controls 0.0980. |
| A00027167 FLU1, joint + complete aliases | Still falsely accepts the wrong clock. Extra aliases improve the best alternative's locking only to about 0.411. |

The false joint candidate spends about 16% of sampled instantaneous rates outside
the nominal cardiac band. The spline phase currently has no derivative bounds.
That is a model deficiency worth investigating, not a justification to invent a
post-hoc percentage threshold that rejects just this example.

Full reruns with deliberately deranged slice times reject s01 rest/1 under both
direct and joint fitting. This is a useful falsification control, but it does not
rescue the joint variant from the real-data counterexample or calibrate its FP rate.

**Do not promote joint fitting plus the current post-fit gate as a safe detector.**
It fits the second harmonic and then tests that harmonic partly on its fitting data.
Training only even-x voxels does not make the whole pipeline independent because
initialisation and earlier selection still use all voxels.

### E. Remaining hard cases contain strong recoverable signal

ds002547 **sub-04 and sub-06** remain genuine discovery failures. Their recorded
phases pass diagnostics even after current high-pass and respiratory preprocessing:

| Oracle diagnostic | sub-04 | sub-06 |
|---|---:|---:|
| Fundamental slice alignment | 0.3602 | 0.4043 |
| Max of 30 fixed-alias time shuffles | 0.2291 | 0.2451 |
| Second-harmonic alignment | 0.3010 | 0.4374 |
| Non-harmonic control maximum | 0.1208 | 0.1062 |
| Voxels with recorded-phase R2 > 0.1 | 7.95% | 4.33% |

`oracle_audit.py` also compares no respiratory projection, drift only, and mean only.
The oracle signal was already present under current preprocessing. It is not
reasonable to classify these two as absent physiology on the evidence collected.

What did not solve them:

- Removing respiratory exclusions and doing direct refinement.
- Extra seeds derived by interpreting ICA components as second harmonics.
- Complete alias enumeration.
- Raising ICA components from 20 to 80 for sub-04.

Best pulse locking among those candidates remains poor: direct/no-exclusion roughly
0.064 and 0.008; harmonic-derived seeds roughly 0.163 and 0.047; sub-04 rank-80/full
aliases roughly 0.190. Do not keep polishing these candidates and call it recovery.

sub-03 is another baseline miss, close to k/TR. It was **not** addressed in the
new discovery experiments. Do not imply that every ds002547 miss was investigated.

### F. Alias coverage has two mathematical defects, but fixing it is insufficient

`candidate_aliases.py` implements an experimental complete enumeration:

    phi' = sign * phi + 2*pi*k*t/TR

Choose integer bounds from the physiological band, not fixed +/-3. For TR 2 s,
0.8 Hz has a valid mirrored 1.2 Hz clock at `-0.8 + 4/2`; the old range omits it.

Preserve `(sign, k)` identities. A rounded mean-frequency key can overwrite two
paths with the same mean rate but opposite rate fluctuations. Example: f=0.75 Hz,
TR 2 s, `(1,0)` and `(-1,3)` have the same mean while HRV trajectories can differ.

Two regression tests were added but **not run yet**, following the user's deferral.
The new option is `--full-aliases`; production code remains unchanged. The shuffle
null must use the same full alias set as the answer—do not widen only the answer.

This did not recover sub-04/sub-06, and it did not prevent the joint-fit false find.
Do not claim the fixed range explains all long-TR failures.

### G. Latest discovery experiment: short-window complex coefficient evidence

Files: `window_seeds.py` and `profile_discovery.py`. These preserve temporal phase
information from real magnitude series; they are **not complex ICA**.

For each 40 s window (20 s step), scan 0.6–2.0 Hz at 0.01 Hz spacing. Use two
non-overlapping temporal halves and local Legendre intercept/linear nuisance.
At each frequency, fit complex coefficients `z = beta_cos - i*beta_sin` separately
in each half. Select the top 1% (minimum 10) by the first half, then pool the
**non-conjugated** product `z_first * z_second` after actual slice-time rotation.

Why non-conjugated: ordinary conjugate coherence cancels the slice-time phase
rotation and is alias-blind. The product retains the doubled phase and removes
voxel sign. Normalisation uses voxel variance and the design's coefficient-noise
scale. This is proposal evidence, not a calibrated null under coloured/spatial noise.

Fundamental and second-harmonic evidence are summed for proposal ranking. Viterbi
paths use three preselected transition penalties (0, 1, 4), with diverse paths
suppressed within the natural 1/window frequency resolution. Phase is initialised
by integrating the path and correcting it using half the unwrapped phase of the
fundamental coefficient product. The second harmonic contributes to ranking but
does not yet supply a separate initial-phase estimate.

All clocks and optional refinements exist **before the recording is opened**.
The image-evidence ranking is independent of pulse agreement.

Final results, after optional fundamental-only phase refinement:

| Run | Best initial locking among proposals | Best refined locking | Image-ranked winner after refinement |
|---|---:|---:|---:|
| sub-04 | 0.1139 | 0.4823 (`window:p1:0`) | 0.2332 (`window:p0:0`) |
| sub-06 | 0.2069 | 0.6713 (`window:p4:1`) | 0.0172 (`window:p0:0`) |

The best sub-06 candidate has median 30 s window locking 0.8235 but whole-run
locking 0.6713. Its mean estimated rate is 69.85/min versus recorded median 73.30;
inspect clock drift/cycle slips and source switching before drawing conclusions.

These are **oracle best-of-proposal diagnostics, not successful selection**.
The image-ranked winners are wrong. No heartbeat acceptance rule was run on these
window proposals. The new scripts and their numerical/statistical assumptions
have not received unit tests yet. They are an unfinished discovery prototype.

## The user's complex ICA / weights-and-delays question

The user means temporal phase in the magnitude time series, **not scanner MR phase**.

What is already present: given a candidate phase, a voxel's sine/cosine pair is a
complex amplitude. It can absorb a sign and phase lag. This only answers
"which voxels support this supplied clock?" It does not solve the blind clock search.

A useful generalisation is shifted-source separation:

    y_v[n] = sum_k a_vk * s_k(n*TR + slice_time[v] - tau_vk) + nuisance + noise

The sources, spatial gains and delays are learned from the run. In a narrow band,
a complex coefficient represents gain and phase rotation. A genuine delay has
phase proportional to frequency, so sharing delays across frequency windows and
harmonics gives more structure than independently fitting arbitrary phases.

Frequency-domain/convolutive ICA is a reasonable candidate for learning such
mixtures. A parsimonious shifted-source factor model or complex PCA/SVD plus a
joint clock/delay fit might be sufficient and simpler to test. Our existing
`decomposition/ica.py` has FastICA and InfoMax implementations; no explicit
complex/convolutive support was identified. Do not assume complex input works:
there are real-valued assumptions, transposes and float64 SVD casts to audit.

Important limits:

- Complex ICA does not automatically label a component cardiac.
- Independent complex weights in every frequency band are not the same as one
  shared time delay. They may absorb arbitrary alias rotations.
- Harmonics of one clock are dependent; treating them as independent ICA sources
  may split the very structure we want to use. A linked/independent-subspace model
  may be a better fit.
- Volume-rate Hilbert phases alone do not resolve cardiac aliasing at long TR.
  Use the actual excitation times in the observation model or spectral rotations.
- Broad unconstrained convolutive models can explain more artefacts as well as
  more physiology. Keep the adverse controls and withheld-data checks.
- Requiring bounded/consistent delays or a shared waveform learned from the run
  is a structural modelling assumption, not an external template. Its validity
  still needs testing across arterial/venous/CSF pulsatility and acquisitions.

Literature pointers retrieved during the session (methods not implemented here):

- [Anemüller, Duann, Sejnowski & Makeig, 2004, *Unraveling Spatio-temporal Dynamics in fMRI Recordings Using Complex ICA*](https://papers.cnl.salk.edu/PDFs/Unraveling%20Spatio-Temporal%20Dynamics%20in%20fMRI%20Recordings%20Using%20Complex%20ICA%202004-3776.pdf): frequency-domain spatial complex ICA for convolutive fMRI mixtures.
- [Anemüller, Sejnowski & Makeig, *Complex Independent Component Analysis of Frequency-Domain Electroencephalographic Data*](https://arxiv.org/abs/q-bio/0310011): complex frequency-domain mixing and source separation; not cardiac-fMRI validation.
- [Belouchrani et al., 1997, *A Blind Source Separation Technique Using Second-Order Statistics*](https://doi.org/10.1109/78.554307): SOBI exploits lagged covariance structure. It starts from an instantaneous mixture model; SOBI alone is not a complete solution for arbitrary voxel delays.

The PMC full-text endpoint returned a browser challenge. The retrieved abstracts
and primary-source search text support these pointers; the papers were not fully
ingested and no external implementation was read or ported. Do not treat this as
a completed literature review or an implementation recommendation already validated.

## Suggested continuation

1. **First inspect the saved window profiles and clock errors.** The best proposal
   improved but image-based selection did not. Determine whether the true rhythm is
   a visible ridge, whether phase unwrapping loses cycles, and whether source mixtures
   contaminate the pooled statistic. Use recordings only as an evaluation overlay.
2. Test a genuinely phase-aware spatial factorisation on these same two cases.
   Compare narrow-band complex PCA/SVD, complex ICA, and a shared-delay/source model.
   Preserve acquisition times. Do not commit to a large ICA rewrite before a small
   experiment demonstrates that it separates the vascular source better.
3. A cheap untried follow-up is initial phase from the second-harmonic product:
   quarter its phase, with appropriate unwrap/branch handling. Cached profiles
   allow this without rereading images. It is **not implemented or tested** yet.
4. For confidence, fit from training groups **from initialisation onward**, not
   only in the last refinement. Confirm on excluded groups/voxels. Consider
   incremental held-out harmonic prediction and same-voxel harmonic coupling;
   neither was implemented here. Current post-fit angle coherence is insufficient.
5. Investigate a bounded positive-frequency clock model. Current spline phase
   can leave the cardiac band or fit erratic instantaneous rates. Enforce the model
   structurally rather than inventing a threshold around the observed false case.
6. Once a candidate generator improves, feed **all** relevant candidates/aliases
   through confirmation. The current top-four/distinct-mean-rate filtering can
   discard different phase trajectories with almost the same rate.
7. Rerun one **fixed configuration** across the prior positives, genuine misses,
   false-find controls, and a fresh cohort. Report coverage and beat-phase accuracy,
   not just median-rate accuracy. Recalibrate the null after any optimised selection.

Do not silently drop all exclusions or weaken acceptance to claim recovery.
Earlier long-TR work already showed that removing exclusions can create false finds.
The actual heartbeat can lie inside an exclusion, so the eventual solution should
compare cardiac/respiratory/scanner explanations and quantify ambiguity.

## Files, datasets and exact commands

Research code is under `scripts/physio_phase_review/`:

| File | Role |
|---|---|
| `direct_phase.py` | Voxel selection, variable-projection phase fit, coefficient-transfer score |
| `run_taskforce.py` | Original pilot, reference conversion, shared metrics |
| `summarize.py` | Pilot summary JSON and reviewed comparison PNG |
| `diagnose_harmonic.py` | Conditional harmonic diagnostics on cached prediction voxels |
| `rescue_misses.py` | Full-library experiments; current/direct/smooth/joint modes; optional discovery ablations |
| `candidate_aliases.py` | Complete sign/integer-step hypotheses, preserving equal-rate trajectories |
| `oracle_audit.py` | Evaluation-only recorded-phase recoverability under preprocessing variants |
| `window_seeds.py` | Split-time spectral evidence and frequency-path phase seeds |
| `profile_discovery.py` | Hard-case window discovery, optional refinement, post-fit recording evaluation |

`rescue_misses.py` temporarily hooks module globals. Run experiments in **separate
processes**, not concurrent threads sharing one imported physio module. Hooks restore
the original functions/constants on context exit.

Local dataset roots:

```text
/mnt/belegost/Data/nii_data/PROJECT_TASKFORCE/subjects/sub-pilot01
/mnt/belegost/Projects/TASKFORCE/derivatives/sub-pilot01/ses-XX/all_physio
/mnt/belegost/Data/nii_data/openneuro_physio/ds002547
```

TASKFORCE reviewed peaks are `<task>_runNN_card_peaks_00.1D`, converted using each
run's `info.json` (`freq`, `start_time`). Do not assume one start offset for all runs.

Prior curated scratch directory, still present at handoff:

```text
/tmp/claude-1000/-home-logan-Dropbox-Resources-code-fastfuncstuff/97a614c4-0eaa-4d1d-b9a1-97d131f5410a/scratchpad
```

Important files there: `le_dev3.jsonl` (default development results),
`ho_lib3.jsonl` (current held-out results), `ho_lib.jsonl` (older false-find variant),
`scan*.jsonl` (different grid experiments), `list_on.txt`, `list_scan_dev*.txt`,
`manifest_scan.txt`, `manifest_ho_ok.txt`, `peaks/`, `prep_peaks.py`.
Do not confuse any of these evaluation versions.

Main current cache: `/tmp/ffs_physio_direct_phase/`.

- Original small selected-voxel caches: `sXX_task_NN.npz` (about 9–10 MB each).
- Per-run phases: `*.phases.npz`.
- Final window profiles and seeds: `discovery_ds002547_sub{04,06}_window40.npz`
  (about 3 MB each). These include `times`, `centres`, `frequencies`, `profile`,
  `moment`, and `seed_i` / `refined_i` arrays corresponding to JSON seed order.
- Original test log: `test-fast.log`.

Downloaded public Rockland controls, only about 26–27 MB per image:

```text
/tmp/ffs_physio_direct_phase/rockland_control/run.list
/tmp/ffs_physio_direct_phase/rockland_control/ho.rockland.sub-A00027167.ses-FLU1.CAP/run.list
```

Public source bucket: `https://s3.amazonaws.com/fcp-indi`, keys under
`data/Projects/RocklandSample/RawDataBIDSLatest/sub-A000.../ses-FLU1/func/`.
The temporary fetch helper is `/tmp/ffs_fetch_physio_control.py` and uses the
previously curated manifest and peak converter. It does not feed logs into fitting.
Both public recordings have sampling frequency 62.5 Hz, converted start 0, and
regularity quality 1.000 under that converter. They are not manually reviewed like
TASKFORCE. Preserve this reference-quality distinction.

Example commands, from the checkout root (no regression suite):

```bash
PHYSIO_PY=/home/logan/miniconda3/envs/py314_ffs/bin/python
PHYSIO_OLD=/tmp/claude-1000/-home-logan-Dropbox-Resources-code-fastfuncstuff/97a614c4-0eaa-4d1d-b9a1-97d131f5410a/scratchpad

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PHYSIO_PY" -m scripts.physio_phase_review.rescue_misses --run 1 rest 1 --phase-mode direct --output /tmp/ffs_physio_direct_phase/repeat_s01_rest01_direct.json

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PHYSIO_PY" -m scripts.physio_phase_review.rescue_misses --list "$PHYSIO_OLD/list_on.txt" --label on.ds002547.sub-08 --phase-mode direct --output /tmp/ffs_physio_direct_phase/repeat_sub08.json

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PHYSIO_PY" -m scripts.physio_phase_review.oracle_audit --list "$PHYSIO_OLD/list_on.txt" --label on.ds002547.sub-04 --output /tmp/ffs_physio_direct_phase/repeat_oracle_sub04.json

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PHYSIO_PY" -m scripts.physio_phase_review.profile_discovery --list "$PHYSIO_OLD/list_on.txt" --label on.ds002547.sub-06 --fit-harmonics 1 --output /tmp/ffs_physio_direct_phase/repeat_discovery_sub06.json
```

Curated manifest rows are:

```text
LABEL MAGNITUDE PHASE_OR_DASH SIDECAR PEAK_SAMPLE_INDICES START_SECONDS SAMPLE_FREQUENCY
```

No raw scans or recordings were added to git. Results are in `results.json`,
`harmonic_diagnostic.json`, `miss_audit.json`, `baseline_long_tr.json`, `rescues/`,
and `discovery/`. These small summaries are versioned; raw/cache locations are local.
Dataset/cache paths may need reconstruction on another machine.

## Numerical and validation cautions

- Fix independent crossed-phase 2*pi origins before smoothing: demodulate, lift
  phases around a common circular trajectory, then spline-project. The first
  smoothing control invented half-cycle shifts before this was corrected.
- Valid-start reconstruction matrices usually had condition numbers around 2–3.
  Near-singularity was a hypothesis, not the demonstrated cause of those failures.
- The direct fitter uses unconstrained spline phase; instantaneous frequency can
  leave the band, especially on wrong candidates. Report that diagnostic.
- Harmonic locking to the recording is not the detector's harmonic alignment score.
- A partial/shuffled score is not a calibrated p-value merely because it beats all
  21 controls. Their exchangeability is not established.
- More candidate starts require selection-aware control. Do not widen positive
  search while leaving the null's alias/candidate search narrower.
- Preserve degrees of freedom and task/physio sharing if eventually integrating
  nuisance regressors. This session did not assess task GLM preservation or emitted
  nuisance-column quality after changing the detector phase.
- Some JSON experiment records use NaN for untested candidate diagnostics (legacy
  Python JSON behaviour). The miss audit converts those to null. Do not read NaN
  as a failed test or as zero evidence.

Earlier focused physio checks passed, and the original four research regression
tests passed after the phase-origin fix. The later joint-harmonic, full-alias and
window additions **have not had their regression tests run**, per the user's
instruction to save testing for the end. Two alias regression cases are written.
Ruff checks/formatting have been used during editing; do not infer full type/test
coverage of every final prototype from an earlier successful check.

The broad CPU fast suite was interrupted at the user's request after 34 minutes.
Its interrupted summary: 8793 passed, 117 skipped, 4 xfailed, 5 reported failures:

```text
tests/test_laminar_cli.py::test_run_jobs_returns_each_roi_its_own_inversions_in_order[2]
tests/test_laminar_cli.py::test_run_jobs_raises_a_worker_failure
tests/test_laminar_cli.py::test_run_jobs_survives_the_default_file_limit
tests/test_simulation_explore.py::test_worker_pool_scores_exactly_like_the_serial_loop
tests/viewer/test_player.py::test_a_canvas_that_never_draws_does_not_stall_playback
```

They are untriaged; interruption may affect worker-related failures. Do not label
them confirmed pre-existing bugs or claim the tier passed. The master and both
workers were stopped and their exit confirmed. No broad suite was restarted.

All agent-started real-data experiments are complete at handoff; no fit needs to
be left running to understand the saved results. Leave other users' processes alone.
