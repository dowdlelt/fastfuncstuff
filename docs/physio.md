# `ffs_physio`: physiological noise from the data

> **Experimental.** Off by default (`ffs_autoproc -physio` opts in). Cardiac detection was
> checked against pulse recordings on 190 runs from seven datasets, TR 0.23–4 s. It found the
> heartbeat in 173 and never reported a wrong heart rate. At TR ≥ 2 s outside the prefrontal
> slab it found 42 of 46 runs; the previous detector found 9 of the 45 it scored
> (*Cardiac detection, against recordings*). Respiration and breath depth are validated on
> one dataset, and respiration from magnitude alone at long TR is unreliable (*Limits*).
> Wiki: *Constant-modulus cardiac start*, *Slice-time alignment of the heartbeat*.

Cardiac and respiratory noise regressors for 2-D (multiband) EPI, and in beta for 3D EPI
with phase (*3D EPI (beta)*), estimated from the images themselves. No pulse oximeter or respiratory belt is needed. The output plugs
into the GLM the way recorded-physio regressors do (RETROICOR, RVT, and optionally
PhysIO's full set), and `ffs_autoproc -physio` runs it for every run.

## How it works

A 2-D EPI volume is not one sample of the heartbeat. Every excitation is. With 17
excitations per 1 s TR, reading them in acquisition order gives a trace at 17 Hz, fast
enough for the heartbeat that the 1 Hz volume rate aliases (figure 1C).

1. **Excitation-rate traces.** For each excitation, the mean over brain voxels of the
   fractional magnitude change (each voxel's mean and drift removed) and of the phase
   change (each voxel against its own 60 s running-mean phasor, so slow drift and sudden
   global phase steps do not drop voxels; no spatial unwrap). The magnitude
   trace carries cardiac pulsation, the phase trace carries respiration (breathing
   changes the magnetic field in the head).
2. **Rates and cycle phases.** Heart rate is tracked in sliding 20 s windows, never
   locking onto a harmonic of the TR. Breathing rate comes from breath-to-breath peaks.
   Cycle phases come from the analytic signal. All spectral steps run on the trace
   resampled to an even grid, since excitations are not evenly spaced in time.
3. **Cardiac: a start that needs no frequency.** At the volume rate the heartbeat is
   aliased, and heart-rate variability smears it, often onto 0 or the Nyquist rate where a
   spectral peak cannot be told from drift. But in every vessel voxel it is the same
   rotating phasor e^{iφ(t)} seen with that voxel's own gain and delay, so its cos/sin pair
   spans a 2-D temporal subspace of the whole-brain data **whose radius is constant**. The
   search finds that subspace directly: whitened top-20 temporal principal components of the
   magnitude (drift removed), and a 2-column rotation of them that makes the radius as flat
   as possible (fourth moment over squared second moment, on the orthonormal frames; every
   pair of components plus 64 random starts, all on the GPU at once). No band, rate or
   waveform enters, so a heartbeat aliased anywhere can be found. The best three rotations
   become candidate cardiac phases: each volume-to-volume step is lifted within π of the
   minute's mean step (and that within π of the run's), so the clock follows heart-rate drift
   without slipping a cycle.
3b. **Which alias, and is it the heartbeat? Judged by slice timing.** A volume-rate phase
   fixes the heart rate only up to multiples of 1/TR. A heartbeat is physical, so every
   vessel voxel samples it at its own slice's time: under the true cardiac phase, at each
   excitation's times, the best voxels' fitted delays **line up across excitations**, at the
   fundamental and at the second harmonic. Each candidate takes the alias (of all those in
   36–120/min) whose φ and 2φ line up best together. Almost everything that impersonates a
   heartbeat (drift, task residue, NORDIC's patch structure) is the same in every slice of a
   volume and does not line up. The best candidate is **found** only if:
   - its alignment beats every one of 30 derangements of the excitation times per candidate
     tried (Bonferroni; all drawn for the kept candidate), each re-choosing among the same
     aliases, and
   - its **second harmonic** lines up better than the same measure at 21 non-harmonic
     multiples of its phase (1.2–1.8, 2.2–2.8, 3.2–3.8 ×). Slow physical signals aliased
     into the band also follow slice timing; a pulse's waveform has a harmonic and they do
     not.

   The phase is used as found: re-tracking it from the best voxels (the previous refinement)
   dragged correct starts onto a wrong rate. When nothing is found, the previous path runs
   (cos/sin fits to a start from the mean trace or per-excitation ICA, the trace rebuilt from
   the best 1 % of voxels, eight passes, the same test); on the validation cohorts it never
   found a run the new start missed. With one excitation time (3-D EPI) the test is
   **untestable**. Not found is reported, and the cardiac columns are left out of the
   nuisance (`-card_unfound keep` keeps them). `PREFIX.cardiac_weight` maps where it was
   found. No tuned thresholds: the cardiac band (36–120/min) is the only fixed number.
4. **Breath depth (RVT) from the field's spatial gradients.** A smooth field is fitted
   to each excitation's phase-change map. Breathing moves along a direction in the
   left–right, front–back and up–down gradients (figure 3D), and the first principal
   component of those gradients gives breath depth. The mean phase gives breath *timing*
   but not depth.
5. **Regressors.** RETROICOR (cardiac and respiratory, 2nd order) and RVT at 0–4 s lags,
   evaluated at every slice's own acquisition time (`PREFIX.slibase.1D`, AFNI's
   slice-major layout, as `physio_calc.py` writes), and once at `-tzero` for a GLM on
   slice-timed data (`PREFIX.nuisance.1D`).

![Traces from the data against the recordings](physio/fig1_traces.png)

*Figure 1. One rest run. (A) The phase trace follows the respiratory belt, about 1.5 s
behind it. (B) The magnitude trace folded on the pulse oximeter's beats shows a clear
cardiac waveform; folded on another run's beats it nearly vanishes. (C) Only the excitation-rate
trace resolves the heartbeat and its second harmonic.*

## Using it

```sh
ffs_physio -input run_mag.nii.gz -phase run_phase.nii.gz -prefix physio/run01 \
    -tzero 0.47 -qc qc/
```

- Give it the **raw** magnitude (and phase, strongly recommended), before motion
  correction or slice timing. Slice timing and TR come from the BIDS sidecar.
- `-tzero T` writes `PREFIX.nuisance.1D`: the regressors at `f·TR + T`, the instant every
  voxel stands for after slice-timing correction to `T`. Use it as a per-run nuisance in
  the GLM on the preprocessed data.
- `-nuisance_set tapas` writes PhysIO's default set instead (cardiac 3rd, respiratory 4th,
  cardiac × respiratory 1st order, HRV × CRF, RVT × RRF).
- `-clean OUT` regresses each voxel's own-slice regressors out of the raw series
  (afni_proc's `ricor` order). See *Where in the pipeline* before using it.
- **Multi-echo:** give every echo, shortest TE first:
  `-input e1.nii.gz e2.nii.gz e3.nii.gz -phase p1.nii.gz p2.nii.gz p3.nii.gz`. The cardiac
  detector draws its vessel voxels from all echoes; respiration reads the middle echo's
  phase (*Multi-echo*, below). `-clean` writes each echo as `OUT.echo-N`.
- `-qc DIR` writes three figures and a metrics record: the tracked rates on each trace's
  spectrogram, maps of where cardiac, respiration and RVT explain variance, and maximum
  intensity projections of the cardiac weight map. A found heartbeat draws the arterial
  tree; speckle, slice stripes or a bright edge mean it was not found.

In `ffs_autoproc`, `-physio` runs it for every run and adds the nuisance to the GLM
(`-glm_ortvec physio`, in the default set). `-physio_mode clean` switches to the `ricor`
order.

Requirements: 2-D slice-by-slice acquisition (single- or multi-echo), or 3D EPI with phase
(beta, see *3D EPI (beta)*). In `ffs_autoproc`, multi-echo and 3D runs pass every echo, with
`-physio_mode nuisance` only. Without phase, respiration is read from magnitude, which was
unreliable on task runs and at long TR (*Limits*).

## Experimental brain waveforms and variable breath amplitude

These switches are independent and off by default. To export measurements with
the standard regressors, use just `-waveforms`. To try all three on raw 2D EPI
with a BIDS sidecar, set the reference time to the one used for resampling.

```bash
ffs_physio -input mag.nii.gz -phase phase.nii.gz -prefix run \
    -waveforms -resp_amplitude source -card_smooth -tzero 0.5
```

- `-resp_amplitude source` multiplies each respiratory sine and cosine by
  the smoothed Hilbert envelope of the selected breathing signal, normalized
  to a run mean of one. This includes displacement when phase is absent.
  `field` takes depth from the first principal component of the x/y/z field
  gradients (2D with phase). Both keep the original respiratory phase, RVT
  calculation and column count. A flat envelope leaves the design unweighted.
  These options apply to slice regressors, cleaning and volume nuisance terms.
  TAPAS interaction terms remain unweighted.
- `-card_smooth` demodulates confirmed phase around its mean frequency,
  low-passes the complex residual at 0.55 Hz in both directions and restores
  the carrier. It affects cardiac phase, rates and harmonics, including
  TAPAS interactions. TAPAS HRV retains its original peak-based calculation.
  It cannot rescue a rejected heartbeat. A sparse grid, short series or
  ambiguous phase correction can leave smoothing unapplied.
- `-waveforms` writes `PREFIX.waveforms.tsv` in actual excitation order.
  `time_s` is relative to the first volume start. Angles are in radians.
  `resp_source` is the input trace before respiratory filtering.
  `resp_amplitude` is relative depth. `resp_wave` and `resp_quadrature` are
  depth times cosine and sine of respiratory phase. Together they retain
  the brain signal's phase convention. `rvt` is the existing unshifted RVT.
  `card_phase_rad` and `card_wave` appear only for a confirmed heartbeat.
  The latter fits three harmonic pairs to the run's fractional magnitude
  (partition field for 3D). It estimates the repeating shape. It does not
  measure individual pulse amplitudes. Keep `.traces.tsv` for the underlying
  measured signal. No sensor delay, polarity change or belt calibration
  enters these files or the nuisance design.

See `measurements` in the JSON for the actual settings and detection status.
Use the existing alignment, split-half or partition diagnostics to assess
cardiac evidence. Envelope size is not a confidence score. Legacy fallback
cardiac columns remain in the fixed-width slibase even on rejection.
The default volume nuisance drops them. Treat all three options as research
features, especially outside 2D runs with phase. Better prediction of held-out
voxel fluctuations alone cannot demonstrate preservation of task signal.

In an autoproc command add
`-physio -physio_opts "-waveforms -resp_amplitude source -card_smooth"`.
The stage owns the input paths, output prefix, reference time and cleaning mode.
It checks the option string and requested waveform file on resume. Use a fresh
work directory for model comparisons so downstream results are recomputed too.

### Validate separately against a BIDS recording

From the repository root, with the same Python environment as FFS, run

```bash
python -m scripts.physio_phase_review.validate_waveforms run run_physio.tsv.gz
```

The evaluator reads completed outputs and a BIDS sidecar (or `--metadata FILE`).
It uses the benchmark reader's plausible intervals and unshifted PLV threshold
of 0.5. Unreadable references are unscored. For pulse channels, it additionally
estimates a polarity and finger delay (0–500 ms) from the first half, then
reports native and aligned correlation on the second half. A positive delay
compares MRI at t with the finger at t plus the delay. A boundary optimum is
flagged. Use this comparison only for a peripheral pulse. Explicit ECG/EKG
channels receive timing scores only. The offset includes differences of shape
and instrumentation. It is not a transit-time measurement and never changes
the verdict. Repeated runs from one subject can share an offset that does
not transfer to another dataset.

## Where in the pipeline

**Default: a GLM nuisance on the preprocessed data, evaluated at `tzero`.** This is
PhysIO's placement (Kasper et al. 2017): the regressors share one GLM with the task, so
the GLM counts their degrees of freedom and task-correlated physiology is not handed to
the noise. Breathing is often task-locked.

**Cardiac survives slice timing.** Slice-timing interpolation shifts an aliased heartbeat
by the wrong phase, but by a constant phase per slice, which each voxel's cos/sin pair
absorbs. Jones et al. (2008) found one regressor set per volume within 0.2 % of
slice-specific ones on real data. Figure 5 shows the same here: after slice timing, the
cardiac regressors at `tzero` reach almost as many voxels as slice-specific ones on the
raw slices.

![Where each regressor group is significant, by placement](physio/fig5_placement.png)

*Figure 5. Share of voxels where each regressor group explains variance beyond the others
(partial F, p < 0.001; bars are medians over runs, whiskers the middle half). Grey: each
slice's own-time regressors on raw slices. Blue: after slice timing, the regressors at
`tzero` (the default). Orange: after slice timing, each slice's regressors pushed through
the same interpolation, the exact but costlier version (Jones et al.'s motion-modified
RETROICOR). Interaction and HRV terms matter in 1–2.5 % of voxels.*

**`-physio_mode clean`** (afni_proc's `ricor` order) removes the fit from the raw slices
before slice timing, motion correction and the resample. In one study it lowered held-out
task R² where the nuisance did not, and its degrees of freedom go uncounted by the GLM. It
is kept for parity with AFNI pipelines.

## Validation

Pilot dataset: one participant, 91 runs over 10 sessions (rest, task, one breath-hold),
multiband 5, 85 slices, TR 1 s, 1.6 mm, magnitude and phase. Pulse oximeter and
respiratory belt recorded throughout, with reviewed beat and breath peaks. The recordings
are the reference; the data-derived regressors never see them.

![Tracked rates against reviewed peaks](physio/fig2_rates.png)

*Figure 2. Heart and breathing rate from the data against reviewed peaks. Across 91 runs
the median heart-rate error is 0.5 beats/min (98 % of 20 s windows within 3) and the median
breathing-rate error 0.6 breaths/min (95 % within 2). The breathing rate is checked on
the 85 runs whose belt recorded.*

![Breath depth from the field gradients](physio/fig3_depth.png)

*Figure 3. (A, B) RVT × RRF from the field gradients against the belt's, in a rest run near
the median and through deliberate breath-holds. (C) Correlation with the belt's RVT over 85
runs: the mean phase gives timing but little depth (median r 0.27). The phase-encode (y)
gradient alone does better (0.55). The first principal component of all three gradients is
best (0.73; above 0.5 in 89 % of runs). (D) Breathing loads on the up–down and front–back
gradients and little on left–right: the field from the chest falls off toward the head
along every axis, not only the phase-encode one.*

![Where cardiac and respiration explain variance](physio/fig4_maps.png)

*Figure 4. Unique variance explained after slice timing, regressors from the recordings
(top) and from the data (bottom). Cardiac sits on the brainstem and basilar artery, the
ventricles and the midline; respiration is broad and strongest at the
brain's edges. The two rows agree because the data-derived traces capture the same
physiology.*

Against the recordings' own regressors (AFNI `physio_calc.py` and TAPAS PhysIO on the same
logs), the data-derived set explains 85–100 % of the variance the recorded set does on raw
slices, with voxel maps correlated at 0.94–0.98.

### Cardiac detection, against recordings

Detection decides whether the cardiac regressors are used at all, so it is tested
separately on data it never saw during development. Each run is scored after the decision:
**right** = found, and the phase locks to the recorded pulse (phase-locking value > 0.5);
**wrong** = found, but not locked (a wrong rate or a drifting clock); **not found**. The
recordings play no part in any choice the detector makes.

- **Development:** TASKFORCE (above) and three OpenNeuro datasets used while building it.
- **Held-out:** 66 runs from ds002603 (four sequences, TR 0.55–2 s), Rockland (TR 0.645,
  1.4, 2.5 s) and ds002547 (TR 2 s, sequential), scored once the method was fixed.
- **Fresh:** ds001168 (TR 3 s full brain; TR 4 s, 0.8 mm prefrontal slab), opened only after
  the held-out results, with one fix made from it (the clock slip below), then all
  cohorts rerun on the final code.

![Cardiac detection per dataset, now and before](physio/fig6_detection.png)

*Figure 6. (A) Per dataset, the share of runs where the heartbeat was found and right, found
and wrong, or not found, for this detector (upper bar) and the previous one on the runs it
scored (lower bar). (B) Phase locking of each find to the recorded pulse; black ticks are
medians.*

| Data | TR | Runs | Right | Wrong | Not found | Before (right / runs) |
|---|---|---|---|---|---|---|
| TASKFORCE (development) | 1 s | 91 | 90 | 0 | 1 | 14 / 19 |
| ds002547, ds004645, ds006947 (development) | 0.23–2 s | 14 | 12 | 0 | 2 | 5 / 14 |
| ds002603, 4 sequences (held-out) | 0.55–2 s | 32 | 27 | 0 | 5 | 13 / 32 |
| Rockland 645 / 1400 / CAP (held-out) | 0.65–2.5 s | 22 | 22 | 0 | 0 | 11 / 22 |
| ds002547 (held-out) | 2 s | 12 | 12 | 0 | 0 | 2 / 12 |
| ds001168 full brain (fresh) | 3 s | 9 | 9 | 0 | 0 | 1 / 8 |
| ds001168 prefrontal slab (fresh) | 4 s | 10 | 1 | 0 | 9 | 0 / 10 |
| **All** | | **190** | **173** | **0** | **17** | |

Median locking of the finds is 0.94–0.99 per dataset (ds006947's two runs, TR 0.56 s, lock
at 0.61 and 0.71). Of the 17 not found, 9 are the prefrontal slab, where the recording
itself shows almost no pulsation (the one found locks at 0.88). In 5 of the other 8 the best
candidate did lock to the pulse (0.87–0.95) but fell short of the derangement floor: the
test errs toward not found. Two of those are ds004645 (TR 0.23 s), where the
judge rejects even the recorded pulse at the sidecar's slice timing but ranks it 1st or 2nd of
all 120 orders with the excitation order reversed: the sidecar's slice order looks wrong
for that dataset, and the judge refuses a clock that does not fit it. The previous detector
never found a run this one missed.

**Choices checked against the data, not tuned on it.** The number of principal components
(20) sits mid-plateau: on 105 runs, anywhere from 16 to 40 put the heartbeat among the
candidates in 100–103 runs. Pooling candidates from several counts rescued one run (the
breath-hold) at the cost of a stricter floor everywhere, so it is not used. The one fix
made after opening the fresh data was a clock slip: a ds001168 run locked at 0.97 for
7.5 min, then a noisy stretch shifted the unwrap reference by a whole cycle (reading 1/TR
fast to the end); anchoring that reference to the run's mean step fixed it (a regression
test reproduces the slip).

### Multi-echo

Each echo is another reading of the same excitation, so nothing in the method changes;
the question is how to use the extra readings. Tested on ds006926 (3 T Prisma, 3 echoes
at TE 12–17 / 30–35 / 46–53 ms, 3.5 mm, MB4 TR 0.8 s and MB2 TR 1.8 s, magnitude and phase):
24 rest runs from 12 subjects across both scanners, against ECG R-peaks (gradient artifact
removed by averaged-artifact subtraction; the clock is scanner-synced) and the belt.

**Cardiac: the echoes are stacked, not combined.** Every echo's voxels are candidates for
the top 1 %, as if they were more voxels (tiled along the in-plane axis the halves test
does not split). A fixed combination assumes how pulsation scales with TE, and vessels
differ: inflow is strongest on the first echo, dephasing grows on the later ones. In
the runs checked the found weight splits about 45 / 30 / 25 % over echoes 1–3.

| Magnitude used | Right | Wrong | Not found | Median locking of finds |
|---|---|---|---|---|
| Echo 1 alone | 21 | 0 | 3 | 0.97 |
| Echo 2 alone | 22 | 0 | 2 | 0.97 |
| Echo 3 alone | 21 | 0 | 3 | 0.97 |
| Sum of echoes | 21 | 0 | 3 | 0.98 |
| **Stacked echoes (used)** | **23** | **0** | **1** | **0.97** |

The stack found every run any variant found; the one miss (none found it) had a candidate
locked at 0.87 below the floor. In round one, the T2*-weighted and signal-weighted
combinations behaved like the sum and lost the same run that every single echo found.
Heart-rate error of the finds is 0.3/min either way. Cost: ~7 s per run on the GPU
against ~2–3 s for one echo.

**Respiration: the middle echo's phase.** Fitting each voxel's phase change across echoes
to one field change (through the origin, inverse-variance weights) gave breathing timing
identical to the middle echo alone to three decimals, and lower breath depth (field RVT vs
the belt's) in 16 of 24 runs, by up to 0.15. Echo 1 alone was the worst single echo
(depth lower in 16/24, worst-window locking lower, p 0.03); echoes 2 and 3 tied. A free
TE-independent offset in the fit did no better. Plausibly the short echoes' errors are
phase that does not grow with TE, which a fit across TE amplifies; this was not tested.
On this dataset field RVT is weaker than on TASKFORCE for every variant (median r ≈ 0.3–0.4
raw, before RRF convolution).

Single echoes were already near the recordings here, so this shows robustness, not new
finds. Thin slabs, high resolution or weak pulsation, where extra readings should matter
most, are not in it.

**Cost.** The search and the derangement null run batched on the GPU: one candidate set's
slice alignments (all aliases, both harmonics, every derangement) in one solve per
excitation, 0.18 s where one-at-a-time took 1.5 s; the constant-modulus search 0.4 s
(was 3.6 s); both halves' covariances for the split-half check from one pass over the data.

## 3D EPI (beta)

> **Beta, no recordings yet.** Checked on 8 multi-echo 3D runs at 7 T against same-session
> 2D runs and internal consistency only. The heartbeat was found in 4 of the 5 runs at
> TR ≤ 1.72 s, each within a few per minute of the same-session 2D heart rate. Wiki: *Partition-encode field sampling in 3D EPI*.

### How it works in 3D

3D EPI has no slice timing, but it is filled shot by shot along the partition (kz) axis, so
each kz line is acquired at its own moment in the TR. A field change between shots puts a
phase 2π·TE·Δf(t) on that line. ffs_physio transforms the complex image along the partition
axis only and compares every line with the run's mean k-space. With two or more echoes the
line's field is the TE slope of its phase (the intercept, phase that does not grow with TE,
is dropped). Lines of one CAIPI cell (Rz rows, finished in S consecutive shots; Stirnberg &
Stöcker 2020) share a time, and the cells step across the volume, so the run becomes a field
trace at cells/TR: 5–24 Hz on the protocols tested, against one sample per TR.

The evidence that the partition axis carries timing at all is figure 7: at the breathing
rhythm, a field that is static within a volume would give one temporal phase on every kz
line. Instead the phase advances across kz by the amount the fill timing predicts
(3.91 rad measured, 3.71 predicted from the 2D breathing rate on this run), identically on
all three echoes, with amplitude growing in proportion to TE. A phase-coding artefact
would not scale with TE; a coil or reconstruction effect would not follow the breathing.

![The breathing rhythm advances across the partition lines](physio/fig7_3d_kz.png)

*Figure 7. E02Da run 1 (TR 3.5 s, 1.25 mm). Top left: spectrum over volumes, the line
marks breathing's alias. Top middle: its amplitude per kz line, growing with TE across echoes.
Top right: its angle per kz line, a steady advance across the volume, the same on every
echo (bottom right: echo differences near zero wherever the amplitude is not). Bottom
left: the same component in the complex plane, coloured by kz. `ffs_physio -kz_plot`
draws this figure for any run.*

Reading every cell at its own time stitches the run into one field trace (figure 8), at
cells/TR instead of 1/TR. Breathing is a clean waveform in all seven runs shown, at the
true rate rather than its alias, and agrees with the same-session 2D rate where there is one.

![Stitched per-cell field traces](physio/fig8_3d_traces.png)

*Figure 8. Field change at each cell's acquisition time, 40 s of each run (dots = cells,
grey = volume starts), and the spectrum of the whole trace in breaths per minute (red =
peak, green = the same-session 2D rate where there is one). The trace runs straight
through volume boundaries: that continuity is how the fill direction is read.*

Removing breathing leaves the heartbeat where the TR allows it (figure 9).

![Field trace and the heartbeat beneath breathing](physio/fig9_3d_heartbeat.png)

*Figure 9. Orange: field trace. Blue: the same with breathing removed (×3). At TR 1.71 s
(16 cells, 9.4 Hz) a heartbeat at 76/min remains (2D same session: 76–78). At TR 3.5 s
the 1/TR lines and their breathing sidebands cover the cardiac band, and the detector
reports untestable instead of guessing.*

### Using it in 3D

```sh
ffs_physio -input e1.nii.gz e2.nii.gz e3.nii.gz -phase p1.nii.gz p2.nii.gz p3.nii.gz \
    -prefix physio/run01
```

- Chosen when the sidecar says `MRAcquisitionType: 3D` (or `-acquisition 3d`). **Phase is
  required.** Rz comes from `ParallelReductionFactorOutOfPlane` (or `-partition_accel`).
- `-TR` must be the **volume** TR; some 3D sidecars store the per-shot TR, and anything under
  0.3 s is refused.
- The fill direction (ascending or descending in the file's partition index) is read from the
  data: the order that makes the trace continuous across volume boundaries. A second opinion
  (the order that stitches the sharper spectral line) is reported; when they disagree the
  output warns. That happened on the two runs whose breathing sat at the volume Nyquist rate,
  where breathing alone cannot tell the direction.
- Breathing's cycle is removed before the heart is sought (its harmonics reach the cardiac
  band in a field trace). **Cardiac counts as found** only if the strongest cardiac-band peak at
  the true cell times beats all 99 derangements of the cell times, the search repeated for each
  (the 2D slice-timing judge's logic). Untestable when the 1/TR lines and their breathing
  sidebands cover the cardiac band (TR 3.5 s).
- Regressors are evaluated at the acquisition time of the k-space centre cell (a 3D voxel's
  contrast is set by the low partition lines): every slice gets the same columns in the
  slibase, and `PREFIX.nuisance.1D` is written at that time unless `-tzero` is given.
- `PREFIX.partition_shift.1D`: per volume and echo, the partition shift implied by the field
  change across the volume's sweep (−TE·Δf, voxels). This is what ffs_moco `-me_3depi` measures
  from the magnitudes, here from phase alone; locomoco's whole-brain flow matched it at
  r 0.87 with the same amplitude (one run). A diagnostic, not a correction.

### Tested on

8 multi-echo 3D runs at 7 T (OHBMPILOT; TR 1.1–3.5 s, 1.25–2 mm, Rz 3–6), with
no recordings. The checks available were same-session 2D runs (ffs_physio on multi-echo 2D)
and internal consistency:

| Run | TR | Breathing, 3D (2D) | Cardiac, 3D | Verdict (2D heart rate) |
|---|---|---|---|---|
| fov208 2·3×5z3 | 1.71 | 19.4 (19.6) | 76.4 | found (77) |
| A02Db 1·4×3z1 | 1.54 | 19.5 | 73.7 | found (69–71) |
| A01D 1·4×3z1 | 1.70 | 17.3 (16.8) | 50.6 | not found (~70) |
| B20R1 2·2×6z3 | 1.72 | 19.9 | 72.8 | found (69–71) |
| A02Dz 1·4×3z1 | 1.10 | 19.2 (19.2) | 80.7 | found (82.5) |
| E01Rb 4·2×6z | 2.65 | 26.9 | – | not found |
| E02Da run 1 4·2×6z3 | 3.50 | 13.6 | – | untestable |
| E02Da run 2 4·2×6z3 | 3.50 | 16.3 | – | not found |

The 2D runs are different runs of the same session, so rates can differ by a few per minute.
Wiki: *Partition-encode field sampling in 3D EPI* (method, prior art, what failed).

### Does it help the data?

The regressors were added to a GLM on the motion-corrected middle echo, on top of
Legendre drift, six motion parameters and their derivatives (and the task, where there
was one). The null is the same model with *another run's* physio regressors,
length-matched: they share the rates' rough range but not the timing.

![Unique variance from 3D physio, against a wrong-timing null](physio/fig10_3d_variance.png)

*Figure 10. Percentage of brain voxels where each group explains significant unique
variance (F test, p < 0.001; chance is 0.1 %), and the tSNR gain. Cardiac reaches 5–24 %
of voxels in every run where it was found, against ~0 for the null; respiration under 1 to 28 %.
RVT is weaker and its null is not always near zero (B20R1).*

![Where 3D physio explains variance](physio/fig11_3d_maps.png)

*Figure 11. Partial R² maximum-intensity projections, each panel thresholded at its own
p = 0.001. Cardiac follows the large vessels and ventricles, as recorded cardiac does;
respiration is broad, often brightest at the brain's edge.*

On the two task runs (E02Da, 3.5 s, category localizer), adding the physio regressors
changed the task betas by about −2 %, so they remove noise, not task. Run 1 gained
22–46 % more voxels at |t| > 4 across contrasts; run 2 −6 to +17 %. Run-to-run agreement of the t maps rose for three contrasts and fell for
objects > others. With two runs this is a sign, not a result.

![Task results with and without the 3D physio regressors](physio/fig12_3d_task.png)

*Figure 12. Left: voxels with |t| > 4 per contrast, without (grey) and with (orange)
physio. Right: voxel correlation of each contrast's t map between run 1 and run 2. Bottom:
intact > scrambled, run 1, two axial slices, without and with physio.*

## Limits

- **3D EPI is beta**: no recordings yet; GRAPPA has already mixed acquired lines into the
  filled ones, so per-cell timing is blurred; the coil combination is only approximately
  linear; no cardiac at TR >= 2.65 s in the runs tested. See *3D EPI (beta)*.
- **Multi-echo** is validated on one 3 T dataset (ds006926), where single echoes were already
  near the recordings; the gain on harder data (slabs, 7 T, high resolution) is untested.
- **Cardiac where pulsation is weak.** On a thin prefrontal slab (ds001168, 0.8 mm, TR 4 s)
  the heartbeat was found in 1 of 10 runs; the recording shows almost no pulsation there.
  Expect not found, not wrong, on slabs away from the large vessels. With few excitations per
  volume (TR 0.23 s) the slice-time null is coarse.
- **Wrong slice timing in the sidecar means not found.** The judge tests the heartbeat
  against the stated excitation times, so a sidecar whose slice order is wrong (as
  ds004645's appears to be, reversed) rejects even the true pulse.
- **On data with no heartbeat at all**, "found" comes up about once in 100 runs (1 of 83
  synthetic noise-only runs): the chance rate of a test against 90 derangements. Every
  real run scored had a pulse, so this rate is not in the table above.
- **Respiration from magnitude alone at long TR is unreliable.** Without phase, the
  respiratory trace at TR 2 s sequential (ds002547) read the TR's own comb instead of
  breathing in all 10 runs checked. Their belt rates (16–23/min) exceed the volume-rate
  Nyquist limit (15/min), so recovery still depends on combining excitations correctly.
  Give the phase whenever it exists; a magnitude-only
  respiration path at long TR is open work.
- **A heart rate within ~3/min of k/TR** aliases to near zero in every voxel and cannot be
  told from drift; those rates are a blind zone, and so are k/TR ± the breathing rate.
- **Run it on the raw magnitude**, before NORDIC: on HiHiFaces fine, NORDIC strengthened the
  volume-locked component and one run found on raw data was not found after it.
- **The respiratory trace lags the belt by ~1.5 s.** The clocks agree to the tick, so this
  is the belt (abdominal) against the field (lung volume), not a sync error. RETROICOR
  absorbs a constant lag; RVT carries 0–4 s lags.
- **Data-derived RVT is not the belt's RVT** (median r 0.73 after RRF convolution). It
  tracks breath depth, but the measure is different. The belt is also an imperfect
  reference: set too tight, it clips at both ends of its range and stops measuring depth.
  Agreement falls as clipping rises (median r 0.74 over 59 runs with under 5 % of breaths
  clipped, 0.54 over 8 runs with over half clipped); the two negative runs clip on 59 % and
  71 % of breaths, and so do most rest runs here.
- **Raw-space QC maps** treat voxels as scanner locations, so a moving head also lights the
  brain's edge.

## References

- Glover, Li & Ress 2000, *Magn Reson Med* 44:162 — RETROICOR.
- Birn et al. 2006, *NeuroImage* 31:1536; Birn et al. 2008, *NeuroImage* 40:644 — RVT, RRF.
- Chang, Cunningham & Glover 2009, *NeuroImage* 44:857 — HRV, CRF.
- Harvey et al. 2008, *J Magn Reson Imaging* 28:1337 — higher-order and interaction terms.
- Jones, Bandettini & Birn 2008, *NeuroImage* 42:582 — order of corrections; slice-specific
  vs per-volume regressors; motion-modified RETROICOR.
- Kasper et al. 2017, *J Neurosci Methods* 276:56 — the PhysIO toolbox.
- Caballero-Gaudes & Reynolds 2017, *NeuroImage* 154:128 — review of BOLD cleaning methods.
- Beall & Lowe 2007, *NeuroImage* 37:1286 — PESTICA (physiology from the data by temporal ICA).
