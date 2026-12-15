# ffs_autoproc recipe and planning design

This is a target design. See [the recipe registry](../fastfuncstuff/autoproc/config.py)
and `ffs_autoproc -help` for current behaviour.

## What users choose

Start with `standard`. Use `thorough` to refine alignment between acquisitions
and `extreme` to also correct residual motion within runs. Keep the same tuned
settings for each enabled operation across recipes. Extra iterations need
evidence of benefit.

| Recipe | Spatial processing | Default GLM nuisance |
|---|---|---|
| minimal | Two-pass rigid motion correction, rigid run and session alignment in EPI space | Motion |
| standard | Minimal plus available slice timing, fieldmap correction, rigid fieldmap group alignment and anatomical alignment | Motion |
| thorough | Standard plus nonlinear cross-run, cross-fieldmap and cross-session refinement | Motion and derivatives |
| extreme | Thorough plus locomoco | Motion, derivatives and locomoco PCs |

All levels retain QC, automatic multi-echo combination and a per-task GLM
when the design is available. Leave smoothing off. Allow positive and negative
overrides for each recipe switch, including locomoco at any level.

Use the existing planner's reference and acquisition-family rules. A single
run can still align to a fieldmap anchor. A single session never needs an
inter-session warp. A second task alone never calls for a second alignment
pipeline. Resolve analysis eligibility separately for each task within each
pipeline. Report partial event coverage before emitting a command that expects
a missing design.

Use EPI space when anatomy is absent. With anatomy, prefer nonlinear EPI
alignment where supported from standard upwards. Show the method and inputs.
Prefer segmentation with subject priors. Validate registration as a fallback
when priors are unavailable. Explain automatic fallbacks and fail early on
impossible explicit requests. Treat ordinary T1w inputs as heads
(`-anat_skull yes`), preserve already stripped FreeSurfer/SUMA brains and
honour `-anat_skull no` for user-supplied brains.

## Shared stage settings

- Keep `-workhard` for blip correction whenever used. Preserve GRE fieldmap
  conditioning and the separate MEDIC route.
- Keep rigid LPA, source automask, autoweight and wsinc5 for cross-run
  alignment. Retain `-smallrange` between fieldmap groups.
- Default the selectable nonlinear registration backend to `optiwarp_demons`.
  Keep the MNI preset and segmentation independent. Keep explicit formwarp
  settings available. Start with the following shared cross-run and
  cross-fieldmap tuning and benchmark its use across sessions.

```text
-metric lpa -final_interp wsinc5 -total_sigma 0.5 -update_sigma 0.6 -max_step 1.6 -conv_window 2 -conv_thresh 6e-6
```

Default all pipeline-controlled NIfTI outputs to gzip. A single `-format zst`
selects zstd throughout, including final series and statistics. Keep explicit
`-final_format` and `-glm_format` exceptions. Preserve uncompressed `nii`
as an explicit choice. Audit hard-coded suffixes in producers, consumers,
restart checks, QC and borrowed references together. Keep external inputs,
surface formats and tool-mandated filenames distinct.

## What goes into a model

For each task show every candidate nuisance source, whether it is available,
what produces it, whether the fit uses it and why. Distinguish files saved
for inspection from columns derived during design compilation.

| Source | Automatic rule |
|---|---|
| Motion | Include the six parameters per run |
| Motion derivatives | Derive within each run for thorough and extreme |
| MotSim | When requested, replace motion and derivatives in the automatic set |
| Locomoco PCs | Include when locomoco runs, even by explicit override |
| Physio | Include when requested in nuisance mode |
| MICARE | Include rejected component time courses when requested in regressor mode |
| GLMdenoise | Include selected noise PCs when requested and eligible |

An explicit `-glm_ortvec` list wins. Support `none` for an empty list and
`-glm_ortvec_add` and `-glm_ortvec_remove` for incremental edits. Apply edits
after resolving the selection. Reject contradictory edits. Report unavailable
sources and never silently reintroduce a removed source.

Example for `-recipe thorough -motsim -glm_ortvec motion`

```text
Motion              fitted            6 columns per run
Motion derivatives  available         excluded by explicit list
MotSim              saved for review  excluded by explicit list
```

Check the actual design TOML when reusing an existing model. Flag discrepancies
with requested settings and preserve edits. Show unknown counts as pending.
After fitting, report retained frames, fitted columns, rank and residual DoF.
Test unequal and zero rejected-component counts across runs, censoring and
redundant columns. Fit the uncleaned optimal combination jointly with rejected
components in regressor mode. Prevent double removal in clean mode.

Keep NORDIC, physio, MotSim, MICARE, MEDIC, phase regression, temporal
deveining, HRF optimization, GLMdenoise, censoring, smoothing, MNI, surfaces,
ICA, FC and cluster simulation opt-in at every level. Recognise rest and
resting for routing. Allow explicit task overrides. Validate FC atlas or seed
inputs. Keep ICA, volume and surface smoothing independent.

## Implementation order

1. Extend [Plan](../fastfuncstuff/autoproc/plan.py) and expose a read-only
   `-show_plan` for current behaviour first. Record selected inputs, reference
   images, target spaces, active and skipped stages, reasons, parameter
   sources, nuisance choices and output paths. Share resolution with the
   script and design writers. Preview must work without running processing,
   overwriting designs or creating result directories.
2. Introduce the shared defaults, reversible recipe switches and nuisance
   edits. Preserve historical recipe names and document how to reproduce
   old defaults. Compare plans with emitted scripts and designs on synthetic
   datasets and benchmark registration separately before release.
3. Add project TOML and export the resolved plan as JSON. Apply tool defaults,
   recipe, project settings and explicit CLI choices in increasing priority,
   then validate against discovered inputs. A CLI format choice should also
   override inherited project compression unless the CLI specifies an exception.
4. Draw the same plan as an overview, registration detail and analysis detail.
   Export standalone SVG and interactive HTML. Use distinct paths for image
   data, estimated transforms and model inputs. Show estimation references,
   warp composition and actual resampling per target. Include the figure in
   QC with measured timings and fit diagnostics after execution.
5. Add MICARE, resting-state FC and ICA, then HRF optimization and denoising
   as independent consumers of the shared inputs. Check run counts and
   cross-validation eligibility per task and family.

Exercise one run with and without a fieldmap, repeated runs, several tasks,
mixed event coverage, rest, multiple sessions and fieldmap groups, mixed
acquisition families, missing anatomy, raw heads and reconstructions. Include
an ImaginationStimulation-style case with motion-only fitting, MotSim saved,
per-task event columns and contrasts, MNI and surface fits with independent
4 mm smoothing. Verify that changing effort alone never adds those outputs.
