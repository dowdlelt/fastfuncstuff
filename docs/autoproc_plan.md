# Planning a subject with ffs_autoproc

```bash
ffs_autoproc -bids_dir DATA -subject 01 -recipe thorough -show_plan -save_plan plan.html
```

Open the standalone HTML to trace the scan through registration and modeling.
Use `-show_plan registration` to check references and `-show_plan analysis` to
check task eligibility and regressors. Use a `.svg` or `.json` suffix for a
figure or machine-readable report. Preview writes only the requested export.
Omit `-show_plan` to generate the script and designs. Add `-exec` to run it.
The generated QC report links to the plan.

## Read the diagram

Follow the green line from the BOLD runs to the final sampling step. Black
arrows track reference images. Orange operations estimate transforms, and
dashed blue lines carry those transforms to the sampling chain. Read the
chain from the output coordinate back to the source frame. Its arrows
describe coordinate operations, so ten links do not imply ten interpolations.
Surface samples start at the subject’s cortical ribbon and omit the MNI links.

Runs with the same reference and registration steps can share a row. Each
still has its own motion estimates. In HTML, click a row to inspect its first
run, or use the selector below the diagram to see a particular run’s anchor
and ordered transform files, separately for each echo and target. The small
event traces and design matrices are schematic. Inspect the task designs
below the figure for the selected event files and nuisance sources.

## Choose effort

| Recipe | Spatial processing | Default GLM nuisance per run |
|---|---|---|
| minimal | Two-pass rigid motion correction and rigid run/session alignment in EPI space | Six motion parameters |
| standard (default) | Adds available slice timing, fieldmap correction and anatomical alignment | Motion |
| thorough | Adds nonlinear refinement across runs, fieldmap groups and sessions | Motion and derivatives |
| extreme | Adds locomoco within runs | Motion, derivatives and locomoco PCs |

All four keep QC, automatic multi-echo combination and task GLMs where eligible.
None requests smoothing, MNI, surface fits or extra analyses. Override individual
settings, for example `-recipe thorough -no_xrun_nonlin` or
`-recipe standard -locomoco`. Use `-no_anat`, `-no_distortion` or `-no_glm` to
drop a stage. The corresponding switches are `-go_to_anat`, `-do_distortion`
and `-do_glm`.

| Inputs | What to expect |
|---|---|
| One run | Motion correction still applies. The run can align to a fieldmap anchor. No second session means no session alignment. |
| Several runs | Runs share references within compatible acquisition families. Nonlinear refinement only applies to alignment steps that exist. |
| Several tasks | A task change alone does not split registration. Models are per task within each pipeline. Check event coverage before fitting, especially partial coverage. A task without events can still be preprocessed. |
| Different acquisition grids | Check each family separately in the plan. A reversed phase-encoding direction alone does not guarantee a usable pair. |
| No anatomy | Automatic recipes fall back to EPI space. Explicit anatomical requirements need a target. |
| T1w available | Standard and above prefer nonlinear alignment, using segmentation with priors or registration without them. Ordinary heads default to `-anat_skull yes` and need SynthStrip. Use `-anat_skull no` for a stripped input. Recognized stripped reconstructions keep their brain handling. |

Blip correction uses `-workhard`. Rigid cross-run alignment uses LPA, source
automasking, autoweighting and wsinc5. Cross-fieldmap alignment also uses
`-smallrange`. The default selectable nonlinear backend is `optiwarp_demons`.
MNI and segmentation have their own settings. For custom tuning, inspect
the [stage defaults](../fastfuncstuff/autoproc/config.py) and use e.g.
`-xrun_opts` or `-xfmap_nl_opts`.

NIfTI intermediates, final series and statistics default to gzip.
`-format zst` sets all three. Override individual groups with `-final_format`
or `-glm_format`. Tool-specific auxiliary files and surface formats can differ.
For older scripts, `bare_bones`, `simple`, `simple_linear`, `simple_nonlin`,
`complete` and `legacy_extreme` retain the older stage selections. To request
the former compression split and engine, add
`-format zst -final_format gz -glm_format gz -nl_backend formwarp`.

## Keep project choices in one place

Copy [imagination-stimulation.toml](imagination-stimulation.toml) beside
`dynaloc_contrasts.toml`. This example uses Bash and keeps the subject-specific
paths outside the config.

```bash
bids=/mnt/belegost/Data/nii_data/ImaginationStimulation/subjects
for sub in IS9484 IS2898; do
    id="sub-${sub}_ses-01"
    ffs_autoproc -config imagination-stimulation.toml -bids_dir "$bids" -subject "$sub" \
      -anat "$bids/sub-$sub/ses-01/anat/${id}_acq-corr_T1w.nii.gz" \
      -fs_subject "$SUBJECTS_DIR/sub-$sub" \
      -out "${id}_mni.sh" -work_dir "${id}_mni.results" \
      -show_plan -save_plan "${id}_mni.html"
done
```

In a trusted project TOML, use CLI names without the leading dash. Use arrays
for lists and nested arrays for repeated task options. File paths in the
config resolve relative to the config. CLI choices override project settings,
which override recipe defaults. A CLI `-format` also supersedes project final
and GLM formats. Keep execution and preview controls on the command line.

Use a fresh work directory when changing preprocessing. Existing design TOMLs
are preserved unless you request `-glm_spec_overwrite`. Inspect edits first.
Use a distinct `-glm_label` for a different fit so the restart guard does
not reuse old statistics.

## Decide what the model fits

- `-motsim` replaces motion and its derivatives with MotSim PCs in the automatic
  list. For inspection only, use `-motsim -glm_ortvec motion` as in the example.
- A named `-glm_ortvec` list is exact, even when additional sources are
  generated. Use `none` for no listed sources. To modify the automatic list,
  use `-glm_ortvec_add` or `-glm_ortvec_remove`, e.g.
  `-recipe thorough -glm_ortvec_remove motion_deriv`.
- `-physio` adds regressors in nuisance mode. `-micare` uses the uncleaned
  optimal combination and fits rejected components jointly in the GLM.
  Each run contributes its own regressors. A run with no rejected components
  contributes no MICARE columns. Check retained frames, columns, rank and
  residual degrees of freedom in fit QC. `-micare_mode clean` instead cleans
  volumes up front and excludes MICARE regressors. This mode does not support
  phase regression or surface GLMs.
  `-micare_backend tedana` runs tedana itself instead of ffs_micare's port. The
  files keep their names, and its report is in `stage10.micare.RUN.tedana/`.
- `-hrfopt -denoise` selects HRFs and then noise PCs before REML. A single
  run uses a full-data HRF fit and skips cross-validated denoising. Selection
  needs event designs and does not support continuous stimulus vectors.
  Denoising does not support GLM trimming. Use `-hrfopt_opts` and
  `-denoise_opts` for tool settings.
- `-rest_analysis fc ica -fc_atlas ROIs.nii.gz -ica_blur 5` requests both
  analyses for `rest` and `resting`. Override labels with `-rest_tasks`.
  FC needs atlas/ROI inputs on the final grid or `-fc_seed_1D` time series.
  It can apply nuisance regression and censoring without an event GLM.
  ICA runs separately on the model input, by default per run. Its smoothing
  is independent of `-glm_blur` and `-surface_glm_blur`.
