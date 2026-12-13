# Rigid registration challenge, pilot 1

The first question is how often auto misses a recoverable fit. Freeze the same moving image, geometry and visible tissue points for each arm using [the capture generator](../../scripts/bench_allineate_capture.py). Evaluate RMS displacement from the known physical transform. The best explicit fit is chosen separately for each perturbation using truth, which is unavailable during ordinary registration. A positive gap means auto was worse. An avoidable miss means auto exceeded 3 mm while at least one explicit fit was within 3 mm.

## Frozen inputs

Paths relative to the allineate benchmark units directory. Verify SHA-256 before rerunning.

| Role | EPI mean | SHA-256 |
|---|---|---|
| Development | ds000030/unit003280/epi_mean.nii.gz | `5660d46f2ea50e142800a5fbc8bcdde0143319305dbd4bc6cb4fd8c7da17d9c6` |
| Reserved for later evaluation | ds000117/unit003381/epi_mean.nii.gz | `1da9eea66d50ec54679094f18286a4147d525d986ecab9ae0234fd1b20abbce0` |

Keep the reserved unit out of tuning. Its reservation applies to this study only. The development cases use one motion direction with 12 mm translation and 12 degrees rotation, full coverage or a slab spanning 22–55% of source depth. Contrast inversion and left/right mixing are synthetic. The six cases share one image and are correlated.

## Reproduce from the repository root

```bash
export PYTHONPATH=.
epi=/mnt/atlas01/data/.fastfuncstuff/bench/units/allineate/ds000030/unit003280/epi_mean.nii.gz
python scripts/bench_allineate_capture.py -input "$epi" -device cpu,2 \
  -case medium slab -contrast same inverse mixed \
  -cost auto lpa lpc lpa+ZZ lpc+ZZ -n_rot 5 -seed 113 > pilot.jsonl &&
test "$(wc -l < pilot.jsonl)" -eq 30 &&
python scripts/score_allineate_capture.py pilot.jsonl
```

Use a separate file for each device and revision. Check the row count because an entirely absent case cannot be detected from its rows. Auto runs first and pays cold-start costs. Use repeated, counterbalanced runs for timing claims.

This compares complete search strategies. To isolate the cost function itself, score identical poses around known truth before optimization. Expand to additional subjects, motion directions, real modality pairs and independent anatomical checks before selecting defaults.

## CPU pilot at c4d429fc (RMS displacement in mm)

| Coverage | Contrast | Auto | LPA | LPC | LPA+ZZ | LPC+ZZ |
|---|---|---:|---:|---:|---:|---:|
| medium | same | 0.129 | 0.132 | 97.142 | 0.129 | 8.109 |
| medium | inverse | 3.838 | 7.094 | 50.760 | 6.084 | 0.169 |
| medium | mixed | 0.483 | 0.477 | 71.427 | 0.471 | 4.984 |
| slab | same | 0.203 | 0.310 | 77.605 | 0.354 | 8.636 |
| slab | inverse | 0.157 | 20.871 | 0.554 | 6.617 | 0.405 |
| slab | mixed | 0.306 | 0.501 | 54.054 | 0.422 | 7.871 |

Auto recovered five of six cases within 3 mm. The full inverse case is the first avoidable miss. Replay auto and LPC+ZZ with verbose logging to isolate the start, shortlist and finishing decisions before changing thresholds. Auto beat every explicit fit on all three slabs.

## Automatic inverse rescue and NGF experiment

On the rigid auto-LPC retry from the headers, keep half of the existing polish slots for joint leaders and fill the rest in correlation order, skipping duplicate indices. The ds000030 inverse miss fell from 3.838 to 0.173 mm. The first search, slab-specific shortlist and explicit costs are unchanged. This does not impose a new search pass. The number of distinct poses surviving polish can still change runtime.

The new `interior` control changes polarity gradually with distance inside a thresholded tissue mask. Preserve the first 3 mm and blend to full inversion at 9 mm. This is a stress test of conflicting polarity, not an anatomical segmentation. On this full-volume case auto, LPA+ZZ and LPC+ZZ gave 2.932, 2.606 and 4.002 mm. With `-judge_ngf` the scorer independently chose LPA+ZZ on the full volume and auto on the slab. This comparison still requires running all three fits.

For a single-fit experiment, run the following from the same environment as above.

```bash
python scripts/bench_allineate_capture.py -input "$epi" -device cpu,2 \
  -case medium slab -contrast same mixed inverse interior \
  -cost auto -n_rot 5 -seed 113 -probe_ngf > polish.jsonl
```

The optional probe uses the existing dense normalized gradient fields (NGF) metric. Squaring the gradient dot product allows polarity to differ at each voxel. L-BFGS-B corrects the native pull about the reference centre with per-axis bounds of 5 mm and 5 degrees. It sees image intensities only. The reported displacement uses known motion after selection. The finite-difference CPU experiment runs separately from the registration timer. It does not change the returned CLI transform.

| Coverage | Contrast | Auto mm | After NGF mm |
|---|---|---:|---:|
| medium | interior | 2.932 | 0.073 |
| medium | inverse | 0.173 | 0.072 |
| medium | mixed | 0.483 | 0.027 |
| medium | same | 0.129 | 0.068 |
| slab | interior | 0.173 | 0.088 |
| slab | inverse | 0.157 | 0.096 |
| slab | mixed | 0.306 | 0.297 |
| slab | same | 0.203 | 0.055 |

The inverse rows were measured before caching the fixed reference gradient scale. The full and slab interior cases reproduced after caching. These synthetic pairs share texture even after inversion. Test real independent acquisitions, noise, anisotropic resolution and FOV boundaries before enabling any automatic NGF correction. Dense voxel gradients and zero-padded slab edges may bias the result.

The eight medium and large inverse and mixed CPU controls on ds000210 and ds001168 from [Linux validation](linux-reg-and-stats.md) remained within 3 mm after the rescue change (worst 1.037 mm). No NGF correction was used for these controls.
