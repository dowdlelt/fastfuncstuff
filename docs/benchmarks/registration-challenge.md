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

## Real EPI to T1 replay, 13 December 2026

**Keep the NGF step experimental.** On the ten pairs where AFNI passed the existing tissue checks, auto passed all ten. The median RMS distance to AFNI was 0.883 mm for auto, 0.972 mm for archived LPC and 1.125 mm after NGF. Nine of ten moved farther from AFNI under NGF. Agreement with AFNI is a comparison, not ground truth. Positive WM boundary fraction improved on six of ten and median contrast improved on five. In ds001168 the fraction dropped from 80.2% to 66.3% and contrast from 0.168 to 0.088, despite both poses passing. A pass alone misses this regression.

[Replay script](../../scripts/bench_allineate_real.py) at f1d487ce. Use the existing benchmark EPI means, stripped T1, mask, WM posterior and saved matrices. Run with `-device cuda,0 -prepared /path/to/prepared /path/to/units/allineate/dataset/unit...`. If stripped inputs were pruned, reproduce the logged ffs_segment command into the alternate root under dataset/unit/seg, keeping the same T1. The script runs rigid auto with source automasking and evaluates all poses using wsinc5 and the benchmark tissue functions. The archived LPC column uses stored fits from earlier revisions. In particular HiHiFaces 434 has an old failed fit on disk. A [recent explicit LPC rerun](linux-reg-and-stats.md) was 0.308 mm there.

Rows 1–8 came from the main units directory. The first two had prepared inputs. Six segmentations were regenerated using the logged inputs and TPM on CUDA. The last three came from hostsets/epyc17s-submit-1212, with the same ds000031 session 001 T1 as unit003327. These four ds000031 sessions are repeated observations. An additional ds004440 unit003724 was excluded because the epyc4-20261127 archive had an empty brain mask and WM map. The replay now rejects empty maps. No reserved ds000117 data was used.

RMS distances are in mm. WM is the percentage of valid GM/WM boundary points with brighter GM. The existing checks require more than 60% positive and over 70% of bright EPI inside the dilated brain.

| Unit | LPC mm | Auto mm | NGF mm | AFNI WM | LPC WM | Auto WM | NGF WM |
|---|---:|---:|---:|---:|---:|---:|---:|
| ds002603 unit000309 | 0.375 | 0.386 | 0.758 | 70.6 | 70.2 | 70.2 | 69.6 |
| HiHiFaces unit000434 | 31.606 | 0.340 | 0.398 | 66.7 | 52.1 | 66.6 | 66.7 |
| ds000030 unit003281 | 0.826 | 0.826 | 1.263 | 72.9 | 73.7 | 73.7 | 73.8 |
| ds000031 unit003327 | 1.062 | 1.018 | 1.115 | 76.5 | 77.9 | 78.2 | 78.0 |
| ds000210 unit003387 | 29.193 | 18.571 | 18.280 | 51.1 | 53.8 | 49.0 | 50.4 |
| ds001168 unit003447 | 0.123 | 0.121 | 2.659 | 80.4 | 80.2 | 80.2 | 66.3 |
| Forest unit000664 | 1.314 | 1.221 | 1.223 | 70.4 | 70.8 | 70.2 | 67.8 |
| HiHiFaces unit000433 | 0.577 | 0.135 | 0.366 | 70.3 | 71.0 | 70.9 | 71.2 |
| ds000031 unit003328 | 0.900 | 0.939 | 1.235 | 75.7 | 74.8 | 75.1 | 75.9 |
| ds000031 unit003333 | 1.143 | 1.117 | 1.022 | 76.3 | 74.8 | 75.0 | 77.1 |
| ds000031 unit003335 | 1.044 | 1.133 | 1.136 | 75.5 | 72.1 | 72.4 | 76.7 |

The RTX 5070 Ti probe uses the existing dense NGF metric with 32 Adam steps on a roughly 2 mm reference lattice, rotating about the reference centre in physical units. Keep the lowest objective including the initial pose. Median additional time was 0.40 s across all 11 pairs. Timings include some concurrent activity. This is a different optimizer and lattice from the synthetic CPU probe. Both the synthetic texture match and the tissue contrast assumption limit generalization.

Visual review favoured auto over NGF on ds001168. This is a separate observation from the WM scores. For ds000210 neither AFNI nor auto passed the WM check. Further rigid CUDA fits on those same inputs yielded 47.7% positive for LPC+ZZ, 48.5% for LPA+ZZ, 49.6% for NMI and 50.0% for MI. Treat this unit as unresolved. Inspect the acquisition contrast and anatomy before attributing the disagreement to registration or changing the judge.

## Standard benchmark handoff

The allineate check now runs three rigid arms on the requested device. Existing keys `ffs` (LPC) and `ffs_lpa` retain their meaning. New runs add `ffs_auto`, including a retained matrix, device timing and tissue scores. Compare `reference.affine_rms_auto_when_ref_aligned_mm` with the historical LPC metric on matched units. Previously completed runs lack the new arm and need a new FFS pass. The experimental NGF probe stays outside this check.

On ds000031 unit003327, the benchmark reused the prepared inputs and stored AFNI transform, reapplied the reference and ran all three FFS commands and the tissue and cost judges. Optional niimath runs were omitted. Auto passed on cpu,3 and cuda,0 with 1.018 mm displacement from AFNI on both. Direct CPU versus CUDA RMS over sampled brain points was 0.014 mm for auto, 0.014 mm for LPC and 14.281 mm for LPA. Investigate the explicit LPA divergence in the wider sweep. These are single-unit smoke results.
