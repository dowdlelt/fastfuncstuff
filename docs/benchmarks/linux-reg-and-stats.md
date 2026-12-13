# Linux registration and statistics validation

13 December 2026. Baseline `6d3134f9`, performance merge `2a049076`, registration merge `dbff5fcf`, integration through `cc416a94`. Linux Xeon W-2133, RTX 5070 Ti (16 GB), PyTorch 2.14.1+cu130.

## Rigid capture

Both devices recovered all 27 development controls within 3 mm. Median RMS displacement over visible tissue was 0.135 mm on CPU and 0.141 mm on CUDA. These are development images, with synthetic contrast changes and known physical motion. They do not measure performance across independent subjects.

Run [the capture script](../../scripts/bench_allineate_capture.py) with `-cost auto -n_rot 5 -contrast same inverse mixed` on each device (`cpu,2` and `cuda,0`). Use the frozen `epi_mean.nii.gz` for ds000210 unit003387 with seed 42 and ds001168 unit003447 with seed 73. Select the cases below. The CPU table combines the first run with reruns of ds000210 and the affected large ds001168 cases after the native-grid fix. The complete CUDA grid was repeated. All entries are mm, lower is better.

| Dataset | Case | CPU same | CPU inverse | CPU mixed | CUDA same | CUDA inverse | CUDA mixed |
|---|---|---:|---:|---:|---:|---:|---:|
| ds000210 | identity | 0.000 | 0.000 | 0.067 | 0.027 | 0.010 | 0.073 |
| ds000210 | medium | 0.135 | 0.581 | 0.125 | 0.141 | 0.576 | 0.139 |
| ds000210 | large | 0.341 | 0.391 | 0.308 | 0.336 | 0.440 | 0.372 |
| ds000210 | slab | 0.132 | 0.115 | 1.587 | 0.134 | 0.147 | 0.767 |
| ds000210 | slab_far | 0.205 | 0.925 | 0.644 | 0.208 | 0.912 | 0.582 |
| ds001168 | medium | 0.056 | 0.022 | 0.563 | 0.052 | 0.026 | 0.522 |
| ds001168 | large | 0.082 | 0.107 | 1.037 | 0.082 | 0.113 | 1.042 |
| ds001168 | slab | 0.011 | 0.011 | 0.682 | 0.008 | 0.010 | 0.681 |
| ds001168 | slab_far | 0.052 | 0.310 | 0.666 | 0.053 | 0.069 | 0.562 |

The ds001168 medium inverse case reproduced to three decimals in four runs on each device. At default rotation density the medium and large inverse errors were 0.023 and 0.024 mm on CPU and 0.023 mm each on CUDA. The largest CPU/CUDA disagreement was the mixed ds000210 slab. Both found a close fit, with 1.59 mm CPU error versus 0.77 mm CUDA. Device-specific populations and reductions can still change which local optimum wins.

Three integration findings mattered for capture.

* On ds000210 the histogram terms shifted the starting scores by about −0.2 on CUDA. An additive offset changes the 25% centre-of-mass margin. Comparing blurred local correlation alone for auto starts reduced the medium inverse and distant mixed slab errors from 4.83 and 27.60 mm to 0.58 mm each. The combined cost remains in the candidate search.
* On a shared grid a fractional centre-of-mass shift interpolates the moving image before fitting. For rigid auto inverse fits the existing alternate-start comparison now checks the native grid too. On ds000210 large inverse the common score favoured the header fit, reducing CUDA error from 1.72 to 0.44 mm (baseline 0.41 mm). On ds001168 the shifted fit won. This can cost a second fit even when the first scores well. `-no_start_rescue` disables the check.
* The original explicit LPC coarse sample gave a good HiHiFaces fit. Stratifying it lost the slab by 32.36 mm. Restoring the original sample reproduced the baseline CUDA matrix byte for byte. LPA showed the opposite effect, with 7.19 mm error using the original sample and 0.47 mm using stratification. The original prefix remains spatially biased and is retained only for plain LPC. Auto and LPA use the stratified sample.

## Real EPI to T1

The [Allineate benchmark](../../fastfuncstuff/benchmark/checks/allineate.py) used frozen means, stripped T1 images, WM probability maps and existing AFNI align_epi_anat.py matrices. AFNI reapplied the matrices with wsinc5. FFS ran rigid CUDA fits with source automasking and wsinc5. Auto was scored as an extra arm. After isolating the LPC regression, the explicit LPC runs were rescored with the same mask, affine and tissue judges. Both units passed the existing in-brain and WM boundary criteria for all three final costs. AFNI agreement in mm is distinct from anatomical truth.

| Unit | LPC | LPA | Auto | Auto aligned correlation with AFNI |
|---|---:|---:|---:|---:|
| ds002603 unit000309, oblique | 0.386 | 0.399 | 0.386 | 0.994 |
| HiHiFaces unit000434, partial coverage | 0.308 | 0.474 | 0.340 | 0.986 |

A second fit changed only the EPI header by a centre rotation of (3, −4, 5) degrees and a translation of (4, −5, 6) mm. Comparing pulls in the original EPI frame over T1 brain points gave 0.126 → 0.135 mm on ds002603 and 11.014 → 0.260 mm on HiHiFaces for baseline → integrated auto. These are consistency checks. The stripped T1 inputs for the three Mac consistency pairs were absent locally.

## Numerical checks and memory

* Four-run fractional ridge used 100 samples and 24 trials per run, 10 fractions, and 32 or 8,192 voxels. All full-rank selections agreed with baseline. A zero trial column exposed CPU singular values below float32 resolution that survived the old 1e-10 cutoff. Autoscaled betas reached 2.75 million. With the same numerical-rank rule as `design_pinv`, CPU and CUDA agreed within 1.5e-6 for that case, including identical fraction choices. This changes results on rank-deficient and sufficiently ill-conditioned designs.
* The ridge planner allowed 405.8 MiB for the large chunk. Incremental CUDA allocation fell from 337.4 to 90.3 MiB. The small chunk estimate of 1.59 MiB excludes fixed overhead, with 3.88 MiB warm and 35.88 MiB first-use allocation. SVD rank and range extraction and autoscaling still synchronize scalars.
* Frozen null maps covered NN1–3, one-, two- and bi-sided tests, extent, mass and squared mass. ClustSim extents matched baseline exactly at fixed seed and batch. One- and two-sided ETAC maxima agreed at relative tolerance 1e-5 and absolute tolerance 1e-6. CUDA clustering stayed on device. The host neighbour table is built once per geometry.
* A radius-4 LNCC update on NIREP16 na04 and na07 (256 × 300 × 256) returned a bounded cost of −0.813744 on both devices, unchanged from baseline. The flat-patch regression test exercises the negative-variance guard. This check covers the update, not full nonlinear label accuracy.
* The histogram planner budgeted 39.9 and 998.7 MiB for 187 candidates at 4,000 and 100,000 points. Measured CUDA scratch was 34.5 and 861.8 MiB. Both source sampling and absolute-score wrappers now preserve Adam's backward batch limit. Peak allocated/reserved memory was 1,061/1,226 MiB across matched capture cases and 5,340/5,636 MiB on the paired HiHiFaces auto runs. LNCC used about 3,223 MiB incremental and 3,550 MiB reserved.

## Timing against main

Seconds per call, two CPU threads or CUDA device 0. First is the initial call at that workload size, warm is the mean of the next two. CUDA timers include synchronization. The numerical probes share a process per revision and may reuse compiled kernels. The registration probe uses a fresh process per revision and device and excludes input loading. Other work was running on the CPU, so small differences are inconclusive.

| Workload | Device | Main first | Main warm | Integrated first | Integrated warm |
|---|---|---:|---:|---:|---:|
| Ridge 32 | CPU | 0.0543 | 0.0273 | 0.0352 | 0.0140 |
| Ridge 32 | CUDA | 0.7541 | 0.0542 | 0.7742 | 0.0289 |
| Ridge 8192 | CPU | 0.4951 | 0.4506 | 0.1893 | 0.1840 |
| Ridge 8192 | CUDA | 0.0650 | 0.0570 | 0.0407 | 0.0306 |
| Cluster maxima | CPU | 0.3131 | 0.3094 | 0.0316 | 0.0099 |
| Cluster maxima | CUDA | 0.4508 | 0.1568 | 0.5088 | 0.0489 |
| Two-sided ETAC | CPU | 0.7612 | 0.7626 | 0.0230 | 0.0219 |
| Two-sided ETAC | CUDA | 0.0410 | 0.0418 | 0.0101 | 0.0122 |
| ClustSim | CPU | 0.4466 | 0.1616 | 0.4484 | 0.1290 |
| ClustSim | CUDA | 0.7964 | 0.2410 | 0.6964 | 0.1425 |
| LNCC update | CPU | 1.2971 | 1.2132 | 1.1337 | 1.1855 |
| LNCC update | CUDA | 0.0352 | 0.0335 | 0.0345 | 0.0337 |
| Medium inverse ds000210 | CPU | 9.8394 | 5.5299 | 6.6549 | 5.1342 |
| Medium inverse ds000210 | CUDA | 5.6209 | 2.7686 | 5.3678 | 2.7258 |

The cluster probe used 16 maps of 32³ voxels, three thresholds, three neighbourhoods, three sidedness choices and all three mass powers. ETAC used 128 frozen maps and three thresholds. ClustSim used 64 ACF simulations with fixed batch 16 and seed 12. The timing for rigid registration covers a single control. A native-grid comparison, an alternate finish or re-anchoring can make other cases slower.

The fast non-GPU run passed 9,884 tests with 135 skips and four expected failures. The separate slow tier passed 187 with three skips and one unexpected pass. These broad runs started before the final registration corrections. The final targeted run passed 369 tests with two skips across registration, costs and preprocessing before nonlinear warping. All eight selected GPU tests passed. No benchmark thresholds changed.
