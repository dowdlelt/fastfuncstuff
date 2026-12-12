# Where fMRI processing time went on Apple Silicon

Measured 12 December 2026 on an M4 Max with PyTorch 2.14.0. Baseline `7d31da3b`. This is a prioritisation study and a set of paired checks on individual workloads. CUDA performance and full-cohort accuracy remain unmeasured on this branch.

## Changes with measured impact

| Workload | Before | After | Evidence |
|---|---:|---:|---|
| Qwarp, CPU with four threads | 46.5 s | 36.3 s | Tool timer, same corrected image and field element for element |
| Qwarp, Metal | 22.1 s | 15.5 s | First pair, subject to run-to-run variation detailed below |
| Spatial ICA, CPU with ten threads | 90.1 s | 64.0 s | Tool timer, identical thresholded maps and MELODIC matching scores |
| Locomoco, CPU with four threads | 20.7 s | 12.0 s | Mean wall time from two fresh CLI processes per revision |

The Qwarp and ICA numbers come from individual profiled invocations. They measure the workloads below. Small jobs and different registration schedules can have very different bottlenecks.

### Registration

For a reproducible stand-in for a T1 pair, use the affine-aligned Mindboggle101 brains from the mac11w warp_mni worklist, unit 596 as base and 592 as source. Both are 193 × 229 × 193. Use `ffs_qwarp -optimizer gn -cost lpa -maxlev 2 -final wsinc5 -save_warp` with the same base and source on each revision. The level cap keeps the experiment short. These numbers do not estimate the full MNI recipe. The CPU profile including process startup fell from 47.6 to 37.4 seconds after warming the Numba kernels.

* In [cost_blok.py](../../fastfuncstuff/processing/cost_blok.py), the geometry bounds each candidate lattice coordinate to floor or floor plus one. Eight containment tests replace 27. Signed scalar keys preserve the lexicographic row order, including ties. Oversized keys still use the original row sort. CPU assignment fell from 7.38 to 1.66 seconds. This also applies to Allineate. The old and new assignments agreed on all three shapes on CPU and Metal, including signed coordinates, face ties and an 80 × 76 × 80 grid.
* In [warp.py](../../fastfuncstuff/processing/warp.py), each optimiser phase now keeps the base moments and the fixed smoothed weight. The 96 local Pearson evaluations cost 6.60 seconds before and 3.05 seconds including preparation afterward. The number of separable smoothing calls fell from 288 to 211. The moving variance, valid bins, true cost and acceptance decision are still evaluated on every trial. The memory estimate includes retained arrays.

### Spatial ICA

The matched MELODIC case was ds003357, sub-22, session 02, 1,250 volumes, 86,128 mask voxels, 484 components. Recreate the worklist input with 3dTstat mean, 3dAutomask and 3dBlurInMask at 6 mm FWHM. Run `ffs_ica -num_comps 484 -voxel_norm -tr 0.484 -device cpu,10` with the smoothed input and mask.

[Mixture fitting](../../fastfuncstuff/decomposition/mixture.py) took 43.14 seconds before and 16.66 seconds after. A positive voxel has zero likelihood under the negative Gamma and vice versa. A zero voxel belongs to neither tail. The implementation normalises the supported pair in log space, reuses log magnitudes and keeps the original double precision, variance constraints and joint convergence rule. Large CPU arrays use a fused pass. The tensor implementation tiles the E step to bound accelerator scratch.

The z maps and posterior probabilities differed by at most 1.46 × 10⁻¹¹. Raw and thresholded maps were identical. The benchmark's Hungarian matching against the saved float16 MELODIC maps gave the same mean absolute correlation (0.77084), median (0.85488) and coverage at 0.5 and 0.7 (88.64% and 79.55%). The two MELODIC runs had mean 0.75703 and median 0.85504. This checks one high-order decomposition.

### Locomoco and automatic routing

Use the first 12 volumes of ds003427 sub-07, checkerboard GE run 02. First run Moco with heptic estimation and final interpolation, automask weighting and base 0. Feed that output to `ffs_locomoco -pe_dir y -ref median -no_movie -no_flow`. Fresh process times in old/new/new/old order were 21.445, 12.336, 11.727 and 19.953 seconds. Peak absolute difference in the saved PE warp was 0.000242 mm (0.00030 voxels). The corrected image relative L2 difference was 1.02 × 10⁻⁶. The prototype reduced the time in the 1-D warp from 10.1 seconds to about 2.3 seconds. A cold baseline also spent time compiling. [The CPU kernel](../../fastfuncstuff/processing/numba_kernels.py) cancels the shared sine factor in the normalised Lanczos-3 weights. The six remaining numerators repeat in pairs. Reflecting around the nearest sample avoids unstable evaluation next to an integer. The compiled tensor fallback still handles other radii, and gradients use the differentiable implementation.

Whole CLI wall times in seconds, two separate processes per device in CPU, Metal, Metal, CPU order. Each subset uses the same 29 slices. Smaller fields of view are centre crops, so use the crossover as a conservative local guide.

| In-plane grid | Frames | CPU, ten threads | Metal |
|---|---:|---:|---:|
| 64 × 64 | 6 | 2.78, 2.45 | 5.18, 3.67 |
| 64 × 64 | 12 | 3.23, 3.26 | 3.72, 3.70 |
| 128 × 128 | 6 | 3.89, 3.88 | 3.86, 3.96 |
| 128 × 128 | 12 | 4.01, 4.11 | 4.33, 3.92 |
| 240 × 238 | 6 | 6.38, 6.44 | 4.48, 4.52 |
| 240 × 238 | 12 | 9.70, 10.19 | 4.81, 5.70 |

The solver batches frames within a slice. Auto selection routes small median-reference 2-D single-PE Lanczos-3 flow jobs to CPU when at least ten threads are available and the batch has at most 49,152 samples. It leaves larger jobs on the selected accelerator. Explicit requests, CUDA, 3-D, multi-echo and rotation-aware paths keep their existing selection. Fresh auto runs selected CPU on the smallest case and Metal on the largest.

On the same 12 frames Moco took 1.85 seconds. Applying its matrices with joint Nwarp took 3.72 seconds with linear interpolation and 6.01 with wsinc5. These single CPU wall times use an artificial interleaved timing pattern with TR 1 s to exercise the tissue-following path. They do not measure acquisition accuracy.

## Metal repeatability is an accuracy issue

On the same Qwarp case, three runs of the original build differed by up to 4.88 mm in a saved displacement component. Three runs of the updated build differed by up to 5.13 mm. Those are maxima across all pairs within each build. The first old/new pair differed by 0.39 mm. The repeats ran alongside CPU tests and are useful for checking variability only.

For a control, I reran both builds with floating-point `Tensor.index_add` reductions temporarily evaluated on CPU in a fixed order, keeping the rest on Metal. The warped images and fields then agreed exactly. This points to order-dependent reductions feeding iterative decisions. The new build performed 571 such calls versus 891. The control was diagnostic only. Production Metal reductions still use atomics. Use CPU for repeatable results on this workload until a deterministic device reduction is validated.

## How to prioritise the next work

The input inventory came from the 75 non-utility entry points in `pyproject.toml`. I excluded experimental tools from the optimisation targets. The timings below cover completed worklist units with FFS timings, plus saved fit timers for registration. Coverage is uneven. The figures rank individual jobs, not their frequency in a typical pipeline. Requested device labels may include CPU fallbacks. Each row gives median seconds with the maximum in parentheses.

| Check and arm | CPU | Metal requested | Scope |
|---|---:|---:|---|
| Qwarp MNI | — | 171.3 (173.2) | 8 fits |
| Qwarp paired anatomy, AFNI recipe | — | 104.2 (124.6) | 8 fits |
| Qwarp paired anatomy | — | 60.0 (74.0) | 8 fits |
| Locomoco | 92.1 (130.6) | 21.9 (26.9) | 9 paired jobs before the new kernel |
| Allineate MNI affine | — | 54.3 (60.6) | 8 fits |
| Blipflip workhard | 52.3 (63.6) | 50.4 (63.4) | 16 jobs |
| Optiwarp HS MNI | — | 48.7 (51.2) | 8 fits |
| PyRF default | — | 41.8 (50.7) | 16 jobs |
| Segment | — | 41.7 (67.0) | 16 jobs |
| NORDIC default | — | 32.3 (45.9) | 16 jobs |
| Blipflip standard | 23.8 (32.0) | 23.0 (28.6) | 16 jobs |
| Group with cluster simulation | 22.3 (31.6) | 15.6 (28.3) | 16 jobs |
| Allineate rigid LPC | — | 17.0 (85.3) | 16 jobs in mac11 |
| GLMsingle complete | — | 14.7 (94.1) | 14 jobs |
| Formwarp MNI | — | 10.8 (18.5) | 8 fits |
| Clustsim | 10.1 (86.4) | 3.6 (26.1) | 16 jobs |
| Physio | 6.1 (16.1) | 6.2 (21.8) | 16 jobs |
| ICA matched order | 5.5 (90.3) | 5.7 (79.4) | 16 jobs |
| Nwarp | 3.6 (12.2) | 3.6 (4.3) | 16 jobs, mostly 3-D transforms |
| REML | 2.9 (4.4) | 4.0 (9.5) | 15 jobs |
| Moco | 2.2 (4.9) | 2.1 (4.6) | 15 jobs, automatic CPU shear policy |

The general table uses `mac12cpu-20261212/worklist.sqlite` joined on `timings.unit_id = units.id` and filtered to completed units. Allineate's 16 CPU checks failed during setup because FFS_TPM was unset. The rigid timings come from `mac11-20261209`. The registration fits come from `mac11w-20261209/units/*/*/*/ffs*/fit.timing.json`. Use the run's command log to distinguish actual execution from the requested device. Do not compare the end-to-end worklist unit timer, which includes external reference runs, with a single tool's fit.

### Experiments worth running next

1. **Qwarp and Allineate.** Sort the voxel-to-bin map once and let each CUDA block own a bin. Compute the three moving moments in the same pass as sampling, reduce in a fixed tree, then reduce bins by patch. Start with no-gradient linear candidate evaluations. Preserve the half-voxel out-of-bounds test, unassigned points, minimum counts, overlap penalty and Fisher weights. Allineate already uses sorted CUDA segments in its prepared scorer. The opportunity is to avoid writing the entire candidate-by-point matrix. A separate CPU affine LPA run on the T1 pair took 50.0 s, with 32.5 s in the sampler wrapper including compilation, and 6.9 s in the prepared local Pearson scorer. Check final transforms and held-out alignment on anisotropic EPI as well as T1 pairs.
2. **Blipflip.** The standard CPU run on ds004787 sub-24573 with four threads spent 11.4 of 19.5 profiled seconds in the compiled CG solve. For a two-scan pair on one axis, evaluate the spline line and its PE derivative together. Apply the three symmetric normal-operator weights in registers and accumulate the adjoint into a tile of knot coefficients. Reuse the existing CUDA graph and float64 dot products. The CPU already fuses slab passes. Keep the CG cap and damping schedule because early stopping affects the fitted field. Compare voxel shifts, Jacobians and corrected means.
3. **Locomoco and Nwarp.** Port the three-numerator Lanczos identity to the existing Triton single-axis kernel only after measuring its share on CUDA. For tissue-following Nwarp, profile the actual 4-D workload including phase, depth samples and field composition. The sampler already caches warped frames. A candidate is to fuse temporal weights, derivative correction, validity and renormalisation over that window. Preserve the individual poses and the template coverage mask. The 3-D timing row cannot predict this benefit.
4. **Formwarp and Optiwarp.** Formwarp's local CC update pools six full volumes with a cubic window. At radius four, three separable sliding sums have 27 taps instead of 729 per channel. Validate zero padding, flat patches, cancellation in local variance, final Jacobians and label overlap before switching. Optiwarp already caches fixed moments. Profile repeated fold-guard retries separately from the HS update before changing either. Tunewarp and Autoproc inherit improvements from the engines they call.
5. **Segment, NORDIC and GLM fits.** Measure trial warp-prior cost versus gradient construction in Segment, patch extraction versus eigensolves in NORDIC, and fold-wise projection versus ridge in the slowest GLMsingle units. Preserve the current large-matrix CPU fallback on Metal and fold-local nuisance projection. In the saved jobs Metal won all 16 Clustsim pairs, while CPU won 13 of 15 REML pairs. These labels alone do not justify a new routing rule.

The remaining GLM, design, phase, multi-echo, denoising, connectivity, laminar, boundary registration, visualisation and QC entry points received inventory-level screening. The available worklists do not isolate dominant operations in all of them. No speed claim is made for those paths. No interpolation order, solver budget or validation threshold was relaxed.
