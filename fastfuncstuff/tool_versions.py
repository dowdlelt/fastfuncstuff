"""Each ffs tool's results version: MAJOR.MINOR.PATCH, bumped by what a change does to
its numbers, not by which files it touched.

- MAJOR: the same command line gives different results on purpose (a new default, an
  algorithm change, a bug fix that moves numbers). Benchmark runs of the old major go
  stale and rerun.
- MINOR: new options or outputs; results of existing command lines unchanged.
- PATCH: refactors, speed-ups, fixes outside what the benchmark exercises.

Only a MAJOR bump ages benchmark results, so a shared-module cleanup never has to be
avoided for fear of staling other tools. The import graph still flags changed code as
*unverified* until ``ffs_benchmark``'s ``work -revalidate`` reruns a sample and confirms
the numbers held; one that did not means a MAJOR bump was missed (wiki: Tool versions).
"""

from __future__ import annotations

TOOL_VERSIONS: dict[str, str] = {
    "ffs_allineate": "5.12.1",  # 5.12.1: a helper moved to utils.py, same results; 5.12.0: -final bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; 5.11.3: -cost auto compares its fits on the device: three fits of a 1 mm base 3.4 -> 0.01 s on CUDA and 0.3 s on the CPU, same scores (a base with unequal voxels now blurs each axis by its own size); 5.11.2: on a Mac GPU a high-order -final runs in one Metal pass and memory is not re-counted every volume: -1Dmatrix_apply on 100 volumes 6.5 -> 2.1 s (7th digit); 5.11.1: a Mac GPU runs the CPU's search (same fits from starts up to 18 degrees and 17 mm away, up to 1.4x faster); the weight image's clip level is AFNI's 3dClipLevel exactly (ours counted the top histogram bin): the weight's rim moves by a few voxels on most whole-head T1w scans, which redraws the match points, and fits move 0.2-0.9 mm there, as with another seed; stripped T1s, as the bench has them, do not move; 5.11.0: -cost auto takes a strong lpc fit without trying lpa, the headers get no vote when lpc and lpa agree, and a source covering part of the base has no overlap term (more scans aligned, about half the time); lpc and lpa themselves unchanged, so not a MAJOR: the bench ages auto alone (ReportSpec.since_arm); 5.10.3: on a Mac GPU up to 2.6x faster (each call on the device that wins it, a one-pass gradient and overlap term) with fits moving about as on inputs 2e-7 apart; on every CPU the weight image 7x faster at 1 mm, same fits; poses scored in slices, 4 GB less memory in a T1 -> T1 coarse search on a GPU; 5.10.2: lpa/lpc fits 2-3.4x faster on CUDA and 2.3x on the CPU (one pass over the points for the score and its gradient, the search's own arithmetic on the CPU on every device); a fit moves by thousandths of a mm; on CUDA the search now draws the CPU's random numbers, so a scan that was hard to fit can land elsewhere; 5.10.1: a base thinner than half the source (a slab, against a whole brain) is searched over the source's extent, not a third of the slab (4 of 64 run pairs on the bench were 9 mm off, now 0.2; all other pairs unchanged); 5.10.0: -final omoms3/omoms5; -final cubic writes cubic (it wrote linear; the default, wsinc5, is unchanged, only the old crossalign stage asked for cubic, no worklist check); on the CPU, wsinc5 2x and cubic 4x faster (6th digit); 5.9.0: -engine synthmorph; 5.8.0: -engine 3dAllineate/niimath/fireants, -batch_jobs; 5.7.2: on a Mac GPU, lpa/lpc fits 2-4x faster (one-pass Metal scoring, search state on the CPU; same fits); refits on one base reuse its autoweight; 5.7.1: CPU lpa/lpc scoring 1.7x faster, 0.8 s less start-up (same fits); 5.7.0: -source_sampling auto (native within 7 degrees of the base grid); 5.6.3: auto + flipdrop keeps the headers only when every fit left them; 5.6.2: -source_sampling native also spreads its points off the voxel grid, and acts on same-grid pairs; 5.6.1: auto + flipdrop keeps a lpa fit that correlates strongly where lpc does not, without a vote; 5.6.0: -source_sampling native (the final lpc/lpa refinement reads the source's own voxels); 5.5.5: auto + flipdrop sets lpa aside when its two lpc fits agree; 5.5.4: sampled costs free their volumes at once (no number change); 5.5.3: auto + flipdrop also fits lpc flipped when lpa beats it on edges; 5.5.2: a slab's cut faces are not outline for -lpc_edge on the source-sampled rung; 5.5.1: -lpc_edge also acts on the source-sampled slab refinement of -cost auto; 5.5.0: -ov_partial keep/off (the overlap term on a partial-FoV source); 5.4.0: -lpc_edge flipdrop (flip while searching, drop on the final rung); 5.3.1: -base_mask follows the fit onto a coarser work grid (EPI to T1 used to raise); 5.3.0: -lpc_edge keep/drop/flip (lpc on the brain-outline bloks); 5.2.0: -widen_at_bound (refit at 1.5x range when a rotation is pinned at the bound); 5.1.0: -onepass/-superfast refine with COBYQA plus 3dAllineate's restart (-optimizer cobyqa); sub-1.5-voxel same-grid cmass no longer pre-resampled under -onepass; 5.0.1: faster wsinc5 resampling (CPU unrolled rows, CUDA paired planes); 5.0: -cost auto fits lpc and lpa, keeps the header pose, chooses by edge agreement
    "ffs_autoproc": "2.3.0",  # 2.3.0: synthmorph as -lin_backend, -nl_backend, -mni_use and -anat_backend; 2.2.0: -moco_backend, -lin_backend, -micare_backend, external -nl_backend; -jobs (CPU stages side by side, auto); 2.1.1: templates also from ffs_util_config. 2.1: -physio_opts. 2.0: adaptive recipes (default standard), gzip intermediates, optiwarp_demons nonlinear backend; -config, -show_plan, -micare/-hrfopt/-denoise/-rest_analysis. 1.1: -use_daemon
    "ffs_bbr": "2.0.0",  # 2.0: transform rigid/affine in mm on anisotropic EPI voxels
    "ffs_benchmark": "1.0.0",
    "ffs_bigbench": "1.2.0",  # 1.2: -endless; 1.1: -warm
    "ffs_blipflip": "3.0.3",  # 3.0.3: the CPU solve 2-3x faster (coefficients expanded along x first, the penalty as bands); fields differ as two runs on inputs 2e-7 apart do; 3.0.2: fused CG scratch zeroed (stale NaN crashed EPYC); 3.0.1: fused CG / Kronecker penalty (field r=0.99999988); 3.0: estmov motion rigid in mm (centre pivot) on anisotropic voxels
    "ffs_bsds": "1.0.0",
    "ffs_build_design": "1.0.0",
    "ffs_clustsim": "1.0.3",  # 1.0.3: the CPU takes 1 GB a batch, not half the free memory (95 -> 1.5 GB), and is 25% faster; 1.0.2: fused CPU extent nulls
    "ffs_completion": "1.0.0",
    "ffs_connfield": "1.0.0",
    "ffs_dataviz": "1.0.0",
    "ffs_decompose": "2.0.0",  # 2.0: short-run noise PCs (ffs_denoise 4.0)
    "ffs_deconvolve": "3.0.0",  # 3.0.0: betas solved from a float64 solve matrix: crowded TENT/FIR designs were up to 9% off (23% of bench runs over 1%), now exact to 1e-5; 1.0.1: LORO -cv_metric corr/corr2/sse scored as COD; 2.0: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_denoise": "5.0.3",  # 5.0.3: no TF32 on CUDA: same speed, closer to the CPU; betas from a float64 solve matrix; 5.0.2: beta scoring sized from free memory, a series too big to filter on the card is filtered on the host, leave-one-run-out PC chunks follow one run, not the series (was 2x under with -clean_reference); 5.0.1: -cv_blur stays on the device (30x on CUDA, 3x CPU). 5.0: -save_model_fit betas no longer bent by zero-padded nuisance columns (fit_glm orthogonalization), no duplicate global polynomials, padding not counted in the dof; -selection_spec, per-run -ortvec_run blocks unpadded. 4.0.4: stream single-trial PC scoring in voxel batches
    "ffs_design_spec": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_dynaica": "1.0.1",  # 1.0.1: task-FC via the shared ffs_fc path; outputs named _taskfc_<A>_vs_<B>
    "ffs_fc": "1.1.2",  # 1.1.2: run-scoped nuisance assembled unpadded (identical cleaner). 1.1.1: guard nuisance SVD on long censored passbands. 1.1.0: -events task-weighted FC matrices & within-subject permutation contrasts
    "ffs_fitbasis": "2.0.2",  # 2.0.2: no TF32 on CUDA: same speed, closer to the CPU; 2.0.1: ridge and LSS chunks sized from measured memory (ridge was up to 10x under); 2.0.0: fractional ridge rank fix
    "ffs_formwarp": "4.0.0",  # 4.0.0: -style ants reproduces antsRegistration to rounding, step for step (0.08 -> 0.000 mm on a NIREP pair; on the CPU 41 of 49 settings tried are within 0.001 mm and mutual information is about as close as ANTs is to itself; the last bits were ITK's blur, its edge gradient, its flat-window threshold and its stop rule), new -metric mi/demons, -pair, -winsorize, -hist_match, -axis_weight, and -metric mse now follows ANTs' force; voxels of uneven size shrink towards cubic and pull per mm, as in ANTs; -base_mask/-source_mask move with their images; a level may have 0 iterations; with -style ants a tilted scan's gradients and step lengths, and -axis_weight, follow the scanner's axes as ITK's do (0.03-0.14 -> 0.000 mm on a tilted EPI); new -update_knots/-total_knots, ANTs' BSplineSyN; a step is full length however faint the force: a floor of 1e-6 under it shortened them, and one hot voxel all but stopped a -metric mse fit; a GPU keeps an empty background exactly flat when the source rings below zero, as wsinc5-aligned scans do (0.3 mm from ANTs before); -final_interp bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; -style ants is now strictly ANTs and the default, -style ffs, adds our protection of a clipped field of view; -style legacy unchanged; the whole command on a 1 mm pair 7.7 -> 6.1 s on the CPU, 5.2 -> 2.9 s on Metal and 9.7 -> 9.2 s on CUDA; 3.2.0: -final_interp omoms3/omoms5; 3.1.0: voxel settings also take mm (-lpa_sigma 3mm, -shrink 8x4x2x1mm), plain numbers unchanged; 3.0.0: -automask reaches 4 mm past the brain edge (-automask_margin; 0 is the old mask), no change without -automask; 2.0.5: CPU sharp-kernel resampling ~4x faster (7th digit), CUDA smoothing 3x; 2.0.4: -noXdis/-noYdis/-noZdis hold for the inverse halves and the saved warp (they leaked under the compose rule); 2.0.3: help steers EPI-to-anat to ngf/mind, warns on -metric lpc (measured runaway); 2.0.2: support masks and SynConfig built by shared helpers (no number change); 2.0.1: faster wsinc5 resampling (CPU unrolled rows, CUDA paired planes); 2.0.0: exclude nonpositive local variances from LNCC
    "ffs_gradients": "1.1.1",  # 1.1.1: streamed products bounded in memory; 1.1.0: within-subject connectopic & gradient permutation testing
    "ffs_group": "1.0.1",  # 1.0.1: fused cluster and ETAC nulls
    "ffs_hrfopt": "3.0.3",  # 3.0.3: outputs saved without an extra copy (4.0 -> 2.4 copies in RAM), same numbers; 3.0.2: no TF32 on CUDA: same speed, closer to the CPU; betas from a float64 solve matrix; 3.0.1: -cv_blur stays on the device (30x on CUDA, 3x CPU). 3.0: full-data stats no longer bent by zero-padded -ortvec_run columns, nor charged dof for them; -selection_spec. 2.0.2: LORO -metric corr/corr2 scored as COD
    "ffs_hrftdv": "2.0.0",
    "ffs_hrftdv_plot": "1.0.0",
    "ffs_ica": "1.0.7",  # 1.0.7: a run with fewer than 3 components no longer dies at its summary line; 1.0.6: no longer fits its mixture one voxel at a time when memory is short; loading, smoothness and map writing 2-10x faster (26 -> 11 s on a 7T run, CUDA); 1.0.5: -do_blur 5x faster on CPU. 1.0.4: -do_blur 3.5x faster on CUDA. 1.0.3: InfoMax loop off Metal (5x), converged restarts leave the batch
    "ffs_info": "1.0.1",
    "ffs_laminar": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_laminascope": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_librarian": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_locomoco": "2.1.1",  # 2.1.1: the qwarp polish with -qwarp_optimizer adam (lpa, lpc) returns the best point it scored; 2.1.0: experimental -noise_guard and -holdout, off by default; 2.0.0: images stored with tiny values (brain below 100) get a real correction instead of almost none, all others unchanged; 1.1.4: 12 -> 6 copies of the run in RAM, same output; 1.1.3: fused scaled echo sampling in the multi-echo qwarp polish (CUDA); 1.1.2: multi-echo qwarp polish builds its normal equations from the shared qwarp ones; 1.1.1: 3-D and multi-echo flow solves batch frames on the GPU; 1.1.0: -pe_dir A B implies 3-D, -not_slicewise; 1.0.3: one transposing copy of the input series; 1.0.2: fused Lanczos-3 pulls, single-reference LK pyramid
    "ffs_medic": "1.0.1",  # 1.0.1: runs on warpkit 2; refuses echoes out of order
    "ffs_megre": "1.0.1",  # 1.0.1: runs the ROMEO set in ffs_util_config
    "ffs_moco": "2.3.0",  # 2.3.0: -final bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; 2.2.2: the brain mask 6-10x faster, same voxels; 2.2.1: a slab tilted almost exactly 45 degrees no longer stops the tool (two axes were read as the same one); the CPU resamples in bounded batches (5.3 -> 3.3 copies of the run in RAM) and its last digits no longer follow the thread count (5th digit); 2.2.0: -final omoms3/omoms5; 2.1.1: on the CPU, 64 and 128 square EPI shear 2x faster (6th digit); 2.1.0: -engine 3dvolreg/niimath (their estimate, our resampling), -batch_jobs; 2.0.0: each volume's overall brightness is fitted with its motion, as 3dvolreg does (0.12 -> 0.03 mm error on a slab 7% dimmer than its base); 1.0.3: reused warps in the two-pass fit, batched CPU blur, shear plan search and faster wsinc5; 1.0.1: -cost quad rigid in mm (default wls unchanged); 1.0.2: shear plan factored on CPU float64; CPU -tpattern uses the fused shear
    "ffs_motsim": "2.0.0",  # 2.0.0: its re-registration fits brightness with motion (ffs_moco 2.0)
    "ffs_nordic": "4.0.1",  # 4.0.1: the CPU works in bounded batches and the magnitude and phase are freed once the complex series exists: 6.5 -> 4.2 copies in RAM (output within 0.3% of the mean signal, under the CPU/CUDA difference); 4.0.0: g-factor values below 1 are kept (they were all replaced by the median, flattening the map wherever noise is lower than the dimmest voxel of volume 1); 3.0.4: the default patch size counts the noise volumes, as MATLAB does (changes only runs where they tip the rounding, 2 of 89 on the bench); the CPU g-factor pass sums and solves patches inside each core's cache (same maps to float32 rounding); 3.0.3: the phase filter stays on the card while there is room (5% faster, same output); 3.0.2: moving the series off a full card no longer makes a copy on it first; 3.0.1: a patch that is one component and nothing else no longer fails the CUDA solver; g-factor slices sized from free memory. 3.0.0: components at the noise threshold are told apart exactly (the steady brightness is taken out before the patch is squared, and no TF32): r with MATLAB .996 -> 1.000 on a 1649-volume run, and reruns agree; long runs no longer run out of memory first. 2.0.0: a phase filter kept in host RAM (series too big for the card, or -temporal-phase 3) no longer reads a copy still in flight; the phase filter's window sits on the same side of DC as MATLAB's (time-series r .93 -> .996 on ds006947) and empty voxels do not count in the g-factor's noise estimate; 1.0.4: real float32 magnitude path, tile-factored g-factor Gram (r=0.9999981); 1.0.3: auto device takes Metal on a Mac (was CPU). 1.0.2: Mac partial eigensolve (Accelerate heevr), pipelined; Linux/CUDA unchanged. 1.0.1: noise sigma on MPS
    "ffs_nwarp": "1.2.0",  # 1.2.0: -interp bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; -interp label, its GenericLabel, for an atlas; 1.1.2: on a Mac GPU the high-order kernels run in one Metal pass and memory is not re-counted every volume: 100 volumes at 1.5 mm 3.4 -> 1.9 s (7th digit); 1.1.1: the CPU works in bounded batches: 7.6 -> 3.5 copies of the run in RAM, same output; 1.1.0: -interp omoms3/omoms5; 1.0.4: on the CPU, a warp plus per-volume motion 3x faster end to end, wsinc5/heptic/quintic 2x and cubic 4x (6th digit); 1.0.3: on the CPU, sharp kernels ~9x and warp composition 6x faster (7th digit); 1.0.2: faster wsinc5 resampling (CPU unrolled rows, CUDA paired planes); 1.0.1: cached interior-tap slopes in the tissue-following sampler
    "ffs_optiwarp": "5.2.0",  # 5.2.0: -final_interp bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; 5.1.1: about twice as fast on the CPU, results to rounding; 5.1.0: -final_interp omoms3/omoms5; 5.0.0: samples past the image edge repeat it while fitting; dropping to 0 half a voxel out let rounding steer the fit (CPU and CUDA up to 7.5 mm apart) and made demons bounce; 4.1.0: voxel settings also take mm (-total_sigma 1mm, -shrink 4x2x1mm), plain numbers unchanged; 4.0.0: a step at the size cap always takes the same number of squarings, where rounding used to choose, so CPU and Metal warps agree; 3.0.1: on Metal, hs 2.3x faster (6th digit); 3.0.0: -automask reaches 4 mm past the brain edge (-automask_margin; 0 is the old mask), no change without -automask; 2.0.4: on the CPU, Horn-Schunck and Lucas-Kanade solves 2-3x, image warping 11x and warp composition 6x faster; on CUDA, hs 2.6x and the other forces ~1.4x (7th digit); anti-fold retries redo only the patch they changed, sharp resampling ~4x (7th digit); 2.0.3: its formwarp pass honours -noXdis etc. in every field; 2.0.2: support masks built by the shared warp_support (no number change); 2.0.1: faster wsinc5 resampling (CPU unrolled rows, CUDA paired planes); 2.0.0: -allineate uses the 3.0 search
    "ffs_perm": "1.0.1",  # 1.0.1: fused cluster nulls
    "ffs_phase_unwrap": "1.0.1",  # 1.0.1: runs on warpkit 2
    "ffs_phasedrift": "1.0.0",
    "ffs_phasereg": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_physio": "1.1.0",  # MRI waveforms, respiratory weighting and cardiac smoothing
    "ffs_plexica": "1.0.1",  # 1.0.1: runs on MPS (float64 eigvecs were moved before the downcast)
    "ffs_profile": "1.0.0",
    "ffs_pyrf": "7.0.1",  # 7.0.1: fused CPU kernel for the float64 polish of graded stimuli, one computation for runs repeating a stimulus, one HRF step for all runs on Metal (210 -> 65 s on ds004496; differs from 7.0.0 by rounding). 7.0: -screen on multi-run data no longer projects spurious directions from the zero-padded nuisance of held-out runs (moves which voxels pass the screen). 6.0.1: numba interval drives for the CPU float64 polish (2-3x faster). 6.0: sigma floor 0.5 px (was 1e-3: collapsed fits). 5.0: CPU float64 polish and prediction on Metal. 4.0: low-rank aperture frames, tail-prediction energy floor, derivative-free final scoring; 3.0: short-run noise PCs (ffs_denoise 4.0)
    "ffs_qc_report": "1.0.0",
    "ffs_qc_stack": "1.0.0",
    "ffs_qc_table": "1.0.0",
    "ffs_qwarp": "3.4.0",  # 3.4.0: -qwarp_recipe afni follows 3dQwarp's own cost (its weight image, clip, penalty total, patch order and whole-brain lpa/lpc) and scores 3dQwarp's own warps as 3dQwarp does to 4-5 digits: over 12 brain pairs 2.06 -> 1.42 mm from 3dQwarp's warp, which is 1.00 mm from itself on an input changed in the 7th digit, 1.6x faster on CUDA and 2.7x on the CPU; on unsmoothed EPIs its steps use the slope of the linear interpolation itself, and the padding follows the largest cluster, so scores and held-out errors match 3dQwarp's there too (10.23 against 10.30% over 15 pairs); the bench ages that recipe alone (ReportSpec.since_arm); new -qwarp_recipe anat, 3dQwarp's method with an eighth of the penalty, for T1 to T1 (Dice .552 -> .565 on 24 pairs); new -noneg, -Qfinal, -Qonly, -superhard, -workhard with levels, -gn_target, -penalty_carry; -iniwarp is carried into the padding instead of cut to zero there; an Adam polish (-optimizer hybrid/adam, -lpc) returns the best point it scored, not the one a step past it; the default recipe moves only as far as rounding moves it, same Dice; 3.3.2: the weight image's clip level is AFNI's 3dClipLevel exactly (ours counted the top histogram bin): the weight's rim moves by a few voxels on most whole-head T1w scans, and with it the work box and -incor_afni; 3.3.1: the weight image 7x faster at 1 mm on the CPU (same bytes), and always built there on a Mac (6th digit); 3.3.0: -final omoms3/omoms5; 3.2.0: -minpatch, -blur, -maxdisp, -lpa_sigma and -cc_radius also take a length (25mm); 3.1.0: -coverage (missing data ignored and cross-filled) and -flatten (local-mean brightness), both off by default; 3.0.4: config built by its own function (no number change); 3.0.3: CPU sharp-kernel resampling ~4x faster (7th digit); 3.0.2: fused GN no longer overflows shared memory on a 64-column tile over 4096+ voxels; 3.0.1: faster wsinc5 resampling (CPU unrolled rows, CUDA paired planes); 3.0.0: -allineate uses the 3.0 search
    "ffs_rbr": "1.0.0",
    "ffs_reml": "2.4.2",  # 2.4.2: a plain design matrix without column labels no longer stops the run when the results are written; 2.4.1: the same noise search whatever memory is free. A long single run on little memory (2,247 volumes: under 7 GB free on the CPU, 11 on a GPU, twice that with -use_double) or -grid_batching took the best of all pairs instead: 8% of the voxels got another a, b and t moved by up to 3. Every other run is unchanged, and -grid_batching is 5x faster on the CPU (34 -> 6 s); 2.4.0: REML betas and t keep the digits a large baseline cost them in float32 (t off by 1e-4 to 4e-3 on ordinary runs and 0.02 on 2,247 volumes, now 5e-6 and 5e-4); 2.3.7: -afni_mode on the CPU solves inside the band it keeps (1249 -> 57 s and 10 -> 4.6 GB on 2,247 volumes), same a, b; 2.3.6: outputs saved without an extra copy, same numbers; 2.3.5: a Mac GPU request runs on the CPU, 1.4-4x faster there and float64 (betas r=1.0); 2.3.4: 1 s less start-up on CUDA; 2.3.3: local and tSNR -blur_to 6x faster on CUDA, 8-10x on CPU. 2.3.2: -do_blur 4-6x faster on CPU. 2.3.1: -do_blur 3.5x faster on CUDA. 2.3: -blur_kernel afni (3dmerge's blur), -clustsim_recipe afni (3dClustSim's field). 2.2: design_rank in fit QC. 2.0: voxels constant in every run written as 0 even under -no_guard; 2.1: late events dropped with a warning; 2.1.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range); 2.1.2: O(T) semiseparable ARMA(1,1) whitener outside -afni_mode
    "ffs_ridge": "4.0.3",  # 4.0.3: no TF32 on CUDA: same speed, closer to the CPU; 4.0.2: larger leave-one-run-out chunks: no per-fraction timeseries is held; 4.0.1: run-scoped nuisance assembled unpadded. 4.0.0: truncate numerical null directions in fractional ridge
    "ffs_single": "4.0.4",  # 4.0.4: outputs saved without an extra copy (4.2 -> 2.8 copies in RAM), same numbers; 4.0.3: no TF32 on CUDA: same speed, closer to the CPU; betas from a float64 solve matrix; 4.0.2: beta scoring sized from free memory; 4.0.1: bounded PC scoring in ffs_denoise
    "ffs_segment": "2.1.6",  # 2.1.6: neighbour smoothing skips voxels that have settled (same maps); 2.1.5: warp solver stops once converged, cleanup works in a box around the brain (same maps up to rounding); 2.1.4: bias field summed along the sample lattice (same maps up to rounding); 2.1.3: template alignment blurs its histogram with a matrix product (same outputs); 2.1.2: no TF32 on CUDA: same speed, closer to the CPU; 2.1.1: full-resolution pass sized from measured memory (was up to 2.9x under); 2.1: -tpm defaults to the configured one. 2.0: fused EM/PCG/warp prior (tissue maps r>=0.99993, warp <=0.0046 mm)
    "ffs_simulate": "1.0.2",  # 1.0.2: the REML power check searches the noise model as ffs_reml does also when a long run's grid does not fit in memory; 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_slicetime": "1.0.2",  # 1.0.2: a text -tpattern may hold its times on one line; 1.0.1: detrend slope as a centred matvec (last-bit float32 change)
    "ffs_spatial_xcorr": "1.0.0",
    "ffs_micare": "1.0.0",  # 1.0.0: CUDA in full float32, not TF32: same components as tedana and the CPU (borderline ones flipped). 0.4: -engine tedana; -batch, -batch_jobs. 0.3: rejected.1D (rejected component time courses for the GLM). 0.2: robustica/melodic/infomax; FastICA in float64 where the device has it
    "ffs_synthbench": "1.5.0",  # 1.5: -nudge (is a case steady or a coin flip), -against and -compare (what a change gained and lost); 1.4.2: headers rounded as a NIfTI file rounds them, so a case and its saved files fit alike; 1.4.1: lengths in mm in a warp arm (-automask_margin) use the pair's voxel size, not 1 mm; 1.4: moco suite (distortion that travels with the head, false change left after correction), qwarp, *_mess presets (every nuisance mixed), blur, distortion and coverage in warps, -paired; 1.3: -distort, -dropout (EPI susceptibility distortion, scaled to the in-brain peak); 1.2: -contrast epi:f flattens the EPI tissue levels (real EPI means are flat); 1.1: head parents (_c1.._c6), -base_noise, -base_strip (generator 4); 1.0: brain mask never from a _seg label map (generator 2); 0.1: allineate and warp suites
    "ffs_t2smap": "1.0.3",  # 1.0.3: echoes gathered one at a time: 3.1 -> 2.5 copies in RAM, same numbers; 1.0.2: curvefit chunks sized from measured memory (was 3x under); 1.0.1: all-timepoint loglin fit from the mean of logs (same math, E not E*T obs)
    "ffs_tunewarp": "5.0.1",  # 5.0.1: the weight image's clip level is AFNI's 3dClipLevel exactly (ours counted the top histogram bin): the weight's rim moves by a few voxels on most whole-head T1w scans; 5.0.0: datasets_T1 searches more optiwarp knobs (match_sigma, max_step, hs_iters, lk, gradient) on ladders narrowed by the first study; 4.0.0: optiwarp 5.0; 3.1.1: datasets_T1 runs the flow tools on their own default metric (cc), label codes above 255 survive; 3.1.0: several -cohort datasets, -search spread, leave-one-dataset-out (-lodo), HD95, sealed cohorts; the affine-only row reads native labels through the affine; 3.0.0: optiwarp 4.0 steps; 2.0.1: its CPU fits and sharp resampling are faster (allineate 5.7.1); 2.0.0: allineate 3.0 search
    "ffs_util_3dmath": "1.0.0",
    "ffs_util_autobox": "1.0.1",  # 1.0.1: the clip level is AFNI's exactly: the box equals 3dAutobox's on 62 of 62 real scans (was 59, one 30 voxels off)
    "ffs_util_automask": "1.0.0",
    "ffs_util_b0fmap": "3.0.2",  # 3.0.2: runs the ROMEO set in ffs_util_config; 3.0.1: its CPU fits and sharp resampling are faster (allineate 5.7.1); 3.0.0: allineate 3.0 search
    "ffs_util_blursurf": "1.0.1",  # 1.0.1: faster direct solver, same result up to rounding
    "ffs_util_complex": "1.0.0",
    "ffs_util_concalc": "1.0.0",
    "ffs_util_convert_medic": "1.0.1",  # 1.0.1: says that -displacement_map signs changed in warpkit 1.4.1
    "ffs_util_cost": "1.0.1",  # 1.0.1: the weight image's clip level is AFNI's 3dClipLevel exactly (ours counted the top histogram bin): the weight's rim moves by a few voxels on most whole-head T1w scans
    "ffs_util_eventcheck": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_util_extwarp": "0.2.0",  # 0.2.0: -engine synthmorph. FireANTs, SynthMorph, 3dQwarp or ANTs behind our warp-tool flags
    "ffs_util_fsmend": "0.2.1",  # 0.2.1: four times faster, same surfaces; 0.2.0: -inv2; noise no longer passes for dura; half the white places dropped
    "ffs_util_fwhm": "1.1.0",  # 1.1: -acf_curve writes the empirical ACF (3dFWHMx -acf's columns)
    "ffs_util_gmm": "1.0.0",
    "ffs_util_headscans": "2.0.0",  # 2.0.0: repeats of one scan with voxels under 0.9 mm are fitted on averaged voxels; an MP2RAGE's INV2 evened in a fifth of the time; its T1 is 1% different, smoothly
    "ffs_util_localstat": "2.1.1",  # 2.1: -global_signal check (report default, opt-in remove); 2.1.1: -stat ACF on the CPU on a Mac
    "ffs_util_mp2rage_denoise": "1.0.0",
    "ffs_util_noiseceiling": "1.0.0",
    "ffs_util_outcount": "1.0.1",  # 1.0.1: CPU fit solved voxel by voxel (57-130 -> 15 s on a 7T run, same counts)
    "ffs_util_pcwarp": "1.0.0",
    "ffs_util_physio2bids": "1.0.0",
    "ffs_util_presurf": "1.1.0",  # 1.1: -tpm defaults to the configured one
    "ffs_util_config": "1.0.0",
    "ffs_util_prfplot": "1.0.0",
    "ffs_util_reface": "2.0.1",  # 2.0.1: its CPU fits and sharp resampling are faster (allineate 5.7.1); 2.0.0: allineate 3.0 search
    "ffs_util_resample": "1.2.0",  # 1.2.0: -rmode bspline3/bspline5/lanczos/hamming/welch/cosine/blackman, antsApplyTransforms' kernels; -rmode label, its GenericLabel, for an atlas; 1.1.0: -rmode omoms3/omoms5; 1.0.1: parallel grids resample in three 1-D passes (CPU 23x, CUDA 2x, 7th digit)
    "ffs_util_shiftcorr": "1.0.0",
    "ffs_util_spikehunt": "1.0.0",
    "ffs_util_surf2layers": "1.0.0",
    "ffs_util_placesurf": "4.0.1",  # 4.0.1: same surface in every run on a GPU; 4.0.0: pial looks again, further, where it stopped short; 3.2.0: pial without -stats measures beside the white; 3.1.0: -even_along
    "ffs_surffast": "0.12.0",  # 0.12.0: cortex no longer ends where the voxel outside has no label, which left out up to 2900 mm2 of a side, mostly cingulate and isthmus; the pial and the region tables change there; 0.11.0: -qc_plots and -movie; 0.10.0: the same scan gives the same files in every run on one device (CUDA and CPU; the two still differ a little from each other); the sphere is laid out from the starting mesh, so labels change by a few tenths of a point; 0.9.1: volumes written side by side (same files); 0.9.0: repeats of one scan with voxels under 0.9 mm are fitted on averaged voxels; an MP2RAGE's INV2 evened in a fifth of the time (T1 1% different, smoothly); 0.8.0: inferior horns of the ventricles named; tissue and labels worked out only in a box round the brain (same up to a few voxels of label), head found four times faster (same mask), air around the head left out of the brightness fit; 0.7.0: also writes ribbon, aseg, aparc+aseg, wmparc, talairach.xfm and the volume tables (surfaces unchanged); 0.6.0: repeats of the T1, a T2 or an MP2RAGE; with a T2 or INV2 the pial surface is taken out of dura (one T1: same as before); 0.5.1: white and pial placed in 60% of the time on the CPU (same surfaces up to rounding); 0.5.0: thin threads along vessels taken off the starting mesh; 0.4.0: recognises scans without a skull and aligns them by their outline; 0.3.5: alignment another 10% faster; 0.3.4: alignment 10-20% faster, labels within 0.3 points; 0.3.3: spikes cut off the starting mesh in compiled code, a few cut in another order; 0.3.2: arteries searched again only near the cuts; 0.3.1: tissue, labels and first mesh faster, same results; 0.3.0: handles found four times faster, 1-2% of them cut a little differently; 0.2.2: atlas labels carried over in one pass (same labels up to rounding); 0.2.1: segmentation a quarter faster on the CPU; 0.2.0: sound sphere layouts from any start; no collapsed or crossing triangles in the starting mesh; faster segmentation, same labels up to rounding
    "ffs_util_surfmask": "1.0.0",
    "ffs_util_surf2vox": "1.0.0",
    "ffs_util_surfplot": "1.0.0",
    "ffs_util_tcorr": "1.0.0",
    "ffs_util_blur": "2.0.2",  # 2.0.2: the CPU blurs in slabs: 3.3 -> 2.4 copies of the run in RAM, same output; 2.0.1: masked blur on a Mac GPU in one Metal pass a step (30 -> 0.8 s on a 7T run; 7th digit). 2.0: whole-grid edges reflect as AFNI 26.3 (4b677d3c). 1.0.1: whole-grid blur 6-9x faster on CPU. 1.0: 3dmerge -1blur_fwhm and 3dBlurInMask parity
    "ffs_util_tproject": "2.0.1",  # 2.0.1: run-scoped nuisance assembled unpadded (identical output). 2.0: reject silent non-orthogonal nuisance SVD results. 1.1: -recipe afni (damped psinv parity); 1.1.1: SVD fallback
    "ffs_util_updatedof": "1.0.0",
    "ffs_util_warpqc": "1.0.0",
    "ffs_varpart": "1.0.2",  # 1.0.2: designs with many repeats no longer need twice the planned memory; 1.0.1: chunks sized from measured memory (was 7-9x under)
    "ffs_veinmask": "1.0.0",
    "ffs_viewer": "1.2.0",
    "ffs_xval_r2": "1.0.1",  # 1.0.1: LORO -metric corr/corr2 scored as COD
    "ffs_z_blind_denoise": "1.0.2",  # 1.0.2: batch sized from measured memory (was 200x under); a memory-bound run trains on smaller batches; 1.0.1: create -out folder before training
    "ffs_z_complex_me": "1.1.1",  # 1.1.1: fit and unmixing chunks sized from measured memory (fit was 6-7x under); 1.1.0: BIDS sidecar TE discovery, phase auto-scaling, automask, surface projection
    "ffs_z_denoisatorial": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_z_laminar_sbi": "1.1.1",  # 1.1.1: column chunks sized from measured memory (was 29-79x under)
    "ffs_z_laminar_tdv": "1.0.0",
    "ffs_z_otalign": "1.0.0",
    "ffs_z_pathfinder": "3.0.0",  # 3.0: short-run noise PCs (ffs_denoise 4.0)
    "ffs_z_pcpatch": "1.0.0",
    "ffs_z_sauna": "2.0.0",  # 2.0.0: ffs_nordic 2.0's phase filter
    "ffs_z_spherewarp": "1.1.4",  # 1.1.4: same warp in every run on the CPU, whatever the threads; 1.1.3: distortion without frames in each plane, equal to rounding; 1.1.2: points located through a table, same triangles; 1.1.1: triangle inv/det via policy_linalg (CPU/CUDA unchanged)
    "ffs_z_tps": "1.0.1",  # 1.0.1: TENT/CSPLIN load no sample outside the window (3dDeconvolve's index range)
    "ffs_z_waves": "1.0.0",
}

# Runs recorded before versions existed (2026-12-06) count as 1.0.0.
LEGACY_VERSION = "1.0.0"


def tool_version(tool: str) -> str:
    return TOOL_VERSIONS.get(tool, "0.0.0")


def major(version: str | None) -> int:
    try:
        return int(str(version).split(".", 1)[0])
    except ValueError:
        return 0


def _cli_modules() -> dict[str, str]:
    """CLI module -> tool name, from the repo's pyproject (the benchmark runs from a checkout),
    else from the installed console scripts."""
    import tomllib
    from pathlib import Path

    pp = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if pp.is_file():
        scripts = tomllib.loads(pp.read_text()).get("project", {}).get("scripts", {})
        pairs = scripts.items()
    else:
        from importlib.metadata import entry_points

        pairs = ((e.name, e.value) for e in entry_points(group="console_scripts"))
    return {v.split(":")[0]: k for k, v in pairs if k.startswith("ffs_")}


def tools_of(modules: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """The ffs tools whose CLI module is among ``modules`` (a ReportSpec's ``code``)."""
    by_mod = _cli_modules()
    return tuple(dict.fromkeys(by_mod[m] for m in modules if m in by_mod))
