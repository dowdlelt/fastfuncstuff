# macOS daemon beta

Start with `ffs_daemon start`. The client picks a route automatically. Use
`ffs_daemon status` to see the number of accepted requests, planned single-use
jobs and total workers recycled (including failures and idle shrinkage).
Use `FFS_DAEMON=0` for a fresh interpreter. Restart after a pull or reinstall.

This is an initial source review of the 109 daemon registry entries. It does
not establish numerical parity. The Linux fork server has its own lifecycle
and does not consult [this policy](../fastfuncstuff/_daemon_policy.py).

## Reuse after success (37)

These are the first candidates for reuse. The paths reviewed primarily work
on data passed to that invocation. Local numerical caches or an explicitly
scoped thread pool need not retain the input across calls.

| Work | Commands |
| --- | --- |
| Headers, design and timing files | `ffs_info`, `ffs_build_design`, `ffs_util_eventcheck`, `ffs_util_physio2bids` |
| Image and mask operations | `ffs_util_autobox`, `ffs_util_automask`, `ffs_util_blur`, `ffs_util_complex`, `ffs_util_mp2rage_denoise`, `ffs_util_resample` |
| Field maps, phase and echoes | `ffs_megre`, `ffs_phase_unwrap`, `ffs_phasedrift`, `ffs_t2smap`, `ffs_util_b0fmap`, `ffs_util_convert_medic`, `ffs_util_shiftcorr` |
| Apply transforms and measure alignment | `ffs_nwarp`, `ffs_util_cost`, `ffs_util_warpqc` |
| Filtering and time series | `ffs_z_pcpatch`, `ffs_z_sauna`, `ffs_slicetime`, `ffs_util_outcount`, `ffs_util_spikehunt`, `ffs_util_tproject` |
| Statistics | `ffs_util_fwhm`, `ffs_util_gmm`, `ffs_util_localstat`, `ffs_util_noiseceiling`, `ffs_util_tcorr`, `ffs_util_updatedof` |
| Model fitting | `ffs_reml` |
| Surface operations | `ffs_util_blursurf`, `ffs_util_surf2layers`, `ffs_util_surf2vox`, `ffs_util_surfmask` |

Workers clear cached AFNI space and reference geometry, reset memory settings
and the REML `-afni_mode` switch, end the linear algebra lane threads, and
restore Torch thread count and float32 matmul precision. A failure,
unexpected surviving Python thread, loaded pyplot or excessive retained RSS
overrides reuse. Before RSS does, the worker asks macOS to take back freed memory. For example, requesting plots from spikehunt can retire a worker.

## Consume a warm worker (66)

These commands can take an idle interpreter that previously completed an
approved reusable job. The interpreter exits after this job, even on success.
Its replacement starts loading when the job starts, so the next command waits for
imports only if the job was shorter than they are or memory is short. This protects
subsequent jobs from state left by these tools. Use a cold launch when the current job itself
requires a pristine interpreter.

The table groups tools by what to check before promoting them. Some are here
because of an observed state change, others because optional code paths still
need testing. New tools default to this group.

| What to check | Commands |
| --- | --- |
| User expressions can change NumPy state. A batch can include expressions without an explicit `-expr` on the command line. | `ffs_util_3dmath` |
| Registration, iterative solvers and retained grids. Alternate shapes and devices. Check precision and compile settings. | `ffs_allineate`, `ffs_bbr`, `ffs_blipflip`, `ffs_formwarp`, `ffs_locomoco`, `ffs_moco`, `ffs_optiwarp`, `ffs_z_otalign`, `ffs_qwarp`, `ffs_rbr`, `ffs_z_spherewarp`, `ffs_tunewarp` |
| Decomposition, training and denoising. ICA and blind denoising explicitly call `torch.manual_seed`. Check repeated fits and random streams. | `ffs_z_blind_denoise`, `ffs_z_complex_me`, `ffs_decompose`, `ffs_z_denoisatorial`, `ffs_denoise`, `ffs_ica`, `ffs_micare`, `ffs_nordic`, `ffs_util_pcwarp` |
| Simulation, inference and resampling. Compare fixed seeds and batch sizes, then check an unrelated subsequent job. | `ffs_clustsim`, `ffs_group`, `ffs_motsim`, `ffs_perm`, `ffs_simulate`, `ffs_synthbench`, `ffs_z_waves` |
| Model fitting and multi-stage workflows. Exercise optional model specifications, plots, caches and calls into other CLIs. | `ffs_deconvolve`, `ffs_fitbasis`, `ffs_hrfopt`, `ffs_hrftdv`, `ffs_librarian`, `ffs_z_pathfinder`, `ffs_ridge`, `ffs_single`, `ffs_z_tps`, `ffs_util_concalc`, `ffs_varpart`, `ffs_xval_r2` |
| Connectivity, dynamics and topography. Exercise optional fits, worker pools and visualizations. | `ffs_bsds`, `ffs_connfield`, `ffs_dynaica`, `ffs_fc`, `ffs_gradients`, `ffs_plexica`, `ffs_pyrf` |
| Laminar analysis. Inspect nested process pools, thread limits and model state. | `ffs_laminar`, `ffs_z_laminar_sbi`, `ffs_z_laminar_tdv`, `ffs_laminascope` |
| Subject-specific inputs and external dependencies. In particular, reface caches a loaded reference by path. Try replacing a file at the same path. | `ffs_medic`, `ffs_phasereg`, `ffs_physio`, `ffs_segment`, `ffs_util_presurf`, `ffs_util_headscans`, `ffs_util_fsmend`, `ffs_util_extwarp`, `ffs_util_reface`, `ffs_veinmask` |
| Plotting and reports. Check rendering backends, style changes and retained figures. | `ffs_hrftdv_plot`, `ffs_qc_report`, `ffs_qc_stack`, `ffs_qc_table`, `ffs_spatial_xcorr`, `ffs_util_prfplot`, `ffs_util_surfplot` |
| Surface placement | `ffs_surffast`, `ffs_util_placesurf` |

## Run normally (6)

- `ffs_autoproc`, `ffs_benchmark` and `ffs_demo` coordinate other tools. Their children can still use a daemon.
- `ffs_profile` needs a normal process for profiling. `ffs_completion` inspects entry points. `ffs_util_config` asks questions in the terminal. `ffs_design_spec` stays outside the pool while the design workflows are reviewed.

Also bypass the pool for audits, incompatible import settings and explicit
`cpu,N` overrides. The registration commands that support `-deterministic`
may replace the interpreter via exec. Those invocations run normally, as do
`ffs_denoise` and `ffs_hrfopt` with `-selection_spec`, which register
temporary directory cleanup at interpreter exit.

The separately excluded GUI and management commands remain outside this
inventory. These are `pyr`, `pyrsos`, `ffs_viewer`, `ffs_dataviz`,
`ffs_bigbench` and `ffs_daemon`.

## Validation before expanding reuse

Run `python -m unittest tests.test_daemon_pool` for the small protocol suite.
On an idle Metal-capable Mac with the project environment active, run
`FFS_TEST_METAL=1 python -m unittest tests.test_daemon_pool.PoolTests.test_uncached_metal`.
It compiles two uniquely named kernels in one worker. Then run the real-tool
parity suite in `tests/test_daemon.py` and compare cold and warm blur outputs.

For each promotion, compare cold A and B against A–B–A and B–A–B on a single
worker. Confirm the PID stays the same, including when inputs share geometry
but have different template metadata. Compare arrays, headers, warnings and
exit status. Check open files, memory and thread counts across repeated calls.
