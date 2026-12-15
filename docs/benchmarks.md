# Benchmarks and validation

How ffs is checked against reference tools (AFNI, FSL, ANTs, GLMsingle, ...), and how to run the benchmark host sets.

Run `ffs_benchmark -help` to see the available reference comparisons. Use
`ffs_benchmark -download` to fetch the OpenNeuro datasets over anonymous AWS S3.
See the [benchmark prerequisites](../INSTALL.md#requirements-and-environment), the
[pRF validation](prf_validation.md), the [physio validation](physio.md), and
[motion-correction accuracy](moco.md).

### Running exported host sets

Use `ffs_bigbench` on one or more exported folders, each with its own
`worklist.sqlite` and `manifests/`. The queue follows the order of the folders
and the checks in each export. A list after `-checks` overrides the check order.

```bash
ffs_bigbench set-A set-B -plan
ffs_bigbench set-A set-B -device cpu -workers 0 -threads 4 -until 08:00
ffs_bigbench set-A -device cuda -checks warp_mni -sides ffs -max_units 1
ffs_bigbench set-A set-B -watch
```

The live table shows each check's counts, active workers, oldest running unit
and estimated time to clear its queue. Each check writes a timestamped log in
its folder. Add `-plan` to preview the worker commands. The CPU pool starts in
parallel under the existing core, quota and RAM limits. CUDA and MPS use one
worker. A bounded run uses one worker and shares the unit limit across folders.
`-sides ffs` skips slow references on checks that support it. The optional
FireANTs CUDA comparison still runs for MNI.

A deadline or the first Ctrl-C stops new claims and lets active fits finish
before packaging. A second Ctrl-C forces an exit and can leave running claims.
Keep AFNI work paths free of spaces. Some AFNI programs split them internally
even when the launcher quotes the command correctly. Rerunning the
command picks up pending work. Use `-retry_failed` to requeue failures. After
an interruption, verify all old workers exited before using `-reset_running`.
A queue lock guards against concurrent BigBench launches on the same folders.
Independent Bash runners do not take that lock.

The launcher writes a sibling submit folder for each set it worked on and
prints the path to sync. Use `-no_submit` to skip packaging. Sync and ingest
are separate steps. The worker respects `FFS_BENCH_RAM_GB`, `FFS_BENCH_CACHE_GB`
and `FFS_BENCH_DISK_RESERVE_GB`.
