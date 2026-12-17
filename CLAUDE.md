# CLAUDE.md — fastfuncstuff working agreement

Project-wide guidance for Claude working in this repo. Personal preferences live in auto-memory; this file is what every contributor should expect to apply.

## What this codebase is

GPU-accelerated fMRI processing tools. Each `ffs_*` CLI is a thin wrapper over reusable primitives in `fastfuncstuff/{glm,design,processing,stats,io}`. The goal is to **match or beat established references** ([[AFNI]] / [[FSL]] / [[GLMsingle]] / [[GLMdenoise]] / [[NORDIC]]) for correctness while being substantially faster — thested with `ffs_benchmark`, and offering more features.

## GPU-first, CPU-respectable

CUDA is the primary target. Design every new algorithm so the hot path lives on the GPU, uses [[Memory module]] chunking, and avoids host↔device round-trips inside loops. **But CPU is a first-class fallback**: most users start there and many fMRI workflows live on CPU permanently. The expectation is **rough parity with the equivalent reference tool on CPU**, not "CPU is the slow path we don't care about". MPS is a supported default on Apple Silicon (torch >= 2.14): `get_device` picks it automatically, unimplemented ops fall back to the CPU via `PYTORCH_ENABLE_MPS_FALLBACK`, and the ops where Metal is broken or slower than Apple's CPU are routed off it by `utils.py:cpu_if_mps` against the measured table `utils.py:_MPS_CPU_OPS`. **Never hand-write `device.type == "mps"` to pick a device** — add a row to that table instead, and re-measure with `scripts/bench_mps_policy.py` after a torch upgrade. Dense solvers go through `fastfuncstuff/policy_linalg.py` (`plinalg.qr`, not `torch.linalg.qr`), enforced by `tests/test_mps_cast_order.py`: on a Mac the CPU beats Metal for all of them but batched `eigh`, and a batched SVD aborts in Metal's shader compiler. A tool that is float64 throughout passes `setup_device(spec, float64_only="ffs_x")`. Move to a device before casting to float64: `x.to(device).to(torch.float64)`, never in one call, because on an MPS tensor one call returns **zeros** (see [[MPS traps in torch 2.14]]). float64 is the one hard Metal limit and has its own routing (`linalg_device` / `accum_dtype`); `-device cpu` stays fully supported for guaranteed float64.

Practical rules:
- Honour the user's `-device` flag end-to-end. Never silently force CPU mid-pipeline.
- Write the CPU path even when slower, so users without a GPU aren't blocked.
- Long-running loops (voxel chunks, CV folds, per-trial saves) should show a `tqdm` bar with `leave=True` and `disable=` for trivial cases — silence on tiny workloads, visible progress on real ones, and a persistent final line that doubles as timing info.
- **Check MPS ops at real sizes.** Silent Metal failures sit at power-of-two thresholds that unit-test volumes never reach: a replicate/reflect/constant pad of a 5-D volume along depth alone is wrong from an in-plane size of 2**16 (a 256^3 brain), and it zeroed the autoweight without raising. Pad 5-D volumes through `utils.py:replicate_pad_3d`, compare any new MPS op with the CPU at sizes either side of 2**16 and 2**24, and re-run `scripts/audit_mps_vs_cpu.py` after a torch upgrade. See [[MPS traps in torch 2.14]].

The companion wiki at `../fmri_wiki/` (Obsidian-compatible) is the long-form knowledge base: papers, design rationale, principles, debugging stories. **Read `../fmri_wiki/index.md` first** when a question touches methodology or "why does it do X this way".

## Principles to apply

All of these are spelled out under `../fmri_wiki/principles/`. Don't re-derive them — link to the principle note. Highlights:
- [[Data Variety]] - fMRI data can span an enormous conceptual space. There could be no task (resting-state) or 1 to 100 to N tasks. The number of repeats per stimulus can vary from once to 1000s. TRs can span subsecond (0.1 even) to 3 or even 6 seconds. The number of voxels could be in the 100,000s or even millions. tSNR can go from 6 to 100s. 
- [[Code reuse]] — one flexible module everywhere; CLIs are thin (parse → validate → library → save). Before writing a new function, find the existing primitive and parametrise it.
- [[Block-diagonal nuisance]] — per-run nuisance lives in zero-padded block-diag columns. Use `glm/core.py:project_out_nuisance_per_run`; never roll your own. **Never combine `max_poly_degree=0` with block-diagonal nuisance** — rank-deficient, betas blow up.
- [[LORO cross-validation]] — held-out R² is the empirical referee. The most common bug is projecting polynomials from the *full* dataset before splitting; projection must be fold-local.
- [[Legendre polynomials]] — drift uses orthogonal polynomials via `design/matrices.py:construct_polynomial_matrix`, never raw monomials.
- [[Cost footprint anchoring]] — a sampled cost is only as good as where it samples. The blok cost draws its match points where the source's field of view sat at the *start* pose, so a fit that lands elsewhere (a thin slab started a few mm off) is judged where the data is not. `ffs_allineate -reanchor` rebuilds the footprint at the fitted pose and refits within the user's range (each pass searches half the last); it is not a far-start rescue. Never fix this with more trials or seeds (tried, no effect), and compare fits on one common yardstick, not each run's own cost. `-cost lpc` is for inverse contrast; same-contrast pairs (T1w, VASO, MP2RAGE) want `lpa`.
- [[Per-voxel optimization]] — when a hyperparameter is voxel-wise (ridge fraction, HRF index, ARMA(a,b)), fit it per voxel and save the parameter map as a diagnostic. A global value is a bad compromise everywhere.
- [[Fractional ridge]] — parametrise ridge by `frac ∈ [0, 1]` (fraction of OLS norm kept), evaluated via a single SVD pass across the grid. See `fastfuncstuff/glm/ridge.py:_fit_ridge_multiple_fracs`.
- [[Memory module]] — `fastfuncstuff/memory.py` is the single source of truth for chunk sizing. Every GPU-accelerated path must call `memory.py:estimate_chunk_size` (or a `bytes_per_voxel_*` planner); never hardcode. The 0.5 GPU safety factor compensates for PyTorch's caching allocator.
- [[Device management]] — all tensors in an operation share a device; create on-device (`torch.zeros(..., device=device)`), don't `.to()` after. For data too large for GPU, CPU stores and GPU computes via chunked streaming.
- **`-device` goes through one parser.** Register the flag with `cli_utils.py:add_device_arg` and resolve it with `cli_utils.py:setup_device` (which calls `parse_device_arg` + `configure_torch_backends`). Never `torch.device(args.device)` — bare torch rejects the documented `cuda,N` / `cpu,N` spec forms, so a hand-rolled parse silently drops the ability to pin a card or cap threads. Registration tools pass `tf32=REGISTRATION_TF32`.
- [[Float32 vs float64]] — default float32 (One consumer GPUs several times faster, half VRAM). Promote to float64 only for the numerically sensitive step (REML likelihood, Cholesky on near-singular matrices); cast back for storage.
- [[Data formats]] — `.nii.gz` with `use_pigz=True` for outputs (parallel gzip); `.nii.zst` for big intermediates read many times. **Shipped defaults are gzip, zst is opt-in:** a tool that picks formats for outside users (`ffs_autoproc`) defaults to `.nii.gz` everywhere and takes `-format zst` on request. Our own runs always pass it.
- [[Benchmark validation]] — `ffs_benchmark` is the correctness gate. Thresholds are documented per stage. **If a stage fails, investigate before lowering the threshold.**
- **Reference AFNI** — the AFNI on `PATH` cannot read `.nii.zst` (it reports `NO-DSET`). Use the locally built tree at `~/afni_binaries/afni/src/` by full path (`~/afni_binaries/afni/src/3dinfo dset.nii.zst`); the same directory holds the AFNI **C sources** (`3dAutobox.c`, `thd_automask.c`, …) — read them when checking a port instead of guessing.
- [[VRAM debugging]] — enable with `FFS_DEBUG_VRAM=1` (or `-debug_memory` on tools that wire it). The actual-vs-predicted peak ratio tells you whether the memory model is right.

## Testing

**Three tiers, by how often they run.** The suite is ~9,700 non-GPU tests and ~10–12 min end to end, which is far too slow to sit in an edit loop — so most testing is deliberately *not* the whole suite:

```bash
make test-file F=tests/test_foo.py   # ~5 s   — during iterative work
make test-fast                       # ~5.5 min (6-core Linux), ~2.6 min (14-core Mac) — once a change is finished
make test                            # 10–12 min — two or three times a week
```

1. **Iterating: run the touched file, nothing more.** `pytest tests/test_foo.py -n 0`. A typical file is ~5 s, of which **~3.9 s is the torch import** — `test_glm_core` is 29 tests in 0.82 s inside a 4.7 s invocation. Narrowing to a single test therefore buys almost nothing; the file is the right unit.
2. **Change finished: `make test-fast`** (`-m "not slow and not gpu"`), ~5.5 min.
3. **The full set, a couple of times a week:** plain `make test`. Not optional — the `slow` set rots when nothing exercises it, and that has already happened once: three stale tests surfaced the day it started running again, one of them failing because the code under test had *improved* past a tripwire.

Where the time actually goes, measured at `-n auto` (3594 core-seconds total): 67 tests (0.9%) hold 43% of it, while ~7000 tests under 0.2 s plus worker startup are 555 core-seconds — **a floor of ~1.6 min that no amount of marking can remove.** That is why the `slow` cut is at 10 s: it captures nearly all of the removable weight, and the next thresholds down pay 111 more marks for another 0.9 min. Re-measured 2026-12-03 on a 14-core Mac: 1453 core-s, 158 s wall, and 8335 tests under 0.2 s cost 165 core-s between them — deleting cheap tests is for clarity, never for speed.

**Marking criterion for `slow`: over ~10 s measured in the tier it will actually run in.** Put the cost in a comment next to the mark (`@pytest.mark.slow  # 27s`), and **re-measure after marking**, because the numbers move: much of the cost in the heavy files is a one-time per-process warm-up (compiled kernels, the session disk cache), charged to whichever test runs first. Marking that test hands its bill to its neighbour rather than deleting it — `test_laminar_cli`'s psf test is 1.3 s with its siblings and 42 s without them. Deselecting still won real time there (154 s → 51 s), but never trust a single test's duration across tiers. The laminar warm-up is ~15 s of `torch.compile` per process: the Taylor step's `torch.func.jvp` makes AOTAutograd bypass its cache, so every process re-traces it. Two fixes that do **not** work, both measured: pinning the laminar files to one xdist worker (`xdist_group` + `--dist loadgroup`) — the compile is slow from CPU contention, not repetition, and the group became the critical path (171 s → 192 s); and `TORCHINDUCTOR_COMPILE_THREADS=1` in the conftest, which serialised every compile (171 s → 206 s).

Per-module tests are colocated under `tests/`. Add a test for any new primitive — synthetic data is fine; we're verifying correctness, not benchmarking. The bar is "the test would have caught a real bug we hit", not coverage for its own sake. Tests that cannot fail usefully were pruned in 2026-12 and shouldn't come back: an output shape that only restates the input's, a dataclass whose fields read back what was assigned, and a formula or default copied from the implementation into the assertion (a change detector — it fails only on a deliberate edit). Test the property callers rely on instead: monotonicity, a known answer, a recovered parameter.

**Tests do not touch the GPU by default.** A `pytest -m gpu` marker is deselected via `addopts`, because test problems are tiny but still fall through `get_device()` onto CUDA — a routine test run then competes with whatever real fit is on the card. Mark any new test that lets a device default happen; pass `device=torch.device("cpu")` explicitly where the test doesn't need a GPU, which is most of the time. On a Mac the set runs on Metal and tests that spell out `.cuda()` skip, so it is the first check after touching device code. Run the GPU set deliberately with `pytest -m gpu`, and **ask before doing so** — someone is usually fitting.

Gotcha: pytest's `-m` is single-valued, so a command-line `-m` *replaces* the default rather than composing with it. `-m "not slow"` silently re-enables every GPU test; use `-m "not slow and not gpu"`.

**Parallel by default, one thread per worker.** `addopts` carries `-n auto` (pytest-xdist, a required test dep) and `tests/conftest.py` pins each worker to a single CPU thread. These tests barely thread-scale, so processes are the only parallelism worth having — parallel workers with the old 4-thread cap were *slower than serial* (16 threads on 6 cores), and leaving `FFS_NUM_THREADS` uncapped was worse still: it beats `OMP_NUM_THREADS` in `thread_budget()`, so each worker ran 8–9 threads and a 49 s test reported 1954 s. `auto` is the **physical** core count, not `logical` — two workers sharing a core is the oversubscription this setup exists to avoid. Drop to `-n 4` by hand when something big is already on the CPU. Three consequences worth remembering:
- Run serially with **`-n 0`**, never `-p no:xdist` — that unloads the plugin and then dies on `addopts`' own `-n`. Use it when a traceback has to be read in order, or when timing one test.
- A test that only passes on more than one thread is a bug in the test. Thread count changes parallel reduction order, which moves float results ~1e-7 — enough to flip a convergence branch. Assert on the result, not on an iteration count or a convergence *reason*, and don't raise `FFS_TEST_NUM_THREADS` to make something pass. The exception is a test whose *subject* is a thread split: `tests/test_interp_grid_sample_threading.py` monkeypatches `torch.get_num_threads` to report a multicore box, because the lane count it tests is that number — otherwise its `is None` assertions pass on the cap instead of on their own condition.
- `addopts` deselects only `gpu`, so **the `slow` set runs**. It had been sitting out for months under the habitual `-m "not slow and not gpu"`, and two of its tests had gone stale unnoticed — one of them failing because the code under test had *improved* past a tripwire. Don't assume a `slow` failure is new.

Parallel `--durations` are trustworthy *now* — one thread per worker puts the inflation at ~2.5% (a 63 s test reported 64.6 s), which is what makes the tiering numbers above plannable. They were not before: under the old oversubscription the same list inflated 18 s tests to 437 s and a 49 s test to 1954 s. If you ever see a `--durations` number you cannot believe, check the thread cap before believing it.

**Don't assert bit-equality on a compiled path.** `torch.equal` between two routes through a `torch.compile`'d kernel holds in a clean process and then fails on collection order, because once enough distinct kernels accumulate some calls fall back to eager and differ in the last bit. `test_slabbed_matches_single_shot` asserted exactly that and failed only in the fast tier, at 4.8e-7 — one ULP — with *which* case tripped moving between runs. Assert at ULP tolerance (`assert_close(rtol=1e-6, atol=1e-6)`) and say in a comment what was measured. Same rule as the existing no-CUDA-bit-equality one.

## Type checking and linting

`ty` (Astral) for type checks, `ruff` for lint/format. Both fast enough to run on every change:

```bash
ty check fastfuncstuff/
ruff check fastfuncstuff/
ruff format fastfuncstuff/
```

Pre-existing warnings that aren't yours: leave them. Don't expand the diff just to silence unrelated diagnostics.

## What lives where

- `fastfuncstuff/cli/` — argparse + dispatch only. Business logic does not live here.
- `fastfuncstuff/glm/` — core linear-algebra primitives, ARMA(1,1), ridge, REML, xval.
- `fastfuncstuff/design/` — design matrices, basis sets (FLOBS/SPMG), HRF derivation, builders.
- `fastfuncstuff/processing/` — multi-step pipelines that compose primitives (denoising, motion, etc.).
- `fastfuncstuff/stats/` — spatial / temporal statistics, second-level comparisons.
- `fastfuncstuff/io/` — AFNI HEAD/BRIK + NIfTI I/O. Always go through `load_image` / `save_image`.
- `fastfuncstuff/benchmark/` — reference-comparison stages and validation report.
- `tests/` — unit tests, one file per primitive module.

## When to update the wiki vs the code

- Bug fix or feature → code change + test; the wiki only if the *rationale* needs documenting (a non-obvious design choice or a story future-you needs to remember).
- New algorithm / paper / method → a `concepts/` or `sources/` note in the wiki, then code that references it.
- A repeated debugging story or "we tried X and it failed because Y" → wiki note, not a comment in the code.

Update `../fmri_wiki/log.md` chronologically when you ingest a new source or finish a significant feature. Update `../fmri_wiki/index.md` when you add a new note.

## Conventions

- **CLI flags**: AFNI-style single-dash long flags (`-hrf-library`, `-lambda-mode`). Build the parser with `cli_help.py:FfsArgumentParser` — it derives the `-foo_bar` / `-foo-bar` twin of every flag automatically (hidden from `-help` and from completion, which show one spelling), and it carries `FfsHelpFormatter` as its default. Never `argparse.ArgumentParser` directly; the toolbox spent a long time with 58% of its multi-word flags accepting only one spelling.
- **Help text**: one formatter, `cli_help.py:FfsHelpFormatter`, for every tool — newlines in help survive, epilogs keep their layout, defaults print once and never as `None`/`False`. Don't hand-roll a `_HelpFormatter`; there used to be 23 of them.
- **Completions**: static, generated by `ffs_completion` (`make completions`). Regenerate after adding or renaming a flag. A value set that `choices=` would wrongly close — `-device`, `-work_dxyz` — goes through `cli_help.py:suggest`, which offers without enforcing.
- **Names**: prefer descriptive (`vb_basis`) over branded (don't put external project names like "filmbabe" in identifiers; reference them in comments only).
- **Comments**: write *why*, not *what*. Identifiers tell what; comments are for hidden constraints, surprising trade-offs, and bug-of-record references. Default to no comment.
- **Commits**: imperative subject, one logical change per commit, body explains the why and any non-obvious trade-off.
- **Commit progressively.** Land each logical change as soon as it is green — tests pass, lint clean — rather than batching several into one commit at the end of a session. Small grouped commits are easy to revert one at a time, and an uncommitted working tree is the only thing standing between a stray `git checkout -- .` (or a bad merge, or a crash) and re-deriving thinking you already did. If the next edit would start a *different* logical change, commit the current one first.

## What "done" looks like

A change is done when:
1. The code change exists and is minimal.
2. A test exists if the primitive is new or the bug was preventable.
3. The benchmark still passes (or you've documented the threshold delta in the wiki).
4. The wiki has a note if the *reasoning* is non-obvious.
5. The commit message tells future-you why.
6. The tool's results version in `fastfuncstuff/tool_versions.py` is bumped by what the change does to its **numbers**, not by which files it touched: **MAJOR** when the same command line now gives different results on purpose (a new default, an algorithm change, a bug fix that moves outputs), which ages every benchmark run of that tool; **MINOR** for new options or outputs; **PATCH** for refactors, speed-ups and fixes the benchmark does not exercise. Never avoid a shared-module edit to keep runs fresh: changed code of the same major only marks runs *unverified*, and `work -revalidate CHECK` reruns a sample to confirm the numbers held. A revalidation that disagrees means a MAJOR bump was missed. See [[Tool versions]].
