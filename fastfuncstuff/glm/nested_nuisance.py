"""Task betas over a nested series of nuisance sets, without refitting each one.

GLMdenoise-style searches fit the same task design with 0, 1, 2, ... noise components
added to the nuisance. The sets are nested (each count adds one component per run), so by
Frisch-Waugh-Lovell the task betas at count n are ``A_n^-1 B_n`` with ``A_n = X'M_nX`` and
``B_n = X'M_nY``, and adding an orthonormalised component ``q`` changes them by rank one:
``A -= (X'q)(q'X)``, ``B -= (X'q)(q'Y)``. The costly product ``X'M_0Y`` (trials x voxels x
time) is formed once instead of once per count: the CPU spent 84 s of a 161 s ffs_denoise
run refitting (12-07). The betas equal plain OLS refits to float rounding.
"""

from __future__ import annotations

import torch

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.utils import factor_device

COND_MAX = 1e8  # beyond this the refit's rank-deficient (pinv) path is the right answer


def _orthonormal(cols: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis of ``cols`` (time x m), all-zero padding columns dropped."""
    if cols.shape[1] == 0:
        return cols.to(torch.float64)
    q, r = plinalg.qr(cols.to(torch.float64))
    d = r.diagonal().abs()
    keep = d > 1e-10 * max(float(d.max()), 1e-30)
    return q[:, keep]


def betas_over_nested_nuisance(
    data: torch.Tensor,
    task: torch.Tensor,
    nuisance_per_run: list[torch.Tensor],
    extra_per_run: list[torch.Tensor | None],
    run_starts: list[int],
    n_counts: int,
    n_out: int,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """(n_counts, n_voxels, n_out) task betas (CPU) with 0..n_counts-1 extra columns per run.

    data: (n_voxels, n_timepoints), anywhere; computed on ``device`` (default: the data's)
    in voxel chunks. task: (n_timepoints, k), the first ``n_out`` columns returned.
    nuisance_per_run[r]: the run's base nuisance; extra_per_run[r]: its extra columns in
    the order they join (a run with fewer stops adding). None when a count's normal matrix
    is too ill-conditioned for this route: refit those instead.
    """
    dev = device or data.device
    dt = data.dtype
    if n_counts == 0:
        return torch.empty((0, data.shape[0], n_out), dtype=dt, device="cpu")
    prepared = _prepare_nested(
        task, nuisance_per_run, extra_per_run, run_starts, n_counts, n_out, dev, dt
    )
    if prepared is None:
        return None
    chunk = estimate_chunk_size(data.shape[0], data.shape[1], task.shape[1], device=dev)
    return _solve_nested(data, *prepared, chunk)


def _prepare_nested(task, nuisance_per_run, extra_per_run, run_starts, n_counts, n_out, dev, dt):
    fdev = factor_device(dev)  # the small float64 algebra: design, bases, normal matrices
    n_tp = task.shape[0]
    bounds = list(run_starts) + [n_tp]
    rows = [slice(bounds[r], bounds[r + 1]) for r in range(len(run_starts))]

    # Design side, voxel-independent: every count's inverse and the components it adds.
    X = task.to(fdev).to(torch.float64)
    bases = [_orthonormal(nuisance_per_run[r].to(fdev)) for r in range(len(rows))]
    X0 = X.clone()
    for sl, q in zip(rows, bases, strict=True):
        if q.shape[1]:
            X0[sl] -= q @ (q.T @ X[sl])
    A = X0.T @ X0
    steps: list[tuple[torch.Tensor, list[tuple[slice, torch.Tensor, torch.Tensor]]]] = []
    for n in range(n_counts):
        added = []
        if n > 0:
            for r, sl in enumerate(rows):
                ex = extra_per_run[r]
                if ex is None or ex.shape[1] < n:
                    continue
                v = ex[:, n - 1].to(fdev).to(torch.float64)
                if bases[r].shape[1]:
                    v = v - bases[r] @ (bases[r].T @ v)
                nv = float(v.norm())
                if nv < 1e-10:
                    continue
                q = v / nv
                bases[r] = torch.cat([bases[r], q[:, None]], 1)
                xq = X[sl].T @ q
                A = A - torch.outer(xq, xq)
                added.append((sl, xq.to(dt).to(dev), q.to(dt).to(dev)))
        L, info = plinalg.cholesky_ex(A)
        if int(info) != 0:
            return None
        diag = L.diagonal()
        if float((diag.max() / diag.min()) ** 2) > COND_MAX:
            return None
        steps.append((plinalg.cholesky_inverse(L)[:n_out].to(dt).to(dev), added))

    return X0.to(dt).to(dev), steps


def _solve_nested(data, X0d, steps, chunk):
    n_vox = data.shape[0]
    dev, dt = X0d.device, X0d.dtype
    n_counts = len(steps)
    n_out = steps[0][0].shape[0]
    # Pinned when computing on a GPU: one non-blocking copy per count and chunk, instead of
    # synchronous copies into pageable memory (6 s of 35 on CUDA, 12-07).
    pin = dev.type == "cuda"
    out = torch.empty((n_counts, n_vox, n_out), dtype=dt, device="cpu", pin_memory=pin)
    for c0 in range(0, n_vox, chunk):
        c1 = min(c0 + chunk, n_vox)
        y = data[c0:c1].to(dev)
        B = (y @ X0d).T.contiguous()  # k x chunk
        for n, (ainv, added) in enumerate(steps):
            for sl, xq, q in added:
                B.addr_(xq, y[:, sl] @ q, alpha=-1.0)  # in place: no k x chunk temporary
            out[n, c0:c1].copy_((ainv @ B).T, non_blocking=pin)
    if pin:
        torch.cuda.synchronize(dev)
    return out


def score_single_trial_pcs(
    data: torch.Tensor,
    design: torch.Tensor,
    nuisance_per_run: list[torch.Tensor],
    pcs_per_run: list[torch.Tensor],
    run_starts: list[int],
    n_counts: int,
    trial_conditions: torch.Tensor,
    trial_runs: torch.Tensor,
    cv_splits: list[tuple[list[int], list[int]]],
    *,
    hrf_indices: torch.Tensor | None,
    tr: float,
    metric: str,
    zscore_by_run: bool,
    device: torch.device,
    verbose: bool = False,
) -> tuple[torch.Tensor, int]:
    """Score all PC counts together within each voxel batch, retaining only scores.

    Returns CPU scores (voxels x counts) in input order and the number of HRF
    groups that needed full refits because their normal matrices were singular.
    """
    from tqdm import tqdm

    from .core import fit_glm
    from .xval import single_trial_cv_helper

    n_vox, n_tp = data.shape
    n_trials = trial_conditions.numel()
    n_conditions = int(trial_conditions.max().item()) + 1
    chunk = estimate_chunk_size(
        n_vox,
        n_tp,
        n_conditions,
        device=device,
        operation="single_trial_pc_cv",
        n_designs=n_counts,
        n_trials=n_trials,
        n_runs=len(run_starts),
        min_chunk_size=1,
        use_double=data.dtype == torch.float64,
    )
    scores = torch.empty(n_vox, n_counts, device="cpu")
    if hrf_indices is None:
        groups = [(design, None)]
    else:
        indices = hrf_indices.cpu()
        groups = [(design[h], torch.where(indices == h)[0]) for h in indices.unique().tolist()]

    n_refit = 0
    total = sum(
        ((n_vox if rows is None else rows.numel()) + chunk - 1) // chunk for _, rows in groups
    )
    with tqdm(
        total=total,
        desc="  Fitting and scoring PC counts",
        leave=True,
        disable=not verbose or total <= 1,
    ) as progress:
        for task, rows in groups:
            prepared = _prepare_nested(
                task,
                nuisance_per_run,
                pcs_per_run,
                run_starts,
                n_counts,
                n_trials,
                device,
                data.dtype,
            )
            if prepared is None:
                n_refit += 1
            size = n_vox if rows is None else rows.numel()
            data_rows = None if rows is None else rows.to(data.device)
            for start in range(0, size, chunk):
                batch = slice(start, min(start + chunk, size))
                idx = batch if rows is None else rows[batch]
                y = data[batch if data_rows is None else data_rows[batch]]
                if prepared is not None:
                    betas = _solve_nested(y, *prepared, chunk)
                else:
                    betas = torch.empty(n_counts, len(y), n_trials, device="cpu", dtype=data.dtype)
                    for n in range(n_counts):
                        blocks = [
                            torch.cat([base, pcs[:, :n].to(base.device)], dim=1)
                            for base, pcs in zip(nuisance_per_run, pcs_per_run, strict=True)
                        ]
                        full = torch.cat([task, torch.block_diag(*blocks)], dim=1)
                        fit = fit_glm(
                            y,
                            full,
                            tr=tr,
                            max_poly_degree=-1,
                            device=device,
                            verbose=False,
                            task_indices=list(range(task.shape[1])),
                        )
                        assert fit.betas is not None
                        betas[n].copy_(fit.betas[:, :n_trials])
                        del fit
                result = single_trial_cv_helper(
                    betas,
                    trial_conditions,
                    trial_runs,
                    cv_splits,
                    metric=metric,
                    zscore_by_run=zscore_by_run,
                    reference_variant_idx=0,
                    device=device,
                    verbose=False,
                )
                scores[idx] = result["r2"].T.cpu()
                del betas, y
                progress.update()
    return scores, n_refit
