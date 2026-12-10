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
    fdev = factor_device(dev)  # the small float64 algebra: design, bases, normal matrices
    n_vox, n_tp = data.shape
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

    # Data side, in voxel chunks: one big product, then rank-one updates per count.
    X0d = X0.to(dt).to(dev)
    k = X.shape[1]
    chunk = estimate_chunk_size(n_vox, n_tp, k, device=dev, operation="glm", verbose=False)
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
