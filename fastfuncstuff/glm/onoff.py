"""On-off model: how much of each voxel one assumed response to every trial explains.

All trials collapsed into one regressor (an assumed HRF), the run's nuisance projected
out of data and regressor alike, one amplitude per voxel shared by every run, and the
in-sample R² of that fit, pooled over runs. A cheap, design-agnostic map of where the
task drives the signal at all: GLMsingle's type-A model, which picks its noise pool and
the voxels its PC search is judged on.
"""

from __future__ import annotations

import torch

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import accum_dtype


def onoff_r2(
    data: torch.Tensor,
    regressor: torch.Tensor,
    nuisance_per_run: list[torch.Tensor],
    run_starts: list[int],
    chunk_voxels: int = 200_000,
) -> torch.Tensor:
    """In-sample R² (0-1) of the on-off fit per voxel; NaN where the data are flat.

    data: (n_voxels, n_timepoints); regressor: (n_timepoints,) or (n_timepoints, 1).
    """
    n_vox, n_tp = data.shape
    dev = data.device
    # The data stay float32: after the nuisance projection they are centred, and float32
    # sums over a run are good to ~1e-6 in R²; a float64 copy cost 9 s of CPU on 720k voxels.
    dt = data.dtype if data.dtype in (torch.float32, torch.float64) else torch.float32
    reg = regressor.reshape(-1).to(dev).to(dt)
    bounds = list(run_starts) + [n_tp]
    xs, qs = [], []
    for r, nuis in enumerate(nuisance_per_run):
        x = reg[bounds[r] : bounds[r + 1]]
        if nuis.shape[1]:
            q, _ = plinalg.qr(nuis.to(dev).to(accum_dtype(dev)))
            q = q.to(dt)
            x = x - q @ (q.T @ x)
        else:
            q = None
        xs.append(x)
        qs.append(q)
    xx = sum(float((x * x).sum()) for x in xs)
    out = torch.full((n_vox,), float("nan"), dtype=torch.float32, device=dev)
    for c0 in range(0, n_vox, chunk_voxels):
        c1 = min(c0 + chunk_voxels, n_vox)
        xy = torch.zeros(c1 - c0, dtype=dt, device=dev)
        yy = torch.zeros_like(xy)
        ys = []
        for r, (x, q) in enumerate(zip(xs, qs, strict=True)):
            y = data[c0:c1, bounds[r] : bounds[r + 1]].to(dt)
            if q is not None:
                y = y - (y @ q) @ q.T
            xy += y @ x
            yy += (y * y).sum(1)
            ys.append(y)
        beta = xy / xx if xx > 0 else torch.zeros_like(xy)
        sse = torch.zeros_like(xy)
        for y, x in zip(ys, xs, strict=True):
            sse += ((y - beta[:, None] * x) ** 2).sum(1)
        r2 = torch.where(yy > 0, 1.0 - sse / yy, torch.full_like(yy, float("nan")))
        out[c0:c1] = r2.to(torch.float32)
    return out
