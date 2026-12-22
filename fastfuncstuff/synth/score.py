"""Score an estimate against the known transform, in mm, without any tool's conventions.

Linear: both answers are base-voxel -> source-voxel matrices (what ffs_allineate returns),
so a header the generator lied about cannot leak in; the difference is carried into mm
through the source's TRUE grid. Dense: displacement fields in voxel units, (dx, dy, dz)
on the (nz, ny, nx) grid, pulling the source onto the base: warped(v) = source(v + d(v)).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg

from .geometry import Grid


def mask_points(mask: Tensor) -> np.ndarray:
    """(N, 3) float64 (i, j, k) of the mask's voxels."""
    kji = torch.nonzero(mask.cpu()).numpy().astype(np.float64)
    return kji[:, ::-1].copy()


def _stats(err: np.ndarray, prefix: str = "") -> dict[str, float]:
    if err.size == 0:
        return {f"{prefix}mean_mm": float("nan")}
    return {
        f"{prefix}mean_mm": float(err.mean()),
        f"{prefix}p95_mm": float(np.percentile(err, 95)),
        f"{prefix}max_mm": float(err.max()),
    }


def linear_error_mm(
    m_est: np.ndarray, m_true: np.ndarray, source: Grid, points: np.ndarray
) -> np.ndarray:
    """Per-point distance (mm) between where the two matrices send each base voxel."""
    d = (np.asarray(m_est, dtype=np.float64) - np.asarray(m_true, dtype=np.float64))[:3]
    diff_vox = points @ d[:, :3].T + d[:, 3]
    return np.linalg.norm(diff_vox @ np.asarray(source.affine, dtype=np.float64)[:3, :3].T, axis=1)


def score_linear(m_est, m_true, m_start, source: Grid, points: np.ndarray) -> dict[str, float]:
    """Error of the fit, and of the start the tool was handed (the header pose)."""
    out = _stats(linear_error_mm(m_est, m_true, source, points), "err_")
    out.update(_stats(linear_error_mm(m_start, m_true, source, points), "start_"))
    return out


def truth_matrix(base: Grid, source: Grid, transform_matrix: np.ndarray | None) -> np.ndarray:
    """Base voxel -> source voxel for a source acquired through world map T: A_s^-1 T^-1 A_b."""
    t_inv = np.eye(4) if transform_matrix is None else np.linalg.inv(transform_matrix)
    return np.linalg.inv(source.affine) @ t_inv @ base.affine


@torch.no_grad()
def truth_field(transform, grid: Grid, slices: int = 8) -> Tensor:
    """(3, nz, ny, nx) float32 voxel displacement d(v) = A^-1 T^-1(A v) - v, from float64."""
    nz, ny, nx = grid.shape
    a = torch.as_tensor(grid.affine, dtype=torch.float64)
    inv_a = plinalg.inv(a)
    out = torch.empty((3, nz, ny, nx), dtype=torch.float32)
    for z0 in range(0, nz, slices):
        z1 = min(nz, z0 + slices)
        ijk = grid.ijk(z0, z1, torch.device("cpu"), torch.float64)
        p = transform.inverse(ijk @ a[:3, :3].T + a[:3, 3])
        src = p @ inv_a[:3, :3].T + inv_a[:3, 3]
        out[:, z0:z1] = (src - ijk).permute(3, 0, 1, 2).float()
    return out


def jacobian_det(field: Tensor) -> Tensor:
    """det(I + grad d) by central differences, in voxel units (the determinant is the
    same in mm: a similarity transform of J)."""
    f = field.double()
    grads = [torch.gradient(f[c], dim=(2, 1, 0)) for c in range(3)]  # d/dx, d/dy, d/dz
    j = torch.stack([torch.stack(g, 0) for g in grads], 0)  # (comp, deriv, z, y, x)
    j = j + torch.eye(3, dtype=f.dtype)[:, :, None, None, None]
    return plinalg.det(j.permute(2, 3, 4, 0, 1))


@torch.no_grad()
def score_field(est: Tensor, truth: Tensor, mask: Tensor, grid: Grid) -> dict[str, float]:
    """Endpoint error and how much of the deformation was recovered, inside ``mask``."""
    lin = torch.as_tensor(np.asarray(grid.affine)[:3, :3], dtype=torch.float64)
    m = mask.cpu().bool()
    e = est.cpu().double()[:, m].T @ lin.T
    t = truth.cpu().double()[:, m].T @ lin.T
    err = (e - t).norm(dim=1).numpy()
    tn = t.norm(dim=1).numpy()
    tt = float((t * t).sum())
    out = {
        "epe_mean_mm": float(err.mean()),
        "epe_median_mm": float(np.median(err)),
        "epe_p95_mm": float(np.percentile(err, 95)),
        "epe_rms_mm": float(np.sqrt((err**2).mean())),
        "true_mean_mm": float(tn.mean()),
        "est_mean_mm": float(e.norm(dim=1).mean()),
        # 1 = exact, 0 = no better than not moving; undefined when there is nothing to recover
        "recovered": float(1 - err.mean() / tn.mean()) if tn.mean() > 1e-6 else float("nan"),
        # the size of the recovered deformation, projected on the true one (1 = full size)
        "slope": float((e * t).sum() / tt) if tt > 1e-12 else float("nan"),
    }
    jd = jacobian_det(est.cpu())[m]
    out["folds"] = int((jd <= 0).sum())
    jt = jacobian_det(truth.cpu())[m]
    ok = (jd > 0) & (jt > 0)
    lj_e, lj_t = jd[ok].log(), jt[ok].log()
    # A volume-preserving truth (the sinusoid's shears) has only finite-difference noise
    # in its log-Jacobian: correlating with that is meaningless, so it is left blank.
    out["logjac_r"] = float("nan")
    if lj_t.std() > 0.01 and lj_e.std() > 1e-9:
        out["logjac_r"] = float(torch.corrcoef(torch.stack((lj_e, lj_t)))[0, 1])
    out["logjac_err"] = float((lj_e - lj_t).abs().mean()) if ok.any() else float("nan")
    return out


def score_series(
    m_est: np.ndarray, truths, grid: Grid, points: np.ndarray, left_mm
) -> dict[str, float]:
    """Motion error over the volumes after the first. ``fd_ratio``: estimated over true
    volume-to-volume movement; ``left``: slice displacement no rigid fit can remove."""
    nt = len(truths)
    pts = points[:: max(1, len(points) // 5000)]
    mean = lambda a, b: float(linear_error_mm(a, b, grid, pts).mean())  # noqa: E731
    err = np.array([mean(m_est[i], truths[i]) for i in range(1, nt)])
    step = np.array([mean(truths[i], truths[i - 1]) for i in range(1, nt)])
    fd = np.array([mean(m_est[i], m_est[i - 1]) for i in range(1, nt)])
    ok = fd.std() > 0 and step.std() > 0
    return {
        **_stats(err, "err_"),
        "moved_mean_mm": float(np.mean([mean(np.eye(4), t) for t in truths[1:]])),
        "step_mean_mm": float(step.mean()),
        "fd_ratio": float(fd.mean() / step.mean()) if step.mean() > 0 else float("nan"),
        "fd_r": float(np.corrcoef(fd, step)[0, 1]) if ok else float("nan"),
        "left_mean_mm": float(np.mean(left_mm[1:])),
        "left_max_mm": float(np.max(left_mm[1:])),
    }


def false_change(series: Tensor, mask: Tensor) -> float:
    """How much a series of a still image changes, percent: the RMS over time of each
    voxel's difference from volume 0, over the brain's mean, averaged over the brain. The
    mask loses its outer voxel, where a moved field of view has nothing to show."""
    from scipy.ndimage import binary_erosion

    m = torch.from_numpy(binary_erosion(mask.cpu().numpy(), iterations=1))
    v = series.cpu().float()[:, m]
    rms = (v[1:] - v[0]).pow(2).mean(0).sqrt()
    return float(100 * rms.mean() / v[0].mean())
