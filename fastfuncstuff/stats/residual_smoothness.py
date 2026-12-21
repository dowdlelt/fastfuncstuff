"""Smoothness from the temporal correlation of neighbouring voxels' residuals.

Per axis, the residuals of each voxel (its time series minus its mean) are scaled to unit
variance, and rho = mean over voxels of the correlation with the -1 neighbour along that
axis. For Gaussian smoothing of white noise rho = exp(-1/(4 s^2)) with s the kernel sigma
in voxels, so

    FWHM_axis = sqrt(-2 ln 2 / ln rho)   (voxels),   RESELS = FWHM_x * FWHM_y * FWHM_z.

The voxels averaged are those inside the mask whose -x, -y and -z neighbours are too.
This is the estimator behind FSL ``smoothest -r`` (Kiebel et al. 1999 style, matched
from its verbose output: same voxel count, sums and FWHM to 6 digits; no FSL source used)
and so behind MELODIC's sample size, which is ``V / (2.5 * RESELS)`` on the temporally
demeaned data (17 runs, 0.75-4 mm voxels, factor 2.502 +- 0.005).
"""

from __future__ import annotations

import numba
import numpy as np
from numba import prange

MELODIC_RESEL_FACTOR = 2.5  # MELODIC's N = V / (MELODIC_RESEL_FACTOR * RESELS)


@numba.njit(parallel=True, cache=True, fastmath={"contract"})
def _accumulate(x, sums):  # pragma: no cover - compiled
    """Per-voxel sums over time of x, x**2 and x times its -x, -y, -z neighbour. The sums run
    in time order, so the chunking and the thread count do not change them."""
    nt, nz, ny, nx = x.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        for t in range(nt):
            for j in range(ny):
                row = x[t, k, j]
                up = x[t, k, j - 1] if j else row
                back = x[t, k - 1, j] if k else row
                s1, s2 = sums[0, k, j], sums[1, k, j]
                cx, cy, cz = sums[2, k, j], sums[3, k, j], sums[4, k, j]
                for i in range(nx):
                    v = float(row[i])
                    s1[i] += v
                    s2[i] += v * v
                    cy[i] += v * float(up[i])
                    cz[i] += v * float(back[i])
                for i in range(1, nx):
                    cx[i] += float(row[i]) * float(row[i - 1])


def neighbour_correlation_fwhm(
    data: np.ndarray, mask: np.ndarray | None = None, *, chunk: int = 32
) -> tuple[tuple[float, float, float], float]:
    """Per-axis FWHM (voxels) and RESELS (voxels per resel) of a 4-D ``(x, y, z, t)`` array.

    Streams over time in chunks of ``chunk`` volumes, summing in float64, so no residual copy
    is made.
    """
    from fastfuncstuff.processing.numba_kernels import numba_threads

    if data.ndim != 4:
        raise ValueError(f"data must be 4-D (x, y, z, t), got shape {data.shape}")
    shape = data.shape[:3]
    n_t = data.shape[3]
    if n_t < 3:
        raise ValueError("need at least 3 timepoints")
    m = np.ones(shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if m.shape != shape:
        raise ValueError(f"mask shape {m.shape} does not match data {shape}")

    sums = np.zeros((5, *shape[::-1]))  # (z, y, x), file order
    for t0 in range(0, n_t, chunk):
        x = np.asfortranarray(data[..., t0 : t0 + chunk])
        if x.dtype not in (np.float32, np.float64):
            x = x.astype(np.float64)
        with numba_threads():
            _accumulate(x.T, sums)
    s1, s2 = sums[0].T, sums[1].T
    cross = [sums[2 + ax].T[(slice(None),) * ax + (slice(1, None),)] for ax in range(3)]

    var = s2 - s1 * s1 / n_t  # (T-1) * variance
    ok = m & (var > 0)
    edge_free = ok.copy()
    edge_free[1:] &= ok[:-1]
    edge_free[:, 1:] &= ok[:, :-1]
    edge_free[:, :, 1:] &= ok[:, :, :-1]
    edge_free[0] = edge_free[:, 0] = edge_free[:, :, 0] = False
    n_e = int(edge_free.sum())
    if n_e == 0:
        raise ValueError("no voxel has all three -1 neighbours inside the mask")

    fwhm = []
    for ax in range(3):
        hi = [slice(None)] * 3
        lo = [slice(None)] * 3
        hi[ax] = slice(1, None)
        lo[ax] = slice(None, -1)
        cov = cross[ax] - s1[tuple(hi)] * s1[tuple(lo)] / n_t
        corr = cov / np.sqrt(np.maximum(var[tuple(hi)] * var[tuple(lo)], 1e-300))
        rho = float(corr[edge_free[tuple(hi)]].sum() / n_e)
        if not 0.0 < rho < 1.0:
            raise ValueError(f"neighbour correlation along axis {ax} is {rho:.4g}; not smooth data")
        fwhm.append(float(np.sqrt(-2.0 * np.log(2.0) / np.log(rho))))
    fx, fy, fz = fwhm
    return (fx, fy, fz), fx * fy * fz


def melodic_sample_size(data: np.ndarray, mask: np.ndarray | None = None) -> int:
    """MELODIC's effective sample size: masked voxels / (2.5 * RESELS), floored at T."""
    _, resels = neighbour_correlation_fwhm(data, mask)
    n_vox = (
        int(np.asarray(mask, dtype=bool).sum())
        if mask is not None
        else int(np.prod(data.shape[:3]))
    )
    return max(int(data.shape[3]), int(round(n_vox / (MELODIC_RESEL_FACTOR * resels))))
