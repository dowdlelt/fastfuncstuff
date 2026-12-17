"""Sign-free edge agreement between an aligned image and its base.

Shared by ``-cost auto`` (to choose between finished fits) and the allineate bench
check (as a judge). It ignores which image is brighter, so it can compare fits made
with costs of opposite contrast sign, which lpc and lpa scores cannot.
"""

from __future__ import annotations

import numpy as np


def edge_alignment(
    epi: np.ndarray, t1: np.ndarray, brain: np.ndarray, vox_mm, sigma_mm: float = 1.5
) -> float:
    """Edge agreement of an aligned EPI with the stripped T1 (same grid), sign-free: the
    correlation of the two gradient magnitudes (both blurred ``sigma_mm``) over the brain
    dilated 3 mm, inside the EPI's field of view shrunk by 3 blurs so the slab's own cut
    edge never counts."""
    from scipy import ndimage

    vox = np.asarray(vox_mm, dtype=float)
    step = max(1, int(round(1.6 / float(vox.mean()))))  # work near 1.6 mm: edges, not texture

    def grad(v):
        v = ndimage.gaussian_filter(np.asarray(v, dtype=np.float32), sigma_mm / vox)
        v = v[::step, ::step, ::step]
        return np.sqrt(sum(ndimage.sobel(v, a) ** 2 for a in range(3)))

    fov = np.abs(epi) > 1e-6 * float(np.abs(epi).max() or 1.0)
    grown = ndimage.binary_dilation(brain, iterations=max(1, round(3.0 / float(vox.mean()))))
    vs = vox * step
    fov_s = fov[::step, ::step, ::step]
    shrink = max(1, int(round(3 * sigma_mm / float(vs.mean()))))
    region = ndimage.binary_erosion(fov_s, iterations=shrink) & grown[::step, ::step, ::step]
    if region.sum() < 500:
        return float("nan")
    x, y = grad(epi)[region], grad(t1)[region]
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30))
