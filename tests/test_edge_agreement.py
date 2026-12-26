"""The edge score against scipy, which it was written with, and on one device or another."""

import numpy as np
import pytest
import torch
from scipy import ndimage

from fastfuncstuff.processing.edge_agreement import edge_alignment


def _by_scipy(epi, t1, brain, vox_mm, sigma_mm=1.5):
    vox = np.asarray(vox_mm, dtype=float)
    step = max(1, int(round(1.6 / float(vox.mean()))))

    def grad(v):
        v = ndimage.gaussian_filter(np.asarray(v, dtype=np.float32), sigma_mm / vox)
        v = v[::step, ::step, ::step]
        return np.sqrt(sum(ndimage.sobel(v, a) ** 2 for a in range(3)))

    fov = np.abs(epi) > 1e-6 * float(np.abs(epi).max())
    grown = ndimage.binary_dilation(brain, iterations=max(1, round(3.0 / float(vox.mean()))))
    shrink = max(1, int(round(3 * sigma_mm / float((vox * step).mean()))))
    region = ndimage.binary_erosion(fov[::step, ::step, ::step], iterations=shrink)
    region &= grown[::step, ::step, ::step]
    x, y = grad(epi)[region], grad(t1)[region]
    return float(np.corrcoef(x, y)[0, 1])


def _pair(shape):
    rng = np.random.default_rng(0)
    t1 = ndimage.gaussian_filter(rng.standard_normal(shape), 2.5).astype(np.float32)
    t1 = np.where(t1 > 0, 900, 400) + 5e3 * t1
    brain = np.zeros(shape, bool)
    brain[4:-3, 6:-5, 3:-6] = True
    epi = 3e3 - np.roll(t1, 1, axis=2) + rng.standard_normal(shape) * 60
    epi[:, :, : shape[2] // 4] = 0  # a slab, and one that reaches the edge of the grid
    return epi.astype(np.float32), t1.astype(np.float32), brain


@pytest.mark.parametrize(
    ("shape", "vox"),
    [
        ((60, 64, 52), (1.6, 1.6, 1.6)),
        ((81, 90, 77), (0.8, 0.8, 0.8)),
        ((70, 72, 40), (1.0, 1.0, 2.2)),
    ],
)
def test_same_score_as_scipy(shape, vox):
    epi, t1, brain = _pair(shape)
    assert edge_alignment(epi, t1, brain, vox) == pytest.approx(
        _by_scipy(epi, t1, brain, vox), abs=2e-6
    )


def test_too_little_in_view_is_not_scored():
    epi, t1, brain = _pair((60, 64, 52))
    epi[6:] = 0
    assert np.isnan(edge_alignment(epi, t1, brain, (1.6, 1.6, 1.6)))


@pytest.mark.gpu
def test_same_score_on_the_gpu():
    from fastfuncstuff.utils import get_device

    epi, t1, brain = _pair((81, 90, 77))
    there = [torch.as_tensor(v).to(get_device()) for v in (epi, t1, brain)]
    vox = (0.8, 0.8, 0.8)
    assert edge_alignment(*there, vox) == pytest.approx(
        edge_alignment(epi, t1, brain, vox), abs=2e-6
    )
