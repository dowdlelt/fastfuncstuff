"""The sign-free judges -cost auto uses to choose among its finished fits."""

import numpy as np
from scipy import ndimage

from fastfuncstuff.processing.edge_agreement import nmi_agreement


def _t1(seed=0):
    rng = np.random.default_rng(seed)
    t = ndimage.gaussian_filter(rng.standard_normal((64, 64, 64)), 3.0)
    t1 = (t > 0).astype(np.float32) + 0.5 * (t > 0.05)
    brain = np.zeros(t1.shape, bool)
    brain[8:56, 8:56, 8:56] = True
    return t1 * brain, brain


def _slab(img, lo=20, hi=44):
    out = np.zeros_like(img)
    out[:, :, lo:hi] = img[:, :, lo:hi]
    return out


def test_nmi_prefers_the_right_pose_under_inverse_contrast_and_clipping():
    """An inverted, clipped, noisy slab (an EPI to its T1, after a histogram cut) scores
    highest at the right pose, against the same slab moved 2 or 5 voxels."""
    t1, brain = _t1()
    rng = np.random.default_rng(1)
    epi = np.clip(2.0 - t1, 0, 1.6) * brain + 0.1 * rng.standard_normal(t1.shape)
    cands = [_slab(np.roll(epi, k, axis=1)) for k in (5, 0, 2)]
    s = nmi_agreement(cands, t1, brain)
    assert int(np.argmax(s)) == 1
    assert s[1] > s[0] + 0.02


def test_nmi_is_blind_to_a_monotone_histogram_map():
    """Rank-binned, so a gamma (or any strictly increasing map) of the candidate leaves its
    score where it was: a histogram change cannot move the choice between fits."""
    t1, brain = _t1(2)
    rng = np.random.default_rng(3)
    epi = _slab((2.0 - t1) * brain + 0.05 * rng.random(t1.shape))
    gamma = np.where(epi > 0, epi, 0) ** 0.4
    a, b = nmi_agreement([epi, gamma], t1, brain)
    assert abs(a - b) < 1e-9
