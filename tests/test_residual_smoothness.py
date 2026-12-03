"""Neighbour-correlation smoothness (FSL smoothest's estimator) and MELODIC's sample size."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from fastfuncstuff.stats.residual_smoothness import (
    MELODIC_RESEL_FACTOR,
    melodic_sample_size,
    neighbour_correlation_fwhm,
)


def _smoothed_noise(sigmas, shape=(40, 40, 30), n_t=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((*shape, n_t)).astype(np.float32)
    for t in range(n_t):
        x[..., t] = gaussian_filter(x[..., t], sigmas, mode="wrap")
    return x + 50.0


def test_fwhm_recovers_an_anisotropic_gaussian_kernel():
    # Gaussian smoothing of white noise: neighbour correlation exp(-1/(4 s^2)), so the
    # estimator returns FWHM = sqrt(8 ln 2) * s on each axis.
    sig = (1.2, 1.6, 0.9)
    (fx, fy, fz), resels = neighbour_correlation_fwhm(_smoothed_noise(sig))
    want = [np.sqrt(8 * np.log(2)) * s for s in sig]
    np.testing.assert_allclose([fx, fy, fz], want, rtol=0.04)
    assert resels == pytest.approx(fx * fy * fz)


def test_streaming_chunks_do_not_change_the_answer():
    x = _smoothed_noise((1.0, 1.0, 1.0), shape=(20, 18, 16), n_t=23)
    m = np.zeros(x.shape[:3], dtype=bool)
    m[2:-2, 3:-3, 1:-1] = True
    a = neighbour_correlation_fwhm(x, m, chunk=4)
    b = neighbour_correlation_fwhm(x, m, chunk=1000)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-10)


def test_melodic_sample_size_is_voxels_over_scaled_resels():
    x = _smoothed_noise((1.3, 1.3, 1.3), shape=(30, 30, 24), n_t=30)
    m = np.zeros(x.shape[:3], dtype=bool)
    m[3:-3, 3:-3, 2:-2] = True
    _, resels = neighbour_correlation_fwhm(x, m)
    want = round(int(m.sum()) / (MELODIC_RESEL_FACTOR * resels))
    assert melodic_sample_size(x, m) == max(30, want)
