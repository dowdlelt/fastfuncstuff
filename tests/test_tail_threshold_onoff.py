"""GLMsingle-style voxel selection primitives: the on-off R² and the two-Gaussian tail
threshold; and ridge autoscale against the OLS betas."""

from __future__ import annotations

import numpy as np
import torch

from fastfuncstuff.glm.core import construct_polynomial_matrix
from fastfuncstuff.glm.onoff import onoff_r2
from fastfuncstuff.glm.ridge import autoscale_to_ols
from fastfuncstuff.stats.tail_threshold import tail_threshold

CPU = torch.device("cpu")


def test_tail_threshold_sits_between_bulk_and_tail():
    rng = np.random.default_rng(0)
    v = np.r_[rng.normal(0.0, 1.0, 20000), rng.normal(8.0, 2.0, 2000)]
    thr, mus, sds = tail_threshold(v)
    assert 2.0 < thr < 5.0
    assert abs(mus[0]) < 0.1 and abs(mus[1] - 8.0) < 0.3
    # NaNs (flat background voxels) are ignored, not fatal
    assert tail_threshold(np.r_[v, [np.nan] * 100])[0] == thr


def test_onoff_r2_recovers_signal_and_ignores_drift():
    rng = np.random.default_rng(1)
    nt, runs = 120, [0, 120]
    x = np.zeros(2 * nt)
    x[::12] = 1.0
    x = np.convolve(x, np.r_[0, 0.5, 1, 0.6, 0.2])[: 2 * nt]
    t = np.arange(2 * nt)
    drift = 50 + 0.05 * t
    active = 3.0 * x + drift + rng.normal(0, 0.5, 2 * nt)
    noise = drift + rng.normal(0, 0.5, 2 * nt)
    data = torch.tensor(np.stack([active, noise, np.zeros(2 * nt)]), dtype=torch.float32)
    nuis = [construct_polynomial_matrix(nt, 2, device=CPU) for _ in runs]
    r2 = onoff_r2(data, torch.tensor(x, dtype=torch.float32), nuis, runs)
    assert r2[0] > 0.8 and r2[1] < 0.05  # drift alone explains nothing after projection
    assert torch.isnan(r2[2])  # flat voxel


def test_autoscale_to_ols_undoes_shrinkage():
    rng = np.random.default_rng(2)
    ols = torch.tensor(rng.normal(1.0, 1.0, (4, 50)), dtype=torch.float32)
    ridge = 0.3 * ols - 0.2  # shrunk and offset
    out = autoscale_to_ols(ridge, ols, 50)
    torch.testing.assert_close(out, ols, rtol=1e-4, atol=1e-4)
    flipped = autoscale_to_ols(-ridge, ols, 50)  # a negative scale leaves betas as they are
    torch.testing.assert_close(flipped, -ridge)


def test_library_hrfs_keep_their_undershoot():
    # The library file runs 50.1 s; cutting it at 32 s dropped a -2% undershoot that
    # GLMsingle keeps, and flipped HRF choices on back-to-back trials (ds006947).
    from fastfuncstuff.design.hrf import get_hrf_library

    lib = get_hrf_library("library", microtime_dt=0.1, hrf_duration=32.0, device=CPU)
    assert lib.shape[1] == 501 and float(lib[:, 320:].min()) < -0.01
    longer = get_hrf_library("library", microtime_dt=0.1, hrf_duration=60.0, device=CPU)
    assert longer.shape[1] == 600 and torch.equal(longer[:, :501], lib)  # longer only pads
