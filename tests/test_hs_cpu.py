"""The CPU Horn-Schunck solve: same bytes however its tiles are cut, quick on faint tails."""

import numba
import numpy as np
import pytest
import torch

from fastfuncstuff.processing.hs_cpu import _denormals_as_zero, _sweep, _tiles
from fastfuncstuff.processing.numba_kernels import numba_threads


@pytest.mark.parametrize("shape", [(1, 40, 20), (37, 41, 23), (20, 3, 17)])
def test_sweep_does_not_depend_on_the_tiles(shape):
    nz, ny, nx = shape
    rng = np.random.default_rng(0)
    d = rng.normal(size=(nz, ny, 3, nx)).astype(np.float32)
    coef = rng.random((nz, ny, 5, nx)).astype(np.float32)
    taps = np.exp(-0.5 * np.arange(-3, 4) ** 2).astype(np.float32)
    taps /= taps.sum()
    whole = np.empty_like(d)
    _sweep(d, taps, coef, whole, 1, 1)
    for threads in (1, 4, 6, 64):
        cut = _tiles(nz, ny, threads)
        out = np.full_like(d, np.nan)
        _sweep(d, taps, coef, out, *cut)
        np.testing.assert_array_equal(out, whole, err_msg=str(cut))


def test_denormals_are_zero_inside_the_solve_only():
    """On every worker, also those that ran before, or the bytes would follow the thread
    count; and not after it, where ``clamp_min(1e-40)`` has to stay above zero."""
    faint = torch.full((3_000_000,), 2e-39).numpy()

    def left():
        out = np.ones_like(faint)
        with numba_threads():
            _halve(faint, out)
        return int((out != 0).sum())

    assert left() == faint.size
    with _denormals_as_zero():
        assert left() == 0
    assert left() == faint.size
    assert float(torch.zeros(1).clamp_min(1e-40)) > 0


@numba.njit(parallel=True)
def _halve(x, out):
    for i in numba.prange(x.size):
        out[i] = x[i] * np.float32(0.5)
