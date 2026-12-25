"""The CPU Horn-Schunck solve: same bytes however its tiles are cut, fast on faint tails."""

import subprocess
import sys

import numpy as np
import pytest

from fastfuncstuff.processing.hs_cpu import _sweep, _tiles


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


def test_tools_count_denormals_as_zero_on_every_thread():
    """In a process of its own, because the setting stays. Workers that exist before it never
    get it, so the results would follow the thread count."""
    code = """
import torch
from fastfuncstuff.cli_utils import setup_device
setup_device("cpu,3")
x = torch.full((3_000_000,), 2e-39)
assert torch.get_num_threads() == 3 and int((x * 0.5 != 0).sum()) == 0
"""
    subprocess.run([sys.executable, "-c", code], check=True)
