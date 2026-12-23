"""Prefiltered interpolation: exact at the samples, faithful to wsinc5, better per read."""

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import prefiltered_interp as P
from fastfuncstuff.processing.interp import wsinc5_resample_3d


def _grid(shape, shift=(0.0, 0.0, 0.0)):
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij")
    return x + shift[2], y + shift[1], z + shift[0]


@pytest.mark.parametrize("name", P.KERNELS)
def test_passes_through_every_sample(name):
    """Border voxels included: the prefilter must undo the resampler's own edge rule."""
    vol = torch.randn(14, 17, 19, generator=torch.Generator().manual_seed(0))
    out = P.interpolate(vol, *_grid(vol.shape), name)
    # kb6's filter gains ~24 per axis, so float32 rounding is largest there.
    torch.testing.assert_close(out, vol, rtol=0, atol=5e-3 if name == "kb6" else 1e-3)


@pytest.mark.parametrize("name", P.KERNELS)
def test_constant_stays_constant(name):
    vol = torch.full((14, 17, 19), 100.0)
    x, y, z = _grid(vol.shape, (0.3, 0.45, 0.2))
    ok = (x <= 18.5) & (y <= 16.5) & (z <= 13.5)
    out = P.interpolate(vol, x, y, z, name)[ok]
    assert (out - 100).abs().max() < 0.05  # kb6 ripples by 6e-5 per axis


def test_wsinc5_matches_the_toolbox():
    vol = torch.randn(16, 18, 20, generator=torch.Generator().manual_seed(1))
    x, y, z = _grid(vol.shape, (0.37, -0.21, 0.5))
    torch.testing.assert_close(
        P.interpolate(vol, x, y, z, "wsinc5"), wsinc5_resample_3d(vol, x, y, z), rtol=0, atol=2e-5
    )


def test_quintic_omoms_beats_wsinc5_on_a_fine_wave():
    """0.35 cycles per voxel at a half-voxel shift, away from the borders."""
    n = 48
    t = torch.arange(n, dtype=torch.float32)
    w = 2 * np.pi * 0.35
    vol = torch.cos(w * t).expand(12, 12, n).contiguous()
    x, y, z = _grid(vol.shape, (0.0, 0.0, 0.5))
    want = torch.cos(w * x)
    err = {k: (P.interpolate(vol, x, y, z, k) - want)[:, :, 14:-14].abs().max() for k in P.KERNELS}
    assert err["omoms5"] < 0.5 * err["wsinc5"]
    assert err["kb6"] < 0.1 * err["wsinc5"]
    assert err["omoms3"] < err["heptic"]
