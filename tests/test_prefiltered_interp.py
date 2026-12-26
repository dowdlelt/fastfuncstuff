"""Tabled kernels: the filter really undoes the kernel, every route gives one answer, and
ANTs' kernels are ITK's."""

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import prefiltered_interp as P
from fastfuncstuff.processing.grid import _resample_aligned
from fastfuncstuff.processing.interp import _separable_resample_3d, wsinc5_resample_3d
from fastfuncstuff.processing.numba_kernels import prefilter_cpu

names = pytest.mark.parametrize("name", P.PREFILTERED)
every = pytest.mark.parametrize("name", P.TAPS)


def _grid(shape):
    return torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij")


@names
@pytest.mark.parametrize("shape", [(21, 40, 35), (6, 64, 64), (1, 9, 40), (2, 3, 1)])
def test_band_solve_matches_the_matrix(name, shape):
    """Two sweeps against the inverse matrix: thin axes, more and fewer than 32 rows, and a
    64 x 64 plane, which is stored with a gap."""
    vol = torch.randn(shape, generator=torch.Generator().manual_seed(1)) + 100
    flat, sz = prefilter_cpu(vol.numpy(), name)
    nz, ny, nx = shape
    got = np.stack([flat[k * sz : k * sz + ny * nx] for k in range(nz)]).reshape(shape)
    want = P.prefilter(vol.double(), name).numpy()
    # float32 rounding on a mean of 100: 9e-4 measured, as the matrix product in float32
    np.testing.assert_allclose(got, want, atol=2e-3)


@names
def test_passes_through_every_sample(name):
    """Border voxels included: there the filter must undo the clamped-edge rule too. The
    nudge keeps the points off the exact nodes, which a coefficient lookup would get wrong."""
    vol = torch.randn(9, 40, 33, generator=torch.Generator().manual_seed(2))
    z, y, x = _grid(vol.shape)
    for eps in (0.0, 5e-5):
        out = _separable_resample_3d(vol, x + eps, y + eps, z + eps, name)
        torch.testing.assert_close(out, vol, atol=2e-3 if eps else 2e-5, rtol=0)


@every
def test_routes_agree_and_outside_is_zero(name):
    vol = torch.randn(14, 30, 27, generator=torch.Generator().manual_seed(3))
    z, y, x = _grid((16, 32, 29))
    x, y, z = 1.01 * x - 0.9, 0.98 * y - 0.3, 0.97 * z - 0.77
    fast = _separable_resample_3d(vol, x, y, z, name)
    torch_route = _separable_resample_3d(vol.double(), x.double(), y.double(), z.double(), name)
    torch.testing.assert_close(fast, torch_route.float(), atol=1e-5, rtol=0)
    assert not fast[(x < -0.5) | (z < -0.5) | (z > 13.5)].any()
    two = _separable_resample_3d(torch.stack([vol, 2 * vol]), x, y, z, name)
    torch.testing.assert_close(two, torch.stack([fast, 2 * fast]), atol=1e-5, rtol=0)
    m = np.array([[1.01, 0, 0, -0.9], [0, 0.98, 0, -0.3], [0, 0, 0.97, -0.77]])
    aligned = _resample_aligned(vol[None], m, (16, 32, 29), name, 1)[0]
    torch.testing.assert_close(aligned, fast, atol=1e-5, rtol=0)


@every
def test_gradient_reaches_the_coordinates(name, monkeypatch):
    # gradcheck goes backward twice, which the compiled gather (once warm) cannot
    monkeypatch.setenv("FFS_NWARP_NO_COMPILE", "1")
    vol = torch.randn(8, 9, 10, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    z, y, x = (c.double()[2:5, 2:5, 2:5] + 0.3 for c in _grid(vol.shape))
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: _separable_resample_3d(vol, x, y, z, name), x)


def test_quintic_omoms_beats_wsinc5_on_a_fine_wave():
    """0.35 cycles a voxel, half a voxel off: the case the filter is for."""
    z, y, x = _grid((5, 5, 200))
    wave = torch.cos(2 * torch.pi * 0.35 * x)
    at = x + 0.5
    truth = torch.cos(2 * torch.pi * 0.35 * at)
    inner = (2, 2, slice(20, -20))
    err = {
        "omoms5": (_separable_resample_3d(wave, at, y, z, "omoms5") - truth)[inner].abs().max(),
        "wsinc5": (wsinc5_resample_3d(wave, at, y, z) - truth)[inner].abs().max(),
    }
    assert err["omoms5"] < 0.5 * err["wsinc5"], err


def _points(n, k=400):
    """Anywhere within half a voxel of an ``n``-voxel axis, so every edge rule is used."""
    g = np.random.default_rng(5)
    return g.uniform(-0.5, np.array(n)[:, None] - 0.5001, (3, k))


@pytest.mark.parametrize("order", [3, 5])
def test_b_splines_are_scipys_mirrored_ones(order):
    from scipy.ndimage import map_coordinates

    vol = np.random.default_rng(6).standard_normal((9, 17, 12))
    at = _points(vol.shape)
    want = map_coordinates(vol, at, order=order, mode="mirror")
    z, y, x = torch.from_numpy(at)
    got = _separable_resample_3d(torch.from_numpy(vol), x, y, z, f"bspline{order}")
    np.testing.assert_allclose(got, want, atol=1e-10)


WINDOWS = {  # itk::Function::*WindowFunction<3>
    "lanczos": lambda x: np.sinc(x / 3),
    "hamming": lambda x: 0.54 + 0.46 * np.cos(np.pi * x / 3),
    "welch": lambda x: 1 - x * x / 9,
    "cosine": lambda x: np.cos(np.pi * x / 6),
    "blackman": lambda x: 0.42 + 0.5 * np.cos(np.pi * x / 3) + 0.08 * np.cos(2 * np.pi * x / 3),
}


@pytest.mark.parametrize("name", WINDOWS)
def test_sincs_are_itks_with_nothing_outside(name):
    """Every voxel less than three away, its weight as it comes: ITK does not rescale the
    sum to 1, so a flat image does not stay flat."""
    vol = 50 + np.random.default_rng(7).standard_normal((9, 17, 12))
    at = _points(vol.shape)

    def weight(p, n):
        d = p[:, None] - np.arange(n)
        return np.where(np.abs(d) < 3, WINDOWS[name](d) * np.sinc(d), 0.0)

    want = np.einsum(
        "zyx,pz,py,px->p", vol, *(weight(p, n) for p, n in zip(at, vol.shape, strict=True))
    )
    z, y, x = torch.from_numpy(at)
    got = _separable_resample_3d(torch.from_numpy(vol), x, y, z, name)
    np.testing.assert_allclose(got, want, atol=1e-4)  # the polynomials are good to 4e-8 of 50
