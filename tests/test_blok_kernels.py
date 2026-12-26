"""One-pass local Pearson (sample, sum, and the gradient back) against sampling, storing and
autograd in float64."""

import pytest
import torch

from fastfuncstuff.processing import cost_blok as cb
from fastfuncstuff.processing.affine import sample_affine_at_points_batched

METAL = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu), pytest.param("mps", marks=METAL)]


def _problem(shape):
    """Poses from on the base to off it, and a mean 100x the spread."""
    g = torch.Generator().manual_seed(0)
    base = torch.randn(shape, generator=g).cumsum(1).cumsum(2) / 20
    source = base + 0.5 * torch.randn(shape, generator=g) + 100.0
    nz, ny, nx = shape
    pts = torch.cartesian_prod(*(torch.arange(n) for n in shape)).flip(1).float()
    weight = torch.rand(len(pts), generator=g)
    mats = torch.eye(4).repeat(12, 1, 1)
    mats[1:, :3, :3] += 0.02 * torch.randn(11, 3, 3, generator=g)
    # Off the lattice: on it, the slope of a trilinear sample is not defined.
    mats[:, :3, 3] = torch.linspace(0.03, 1.2, 12)[:, None] * torch.tensor([nx, ny / 4, 0.3])
    bloks = cb.assign_bloks_points(pts, "tohd", 5.0, device=torch.device("cpu"))
    return base.reshape(-1), source, pts, weight, mats, bloks


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ppow", [1.0, 1.5])
@pytest.mark.parametrize("shape", [(20, 24, 28), (2, 30, 31)])
def test_fused_scores_and_gradients_match_sampling_then_autograd(device, shape, ppow):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    base, source, pts, weight, mats, bloks = _problem(shape)
    m64 = mats.double().requires_grad_()
    want = cb.local_pearson_value_batched_prepared(
        cb.prepare_local_pearson_batched(base.double(), weight.double(), bloks),
        sample_affine_at_points_batched(source.double(), m64, pts.double()),
        ppow,
    )
    want.sum().backward()

    prep = cb.prepare_local_pearson_batched(base.to(device), weight.to(device), bloks)
    points = cb.sorted_blok_points(prep, pts.to(device))
    m = mats.clone().to(device).requires_grad_()
    got = cb.affine_local_pearson_fused(prep, source.to(device), m, points, ppow)
    got.sum().backward()

    assert want.abs().max() > 0.3 and want[-1] == 0  # the last pose is off the source
    torch.testing.assert_close(got.detach().cpu().double(), want.detach(), rtol=0, atol=1e-5)
    with torch.no_grad():  # the CPU's one-pass score, and a population past the host's share
        plain = cb.affine_local_pearson_fused(prep, source.to(device), m, points, ppow)
        many = cb.affine_local_pearson_fused(
            prep, source.to(device), m.repeat(400, 1, 1), points, ppow
        )
    torch.testing.assert_close(plain, got.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(many[-12:], plain, rtol=0, atol=1e-6)
    a, b = m.grad.cpu().double()[:, :3], m64.grad[:, :3]
    assert b[:8].abs().amax(dim=(1, 2)).min() > 0
    assert ((a - b).norm(dim=(1, 2)) <= 1e-3 * b.norm(dim=(1, 2)) + 1e-6).all()
    assert (m.grad.cpu()[:, 3] == 0).all()


@pytest.mark.parametrize("bloktype", ["tohd", "rhdd", "cube"])
@pytest.mark.parametrize("radius", [4.0, 6.54321])
def test_every_voxel_goes_to_its_nearest_blok_and_a_tie_to_the_first(bloktype, radius):
    """2 mm voxels against a 4 mm radius: a third of them sit exactly between bloks, and the
    CPU and CUDA used to split those by rounding."""
    import numpy as np

    from fastfuncstuff.processing import blok_cpu

    shape, vox = (13, 17, 11), (2.0, 2.0, 3.0)
    lat = np.array(cb._lattice(bloktype, radius)[0])
    k, j, i = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    xyz = np.stack([i.ravel() * vox[0], j.ravel() * vox[1], k.ravel() * vox[2]], axis=1)
    # Brute force over every centre within reach, in (p, q, r) order.
    span = np.arange(-12, 13)
    pqr = np.array([(p, q, r) for p in span for q in span for r in span])
    d2 = ((xyz[:, None] - (pqr @ lat.T)[None]) ** 2).sum(-1)
    first = (d2 <= d2.min(axis=1, keepdims=True) + 1e-9).argmax(axis=1)
    _, want = np.unique(first, return_inverse=True)

    inv = np.linalg.inv(lat)
    got, nblok, _ = blok_cpu.assign(None, shape, vox, lat, inv, bloktype, radius, None, 1)
    kept = got >= 0
    assert kept.mean() > 0.5  # the rest are in sparse bloks
    np.testing.assert_array_equal(got[kept], want[kept])
    assert nblok == want.max() + 1
    points, _, _ = blok_cpu.assign(xyz, None, vox, lat, inv, bloktype, radius, None, 1)
    np.testing.assert_array_equal(points, got)


def test_masked_voxels_do_not_fill_a_blok():
    mask = torch.zeros(12, 12, 12)
    mask[:, :, :6] = 1
    whole = cb.assign_bloks((12, 12, 12), bloktype="cube", blokrad=3.0)
    half = cb.assign_bloks((12, 12, 12), bloktype="cube", blokrad=3.0, mask=mask)
    assert (half.index.reshape(12, 12, 12)[:, :, 6:] == -1).all()
    assert half.nblok == whole.nblok
