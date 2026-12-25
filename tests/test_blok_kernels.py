"""One-pass local Pearson (sample, sum, and the gradient back) against sampling, storing and
autograd in float64."""

import pytest
import torch

from fastfuncstuff.processing import cost_blok as cb
from fastfuncstuff.processing.affine import sample_affine_at_points_batched

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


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
    torch.testing.assert_close(got.detach().cpu().double(), want.detach(), rtol=0, atol=5e-3)
    a, b = m.grad.cpu().double()[:, :3], m64.grad[:, :3]
    assert b[:8].abs().amax(dim=(1, 2)).min() > 0
    assert ((a - b).norm(dim=(1, 2)) <= 0.02 * b.norm(dim=(1, 2)) + 1e-6).all()
    assert (m.grad.cpu()[:, 3] == 0).all()
