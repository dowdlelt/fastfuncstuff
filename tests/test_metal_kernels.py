"""The one-pass Metal kernels give what the CPU paths they replace give."""

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import cost_blok as cb
from fastfuncstuff.processing.affine import sample_affine_at_points_batched
from fastfuncstuff.processing.blur import blur_4d

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal kernels")
CPU, MPS = torch.device("cpu"), torch.device("mps")


@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("preserve", [False, True])
def test_masked_diffusion_matches_cpu(order, preserve):
    """Every axis its own length and FWHM: the grid's shape reaching the shader scrambled
    (Python ints arrive as 64 bits) gave plausible nonsense at 1.5x the data's maximum."""
    rng = np.random.default_rng(0)
    x = np.asarray(rng.standard_normal((21, 34, 13, 19)) * 10 + 500, np.float32, order=order)
    m = rng.random(x.shape[:3]) > 0.3  # ragged, and touching every face of the grid
    x.flags.writeable = False  # a memmapped input
    kw = dict(mask=m, preserve=preserve)
    want = blur_4d(x, (2.0, 2.5, 3.0), (6.0, 5.0, 7.0), device=CPU, **kw)
    got = blur_4d(x, (2.0, 2.5, 3.0), (6.0, 5.0, 7.0), device=MPS, **kw)
    np.testing.assert_allclose(got, want, rtol=2e-6, atol=1e-3)


@pytest.mark.parametrize("shape", [(40, 36, 30), (3, 70, 60)])
def test_blok_scores_match_float64(shape):
    """Poses inside, half outside and wholly outside the source, on a volume whose mean is
    100x its spread, where raw float32 second moments cancel."""
    g = torch.Generator().manual_seed(0)

    def smooth_noise():
        v = torch.rand(1, 1, *shape, generator=g)
        for _ in range(2):
            v = torch.nn.functional.avg_pool3d(v, 3, 1, 1, count_include_pad=False)
        return (v - v.mean())[0, 0] / v.std()

    source = smooth_noise()
    base = source + 0.5 * smooth_noise()
    source = source + 100.0
    nz, ny, nx = shape
    zyx = torch.cartesian_prod(*(torch.arange(n) for n in shape))
    pts = zyx.flip(1).float()
    weight = torch.rand(len(pts), generator=g)
    mats = torch.eye(4).repeat(12, 1, 1)
    mats[1:, :3, :3] += 0.02 * torch.randn(11, 3, 3, generator=g)
    mats[:, :3, 3] = torch.linspace(0, 1.2, 12)[:, None] * torch.tensor([nx, ny / 4, 0.3])
    bloks = cb.assign_bloks_points(pts, "tohd", 5.0, device=CPU)

    want = cb.local_pearson_value_batched_prepared(
        cb.prepare_local_pearson_batched(base.double().reshape(-1), weight.double(), bloks),
        sample_affine_at_points_batched(source.double(), mats.double(), pts.double()),
    )
    prep = cb.prepare_local_pearson_batched(base.reshape(-1).to(MPS), weight.to(MPS), bloks)
    points = cb.sorted_blok_points(prep, pts.to(MPS))
    got = cb.affine_local_pearson_fused(prep, source.to(MPS), mats.to(MPS), points)
    assert want.abs().max() > 0.3 and want[-1] == 0
    torch.testing.assert_close(got.cpu().double(), want, rtol=0, atol=2e-3)


@pytest.mark.parametrize("shape", [(23, 30, 41), (2, 5, 60), (1, 40, 30)])
@pytest.mark.parametrize("n_iter", [1, 20])
def test_horn_schunck_matches_cpu(shape, n_iter):
    """Unequal axes, one shorter than the kernel, and a single slice."""
    from fastfuncstuff.processing.optiwarp import _flow_hs

    g = torch.Generator().manual_seed(0)
    warped, fixed, *grad = torch.randn(5, *shape, generator=g)
    want = _flow_hs(warped, fixed, tuple(grad), 1.0, n_iter)
    got = _flow_hs(warped.to(MPS), fixed.to(MPS), tuple(c.to(MPS) for c in grad), 1.0, n_iter)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-5, atol=2e-6)
