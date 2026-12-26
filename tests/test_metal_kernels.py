"""The one-pass Metal kernels give what the CPU paths they replace give."""

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import cost_blok as cb
from fastfuncstuff.processing.affine import sample_affine_at_points_batched
from fastfuncstuff.processing.blur import blur_4d
from fastfuncstuff.processing.prefiltered_interp import TAPS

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


@pytest.mark.parametrize("extra", ["none", "overlap", "combined"])
def test_a_small_call_scores_the_same_on_the_cpu_twin(extra, monkeypatch):
    """The search mixes scores from both devices, so the twin has to carry every term of the
    cost, the matrix onto the sampled grid and the gradient, not just the correlation."""
    import fastfuncstuff.processing.allineate as al
    from fastfuncstuff import utils

    g = torch.Generator().manual_seed(3)
    base = al._separable_smooth_3d(torch.randn(28, 30, 32, generator=g), 1.5)
    source = al._separable_smooth_3d(base + 0.02 * torch.randn(base.shape, generator=g), 0.6)
    ctx = al.CostContext(name="lpa", blokrad_mm=5.0)
    if extra == "overlap":
        cover = torch.zeros_like(base)
        cover[4:-4, 4:-4, 4:-4] = 1.0
        ctx = al.replace(ctx, ov_weight=0.4, src_cov=cover.to(MPS), base_dom=(cover > 0).to(MPS),
                         ov_denom=float(cover.sum()))  # fmt: skip
    elif extra == "combined":
        clip = (float(base.min()), float(base.max()))
        ctx = al.replace(ctx, micho=(0.4, 0.2, 0.2, 0.4), base_clip=clip, source_clip=clip)
    weight = torch.rand(base.shape, generator=g).to(MPS)
    sample = al._build_sample_set(base.to(MPS), weight, (1.0, 1.0, 1.0), 1.0, ctx.bloktype, MPS)
    to_stage = torch.eye(4)
    to_stage[0, 3] = 0.31
    cost = al._batched_sampled_cost(
        source.to(MPS), sample.points_xyz, base.to(MPS).reshape(-1)[sample.idx_flat],
        sample.weight_s, sample.blokset(5.0, MPS), ctx, to_stage.to(MPS),
    )  # fmt: skip
    poses = torch.eye(4).repeat(6, 1, 1)
    poses[:, :3, 3] = 3 * torch.rand(6, 3, generator=g) + 0.01
    poses[:, 0, 1] = 0.03

    def scores(limit):
        table = dict.fromkeys(utils._MPS_CPU_UP_TO, (limit, ""))
        monkeypatch.setattr(utils, "_MPS_CPU_UP_TO", table)
        with torch.no_grad():
            plain = cost(poses)
        m = poses.clone().requires_grad_()
        cost(m).sum().backward()
        assert plain.device == m.grad.device == CPU
        return plain, m.grad

    (metal, metal_grad), (host, host_grad) = scores(0), scores(float("inf"))
    assert host.std() > 0.01 and host_grad.norm() > 0
    torch.testing.assert_close(metal, host, rtol=0, atol=2e-3)
    assert (metal_grad - host_grad).norm() <= 2e-3 * host_grad.norm()


@pytest.mark.parametrize("n_points", [700, 40_001])
def test_overlap_sums_match_the_cpu(n_points):
    """Runs of 1024 points: fewer than one, and a last one of a single point."""
    from fastfuncstuff.metal_kernels import weighted_sums_metal
    from fastfuncstuff.processing.numba_kernels import affine_overlap_sum_cpu

    g = torch.Generator().manual_seed(0)
    cover = torch.rand(30, 41, 37, generator=g)
    pts = torch.rand(n_points, 3, generator=g) * torch.tensor([37.0, 41.0, 30.0])
    w = torch.rand(n_points, generator=g)
    mats = torch.eye(4).repeat(9, 1, 1)
    mats[:, :3, 3] = torch.linspace(0, 45, 9)[:, None]  # to wholly outside
    want = affine_overlap_sum_cpu(cover, mats, pts.numpy(), w.numpy())
    got = weighted_sums_metal(cover.to(MPS), mats.to(MPS), pts.to(MPS), w.to(MPS)).cpu()
    assert want[0] > 0.2 * n_points and want[-1] == 0
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-3)


def test_a_plain_weight_of_a_very_large_volume():
    """Metal's quantile raises above 2**24 values, which a 0.7 mm head exceeds."""
    from fastfuncstuff.processing.weight import compute_weight_image

    v = torch.rand(260, 260, 260, generator=torch.Generator().manual_seed(0)) + 1
    got = compute_weight_image(v.to(MPS), edge_fraction=0.0)
    assert got.device.type == "mps"
    torch.testing.assert_close(got.cpu(), compute_weight_image(v, edge_fraction=0.0))


def _scattered(n=40_000, shape=(30, 41, 37), seed=0):
    """A volume and points in it, on its nodes, near every face and beyond them."""
    g = torch.Generator().manual_seed(seed)
    vol = 1000 + 100 * torch.randn(shape, generator=g)
    size = torch.tensor(shape[::-1], dtype=torch.float32)
    pts = torch.rand(n, 3, generator=g) * (size + 4) - 2.5
    pts[: n // 8] = pts[: n // 8].round()
    return vol, pts


@pytest.mark.parametrize("kernel", ["wsinc5", "heptic", "quintic", "cubic", *TAPS])
def test_one_pass_resampling_matches_the_cpu(kernel, monkeypatch):
    """Weights, clamped edges, nodes and the zeros outside, for a volume and for channels."""
    from fastfuncstuff.processing import interp

    def forbidden(device, op):
        raise AssertionError("left the one-pass route")

    vol, pts = _scattered()
    want = interp._separable_resample_3d(vol, *pts.T, kernel)
    assert 0.05 < (want == 0).float().mean() < 0.5
    monkeypatch.setattr(interp, "cpu_if_mps", forbidden)
    two = torch.stack([vol, 2 * vol]).to(MPS)
    got = interp._separable_resample_3d(two, *pts.to(MPS).T, kernel).cpu()
    assert torch.equal(got[0] == 0, want == 0)
    torch.testing.assert_close(got[0], want, rtol=0, atol=5e-3)  # 5e-6 of the mean
    torch.testing.assert_close(got[1], 2 * want, rtol=0, atol=1e-2)
    grid = [c.reshape(8, 50, 100) for c in pts.to(MPS).T]
    one = interp._separable_resample_3d(vol.to(MPS), *grid, kernel).cpu()
    torch.testing.assert_close(one.reshape(-1), want, rtol=0, atol=5e-3)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1e30])
def test_a_coordinate_that_is_nowhere_reads_zero(bad):
    """Metal compiles with fast maths, which may assume there are no NaNs."""
    from fastfuncstuff.processing.interp import _separable_resample_3d

    vol, pts = _scattered(4000)
    for axis in range(3):
        at = pts.clone()
        at[::7, axis] = bad
        out = _separable_resample_3d(vol.to(MPS), *at.to(MPS).T, "wsinc5").cpu()
        assert (out[::7] == 0).all() and torch.isfinite(out).all() and (out != 0).any()


def test_resampling_with_a_gradient_keeps_it():
    from fastfuncstuff.processing.interp import _separable_resample_3d

    vol, pts = _scattered(500)
    x, y, z = pts.to(MPS).T
    x = x.clone().requires_grad_()
    _separable_resample_3d(vol.to(MPS), x, y, z, "cubic").sum().backward()
    assert x.grad is not None and x.grad.abs().max() > 0
