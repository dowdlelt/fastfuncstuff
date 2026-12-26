"""The fused CPU volume steps against the torch expressions they stand in for."""

import numpy as np
import pytest
import torch
from scipy import ndimage

from fastfuncstuff.processing import cost, formwarp, optiwarp
from fastfuncstuff.processing import volume_cpu as vc

SHAPES = [(23, 31, 37), (2, 19, 40), (17, 1, 5)]


def _volumes(shape, n, dtype=torch.float32):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(shape, generator=g, dtype=dtype) for _ in range(n)]


@pytest.fixture
def torch_only(monkeypatch):
    """Calls ``fn`` with the fused kernels switched off."""

    def run(fn, *args):
        with monkeypatch.context() as m:
            for module in (cost, formwarp, optiwarp):
                m.setattr(module, "_fused_on_cpu", lambda *_: False)
            return fn(*args)

    return run


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sigma", [0.5, 1.5, 4.0, (0.0, 1.0, 2.5)])
@pytest.mark.parametrize("shape", SHAPES)
def test_smoothing_is_three_single_axis_passes(shape, sigma, dtype):
    bank = torch.stack(_volumes(shape, 2, dtype))[None]
    want = bank
    for axis, s in zip((2, 3, 4), (sigma,) * 3 if isinstance(sigma, float) else sigma, strict=True):
        if bank.shape[axis] > 1 and s > 0:
            kernel = cost._make_kernel_1d("gauss", s, bank.device)
            want = cost._conv1d_along_axis(want, kernel, axis, 2)
    assert torch.equal(cost._separable_smooth_3d(bank, sigma), want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", SHAPES)
def test_ants_blurs_are_three_single_axis_passes(shape, dtype, torch_only):
    a, *field = _volumes(shape, 4, dtype)
    got = [*formwarp._smooth_field(*field, 1.7, "discrete")]
    want = [*torch_only(formwarp._smooth_field, *field, 1.7, "discrete")]
    got.append(formwarp._smooth_image(a, 2.0, "recursive"))
    want.append(torch_only(formwarp._smooth_image, a, 2.0, "recursive"))
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g, w)


@pytest.mark.parametrize("out", [(12, 9, 50), (46, 62, 74), (23, 1, 3), (1, 5, 1)])
def test_moving_to_a_level_grid_is_a_trilinear_sample(out, torch_only):
    """On finer and coarser grids, single-voxel axes and points past the ends."""
    vols = tuple(_volumes((23, 31, 37), 2, torch.float64))
    step = (1.5, 0.5, 0.75)
    at = [
        ((n - 1) / 2 + (np.arange(m) - (m - 1) / 2) * s).clip(0, n - 1)
        for n, m, s in zip(vols[0].shape, out, step, strict=True)
    ]
    grid = np.stack(np.meshgrid(*at, indexing="ij"))
    for got in (
        formwarp._itk_sample(vols, out, step),
        torch_only(formwarp._itk_sample, vols, out, step),
    ):
        for g, v in zip(got, vols, strict=True):
            want = ndimage.map_coordinates(v.numpy(), grid, order=1, mode="nearest")
            np.testing.assert_allclose(g.numpy(), want, atol=1e-12)


def test_smoothing_gradient():
    x = _volumes((6, 7, 5), 1, torch.float64)[0].requires_grad_()
    assert torch.autograd.gradcheck(lambda v: cost._separable_smooth_3d(v, (1.0, 0.0, 0.7)), x)


@pytest.mark.parametrize("shape", SHAPES)
def test_flow_steps_give_the_same_bytes(shape, torch_only):
    a, b, x, y, z = _volumes(shape, 5)
    for fn, args in (
        (formwarp._grad3, (a,)),
        (optiwarp._flow_demons, (a, b, (x, y, z), 0.7)),
    ):
        for got, want in zip(fn(*args), torch_only(fn, *args), strict=True):
            assert torch.equal(got, want), fn.__name__
    assert optiwarp._max_norm((x, y, z)) == torch_only(optiwarp._max_norm, (x, y, z))


def test_local_correlation_scores(torch_only):
    a, b, w = _volumes((23, 31, 37), 3)
    w = w.abs()
    fixed = cost._smoothed_weighted_fixed_moments_3d(b, w, 1.5, "gauss")
    args = (a, b, w, 1.5, "gauss", fixed)
    moments = cost._smoothed_weighted_moments_3d_from_fixed(*args)
    for got, want in zip(
        moments, torch_only(cost._smoothed_weighted_moments_3d_from_fixed, *args), strict=True
    ):
        assert torch.equal(got, want)
    for fn in (
        cost._lpa_from_moments,
        cost._lpc_from_moments,
        optiwarp._mean_square_correlation,
    ):
        got, want = fn(moments, w), torch_only(fn, moments, w)
        np.testing.assert_allclose(float(got), float(want), rtol=1e-5, err_msg=fn.__name__)


def test_a_score_that_needs_a_gradient_keeps_it():
    a, b, w = _volumes((9, 10, 11), 3)
    a.requires_grad_()
    cost.lpa_correlation(a, b, w.abs(), sigma=1.0).backward()
    assert a.grad is not None and float(a.grad.abs().max()) > 0


def test_largest_norm_sees_every_position():
    for i in (0, 15, 16, 36):
        v = torch.zeros(3, 4, 5, 37)
        v[1, 3, 2, i] = -7.0
        assert vc.largest_norm_cpu(*v) == 7.0


@pytest.mark.parametrize("radius", [1.0, 1.5, 2.25])
def test_ball_median_sorts_every_neighbourhood(radius):
    """Against a plain sort, on rows shorter and longer than the kernel's strip, with ties,
    and as thin as one slice."""
    from fastfuncstuff.processing.weight import _median_filter_ball

    k = int(np.ceil(radius))
    g = np.mgrid[-k : k + 1, -k : k + 1, -k : k + 1].reshape(3, -1).T
    offs = g[(g**2).sum(1) <= radius**2]
    rng = np.random.default_rng(0)
    for shape in ((7, 9, 5), (1, 6, 64), (4, 5, 131)):
        v = np.round(rng.gamma(2.0, 4.0, shape)).astype(np.float32)
        at = np.indices(shape).reshape(3, 1, -1) + offs.T[:, :, None]
        near = [np.clip(a, 0, n - 1) for a, n in zip(at, shape, strict=True)]
        want = np.sort(v[tuple(near)], axis=0)[(len(offs) - 1) // 2].reshape(shape)
        got = _median_filter_ball(torch.from_numpy(v), radius)
        np.testing.assert_array_equal(got.numpy(), want)


def test_median_network_finds_the_lower_median_of_any_count():
    """0-1 principle: a network that sorts every split of zeros and ones sorts everything."""
    for n in range(1, 14):
        pairs, middle = vc._median_network(n)
        v = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
        want = np.sort(v, axis=1)[:, (n - 1) // 2]
        for i, j in pairs:
            v[:, i], v[:, j] = np.minimum(v[:, i], v[:, j]), np.maximum(v[:, i], v[:, j])
        np.testing.assert_array_equal(v[:, middle], want)
