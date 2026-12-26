"""ffs_formwarp's Metal kernels against its compiled CPU ones, which have their own tests."""

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import formwarp as fw
from fastfuncstuff.processing.ants_metrics import ants_intensities, ants_update
from fastfuncstuff.processing.cost import _conv1d_along_axis

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal kernels")

SHAPE = (21, 26, 23)
CPU, MPS = torch.device("cpu"), torch.device("mps")


def _field(size, seed, shape=SHAPE):
    g = torch.Generator().manual_seed(seed)
    noise = [torch.randn(shape, generator=g) for _ in range(3)]
    return tuple(size * c / c.abs().max() for c in (fw._smooth_image(v, 1.5) for v in noise))


def _images():
    """Mostly background, as a brain is, and lined up only in part."""
    g = torch.Generator().manual_seed(3)
    f = (fw._smooth_image(torch.rand(SHAPE, generator=g), 1.0) - 0.5).clamp(min=0)
    m = (f + 0.02 * torch.rand(SHAPE, generator=g)) * (f > 0)
    return f / f.max(), m / m.max()


def _both(fn, *args):
    """``fn`` on each device, as flat lists of CPU tensors."""

    def move(v, d):
        if isinstance(v, torch.Tensor):
            return v.to(d)
        return tuple(move(c, d) for c in v) if isinstance(v, tuple) else v

    def flat(v):
        return [v.cpu()] if isinstance(v, torch.Tensor) else [t for c in v for t in flat(c)]

    return (flat(fn(*move(args, d))) for d in (CPU, MPS))


def _same(fn, *args, tol=2e-5):
    cpu, mps = _both(fn, *args)
    assert len(cpu) == len(mps) > 0
    for a, b in zip(cpu, mps, strict=True):
        scale = max(float(a.abs().max()), 1e-12)
        assert float((a - b).abs().max()) / scale < tol


def test_fields():
    d, u = _field(3.0, 0), _field(0.4, 1)  # 3 voxels: points leave the grid on every side
    _same(lambda a, b: fw._compose_update(a, b, 0.37), u, d)
    _same(lambda a: torch.tensor([fw._peak_length(a)]), d)
    _same(lambda a, b: fw._invert_field_itk(a, b), _field(1.0, 2), None, tol=1e-4)
    _same(lambda a, b: fw._invert_field_itk(a, b), _field(1.0, 2), _field(0.2, 4), tol=1e-4)


def test_images():
    f, _ = _images()
    _same(fw._warp_diff, f, *_field(3.0, 0))
    for factors in ((2, 2, 2), (1, 3, 2)):
        level = fw._itk_level_shape(SHAPE, factors)
        _same(lambda v, d, k=factors: fw._warp_level_from_full(v, *d, k), f, _field(2.0, 5, level))
    _same(lambda v: fw._warp_level_from_full(v[:1], *_like(v), (1, 2, 2)), f)


def _like(v):
    """No displacement, on a single slice at half size."""
    return tuple(torch.zeros((1, SHAPE[1] // 2, SHAPE[2] // 2), device=v.device) for _ in range(3))


def test_the_shared_blur():
    f, m = _images()
    stack = torch.stack((f, m, f * m))[None]
    for taps in (3, 11, 61):  # the last is wider than the volume
        k = torch.exp(-(torch.linspace(-2, 2, taps) ** 2))
        for axis in (2, 3, 4):
            _same(lambda v, w, a=axis: _conv1d_along_axis(v, w, a, 3), stack, k / k.sum())


@pytest.mark.parametrize("masked", [False, True])
def test_forces(masked):
    f, m = _images()
    w = torch.ones(SHAPE)
    if masked:
        w[: SHAPE[0] // 3] = 0
    _same(lambda a, b, c: fw._local_cc_update(a, b, c, 3), f, m, w, tol=2e-3)  # small differences
    # The bins are cut where rounding cannot move a voxel across: a few thousand levels.
    f, m = (torch.round(v * 27 * 64 + 0.5) / (27 * 64 + 1) for v in (f, m))
    for metric in ("mse", "demons", "mi"):
        _same(
            lambda a, b, c, k=metric: ants_update(a, b, c, k, fw._itk_gradient, 32),
            f, m, w, tol=1e-3,
        )  # fmt: skip


def test_intensities():
    _same(lambda a, b: ants_intensities(a, b, (0.01, 0.99), True), *_images())


def test_b_spline_smoothing():
    from fastfuncstuff.processing.bspline_field import BSplineFieldSmoother

    trust = (torch.rand(SHAPE, generator=torch.Generator().manual_seed(6)) - 0.3).clamp(min=0)
    for conf in (None, trust):
        _same(
            lambda d, c: BSplineFieldSmoother(SHAPE, (3, 5, 4), device=d[0].device)(d, c),
            _field(1.0, 7), conf,
        )  # fmt: skip


def test_a_tilted_grid():
    a = np.deg2rad(25.0)
    axes = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    tilt = fw._tilt(axes, (2.0, 2.0, 2.4))
    ruler = fw._ruler(tilt)
    f, m = _images()
    _same(lambda v: fw._tilted_gradient(v, tilt), f)
    _same(
        lambda a, b, w: fw._local_cc_update(a, b, w, 2, tilt=tilt),
        f,
        m,
        torch.ones(SHAPE),
        tol=1e-3,
    )
    _same(lambda d: fw._invert_field_itk(d, None, ruler=ruler), _field(2.0, 9))
    long = [fw._peak_length(tuple(c.to(d) for c in _field(2.0, 9)), ruler) for d in (CPU, MPS)]
    assert long[0] == pytest.approx(long[1], rel=1e-6)


def test_a_whole_fit():
    fixed, moving = _images()[0], torch.roll(_images()[0], 1, dims=2)
    for metric in ("cc", "mi"):
        cfg = fw.SynConfig(metric=metric, iterations=(12, 6), shrink_factors=(2, 1),
                           smoothing_sigmas=(1.0, 0.0), verb=0)  # fmt: skip
        a, b = (fw.formwarp(fixed, moving, config=cfg, device=d).fwd for d in (CPU, MPS))
        assert max(float((x - y.cpu()).abs().max()) for x, y in zip(a, b, strict=True)) < 0.05
        assert float(a[0].abs().max()) > 0.3


def test_the_value_beyond_an_image():
    v = fw._smooth_image(torch.rand(SHAPE, generator=torch.Generator().manual_seed(1)), 1.0) - 0.4
    d = _field(6.0, 3)  # far enough for points to leave the grid
    _same(lambda a, b: fw._warp_level_from_full(a, *b, (1, 1, 1), -0.4), v, d)
