"""The fused CPU separable resample (numba) against the torch gather it replaces."""

from __future__ import annotations

import pytest
import torch

from fastfuncstuff.processing import interp


def _torch_gather(source, x, y, z, kernel):
    """The torch route, eager: floor, weights, clamped taps, three-pass contraction."""
    kfn, _, _ = interp._KERNELS[kernel]
    h = interp._kernel_half_width(kernel)
    off = torch.arange(-(h - 1), h + 1)
    nz, ny, nx = source.shape[-3:]
    xb, yb, zb = x.floor(), y.floor(), z.floor()
    return interp._gather_contract(
        source,
        (xb.long()[:, None] + off).clamp(0, nx - 1),
        (yb.long()[:, None] + off).clamp(0, ny - 1),
        (zb.long()[:, None] + off).clamp(0, nz - 1),
        kfn(x - xb), kfn(y - yb), kfn(z - zb),
    )  # fmt: skip


def _points(n, shape, gen):
    # spans the edges (clamped taps) and includes exact grid nodes along one axis
    return [torch.rand(n, generator=gen) * (s + 1) - 1.0 for s in shape[::-1]]


@pytest.mark.parametrize("kernel", ["wsinc5", "cubic", "quintic", "heptic"])
def test_fused_matches_torch_gather(kernel):
    from fastfuncstuff.processing.numba_kernels import separable_resample_cpu

    gen = torch.Generator().manual_seed(0)
    src = torch.randn(9, 11, 13, generator=gen)
    x, y, z = _points(3000, src.shape, gen)
    x[:100] = x[:100].round()  # a sample on a node: the sinc's 0/0 tap
    got = separable_resample_cpu(src, x, y, z, kernel, interp._wsinc5_params())
    torch.testing.assert_close(got, _torch_gather(src, x, y, z, kernel), rtol=1e-5, atol=2e-5)


def test_fused_taper_cut_and_channels(monkeypatch):
    """A taper cut takes the per-tap trig path; channels share one set of weights."""
    from fastfuncstuff.processing.numba_kernels import separable_resample_cpu

    monkeypatch.setenv("AFNI_WSINC5_TAPERCUT", "0.3")
    monkeypatch.setenv("AFNI_WSINC5_RADIUS", "7")
    interp._wsinc5_params.cache_clear()
    try:
        gen = torch.Generator().manual_seed(1)
        src = torch.randn(3, 10, 12, 14, generator=gen)
        x, y, z = _points(2000, src.shape[1:], gen)
        got = separable_resample_cpu(src, x, y, z, "wsinc5", interp._wsinc5_params())
        want = _torch_gather(src, x, y, z, "wsinc5")
        torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-5)
    finally:
        monkeypatch.undo()
        interp._wsinc5_params.cache_clear()


def test_wsinc5_ten_taps_on_thin_multichannel_source(monkeypatch):
    """Repeated clamped indices contribute separately even on a one-slice slab."""
    from fastfuncstuff.processing.numba_kernels import separable_resample_cpu

    monkeypatch.setattr(interp, "_wsinc5_params", lambda: (5, 5.001, 0.0, False))
    gen = torch.Generator().manual_seed(7)
    src = torch.randn(2, 1, 6, 14, generator=gen)
    x, y, z = _points(256, src.shape[1:], gen)
    got = separable_resample_cpu(src, x, y, z, "wsinc5", interp._wsinc5_params())
    expected = torch.stack([_torch_gather(vol, x, y, z, "wsinc5") for vol in src])
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=2e-5)


@pytest.mark.parametrize("kernel", ["wsinc5", "cubic", "quintic", "heptic"])
@pytest.mark.parametrize(
    "shape",
    [
        (12, 64, 64),  # a plane is a multiple of 4 KB: copied with gaps between planes
        (11, 13, 21),  # every point is near some border
        (5, 9, 7),  # narrower than one row of lanes: the patch is copied out
    ],
)
def test_resample_matches_torch_gather_everywhere(kernel, shape):
    """Interior, folded x edges, clamped y/z edges, grid nodes and zeros outside."""
    gen = torch.Generator().manual_seed(3)
    src = torch.randn(*shape, generator=gen)
    x, y, z = [torch.rand(9000, generator=gen) * (s + 3) - 2.0 for s in shape[::-1]]
    for c in (x, y, z):
        c[:200] = c[:200].round()
    got = interp._separable_resample_3d(src, x, y, z, kernel)
    inside = torch.ones(9000, dtype=torch.bool)
    for c, s in zip((x, y, z), shape[::-1], strict=True):
        inside &= (c >= -0.5) & (c <= s - 0.5)
    want = _torch_gather(src, x, y, z, kernel) * inside
    assert 0 < int(inside.sum()) < 9000
    torch.testing.assert_close(got, want, rtol=1e-5, atol=5e-6)
    i, j, k = (c[:200].long() for c in (x, y, z))
    node = inside[:200]
    assert torch.equal(got[:200][node], src[k[node], j[node], i[node]])


def test_nan_does_not_cross_the_image_edge():
    """Rows are read a few samples past the last tap; never into the next row."""
    src = torch.ones(16, 16, 32)
    src[..., 0] = float("nan")
    p = torch.full((40,), 7.3)
    got = interp._separable_resample_3d(src, torch.linspace(20, 31.4, 40), p, p, "wsinc5")
    torch.testing.assert_close(got, torch.ones(40))
