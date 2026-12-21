import torch

from fastfuncstuff.processing.compose_cpu import compose_linear
from fastfuncstuff.processing.nwarpforge import NonlinearWarp, compose_warp_then_warp


def test_fused_composition_matches_double_precision():
    """Displacements past every face included: ``b`` holds its border value there."""
    g = torch.Generator().manual_seed(0)
    a = tuple(4 * torch.randn(9, 11, 14, generator=g) for _ in range(3))
    b = tuple(4 * torch.randn(9, 11, 14, generator=g) for _ in range(3))
    got = compose_linear(a, b)
    assert got is not None
    double = [NonlinearWarp(*(c.double() for c in f), {}) for f in (a, b)]
    want = compose_warp_then_warp(*double)  # float64 takes the grid_sample route
    for u, v in zip(got, (want.xd, want.yd, want.zd), strict=True):
        torch.testing.assert_close(u.double(), v, rtol=0, atol=2e-5)


def test_fused_composition_declines_autograd():
    f = tuple(torch.zeros(4, 4, 4, requires_grad=True) for _ in range(3))
    assert compose_linear(f, f) is None
