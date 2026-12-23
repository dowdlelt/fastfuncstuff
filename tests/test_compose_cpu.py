import pytest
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


def test_fused_image_warp_matches_double_precision():
    """Source and output grids differ, and some points leave the source on every side."""
    from fastfuncstuff.processing.compose_cpu import warp_linear
    from fastfuncstuff.processing.interp import warp_image_linear

    g = torch.Generator().manual_seed(2)
    src = torch.rand(10, 12, 13, generator=g)
    d = [3 * torch.randn(9, 14, 11, generator=g) for _ in range(3)]
    got = warp_linear(src, *d)
    want = warp_image_linear(src.double(), *(c.double() for c in d))
    assert got is not None and (want == 0).any()
    torch.testing.assert_close(got.double(), want, rtol=0, atol=2e-6)


@pytest.mark.parametrize("gradient_weight", [0.0, 2.0])
@pytest.mark.parametrize("shape", [(19, 27, 23), (3, 40, 9)])
def test_blocked_lucas_kanade_matches_double_precision(gradient_weight, shape):
    """Blocks, their halos and the clamped edges: same flow as whole-volume box smoothing, on
    an axis shorter than the box too."""
    from fastfuncstuff.processing.optiwarp import _flow_lk, _grad3

    g = torch.Generator().manual_seed(4)
    fixed = torch.rand(shape, generator=g)
    warped = fixed + 0.2 * torch.rand(shape, generator=g)
    weight = (torch.rand(shape, generator=g) > 0.3).float()

    def flow(cast):
        f, w = cast(fixed), cast(warped)
        kw = {"gradient_weight": gradient_weight, "fixed_grad": _grad3(f)}
        return _flow_lk(w, f, _grad3(w), 2, 0.01, cast(weight), **kw)

    for a, b in zip(flow(lambda t: t), flow(lambda t: t.double()), strict=True):
        torch.testing.assert_close(a.double(), b, rtol=0, atol=2e-5)


def test_matrix_of_displaced_matches_the_plain_sum():
    from fastfuncstuff.processing.compose_cpu import matrix_of_displaced

    g = torch.Generator().manual_seed(5)
    d = [torch.randn(7, 40, 33, generator=g) * 4 for _ in range(3)]
    m = torch.eye(4) + 0.05 * torch.randn(4, 4, generator=g)
    kk, jj, ii = torch.meshgrid(*(torch.arange(n).double() for n in d[0].shape), indexing="ij")
    p = torch.stack([ii, jj, kk])
    want = torch.einsum("ab,bkji->akji", m[:3, :3].double(), p + torch.stack(d).double())
    want += m[:3, 3].double()[:, None, None, None]
    for displacement in (False, True):
        got = matrix_of_displaced(tuple(d), m, displacement)
        assert got is not None
        torch.testing.assert_close(
            torch.stack(got), (want - displacement * p).float(), atol=1e-5, rtol=0
        )
    assert matrix_of_displaced(tuple(f.double() for f in d), m, True) is None
