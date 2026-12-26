"""The B-spline smoothing of BSplineSyN against the scattered-data fit it stands for."""

import itertools

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.bspline_field import BSplineFieldSmoother, mesh_for_knots


def _one_point_at_a_time(field, mesh, conf):
    """Lee, Wolberg & Shin's approximation as ITK writes it: every voxel votes on the 4x4x4
    control points around it, the edge voxels for zero and with a weight of 1e10."""

    def cubic(u):
        u = abs(u)
        if u < 1:
            return (4 - 6 * u**2 + 3 * u**3) / 6
        return (2 - u) ** 3 / 6 if u < 2 else 0.0

    shape = field.shape[1:]
    spans = mesh[::-1]
    size = tuple(m + 3 for m in spans)
    num, den = np.zeros((3, *size)), np.zeros(size)
    where = {}
    for vox in np.ndindex(shape):
        per_axis = []
        for i, n, m in zip(vox, shape, spans, strict=True):
            p = i * m / (n - 1)
            p = m - 1e-3 * m / (n - 1) if i == n - 1 else p
            per_axis.append([(int(p) + k, cubic(p - int(p) - k + 1)) for k in range(4)])
        near = [
            ((a[0], b[0], c[0]), a[1] * b[1] * c[1]) for a, b, c in itertools.product(*per_axis)
        ]
        where[vox] = near
        edge = any(i in (0, n - 1) for i, n in zip(vox, shape, strict=True))
        w = 1e10 if edge else conf[vox]
        v = np.zeros(3) if edge else field[(slice(None), *vox)]
        total = sum(b * b for _, b in near)
        for at, b in near:
            num[(slice(None), *at)] += w * b**3 * v / total
            den[at] += w * b * b
    lattice = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-30)
    out = np.zeros_like(field)
    for vox, near in where.items():
        out[(slice(None), *vox)] = sum(b * lattice[(slice(None), *at)] for at, b in near)
    return out


@pytest.mark.parametrize("masked", [False, True])
def test_it_is_the_scattered_fit(masked):
    rng = np.random.default_rng(0)
    # Enough spans that some control points reach no edge voxel; the others are held at zero.
    shape, mesh = (11, 13, 12), (7, 6, 5)
    field = rng.standard_normal((3, *shape))
    conf = np.clip(rng.uniform(-0.5, 1.5, shape), 0, 1) if masked else np.ones(shape)
    smooth = BSplineFieldSmoother(shape, mesh, dtype=torch.float64)
    given = torch.from_numpy(conf) if masked else None
    x, y, z = (torch.from_numpy(c.copy()) for c in field)
    got = torch.stack(smooth((x, y, z), given)).numpy()
    np.testing.assert_allclose(got, _one_point_at_a_time(field, mesh, conf), atol=1e-10)
    assert np.abs(got[:, 0]).max() < 1e-6 and np.abs(got).max() > 0.05


def test_the_lattice_is_the_one_ants_reports():
    """From its log for [0.1,26,0,3] on this grid. One axis is 8 spans exactly, which must
    not round up to 9."""
    assert mesh_for_knots((89, 105, 89), (2.0, 2.0, 2.0), 26.0) == [7, 8, 7]
    assert mesh_for_knots((36, 109, 91), (2.0, 2.0, 5.0), 26.0) == [7, 9, 7]


def test_an_isolated_push_spreads_over_the_knots():
    shape = (25, 25, 25)
    push = torch.zeros(shape)
    push[12, 12, 12] = 1.0
    zero = torch.zeros(shape)
    widths = []
    for spans in (6, 10):
        out = BSplineFieldSmoother(shape, (spans,) * 3)((push, zero, zero))
        assert float(out[1].abs().max()) == float(out[2].abs().max()) == 0.0
        widths.append(int((out[0][12, 12] > 0.5 * out[0].max()).sum()))
    assert widths[0] > widths[1] > 1


def test_the_fit_does_not_use_tf32(monkeypatch):
    # formwarp turns TF32 on, which keeps three digits; the lattice fit is long sums.
    seen = []

    class Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if "matmul" in getattr(func, "__name__", ""):
                seen.append(torch.backends.cuda.matmul.allow_tf32)
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    with Watch():
        BSplineFieldSmoother((8, 9, 10), (2, 2, 2))(tuple(torch.rand(3, 8, 9, 10)))
    assert len(seen) == 6 and not any(seen)
    assert torch.backends.cuda.matmul.allow_tf32
