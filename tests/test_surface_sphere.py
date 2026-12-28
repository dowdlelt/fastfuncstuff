"""Layout on a sphere: nothing folded, little distortion, the same for any order of vertices."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from fastfuncstuff.surface.sphere import to_sphere, unfold

AX = np.arange(48) - 23.7
X, Y, Z = np.meshgrid(AX, AX, AX, indexing="ij")
BALL = np.sqrt(X**2 + Y**2 + Z**2) - 14
# A deep, narrow sulcus between two blades joined at one end.
BLADES = np.minimum(
    np.maximum.reduce([abs(abs(Z) - 1.75) - 1, abs(X) - 14, abs(Y) - 14]),
    np.maximum.reduce([abs(Z) - 2.75, abs(X + 12) - 2, abs(Y) - 14]),
)
TORUS = np.hypot(np.hypot(X, Y) - 13, Z) - 5


def mesh(field):
    v, f, _, _ = marching_cubes(gaussian_filter(field, 0.7), 0.0)
    f = f.astype(np.int64)
    a, b, c = v[f].transpose(1, 0, 2)
    # Triangles facing out, as in every surface file.
    if np.einsum("ij,ij->i", a - v.mean(0), np.cross(b - a, c - a)).sum() < 0:
        f = f[:, ::-1].copy()
    return v - 23.7, f


def volumes(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b - a, c - a))


def edge_ratio(v, p, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    r = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    r = r / np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    return abs(np.log2(r / np.median(r)))


@pytest.mark.parametrize("field", [BALL, BLADES])
def test_no_triangle_folds(field):
    v, f = mesh(field)
    m = to_sphere(v, f)
    np.testing.assert_allclose(np.linalg.norm(m.vertices, axis=1), 100, rtol=1e-9)
    assert (volumes(m.vertices, f) > 0).all()
    assert m.folded == 0
    # Facing out and covering the sphere once, not several times.
    a, b, c = m.vertices[f].transpose(1, 0, 2) / 100
    solid = 2 * np.arctan2(
        np.einsum("ij,ij->i", a, np.cross(b, c)),
        1 + (a * b).sum(1) + (b * c).sum(1) + (c * a).sum(1),
    )
    assert abs(solid.sum() / (4 * np.pi) - 1) < 1e-6


def test_a_ball_keeps_its_shape():
    # A ball can be laid out without any distortion, so enough passes must get there.
    v, f = mesh(BALL)
    few = np.median(edge_ratio(v, to_sphere(v, f).vertices, f))
    many = np.median(edge_ratio(v, to_sphere(v, f, sweeps=40).vertices, f))
    assert many < 0.03
    assert many < few < 0.15


def test_order_of_vertices_does_not_matter_much():
    v, f = mesh(BLADES)
    order = np.random.default_rng(0).permutation(len(v))
    index = np.empty_like(order)
    index[order] = np.arange(len(v))
    one = np.median(edge_ratio(v, to_sphere(v, f).vertices, f))
    two = np.median(edge_ratio(v[order], to_sphere(v[order], index[f]).vertices, index[f]))
    assert abs(one - two) < 0.1 * one


def test_handles_are_refused():
    with pytest.raises(ValueError, match="handles"):
        to_sphere(*mesh(TORUS))


def test_unfold_repairs_folds_and_leaves_the_rest():
    v, f = mesh(BALL)
    good = to_sphere(v, f).vertices
    broken = good.copy()
    spots = np.arange(100, len(v), 400)
    for s in spots:  # push a vertex over its neighbours
        other = f[(f == s).any(1)][0]
        broken[s] = 3 * good[other].sum(0) - 6.5 * good[s]
        broken[s] *= 100 / np.linalg.norm(broken[s])
    assert (volumes(broken, f) <= 0).any()
    fixed, left = unfold(broken, f)
    assert left == 0
    assert (volumes(fixed, f) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(fixed, axis=1), 100, rtol=1e-3)
    assert (np.linalg.norm(fixed - broken, axis=1) > 1e-6).mean() < 0.2
