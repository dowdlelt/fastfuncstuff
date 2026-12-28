"""Layout on a sphere: nothing folded, little distortion, the same for any order of vertices."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from fastfuncstuff.surface.icosphere import icosphere
from fastfuncstuff.surface.mesh import vertex_areas
from fastfuncstuff.surface.sphere import match_density, to_sphere, unfold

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
    # 0.05-0.17 over 24 starts; brains gain more from thinning the smallest patches first than a ball loses.
    assert many < few < 0.2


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


@pytest.mark.parametrize("crowding", [1, 5])
def test_the_last_four_vertices_lie_far_apart(crowding):
    # Together on one speck they gave it a fifth of the sphere for good, and region labels
    # on that brain fell from 92 to 56%. Thinned in file order: 38-47 degrees here.
    from fastfuncstuff.surface import sphere
    from fastfuncstuff.surface.icosphere import icosphere

    ico = icosphere(5)
    v = ico.vertices[: ico.n_vertices(5)].astype(float)
    f = np.asarray(ico.faces[5]).astype(np.int64).copy()
    pole = v[0]
    side = v - (v @ pole)[:, None] * pole
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    angle = np.pi * (np.arccos(np.clip(v @ pole, -1, 1)) / np.pi) ** crowding
    v = np.cos(angle)[:, None] * pole + np.sin(angle)[:, None] * side
    t = v[f]
    lengths = np.stack(
        [np.linalg.norm(t[:, (k + 1) % 3] - t[:, (k + 2) % 3], axis=1) for k in range(3)], 1
    )
    vf, count, _ = sphere._tables(f, len(v))
    alive, n, r = count > 0, len(v), sphere._RING
    ends = np.zeros(400, np.int64)
    logs = (
        np.empty((n, 3), np.int64),
        np.empty((n, r), np.int64),
        np.empty((n, r, 3), np.int64),
        np.empty((n, r, 3)),
    )
    sphere._thin(f, lengths, vf, count, alive, n, 4, np.ones(n), *logs, ends)
    last = v[alive]
    assert len(last) == 4
    apart = np.degrees(np.arccos(np.clip(last @ last.T, -1, 1)))
    assert apart[np.triu_indices(4, 1)].min() > 50  # 109 at best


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


def test_a_crowded_side_flows_out_to_the_density_of_the_other_sphere():
    ico = icosphere(5)
    f, even = ico.top_faces.astype(np.int64), 100 * ico.vertices
    share = np.ones(len(even))

    def drawn(by):  # everything towards the north pole
        pos = ico.vertices + np.array([0, 0, by])
        return 100 * pos / np.linalg.norm(pos, axis=1, keepdims=True)

    def lean(pos):
        return np.linalg.norm(pos.mean(0)) / 100

    assert lean(drawn(0.45)) > 0.25
    out = match_density(drawn(0.45), share, even, share)
    assert lean(out) < 0.1
    a, b, c = out[f].transpose(1, 0, 2)
    assert (np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) > 0).all()
    # As uneven as the other sphere is what is wanted, not even.
    np.testing.assert_allclose(match_density(drawn(0.2), share, drawn(0.2), share), drawn(0.2))


@pytest.mark.parametrize(("shape", "starts"), [(0, (0, 1, 4)), (2, (0,))])
def test_a_crumpled_surface_gets_a_sound_layout_from_any_start(shape, starts):
    # Slivers of the thinned mesh held some layouts in a bad shape: 0.54, 0.42 and 0.47 for
    # the first. For the second a folded one, of negative energy, was taken as the best: 0.56.
    ax = np.arange(64) - 31.7
    at = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"))
    far = np.linalg.norm(at, axis=0)
    bumps = gaussian_filter(np.random.default_rng(shape).normal(size=(40, 40, 40)), 1.6)
    bumps = map_coordinates(bumps / bumps.std(), 13 * at / far + 19.5, order=1)
    v, f = mesh(far - 20 - 4 * np.clip(bumps, -2, 2))
    true = vertex_areas(v, f)
    for start in starts:
        nudge = 0.01 * np.random.default_rng(start).normal(size=v.shape) if start else 0
        got = vertex_areas(to_sphere(v + nudge, f).vertices, f)
        error = np.log2(got / got.sum() / (true / true.sum()))
        assert np.sqrt(np.average(error**2, weights=true)) < 0.38
