"""Even triangles: same surface, same topology, better triangles, data carried over."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from fastfuncstuff.surface.crossing import crossing_faces
from fastfuncstuff.surface.handles import edge_table, euler_number
from fastfuncstuff.surface.retriangulate import even_triangles

AX = np.arange(48) - 23.7
X, Y, Z = np.meshgrid(AX, AX, AX, indexing="ij")


def mesh(field):
    v, f, _, _ = marching_cubes(gaussian_filter(field, 0.7), 0.0)
    return v - 23.7, f.astype(np.int64)


def smallest_angle(v, f):
    t = v[f]
    out = []
    for k in range(3):
        a, b = t[:, (k + 1) % 3] - t[:, k], t[:, (k + 2) % 3] - t[:, k]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.min(out, axis=0)


def volume(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


BALL = np.sqrt(X**2 + Y**2 + Z**2) - 14
TORUS = np.hypot(np.hypot(X, Y) - 13, Z) - 5
# Two flat sheets 2 mm thick and 1.5 mm apart, joined at one end: a sulcus between two blades.
BLADES = np.minimum(
    np.maximum.reduce([abs(abs(Z) - 1.75) - 1, abs(X) - 14, abs(Y) - 14]),
    np.maximum.reduce([abs(Z) - 2.75, abs(X + 12) - 2, abs(Y) - 14]),
)


@pytest.mark.parametrize(("field", "euler"), [(BALL, 2), (TORUS, 0), (BLADES, 2)])
def test_even_triangles_on_the_same_surface(field, euler):
    v, f = mesh(field)
    r = even_triangles(v, f)
    edge_table(r.faces, len(r.vertices))  # raises unless closed
    assert euler_number(r.faces, len(r.vertices)) == euler
    directed = np.concatenate([r.faces[:, [0, 1]], r.faces[:, [1, 2]], r.faces[:, [2, 0]]])
    assert len(np.unique(directed, axis=0)) == len(directed)  # consistently oriented
    assert not crossing_faces(r.vertices, r.faces).any()
    assert np.percentile(smallest_angle(r.vertices, r.faces), 1) > 30
    assert np.sign(volume(r.vertices, r.faces)) == np.sign(volume(v, f))
    assert abs(volume(r.vertices, r.faces) / volume(v, f) - 1) < 0.02


def test_wanted_edge_length_is_reached():
    v, f = mesh(BALL)
    for want in (0.5, 2.0):
        r = even_triangles(v, f, edge_mm=want)
        e = edge_table(r.faces, len(r.vertices)).edges
        length = np.linalg.norm(r.vertices[e[:, 0]] - r.vertices[e[:, 1]], axis=1)
        assert abs(np.median(length) / want - 1) < 0.15
        assert abs(np.linalg.norm(r.vertices, axis=1) - 14).max() < 0.35


def test_source_carries_values_and_labels_over():
    v, f = mesh(BLADES)
    r = even_triangles(v, f)
    # The input's own coordinates, carried over, are the new positions.
    np.testing.assert_allclose(r.source.interpolate(v), r.vertices, atol=1e-3)
    upper = r.source.nearest(v[:, 2] > 0)
    clear = abs(r.vertices[:, 2]) > 1.2
    assert np.array_equal(upper[clear], r.vertices[clear, 2] > 0)
