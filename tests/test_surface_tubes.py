"""Tube removal: a ball with a rod on it, and a segmentation that says what the rod is."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from fastfuncstuff.surface.crossing import crossing_faces
from fastfuncstuff.surface.handles import edge_table, euler_number
from fastfuncstuff.surface.tubes import remove_tubes

N = 64
CSF, WHITE = 24, 2
X, Y, Z = np.meshgrid(*[np.arange(N) - 24.0] * 3, indexing="ij")
BALL = np.sqrt(X**2 + Y**2 + Z**2) - 14
ROD_X = np.maximum(np.hypot(Y, Z) - 2, np.maximum(-X, X - 32))
ROD_Y = np.maximum(np.hypot(X, Z) - 2, np.maximum(-Y, Y - 32))
AFF = np.eye(4)
AFF[:3, 3] = 24


def mesh(*parts):
    # Rounded: the sharp joint of ball and rod gives crossing triangles of its own.
    v, f, _, _ = marching_cubes(gaussian_filter(np.minimum.reduce(parts), 0.7), 0.0)
    f = f.astype(np.int64)
    v = v - 24.0
    a, b, c = v[f].transpose(1, 0, 2)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    assert not crossing_faces(v, f).any()
    return v, f


def labels(*brain):
    return np.where(np.minimum.reduce(brain) < 1, WHITE, CSF)


def check_closed(r):
    edge_table(r.faces, len(r.vertices))  # raises unless closed
    assert euler_number(r.faces, len(r.vertices)) == 2
    assert np.array_equal(np.unique(r.faces), np.arange(len(r.vertices)))
    assert not crossing_faces(r.vertices, r.faces).any()


def test_rod_outside_the_brain_goes_and_the_ball_stays():
    v, f = mesh(BALL, ROD_X)
    r = remove_tubes(v, f, labels(BALL), AFF)
    check_closed(r)
    assert len(r.tubes) == 1
    radius = np.linalg.norm(r.vertices, axis=1)
    assert radius.max() < 17.5 and radius.min() > 12
    old = r.kept >= 0
    still = old & ~r.repaired
    assert np.array_equal(r.vertices[still], v[r.kept[still]])
    # Everything on the ball away from the rod is there, untouched.
    away = np.nonzero(v[:, 0] < 8)[0]
    assert np.isin(away, r.kept[still]).all()


def test_same_shape_made_of_brain_is_left_alone():
    v, f = mesh(BALL, ROD_X)
    r = remove_tubes(v, f, labels(BALL, ROD_X), AFF)
    assert not r.tubes and not r.repaired.any()
    assert np.array_equal(r.vertices, v) and np.array_equal(r.faces, f)


def test_only_the_rod_outside_the_brain_goes():
    v, f = mesh(BALL, ROD_X, ROD_Y)
    r = remove_tubes(v, f, labels(BALL, ROD_Y), AFF)
    check_closed(r)
    assert len(r.tubes) == 1
    assert r.vertices[:, 0].max() < 17.5
    assert r.vertices[:, 1].max() > 31


def test_wrong_label_on_a_broad_surface_takes_nothing_off():
    v, f = mesh(BALL)
    seg = labels(BALL)
    seg[X > 9] = CSF  # a cap of the ball, no neck
    assert not remove_tubes(v, f, seg, AFF).tubes


def test_result_does_not_depend_on_threads():
    v, f = mesh(BALL, ROD_X, ROD_Y)
    a, b = (remove_tubes(v, f, labels(BALL), AFF, threads=t) for t in (1, 3))
    assert len(a.tubes) == 2
    assert np.array_equal(a.faces, b.faces) and np.array_equal(a.vertices, b.vertices)


def test_handles_are_refused():
    ring = np.hypot(np.hypot(X, Y) - 12, Z) - 4
    v, f = mesh(ring)
    with pytest.raises(ValueError, match="remove_handles"):
        remove_tubes(v, f, labels(ring), AFF)


THREAD = np.minimum(
    np.maximum(np.hypot(Y, Z) - 1.2, np.maximum(-X, X - 30)),
    np.sqrt((X - 30) ** 2 + Y**2 + Z**2) - 6,
)


def test_thread_of_gray_goes_but_not_one_of_white():
    v, f = mesh(BALL, THREAD)
    gray = np.where(BALL < 1, WHITE, 3)
    assert not remove_tubes(v, f, gray, AFF).tubes
    r = remove_tubes(v, f, gray, AFF, white=(WHITE,))
    check_closed(r)
    assert len(r.tubes) == 1 and np.linalg.norm(r.vertices, axis=1).max() < 17.5
    white = np.where(np.minimum(BALL, THREAD) < 1, WHITE, 3)
    assert not remove_tubes(v, f, white, AFF, white=(WHITE,)).tubes


def test_the_brain_stays_when_the_place_deepest_in_it_is_on_the_thread():
    v, f = mesh(BALL, THREAD)
    seg = np.where(BALL < 1, WHITE, 3)
    seg[X < -5] = CSF  # the thread's end is the farthest from it
    r = remove_tubes(v, f, seg, AFF, white=(WHITE,))
    check_closed(r)
    assert len(r.tubes) == 1 and r.vertices[:, 0].min() < -13 and r.vertices[:, 0].max() < 17.5
