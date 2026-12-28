"""Inflation, sulcal depth, curvature and the first turn, on shapes with known answers."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from fastfuncstuff.surface.folding import _area, inflate, mean_curvature, turn_onto

AX = np.arange(56) - 27.6
X, Y, Z = np.meshgrid(AX, AX, AX, indexing="ij")
RADIUS = np.sqrt(X**2 + Y**2 + Z**2)
BALL = RADIUS - 15
# A ball with a groove 10 mm deep and 4 mm wide cut into its top.
GROOVE = np.maximum(RADIUS - 20, -np.maximum.reduce([abs(X) - 2, 10 - Z, abs(Y) - 12]))


def mesh(field):
    v, f, _, _ = marching_cubes(gaussian_filter(field, 0.8), 0.0)
    f = f.astype(np.int64)
    a, b, c = v[f].transpose(1, 0, 2)
    if np.einsum("ij,ij->i", a - v.mean(0), np.cross(b - a, c - a)).sum() < 0:
        f = f[:, ::-1].copy()
    return v - 27.6, f


def test_curvature_of_a_ball_is_one_over_its_radius():
    v, f = mesh(BALL)
    h = mean_curvature(v, f)
    assert abs(np.median(h) + 1 / 15) < 0.005  # outward bends are negative


def test_depth_and_curvature_find_the_groove():
    v, f = mesh(GROOVE)
    smooth, depth = inflate(v, f)
    bottom = (abs(v[:, 0]) < 2) & (abs(v[:, 1]) < 6) & (v[:, 2] > 8) & (v[:, 2] < 11)
    away = v[:, 2] < -5
    assert bottom.sum() > 20
    assert depth[bottom].min() > depth[away].max()
    assert mean_curvature(v, f)[bottom].mean() > 0
    # Size is kept, and the groove is nearly gone: distances to the centre even out.
    assert abs(_area(smooth, f) / _area(v, f) - 1) < 1e-4
    spread = [np.linalg.norm(p - p.mean(0), axis=1) for p in (v, smooth)]
    assert spread[1].std() / spread[1].mean() < 0.5 * spread[0].std() / spread[0].mean()


def test_first_turn_recovers_a_known_rotation():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(6000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    brain = p * [35, 80, 50] + [30, -10, 5] + 3 * np.sin(4 * p)
    turn = Rotation.from_euler("xyz", [40, -100, 25], degrees=True).as_matrix()
    # The same brain, moved and 10% larger, whose sphere is turned some other way.
    found = turn_onto(brain * 1.1 + 7, p @ turn, brain, p)
    np.testing.assert_allclose(found, turn, atol=1e-6)
