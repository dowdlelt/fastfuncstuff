"""One scan of a head onto another, in scanner coordinates."""

from importlib import import_module

import numpy as np
import torch

from fastfuncstuff.surface.line_up import fit, moved_by


def _turn(x_deg, z_deg, shift):
    a, b = np.deg2rad([x_deg, z_deg])
    m = np.eye(4)
    m[:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ (
        np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    )
    m[:3, 3] = shift
    return m


def test_tilted_scans_are_lined_up_where_they_lie(monkeypatch):
    # 0.10.0 left the tilt out on the way from voxels to mm: talairach.xfm was 17 to 20 mm off.
    scale = np.diag([0.8, 0.8, 0.8, 1.0])
    base = _turn(12, -7, (-70, -90, -50)) @ scale
    other = _turn(-6, 9, (-60, -95, -70)) @ scale
    truth = _turn(4, 3, (5, -4, 6))  # base's scanner coordinates to the other scan's
    perfect = torch.from_numpy(np.linalg.inv(other) @ truth @ base).float()
    # By name: the package exports the function under the same name as its module.
    aligner = import_module("fastfuncstuff.processing.allineate")
    monkeypatch.setattr(aligner, "allineate", lambda *a, **k: (perfect, None))
    image = torch.zeros(4, 4, 4)
    found = fit(image, {"affine": base}, image, {"affine": other})
    np.testing.assert_allclose(found, truth, atol=1e-3)


def test_how_far_a_fit_moves_the_head():
    points = np.random.default_rng(0).uniform(-80, 80, (50, 3))
    assert moved_by(np.eye(4), points) == 0
    assert np.isclose(moved_by(_turn(0, 0, (3, 0, 4)), points), 5)
