"""Protect the truth comparator against inverse direction and axis mixups."""

import numpy as np
import torch

from scripts.bench_warp_truth import score, shear


def test_reverse_shears_are_the_inverse():
    grid = np.indices((13, 17, 19), dtype=np.float32)
    inverse = shear(grid, 2, 17, inverse=True)
    np.testing.assert_allclose(shear(inverse, 2, 17), grid, atol=4e-6)
    assert np.max(np.abs(inverse - (2 * grid - shear(grid, 2, 17)))) > 0.5


def test_xyz_pullback_recovers_shift_in_mm():
    grid = np.indices((13, 17, 19), dtype=np.float32)
    fixed = np.random.default_rng(42).standard_normal(grid.shape[1:]).astype(np.float32)
    moving = np.roll(fixed, 2, axis=2)
    truth = np.zeros_like(grid)
    truth[2] = 2
    mask = grid[2] < fixed.shape[2] - 2
    zero = torch.zeros_like(torch.from_numpy(fixed))
    correct = score((zero + 2, zero, zero), truth, grid, mask, 1.5, fixed, moving)
    assert correct["mean_mm"] == 0
    assert correct["rmse"] < 1e-6
    assert correct["folds"] == 0
    before = score((zero,) * 3, truth, grid, mask, 1.5, fixed, moving)
    assert before["mean_mm"] == 3


def test_qwarp_scores_only_original_grid(monkeypatch):
    from scripts import bench_warp_truth as bench

    image = torch.ones(11, 12, 13)
    padding = (1, 2, 3, 4, 5, 6)
    monkeypatch.setattr(bench, "_compute_support_padding", lambda fixed: padding)

    def fake_qwarp(fixed, moving, **kwargs):
        assert kwargs["padding"] == padding
        return (fixed, *(torch.nn.functional.pad(fixed * n, padding) for n in (1, 2, 3)))

    monkeypatch.setattr(bench, "qwarp", fake_qwarp)
    for n, component in enumerate(bench.fit("qwarp", image, image), start=1):
        torch.testing.assert_close(component, image * n)
