import numpy as np
import torch

from scripts.bench_allineate_capture import challenge


def test_capture_truth_on_oblique_slab():
    # A linear ramp gives an independent intensity check at subvoxel positions.
    affine = np.array([[0, -2, 0, 7], [1, 0, -1.5, 6], [0.5, 0, 3, -9], [0, 0, 0, 1.0]])
    z, y, x = torch.meshgrid(*[torch.arange(n) for n in (40, 50, 60)], indexing="ij")
    base = (100 + 3 * x + 2 * y + z).float()
    moving, native, pull, points = challenge(base, affine, "slab", "same", 42)
    assert moving.shape == (13, 50, 60)
    np.testing.assert_allclose(native[:, 3], affine @ [0, 0, 9, 1])
    centre = np.array([29.5, 24.5, 19.5, 1])
    np.testing.assert_allclose(np.linalg.norm((native @ pull - affine) @ centre), 12)
    mapped = points @ pull[:3, :3].T + pull[:3, 3]
    assert np.all((mapped >= 0) & (mapped <= [59, 49, 12]))
    i, j, k, _ = np.linalg.solve(pull, [30, 25, 6, 1])
    np.testing.assert_allclose(moving[6, 25, 30], 100 + 3 * i + 2 * j + k, atol=1e-3)
    original = base.clone()
    same, _, _, _ = challenge(base, affine, "identity", "same", 42)
    torch.testing.assert_close(same, original)
    challenge(base, affine, "medium", "mixed", 42)
    torch.testing.assert_close(base, original)
