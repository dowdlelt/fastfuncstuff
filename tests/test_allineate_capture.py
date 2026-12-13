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


def test_auto_recovers_a_displaced_thin_slab():
    from fastfuncstuff.processing.allineate import AffineAlignConfig, allineate

    g = torch.Generator().manual_seed(7)
    noise = torch.rand(1, 1, 40, 48, 48, generator=g)
    texture = torch.nn.functional.avg_pool3d(noise, 3, 1, 1)[0, 0]
    z, y, x = torch.meshgrid(torch.arange(40), torch.arange(48), torch.arange(48), indexing="ij")
    brain = ((x - 24) / 17) ** 2 + ((y - 24) / 20) ** 2 + ((z - 20) / 16) ** 2 < 1
    base = brain * (1 + texture * 3)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    moving, native, truth, pts = challenge(base, affine, "slab", "same", 42)
    cfg = AffineAlignConfig(
        device="cpu", dof="rigid", cost="auto", ov=0.4, coarse_n_rot=3, powell_maxfev=0, verb=0
    )
    matrix, _ = allineate(base, moving, cfg, {"affine": affine}, {"affine": native})
    error = (native @ (matrix.numpy() - truth))[:3] @ np.c_[pts, np.ones(len(pts))].T
    assert np.sqrt(np.mean(np.sum(error**2, axis=0))) < 1.5


def test_interior_contrast_preserves_rim_and_inverts_deep_texture():
    base = torch.zeros(21, 21, 21)
    base[1:-1, 1:-1, 1:-1] = 100
    base[10, 10, 9] = 80
    moving, _, _, _ = challenge(base, np.eye(4), "identity", "interior", 42)
    torch.testing.assert_close(moving[1:4], base[1:4])
    assert moving[10, 10, 9] > moving[10, 10, 10]


def test_ngf_polish_recovers_inverted_translation():
    from scripts.bench_allineate_capture import polish_ngf

    base = torch.rand((16, 18, 20), generator=torch.Generator().manual_seed(7))
    source = 1 - base
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    initial = np.eye(4)
    initial[0, 3] = 0.4
    result = polish_ngf(base, source, affine, initial)
    assert np.linalg.norm(result[:3, 3]) < 0.1
