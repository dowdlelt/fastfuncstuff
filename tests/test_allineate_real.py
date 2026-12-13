import numpy as np
import torch

from scripts.bench_allineate_real import refine


def test_ngf_recovers_inverted_anisotropic_translation():
    base = torch.rand((20, 24, 28), generator=torch.Generator().manual_seed(7))
    source = 1 - base
    initial = torch.eye(4)
    initial[0, 3] = 0.4
    spacing = np.array([2.0, 2.5, 3.0])
    result = refine(base, source, initial, spacing)
    assert torch.linalg.vector_norm(result[:3, 3]) < 0.1
    rotation = spacing[:, None] * result.numpy()[:3, :3] / spacing
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)


def test_ngf_preserves_initial_pull_without_gradient_evidence():
    base = torch.zeros(16, 20, 24)
    source = torch.rand(12, 14, 16)
    initial = torch.eye(4)
    initial[:3, 3] = -2
    result = refine(base, source, initial, np.ones(3), steps=3)
    torch.testing.assert_close(result, initial)


def test_replay_rejects_empty_archived_mask(monkeypatch, tmp_path):
    import pytest

    from scripts import bench_allineate_real as bench

    def load(path):
        image = torch.ones(3, 4, 5)
        if path.name == "t1_brainmask.nii.gz":
            image.zero_()
        return image, {"affine": np.eye(4)}

    monkeypatch.setattr(bench, "load_image", load)
    with pytest.raises(ValueError, match="empty t1_brainmask"):
        bench.replay(tmp_path, tmp_path, torch.device("cpu"))
