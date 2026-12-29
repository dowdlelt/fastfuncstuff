"""The recorder of ffs_surffast -movie, and how its shapes are drawn."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fastfuncstuff.qc import style
from fastfuncstuff.surface.recon_movie import (
    Shape,
    camera,
    draw_shapes,
    input_caption,
    rotation_between,
)
from fastfuncstuff.surface.reel import Reel, read


@pytest.mark.parametrize("steps", [1, 2, 9, 10, 40, 88, 401])
def test_a_reel_is_short_and_even_and_has_both_ends(tmp_path, steps):
    faces = np.array([[0, 1, 2]])
    reel = Reel(most=8)
    watch = reel.watch("white", faces)
    moving = np.zeros((3, 3))
    for k in range(steps):
        moving[:] = k  # in place, as a loop may: what is kept has to be a copy
        watch(moving)
    reel.show("pial", moving, faces)
    reel.write(tmp_path / "r.npz")
    takes = read(tmp_path / "r.npz")
    assert list(takes) == ["white", "pial"]
    seen = takes["white"].vertices[:, 0, 0]
    assert len(seen) <= 9 and len(seen) == len(takes["white"].times)
    assert seen[0] == 0 and seen[-1] == steps - 1
    if steps > 2:
        gaps = np.diff(seen)
        assert (gaps > 0).all() and len(set(gaps[:-1])) <= 1 and gaps[-1] <= gaps[0]


def _ball(middle, radius, colour):
    from scipy.spatial import ConvexHull

    i = np.arange(600) + 0.5
    phi, theta = np.arccos(1 - i / 300), np.pi * (1 + 5**0.5) * i
    p = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    f = ConvexHull(p).simplices
    inwards = (np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) * p[f[:, 0]]).sum(1) < 0
    f[inwards] = f[inwards][:, ::-1]
    return Shape(middle + radius * p, f, np.tile(colour, (600, 1)), np.zeros(3))


def test_the_nearer_shape_hides_the_farther_one():
    front = _ball(np.array([0.0, 40, 0]), 10, (1.0, 0, 0))
    back = _ball(np.array([0.0, -40, 0]), 20, (0, 0, 1.0))
    face, nape = (draw_shapes([back, front], camera(turn, 0), 1.0, (60, 60)) for turn in (90, 270))
    assert face[30, 30].argmax() == 0 and nape[30, 30].argmax() == 2
    assert face[30, 45].argmax() == 2  # the larger one shows around it
    assert tuple(face[1, 1]) == style.hex_rgb(style.SURFACE)


def test_the_camera_shows_the_head_upright_and_its_left_on_the_right_from_the_front():
    view = camera(90, 0)
    np.testing.assert_allclose(view @ [0, 1, 0], [0, 0, 1], atol=1e-12)  # the nose, towards us
    np.testing.assert_allclose(view @ [-1, 0, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(view @ [0, 0, 1], [0, 1, 0], atol=1e-12)


def test_a_rotation_is_found_again():
    turn = Rotation.from_euler("xyz", [20, -50, 130], degrees=True).as_matrix()
    p = np.random.default_rng(0).normal(size=(50, 3))
    np.testing.assert_allclose(rotation_between(p, p @ turn.T), turn, atol=1e-10)


def test_the_movie_says_when_its_first_picture_is_an_average(monkeypatch):
    """The captions read what ``one_t1`` writes to the log, so both ends are held together."""
    import nibabel as nib
    import torch

    from fastfuncstuff.surface import scans

    image = nib.Nifti1Image(np.ones((2, 2, 2), np.float32), np.eye(4))
    monkeypatch.setattr(scans, "read_scan", lambda path: image)
    monkeypatch.setattr(scans, "average_t1", lambda t1, device: (image, [0.4, 0.9], 0))
    monkeypatch.setattr(scans, "clean_t1", lambda *a: image)

    def caption(t1, mp2rage=None):
        how = scans.one_t1(t1, mp2rage, "tpm.nii", torch.device("cpu"))[1]
        return input_caption([f"T1: {how}; T2: moved 0.4 mm to fit the T1"])

    assert caption(["a", "b", "c"]) == ("Averaged input", "3 T1s")
    assert caption(["a"]) == ("Input", "")
    assert caption([], scans.Mp2rage("uni", "inv1", "inv2")) == ("Input", "UNI × INV2")
    assert input_caption([]) == ("Input", "")  # one T1 alone: nothing was lined up
