"""Completing a FreeSurfer-like folder: labels, transform and whole-brain measures."""

import numpy as np
import pytest

from fastfuncstuff.surface.folder import (
    MNI305_HEAD,
    _callosum_in_five,
    complete_folder,
    corrected_labels,
    ribbon_labels,
    to_mni305,
    to_mni305_from_one_side,
    volume_measures,
)


def _ball(shape, centre, radius):
    at = np.indices(shape) - np.reshape(centre, (3, 1, 1, 1))
    return (at**2).sum(0) <= radius**2


def test_surfaces_overrule_the_segmentation_but_not_deep_structures():
    labels = np.array([[[2, 3, 3, 8, 17, 77, 0, 10]]])
    ribbon = np.array([[[3, 2, 0, 3, 3, 2, 3, 2]]])
    out = corrected_labels(labels, ribbon, ("lh",))
    # Cortex called white, white called cortex, cortex outside the pial, cerebellum in the
    # ribbon, hippocampus in the ribbon, a lesion guessed from the average brain, background
    # in the ribbon, thalamus inside the white surface.
    assert out[0, 0].tolist() == [3, 2, 0, 3, 17, 2, 3, 10]


def test_side_without_surfaces_keeps_its_labels():
    labels = np.array([[[2, 3, 41, 42]]])
    out = corrected_labels(labels, np.zeros_like(labels), ("lh",))
    assert out[0, 0].tolist() == [0, 0, 41, 42]


def test_white_surface_beats_the_other_sides_cortex():
    shape = (30, 20, 20)
    white = {"lh": _ball(shape, (10, 10, 10), 5), "rh": _ball(shape, (19, 10, 10), 5)}
    pial = {"lh": _ball(shape, (10, 10, 10), 8), "rh": _ball(shape, (19, 10, 10), 8)}
    ribbon = ribbon_labels(white, pial)
    for h, inside, cortex in (("lh", 2, 3), ("rh", 41, 42)):
        only = white[h] & ~white["rh" if h == "lh" else "lh"]
        assert (ribbon[only] == inside).all()
        assert (ribbon == cortex).any()
    assert (ribbon[~pial["lh"] & ~pial["rh"]] == 0).all()


def test_callosum_runs_from_back_to_front():
    labels = np.zeros((5, 12, 60), np.int32)
    labels[1:4, 5:7, 5:55] = 251  # third axis to the front
    out = _callosum_in_five(labels)
    along = [np.argwhere(out == k)[:, 2].mean() for k in range(251, 256)]
    assert np.all(np.diff(along) > 0)
    assert [int((out == k).sum()) for k in range(251, 256)] == pytest.approx([60] * 5, abs=6)


def _brain_side(rng):
    y = rng.normal(size=(4000, 3)) * [12, 40, 25] + [-32, -20, 15]  # left, in MNI305 space
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    turn = np.linalg.svd(np.eye(3) + 0.1 * (turn - np.eye(3)))
    m = np.eye(4)
    m[:3, :3] = 1.08 * turn[0] @ turn[2]
    m[:3, 3] = [2, -11, 7]
    back = np.linalg.inv(m)
    return y @ back[:3, :3].T + back[:3, 3], y, m


def test_transform_is_recovered_from_both_sides_and_from_one():
    rng = np.random.default_rng(0)
    x, y, m = _brain_side(rng)
    np.testing.assert_allclose(to_mni305(x, y), m, atol=1e-6)
    np.testing.assert_allclose(to_mni305_from_one_side(x, y), m, atol=1e-6)


def test_measures_follow_their_definitions():
    aseg = np.array([0] * 9 + [16] * 5 + [8] * 7 + [2] * 20 + [3] * 30 + [4] * 4 + [251] * 6)
    got = {field: v for _, field, _, v in volume_measures(aseg, 2.0, {"lh": 50.0}, 99.0, 1.5e6)}
    assert got["BrainSegVol"] == 2 * (7 + 20 + 30 + 4 + 6)  # without the brainstem
    assert got["SupraTentorialVolNotVent"] == 2 * (20 + 30 + 6)
    assert got["lhCortexVol"] == 50.0  # from the surfaces where there are any
    assert got["lhCerebralWhiteMatterVol"] == 2 * (20 + 3)  # half the callosum each
    assert got["TotalGrayVol"] == 50.0 + 2 * 7
    assert got["eTIV"] == 1.5e6
    assert 1.4e6 < MNI305_HEAD < 2.5e6


def test_whole_folder_with_one_side_and_no_freesurfer(tmp_path):
    import nibabel as nib
    import nibabel.freesurfer as nfs
    import torch
    from skimage.measure import marching_cubes

    from fastfuncstuff.surface.recon import geometry

    shape = (40, 44, 48)
    affine = np.array([[-1.0, 0, 0, 20], [0, 0, 1, -24], [0, -1, 0, 22], [0, 0, 0, 1]])
    image = nib.MGHImage(np.full(shape, 90, np.float32), affine)
    folder = tmp_path / "sub"
    for sub in ("mri", "surf", "label", "scripts"):
        (folder / sub).mkdir(parents=True)
    centre = (20, 22, 24)
    labels = np.where(_ball(shape, centre, 15), 3, 0)
    labels[_ball(shape, centre, 6)] = 2
    nib.save(image, folder / "mri/nu.mgz")
    nib.save(image, folder / "mri/brainmask.mgz")
    nib.save(nib.MGHImage(labels.astype(np.int32), affine), folder / "mri/aseg.presurf.mgz")
    tkr = image.header.get_vox2ras_tkr()
    distance = np.sqrt(((np.indices(shape) - np.reshape(centre, (3, 1, 1, 1))) ** 2).sum(0))
    v, f = marching_cubes(10 - distance, 0)[:2]
    v = v @ tkr[:3, :3].T + tkr[:3, 3]
    middle = v.mean(0)
    a, b, c = (v[f] - middle).transpose(1, 0, 2)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    for name, scale in (("white", 1.0), ("pial", 1.3)):
        path = str(folder / f"surf/lh.{name}")
        nfs.write_geometry(path, middle + scale * (v - middle), f, "", geometry(image.header))
    for name in ("area", "volume", "thickness"):
        nfs.write_morph_data(str(folder / f"surf/lh.{name}"), np.ones(len(v), np.float32), len(f))

    said = []
    complete_folder(folder, ("lh",), torch.device("cpu"), None, None, said.append, scan=image)

    aseg = np.asarray(nib.load(folder / "mri/aseg.mgz").dataobj)
    assert (aseg == 2).sum() == pytest.approx(4 / 3 * np.pi * 10**3, rel=0.03)
    assert (aseg > 0).sum() == pytest.approx(4 / 3 * np.pi * 13**3, rel=0.03)
    for name in ("mri/ribbon.mgz", "mri/lh.ribbon.mgz", "mri/filled.mgz", "mri/rawavg.mgz",
                 "surf/lh.smoothwm", "surf/lh.area.mid", "stats/aseg.stats"):  # fmt: skip
        assert (folder / name).exists(), name
    assert not (folder / "mri/transforms/talairach.xfm").exists()  # nothing to line up with
    assert not (folder / "mri/rh.ribbon.mgz").exists()
