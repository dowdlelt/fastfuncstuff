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


def _small_folder(folder, hemis):
    """Balls for hemispheres, with just the files the last step reads."""
    import nibabel as nib
    import nibabel.freesurfer as nfs
    from skimage.measure import marching_cubes

    from fastfuncstuff.surface.recon import geometry

    shape = (74, 44, 48)
    affine = np.array([[-1.0, 0, 0, 37], [0, 0, 1, -24], [0, -1, 0, 22], [0, 0, 0, 1]])
    image = nib.MGHImage(np.full(shape, 90, np.float32), affine)
    for sub in ("mri", "surf", "label", "scripts"):
        (folder / sub).mkdir(parents=True)
    tkr = image.header.get_vox2ras_tkr()
    labels = np.zeros(shape, np.int32)
    centres = {"rh": (20, 22, 24), "lh": (53, 22, 24)}
    for h in hemis:
        cortex, white = {"lh": (3, 2), "rh": (42, 41)}[h]
        labels[_ball(shape, centres[h], 15)] = cortex
        labels[_ball(shape, centres[h], 6)] = white
        off = np.indices(shape) - np.reshape(centres[h], (3, 1, 1, 1))
        v, f = marching_cubes(10 - np.sqrt((off**2).sum(0)), 0)[:2]
        v = v @ tkr[:3, :3].T + tkr[:3, 3]
        middle = v.mean(0)
        a, b, c = (v[f] - middle).transpose(1, 0, 2)
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
            f = f[:, ::-1]
        for name, scale in (("white", 1.0), ("pial", 1.3)):
            path = str(folder / f"surf/{h}.{name}")
            nfs.write_geometry(path, middle + scale * (v - middle), f, "", geometry(image.header))
        for name in ("area", "volume", "thickness"):
            path = str(folder / f"surf/{h}.{name}")
            nfs.write_morph_data(path, np.ones(len(v), np.float32), len(f))
    nib.save(image, folder / "mri/nu.mgz")
    nib.save(image, folder / "mri/brainmask.mgz")
    nib.save(nib.MGHImage(labels, affine), folder / "mri/aseg.presurf.mgz")
    return image


def test_whole_folder_with_one_side_and_no_freesurfer(tmp_path):
    import nibabel as nib
    import torch

    folder = tmp_path / "sub"
    image = _small_folder(folder, ("lh",))
    complete_folder(folder, ("lh",), torch.device("cpu"), None, None, print, scan=image)

    aseg = np.asarray(nib.load(folder / "mri/aseg.mgz").dataobj)
    assert (aseg == 2).sum() == pytest.approx(4 / 3 * np.pi * 10**3, rel=0.03)
    assert (aseg > 0).sum() == pytest.approx(4 / 3 * np.pi * 13**3, rel=0.03)
    for name in ("mri/ribbon.mgz", "mri/lh.ribbon.mgz", "mri/filled.mgz", "mri/rawavg.mgz",
                 "surf/lh.smoothwm", "surf/lh.area.mid", "stats/aseg.stats"):  # fmt: skip
        assert (folder / name).exists(), name
    assert not (folder / "mri/transforms/talairach.xfm").exists()  # nothing to line up with
    assert not (folder / "mri/rh.ribbon.mgz").exists()


def test_sides_take_turns_where_a_mac_crashes(tmp_path, monkeypatch):
    """Metal and Numba's workqueue layer both end the program when two threads enter them."""
    import threading
    import time

    import torch

    from fastfuncstuff.surface import place, voxelize

    inside, most, calls, lock = {}, {}, {}, threading.Lock()

    def watched(module, name):
        real = getattr(module, name)

        def run(*args, **kwargs):
            with lock:
                calls[name] = calls.get(name, 0) + 1
                inside[name] = inside.get(name, 0) + 1
                most[name] = max(most.get(name, 0), inside[name])
            time.sleep(0.1)
            try:
                return real(*args, **kwargs)
            finally:
                with lock:
                    inside[name] -= 1

        monkeypatch.setattr(module, name, run)

    watched(voxelize, "winding_number")
    watched(place, "smoothed_start")
    folder = tmp_path / "sub"
    _small_folder(folder, ("lh", "rh"))
    complete_folder(folder, ("lh", "rh"), torch.device("cpu"), None, None, print)
    assert calls == {"winding_number": 4, "smoothed_start": 2}
    assert most == {"winding_number": 1, "smoothed_start": 1}


def test_pages_and_movie_of_one_side_without_an_average(tmp_path):
    """The least a run can leave behind: no other side, no fsaverage, nothing mended."""
    import shutil

    import nibabel.freesurfer as nfs

    from fastfuncstuff.surface.recon_figures import write_pages
    from fastfuncstuff.surface.recon_movie import SIZE, frames
    from fastfuncstuff.surface.reel import Reel

    folder = tmp_path / "sub"
    _small_folder(folder, ("lh",))
    shutil.copy(folder / "mri/nu.mgz", folder / "mri/orig.mgz")
    surf = folder / "surf"
    v, f = nfs.read_geometry(str(surf / "lh.white"))
    pial = nfs.read_geometry(str(surf / "lh.pial"))[0]
    for name in ("inflated", "sphere"):
        nfs.write_geometry(str(surf / f"lh.{name}"), v - v.mean(0), f)
    for name in ("curv", "sulc"):
        nfs.write_morph_data(str(surf / f"lh.{name}"), (v[:, 0] - v[:, 0].mean()), len(f))
    ids = "\n".join(f"{i} 0 0 0 0" for i in range(len(v)))
    (folder / "label/lh.cortex.label").write_text(f"#!ascii\n{len(v)}\n{ids}\n")
    reel = Reel()
    for step in ("first mesh", "handles", "arteries", "even"):
        reel.show(step, v, f)
    for step, end in (("white", v), ("pial", pial), ("inflated", v - v.mean(0))):
        for share in (0.5, 1.0):
            reel.show(step, share * end, f)
    reel.write(tmp_path / "lh.npz")

    rec = write_pages(folder, tmp_path / "qc")
    assert [g["check"] for g in rec.figures] == ["volumes", "coronal", "axial", "thickness"]
    assert all((tmp_path / "qc" / g["file"]).stat().st_size > 10_000 for g in rec.figures)
    drawn = list(frames(folder, {"lh": tmp_path / "lh.npz"}, threads=2, every=40))
    assert len(drawn) > 15 and {d.shape for d in drawn} == {(SIZE[1], SIZE[0], 3)}
