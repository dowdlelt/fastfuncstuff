"""First mesh from labels and brightness, and files that lie where the input scan lies."""

from types import SimpleNamespace

import nibabel as nib
import nibabel.freesurfer as nfs
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fastfuncstuff.cli import surffast
from fastfuncstuff.io.freesurfer import tkr_to_scanner
from fastfuncstuff.processing.presurf import quantisation_step
from fastfuncstuff.surface.firstmesh import (
    Tissue,
    evened,
    first_mesh,
    gray_by_brightness,
    measure_tissue,
    mesh_of,
    white_solid,
    whiteness,
    whole_ventricles,
)
from fastfuncstuff.surface.handles import edge_table, euler_number
from fastfuncstuff.surface.recon import (
    SHOW_DURA,
    as_stored,
    geometry,
    mended_pial,
    step_between,
)
from tests.test_surface_faults import PIAL, WHITE, _ball, _head

SHAPE = (70, 60, 50)
I, J, K = np.meshgrid(*map(np.arange, SHAPE), indexing="ij")


def ball(centre, radius):
    c = np.asarray(centre)
    return (I - c[0]) ** 2 + (J - c[1]) ** 2 + (K - c[2]) ** 2 < radius**2


def two_sides():
    """Two balls of white matter in gray shells, each with a ventricle; right one smaller."""
    labels = np.zeros(SHAPE, np.int32)
    image = np.full(SHAPE, 20, np.float32)
    for x, r, white, gray, ventricle in ((52, 13, 2, 3, 4), (18, 11, 41, 42, 43)):
        at = (x, 30, 25)
        labels[ball(at, r + 3)], image[ball(at, r + 3)] = gray, 70
        labels[ball(at, r)], image[ball(at, r)] = white, 110
        labels[ball(at, 4)] = ventricle
        image[ball(at, 5)] = 20  # larger than its label, as with a warped atlas
    return Tissue(image, labels > 0, labels, 110.0, 70.0, np.zeros(SHAPE, bool))


def test_first_mesh_is_the_right_side_without_its_ventricle():
    tissue = two_sides()
    for hemi, x, r in (("lh", 52, 13), ("rh", 18, 11)):
        v, f = first_mesh(tissue, hemi, np.eye(4), (1.0, 1.0, 1.0))
        assert euler_number(f, len(v)) == 2
        away = np.linalg.norm(v - (x, 30, 25), axis=1)
        assert abs(away - r).max() < 1.2  # no cavity wall inside, nothing of the other side
        a, b, c = v[f].transpose(1, 0, 2)
        assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0


def test_triangles_face_out_when_the_axes_are_mirrored():
    flip = np.diag([-1.0, 1, 1, 1])
    v, f = first_mesh(two_sides(), "lh", flip, (1.0, 1.0, 1.0))
    a, b, c = v[f].transpose(1, 0, 2)
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0


def test_a_bright_artery_is_left_out_and_bright_white_matter_is_not():
    tissue = two_sides()
    vessel = (abs(J - 30) < 2) & (abs(K - 25) < 2) & (I > 63) & (I < 69)
    tissue.image[vessel] = 200
    tissue.image[ball((52, 36, 25), 3)] = 200
    shares = np.stack([(tissue.labels == 3) | vessel, tissue.labels == 2, vessel]).astype(float)
    tissue = measure_tissue(tissue.image, shares, tissue.labels, (1.0, 1.0, 1.0))
    solid = white_solid(tissue, "lh", (1.0, 1.0, 1.0)) > 0.5
    assert not solid[67:].any()
    assert solid[ball((52, 36, 25), 3)].all()


def test_atlas_white_over_a_sulcus_does_not_fill_it():
    tissue = two_sides()
    for labelled in (ball((52, 30, 25), 13), ball((52, 42, 25), 6)):
        tissue.labels[labelled & (tissue.labels != 4)] = 2  # reaches far beyond the white
    dark = ball((52, 43, 25), 3) & (J > 43)
    solid = white_solid(tissue, "lh", (1.0, 1.0, 1.0)) > 0.5
    assert not solid[dark].any()


def test_dark_white_matter_label_becomes_cortex_but_not_beside_a_ventricle():
    tissue = two_sides()
    level = (tissue.image - 70) / 40
    wide = tissue.labels.copy()
    wide[wide == 3] = 2  # the average brain's white matter covers the cortex
    out = gray_by_brightness(level, wide, tissue.brain, (1.0, 1.0, 1.0))
    assert (out[tissue.labels == 3] == 3).all()
    near = ball((52, 30, 25), 5) & (tissue.labels == 2)  # dark rim of the ventricle
    assert near.any() and (out[near] == 2).all()


def test_ventricle_grows_into_its_horn_but_not_into_a_sulcus():
    tissue = two_sides()
    horn = (abs(J - 30) < 2) & (abs(K - 25) < 2) & (I >= 52) & (I < 61)
    sulcus = (abs(J - 30) < 2) & (abs(K - 25) < 2) & (I >= 61)
    tissue.image[horn | sulcus] = 20  # they touch: only what encloses them differs
    level = (tissue.image - 70) / 40
    labels = tissue.labels.copy()
    labels[(I > 60) & (labels == 2)] = 3
    out = whole_ventricles(level, labels, tissue.brain, (1.0, 1.0, 1.0))
    assert (out[horn & (I < 58)] == 4).all()
    assert not np.isin(out[sulcus & (I > 64)], (4, 43)).any()


def test_fluid_without_a_side_joins_the_ventricle_it_lies_in():
    tissue = two_sides()
    labels = tissue.labels.copy()
    unsided = (tissue.image == 20) & np.isin(labels, (2, 41))  # the ventricles' outer shells
    labels[unsided] = 24
    out = whole_ventricles((tissue.image - 70) / 40, labels, tissue.brain, (1.0, 1.0, 1.0))
    assert (out[unsided & (I > 35)] == 4).all()
    assert (out[unsided & (I < 35)] == 43).all()


def test_a_faint_thin_blade_is_white_and_plain_cortex_is_not():
    tissue = two_sides()
    blade = (abs(J - 30) < 1) & (I > 66) & (I < 69) & (abs(K - 25) < 5)
    tissue.brain[:] = True
    tissue.image[blade] = 70 + 0.45 * 40
    fixed, near = (whiteness(tissue, (1.0, 1.0, 1.0), x) for x in (1.0, 0.8))
    assert fixed[blade].max() < 0.5 < near[blade].min()
    assert near[(tissue.labels == 3) & (tissue.image == 70)].max() < 0.1


def test_shading_is_evened_and_an_even_image_left_alone():
    tissue = two_sides()
    white = np.isin(tissue.labels, (2, 41)) & (tissue.image == 110)
    shaded = tissue.image * (1 + 0.2 * (I - 35) / 35)  # the sides differ by about a fifth
    fixed = evened(shaded, white, (1.0, 1.0, 1.0))
    assert np.std(shaded[white]) > 5
    assert np.std(fixed[white]) < 0.4 * np.std(shaded[white])
    np.testing.assert_allclose(
        evened(tissue.image, white, (1.0, 1.0, 1.0)), tissue.image, rtol=1e-3
    )


def test_only_the_front_of_the_amygdala_is_inside():
    tissue = two_sides()
    amygdala = (abs(I - 52) < 3) & (abs(J - 44) < 2) & (K > 13) & (K < 34)
    tissue.labels[amygdala] = 18
    tissue.image[amygdala], tissue.brain[amygdala] = 70, True
    solid = white_solid(tissue, "lh", (1.0, 1.0, 1.0), near_mm=0.0) > 0.5
    # Joined to the white matter, or it would be dropped as a loose piece.
    assert not solid[amygdala & (K < 28)].any()
    tissue.image[(abs(I - 52) < 3) & (J > 40) & (J < 44) & (K > 28) & (K < 34)] = 110
    tissue.image[(abs(I - 52) < 3) & (J > 35) & (J < 44) & (abs(K - 30) < 3)] = 110
    solid = white_solid(tissue, "lh", (1.0, 1.0, 1.0), near_mm=0.0) > 0.5
    assert solid[amygdala & (K > 28)].all()
    assert not solid[amygdala & (K < 26)].any()


def test_mesh_is_closed_where_two_voxels_touch_along_an_edge():
    rng = np.random.default_rng(3)
    # Noise is full of voxels that meet only along edges and corners.
    field = np.where(rng.random((24, 24, 24)) < 0.5, 0.52, 0.48)
    v, f = mesh_of(field)
    edge_table(f, len(v))  # raises unless every edge has two triangles


@pytest.mark.parametrize("axes", ["RAS", "LIA", "PSR"])
def test_surfaces_lie_where_a_tilted_scan_lies(axes, tmp_path):
    tilt = np.eye(4)
    tilt[:3, :3] = Rotation.from_euler("xyz", [17, -9, 6], degrees=True).as_matrix()
    tilt[:3, :3] *= [0.8, 0.9, 1.1]
    tilt[:3, 3] = [-31, 12, 40]
    data = np.zeros(SHAPE, np.float32)
    data[52, 30, 25] = 5
    from nibabel import orientations as ori

    turn = ori.ornt_transform(ori.io_orientation(tilt), ori.axcodes2ornt(axes))
    scan = nib.Nifti1Image(ori.apply_orientation(data, turn), tilt @ ori.inv_ornt_aff(turn, SHAPE))
    stored = as_stored(scan)
    assert nib.aff2axcodes(stored.affine) == ("L", "I", "A")
    spot = np.argwhere(np.asarray(stored.dataobj) == 5)
    assert len(spot) == 1  # values moved, not resampled
    mesh_xyz = nib.affines.apply_affine(stored.header.get_vox2ras_tkr(), spot)
    path = tmp_path / "lh.test"
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    points = mesh_xyz + np.r_[np.zeros((1, 3)), np.eye(3)]
    nfs.write_geometry(str(path), points, faces, "test", geometry(stored.header))
    back, _, info = nfs.read_geometry(str(path), read_metadata=True)
    where = nib.affines.apply_affine(tkr_to_scanner(info), back[:1])
    np.testing.assert_allclose(where[0], tilt[:3] @ [52, 30, 25, 1], atol=1e-3)


def test_wrong_contrast_is_refused():
    tissue = two_sides()
    shares = np.stack([tissue.labels == 3, tissue.labels == 2, tissue.labels == 0]).astype(float)
    with pytest.raises(ValueError, match="T1-weighted"):
        measure_tissue(200 - tissue.image, shares, tissue.labels, (1, 1, 1))


def test_a_recon_all_folder_is_never_written(tmp_path, monkeypatch):
    monkeypatch.setattr(surffast, "_files", lambda args: (tmp_path, tmp_path, None))
    log = tmp_path / "bert" / "scripts" / "recon-all.log"
    log.parent.mkdir(parents=True)
    log.write_text("made by recon-all")
    with pytest.raises(SystemExit, match="recon-all"):
        surffast.main(
            ["-input", "x.nii", "-subject", "bert", "-outdir", str(tmp_path), "-overwrite"]
        )
    assert [p.name for p in log.parent.iterdir()] == ["recon-all.log"]


def test_a_whole_number_scan_is_dithered_by_its_step_and_a_float_one_is_not():
    # Without it an 8-bit scan lost a third of its white surface in the segmentation.
    for kind, step in ((np.uint8, 1.0), (np.int16, 1.0), (np.float32, 0.0)):
        image = nib.MGHImage(np.zeros((4, 4, 4), kind), np.eye(4))
        assert quantisation_step(image.header) == step
    scaled = nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4))
    scaled.header.set_slope_inter(0.5, 0)
    assert quantisation_step(scaled.header) == 0.5


def test_whole_numbers_stored_as_floating_point_are_found_out():
    rng = np.random.default_rng(0)
    whole = rng.integers(0, 1800, 20000)
    for scale, shift in ((1, 0), (0.00231, 0), (3.7, 11)):
        stored = (whole * scale + shift).astype(np.float32)
        assert step_between(stored) == pytest.approx(scale, rel=1e-4)
    assert step_between(rng.normal(800, 200, 20000).astype(np.float32)) == 0
    assert step_between(np.ones(10)) == 0


def test_distances_in_a_box_are_those_of_the_whole_volume():
    from scipy import ndimage as ndi

    from fastfuncstuff.surface.firstmesh import _depth_near

    size = (0.7, 1.0, 1.3)
    mask = np.zeros((40, 36, 30), bool)
    mask[20:23, 1:5, 14] = mask[30, 20, 29] = True  # one near a face, one on it
    whole = ndi.distance_transform_edt(~mask, sampling=size)
    near = _depth_near(mask, size, 4.0)
    np.testing.assert_allclose(near[whole <= 4], whole[whole <= 4])
    assert (near[whole > 4] > 4).all()
    # Without anything to measure to, scipy measures to a point outside the volume.
    assert np.isinf(_depth_near(np.zeros((5, 5, 5), bool), size, 4.0)).all()


def test_scans_must_be_given_and_a_t2_or_inv2_turns_mending_on():
    with pytest.raises(SystemExit):
        surffast.parse_args(["-subject", "x"])
    args = surffast.parse_args(["-uni", "u.nii", "-inv2", "i.nii", "-subject", "x"])
    assert args.input == [] and args.mend == "auto"


def test_pages_can_be_drawn_without_scans_but_a_movie_cannot(tmp_path):
    assert surffast.parse_args(["-subject", "x", "-qc_plots"]).qc_plots
    with pytest.raises(SystemExit):
        surffast.parse_args(["-subject", "x", "-qc_plots", "-movie"])
    with pytest.raises(SystemExit, match="not there"):
        surffast.main(["-subject", "x", "-outdir", str(tmp_path), "-qc_plots"])


def test_the_pial_comes_back_out_of_dura_whatever_the_axes_of_the_scan(tmp_path):
    # Placed in the frame of the surface files, with the scan and the T2 read from the folder.
    scan, affine = _head(bright_shell=True)
    dark, _ = _head(bright_shell=False)
    (tmp_path / "mri").mkdir()
    turned = as_stored(nib.Nifti1Image(scan, affine))
    nib.save(turned, tmp_path / "mri" / "orig.mgz")
    nib.save(as_stored(nib.Nifti1Image(dark, affine)), tmp_path / "mri" / SHOW_DURA["T2"])
    out, topo = _ball()
    far = np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 6
    to_file = turned.header.get_vox2ras_tkr() @ np.linalg.inv(turned.affine)
    white, pial = (
        nib.affines.apply_affine(to_file, out * np.broadcast_to(r, len(out))[:, None])
        for r in (WHITE, PIAL + 2.5 * far)
    )
    side = SimpleNamespace(folder=tmp_path, tkr=turned.header.get_vox2ras_tkr())
    new, moved = mended_pial(side, white, pial, topo.faces, np.ones(len(out), bool))
    r = np.linalg.norm(nib.affines.apply_affine(np.linalg.inv(to_file), new), axis=1)
    assert np.median(r[far]) == pytest.approx(PIAL, abs=0.7)
    np.testing.assert_array_equal(new[moved == 0], pial[moved == 0])
    assert (moved > 0).mean() < 0.1


def test_the_inferior_horn_is_the_ventricle_beside_the_front_of_the_hippocampus():
    from fastfuncstuff.surface.firstmesh import name_inferior_horns

    labels = np.zeros((20, 40, 40), int)  # right, front, up; 1 mm
    labels[8:12, 10:30, 5:9] = 17  # hippocampus, its back end at 10
    labels[8:12, 10:30, 25:30] = 10  # thalamus
    labels[8:12, 6:30, 9:11] = 4  # fluid on the hippocampus, on past its back end
    labels[8:12, 6:30, 23:25] = 4  # fluid under the thalamus
    want = labels.copy()
    want[8:12, 16:30, 9:11] = 5
    assert (name_inferior_horns(labels, np.eye(4)) == want).all()
    # The same brain stored left, down, front, as the tool has it.
    affine = np.array([[-1.0, 0, 0, 19], [0, 0, 1, 0], [0, -1, 0, 39], [0, 0, 0, 1]])
    turn = lambda x: x[::-1, :, ::-1].transpose(0, 2, 1)  # noqa: E731
    assert (name_inferior_horns(turn(labels), affine) == turn(want)).all()
    # Without the structures beside it nothing can be told apart.
    assert (
        name_inferior_horns(np.where(labels == 10, 0, labels), np.eye(4))[labels == 4] == 4
    ).all()
