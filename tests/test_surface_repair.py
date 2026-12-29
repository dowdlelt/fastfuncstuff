import nibabel as nib
import numpy as np
import pytest
from nibabel.freesurfer import (
    read_geometry,
    read_morph_data,
    write_annot,
    write_geometry,
    write_morph_data,
)

from fastfuncstuff.surface.crossing import crossing_faces
from fastfuncstuff.surface.faults import Fault, thickness
from fastfuncstuff.surface.repair import (
    inward,
    list_faults,
    mend_subject,
    off_by,
    pull_in,
    read_side,
)
from tests.test_surface_faults import PIAL, WHITE, _ball, _head


def _fault(ids, pial, mm):
    return Fault(
        "pial_out", ids, mm, 1.0, 9.0, pial[ids].mean(0), np.full(len(ids), -mm), np.ones(len(ids))
    )


def test_a_pulled_in_patch_never_reaches_the_white_surface_or_folds():
    # A white surface with a sharp spike under the patch, and a pull far longer than the way to it.
    out, topo = _ball()
    tilt = np.arccos(np.clip(out[:, 2], -1, 1))
    white = out * (WHITE + 2.6 * np.exp(-((tilt / 0.06) ** 2)))[:, None]
    pial = out * PIAL
    fault = _fault(np.flatnonzero(tilt < 0.3), pial, 9.0)
    new, moved = pull_in(white, pial, topo, inward([fault], len(pial)))
    n = len(out)
    both = np.concatenate([topo.faces, topo.faces + n])
    assert not crossing_faces(np.concatenate([new, white]), both).any()
    assert moved[(tilt > 0.1) & (tilt < 0.25)].min() > 1.0
    assert (np.linalg.norm(new, axis=1) > np.linalg.norm(white, axis=1)).all()
    np.testing.assert_array_equal(new[tilt > 0.5], pial[tilt > 0.5])


def _voxels(affine, shape):
    return np.moveaxis(np.indices(shape), 0, -1) @ affine[:3, :3].T + affine[:3, 3]


def _polar(affine, shape):
    at = _voxels(affine, shape)
    return np.arccos(np.clip(at[..., 2] / np.maximum(np.linalg.norm(at, axis=-1), 1e-6), -1, 1))


@pytest.fixture
def subject(tmp_path):
    """A finished subject whose left pial surface runs out into dura, laid out as FreeSurfer 8 does."""
    scan, affine = _head(bright_shell=True)
    folder = tmp_path / "sub-01"
    for name in ("mri", "surf", "label"):
        (folder / name).mkdir(parents=True)
    image = nib.MGHImage(scan, affine)
    nib.save(image, folder / "mri" / "orig.mgz")
    out, topo = _ball()
    far = np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 6
    to_file = image.header.get_vox2ras_tkr() @ np.linalg.inv(image.header.get_vox2ras())
    for name, r in (("white", WHITE), ("pial.T1", PIAL + 3.0 * far)):
        v = (out * np.broadcast_to(r, len(out))[:, None]) @ to_file[:3, :3].T + to_file[:3, 3]
        write_geometry(folder / "surf" / f"lh.{name}", v, topo.faces)
    (folder / "surf" / "lh.pial").symlink_to("lh.pial.T1")
    thick = thickness(out * WHITE, out * (PIAL + 3.0 * far)[:, None])
    write_morph_data(folder / "surf" / "lh.thickness", np.minimum(thick, 5), len(topo.faces))
    inside = np.linalg.norm(_voxels(affine, scan.shape), axis=-1)
    cortex = (inside > WHITE) & (inside < PIAL + 3.0 * (_polar(affine, scan.shape) * PIAL < 6))
    ribbon = np.where(cortex, 3, np.where(inside <= WHITE, 2, 0)).astype(np.uint8)
    nib.save(nib.MGHImage(ribbon, affine), folder / "mri" / "ribbon.mgz")
    labels = np.where(cortex, 1022, ribbon.astype(np.int32))
    labels[(labels == 0) & (inside < PIAL + 8)] = 24
    nib.save(nib.MGHImage(labels, affine), folder / "mri" / "aparc+aseg.mgz")
    rows = "\n".join(f"{i} 0 0 0 0" for i in range(len(out)))
    (folder / "label" / "lh.cortex.label").write_text(f"#!ascii label\n{len(out)}\n{rows}\n")
    return folder, far


def test_a_mended_copy_loses_the_dura_and_leaves_the_subject_as_it_was(subject, tmp_path):
    folder, far = subject
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    listed = mend_subject(folder, tmp_path / "mended", hemis=("lh",), workers=1)
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before

    surf = listed.parent / "surf"
    # Written through the link, the mended surface would have replaced this one.
    assert (surf / "lh.pial.T1").read_bytes() == before[folder / "surf" / "lh.pial.T1"]
    old, new = (read_geometry(surf / f"lh.{k}")[0] for k in ("pial.unmended", "pial"))
    r = np.linalg.norm(new, axis=1)
    assert np.median(r[far]) == pytest.approx(PIAL, abs=0.7)
    moved = read_morph_data(surf / "lh.pial.moved")
    np.testing.assert_array_equal(new[moved == 0], old[moved == 0])
    assert (moved > 0).mean() < 0.1
    # Thickness follows the surface.
    assert np.median(read_morph_data(surf / "lh.thickness")[far]) == pytest.approx(3, abs=0.7)
    first = listed.read_text().splitlines()[1].split("\t")
    assert first[2] == "pial_out" and float(first[6]) > 1
    # So do the ribbon and the labels: what lay in the dura is no cortex any more, and nothing else
    # changes.
    new = nib.load(listed.parent / "mri" / "ribbon.mgz")
    was = np.asarray(nib.load(folder / "mri" / "ribbon.mgz").dataobj)
    now = np.asarray(new.dataobj)
    r = np.linalg.norm(_voxels(new.affine, new.shape), axis=-1)
    in_dura = (was == 3) & (r > PIAL + 1) & (_polar(new.affine, new.shape) * PIAL < 4)
    assert in_dura.sum() > 20 and (now[in_dura] == 0).mean() > 0.9
    np.testing.assert_array_equal(now[r < PIAL - 1], was[r < PIAL - 1])
    named = np.asarray(nib.load(listed.parent / "mri" / "aparc+aseg.mgz").dataobj)
    old = np.asarray(nib.load(folder / "mri" / "aparc+aseg.mgz").dataobj)
    np.testing.assert_array_equal(named, np.where((was == 3) & (now == 0), 0, old))
    with pytest.raises(FileExistsError):
        mend_subject(folder, tmp_path / "mended")


@pytest.fixture
def autoflatten(tmp_path, monkeypatch):
    """A stand-in that does what the real one does with folders: looks up both subjects by name."""
    home = tmp_path / "freesurfer"
    (home / "subjects" / "fsaverage" / "surf").mkdir(parents=True)
    (home / "bin").mkdir()
    (home / "bin" / "mri_label2label").touch()
    program = tmp_path / "bin" / "autoflatten"
    program.parent.mkdir()
    program.write_text(
        "#!/bin/sh\n"
        'test -d "$SUBJECTS_DIR/fsaverage/surf" || { echo "no fsaverage"; exit 1; }\n'
        'cmp -s "$SUBJECTS_DIR/$(basename $2)/surf/$6.pial" "$2/surf/$6.pial" || exit 1\n'
        'cp "$2/surf/$6.pial" "$4/$6.autoflatten.flat.patch.3d"\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("FFS_AUTOFLATTEN", str(program))
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    return program


def test_flat_maps_come_from_the_mended_surface(subject, tmp_path, autoflatten):
    folder, _ = subject
    listed = mend_subject(folder, tmp_path / "mended", ("lh",), workers=1, flatten=True)
    surf = listed.parent / "surf"
    flat = (surf / "lh.autoflatten.flat.patch.3d").read_bytes()
    assert flat == (surf / "lh.pial").read_bytes()
    assert flat != (surf / "lh.pial.unmended").read_bytes()


def test_a_failing_autoflatten_costs_the_flat_maps_only(subject, tmp_path, autoflatten):
    folder, _ = subject
    autoflatten.write_text("#!/bin/sh\necho broken; exit 3\n")
    with pytest.warns(UserWarning, match="no flat maps"):
        listed = mend_subject(folder, tmp_path / "mended", ("lh",), workers=1, flatten=True)
    assert listed.exists() and "No flat maps" in (listed.parent / "MENDED.txt").read_text()


def test_the_tables_are_counted_again_on_the_copy_or_named_as_old(subject, tmp_path, monkeypatch):
    folder, _ = subject
    (folder / "stats").mkdir()
    (folder / "stats" / "lh.aparc.a2009s.stats").write_text("old")
    n = len(read_geometry(folder / "surf" / "lh.white")[0])
    colours = np.array([[25, 5, 25, 0, 0], [100, 25, 0, 0, 0]])
    annot = folder / "label" / "lh.aparc.a2009s.annot"
    write_annot(annot, np.ones(n, int), colours, ["unknown", "precentral"], fill_ctab=True)
    home = tmp_path / "freesurfer"
    (home / "bin").mkdir(parents=True)
    program = home / "bin" / "mris_anatomical_stats"
    program.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 3 ]; do [ "$1" = -f ] && table=$2; shift; done\n'  # name, side, surface
        'cat "$SUBJECTS_DIR/$1/surf/$2.pial" > $table\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    new = mend_subject(folder, tmp_path / "mended", ("lh",), workers=1).parent
    mended = (new / "surf" / "lh.pial").read_bytes()
    assert (new / "stats" / "lh.aparc.a2009s.stats").read_bytes() == mended
    assert (folder / "stats" / "lh.aparc.a2009s.stats").read_text() == "old"

    program.write_text("#!/bin/sh\nexit 1\n")
    with pytest.warns(UserWarning, match="old pial surface"):
        new = mend_subject(folder, tmp_path / "again", ("lh",), workers=1).parent
    assert "as well: the tables" in (new / "MENDED.txt").read_text()


def test_a_second_scan_is_used_only_where_it_lies_on_the_subject(subject, tmp_path):
    folder, _ = subject
    image = nib.load(folder / "mri" / "orig.mgz")
    side = read_side(folder, "lh")
    scan = np.asarray(image.dataobj, np.float32)
    np.testing.assert_array_equal(off_by(side, 200 - scan, image.affine), 0)
    moved = image.affine.copy()
    moved[:3, 3] += (0, 0, 2)
    np.testing.assert_array_equal(off_by(side, 200 - scan, moved), (0, 0, -1.5))
    nib.save(nib.Nifti1Image(scan, moved), tmp_path / "inv2.nii.gz")
    with pytest.raises(ValueError, match="Line it up"):
        list_faults(folder, tmp_path / "f.tsv", ["lh"], 1, tmp_path / "inv2.nii.gz")


def test_files_of_different_runs_are_named_as_such(subject):
    folder, _ = subject
    label = folder / "label" / "lh.cortex.label"
    label.write_text("#!ascii label\n2\n0 0 0 0 0\n99999 0 0 0 0\n")
    with pytest.raises(ValueError, match="different runs"):
        read_side(folder, "lh")
