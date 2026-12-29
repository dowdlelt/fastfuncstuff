import nibabel as nib
import numpy as np
import pytest
from nibabel.freesurfer import read_geometry, read_morph_data, write_geometry, write_morph_data

from fastfuncstuff.surface.mesh import vertex_areas
from fastfuncstuff.surface.pial_files import (
    mean_curvature,
    update_maps,
    update_volumes,
    vertex_volumes,
)
from tests.test_surface_faults import PIAL, WHITE, _ball


def test_a_ball_has_the_volume_and_the_curvature_of_a_ball():
    out, topo = _ball()
    cortex = vertex_volumes(out * WHITE, out * PIAL, topo.faces).sum()
    assert cortex == pytest.approx(4 / 3 * np.pi * (PIAL**3 - WHITE**3), rel=0.01)
    # Negative on a gyrus: FreeSurfer's sign.
    np.testing.assert_allclose(mean_curvature(out * PIAL, topo), -1 / PIAL, rtol=0.02)


def test_only_what_moved_changes_in_the_maps_and_the_original_stays(tmp_path):
    out, topo = _ball()
    n, faces = len(out), topo.faces
    white, old = out * WHITE, out * (PIAL + 2)
    near = out[:, 2] > 0.95
    new = np.where(near[:, None], out * PIAL, old)
    theirs, copy = tmp_path / "theirs", tmp_path / "copy"
    for folder in (theirs, copy / "surf", copy / "label"):
        folder.mkdir(parents=True)
    # Numbers no formula of ours gives: a file made another way must keep them.
    offset = 100 + np.arange(n) % 7
    maps = {
        "area.pial": vertex_areas(old, faces) + offset,
        "volume": vertex_volumes(white, old, faces) + offset,
    }
    for name, x in maps.items():
        write_morph_data(theirs / f"lh.{name}", x, n)
        (copy / "surf" / f"lh.{name}").symlink_to(theirs / f"lh.{name}")
    write_geometry(copy / "surf" / "lh.fiducial", (white + old) / 2, faces)
    held = np.flatnonzero(np.arange(n) != np.flatnonzero(near)[0])
    rows = "\n".join(f"{i} 0 0 0 0" for i in held)
    (copy / "label" / "lh.cortex.label").write_text(f"#!ascii label\n{len(held)}\n{rows}\n")
    before = {p: p.read_bytes() for p in theirs.iterdir()}

    done = update_maps(copy, "lh", white, old, new, topo)
    assert set(done) == {"lh.area.pial", "lh.volume", "lh.fiducial"}
    assert {p: p.read_bytes() for p in theirs.iterdir()} == before
    area, volume = (read_morph_data(copy / "surf" / f"lh.{k}") for k in maps)
    np.testing.assert_allclose(area, vertex_areas(new, faces) + offset, rtol=1e-5)
    now = vertex_volumes(white, new, faces) + offset
    np.testing.assert_allclose(volume[held], now[held], rtol=1e-5)
    outside = np.setdiff1d(np.arange(n), held)
    np.testing.assert_allclose(volume[outside], maps["volume"][outside], rtol=1e-6)
    halfway = read_geometry(copy / "surf" / "lh.fiducial")[0]
    np.testing.assert_allclose(halfway, (white + new) / 2, atol=1e-4)


def test_each_hemisphere_only_loses_its_own_cortex(tmp_path):
    out, topo = _ball()
    (tmp_path / "mri").mkdir()
    size = int(2 * PIAL + 12)
    affine = np.diag([1.0, 1, 1, 1])
    affine[:3, 3] = -size / 2
    at = np.moveaxis(np.indices((size,) * 3), 0, -1) - size / 2
    # The other hemisphere reaches into the space the left pial surface gives up.
    ribbon = np.where(at[..., 0] > 0, 42, 3).astype(np.uint8)
    nib.save(nib.MGHImage(ribbon, affine), tmp_path / "mri" / "ribbon.mgz")
    names = np.where(at[..., 0] > 0, 2022, 1022).astype(np.int32)
    names[at[..., 1] > 0] = 17  # hippocampus is no cortex, whatever the pial surface does
    nib.save(nib.MGHImage(names, affine), tmp_path / "mri" / "aparc+aseg.mgz")
    early = np.where(at[..., 2] < 0, 8, 3).astype(np.int32)  # cerebellum below, cortex above
    nib.save(nib.MGHImage(early, affine), tmp_path / "mri" / "aseg.presurf.mgz")
    update_volumes(tmp_path, [("lh", out * PIAL, out * (PIAL - 3), topo.faces)])
    r = np.linalg.norm(at, axis=-1)
    given_up = (r > PIAL - 2) & (r < PIAL - 1) & (at[..., 0] <= 0)
    ribbon_now, names_now = (
        np.asarray(nib.load(tmp_path / "mri" / f"{k}.mgz").dataobj)
        for k in ("ribbon", "aparc+aseg")
    )
    assert (ribbon_now[given_up] == 0).all()
    given_up &= at[..., 1] <= 0
    np.testing.assert_array_equal(names_now[given_up], np.where(at[given_up][:, 2] < 0, 8, 0))
    np.testing.assert_array_equal(ribbon_now == 42, ribbon == 42)
    np.testing.assert_array_equal(names_now == 2022, names == 2022)
    np.testing.assert_array_equal(names_now == 17, names == 17)
    np.testing.assert_array_equal(ribbon_now[r > PIAL + 1], ribbon[r > PIAL + 1])
