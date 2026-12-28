"""Region labels carried over on the sphere, the table per region, and thickness."""

import numpy as np
import pytest

from fastfuncstuff.surface.agreement import thickness
from fastfuncstuff.surface.icosphere import icosphere
from fastfuncstuff.surface.regions import carry_labels, region_table, write_region_stats


def test_labels_land_in_the_same_place_on_another_mesh():
    fine, coarse = (np.asarray(icosphere(k).vertices, np.float64) for k in (5, 4))
    octant = lambda v: (v > 0) @ [1, 2, 4]  # noqa: E731
    got = carry_labels(100 * fine, 90 * coarse, octant(coarse))
    clear = np.abs(fine).min(axis=1) > 0.08  # further than a coarse triangle from a border
    np.testing.assert_array_equal(got[clear], octant(fine)[clear])


def test_labels_of_another_template_are_refused():
    v = np.asarray(icosphere(2).vertices)
    with pytest.raises(ValueError, match="labels for a template"):
        carry_labels(v, v, np.zeros(len(v) + 1, int))


def test_a_region_adds_up_area_and_volume_but_averages_thickness():
    labels = np.array([0, 0, 2, -1])
    got = region_table(labels, np.array([1.0, 2, 4, 8]), np.array([3.0, 5, 7, 9]),
                       np.array([2.0, 4, 1, 9]))  # fmt: skip
    assert set(got) == {0, 2}
    assert got[0] == {"vertices": 2, "area": 3, "volume": 8, "thickness": 3, "thickness_sd": 1}


def _sheet(z, up, n=21):
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    f = np.concatenate([np.c_[i, i + n, i + 1], np.c_[i + n, i + n + 1, i + 1]])
    return np.c_[g, np.full(n * n, float(z))], f if up else f[:, ::-1]


def test_thickness_is_not_measured_to_the_other_side_of_a_thin_blade():
    """Two banks of white 1 mm apart, each with 3 mm of cortex on its far side."""
    top, f_top = _sheet(0.5, up=True)
    low, f_low = _sheet(-0.5, up=False)
    white = np.concatenate([top, low])
    faces = np.concatenate([f_top, f_low + len(top)])
    pial = white + np.array([0, 0, 3.0]) * np.where(white[:, 2:] > 0, 1, -1)
    np.testing.assert_allclose(thickness(white, pial, faces), 3.0)
    near = white.copy()
    near[len(top) :, 2] = 1.0  # now the lower pial, facing down, lies close above the top white
    np.testing.assert_allclose(thickness(white, np.r_[pial[: len(top)], near[len(top) :]],
                                         faces)[: len(top)], 3.0)  # fmt: skip


def test_annotation_and_stats_files_can_be_read_back(tmp_path):
    from fastfuncstuff.io.freesurfer import Annotation, read_annotation, write_annotation

    names = ["unknown", "cuneus", "insula"]
    rgba = np.array([[25, 5, 25, 255], [220, 20, 100, 255], [255, 192, 32, 255]], np.uint8)
    labels = np.array([1, 1, 2, -1, 0])
    write_annotation(tmp_path / "lh.x.annot", Annotation(labels, names, rgba))
    back = read_annotation(tmp_path / "lh.x.annot")
    assert back.names == names
    np.testing.assert_array_equal(back.labels[:3], labels[:3])
    assert back.name_at(3) is None and back.name_at(4) is None
    np.testing.assert_array_equal(back.rgba, rgba)

    table = region_table(np.array([1, 1, 2]), np.ones(3), np.full(3, 2.0), np.array([2.0, 3, 4]))
    write_region_stats(tmp_path / "lh.x.stats", table, names, "lh", "x")
    rows = [r.split() for r in (tmp_path / "lh.x.stats").read_text().splitlines() if r[0] != "#"]
    assert rows == [["cuneus", "2", "2", "4", "2.500", "0.500"],
                    ["insula", "1", "1", "2", "4.000", "0.000"]]  # fmt: skip
