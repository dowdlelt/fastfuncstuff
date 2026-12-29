"""The cortex label: found from the segmentation, in one piece, with one gap."""

import numpy as np
import pytest

from fastfuncstuff.surface.cortex import CORTEX, cortex_vertices
from fastfuncstuff.surface.icosphere import icosphere


def _hemisphere():
    """A sphere in a segmentation that is cortex outside it, except towards +x."""
    ico = icosphere(4)
    v = 12 * np.asarray(ico.vertices, np.float64)
    f = np.asarray(ico.faces[-1], np.int32)
    t = v[f]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = f[:, ::-1].copy()
    tkr = np.eye(4)
    tkr[:3, 3] = -23.5
    grid = np.stack(np.indices((48,) * 3)) - 23.5
    seg = np.where(np.linalg.norm(grid, axis=0) > 12, 3, 2)
    seg[(seg == 3) & (grid[0] > 9)] = 4
    return v, f, seg, tkr, grid


def test_cortex_is_where_the_segmentation_says_so_just_outside():
    v, f, seg, tkr, _ = _hemisphere()
    got = cortex_vertices(v, f, seg, tkr, CORTEX["lh"])
    assert got[v[:, 0] < 7].all()
    assert not got[v[:, 0] > 9.5].any()


def test_small_gaps_are_filled_and_islands_dropped():
    v, f, seg, tkr, grid = _hemisphere()
    want = cortex_vertices(v, f, seg, tkr, CORTEX["lh"])
    near = lambda p, r: np.linalg.norm(grid - np.reshape(p, (3, 1, 1, 1)), axis=0) < r  # noqa: E731
    seg[near((-13, 0, 0), 3) & (seg == 3)] = 24  # a hole in the segmented cortex
    seg[near((13, 0, 0), 2) & (seg == 4)] = 3  # stray cortex in the middle of the gap
    np.testing.assert_array_equal(cortex_vertices(v, f, seg, tkr, CORTEX["lh"]), want)


def test_cortex_goes_on_where_there_is_no_label_or_a_wrong_one():
    v, f, seg, tkr, grid = _hemisphere()
    want = cortex_vertices(v, f, seg, tkr, CORTEX["lh"])
    # Two bands around the surface: each cut what lies between it and the gap off as an island.
    seg[(np.abs(grid[0]) < 1.5) & (seg == 3)] = 0
    seg[(np.abs(grid[0] + 6) < 1) & (seg == 3)] = 2
    got = cortex_vertices(v, f, seg, tkr, CORTEX["lh"], silent=(0, 2))
    np.testing.assert_array_equal(got, want)


def test_the_other_hemispheres_label_is_refused():
    v, f, seg, tkr, _ = _hemisphere()
    with pytest.raises(ValueError, match="none of the labels"):
        cortex_vertices(v, f, seg, tkr, CORTEX["rh"])
