import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay

from fastfuncstuff.surface.geodesic import roi_distances


def _plane(n: int = 1500, seed: int = 0):
    """An irregular triangulated 40 x 40 mm sheet: geodesic distance is the straight line."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 40, size=(n, 2))
    faces = Delaunay(xy).simplices
    return np.c_[xy, np.zeros(n)], faces


def _central(v, margin=10.0):
    return np.flatnonzero(((v[:, :2] > margin) & (v[:, :2] < 40 - margin)).all(1))


def test_unfolded_distances_beat_edge_paths_on_a_plane():
    v, f = _plane()
    roi = _central(v)
    d = roi_distances(v, f, roi, cache=False)
    truth = np.linalg.norm(v[roi][:, None] - v[roi][None], axis=-1)
    far = truth > 5
    ours = np.median(d[far] / truth[far] - 1)

    e = np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    g = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])))
    edge = dijkstra(g, indices=roi)[:, roi]
    plain = np.median(edge[far] / truth[far] - 1)

    # Measured (random Delaunay, the pessimistic case): edge paths +6.0%, unfolded +2.6%.
    assert ours < 0.5 * plain
    assert ours < 0.03
    assert (d[far] >= truth[far] * (1 - 1e-6)).all()  # never shorter than a straight line


def test_limit_and_components():
    v, f = _plane(600)
    w, g = v + [100.0, 0, 0], f + len(v)
    both_v, both_f = np.r_[v, w], np.r_[f, g]
    roi = np.r_[_central(v), _central(v) + len(v)]
    d = roi_distances(both_v, both_f, roi, limit=8.0, cache=False)
    half = len(roi) // 2
    assert np.isinf(d[:half, half:]).all()  # two meshes never connect
    finite = d[:half, :half][np.isfinite(d[:half, :half])]
    assert finite.max() <= 8.0
    np.testing.assert_array_equal(d, d.T)
