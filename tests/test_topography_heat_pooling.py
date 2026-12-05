"""Heat pooling: every centre's Gaussian pool at once, by diffusion along the mesh."""

import numpy as np
import torch

from fastfuncstuff.topography.connective_field import (
    default_sigmas,
    fit_connective_fields,
    inherit_source_maps,
    pooled_source,
)
from fastfuncstuff.topography.heat_pooling import HeatPooling

CPU = torch.device("cpu")


def _mesh(size: int = 31):
    """A flat 1 mm triangulated sheet, where geodesic distance is Euclidean."""
    g = np.arange(size, dtype=np.float64)
    xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    v = np.c_[xy, np.zeros(len(xy))]
    idx = np.arange(size * size).reshape(size, size)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    faces = np.r_[np.c_[a.ravel(), b.ravel(), d.ravel()], np.c_[a.ravel(), d.ravel(), c.ravel()]]
    return v, faces, xy


def _smooth_source(xy, n_time, seed, smooth=1.0):
    rng = np.random.default_rng(seed)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    return np.exp(-(d**2) / (2 * smooth**2)) @ rng.standard_normal((len(xy), n_time))


def test_pooling_is_a_gaussian_of_the_right_width_that_sums_to_one():
    v, f, xy = _mesh()
    sig = np.array([1.5, 3.0])
    pool = HeatPooling(v, f, np.arange(len(v)), sig, device=CPU)
    centre = int(np.flatnonzero((xy == 15).all(1))[0])
    impulse = torch.zeros(len(v), 1)
    impulse[centre] = 1.0
    ones = torch.ones(len(v), 1)
    for (j, kern), (_, flat) in zip(pool.levels(impulse), pool.levels(ones), strict=True):
        w = kern[:, 0].numpy()
        np.testing.assert_allclose(flat.numpy(), 1.0, atol=1e-4)  # rows sum to one
        # Interior vertices have equal area, so the kernel itself is the pooling weight.
        var = (w * ((xy - 15) ** 2).sum(1)).sum() / w.sum() / 2
        assert abs(np.sqrt(var) / sig[j] - 1) < 0.08


def test_heat_grid_recovers_centre_and_size():
    v, f, xy = _mesh()
    src = _smooth_source(xy, 400, seed=0)
    rng = np.random.default_rng(3)
    interior = np.flatnonzero(((xy > 9) & (xy < 21)).all(1))
    centres = rng.choice(interior, 40, replace=False)
    sigmas = rng.uniform(1.5, 4.0, 40)
    d = np.linalg.norm(xy[centres][:, None] - xy[None], axis=-1)
    w = np.exp(-(d**2) / (2 * sigmas[:, None] ** 2))
    y = (w / w.sum(1, keepdims=True)) @ src
    y += 0.5 * y.std(1, keepdims=True) * rng.standard_normal(y.shape)
    pool = HeatPooling(v, f, np.arange(len(v)), default_sigmas(0.7, 8, 14), device=CPU)
    fit = fit_connective_fields(src, y, pool, pool.sigmas, device=CPU, verbose=False)
    err = np.linalg.norm(xy[fit.centre] - xy[centres], axis=1)
    assert np.median(err) <= 1.0
    assert 0.8 < np.median(fit.sigma / sigmas) < 1.25
    assert np.corrcoef(fit.sigma, sigmas)[0, 1] > 0.8


def test_bound_levels_serve_any_columns():
    # Smoothing acts per time point, so columns of the cached levels are the levels
    # of those columns: every fold reads the one smoothing of the whole source.
    v, f, xy = _mesh(15)
    src = torch.as_tensor(_smooth_source(xy, 50, seed=1), dtype=torch.float32)
    pool = HeatPooling(v, f, np.arange(len(v)), [1.0, 2.0, 4.0], device=CPU)
    cols = np.arange(0, 50, 3)
    fresh = [lv for _, lv in pool.levels(src[:, cols].clone())]
    pool.bind(src)
    for j, lv in pool.levels(src, cols):
        torch.testing.assert_close(lv, fresh[j], rtol=1e-5, atol=1e-6)
    centre = np.array([20, 100, -1])
    p = pooled_source(src, pool, centre, np.array([1.0, 3.0, 2.0]), columns=cols)
    torch.testing.assert_close(p[0], fresh[0][20], rtol=1e-5, atol=1e-6)
    assert torch.all(p[2] == 0)


def test_exclusion_keeps_centres_away_from_the_target():
    # Source and target the same sheet: without exclusion every vertex is its own CF.
    v, f, xy = _mesh(25)
    src = _smooth_source(xy, 300, seed=2, smooth=1.5)
    pool = HeatPooling(v, f, np.arange(len(v)), [1.0, 2.0], device=CPU)
    own = fit_connective_fields(src, src, pool, pool.sigmas, device=CPU, verbose=False)
    assert np.mean(np.linalg.norm(xy[own.centre] - xy, axis=1) <= 1.0) > 0.95
    fit = fit_connective_fields(src, src, pool, pool.sigmas, device=CPU, verbose=False,
                                target_positions=v, exclude_radius=4.0)  # fmt: skip
    ok = fit.centre >= 0
    assert ok.mean() > 0.9
    # The barred radius grows with the size: 4 mm + 3 sigma of the winning grid level.
    level = pool.sigmas[fit.profile.argmax(1)]
    dist = np.linalg.norm(xy[fit.centre] - xy, axis=1)
    assert np.all(dist[ok] >= 4.0 + 3 * level[ok] - 1e-6)


def test_inherited_maps_follow_the_kernel():
    v, f, xy = _mesh(21)
    pool = HeatPooling(v, f, np.arange(len(v)), [1.0, 2.0, 4.0], device=CPU)
    centre = np.array([int(np.flatnonzero((xy == 10).all(1))[0])])
    m = inherit_source_maps(xy, pool, centre, np.array([2.0]))
    np.testing.assert_allclose(m[0], [10, 10], atol=0.05)  # symmetric kernel, centred
    w = (xy[:, 0] > 10).astype(float)  # only the right half is reliable
    mw = inherit_source_maps(xy, pool, centre, np.array([2.0]), weights=w)
    assert mw[0, 0] > 11
