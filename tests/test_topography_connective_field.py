import numpy as np
import torch

from fastfuncstuff.topography.connective_field import (
    compare_conditions,
    condition_blocks,
    default_sigmas,
    fit_connective_fields,
    inherit_source_maps,
    inherited_prf_size,
    pooled_source,
)

CPU = torch.device("cpu")


def _sheet(step: float = 1.0, size: float = 30.0):
    g = np.arange(0, size + 1e-9, step)
    xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1).astype(np.float32)
    return xy, d


def _source(d: np.ndarray, n_time: int, seed: int, smooth: float = 1.0):
    """Spatially correlated source activity, as neighbouring V1 vertices are."""
    rng = np.random.default_rng(seed)
    k = np.exp(-(d.astype(np.float64) ** 2) / (2 * smooth**2))
    return k @ rng.standard_normal((len(d), n_time))


def _targets(src, d, centres, sigmas, noise, seed):
    rng = np.random.default_rng(seed + 1)
    w = np.exp(-(d[centres].astype(np.float64) ** 2) / (2 * np.asarray(sigmas)[:, None] ** 2))
    w /= w.sum(1, keepdims=True)
    y = w @ src
    return y + noise * y.std(1, keepdims=True) * rng.standard_normal(y.shape)


def test_recovers_centre_and_size():
    xy, d = _sheet()
    src = _source(d, 400, seed=0)
    interior = np.flatnonzero(((xy > 8) & (xy < 22)).all(1))
    rng = np.random.default_rng(3)
    centres = rng.choice(interior, 40, replace=False)
    sigmas = rng.uniform(1.5, 5.0, 40)
    y = _targets(src, d, centres, sigmas, noise=0.5, seed=3)
    fit = fit_connective_fields(src, y, d, default_sigmas(0.5, 10, 16), device=CPU, verbose=False)
    err = np.linalg.norm(xy[fit.centre] - xy[centres], axis=1)
    assert np.median(err) <= 1.0
    ratio = fit.sigma / sigmas
    assert 0.8 < np.median(ratio) < 1.25
    # Bigger true fields are fitted bigger: the size estimate carries information.
    assert np.corrcoef(fit.sigma, sigmas)[0, 1] > 0.8


def test_centres_stay_in_their_group():
    xy, d = _sheet(step=1.5, size=15)
    n = len(xy)
    # Two disconnected sheets (hemispheres) with *identical* activity: only the group
    # restriction stops a target from picking the other sheet's twin centre.
    big = np.full((2 * n, 2 * n), np.inf, np.float32)
    big[:n, :n] = d
    big[n:, n:] = d
    src1 = _source(d, 200, seed=1)
    src = np.r_[src1, src1]
    y = _targets(src1, d, np.array([10, 40, 60]), [2.0, 2.0, 2.0], noise=0.3, seed=1)
    y = np.r_[y, y]
    groups = np.r_[np.zeros(n, int), np.ones(n, int)]
    fit = fit_connective_fields(
        src,
        y,
        big,
        default_sigmas(0.5, 6, 8),
        source_group=groups,
        target_group=np.array([0, 0, 0, 1, 1, 1]),
        device=CPU,
        verbose=False,
    )
    assert (fit.centre[:3] < n).all() and (fit.centre[3:] >= n).all()


def test_pooled_source_predicts_target():
    xy, d = _sheet()
    src = _source(d, 300, seed=2)
    c, s = np.array([200, 500]), np.array([2.0, 4.0])
    w = np.exp(-(d[c].astype(np.float64) ** 2) / (2 * s[:, None] ** 2))
    w[d[c] > 3 * s[:, None]] = 0  # the fitted weights are truncated at 3 sigma
    y = (w / w.sum(1, keepdims=True)) @ src
    p = pooled_source(src, d, c, s, device=CPU).numpy()
    np.testing.assert_allclose(p, y, rtol=1e-4, atol=1e-5)


def test_inherited_maps_and_mixture_size():
    xy, d = _sheet()
    centre = np.array([np.argmin(np.linalg.norm(xy - 15, axis=1))])
    # A linear map averaged under a symmetric Gaussian away from any edge is its
    # value at the centre.
    got = inherit_source_maps(xy, d, centre, np.array([3.0]))
    np.testing.assert_allclose(got[0], xy[centre[0]], atol=1e-6)
    # Zero-size source pRFs: the mixture's spread is the spread of the positions
    # themselves, i.e. sigma of the CF when the map is the identity.
    size = inherited_prf_size(xy[:, 0], xy[:, 1], np.zeros(len(xy)), d, centre, np.array([3.0]))
    assert abs(size[0] - 3.0) < 0.15  # truncation at 3 sigma trims the tails slightly


def test_condition_blocks_split_at_runs_and_labels():
    labels = np.array([1, 1, 2, 2, 0, 1, 1, 1, 2])
    block_of, block_label, position = condition_blocks(labels, [0, 6])
    assert list(block_of) == [0, 0, 1, 1, -1, 2, 3, 3, 4]  # run 2 starts mid-stretch at 6
    assert list(block_label) == [1, 2, 1, 1, 2]
    assert list(position) == [0, 1, 3, 0, 1]  # the left-out stretch still counts


def test_condition_comparison_finds_changed_size_only():
    # Half the targets pool a narrow field in condition 1 and a wide one in
    # condition 2; the rest keep one size. Only the first half should be flagged.
    xy, d = _sheet(step=1.25, size=20)
    src = _source(d, 480, seed=5)
    labels = np.tile(np.repeat([1, 2], 30), 8)  # 16 blocks of 30, 2 runs of 240
    rng = np.random.default_rng(5)
    interior = np.flatnonzero(((xy > 6) & (xy < 14)).all(1))
    centres = rng.choice(interior, 24, replace=False)
    s1 = np.r_[np.full(12, 1.5), np.full(12, 3.0)]
    s2 = np.r_[np.full(12, 5.0), np.full(12, 3.0)]
    y = np.where(
        labels == 1, _targets(src, d, centres, s1, 0.4, 5), _targets(src, d, centres, s2, 0.4, 6)
    )
    cmp = compare_conditions(src, y, d, default_sigmas(0.5, 10, 14), labels, [0, 240], xy,
                             n_perm=40, device=CPU, verbose=False)  # fmt: skip
    assert np.median(cmp.log_sigma_ratio[:12]) > np.log(2)
    assert np.all(cmp.p_sigma[:12] <= 0.05)
    assert np.median(cmp.p_sigma[12:]) > 0.2
    # Measured 2 of 12 unchanged targets at p <= 0.05 (0.6 expected): allow 3.
    assert int((cmp.p_sigma[12:] <= 0.05).sum()) <= 3
