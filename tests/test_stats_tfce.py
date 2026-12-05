import numpy as np
import pytest
import scipy.ndimage as nd
import torch

from fastfuncstuff.stats.cluster_gpu import build_neighbor_table
from fastfuncstuff.stats.cluster_inference import rows_source
from fastfuncstuff.stats.tfce import fwe_p, tfce_batched, tfce_inference

CPU = torch.device("cpu")


def _tfce(vol, mask=None, nn=3, **kw):
    mask = np.ones(vol.shape, bool) if mask is None else mask
    nbr = build_neighbor_table(mask, nn, CPU)
    x = torch.as_tensor(vol[mask][None].astype(np.float32))
    out = np.zeros(vol.shape, np.float32)
    out[mask] = tfce_batched(x, nbr, **kw)[0].numpy()
    return out


def test_converges_to_the_integral():
    # Two neighbours at 2 and 1, E=0.5, H=2: below h=1 the cluster has 2 voxels.
    # integral_0^1 sqrt(2) h^2 dh + integral_1^2 h^2 dh = sqrt(2)/3 + 7/3 (and sqrt(2)/3).
    vol = np.zeros((5, 5, 5), np.float32)
    vol[2, 2, 2], vol[2, 2, 3] = 2.0, 1.0
    t = _tfce(vol, dh=1e-3, E=0.5, H=2.0, two_sided=False)
    np.testing.assert_allclose(t[2, 2, 2], np.sqrt(2) / 3 + 7 / 3, rtol=2e-3)
    np.testing.assert_allclose(t[2, 2, 3], np.sqrt(2) / 3, rtol=2e-3)
    assert t.sum() == pytest.approx(t[2, 2, 2] + t[2, 2, 3])


def test_batch_rows_do_not_interact():
    rng = np.random.default_rng(1)
    mask = np.ones((10, 10, 10), bool)
    maps = np.stack(
        [nd.gaussian_filter(rng.standard_normal(mask.shape), 1).ravel() for _ in range(4)]
    )
    nbr = build_neighbor_table(mask, 1, CPU)
    x = torch.as_tensor(maps.astype(np.float32))
    joint = tfce_batched(x, nbr, dh=0.02)
    for i in range(4):
        torch.testing.assert_close(joint[i], tfce_batched(x[i : i + 1], nbr, dh=0.02)[0])


def test_two_sided_enhances_each_tail_separately():
    rng = np.random.default_rng(2)
    vol = nd.gaussian_filter(rng.standard_normal((12, 12, 12)), 1.2).astype(np.float32)
    both = _tfce(vol, dh=0.01)
    pos = _tfce(vol, dh=0.01, two_sided=False)
    neg = _tfce(-vol, dh=0.01, two_sided=False)
    np.testing.assert_allclose(both, pos - neg, rtol=1e-6, atol=1e-7)
    assert np.all(np.sign(both[both != 0]) == np.sign(vol[both != 0]))


def test_extent_is_measured_in_the_weights():
    # On a surface the extent is area; with E = 1 doubling every area doubles TFCE.
    rng = np.random.default_rng(3)
    mask = np.ones((8, 8, 8), bool)
    x = torch.as_tensor(nd.gaussian_filter(rng.standard_normal(mask.shape), 1).ravel()[None])
    x = x.float()
    nbr = build_neighbor_table(mask, 1, CPU)
    w = torch.rand(mask.size, generator=torch.Generator().manual_seed(0)) + 0.5
    a = tfce_batched(x, nbr, dh=0.02, E=1.0, weight=w)
    b = tfce_batched(x, nbr, dh=0.02, E=1.0, weight=2 * w)
    torch.testing.assert_close(b, 2 * a)


def test_clusters_touching_the_border_are_enhanced():
    # fslmaths -tfce returns 0 for parts of clusters that reach the volume edge
    # (measured: the global peak of a smooth noise map came back 0); padding with
    # zeros must change nothing here.
    rng = np.random.default_rng(4)
    vol = nd.gaussian_filter(rng.standard_normal((14, 14, 14)), 2).astype(np.float32)
    vol /= vol.std()
    t = _tfce(vol, dh=0.02)
    tp = _tfce(np.pad(vol, 2), dh=0.02)[2:-2, 2:-2, 2:-2]
    np.testing.assert_allclose(t, tp, rtol=1e-6)
    assert np.all(t[vol > 0.02] > 0)


def test_inference_finds_a_blob_and_not_the_noise():
    rng = np.random.default_rng(5)
    shape = (16, 16, 16)
    mask = np.ones(shape, bool)

    def noise():
        v = nd.gaussian_filter(rng.standard_normal(shape), 1.5)
        return (v / v.std())[mask]

    zz, yy, xx = np.mgrid[:16, :16, :16]
    blob = 5.0 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2 + (zz - 8) ** 2) / (2 * 2.0**2))
    observed = noise() + blob[mask]
    null = np.stack([noise() for _ in range(99)]).astype(np.float32)
    res = tfce_inference(observed, rows_source(null, CPU), len(null), mask, device=CPU,
                         verbose=False)  # fmt: skip
    centre = np.ravel_multi_index((8, 5, 5), shape)  # mgrid: zz is axis 0
    far = blob[mask] < 1e-3
    assert res.p_fwe[centre] <= 0.05
    assert np.median(res.p_fwe[far]) > 0.5
    assert res.p_fwe.min() >= 1 / 100  # the observed map is counted once


def test_fwe_p_counts_ties_and_the_observed():
    null = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(fwe_p(np.array([3.0, 0.5, -2.0]), null), [0.5, 1.0, 0.75])


@pytest.mark.parametrize("nn", [1, 3])
def test_union_find_matches_relabelling(nn):
    # The CPU union-find and the device relabelling path integrate on one grid.
    from fastfuncstuff.stats.tfce import _tfce_labelled

    rng = np.random.default_rng(6)
    mask = nd.binary_erosion(np.ones((14, 14, 14), bool), iterations=1)
    maps = np.stack(
        [nd.gaussian_filter(rng.standard_normal(mask.shape), 1.3)[mask] for _ in range(3)]
    )
    x = torch.as_tensor(maps.astype(np.float32))
    nbr = build_neighbor_table(mask, nn, CPU)
    w = torch.rand(int(mask.sum()), generator=torch.Generator().manual_seed(1)) + 0.5
    for weight in (None, w):
        a = tfce_batched(x, nbr, dh=0.013, weight=weight)
        b = _tfce_labelled(x, nbr, dh=0.013, E=0.5, H=2.0, two_sided=True, weight=weight)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
