"""The compiled mask passes give the voxels of the plain forms they replaced."""

import numpy as np
import pytest
import torch
from scipy import ndimage

from fastfuncstuff.processing import mask as M
from fastfuncstuff.processing import mask_cpu as C

NN2 = ndimage.generate_binary_structure(3, 2)
NN1 = ndimage.generate_binary_structure(3, 1)


def _cases(n=60):
    rng = np.random.default_rng(3)
    for _ in range(n):
        shape = rng.integers(1, 24, 3)
        yield rng, rng.random(shape) < rng.uniform(0.02, 0.98)


def _count18(m):
    pad = np.pad(m, 1, mode="edge").astype(int)
    return ndimage.convolve(pad, NN2.astype(int), mode="constant")[1:-1, 1:-1, 1:-1] - m


def test_erode_many_equals_counting_neighbours_with_a_convolution():
    for rng, m in _cases():
        if m.size < 27:
            continue
        npeel, thr = int(rng.integers(1, 4)), int(rng.integers(1, 19))
        cur, layer = m.copy(), np.zeros(m.shape, int)
        for k in range(1, npeel + 1):
            gone = cur & (_count18(cur) < thr)
            layer[gone] = k
            cur &= ~gone
        for k in range(npeel, 0, -1):
            cur = cur | ((layer >= k) & (_count18(cur) > (0 if k == npeel else 1)))
        before = m.copy()
        got = M.erode_many(torch.from_numpy(m), npeel, thr).numpy()
        np.testing.assert_array_equal(got, cur)
        np.testing.assert_array_equal(m, before)  # the caller's mask is not the scratch


def test_dilate18_counts_edge_voxels_as_their_own_neighbours():
    for _, m in _cases(20):
        np.testing.assert_array_equal(C.dilate18(m, 3), m | (_count18(m) >= 3))


def test_largest_cluster_is_the_first_of_the_largest_labels():
    for _, m in _cases(120):
        labels, n = ndimage.label(m, NN1)
        size = np.bincount(labels.ravel(), minlength=2)
        size[0] = 0
        want = labels == size.argmax() if n else m
        np.testing.assert_array_equal(C.largest_cluster(m), want)


def test_clip_histogram_is_afnis_binning():
    rng = np.random.default_rng(0)
    im = (rng.gamma(2.0, 300.0, (9, 21, 17)) * (rng.random((9, 21, 17)) > 0.4)).astype(np.float32)
    im[0, 0, 0] = -5.0
    hist, sq, sfac = C.clip_histogram(im, 10000)
    assert sfac == 10000 / float(im.max())
    k = (sfac * im[im > 0].astype(np.float64) + 0.499).astype(int)
    np.testing.assert_array_equal(hist, np.bincount(k, minlength=10001))
    assert sq == (k**2).sum()
    im[3, 4, 5] = np.nan  # an empty voxel, not a NaN level for the whole image
    assert np.isfinite(M._afni_cliplevel(im))


def test_blended_threshold_equals_the_array_form():
    rng = np.random.default_rng(1)
    im, clip = rng.random((7, 11, 13), dtype=np.float32), rng.random((2, 2, 2))
    f = []
    for n in im.shape:
        up = np.clip((np.arange(n) - 0.2 * n) / (0.6 * n), 0, 1)
        f.append(np.stack([1 - up, up]))
    level = np.zeros(im.shape)
    for a, b, c in np.ndindex(2, 2, 2):
        level += clip[a, b, c] * f[0][a][:, None, None] * f[1][b][None, :, None] * f[2][c]
    np.testing.assert_array_equal(C.above_blend(im, clip, *f), im >= level.astype(np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_automask_of_a_head_is_unmoved_by_nonfinite_background(bad):
    z, y, x = np.ogrid[-20:20, -24:24, -22:22]
    head = ((z / 15) ** 2 + (y / 19) ** 2 + (x / 17) ** 2 < 1) * 1000.0
    im = (head + np.random.default_rng(0).random(head.shape) * 60).astype(np.float32)
    clean = im.copy()
    im[0, :, :], clean[0, :, :] = bad, 0.0
    got = M.automask(torch.from_numpy(im))
    assert torch.equal(got, M.automask(torch.from_numpy(clean)))
    assert abs(int(got.sum()) / (head > 0).sum() - 1) < 0.1
