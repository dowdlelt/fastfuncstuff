"""Moving an atlas: every point gets the label with the largest trilinear share."""

import nibabel as nib
import numpy as np
import pytest
import torch
from scipy import ndimage

from fastfuncstuff.processing.interp import _label_votes, label_resample_3d, warp_image


def _atlas(shape=(11, 13, 9), n=6):
    g = np.random.default_rng(3)
    blobs = ndimage.gaussian_filter(g.standard_normal((n, *shape)), (0, 1.2, 1.2, 1.2))
    return np.array([0, 3, 7, 40, 41, 2000])[blobs.argmax(0)].astype(np.float32)


def _by_definition(v, x, y, z):
    """Each label's own 0/1 image interpolated, and the first of the largest."""
    labels = np.unique(v)
    share = [
        ndimage.map_coordinates((v == q).astype(float), (z, y, x), order=1, mode="nearest")
        for q in labels
    ]
    out = labels[np.argmax(np.round(share, 12), axis=0)]
    for p, n in zip((z, y, x), v.shape, strict=True):
        out = np.where((p < -0.5) | (p > n - 0.5), 0, out)
    return out


def _torch_vote(v, *at):
    return _label_votes(v[None], *at)[0]


@pytest.mark.parametrize("route", [label_resample_3d, _torch_vote])
@pytest.mark.parametrize("step", [None, 0.5])
def test_the_largest_share_wins_and_the_smallest_of_equals(route, step):
    # In steps of half a voxel most points on a border are ties.
    v = _atlas()
    at = np.random.default_rng(4).uniform(-1.2, 13.2, (3, 20000))
    at = at if step is None else np.round(at / step) * step
    got = route(torch.from_numpy(v), *(torch.from_numpy(p) for p in at))
    np.testing.assert_array_equal(got.numpy(), _by_definition(v, *at))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")
def test_a_metal_atlas_comes_back_on_metal():
    v = torch.from_numpy(_atlas())
    at = [torch.rand(500) * n for n in reversed(v.shape)]
    got = label_resample_3d(v.to("mps"), *(p.to("mps") for p in at))
    assert got.device.type == "mps"
    assert torch.equal(got.cpu(), label_resample_3d(v, *at))


def test_a_stack_shares_its_points():
    a, b = torch.from_numpy(_atlas()), torch.from_numpy(_atlas(n=4))
    at = [torch.rand(4, 5) * n for n in reversed(a.shape)]
    got = label_resample_3d(torch.stack((a, b)), *at)
    assert got.shape == (2, 4, 5)
    for one, v in zip(got, (a, b), strict=True):
        assert torch.equal(one, label_resample_3d(v, *at))


def _save(path, v, affine):
    nib.save(nib.Nifti1Image(v.transpose(2, 1, 0).astype(np.int16), affine), path)


def _load(path):
    return np.asarray(nib.load(path).dataobj).squeeze().transpose(2, 1, 0)


def test_both_tools_take_label(tmp_path):
    from fastfuncstuff.cli.nwarp import main as nwarp
    from fastfuncstuff.cli.util_resample import main as resample

    v = _atlas()
    src, out = tmp_path / "atlas.nii.gz", tmp_path / "out.nii.gz"
    _save(src, v, np.diag([2.0, 2.0, 2.0, 1.0]))
    resample(f"-input {src} -prefix {out} -dxyz 1.25 1.25 1.25 -rmode label -device cpu".split())
    im = nib.load(out)
    back = np.linalg.inv(nib.load(src).affine) @ im.affine
    ijk = np.indices(im.shape[:3])[::-1].transpose(0, 3, 2, 1)[::-1]
    x, y, z = (back[a, a] * ijk[a] + back[a, 3] for a in range(3))
    np.testing.assert_array_equal(_load(out), _by_definition(v, x, y, z))

    # 0.6 mm towards LPS +x, which is 0.3 voxels down this RAS grid
    shift, moved = tmp_path / "shift.aff12.1D", tmp_path / "moved.nii.gz"
    np.savetxt(shift, [[1, 0, 0, 0.6, 0, 1, 0, 0, 0, 0, 1, 0]])
    nwarp(f"-nwarp {shift} -source {src} -prefix {moved} -interp label -device cpu".split())
    zero = torch.zeros(v.shape)
    want = warp_image(torch.from_numpy(v), zero - 0.3, zero, zero, mode="label")
    np.testing.assert_array_equal(_load(moved), want.numpy())
