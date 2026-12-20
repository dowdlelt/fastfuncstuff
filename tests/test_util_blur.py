"""ffs_util_blur: the blurs it offers are the AFNI ones they name, and diffusion respects the mask."""

import shutil
import subprocess

import numpy as np
import pytest
import torch

from fastfuncstuff.cli.util_blur import main
from fastfuncstuff.processing.blur import blur_4d

nib = pytest.importorskip("nibabel")
CPU = torch.device("cpu")
VOX = (3.0, 3.0, 3.5)


def _series(shape=(24, 20, 18, 3), seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) * 10 + 100).astype(np.float32)


def _two_halves(shape):
    """A box cut in two by a 4-voxel gap along x."""
    m = np.zeros(shape, bool)
    m[3:-3, 3:-3, 2:-2] = True
    m[10:14] = False
    return m


def test_diffusion_conserves_the_mask_total_and_never_crosses_a_gap():
    """3dBlurInMask's diffusion only moves signal between in-mask neighbours: what one
    half of the mask holds stays in that half, and the outside stays 0."""
    x = _series()
    m = _two_halves(x.shape[:3])
    x[14:] = 0.0  # signal only on the low side of the gap
    out = blur_4d(x, VOX, (8.0, 8.0, 8.0), mask=m, inmask="diffuse", device=CPU)
    left = m.copy()
    left[10:] = False
    np.testing.assert_allclose(
        out[left].sum(axis=0), (x * m[..., None])[left].sum(axis=0), rtol=1e-5
    )
    assert np.abs(out[14:]).max() == 0.0
    assert np.abs(out[~m]).max() == 0.0


def test_gauss_in_mask_keeps_a_constant_and_preserve_keeps_the_outside():
    """Normalised by the blurred mask, a flat field stays flat up to the mask's edge; with
    preserve the voxels outside are the input's."""
    x = _series()
    m = _two_halves(x.shape[:3])
    flat = np.where(m[..., None], 7.0, x).astype(np.float32)
    out = blur_4d(flat, VOX, (6.0, 6.0, 6.0), mask=m, inmask="gauss", preserve=True, device=CPU)
    np.testing.assert_allclose(out[m], 7.0, rtol=1e-5)
    np.testing.assert_array_equal(out[~m], flat[~m])


def test_anisotropic_fwhm_blurs_only_the_axes_asked():
    """FWHM 0 in x and y: every (i, j) column is blurred on its own, so shuffling the
    input's columns shuffles the output's the same way, while z is smoothed."""
    x = _series()
    perm = np.random.default_rng(1).permutation(x.shape[0])
    out = blur_4d(x, VOX, (0.0, 0.0, 6.0), device=CPU)
    np.testing.assert_allclose(
        blur_4d(x[perm], VOX, (0.0, 0.0, 6.0), device=CPU), out[perm], rtol=1e-6
    )
    assert np.diff(out, axis=2).std() < 0.5 * np.diff(x, axis=2).std()


@pytest.mark.skipif(shutil.which("3dBlurInMask") is None, reason="AFNI not on PATH")
@pytest.mark.parametrize(
    ("afni_args", "ffs_args"),
    [
        (["-1blur_fwhm", "5", "-doall"], ["-fwhm", "5"]),
        (["-FWHM", "6", "-mask", "m.nii"], ["-fwhm", "6", "-mask", "m.nii"]),
        (["-FWHMxyz", "4", "8", "2", "-mask", "m.nii", "-preserve"],
         ["-fwhm_xyz", "4", "8", "2", "-mask", "m.nii", "-preserve"]),
    ],
)  # fmt: skip
def test_matches_afni(tmp_path, monkeypatch, afni_args, ffs_args):
    """The whole-grid blur is 3dmerge -1blur_fwhm and -mask is 3dBlurInMask, to float
    rounding. Measured 2026-12-18 on a 3T run: 3e-7 and 5e-7 of the data's range."""
    monkeypatch.chdir(tmp_path)
    x = _series()
    aff = np.diag([*VOX, 1.0])
    nib.save(nib.Nifti1Image(x, aff), "x.nii")
    nib.save(nib.Nifti1Image(_two_halves(x.shape[:3]).astype(np.uint8), aff), "m.nii")
    tool = ["3dmerge"] if afni_args[0] == "-1blur_fwhm" else ["3dBlurInMask", "-float"]
    io = ["-prefix", "a.nii"] + (["x.nii"] if tool[0] == "3dmerge" else [])
    pre = [] if tool[0] == "3dmerge" else ["-input", "x.nii"]
    subprocess.run([*tool, "-overwrite", *pre, *afni_args, *io], check=True, capture_output=True)
    assert main(["-input", "x.nii", *ffs_args, "-prefix", "f.nii", "-device", "cpu", "-quiet"]) == 0
    a = np.asarray(nib.load("a.nii").dataobj, dtype=np.float32)
    f = np.asarray(nib.load("f.nii").dataobj, dtype=np.float32)
    np.testing.assert_allclose(f, a, atol=2e-4)  # values ~100


@pytest.mark.parametrize("shape", [(24, 20, 18, 3), (48, 40, 36, 2)])  # torch path; numba path
def test_whole_grid_edges_mirror_alike_at_both_ends(shape):
    # AFNI before 26.3 repeated the edge voxel at the high end of x and y only, so a
    # flipped input did not blur to the flipped output there (4b677d3c fixed it).
    x = _series(shape)
    out = blur_4d(x, VOX, (6.0, 6.0, 6.0), device=CPU)
    for axis in range(3):
        flipped = blur_4d(np.flip(x, axis).copy(), VOX, (6.0, 6.0, 6.0), device=CPU)
        np.testing.assert_allclose(np.flip(flipped, axis), out, rtol=0, atol=1e-4)
