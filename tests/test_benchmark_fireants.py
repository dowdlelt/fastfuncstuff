"""The FireANTs arm of warp_mni: ITK -> AFNI warp layout, and where the arm runs."""

import nibabel as nib
import numpy as np

from fastfuncstuff.benchmark.checks.warp_mni import _fireants_available
from fastfuncstuff.benchmark.fireants_mni import itk_to_afni_warp


def test_itk_field_becomes_three_afni_subbricks(tmp_path):
    # ITK stores (x, y, z, 1, 3); 3dNwarpApply wants 3 sub-bricks of the same LPS mm values.
    # A layout slip (component axis swapped with a spatial one) would silently scramble
    # every label and det J judge, so pin values, not just shape.
    rng = np.random.default_rng(0)
    field = rng.normal(size=(5, 6, 7, 1, 3)).astype(np.float32)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [-10, 20, -30]
    img = nib.Nifti1Image(field, aff)
    img.header.set_intent(1007)
    nib.save(img, tmp_path / "itk.nii.gz")
    itk_to_afni_warp(str(tmp_path / "itk.nii.gz"), str(tmp_path / "afni.nii.gz"))
    out = nib.Nifti1Image.from_filename(tmp_path / "afni.nii.gz")
    d = np.asarray(out.dataobj)
    assert d.shape == (5, 6, 7, 3)
    np.testing.assert_array_equal(d, field[:, :, :, 0, :])
    np.testing.assert_allclose(out.affine, aff)


def test_fireants_arm_is_cuda_only():
    assert not _fireants_available("cpu")
    assert not _fireants_available("mps")
