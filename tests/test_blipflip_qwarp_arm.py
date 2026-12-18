"""The 3dQwarp arm's field: an AFNI warp on its padded grid, read back as Hz on the image's."""

import nibabel as nib
import numpy as np

from fastfuncstuff.benchmark.checks.blipflip import _pe_field_hz


def test_padded_warp_is_cut_to_the_image_and_read_along_pe(tmp_path):
    vox, readout, pad = 2.0, 0.05, (3, 4, 2)
    img_aff = np.diag([vox, vox, vox, 1.0])
    img_aff[:3, 3] = (10.0, -20.0, 5.0)
    shape = (6, 7, 5)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), img_aff), tmp_path / "up.nii.gz")
    # 3dQwarp's padded grid: same axes, the origin moved out by ``pad`` voxels
    warp_aff = img_aff.copy()
    warp_aff[:3, 3] -= np.array(pad) * vox
    big = tuple(n + 2 * p for n, p in zip(shape, pad, strict=True))
    disp = np.zeros((*big, 1, 3), np.float32)
    # a displacement along j (RAS +y) that varies along i, so a wrong cut shows;
    # AFNI stores DICOM order, where +y is posterior: RAS +y is -y in the file
    ramp = np.arange(big[0], dtype=np.float32)[:, None, None]
    disp[..., 0, 1] = -ramp * 0.1
    disp[..., 0, 0] = 7.0  # along i: not part of the field
    nib.save(nib.Nifti1Image(disp, warp_aff), tmp_path / "w.nii.gz")

    hz = _pe_field_hz(tmp_path / "w.nii.gz", tmp_path / "up.nii.gz", "j", readout)

    assert hz.shape == shape
    want = (np.arange(shape[0]) + pad[0]) * 0.1 / vox / readout
    np.testing.assert_allclose(hz[:, 3, 2], want, rtol=1e-6)
