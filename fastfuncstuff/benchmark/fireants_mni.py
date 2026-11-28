"""FireANTs SyN as a nonlinear backend for the warp_mni check (run as a subprocess).

    python -m fastfuncstuff.benchmark.fireants_mni BASE SOURCE PREFIX [DEVICE]

SOURCE is the subject already through the shared ffs_allineate MNI affine (the same input
every ffs nonlinear backend gets), so FireANTs is judged as a nonlinear engine against the
same affine. SyN starts from identity with the settings its authors published for brain T1
pairs (fireants/scripts/pairwise/test_lpba40.py: CC kernel 5, scales 4-2-1 x 100-75-50
iterations, Adam lr 0.5, gradient sigma 1). Their affine stage is not used: its lr 3e-4
stops well short on a native-to-MNI start (det 0.86 against 0.74 converged on Mindboggle
Afterthought-1), and SyN then absorbs the missing scale, which the label-loss judge would
charge to the warp.

Writes PREFIX_WARP.nii.gz in AFNI layout (3 sub-bricks of base-space displacement, mm,
DICOM order) so 3dNwarpApply / 3dNwarpFuncs read it like the ffs backends' warps, and
PREFIX.nii.gz, the warped source. FireANTs saves an ITK displacement field: the same LPS
(= DICOM) millimetre displacements on the base grid, stored 5-D (x, y, z, 1, 3).
"""

from __future__ import annotations

import sys


def itk_to_afni_warp(itk_path: str, out_path: str) -> None:
    import nibabel as nib
    import numpy as np

    img = nib.Nifti1Image.from_filename(itk_path)
    d = np.asarray(img.dataobj, dtype=np.float32)
    if d.ndim != 5 or d.shape[3:] != (1, 3):
        raise ValueError(f"{itk_path}: expected an ITK (x, y, z, 1, 3) field, got {d.shape}")
    out = nib.Nifti1Image(d[:, :, :, 0, :], img.affine)
    out.header.set_qform(img.affine, code=int(img.header["qform_code"]) or 1)
    out.header.set_sform(img.affine, code=int(img.header["sform_code"]) or 1)
    nib.save(out, out_path)


def main(base: str, source: str, prefix: str, device: str = "cuda:0") -> None:
    import os

    import torch
    from fireants.io.image import (
        BatchedImages,
        FakeBatchedImages,
        Image,
    )
    from fireants.registration.syn import SyNRegistration

    F = BatchedImages([Image.load_file(base, device=device)])
    M = BatchedImages([Image.load_file(source, device=device)])
    syn = SyNRegistration(scales=[4, 2, 1], iterations=[100, 75, 50], fixed_images=F,
                          moving_images=M, loss_type="cc", cc_kernel_size=5,
                          deformation_type="compositive", optimizer="adam", optimizer_lr=0.5,
                          smooth_grad_sigma=1)  # fmt: skip
    syn.optimize()
    itk = f"{prefix}_itkWarp.nii.gz"
    syn.save_as_ants_transforms(itk)
    itk_to_afni_warp(itk, f"{prefix}_WARP.nii.gz")
    os.remove(itk)
    with torch.no_grad():
        moved = syn.evaluate(F, M)
    FakeBatchedImages(moved, F).write_image(f"{prefix}.nii.gz")


if __name__ == "__main__":
    main(*sys.argv[1:])
