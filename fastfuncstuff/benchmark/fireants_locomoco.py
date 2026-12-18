"""FireANTs SyN per volume: the GPU reference arm of the locomoco check (run as a subprocess).

    python -m fastfuncstuff.benchmark.fireants_locomoco MEDIAN SERIES PREFIX PE_VOX [DEVICE] [BATCH]

Every volume of SERIES (the check's moco'd block) is registered to MEDIAN, BATCH volumes at
a time on the GPU, the deformation restricted to the voxel phase-encode axis PE_VOX (0, 1, 2
for i, j, k): the gradient of FireANTs' warp parameter is masked to that one component at
every level, and a one-component field stays one-component through composition, smoothing
and SyN's inverse. That is locomoco's model exactly (ANTs' ``-g`` restricts the nearest
physical axis instead). SyN uses the settings its authors published for brain pairs, as the
warp_mni arm does (fireants/scripts/pairwise/test_lpba40.py), deliberately not tuned here.

Writes PREFIX_v####_warp.nii.gz, one ITK displacement field (LPS mm) per volume. The check
resamples with antsApplyTransforms LanczosWindowedSinc outside the clock, the resampler its
ANTs arm uses: FireANTs' own output is trilinear, which would raise its tSNR for free.
"""

from __future__ import annotations

import sys


def restrict_to_axis(warp_module, axis: int) -> None:
    """Zero the warp gradient's other components, now and after every level's resize
    (``set_size`` builds a new parameter and re-attaches hooks through this method)."""
    import torch

    attach = warp_module.attach_grad_hook

    def attach_with_mask() -> None:
        attach()
        w = warp_module.warp
        keep = torch.zeros(w.shape[-1], dtype=w.dtype, device=w.device)
        keep[axis] = 1
        w.register_hook(lambda g: g * keep)

    warp_module.attach_grad_hook = attach_with_mask
    attach_with_mask()


def main(median: str, series: str, prefix: str, pe_vox: str, device: str = "cuda:0",
         batch: str = "10") -> None:  # fmt: skip
    import os

    os.environ.setdefault("TQDM_DISABLE", "1")  # a bar per level per batch floods commands.log
    import SimpleITK as sitk  # noqa: N813
    import torch
    from fireants.io.image import BatchedImages, Image
    from fireants.registration.syn import SyNRegistration

    target = Image(sitk.ReadImage(median, sitk.sitkFloat32), device=device)
    s4 = sitk.ReadImage(series, sitk.sitkFloat32)
    n, step, axis = s4.GetSize()[3], int(batch), int(pe_vox)
    for a in range(0, n, step):
        idx = range(a, min(n, a + step))
        moving = BatchedImages([Image(s4[:, :, :, t], device=device) for t in idx])
        fixed = BatchedImages([target] * len(idx))  # SyN pairs the batches one to one
        syn = SyNRegistration(scales=[4, 2, 1], iterations=[100, 75, 50], fixed_images=fixed,
                              moving_images=moving, loss_type="cc", cc_kernel_size=5,
                              deformation_type="compositive", optimizer="adam", optimizer_lr=0.5,
                              smooth_grad_sigma=1)  # fmt: skip
        for w in (syn.fwd_warp, syn.rev_warp):
            restrict_to_axis(w, axis)
        syn.optimize()
        syn.save_as_ants_transforms([f"{prefix}_v{t:04d}_warp.nii.gz" for t in idx])
        del syn, moving
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:])
