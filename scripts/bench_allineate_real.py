"""Replay prepared allineate benchmark units without changing archived fits."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.benchmark.checks import allineate as check
from fastfuncstuff.cli.allineate import build_align_config, parse_args
from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, setup_device
from fastfuncstuff.processing.affine import (
    apply_affine,
    apply_affine_wsinc5,
    dicom_matrix_to_voxel,
    voxel_matrix_to_dicom,
)
from fastfuncstuff.processing.allineate import allineate
from fastfuncstuff.processing.bbr import ngf_eta, rst_matrix
from fastfuncstuff.processing.io import load_image
from fastfuncstuff.processing.metrics import _grad3, ngf_volume_cost
from fastfuncstuff.utils import REGISTRATION_TF32


def refine(base, source, initial, spacing, steps=32):
    """Probe a local NGF correction on a roughly 2 mm reference lattice."""
    stride = np.maximum(1, np.rint(2 / spacing).astype(int))
    fixed = base[:: stride[2], :: stride[1], :: stride[0]].contiguous()
    scale = torch.diag(base.new_tensor([*stride, 1]))
    pivot = (base.new_tensor(base.shape[::-1]) - 1) / 2
    vox = base.new_tensor(spacing)
    eta = ngf_eta(_grad3(fixed))
    p = base.new_zeros(6, requires_grad=True)
    optimizer = torch.optim.Adam([p], lr=0.1)
    best = initial.detach()
    low = base.new_tensor(float("inf"))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        params = torch.cat((p[:3], base.new_ones(3), p[3:] / vox))
        pull = initial @ rst_matrix(params, pivot, vox)
        moving = apply_affine(source, pull @ scale, tuple(fixed.shape), zero_outside=True)
        loss = ngf_volume_cost(fixed, moving, eta=eta)
        with torch.no_grad():
            best = torch.where(loss < low, pull, best)
            low = torch.where(loss < low, loss, low)
        loss.backward()
        optimizer.step()
    return best


def replay(unit, seg, dev):
    base, bh = load_image(seg / "t1_brain.nii.gz")
    src, sh = load_image(unit / "epi_mean.nii.gz")

    def tissue_map(name):
        data, header = load_image(seg / name)
        if data.shape != base.shape or not np.allclose(header["affine"], bh["affine"]):
            raise ValueError(f"{unit}: mismatched tissue grid for {name}")
        if not (data > 0).any():
            raise ValueError(f"{unit}: empty {name}")
        return data.numpy()

    mask = tissue_map("t1_brainmask.nii.gz") > 0
    wm = tissue_map("t1_c2.nii.gz")
    ba, sa = bh["affine"], sh["affine"]
    spacing = np.linalg.norm(ba[:3, :3], axis=0)
    idx = np.argwhere(mask)[:: max(1, int(mask.sum() // 200000)), ::-1]
    pts = (idx @ ba[:3, :3].T + ba[:3, 3]) * [-1, -1, 1]
    ref = check.read_aff12(unit / "ref/al.aff12.1D")
    src_dev = src.to(dev)

    def judge(name, mat, seconds, aligned=None):
        dicom = voxel_matrix_to_dicom(mat, ba, sa).cpu().numpy()
        if aligned is None:
            aligned = apply_affine_wsinc5(src_dev, mat, tuple(base.shape))
        img = aligned.cpu().numpy()
        bc = check.boundary_contrast(img, wm, mask, spacing[::-1])
        inside = check.epi_in_brain(img, mask, spacing[::-1])
        print(
            json.dumps(
                dict(
                    unit=str(unit),
                    arm=name,
                    seconds=seconds,
                    afni_mm=check.rms_displacement(ref, dicom, pts),
                    inside=inside,
                    **bc,
                    passed=bool(
                        inside > check.IN_BRAIN_MIN and bc["pos_frac"] > check.POS_FRAC_MIN
                    ),
                    matrix=dicom.tolist(),
                )
            ),
            flush=True,
        )

    for name in ("ref", "ffs", "ffs_lpa"):
        path = unit / name / "al.aff12.1D"
        if path.exists():
            mat = dicom_matrix_to_voxel(src_dev.new_tensor(check.read_aff12(path)), ba, sa)
            judge(name, mat, None)
    args = check.ARGS.copy()
    args[args.index("-cost") + 1] = "auto"
    opts = parse_args(args)
    opts.verb = 0
    cfg, _, _ = build_align_config(opts, base, bh, dev)

    def sync():
        if dev.type != "cpu":
            torch.accelerator.synchronize(dev)
        return time.perf_counter()

    start = sync()
    mat, out = allineate(base, src, cfg, bh, sh)
    elapsed = sync() - start
    mat = mat.detach().to(dev)
    judge("auto", mat, elapsed, out)
    del out
    base_dev = base.to(dev)
    start = sync()
    corrected = refine(base_dev, src_dev, mat, spacing)
    judge("ngf", corrected, sync() - start)


def main():
    parser = FfsArgumentParser(description=__doc__)
    parser.add_argument("units", nargs="+", type=Path)
    parser.add_argument("-prepared", type=Path, help="Optional alternate root for dataset/unit/seg")
    add_device_arg(parser)
    args = parser.parse_args()
    dev = setup_device(args.device, tf32=REGISTRATION_TF32)
    for unit in args.units:
        seg = unit / "seg"
        if args.prepared and not (seg / "t1_brain.nii.gz").exists():
            seg = args.prepared / unit.parent.name / unit.name / "seg"
        replay(unit, seg, dev)


if __name__ == "__main__":
    main()
