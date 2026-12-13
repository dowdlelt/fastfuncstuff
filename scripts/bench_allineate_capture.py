"""Measure rigid capture range using a real 3-D volume and known rigid motion.

Run e.g. python scripts/bench_allineate_capture.py -input epi_mean.nii.gz -device cpu,4
Use the same -n_rot for matched device searches. Timings include final interpolation
and any retries, excluding input IO and generation of the moving image.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import affine_transform, distance_transform_edt
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from fastfuncstuff.benchmark.checks.allineate import rms_displacement
from fastfuncstuff.cli.allineate import build_align_config, parse_args
from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, setup_device
from fastfuncstuff.processing.affine import apply_affine
from fastfuncstuff.processing.allineate import allineate
from fastfuncstuff.processing.bbr import ngf_eta
from fastfuncstuff.processing.io import load_image
from fastfuncstuff.processing.metrics import _grad3, ngf_volume_cost
from fastfuncstuff.utils import REGISTRATION_TF32

# Translation norm in mm, rotation angle in degrees, fractional source z extent.
CASES = {
    "identity": (0, 0, 0, 1),
    "small": (2, 2, 0, 1),
    "medium": (12, 12, 0, 1),
    "large": (25, 25, 0, 1),
    "extreme": (40, 45, 0, 1),
    "slab": (12, 12, 0.22, 0.55),
    "slab_far": (25, 25, 0.45, 0.70),
}


def challenge(volume, affine, case, contrast, seed):
    """Resample in physical space. Return the exact base-to-source voxel pull."""
    mm, angle, lo, hi = CASES[case]
    z = volume.shape[0]
    start, stop = round(lo * z), round(hi * z)
    src = volume.clone()
    truth = np.eye(4)
    truth[2, 3] = -start
    native = affine @ np.linalg.inv(truth)
    rng = np.random.default_rng(seed)
    axis, direction = rng.normal(size=(2, 3))
    rot = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(angle)).as_matrix()
    centre = affine[:3, :3] @ ((np.array(volume.shape[::-1]) - 1) / 2) + affine[:3, 3]
    error = np.eye(4)
    error[:3, :3] = rot
    error[:3, 3] = centre - rot @ centre + mm * direction / np.linalg.norm(direction)
    # Restrict scoring to tissue in the actual slab, fixed before registration.
    vmax = torch.quantile(src.flatten()[::4], 0.995)
    tissue = src > 0.25 * vmax
    if not tissue.any():
        raise ValueError("No bright voxels in source")
    if contrast != "same":
        inverted = (1.5 * vmax - src).clamp_min(0.1 * vmax)
        invert = tissue.clone()
        if contrast == "mixed":
            invert[..., : src.shape[-1] // 2] = False
        if contrast == "interior":
            # Keep the outer 3 mm and blend through the next 6 mm to avoid
            # creating a sharp synthetic interface for gradient-based scores.
            spacing = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
            depth = distance_transform_edt(tissue.numpy(), sampling=spacing)
            blend = torch.from_numpy(np.clip((depth - 3) / 6, 0, 1)).to(src)
            src.lerp_(inverted, blend)
        else:
            src[invert] = inverted[invert]
    points = tissue.nonzero().flip(1).numpy().astype(float)
    if angle or mm:
        truth = np.linalg.solve(native, error @ affine)
    shape = (stop - start, *volume.shape[1:])
    reverse = np.eye(4)[[2, 1, 0, 3]]
    moving = affine_transform(
        src.numpy(), reverse @ np.linalg.inv(truth) @ reverse, output_shape=shape, order=3
    )
    mapped = points @ truth[:3, :3].T + truth[:3, 3]
    valid = ((mapped >= 0) & (mapped <= np.array(shape[::-1]) - 1)).all(axis=1)
    if not valid.any():
        raise ValueError("No visible tissue in slab")
    return torch.from_numpy(moving), native, truth, points[valid]


def polish_ngf(base, source, affine, initial):
    """CPU experiment: bounded rigid correction about the base centre in world space."""
    centre = affine[:3, :3] @ ((np.array(base.shape[::-1]) - 1) / 2) + affine[:3, 3]
    best = (float("inf"), initial)
    eta = ngf_eta(_grad3(base))

    def objective(p):
        nonlocal best
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(np.deg2rad(p[3:])).as_matrix()
        delta[:3, 3] = centre - delta[:3, :3] @ centre + p[:3]
        pull = initial @ np.linalg.solve(affine, delta @ affine)
        warped = apply_affine(
            source, torch.as_tensor(pull).to(source), tuple(base.shape), zero_outside=True
        )
        value = float(ngf_volume_cost(base, warped, eta=eta))
        if value < best[0]:
            best = (value, pull)
        return value

    minimize(
        objective,
        np.zeros(6),
        method="L-BFGS-B",
        bounds=[(-5, 5)] * 6,
        options={"eps": 0.01, "maxiter": 15, "maxls": 5},
    )
    return best[1]


def main():
    parser = FfsArgumentParser(description=__doc__)
    parser.add_argument("-input", type=Path, required=True)
    parser.add_argument("-case", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument(
        "-contrast", choices=["same", "inverse", "mixed", "interior"], nargs="+", default=["same"]
    )
    parser.add_argument("-cost", nargs="+", default=["auto"])
    parser.add_argument("-seed", type=int, nargs="+", default=[42])
    parser.add_argument("-n_rot", type=int)
    parser.add_argument(
        "-judge_ngf",
        action="store_true",
        help="Score aligned images by gradient orientation outside the fit timer",
    )
    parser.add_argument(
        "-probe_ngf",
        action="store_true",
        help="Measure a separate CPU-only NGF polish after fitting",
    )
    parser.add_argument("-verbose", action="store_true")
    add_device_arg(parser)
    args = parser.parse_args()
    dev = setup_device(args.device, tf32=REGISTRATION_TF32)
    if args.probe_ngf and dev.type != "cpu":
        parser.error("-probe_ngf requires -device cpu")
    base, header = load_image(args.input)
    if base.ndim != 3:
        raise ValueError("Supply a 3-D reference")
    for seed in args.seed:
        for case in args.case:
            for contrast in args.contrast:
                src, native, truth, pts = challenge(base, header["affine"], case, contrast, seed)
                before = rms_displacement(header["affine"], native @ truth, pts)
                for cost in args.cost:
                    opts = parse_args(["-rigid", "-cost", cost])
                    opts.verb = int(args.verbose)
                    cfg, _, _ = build_align_config(opts, base, header, dev)
                    cfg.coarse_n_rot = args.n_rot
                    t0 = time.perf_counter()
                    mat, out = allineate(base, src, cfg, header, {"affine": native})
                    matrix = mat.detach().cpu().double().numpy()
                    if dev.type != "cpu":
                        torch.accelerator.synchronize(dev)
                    elapsed = time.perf_counter() - t0
                    extra = {}
                    if args.probe_ngf:
                        start = time.perf_counter()
                        polished = polish_ngf(base, src, header["affine"], matrix)
                        extra["polish_seconds"] = time.perf_counter() - start
                        extra["polish_mm"] = rms_displacement(
                            native @ polished, native @ truth, pts
                        )
                    if args.judge_ngf:
                        extra["ngf"] = float(ngf_volume_cost(base.to(out), out))
                    after = rms_displacement(native @ matrix, native @ truth, pts)
                    print(
                        json.dumps(
                            dict(
                                input=str(args.input),
                                device=str(dev),
                                case=case,
                                contrast=contrast,
                                seed=seed,
                                cost=cost,
                                n_rot=args.n_rot,
                                before_mm=before,
                                after_mm=after,
                                seconds=elapsed,
                                **extra,
                            )
                        ),
                        flush=True,
                    )
                    del out


if __name__ == "__main__":
    main()
