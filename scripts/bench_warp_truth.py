"""Small CPU recovery experiment on a skull-stripped isotropic T1.

Example: python scripts/bench_warp_truth.py na01.nii.gz > recovery.csv
Amplitude is the peak of each sinusoidal shear in mm, not the vector norm.
Noise SD is relative to brain p99. All methods see the same noisy pair.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from fastfuncstuff.processing.formwarp import SynConfig, formwarp, jacobian_determinant
from fastfuncstuff.processing.io import load_image
from fastfuncstuff.processing.optiwarp import OptiwarpConfig, optiwarp
from fastfuncstuff.processing.warp import (
    QwarpConfig,
    _compute_support_padding,
    _crop_padding,
    qwarp,
)

CPU = torch.device("cpu")


def shear(grid, amplitude, period, inverse=False):
    """Three volume-preserving shears in zyx coordinates. Undo in reverse order."""
    z, y, x = grid
    k = 2 * np.pi / period
    if inverse:
        z = z - amplitude * np.sin(k * x + 1.3)
        y = y - amplitude * np.sin(k * z + 0.7)
        x = x - amplitude * np.sin(k * y)
    else:
        x = x + amplitude * np.sin(k * y)
        y = y + amplitude * np.sin(k * z + 0.7)
        z = z + amplitude * np.sin(k * x + 1.3)
    return np.stack((z, y, x))


def fit(method, fixed, moving):
    opts = dict(device=CPU)
    if method in ("qwarp", "qwarp_no_blur"):
        config = QwarpConfig(
            minpatch=9, blur_base=0, blur_source=3 if method == "qwarp" else 0, verb=0
        )
        padding = _compute_support_padding(fixed)
        fields = qwarp(fixed, moving, config=config, padding=padding, **opts)[1:]
        return tuple(_crop_padding(t, padding, tuple(fixed.shape)) for t in fields)
    if method == "formwarp":
        return formwarp(fixed, moving, config=SynConfig(verb=0), **opts).fwd
    return optiwarp(fixed, moving, config=OptiwarpConfig(force=method, verb=0), **opts).fwd


def score(field, truth, grid, mask, mm, fixed, moving):
    # FFS returns xyz components on a zyx grid. Score on clean intensities even
    # after fitting noisy observations, so fitting noise earns no credit.
    disp = torch.stack(field[::-1]).numpy()
    err = np.linalg.norm((disp - truth)[:, mask], axis=0) * mm
    corrected = ndi.map_coordinates(moving, grid + disp, order=3)
    return dict(
        mean_mm=err.mean(),
        p95_mm=np.percentile(err, 95),
        r=np.corrcoef(fixed[mask], corrected[mask])[0, 1],
        rmse=np.sqrt(np.mean((fixed[mask] - corrected[mask]) ** 2)),
        folds=int((jacobian_determinant(*field).numpy()[mask] <= 0).sum()),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t1")
    parser.add_argument(
        "--save",
        type=Path,
        help="Save inputs and pullbacks as compressed zyx voxel arrays per case",
    )
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["hs", "demons", "formwarp", "qwarp", "qwarp_no_blur"],
        choices=["hs", "demons", "formwarp", "qwarp", "qwarp_no_blur"],
    )
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    data, header = load_image(args.t1, device=CPU)
    spacing = header["header"].get_zooms()[:3]
    if data.ndim != 3 or not np.allclose(spacing, spacing[0]) or args.stride < 1:
        parser.error("Expected an isotropic 3D T1 and positive stride")
    mm = float(spacing[0]) * args.stride
    s = args.stride
    fixed = ndi.gaussian_filter(data.numpy(), s * 0.4)[::s, ::s, ::s].copy()
    del data
    fixed /= np.percentile(fixed[fixed > 0], 99)
    mask = ndi.binary_erosion(fixed > 0.15, iterations=2)
    grid = np.indices(fixed.shape, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise1, noise2 = rng.standard_normal((2, *fixed.shape), dtype=np.float32)
    writer = None
    for amp, period in [(2, 112), (5, 112), (2, 48), (5, 48), (0, 112)]:
        source_coords = shear(grid, amp / mm, period / mm)
        moving = ndi.map_coordinates(fixed, source_coords, order=3)
        truth = shear(grid, amp / mm, period / mm, inverse=True) - grid
        for a, b in [(0, 0), (0.02, 0.05)]:
            if not amp and not a:
                continue
            base = torch.from_numpy(fixed + a * noise1)
            src = torch.from_numpy(moving + b * noise2)
            fields = {}
            for method in ["identity", "oracle", *args.methods]:
                start = time.monotonic()
                if method == "identity":
                    field = (torch.zeros_like(base),) * 3
                elif method == "oracle":
                    field = tuple(torch.from_numpy(t) for t in truth[::-1])
                else:
                    field = fit(method, base, src)
                    if args.save:
                        fields[method] = torch.stack(field[::-1]).numpy()
                row = dict(
                    mm=round(mm, 4),
                    amp=amp,
                    period=period,
                    fixed_sd=a,
                    moving_sd=b,
                    method=method,
                    seconds=round(time.monotonic() - start, 3),
                    **score(field, truth, grid, mask, mm, fixed, moving),
                )
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
            if args.save:
                np.savez_compressed(
                    args.save / f"warp_{amp}_{period}_{b}.npz",
                    mm=mm,
                    fixed=fixed,
                    moving=moving,
                    base=base.numpy(),
                    source=src.numpy(),
                    truth=truth,
                    mask=mask,
                    **fields,
                )


if __name__ == "__main__":
    main()
