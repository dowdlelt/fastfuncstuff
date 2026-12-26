#!/usr/bin/env python3
"""Measure when merging the runs' HRF operators pays, for ``prf._MERGE_WORK_PER_LAUNCH``.

``ffs_pyrf`` can convolve each run with its own small operator, or all runs at once with one
operator that holds zeros between them. The first launches more, the second multiplies more.
This times both over the shapes sessions come in and fits the number the rule needs::

    python scripts/bench_prf_merge.py              # every device this machine has
    python scripts/bench_prf_merge.py cuda:float32

About 15 s a device. Run it with nothing else on the machine, and after a torch upgrade.
"""

from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import torch

from fastfuncstuff.design.prf import _HRFApplier

RUNS = (2, 6, 12)
SHAPES = ((150, 17), (300, 60), (300, 300), (600, 600))  # timepoints, distinct frames
HRFS = (1, 5, 15)
VOXELS = (64, 512, 2464)


def wait(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def milliseconds(work, device: torch.device, repeats: int) -> float:
    work()
    wait(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        wait(device)
        times.append(time.perf_counter() - start)
    return 1e3 * sorted(times)[repeats // 3]


def sweep(device: torch.device, dtype: torch.dtype) -> np.ndarray:
    make = {"device": device, "dtype": dtype}
    rows = []
    for n_runs, (time_, frames), n_hrfs in itertools.product(RUNS, SHAPES, HRFS):
        each = [torch.randn(n_hrfs, time_, frames, **make) for _ in range(n_runs)]
        merged = torch.zeros(n_hrfs, n_runs * time_, n_runs * frames, **make)
        for i, matrix in enumerate(each):
            merged[:, i * time_ : (i + 1) * time_, i * frames : (i + 1) * frames] = matrix
        for voxels in VOXELS:
            bounds = [round(voxels * g / n_hrfs) for g in range(n_hrfs + 1)]
            applier = _HRFApplier(torch.zeros(n_hrfs, 4, **make), bounds)
            tables = [torch.randn(frames, voxels, **make) for _ in range(n_runs)]
            repeats = 7 if merged[0].numel() * voxels < 2e9 else 3
            separate_ms = milliseconds(
                lambda a=applier, m=each, t=tables: torch.cat(
                    [a._convolve(x, y, 1) for x, y in zip(m, t, strict=True)]
                ),
                device,
                repeats,
            )
            merged_ms = milliseconds(
                lambda a=applier, m=merged, t=tables: a._convolve(m, torch.cat(t), 1),
                device,
                repeats,
            )
            extra = (merged[0].numel() - n_runs * time_ * frames) * voxels
            rows.append((extra, (n_runs - 1) * n_hrfs, separate_ms, merged_ms))
    return np.array(rows)


def report(name: str, rows: np.ndarray) -> None:
    extra, saved, separate, merged = rows.T
    best = np.minimum(separate, merged)
    totals = {
        k: np.where(extra <= k * saved, merged, separate).sum() for k in np.logspace(4, 10, 121)
    }
    k = min(totals, key=totals.__getitem__)
    near = [x for x, total in totals.items() if total <= 1.02 * totals[k]]
    speed = separate / merged
    print(
        f"{name}: merged faster in {int((speed > 1).sum())} of {len(rows)} shapes "
        f"({speed.min():.2f}x to {speed.max():.2f}x)\n"
        f"  total: separate {separate.sum():.0f} ms, merged {merged.sum():.0f}, "
        f"best of both {best.sum():.0f}\n"
        f"  best rule: {k:.1e} multiplications per launch, {totals[k]:.0f} ms "
        f"(within 2% from {min(near):.1e} to {max(near):.1e})"
    )


def main() -> None:
    cases = sys.argv[1:]
    if not cases:
        cases = ["cpu:float32", "cpu:float64"]
        if torch.backends.mps.is_available():
            cases.append("mps:float32")
        if torch.cuda.is_available():
            cases += ["cuda:float32", "cuda:float64"]
    for case in cases:
        device, dtype = case.rsplit(":", 1)
        report(case, sweep(torch.device(device), getattr(torch, dtype)))


if __name__ == "__main__":
    main()
