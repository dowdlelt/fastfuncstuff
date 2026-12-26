#!/usr/bin/env python3
"""Measure ``utils._MPS_CPU_UP_TO``: the size at which Metal overtakes the CPU, per op.

    python scripts/bench_mps_sizes.py            # every op, ~2 minutes
    python scripts/bench_mps_sizes.py blok_score

Each op is timed on both devices over shapes the tools really use, and every size is tried
as the limit. The one printed loses the least against always choosing right, with the range
of limits that do as well to 2%. Run it after a torch upgrade, with nothing else running.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterator

import numpy as np
import torch

from fastfuncstuff.processing import cost_blok as cb

CPU, MPS = torch.device("cpu"), torch.device("mps")


def _smooth(shape: tuple[int, ...]) -> torch.Tensor:
    small = torch.randn(1, 1, *(max(2, n // 4) for n in shape))
    return torch.nn.functional.interpolate(small, size=shape, mode="trilinear")[0, 0]


def _blok(gradient: bool) -> Iterator[tuple[str, float, Callable]]:
    """Poses x points of a registration's cost, the points where a base would have them."""
    rng = np.random.default_rng(0)
    for n, points in (
        (64, 10_000), (64, 40_000), (96, 120_000), (160, 300_000), (192, 700_000),
        (256, 2_000_000), (320, 6_000_000),
    ):  # fmt: skip
        k = torch.from_numpy(np.sort(rng.choice(n**3, points, replace=False)))
        xyz = torch.stack((k % n, k // n % n, k // (n * n)), 1).float()
        bloks = cb.assign_bloks_points(xyz.double(), "tohd", None, (1.0, 1.0, 1.0))
        base, source = _smooth((n, n, n)).reshape(-1)[k], _smooth((n, n, n))
        held = {}
        for device in (CPU, MPS):
            prep = cb.prepare_local_pearson_batched(
                base.to(device), torch.ones(points, device=device), bloks
            )
            held[device] = prep, source.to(device), cb.sorted_blok_points(prep, xyz.to(device))
        for poses in (1, 5, 17) if gradient else (1, 8, 17, 64, 320):
            if poses * points > 4e8:
                continue
            mats = torch.eye(4).repeat(poses, 1, 1)
            mats[:, :3, 3] = 2 * torch.rand(poses, 3)
            mats[:, 0, 1] = 0.03

            def run(device, mats=mats, held=held):
                m = mats.clone().requires_grad_(gradient)  # the search keeps them on the CPU
                prep, volume, pts = held[device]
                score = cb.affine_local_pearson_fused(prep, volume, m.to(device), pts).to(CPU)
                if gradient:
                    score.sum().backward()

            yield f"{n}^3, {points} points, {poses} poses", poses * points, run


def _masked_blur() -> Iterator[tuple[str, float, Callable]]:
    """Voxels a volume, whatever the number of volumes, in a brain-shaped mask."""
    from fastfuncstuff.processing.blur import _diffuse_on

    rng = np.random.default_rng(0)
    for shape in (
        (64, 64, 40), (80, 80, 50), (96, 96, 64), (112, 112, 72), (128, 128, 64),
        (128, 128, 90), (144, 144, 100), (160, 160, 106), (200, 200, 120),
    ):  # fmt: skip
        axes = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij")
        mask = sum(x * x for x in axes) < 0.75
        for volumes in (1, 20, 200):
            if mask.size * volumes > 1.2e8:
                continue
            data = np.asfortranarray(rng.standard_normal((*shape, volumes), dtype=np.float32))
            for fwhm in (4.0, 8.0):

                def run(device, data=data, mask=mask, fwhm=fwhm):
                    _diffuse_on(device, data, mask, (fwhm,) * 3, (2.0,) * 3)

                yield f"{shape} x {volumes}, {fwhm:.0f} mm", mask.size, run


OPS: dict[str, Callable[[], Iterator[tuple[str, float, Callable]]]] = {
    "blok_score": lambda: _blok(False),
    "blok_gradient": lambda: _blok(True),
    "masked_blur": _masked_blur,
}


def _typical(run: Callable, device: torch.device) -> float:
    run(device)
    times, start = [], time.perf_counter()
    while len(times) < 3 or (len(times) < 15 and time.perf_counter() - start < 0.4):
        t = time.perf_counter()
        run(device)
        times.append(time.perf_counter() - t)
    return 1e3 * float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ops", nargs="*", default=list(OPS), help=f"of {', '.join(OPS)}")
    for op in parser.parse_args().ops:
        rows = []
        for label, size, run in OPS[op]():
            cpu, mps = _typical(run, CPU), _typical(run, MPS)
            rows.append((size, cpu, mps))
            print(
                f"  {op:14s} {label:38s} {size:10.3g}  CPU {cpu:8.2f}  Metal {mps:8.2f} ms",
                flush=True,
            )
        size, cpu, mps = (np.array(c) for c in zip(*rows, strict=True))
        limits = np.unique(np.concatenate([[0], size]))
        # The mean loss factor, so that a long call does not outvote a hundred short ones.
        loss = np.array(
            [
                np.exp(np.log(np.where(size <= k, cpu, mps) / np.minimum(cpu, mps)).mean())
                for k in limits
            ]
        )
        good = limits[loss <= loss.min() * 1.02]
        above = size[size > good.max()]
        print(
            f"{op}: up to {limits[loss.argmin()]:.3g} on the CPU, {100 * (loss.min() - 1):.0f}% off "
            f"always right (as good from {good.min():.3g} to "
            f"{above.min() if above.size else float('inf'):.3g}); all CPU "
            f"{100 * (loss[-1] - 1):.0f}%, all Metal {100 * (loss[0] - 1):.0f}% off\n"
        )


if __name__ == "__main__":
    main()
