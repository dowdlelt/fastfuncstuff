"""Numba kernel for the pRF float64 polish on the CPU.

Imported lazily, and only on the CPU float64 path (``design/prf.py:_separable_drives``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from numba import prange
from torch import Tensor

from .numba_kernels import njit, numba_threads

if TYPE_CHECKING:
    from fastfuncstuff.design.prf import _ApertureRun

# Lets LLVM vectorise the dot products and fuse multiply-adds. The matrix product this
# replaces chose its own order of summation too.
_SUM = {"reassoc", "contract"}
_ROWS = 4  # aperture rows per pass, sharing each load of the column profile


def aperture_strips(run: _ApertureRun) -> tuple[np.ndarray, ...]:
    """A run's lit pixels as strips of four rows, each cut to the columns it lights.

    ``(pixels, offset, first column, first row, frame)``; strip ``s`` is
    ``pixels[offset[s]:offset[s + 1]]`` as ``(4, width)``. Pixels are kept in float32 when
    that loses nothing, which halves what every voxel has to read.
    """
    key = ("strips",)
    plan = run.line_plans.get(key)
    if plan is not None:
        return plan
    table = run.frames.detach().cpu().to(torch.float64).numpy()
    frames = table.reshape(run.n_frames, run.rows, -1)
    pixels, first, top, frame_of = [], [], [], []
    for f, frame in enumerate(frames):
        lit = np.flatnonzero((frame != 0).any(axis=1))
        while lit.size:
            r = lit[0]
            rows = frame[r : r + _ROWS]
            columns = np.flatnonzero((rows != 0).any(axis=0))
            a, b = columns[0], columns[-1] + 1
            strip = np.zeros((_ROWS, b - a))
            strip[: len(rows)] = rows[:, a:b]
            pixels.append(strip.ravel())
            first.append(a)
            top.append(r)
            frame_of.append(f)
            lit = lit[lit >= r + _ROWS]
    offset = np.cumsum([0, *(p.size for p in pixels)])
    flat = np.concatenate(pixels) if pixels else np.empty(0)
    single = flat.astype(np.float32)
    plan = (
        single if np.array_equal(single, flat) else flat,
        offset,
        *(np.array(x, dtype=np.int64) for x in (first, top, frame_of)),
    )
    run.line_plans[key] = plan
    return plan


@njit(parallel=True, cache=True, fastmath=_SUM)
def _strip_drives(pixels, offset, first, top, frame_of, profiles, weights, pair_w, pair_p, out):
    # profiles (k, V, C); weights (m, V, rows); out (pairs, V, n_frames), zeroed
    k, n_voxels, _ = profiles.shape
    m, _, n_rows = weights.shape
    n_pairs = pair_w.shape[0]
    for v in prange(n_voxels):  # ty: ignore[not-iterable]
        profile = profiles[:, v, :].copy()
        weight = np.zeros((m, n_rows + 4))
        weight[:, :n_rows] = weights[:, v, :]
        segment = np.empty((k, 4))
        for s in range(frame_of.shape[0]):
            r = top[s]
            lit = False
            for i in range(m):
                for h in range(4):
                    lit = lit or weight[i, r + h] != 0.0
            if not lit:
                continue  # the Gaussian has underflowed this far out
            width = (offset[s + 1] - offset[s]) // 4
            o = offset[s]
            x0 = pixels[o : o + width]
            x1 = pixels[o + width : o + 2 * width]
            x2 = pixels[o + 2 * width : o + 3 * width]
            x3 = pixels[o + 3 * width : o + 4 * width]
            for j in range(k):
                p = profile[j, first[s] : first[s] + width]
                s0, s1, s2, s3 = 0.0, 0.0, 0.0, 0.0
                for c in range(width):
                    s0 += x0[c] * p[c]
                    s1 += x1[c] * p[c]
                    s2 += x2[c] * p[c]
                    s3 += x3[c] * p[c]
                segment[j, 0], segment[j, 1], segment[j, 2], segment[j, 3] = s0, s1, s2, s3
            for q in range(n_pairs):
                i, j = pair_w[q], pair_p[q]
                # One row at a time, column sum first: near the smallest double the order
                # decides which terms become 0, and at a small exponent 0 and 1e-320 are
                # far apart (0 against 0.48 at n = 0.001). Weighting the rows first moved
                # 0.4% of ds004496's voxels by more than 0.01 R2 points, up to 0.6.
                total = weight[i, r] * segment[j, 0]
                total += weight[i, r + 1] * segment[j, 1]
                total += weight[i, r + 2] * segment[j, 2]
                total += weight[i, r + 3] * segment[j, 3]
                out[q, v, frame_of[s]] += total


def strip_drives_cpu(
    run: _ApertureRun, column_profiles: Tensor, row_weights: list[tuple[Tensor, int]]
) -> list[Tensor]:
    """``(n_frames, voxels)`` drives per ``(row_weight, profile)`` pair, float64 CPU.

    A matrix product per group of rows did the same sums, but wrote every (row, voxel) term
    to memory and spent as long again adding them up. Here a voxel's stay in cache."""
    distinct: dict[int, int] = {}
    for w, _ in row_weights:
        distinct.setdefault(id(w), len(distinct))
    unique = {id(w): w for w, _ in row_weights}
    profiles = column_profiles.detach().contiguous().numpy()
    weights = np.stack([unique[key].detach().contiguous().numpy() for key in distinct])
    pair_w = np.array([distinct[id(w)] for w, _ in row_weights], dtype=np.int64)
    pair_p = np.array([j for _, j in row_weights], dtype=np.int64)
    out = np.zeros((len(row_weights), profiles.shape[1], run.n_frames))
    with numba_threads():
        _strip_drives(*aperture_strips(run), profiles, weights, pair_w, pair_p, out)
    return [torch.from_numpy(np.ascontiguousarray(o.T)) for o in out]
