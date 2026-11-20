"""Research discovery seeds from split-time multivoxel spectral evidence.

The non-conjugated product of independently fitted complex coefficients retains
the slice-time phase rotation, unlike ordinary split-half coherence. Scores are
proposal evidence, not p-values: coloured/spatial noise is not a calibrated null.
"""

import numpy as np
import torch
from tqdm import tqdm

from fastfuncstuff.processing import physio as p


def _atoms(n, tr, frequencies, offset):
    t = (np.arange(n) + offset) * tr
    q = p._orthonormal_basis(
        p.construct_polynomial_matrix(n, 1, device=torch.device("cpu"), dtype=torch.float64)
    ).numpy()
    angle = 2 * np.pi * t[:, None] * frequencies[None]
    x = np.stack((np.cos(angle), np.sin(angle)), axis=-1).reshape(n, -1)
    x -= q @ (q.T @ x)
    xx = x.reshape(n, len(frequencies), 2)
    gram = np.einsum("nfi,nfj->fij", xx, xx)
    a, b, d = gram[:, 0, 0], gram[:, 0, 1], gram[:, 1, 1]
    det, trace = a * d - b * b, a + d
    valid = (trace > np.finfo(float).eps * n) & (det > np.finfo(float).eps * trace**2)
    inverse = np.zeros_like(gram)
    inverse[:, 0, 0] = d
    inverse[:, 0, 1] = inverse[:, 1, 0] = -b
    inverse[:, 1, 1] = a
    inverse[valid] /= det[valid, None, None]
    inverse[~valid] = 0
    return x, inverse, inverse.trace(axis1=1, axis2=2)


def window_profiles(series, times, tr, frequencies, window_s=40.0, step_s=20.0, top=0.01):
    """Pool split-time coefficient products after their physical slice rotations."""
    nt, groups = times.shape
    width = min(nt, max(12, int(round(window_s / tr))))
    half = width // 2
    starts = np.arange(0, nt - width + 1, max(1, int(round(step_s / tr))))
    if starts[-1] != nt - width:
        starts = np.append(starts, nt - width)
    centres = (starts + (width - 1) / 2) * tr + times[0, 0]
    ys = [np.asarray(y, dtype=np.float64) for y in series]
    variance = [np.maximum(np.var(y, axis=1), 1e-20) for y in ys]
    offsets = times[0] - times[0, 0]
    profiles = np.zeros((len(starts), 2, len(frequencies)))
    moments = np.zeros(profiles.shape, dtype=np.complex128)
    for order in (1, 2):
        fs = order * frequencies
        xa, ia, va = _atoms(half, tr, fs, -(width - 1) / 2)
        xb, ib, vb = _atoms(width - half, tr, fs, half - (width - 1) / 2)
        rotation = np.exp(-4j * np.pi * fs[None] * offsets[:, None])
        for index, start in enumerate(
            tqdm(starts, desc=f"window evidence h{order}", leave=True, disable=len(starts) < 4)
        ):
            numerator = np.zeros(len(fs), dtype=np.complex128)
            denominator = np.zeros(len(fs))
            for g in range(groups):
                y = ys[g]
                if len(y) == 0:
                    continue
                pa = (y[:, start : start + half] @ xa).reshape(len(y), len(fs), 2)
                pb = (y[:, start + half : start + width] @ xb).reshape(len(y), len(fs), 2)
                ba = np.einsum("vfi,fij->vfj", pa, ia)
                bb = np.einsum("vfi,fij->vfj", pb, ib)
                za = (ba[..., 0] - 1j * ba[..., 1]) / np.sqrt(
                    np.maximum(variance[g][:, None] * va, 1e-30)
                )
                zb = (bb[..., 0] - 1j * bb[..., 1]) / np.sqrt(
                    np.maximum(variance[g][:, None] * vb, 1e-30)
                )
                power = np.abs(za) ** 2
                count = min(len(y), max(10, int(np.ceil(top * len(y)))))
                keep = np.argpartition(power, len(y) - count, axis=0)[-count:]
                first = np.take_along_axis(za, keep, axis=0)
                second = np.take_along_axis(zb, keep, axis=0)
                numerator += np.sum(first * second, axis=0) * rotation[g]
                denominator += np.sum(np.abs(first) ** 2, axis=0)
            profiles[index, order - 1] = np.abs(numerator) ** 2 / np.maximum(denominator, 1e-30)
            moments[index, order - 1] = numerator
        print("window evidence harmonic", order, "ready", flush=True)
    return centres, profiles, moments


def clock_seeds(times, centres, frequencies, profiles, moments, window_s=40.0, count=12):
    """Propose diverse smooth frequency paths and recover their phase modulo pi."""
    evidence = profiles.sum(axis=1)
    transition = ((frequencies[:, None] - frequencies[None]) * window_s) ** 2
    paths = []
    for penalty in (0.0, 1.0, 4.0):
        remaining = evidence.copy()
        for number in range(4):
            back = np.zeros(remaining.shape, dtype=int)
            score = remaining[0].copy()
            for row in range(1, len(centres)):
                proposals = score[:, None] - penalty * transition
                back[row] = np.argmax(proposals, axis=0)
                score = remaining[row] + proposals[back[row], np.arange(len(frequencies))]
            path = np.zeros(len(centres), dtype=int)
            path[-1] = np.argmax(score)
            for row in range(len(centres) - 1, 0, -1):
                path[row - 1] = back[row, path[row]]
            rates = frequencies[path]
            remaining[np.abs(frequencies[None] - rates[:, None]) <= 1 / window_s] = -1e12
            if any(
                np.mean(np.abs(rates - previous["rates"])) < 0.5 / window_s for previous in paths
            ):
                continue
            average = float(np.mean(evidence[np.arange(len(centres)), path]))
            paths.append(
                dict(label=f"window:p{penalty:g}:{number}", rates=rates, index=path, score=average)
            )
    paths.sort(key=lambda path: -path["score"])
    seeds = []
    for path in paths[:count]:
        rates = np.interp(times.ravel(), centres, path["rates"])
        integrated = np.zeros_like(rates)
        integrated[1:] = (
            2 * np.pi * np.cumsum(np.diff(times.ravel()) * (rates[:-1] + rates[1:]) / 2)
        )
        carrier = np.interp(centres, times.ravel(), integrated)
        measured = moments[np.arange(len(centres)), 0, path["index"]]
        correction = 0.5 * np.unwrap(np.angle(measured * np.exp(-2j * carrier)))
        phase = integrated + np.interp(times.ravel(), centres, correction)
        seeds.append((path["label"], phase.reshape(times.shape), path["score"]))
    return seeds
