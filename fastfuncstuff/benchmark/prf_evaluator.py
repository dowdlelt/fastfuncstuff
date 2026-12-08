"""An independent float64 evaluator of analyzePRF's CSS model, for scoring pRF fits.

A direct numpy transcription of analyzePRF's model (makegaussian2d / 2*pi*sigma^2,
posrect, .^n, conv2run with the HRF, per-run polynomial projection, calccod). It shares no
code with ffs_pyrf, so scoring both tools' parameters with it is a common yardstick:
whichever parameter set gives the higher R2 here found the better optimum of the SAME
objective. Reproduces analyzePRF's own R2 to 1e-13 with its gains (docs/prf_validation).

Parameters are ``(row, col, sigma, n)`` in analyzePRF's one-based square frame.
"""

from __future__ import annotations

import numpy as np


def legendre_basis(n: int, degree: int) -> np.ndarray:
    """Orthonormal basis of polynomials 0..degree over n samples."""
    t = np.linspace(-1, 1, n)
    q, _ = np.linalg.qr(np.polynomial.legendre.legvander(t, degree))
    return q


def project_runs(
    series: np.ndarray, run_lengths: list[int], degree: int, extra: list | None = None
) -> np.ndarray:
    """Project per-run polynomials (and optional per-run extra regressors) out of
    ``(V, sum(run_lengths))`` series."""
    out = np.empty_like(series)
    start = 0
    for r, n in enumerate(run_lengths):
        s = slice(start, start + n)
        start += n
        basis = legendre_basis(n, degree)
        if extra is not None and extra[r] is not None and extra[r].shape[1]:
            basis, _ = np.linalg.qr(np.concatenate([basis, extra[r]], axis=1))
        block = series[:, s]
        out[:, s] = block - (block @ basis) @ basis.T
    return out


def _conv_same(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """conv2run for one run: causal convolution of each column, truncated to the run."""
    n = x.shape[0]
    return np.apply_along_axis(lambda c: np.convolve(c, h)[:n], 0, x)


def css_predict(
    params4: np.ndarray,
    apertures: list[np.ndarray],
    hrf: np.ndarray | list,
    chunk: int = 2048,
) -> np.ndarray:
    """Unit-gain CSS prediction ``(V, sum of frames)``, one aperture per run (rows x
    cols x frames, all runs the same rows x cols). ``hrf`` is one kernel or one per voxel."""
    rows, cols = apertures[0].shape[:2]
    stims = [a.reshape(rows * cols, a.shape[2]).T.astype(np.float64) for a in apertures]
    rr, cc = np.meshgrid(np.arange(1, rows + 1), np.arange(1, cols + 1), indexing="ij")
    rr, cc = rr.reshape(-1), cc.reshape(-1)
    out = np.empty((params4.shape[0], sum(s.shape[0] for s in stims)))
    one_hrf = isinstance(hrf, np.ndarray) and hrf.ndim == 1
    for s in range(0, params4.shape[0], chunk):
        p = params4[s : s + chunk]
        sig2 = p[:, 2:3] ** 2
        g = np.exp(-((rr[None] - p[:, 0:1]) ** 2 + (cc[None] - p[:, 1:2]) ** 2) / (2 * sig2))
        g /= 2 * np.pi * sig2
        expo = np.maximum(p[:, 3], 1e-3)[None]
        col = 0
        for stim in stims:
            drive = np.clip(stim @ g.T, 0, None) ** expo  # (T, v)
            if one_hrf:
                conv = _conv_same(drive, hrf)
            else:
                conv = np.stack(
                    [_conv_same(drive[:, j : j + 1], hrf[s + j])[:, 0] for j in range(len(p))], 1
                )
            out[s : s + chunk, col : col + stim.shape[0]] = conv.T
            col += stim.shape[0]
    return out


def r2_percent(data_proj: np.ndarray, pred_proj: np.ndarray, gain: np.ndarray | None = None):
    """calccod: ``100 * (1 - SSE/SS)`` with the given gain or the least-squares one."""
    if gain is None:
        # Normalise first: a far-off-screen receptive field with a tiny sigma predicts
        # values around 1e-20, whose squares fall below any fixed floor.
        scale = np.abs(pred_proj).max(1)
        safe = np.where(scale > 0, scale, 1.0)
        unit = pred_proj / safe[:, None]
        unit_gain = np.sum(unit * data_proj, 1) / np.maximum(np.sum(unit**2, 1), 1e-300)
        gain = np.where(scale > 0, unit_gain / safe, 0.0)
    resid = data_proj - gain[:, None] * pred_proj
    centred = data_proj - data_proj.mean(1, keepdims=True)
    return 100 * (1 - np.sum(resid**2, 1) / np.sum(centred**2, 1)), gain


def score_params(
    params4: np.ndarray,
    data: np.ndarray,
    apertures: list[np.ndarray],
    hrf: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Evaluator R2 (percent) of ``params4`` on ``data`` ``(V, sum of frames)``, NaN where
    a parameter is not finite."""
    lengths = [a.shape[2] for a in apertures]
    ok = np.isfinite(params4).all(1)
    out = np.full(params4.shape[0], np.nan)
    if ok.any():
        pred = project_runs(css_predict(params4[ok], apertures, hrf), lengths, degree)
        dproj = project_runs(data[ok].astype(np.float64), lengths, degree)
        out[ok] = r2_percent(dproj, pred)[0]
    return out


def ffs_to_raw(x: np.ndarray, y: np.ndarray, sigma: np.ndarray, n: np.ndarray, resmx: int):
    """ffs_pyrf's center-relative x (right) / y (up) as analyzePRF ``(row, col, sigma, n)``."""
    center = (1 + resmx) / 2
    return np.stack([center - y, x + center, sigma, n], axis=1)


def circ_corr(a_deg: np.ndarray, b_deg: np.ndarray) -> float:
    """Jammalamadaka-SenGupta circular correlation."""
    a, b = np.deg2rad(a_deg), np.deg2rad(b_deg)
    sa = np.sin(a - np.angle(np.mean(np.exp(1j * a))))
    sb = np.sin(b - np.angle(np.mean(np.exp(1j * b))))
    return float(np.sum(sa * sb) / np.sqrt(np.sum(sa**2) * np.sum(sb**2)))


def ang_diff(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    """Signed smallest angular difference ``a - b`` in degrees, in (-180, 180]."""
    return (a_deg - b_deg + 180) % 360 - 180


def matlab_round(x: float) -> int:
    """MATLAB's round: halves away from zero (Python's round(2.5) is 2, MATLAB's is 3)."""
    return int(np.floor(abs(x) + 0.5) * np.sign(x))


def analyzeprf_polydeg(n_frames: int, tr: float) -> int:
    """analyzePRF's default drift degree: round(run minutes / 2)."""
    return matlab_round(n_frames * tr / 60 / 2)
