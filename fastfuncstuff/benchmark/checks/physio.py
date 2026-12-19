"""physio: ffs_physio's data-derived cycle phases against the recorded physiology.

No reference tool: the judge is truth, the run's own pulse (and belt) recording in BIDS
``_physio.tsv.gz`` (``ffs_util_physio2bids`` writes them from CMRR logs). The recording
plays no part in the run; ffs_physio sees only the raw magnitude (and phase).

Scored as in docs/physio.md, *Cardiac detection, against recordings*: the cardiac phase
ffs evaluates at every slice's acquisition time (slibase ``card.c1/s1``) against the
RETROICOR phase of the recorded pulse at the same times. Phase-locking value (PLV)
= |mean exp(i(phi_ffs - phi_rec))|. **right** = found and PLV > 0.5, **wrong** = found
and not locked, **unscored** = the recording is unreadable, otherwise not found.

The recording is read by :func:`read_beats`: every reader (channel, polarity, QRS
envelope, a pass centred on the trace's own fundamental, every-other-beat versions) must
agree with the fundamental of its own trace, window by window; the most regular of those
wins. Messy recordings (irregular, but agreeing and covering the scan) are scored over
their plausible intervals only. Respiration is read the same way from the belt; **resp
right** = locked to it (ffs_physio always reports a breathing phase).
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
from scipy import signal

from ..physio_names import physio_columns, physio_for, physio_kind
from ..report_spec import Metric, ReportSpec
from .base import Check, NotApplicableError, UnitResult, ffs_threads, ffs_version, timed

PLV_RIGHT = 0.5
REC_IBI_CV_MAX = 0.12  # robust interval spread above which a readable recording is "messy"


def recording_start(
    meta: dict, n_samples: int, scan_s: float, tr: float, curated: bool = False
) -> tuple[float, str]:
    """(StartTime, how it was chosen). A StartTime of 0 or none on a recording more than a
    TR longer than the scan is taken as end-aligned: the log started with the scanner, whose
    dummy volumes were discarded (ds000030), and it stopped with the last volume. Uses only
    the recording and the scan, never ffs, so the judge stays independent."""
    t0 = float(meta.get("StartTime") or 0.0)
    if curated:
        return t0, "curated StartTime (override)"
    rec_s = n_samples / float(meta["SamplingFrequency"])
    if t0 == 0.0 and rec_s > scan_s + tr:
        return scan_s - rec_s, "end-aligned (StartTime 0/absent, recording longer than scan)"
    # A recording as long as the scan cannot also start well before or after it: then the
    # declared StartTime contradicts the duration and the log spans the scan. ds004787
    # declares -192 / -19 / -17 s on 600 s logs of 600 s scans; scored from 0 ffs locked
    # at PLV .96-.99 (from the sidecar .09-.26, with a 1/min 'rate error' that was only
    # the wrong stretch of the log).
    if abs(rec_s - scan_s) <= tr and (t0 + rec_s < scan_s - tr or t0 > tr):
        return 0.0, "scan-spanning (StartTime contradicts a scan-length recording)"
    return t0, "sidecar StartTime"


def _recording(tsv: dict, meta: dict, t0: float | None = None, every: bool = False) -> dict:
    """kind -> (times from volume 0, samples) for the first cardiac / respiratory column;
    ``every``: kind -> [(name, times, samples), ...] for all of them."""
    fs = float(meta["SamplingFrequency"])
    t0 = float(meta.get("StartTime", 0.0)) if t0 is None else t0
    out: dict = {}
    for name, col in tsv.items():
        kind = physio_kind(name)
        if kind and every:
            out.setdefault(kind, []).append((name, t0 + np.arange(col.size) / fs, col))
        elif kind and kind not in out:
            out[kind] = (t0 + np.arange(col.size) / fs, col)
    return out


def _tr_autocorr(x: np.ndarray, fs: float, tr: float) -> float:
    """Normalized autocorrelation at lag TR (detects TR-periodic MRI gradient artifact on ECG)."""
    n_tr = int(round(tr * fs))
    if n_tr < 10 or x.size < 3 * n_tr:
        return 0.0
    a = np.nan_to_num(x[:-n_tr] - np.nanmean(x[:-n_tr]))
    b = np.nan_to_num(x[n_tr:] - np.nanmean(x[n_tr:]))
    den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / den) if den > 0 else 0.0


def _aas_subtract(x: np.ndarray, fs: float, tr: float, half_win: int = 10) -> np.ndarray:
    """Averaged-artifact subtraction: subtract running mean of 2*half_win+1 (= 21) TR
    epochs (Allen et al. 2000; docs/physio.md multi-echo validation). 21 epochs averages
    out non-TR-locked ECG (< 5% attenuation) while tracking slow gradient-artifact drift."""
    n_tr = int(round(tr * fs))
    if n_tr < 10 or x.size < 3 * n_tr:
        return x
    n_epochs = x.size // n_tr
    ep = np.nan_to_num(x[: n_epochs * n_tr]).reshape(n_epochs, n_tr).astype(float)
    out = np.nan_to_num(x).astype(float).copy()
    cs = np.vstack([np.zeros((1, n_tr)), np.cumsum(ep, axis=0)])
    idx = np.arange(n_epochs)
    lo = np.maximum(0, idx - half_win)
    hi = np.minimum(n_epochs, idx + half_win + 1)
    tmpl = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    cleaned = (ep - tmpl).ravel()
    out[: cleaned.size] = cleaned
    if out.size > cleaned.size:
        out[cleaned.size :] -= tmpl[-1, : out.size - cleaned.size]
    return out


def _qrs_envelope(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """QRS-band (5-25 Hz) squared energy, smoothed over 80 ms: one bump per R wave."""
    fs = (len(t) - 1) / float(t[-1] - t[0])
    xd = np.nan_to_num(x - np.nanmean(x))
    sos = signal.butter(3, [5.0, min(25.0, 0.45 * fs)], btype="band", fs=fs, output="sos")
    qrs = signal.sosfiltfilt(sos, xd)
    w = max(3, int(round(0.08 * fs)))
    return np.convolve(qrs * qrs, np.ones(w) / w, mode="same")


def _find_ecg_rpeaks(t: np.ndarray, x: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """R-peak times on cleaned ECG via QRS-band (5-25 Hz) squared energy envelope."""
    fs = (len(t) - 1) / float(t[-1] - t[0])
    if fs < 50.0:
        return np.zeros(0)
    env = _qrs_envelope(t, x)
    f, P = signal.periodogram(env - env.mean(), fs=fs, nfft=max(4 * len(env), 16384))
    inb = (f >= band[0]) & (f <= band[1])
    if not inb.any():
        return np.zeros(0)
    f0 = float(f[inb][np.argmax(P[inb])])
    pk, _ = signal.find_peaks(
        env, distance=max(1, int(0.6 * fs / f0)), prominence=0.25 * np.percentile(env, 95)
    )
    return t[pk]


def _beat_trials(cands: list, band: tuple[float, float], lo: float, hi: float, tr: float | None):
    """Every way of reading beats from the cardiac columns: (label, t, x, peaks), with the
    trace each was read from. In-scanner ECG with a TR-periodic gradient artifact (lag-TR
    autocorrelation > 0.25, e.g. ds006926) is cleaned by averaged-artifact subtraction
    first, so the scanner's 1/TR comb cannot impersonate heartbeats."""
    from ...processing.physio import find_beats

    for name, t, x in cands:
        keep = (t >= lo) & (t <= hi) & np.isfinite(x)
        if int(keep.sum()) < 20:
            continue
        tk, xk = t[keep], x[keep]
        is_ecg = any(k in name.lower() for k in ("ecg", "ekg"))
        fs = (len(tk) - 1) / float(tk[-1] - tk[0])
        suffix = ""
        if is_ecg and tr is not None and _tr_autocorr(xk, fs, tr) > 0.25:
            xk = _aas_subtract(xk, fs, tr)
            suffix = " [AAS]"
        # Downsample >200 Hz logs after AAS: cardiac band is <= 2 Hz (QRS <= 25 Hz)
        step = max(1, int(round(fs / 200.0)))
        if step > 1:
            # filter before dropping samples: plain slicing folds the residual gradient
            # artifact above 100 Hz into the QRS band (1210 Hz lands on 10 Hz at 200 Hz)
            xk = signal.resample_poly(xk, 1, step)
            tk = tk[::step][: xk.size]
            xk = xk[: tk.size]
            fs = (len(tk) - 1) / float(tk[-1] - tk[0])
        if is_ecg:
            yield f"{name}{suffix}", tk, xk, find_beats(tk, xk, band)
            yield f"{name} (inverted){suffix}", tk, -xk, find_beats(tk, -xk, band)
            if fs >= 50.0:
                yield f"{name} (QRS){suffix}", tk, xk, _find_ecg_rpeaks(tk, xk, band)
        else:
            yield name, tk, xk, find_beats(tk, xk, band)


def regular_beats(
    cands: list, band: tuple[float, float], lo: float, hi: float, tr: float | None = None
):
    """(beat times, label, cv) from the most regular of the cardiac candidates: the lowest
    inter-beat-interval CV over channels and, for ECG, both polarities and QRS envelope."""
    best = None
    for label, _, _, pk in _beat_trials(cands, band, lo, hi, tr):
        if pk.size < 4:
            continue
        ibi = np.diff(pk)
        cv = float(ibi.std() / ibi.mean())
        if best is None or cv < best[0]:
            best = (cv, pk, label)
    return (best[1], best[2], best[0]) if best else (np.zeros(0), None, None)


# An interval is a plausible beat (or breath) when it is within this fraction of its own
# neighbours' median: a beat-level check that lets the rate drift (2899: 60 -> 100/min).
BEAT_TOL = {"cardiac": 0.3, "respiratory": 0.5}
RATE_AGREE = 0.08  # a beat train and the trace's own spectrum agree within 8% of the rate
MIN_COVERAGE = 0.5  # plausible intervals must span half the scan for a recording to score


def fundamental_rate(t: np.ndarray, x: np.ndarray, band: tuple[float, float], n_harm: int) -> float:
    """The trace's fundamental (per min) by harmonic sum: the f in ``band`` maximising the
    summed log power at f, 2f, ... A pulse or ECG has power at every harmonic of its rate,
    so a second harmonic that out-powers the fundamental (ECG, dicrotic pulse) cannot win:
    f/2 below it has no power. Judged on the recording alone."""
    fs = (len(t) - 1) / float(t[-1] - t[0])
    hi = min(0.45 * fs, band[1] * n_harm * 1.2)
    xd = np.nan_to_num(x - np.nanmean(x))
    sos = signal.butter(3, [0.5 * band[0], hi], btype="band", fs=fs, output="sos")
    xb = signal.sosfiltfilt(sos, xd)
    f, P = signal.welch(
        xb, fs=fs, nperseg=min(xb.size, int(fs * 30)), nfft=max(xb.size, int(fs * 120))
    )
    logp = np.log(P + 1e-30 * P.max())
    # searched a little past the band so a maximum AT its edge (a belt's slow baseline
    # wander rising into 6/min) is not taken for a peak
    grid = np.linspace(0.8 * band[0], 1.2 * band[1], 1000)
    own = np.interp(grid, f, P)
    score = sum(np.interp(k * grid, f, logp) for k in range(1, n_harm + 1))
    inband = (grid >= band[0]) & (grid <= band[1])
    # The fundamental must itself be a spectral peak above the band's typical power: a
    # smooth pulse has little power at 2f and 3f, so without this the harmonic sum can
    # settle on f/2 (3003: 41/min for a clean 82/min pulse), whose own power is noise.
    peak = np.zeros(grid.size, bool)
    peak[1:-1] = (own[1:-1] > own[:-2]) & (own[1:-1] >= own[2:])
    peak &= inband & (own > np.median(own[inband]))
    if not peak.any():
        return float("nan")
    return 60.0 * float(grid[peak][int(np.argmax(score[peak]))])


def windowed_agreement(
    pk: np.ndarray, t: np.ndarray, x: np.ndarray, band, n_harm: int, win: float = 90.0
):
    """(median relative rate error, fundamentals) of a beat train against the trace's own
    fundamental in windows of ``win`` seconds, so a heart rate that changes during the scan
    (2899: 60 -> 100/min) is judged against the spectrum of the same stretch."""
    edges = np.arange(t[0], t[-1], win)
    if edges.size < 2 or t[-1] - edges[-1] < 0.5 * win:
        edges = (
            np.r_[edges[:-1] if edges.size > 1 else edges, t[-1]]
            if edges.size > 1
            else np.r_[t[0], t[-1]]
        )
    else:
        edges = np.r_[edges, t[-1]]
    errs, f0s = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = (t >= a) & (t < b)
        q = pk[(pk >= a) & (pk < b)]
        if m.sum() < 20 or q.size < 6:
            continue
        f0 = fundamental_rate(t[m], x[m], band, n_harm)
        r = 60.0 / np.median(np.diff(q))
        if np.isfinite(f0):
            errs.append(abs(r - f0) / f0)
            f0s.append(f0)
    return (float(np.median(errs)) if errs else float("inf")), f0s


def train_quality(pk: np.ndarray, lo: float, hi: float, tol: float) -> dict:
    """Regularity of a beat train against its own neighbourhood. ``rcv``: robust spread of
    each interval over its neighbours' median (rate changes do not count, a missed or
    doubled beat does); ``coverage``: share of [lo, hi] spanned by plausible intervals;
    ``good``: per-interval mask; ``rate``: median rate (per min)."""
    if pk.size < 6:
        return {
            "rcv": np.inf,
            "coverage": 0.0,
            "good": np.zeros(max(pk.size - 1, 0), bool),
            "rate": np.nan,
        }
    ibi = np.diff(pk)
    k = min(15, ibi.size)
    pad = np.pad(ibi, k // 2, mode="edge")
    local = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)[: ibi.size]
    rel = ibi / local
    good = np.abs(rel - 1) < tol
    rcv = float(np.median(np.abs(rel - np.median(rel))) * 1.4826)
    return {"rcv": rcv, "coverage": float(ibi[good].sum() / max(hi - lo, 1e-9)), "good": good,
            "rate": float(60.0 / np.median(ibi))}  # fmt: skip


def read_beats(
    cands: list, kind: str, band: tuple[float, float], lo: float, hi: float, tr: float | None = None
) -> dict:
    """The recording's beats (or breaths), the reader that gave them, and a verdict.

    Every reader (channel, polarity, QRS envelope, a pass re-centred on the trace's own
    fundamental) and its every-other-beat version are candidates. A candidate counts only
    when its rate agrees with the fundamental of the trace it was read from; among those
    the most regular wins. So a train that counts R and T waves (3082: 104/min, regular)
    loses to the R peaks (51/min) because the ECG's harmonic sum puts the rate at 51.
    verdict: ``clean`` (rcv <= REC_IBI_CV_MAX), ``messy`` (agrees and covers the scan, but
    irregular: scored where intervals are plausible), ``unreadable`` (nothing agrees with
    its own spectrum, or too little of the scan is covered: not scored)."""
    from ...processing.physio import find_beats

    tol = BEAT_TOL[kind]
    n_harm = 3 if kind == "cardiac" else 2
    trials = list(_beat_trials(cands, band, lo, hi, tr)) if kind == "cardiac" else [
        (name, t[(t >= lo) & (t <= hi) & np.isfinite(x)], x[(t >= lo) & (t <= hi) & np.isfinite(x)], None)
        for name, t, x in cands
    ]  # fmt: skip
    pool = []
    for label, t, x, pk in trials:
        if t.size < 20:
            continue
        # The referee spectrum: for ECG the QRS energy envelope, whose fundamental is the
        # heart rate; the raw ECG spectrum is ruled by baseline wander, breathing and the
        # gradient-subtraction notches at k/TR, so its fundamental settled on half the
        # rate (390: 37/min for a crisp 71/min R train).
        # A spiky "cardiac" column (ds004645) is an ECG by shape, so every cardiac trace
        # sampled fast enough is refereed by both spectra; a train may agree with either.
        fs_t = (len(t) - 1) / float(t[-1] - t[0])
        refs = [x] + ([_qrs_envelope(t, x)] if kind == "cardiac" and fs_t >= 50.0 else [])
        f0s = [fundamental_rate(t, r_, band, n_harm) for r_ in refs]
        is_ecg = any(k in label.lower() for k in ("ecg", "ekg"))
        f0 = f0s[-1] if is_ecg and np.isfinite(f0s[-1]) else f0s[0]
        reads = [] if pk is None else [(label, pk)]
        for f_ in sorted({round(v, 1) for v in f0s if np.isfinite(v)}):
            reads.append((f"{label} @{f_:.0f}/min", find_beats(t, x, band, f0=f_ / 60.0)))
        for lab, p in list(reads):
            if p.size >= 12:
                q0, q1 = train_quality(p[0::2], lo, hi, tol), train_quality(p[1::2], lo, hi, tol)
                reads.append(
                    (f"{lab} (every other)", p[0::2] if q0["rcv"] <= q1["rcv"] else p[1::2])
                )
        for lab, p in reads:
            q = train_quality(p, lo, hi, tol)
            err = (
                min(windowed_agreement(p, t, r_, band, n_harm)[0] for r_ in refs)
                if p.size >= 6
                else float("inf")
            )
            pool.append({"label": lab, "peaks": p, "spec_rate": f0, "rate_err": err,
                         "agree": bool(err <= RATE_AGREE), **q})  # fmt: skip
    if not pool:
        return {"peaks": np.zeros(0), "label": None, "verdict": "unreadable", "reason": "no trace"}
    # A train whose typical interval misses its neighbours by the plausibility tolerance
    # is not a reading of a rhythm, however its median rate happens to fall.
    ok = [c for c in pool if c["agree"] and c["coverage"] >= MIN_COVERAGE and c["rcv"] < tol]
    # R peaks are the ECG's own fiducial; a reader band-passed around the rate is smoother
    # (it filters out real beat-to-beat variation) and can sit a fraction off the rate,
    # enough to slip cycles over a run (3082: 51.5 vs the R train's 50.7/min).
    qrs = [c for c in ok if "(QRS)" in c["label"] and "every other" not in c["label"]]
    best = min(qrs or ok or pool, key=lambda c: c["rcv"])
    if not ok:
        why = ("no reader agrees with its own spectrum" if not any(c["agree"] for c in pool)
               else "agreeing readers too irregular or too little of the scan covered")  # fmt: skip
        verdict = "unreadable"
    else:
        why, verdict = "", "clean" if best["rcv"] <= REC_IBI_CV_MAX else "messy"
    return {**best, "verdict": verdict, "reason": why}


def plausible_times(peaks: np.ndarray, good: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Mask of ``times`` that fall inside a plausible interval of the beat train."""
    if peaks.size < 2:
        return np.zeros(times.shape, bool)
    k = np.searchsorted(peaks, times, side="right") - 1
    inside = (k >= 0) & (k < good.size)
    out = np.zeros(times.shape, bool)
    out[inside] = good[k[inside]]
    return out


def _is_numeric_token(tok: str) -> bool:
    if tok.lower() in ("n/a", "nan", "inf", "-inf", "+inf"):
        return True
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _numeric_col_indices(
    path, n_cols: int, max_rows: int | None = 200
) -> tuple[list[int], str | None]:
    """(numeric column indices, delimiter) for columns whose tokens are numeric or BIDS 'n/a'."""
    ok = [True] * n_cols
    seen = 0
    delim: str | None = None
    with gzip.open(path, "rt") as f:
        for ln in f:
            stripped = ln.rstrip("\r\n")
            if not stripped.strip():
                continue
            if delim is None and "\t" in stripped:
                delim = "\t"
            parts = stripped.split("\t") if delim == "\t" else stripped.split()
            for i in range(min(n_cols, len(parts))):
                if ok[i] and not _is_numeric_token(parts[i].strip()):
                    ok[i] = False
            seen += 1
            if max_rows is not None and seen >= max_rows:
                break
    return [i for i, keep in enumerate(ok) if keep], delim


def _replace_na(ln: str) -> str:
    if "n/a" in ln:
        ln = ln.replace("n/a", "nan")
    if "N/A" in ln:
        ln = ln.replace("N/A", "nan")
    if "N/a" in ln:
        ln = ln.replace("N/a", "nan")
    return ln


def _read_physio(path, meta: dict) -> dict[str, np.ndarray]:
    cols = physio_columns(meta)
    if not cols:
        return {}
    # Some BIDS physio TSVs mix text columns ("Inhalation"/"Exhalation", ds006947) with
    # numeric traces. Detect numeric columns first so np.loadtxt stays fast on 10 kHz logs
    # while skipping text columns cleanly.
    use, delim = _numeric_col_indices(path, len(cols), max_rows=200)
    if not use:
        return {}
    try:
        with gzip.open(path, "rt") as f:
            data = np.loadtxt(
                (_replace_na(ln) for ln in f),
                delimiter=delim,
                ndmin=2,
                dtype=float,
                usecols=use,
            )
    except ValueError:
        # A text column may start with "n/a" for the first 200 rows; scan the whole file.
        use, delim = _numeric_col_indices(path, len(cols), max_rows=None)
        if not use:
            return {}
        with gzip.open(path, "rt") as f:
            data = np.loadtxt(
                (_replace_na(ln) for ln in f),
                delimiter=delim,
                ndmin=2,
                dtype=float,
                usecols=use,
            )
    return {str(cols[i]): data[:, k] for k, i in enumerate(use) if k < data.shape[1]}


def _slibase_phase(path, kind: str) -> np.ndarray:
    """(nt, nslices) phase of the first-order ``kind`` (card|resp) RETROICOR pair."""
    labels: list[str] = []
    for ln in open(path):
        if ln.startswith("# ColumnLabels"):
            labels = [s.strip() for s in ln.split('"')[1].split(";")]
            break
    X = np.loadtxt(path, comments="#", ndmin=2)
    c = [i for i, lab in enumerate(labels) if lab.endswith(f".{kind}.c1")]
    s = [i for i, lab in enumerate(labels) if lab.endswith(f".{kind}.s1")]
    return np.arctan2(X[:, s], X[:, c])


def plv(phi_a: np.ndarray, phi_b: np.ndarray) -> float:
    return float(np.abs(np.mean(np.exp(1j * (phi_a - phi_b)))))


LAG_SEARCH_S = (-1.0, 1.0, 0.005)


def lag_curve(peaks: np.ndarray, phi: np.ndarray, times: np.ndarray, ok: np.ndarray):
    """Phase locking of ``phi`` with the recorded beats shifted by each delay in
    ``LAG_SEARCH_S``: ``(lags_s, plv, residual phase)``.

    The recording and the brain see the pulse at different times (an ECG's R peak leads
    the brain; a fingertip trails it), and a fixed *time* delay is a fixed *phase* delay
    only at a constant heart rate. Beyond the delay, ffs's cycle carries a constant phase
    of its own (where it puts zero is a convention), which locking ignores. Only the
    rate's beat-to-beat variation tells the two apart, so the curve is as sharp as the
    run's heart rate is variable: flat on a steady heart, the delay then undetermined."""
    from ...processing.physio import beat_phase

    t = times[ok]
    target = np.exp(1j * phi[ok])
    lo, hi, step = LAG_SEARCH_S
    lags = np.arange(lo, hi + step / 2, step)
    c = np.array([np.mean(target * np.exp(-1j * beat_phase(peaks + lag, t))) for lag in lags])
    return lags, np.abs(c), np.angle(c)


def best_lag(peaks, phi, times, ok) -> tuple[float, float, float]:
    """``(delay s, locking there, locking gained over no shift)`` from :func:`lag_curve`."""
    lags, v, _ = lag_curve(peaks, phi, times, ok)
    i = int(np.argmax(v))
    return float(lags[i]), float(v[i]), float(v[i] - v[int(np.argmin(np.abs(lags)))])


# Within one beat either way: a periodic waveform also correlates one period away, and
# the delays seen so far (TASKFORCE fingertip ~200 ms, ds004645 ~70 ms) sit well inside.
WAVE_DELAY_S = (-0.5, 0.5, 0.005)


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or not (np.std(x) > 0 and np.std(y) > 0):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _halves(t: np.ndarray, ok: np.ndarray, rt: np.ndarray, pad: float):
    """First and second half of the scored samples, a second apart, inside the recording."""
    valid = ok & (t - pad >= rt[0]) & (t + pad <= rt[-1])
    if not valid.any():
        return valid, valid
    mid = 0.5 * (t[valid].min() + t[valid].max())
    return valid & (t < mid - 1), valid & (t > mid + 1)


def _heldout_r(basis: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray):
    """Least squares on ``train``, correlation of the prediction on ``test``."""
    b = np.column_stack([np.ones(len(basis)), basis])
    coef = np.linalg.lstsq(b[train], y[train], rcond=None)[0]
    return _corr(b[test] @ coef, y[test])


def _harmonics(phi: np.ndarray, k: int, weight: np.ndarray | float = 1.0) -> np.ndarray:
    return np.column_stack([weight * f(m * phi) for m in range(1, k + 1) for f in (np.cos, np.sin)])


def pulse_shape_scores(t, wave, phi, rt, pulse, ok) -> dict | None:
    """How much of the recorded pulse *shape* the brain's own waveform carries.

    ``wave`` (ffs_physio ``card_wave``: harmonics of the image phase fitted to the image)
    gets a polarity and a delay fitted on the first half, and is scored on the second.
    Two yardsticks are fitted to the *recording* at the same phase and delay, the same
    way: ``floor`` is the best sinusoid (timing alone), ``ceiling`` the best 3-harmonic
    shape. ``share`` = where the brain lands between them; 1 = the image gave as good a
    shape as the recording itself could. ``gain`` = brain minus floor, in r: the shape
    credit on any recording. ``share`` only where the recording has a shape to recover
    (ceiling 0.05 or more over the floor); near-sinusoidal recordings make it a ratio of
    noise. The ceiling is the *fingertip's* shape, which the brain's pulsatility need not
    share: low credit means "unlike the finger", not a proven wrong shape. Evaluation only;
    the delay is never fed back."""
    lo, hi, step = WAVE_DELAY_S
    delays = np.arange(lo, hi + step / 2, step)
    train, test = _halves(t, ok & np.isfinite(wave), rt, max(abs(lo), hi))
    if train.sum() < 30 or test.sum() < 30:
        return None
    rs = np.array([_corr(wave[train], np.interp(t[train] + d, rt, pulse)) or 0.0 for d in delays])
    if not np.any(rs):
        return None
    i = int(np.argmax(np.abs(rs)))
    d, sign = float(delays[i]), (1.0 if rs[i] >= 0 else -1.0)
    y = np.interp(t + d, rt, pulse)
    r = _corr(wave[test], y[test])
    floor = _heldout_r(_harmonics(phi, 1), y, train, test)
    ceiling = _heldout_r(_harmonics(phi, 3), y, train, test)
    r = None if r is None else sign * r
    gain = share = None
    if None not in (r, floor, ceiling):
        gain = r - floor
        if ceiling - floor >= 0.05:
            share = gain / (ceiling - floor)
    return {
        "r": r,
        "r_native": _corr(wave[test], np.interp(t[test], rt, pulse)),
        "floor": floor,
        "ceiling": ceiling,
        "gain": gain,
        "share": share,
        "delay_ms": 1000 * d,
        "delay_at_edge": bool(i in (0, len(delays) - 1)),
        "polarity": sign,
    }


def belt_envelope(
    rt: np.ndarray, belt: np.ndarray, rate_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """The belt's breath depth, the same smoothed Hilbert magnitude ffs_physio uses."""
    from ...processing.physio import _breath_envelope

    # belts come at up to 1 kHz; a 25 Hz grid keeps the one-breath lowpass well conditioned
    u = np.arange(rt[0], rt[-1], 0.04)
    return u, _breath_envelope(u, np.interp(u, rt, belt), np.array([rate_hz]))


def breath_wave_scores(t, phi, amp, rt, belt, ok, rate_hz: float) -> dict | None:
    """Does the image's breath depth add to its breath phase, judged by the belt?

    ``flat`` and ``depth`` both fit cos/sin of the image phase to the belt on the first
    half and score the second; ``depth`` weights them by the image's own breath envelope
    (what ``-resp_amplitude source`` regresses). Same freedom, so the gap is the depth.
    ``depth_r``: the image envelope against the belt's, nothing fitted."""
    train, test = _halves(t, ok & np.isfinite(amp), rt, 0.0)
    if train.sum() < 30 or test.sum() < 30:
        return None
    y = np.interp(t, rt, belt)
    u, env = belt_envelope(rt, belt, rate_hz)
    scored = train | test
    return {
        "flat": _heldout_r(_harmonics(phi, 1), y, train, test),
        "depth": _heldout_r(_harmonics(phi, 1, amp), y, train, test),
        "depth_r": _corr(amp[scored], np.interp(t[scored], u, env)),
    }


def _echo_num(rel: str) -> int:
    m = re.search(r"(?:^|_)echo-(\d+)(?:_|\.)", rel)
    return int(m.group(1)) if m else 1


def _is_phase(rel: str) -> bool:
    return "part-phase" in rel or rel.endswith(("_phase.nii.gz", "_phase.nii"))


class PhysioCheck(Check):
    name = "physio"
    description = "Physio from the data: ffs_physio cycle phases vs the recorded pulse/belt"
    needs = [["epi_2d", "slice_timing", "physio_cardiac"]]
    sampling = "breadth"
    reference = "recorded physiology"
    report = ReportSpec(
        summary="Cardiac and respiratory rates found in the data by ffs_physio, against the "
        "recorded physiology (no reference tool: the recording is the truth). In-scanner ECG "
        "with TR-periodic gradient artifact is cleaned by averaged-artifact subtraction; "
        "ds006947 ECG uses a curated -5.5 s StartTime offset (all runs lag BOLD HRV by ~5.5 s).",
        tools={},
        timing={"ffs": "ffs_physio"},
        metrics=(
            Metric("truth.card_right", "Cardiac rate right", better="higher", kind="rate", headline=True),
            Metric("truth.card_wrong", "Cardiac rate confidently wrong", kind="rate"),
            Metric("truth.card_rate_abs_err_per_min", "Cardiac rate |error| (per min)", log=True),
            Metric("truth.card_plv", "Cardiac phase locking with the recording", better="higher"),
            Metric("truth.card_plv_lagged", "Cardiac phase locking, recording shifted by its best delay", better="higher"),
            Metric("truth.card_lag_ms", "Delay from the recording's beat to the image-derived one (ms)",
                   note="R peaks lead the brain's pulse; a fingertip pulse trails it"),
            Metric("truth.resp_plv", "Respiratory phase locking with the recording", better="higher"),
            Metric("truth.card_shape_r", "Pulse waveform from the brain vs the pulse recording (held-out r)", better="higher",
                   note="delay and polarity fitted on the first half, scored on the second; pulse-ox only"),
            Metric("truth.card_shape_gain", "Pulse shape credit: brain waveform minus a sinusoid at our timing (r)", better="higher"),
            Metric("truth.card_shape_share", "Pulse shape recovered: 0 = a sinusoid at our timing, 1 = the best 3-harmonic shape", better="higher"),
            Metric("truth.card_shape_delay_ms", "Delay from the brain's pulse to the recorded one (ms)"),
            Metric("truth.resp_wave_r_depth", "Belt from the brain, phase x breath depth (held-out r)", better="higher"),
            Metric("truth.resp_wave_r_flat", "Belt from the brain, phase alone (held-out r)", better="higher"),
            Metric("truth.resp_depth_r", "Breath depth from the brain vs the belt envelope (r)", better="higher"),
            Metric("truth.resp_right", "Respiration locked to the belt", better="higher", kind="rate"),
            Metric("truth.card_unscored", "Cardiac recording unreadable", kind="rate"),
            Metric("truth.resp_unscored", "Belt recording unreadable", kind="rate"),
        ),
        code=("fastfuncstuff.cli.physio", "fastfuncstuff.benchmark.checks.physio"),
        since="0a5cfa16",  # the judge: read_beats (spectrum-agreeing readers, verdicts)
    )  # fmt: skip

    @staticmethod
    def _score_waveforms(path: Path, chosen: dict, m: dict, saved: dict) -> None:
        """Shape scores from ffs_physio -waveforms against the trace each reader chose."""
        if not path.exists():
            return
        wf = np.genfromtxt(path, names=True, delimiter="\t")
        names = wf.dtype.names or ()
        t = wf["time_s"]
        saved["wave_t"] = t
        card = chosen.get("cardiac")
        if card and card[1] is not None and "card_wave" in names:
            r, (_, rt, x) = card
            if not any(k in (r["label"] or "").lower() for k in ("ecg", "ekg")):
                ok = plausible_times(r["peaks"], r["good"], t)
                sc = pulse_shape_scores(t, wf["card_wave"], wf["card_phase_rad"], rt, x, ok)
                if sc:
                    for k in (
                        "r",
                        "r_native",
                        "floor",
                        "ceiling",
                        "gain",
                        "share",
                        "delay_ms",
                        "polarity",
                    ):
                        m[f"card_shape_{k}"] = sc[k]
                    m["card_shape_delay_at_edge"] = float(sc["delay_at_edge"])
                    saved["card_wave"] = wf["card_wave"]
        resp = chosen.get("respiratory")
        if resp and resp[1] is not None and "resp_amplitude" in names:
            r, (_, rt, x) = resp
            # Between the first and last breath, holds included: a held breath has no phase
            # to lock, but it is the belt shape depth is for (plausible_times drops it).
            pk = r["peaks"]
            ok = (t >= pk[0]) & (t <= pk[-1]) if len(pk) > 1 else np.zeros(t.size, bool)
            rate = float(r.get("rate") or np.nan)
            sc = np.isfinite(rate) and breath_wave_scores(
                t, wf["resp_phase_rad"], wf["resp_amplitude"], rt, x, ok, rate / 60
            )
            if sc:
                m["resp_wave_r_flat"], m["resp_wave_r_depth"] = sc["flat"], sc["depth"]
                m["resp_depth_r"] = sc["depth_r"]
                saved["resp_wave"], saved["resp_amplitude"] = wf["resp_wave"], wf["resp_amplitude"]

    def unit_inputs(self, files, index):
        mags = sorted(
            (f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"),
            key=lambda f: int(f.ent.get("echo", "1")),
        )
        first = mags[0]
        phase_by_echo = {
            int(f.ent.get("echo", "1")): f
            for f in files
            if f.ent.get("part") == "phase" or f.suffix == "phase"
        }
        # ffs_physio takes either 0 phase files or one per magnitude echo
        phases = [
            phase_by_echo[int(m.ent.get("echo", "1"))]
            for m in mags
            if int(m.ent.get("echo", "1")) in phase_by_echo
        ]
        if len(phases) != len(mags):
            phases = []
        physio = physio_for(
            first,
            [p for p in index.names if p.suffix == "physio" and p.ext == ".tsv.gz"],
            [
                b
                for b in index.names
                if b.suffix in ("bold", "phase") and b.ext in (".nii", ".nii.gz")
            ],
        )
        rels: list[str] = []
        for m in mags:
            rels.append(m.rel)
            rels += [j.rel for j in index.matching(m, ".json")]
        rels += [p.rel for p in phases]
        for p in physio:
            rels.append(p.rel)
            rels += [m.rel for m in index.matching(p, ".json")]
        return list(dict.fromkeys(rels))

    def plan(self, manifest, index, n):
        # an acquisition offers physio when some runs have it (ds002785: 188 of ~200), so
        # a sampled run can still lack a recording
        return [
            (k, i) for k, i in super().plan(manifest, index, n)
            if any(r.endswith("_physio.tsv.gz") for r in i)
        ]  # fmt: skip

    def run(self, key, inputs, work, device):
        imgs = [r for r in inputs if r.endswith((".nii", ".nii.gz")) and "_physio" not in r]
        mags = sorted((r for r in imgs if not _is_phase(r)), key=_echo_num)
        phases = sorted((r for r in imgs if _is_phase(r)), key=_echo_num)
        if len(phases) != len(mags):
            phases = []
        meta = self.read_meta(inputs)
        st, tr = meta.get("SliceTiming"), meta.get("RepetitionTime")
        if not st or not tr:
            raise ValueError("SliceTiming and RepetitionTime are needed")
        st = np.asarray(st, dtype=float)
        tr = float(tr)

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        tp = work / "tpattern.txt"
        tp.write_text("\n".join(f"{t:.6f}" for t in st) + "\n")
        prefix = work / "ffs" / "run"
        res = UnitResult()
        # trailing noise volumes come off the end, so volume v keeps its time v*TR
        extra_in = tuple(inputs[r] for r in (*mags[1:], *phases))
        mag0_p, extra_p = self.trim_noise(inputs[mags[0]], work, log, res, also=extra_in)
        mag_ps = [mag0_p, *extra_p[: len(mags) - 1]]
        ph_ps = list(extra_p[len(mags) - 1 :])
        # the recording spans every volume the scanner kept, trailing noise volumes included
        scan_s = res.provenance["noise_volumes"]["n_volumes"] * tr
        rec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        card_cands: list = []
        resp_cands: list = []
        starts = {}
        for r, p in inputs.items():
            if r.endswith("_physio.tsv.gz"):
                own = r.removesuffix(".tsv.gz") + ".json"
                side = [j for j in inputs if j.endswith("_physio.json")]
                pm = json.loads(inputs[own if own in inputs else side[0]].read_text())
                ov = self.file_overrides(r)
                pm.update(ov)
                cols = _read_physio(p, pm)
                n = max((c.size for c in cols.values()), default=0)
                t0, how = recording_start(pm, n, scan_s, tr, curated="StartTime" in ov)
                starts[r] = {"start_s": t0, "rule": how}
                for kind, v in _recording(cols, pm, t0).items():
                    rec.setdefault(kind, v)
                every = _recording(cols, pm, t0, every=True)
                card_cands += every.get("cardiac", [])
                resp_cands += every.get("respiratory", [])
        if "cardiac" not in rec:
            raise NotApplicableError("no cardiac column in the recordings")
        cmd = ["ffs_physio", "-input", *(str(p) for p in mag_ps)]
        if ph_ps:
            cmd += ["-phase", *(str(p) for p in ph_ps)]
        cmd += ["-tpattern", str(tp), "-TR", f"{tr:g}", "-prefix", str(prefix), "-no_qc"]
        # measurement only: -waveforms writes a file, the regressors are unchanged
        cmd += ["-waveforms"]
        t = timed([*cmd, "-device", device], work, log, timeout_s=self.timeout_s)
        res.timings.append(("ffs", device.split(",")[0], t, ffs_threads(device)))

        from ...processing.physio import CARDIAC_BAND, RESP_BAND, beat_phase

        summary = json.loads((work / "ffs" / "run.json").read_text())
        cw = summary.get("cardiac_weighted") or summary.get("cardiac") or {}
        found = bool(cw.get("found", False))
        m: dict[str, float | None] = {"card_found": float(found)}
        readers: dict[str, dict] = {}
        saved: dict[str, np.ndarray] = {}  # what a figure needs: truth.npz
        chosen: dict[str, tuple] = {}  # kind -> (reader, (name, t, x) it read)
        for kind, band, short in (("cardiac", CARDIAC_BAND, "card"), ("respiratory", RESP_BAND, "resp")):  # fmt: skip
            cands = card_cands if kind == "cardiac" else resp_cands
            if not cands:
                continue
            phi_ffs = _slibase_phase(f"{prefix}.slibase.1D", short)
            nt = phi_ffs.shape[0]
            times = np.arange(nt)[:, None] * tr + st[None, : phi_ffs.shape[1]]
            r = read_beats(cands, kind, band, times.min() - 10, times.max() + 10, tr=tr)
            readers[kind] = {"reader": r["label"], "verdict": r["verdict"], "reason": r.get("reason", ""),
                             "spectrum_rate_per_min": r.get("spec_rate")}  # fmt: skip
            m[f"{short}_ibi_cv_rec"] = r.get("rcv")
            m[f"{short}_messy"] = float(r["verdict"] == "messy")
            m[f"{short}_unscored"] = float(r["verdict"] == "unreadable")
            saved[f"{short}_peaks"] = np.asarray(r["peaks"], float)
            saved[f"{short}_phi_ffs"] = phi_ffs
            if r["verdict"] == "unreadable":
                m[f"{short}_plv"] = None
                continue
            # scored only where the recording's intervals are plausible beats (breaths)
            chosen[kind] = (r, next((c for c in cands if r["label"].startswith(c[0])), None))
            phi_rec = beat_phase(r["peaks"], times.ravel()).reshape(times.shape)
            ok = plausible_times(r["peaks"], r["good"], times.ravel()).reshape(times.shape)
            saved[f"{short}_phi_rec"], saved[f"{short}_ok"] = phi_rec, ok
            m[f"{short}_plv"] = plv(phi_ffs[ok], phi_rec[ok])
            m[f"{short}_rate_rec_per_min"] = r["rate"]
            if short == "card":
                lag, p_lag, gain = best_lag(r["peaks"], phi_ffs, times, ok)
                m["card_lag_ms"], m["card_plv_lagged"] = lag * 1000, p_lag
                m["card_lag_gain"] = gain  # how well the rate's variation pins the delay
                m["card_rec_is_ecg"] = float(
                    any(k in (r["label"] or "").lower() for k in ("ecg", "ekg"))
                )
                saved["card_lag_s"] = np.asarray(lag)
        self._score_waveforms(Path(f"{prefix}.waveforms.tsv"), chosen, m, saved)
        hr_ffs = cw.get("heart_rate_per_min_median", summary.get("heart_rate_per_min_median"))
        m["card_rate_ffs_per_min"] = hr_ffs
        m["resp_rate_ffs_per_min"] = summary.get("breathing_rate_per_min_median")
        if m.get("card_rate_rec_per_min") and hr_ffs:
            m["card_rate_abs_err_per_min"] = abs(float(hr_ffs) - m["card_rate_rec_per_min"])
        # An unreadable recording is not an ffs miss (read_beats: no reader agrees with
        # the trace's own spectrum, or plausible beats cover too little of the scan).
        p = m.get("card_plv")
        m["card_right"] = float(found and p is not None and p > PLV_RIGHT)
        m["card_wrong"] = float(found and p is not None and p <= PLV_RIGHT)
        m.setdefault("card_unscored", 1.0)
        # Respiration is always reported by ffs_physio: right = locked to the belt.
        if (rp := m.get("resp_plv")) is not None:
            m["resp_right"] = float(rp > PLV_RIGHT)
        res.metrics["truth"] = m
        if saved:
            np.savez_compressed(work / "truth.npz", times=times, **saved)
            res.artifacts.append((work / "truth.npz", "keep"))

        for f in sorted((work / "ffs").glob("run.*")):
            res.artifacts.append((f, "regenerable" if f.suffix == ".gz" else "keep"))
        res.artifacts += [(tp, "keep"), (log, "keep")]
        res.provenance["ffs"] = {"tool": "ffs_physio", **ffs_version(), "device": device,
                                 "echoes": len(mag_ps),
                                 "phase_given": bool(ph_ps),
                                 "sources": summary.get("sources")}  # fmt: skip
        res.provenance["truth"] = {
            "recordings": sorted(rec),
            "cardiac_column": (readers.get("cardiac") or {}).get("reader"),
            "readers": readers,
            "start": starts,
            "scoring": "PLV of slibase c1/s1 phase vs beat_phase(read_beats(recording)), "
            "over the recording's plausible intervals",
        }
        return res
