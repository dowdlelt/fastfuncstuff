"""physio: ffs_physio's data-derived cycle phases against the recorded physiology.

No reference tool: the judge is truth, the run's own pulse (and belt) recording in BIDS
``_physio.tsv.gz`` (``ffs_util_physio2bids`` writes them from CMRR logs). The recording
plays no part in the run; ffs_physio sees only the raw magnitude (and phase).

Scored as in docs/physio.md, *Cardiac detection, against recordings*: the cardiac phase
ffs evaluates at every slice's acquisition time (slibase ``card.c1/s1``) against the
RETROICOR phase of the recorded pulse at the same times. Phase-locking value (PLV)
= |mean exp(i(phi_ffs - phi_rec))|. **right** = found and PLV > 0.5, **wrong** = found
and not locked, **unscored** = the recording gave no PLV (too few beats), otherwise not
found. Respiration is scored the same way (no verdict).
"""

from __future__ import annotations

import gzip
import json
import re

import numpy as np
from scipy import signal

from ..report_spec import Metric, ReportSpec
from .base import Check, NotApplicableError, UnitResult, ffs_threads, ffs_version, timed

PLV_RIGHT = 0.5
REC_IBI_CV_MAX = 0.12  # beat-interval CV above which a recording is too irregular to judge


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


_CARDIAC_KEYS = ("cardiac", "pulse", "ppg", "ecg", "ekg", "puls")


def _recording(tsv: dict, meta: dict, t0: float | None = None, every: bool = False) -> dict:
    """kind -> (times from volume 0, samples) for the first cardiac / respiratory column;
    ``every``: kind -> [(name, times, samples), ...] for all of them."""
    fs = float(meta["SamplingFrequency"])
    t0 = float(meta.get("StartTime", 0.0)) if t0 is None else t0
    out: dict = {}
    for name, col in tsv.items():
        low = name.lower()
        kind = (
            "cardiac"
            if any(k in low for k in _CARDIAC_KEYS)
            else "respiratory"
            if "resp" in low or "belt" in low  # ds004499: belt, EKG
            else None
        )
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


def _find_ecg_rpeaks(t: np.ndarray, x: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """R-peak times on cleaned ECG via QRS-band (5-25 Hz) squared energy envelope."""
    fs = (len(t) - 1) / float(t[-1] - t[0])
    if fs < 50.0:
        return np.zeros(0)
    xd = np.nan_to_num(x - np.nanmean(x))
    sos = signal.butter(3, [5.0, min(25.0, 0.45 * fs)], btype="band", fs=fs, output="sos")
    qrs = signal.sosfiltfilt(sos, xd)
    w = max(3, int(round(0.08 * fs)))
    env = np.convolve(qrs * qrs, np.ones(w) / w, mode="same")
    f, P = signal.periodogram(env - env.mean(), fs=fs, nfft=max(4 * len(env), 16384))
    inb = (f >= band[0]) & (f <= band[1])
    if not inb.any():
        return np.zeros(0)
    f0 = float(f[inb][np.argmax(P[inb])])
    pk, _ = signal.find_peaks(
        env, distance=max(1, int(0.6 * fs / f0)), prominence=0.25 * np.percentile(env, 95)
    )
    return t[pk]


def regular_beats(
    cands: list, band: tuple[float, float], lo: float, hi: float, tr: float | None = None
):
    """(beat times, label, cv) from the most regular of the cardiac candidates: the lowest
    inter-beat-interval CV over channels and, for ECG, both polarities and QRS envelope.
    Judged on the recording alone. In-scanner ECG with strong TR-periodic gradient artifact
    (lag-TR autocorrelation > 0.25, e.g. ds006926) has averaged-artifact subtraction applied
    first so the scanner's 1/TR comb cannot impersonate low-CV heartbeats."""
    from ...processing.physio import find_beats

    best = None
    for name, t, x in cands:
        keep = (t >= lo) & (t <= hi)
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
        trials = []
        if is_ecg:
            trials.append((find_beats(tk, xk, band), f"{name}{suffix}"))
            trials.append((find_beats(tk, -xk, band), f"{name} (inverted){suffix}"))
            if fs >= 50.0:
                trials.append((_find_ecg_rpeaks(tk, xk, band), f"{name} (QRS){suffix}"))
        else:
            trials.append((find_beats(tk, xk, band), name))
        for pk, label in trials:
            if pk.size < 4:
                continue
            ibi = np.diff(pk)
            cv = float(ibi.std() / ibi.mean())
            if best is None or cv < best[0]:
                best = (cv, pk, label)
    return (best[1], best[2], best[0]) if best else (np.zeros(0), None, None)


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
    cols = meta.get("Columns") or []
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
            Metric("truth.card_right", "Cardiac rate right", better="higher", kind="rate"),
            Metric("truth.card_wrong", "Cardiac rate confidently wrong", kind="rate"),
            Metric("truth.card_rate_abs_err_per_min", "Cardiac rate |error| (per min)", log=True),
            Metric("truth.card_plv", "Cardiac phase locking with the recording", better="higher"),
            Metric("truth.resp_plv", "Respiratory phase locking with the recording", better="higher"),
        ),
        code=("fastfuncstuff.cli.physio", "fastfuncstuff.benchmark.checks.physio"),
        since="625b28ab",  # the judge: most regular cardiac recording, irregular ones unscored
    )  # fmt: skip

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
        own = {k: v for k, v in first.entities if k not in {"echo", "part"}}
        physio = [
            p
            for p in index.names
            if p.suffix == "physio"
            and p.ext == ".tsv.gz"
            and all(p.ent.get(k) == v for k, v in own.items())
        ]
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
                card_cands += _recording(cols, pm, t0, every=True).get("cardiac", [])
        if "cardiac" not in rec:
            raise NotApplicableError("no cardiac column in the recordings")
        cmd = ["ffs_physio", "-input", *(str(p) for p in mag_ps)]
        if ph_ps:
            cmd += ["-phase", *(str(p) for p in ph_ps)]
        cmd += ["-tpattern", str(tp), "-TR", f"{tr:g}", "-prefix", str(prefix), "-no_qc"]
        t = timed([*cmd, "-device", device], work, log, timeout_s=self.timeout_s)
        res.timings.append(("ffs", device.split(",")[0], t, ffs_threads(device)))

        from ...processing.physio import CARDIAC_BAND, RESP_BAND, beat_phase, find_beats

        summary = json.loads((work / "ffs" / "run.json").read_text())
        cw = summary.get("cardiac_weighted") or summary.get("cardiac") or {}
        found = bool(cw.get("found", False))
        m: dict[str, float | None] = {"card_found": float(found)}
        card_used = None
        for kind, band, short in (("cardiac", CARDIAC_BAND, "card"), ("respiratory", RESP_BAND, "resp")):  # fmt: skip
            if kind not in rec:  # respiration scored from magnitude too: docs call it unreliable
                continue
            phi_ffs = _slibase_phase(f"{prefix}.slibase.1D", short)
            nt = phi_ffs.shape[0]
            times = np.arange(nt)[:, None] * tr + st[None, : phi_ffs.shape[1]]
            t_rec, x_rec = rec[kind]
            keep = (t_rec >= times.min() - 10) & (t_rec <= times.max() + 10)
            if kind == "cardiac":
                peaks, used, cv = regular_beats(
                    card_cands, band, times.min() - 10, times.max() + 10, tr=tr
                )
                m["card_ibi_cv_rec"] = cv
                card_used = used
            else:
                peaks = find_beats(t_rec[keep], x_rec[keep], band)
            if peaks.size < 4:
                m[f"{short}_plv"] = None
                continue
            phi_rec = beat_phase(peaks, times.ravel()).reshape(times.shape)
            m[f"{short}_plv"] = plv(phi_ffs, phi_rec)
            m[f"{short}_rate_rec_per_min"] = float(60.0 / np.median(np.diff(peaks)))
        hr_ffs = cw.get("heart_rate_per_min_median", summary.get("heart_rate_per_min_median"))
        m["card_rate_ffs_per_min"] = hr_ffs
        m["resp_rate_ffs_per_min"] = summary.get("breathing_rate_per_min_median")
        if m.get("card_rate_rec_per_min") and hr_ffs:
            m["card_rate_abs_err_per_min"] = abs(float(hr_ffs) - m["card_rate_rec_per_min"])
        p = m.get("card_plv")
        # A recording whose beats are too irregular for a resting heart is not truth:
        # ds004645's "wrong" runs had beat CV .13-.38 (clean runs .03-.08), and on one the
        # recording's own spectrum agreed with ffs while its beat count read half.
        cv = m.get("card_ibi_cv_rec")
        trusted = p is not None and cv is not None and cv <= REC_IBI_CV_MAX
        m["card_right"] = float(found and trusted and p > PLV_RIGHT)
        m["card_wrong"] = float(found and trusted and p <= PLV_RIGHT)
        m["card_unscored"] = float(not trusted)  # an unreadable recording is not an ffs miss
        res.metrics["truth"] = m

        for f in sorted((work / "ffs").glob("run.*")):
            res.artifacts.append((f, "regenerable" if f.suffix == ".gz" else "keep"))
        res.artifacts += [(tp, "keep"), (log, "keep")]
        res.provenance["ffs"] = {"tool": "ffs_physio", **ffs_version(), "device": device,
                                 "echoes": len(mag_ps),
                                 "phase_given": bool(ph_ps),
                                 "sources": summary.get("sources")}  # fmt: skip
        res.provenance["truth"] = {
            "recordings": sorted(rec),
            "cardiac_column": card_used,
            "start": starts,
            "scoring": "PLV of slibase c1/s1 phase vs beat_phase(find_beats(recording))",
        }
        return res
