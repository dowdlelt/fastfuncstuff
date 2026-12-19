"""Offline evaluation only. Never feed fitted offsets back into ffs_physio."""

import argparse
import json
from pathlib import Path

import numpy as np

from fastfuncstuff.benchmark.checks import physio as judge
from fastfuncstuff.processing import physio


def _corr(x, y):
    if len(x) < 3 or not (np.std(x) > 0 and np.std(y) > 0):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def pulse_comparison(t, wave, rt, pulse, ok):
    """Train a polarity and offset on early samples, score on later ones only.

    Positive delay compares brain(t) to finger(t + delay). This is an empirical
    waveform alignment, not an estimate of arterial transit time.
    """
    delays = np.arange(101) * 0.005
    mid = (t[0] + t[-1]) / 2
    valid = ok & np.isfinite(wave) & (t >= rt[0]) & (t + delays[-1] <= rt[-1])
    train = valid & (t < mid - 1)
    test = valid & (t > mid + 1)
    if train.sum() < 30 or test.sum() < 30:
        return None

    def score(mask, delay):
        return _corr(wave[mask], np.interp(t[mask] + delay, rt, pulse))

    candidates = [(score(train, d), d) for d in delays]
    candidates = [(r, d) for r, d in candidates if r is not None]
    if not candidates:
        return None
    r, delay = max(candidates, key=lambda item: abs(item[0]))
    sign = 1 if r >= 0 else -1
    shifted = score(test, delay)
    return {
        "finger_delay_ms": round(1000 * delay),
        "boundary": bool(delay in (delays[0], delays[-1])),
        "polarity": sign,
        "test_r_native": score(test, 0),
        "test_r_aligned": None if shifted is None else sign * shifted,
        "test_samples": int(test.sum()),
    }


def evaluate(wave, summary, channels):
    t = wave["time_s"]
    report = {"cardiac_status": summary["measurements"]["cardiac_status"]}
    for kind, prefix, band in (
        ("cardiac", "card", physio.CARDIAC_BAND),
        ("respiratory", "resp", physio.RESP_BAND),
    ):
        for name, rt, x in channels.get(kind, []):
            result = {}
            report[name] = result
            reader = judge.read_beats(
                [(name, rt, x)], kind, band, t.min() - 10, t.max() + 10, tr=summary["tr"]
            )
            result["reference"] = reader["verdict"]
            if reader["verdict"] == "unreadable":
                result.update(verdict="unscored", reason=reader.get("reason", ""))
                continue
            phase = prefix + "_phase_rad"
            if phase not in wave.dtype.names:
                result["verdict"] = report["cardiac_status"]
                continue
            peaks = reader["peaks"]
            ok = judge.plausible_times(peaks, reader["good"], t)
            if not ok.any():
                result["verdict"] = "unscored"
                continue
            plv = judge.plv(wave[phase][ok], physio.beat_phase(peaks, t[ok]))
            result.update(plv=plv, verdict="hit" if plv > judge.PLV_RIGHT else "miss")
            if kind == "respiratory":
                belt = np.interp(t[ok], rt, x)
                result["native_r"] = _corr(wave["resp_wave"][ok], belt)
                result["quadrature_r"] = _corr(wave["resp_quadrature"][ok], belt)
            elif not any(label in name.lower() for label in ("ecg", "ekg")):
                result["pulse"] = pulse_comparison(t, wave["card_wave"], rt, x, ok)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="ffs_physio output prefix with -waveforms")
    parser.add_argument("recording", type=Path, help="Matching BIDS *_physio.tsv.gz")
    parser.add_argument("--metadata", type=Path, help="Optional inherited BIDS sidecar")
    args = parser.parse_args()
    summary = json.loads(Path(args.prefix + ".json").read_text())
    wave = np.genfromtxt(args.prefix + ".waveforms.tsv", names=True, delimiter="\t")
    side = args.metadata or Path(str(args.recording).removesuffix(".tsv.gz") + ".json")
    meta = json.loads(side.read_text())
    cols = judge._read_physio(args.recording, meta)
    if not cols:
        parser.error("No numeric recording channels found")
    tr = summary["tr"]
    start, rule = judge.recording_start(
        meta, max(map(len, cols.values())), summary["n_volumes"] * tr, tr
    )
    channels = judge._recording(cols, meta, start, every=True)
    if not channels:
        parser.error("No cardiac or respiratory channels recognized")
    report = evaluate(wave, summary, channels)
    report.update(start_s=start, start_rule=rule)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
