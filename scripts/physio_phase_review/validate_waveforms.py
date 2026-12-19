"""Offline evaluation only. Never feed fitted offsets back into ffs_physio."""

import argparse
import json
from pathlib import Path

import numpy as np

from fastfuncstuff.benchmark.checks import physio as judge
from fastfuncstuff.processing import physio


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
            if kind == "respiratory" and np.isfinite(reader["rate"]):
                span = (t >= peaks[0]) & (t <= peaks[-1])  # holds included, as the bench
                result["belt"] = judge.breath_wave_scores(
                    t, wave[phase], wave["resp_amplitude"], rt, x, span, reader["rate"] / 60
                )
            elif kind == "cardiac" and not any(k in name.lower() for k in ("ecg", "ekg")):
                result["pulse"] = judge.pulse_shape_scores(
                    t, wave["card_wave"], wave[phase], rt, x, ok
                )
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
