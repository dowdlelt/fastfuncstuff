"""Discover candidate clocks directly from short-window multivoxel evidence.

The recording is opened after all proposed clocks (and optional fits) exist.
This runner evaluates discovery; it does not declare a heartbeat found.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.io.afni import load_nifti
from fastfuncstuff.processing import physio as p
from scripts.physio_phase_review.direct_phase import fit_phase, select_voxels
from scripts.physio_phase_review.run_taskforce import metrics
from scripts.physio_phase_review.window_seeds import clock_seeds, window_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=float, default=40)
    parser.add_argument("--step", type=float, default=20)
    parser.add_argument("--fit-harmonics", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    cpu = torch.device("cpu")
    row = next(
        line.split()
        for line in args.list.read_text().splitlines()
        if line.startswith(args.label + " ")
    )
    side = json.loads(Path(row[3]).read_text())
    st, tr = np.asarray(side["SliceTiming"]), float(side["RepetitionTime"])
    mag = np.asanyarray(load_nifti(row[1]).dataobj)
    phase_image = np.asanyarray(load_nifti(row[2]).dataobj) if row[2] != "-" else None
    nt = mag.shape[-1] - p.trailing_noise_volumes(mag.mean(axis=(0, 1, 2)))
    mag = mag[..., :nt]
    phase_image = phase_image[..., :nt] if phase_image is not None else None
    traces = p.excitation_traces(mag, st, tr, phase=phase_image, device=cpu)
    resp_from = "phase" if phase_image is not None else "magnitude"
    del phase_image
    tm, xm = traces.series(resp_from, uniform=True)
    _, rf, _ = p.peak_rate(tm, xm, p.RESP_BAND)
    rp = np.interp(traces.times.ravel(), tm, p.cycle_phase(tm, xm, rf)).reshape(traces.times.shape)
    mean = mag.mean(axis=-1)
    mask = mean > 0.25 * np.percentile(mean[mean > 0], 98)
    series, coordinates = p._cardiac_voxels(mag, st, tr, mask, rp, p.REFINE_HIGHPASS_HZ)
    del mag
    training = [y[xyz[:, 0] % 2 == 0].numpy() for y, xyz in zip(series, coordinates, strict=True)]
    del series, coordinates
    frequencies = np.arange(0.6, 2.0001, 0.01)
    centres, profile, moment = window_profiles(
        training, traces.times, tr, frequencies, window_s=args.window, step_s=args.step
    )
    seeds = clock_seeds(traces.times, centres, frequencies, profile, moment, window_s=args.window)
    fitted = []
    for label, phase, evidence in seeds:
        if args.fit_harmonics:
            selected, _ = select_voxels(training, phase, harmonics=args.fit_harmonics)
            refined, diag = fit_phase(
                selected, traces.times, phase, knot_s=2.0, harmonics=args.fit_harmonics
            )
        else:
            refined, diag = phase, None
        fitted.append((label, phase, refined, evidence, diag))
    # Everything above, including proposal ranking, is independent of the log.
    peaks = np.loadtxt(row[4]) / float(row[6]) + float(row[5])
    results = []
    arrays = dict(
        times=traces.times, centres=centres, frequencies=frequencies, profile=profile, moment=moment
    )
    for index, (label, phase, refined, evidence, diag) in enumerate(fitted):
        record = dict(
            seed=label,
            image_evidence=evidence,
            initial=metrics(phase, traces.times, peaks),
            refined=metrics(refined, traces.times, peaks),
            fit=diag,
        )
        results.append(record)
        arrays[f"seed_{index}"] = phase
        arrays[f"refined_{index}"] = refined
        print(
            args.label,
            label,
            "evidence",
            round(evidence, 2),
            "initial lock",
            round(record["initial"]["lock"], 3),
            "refined lock",
            round(record["refined"]["lock"], 3),
            flush=True,
        )
    record = dict(
        run=args.label,
        tr=tr,
        window_s=args.window,
        step_s=args.step,
        fit_harmonics=args.fit_harmonics,
        seeds=results,
        seconds=time.monotonic() - started,
        selected_by_image_evidence=results[0]["seed"] if results else None,
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)


if __name__ == "__main__":
    main()
