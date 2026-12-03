"""Run MELODIC on tiny synthetic data and keep its dimensionality dumps (~1 s per run).

    python scripts/melodic_reverse/syn.py OUT NAME -T 40 -nx 13 -seed 0 -signals 3,2,1.5 [-- melodic args]

Data: white Gaussian noise (T x nx^3 voxels) plus one sinusoid per ``-signals`` amplitude,
each with a random spatial map, offset by 100. MELODIC runs with ``-v --debug`` and is
killed once ``tmpPPCA`` (its last dimensionality dump) is written. Extra arguments after
``--`` go to melodic (e.g. ``--vn`` to switch off variance normalisation, which makes
pcaD reproducible from the data to 4e-10: eigenvalues of the time- and volume-demeaned
data divided by V).

This is the fast loop that found the cut-at-R spectrum: designed spectra, seconds per
probe, instead of hour-long bench units.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np


def run(out: Path, name: str, n_time: int, nx: int, seed: int, signals: list[float],
        extra: list[str]) -> Path:  # fmt: skip
    rng = np.random.default_rng(seed)
    v = nx**3
    x = rng.standard_normal((n_time, v))
    t = np.arange(n_time)
    for i, amp in enumerate(signals):
        x += amp * np.outer(np.sin(2 * np.pi * (i + 1.3) * t / n_time + i), rng.standard_normal(v))
    x += 100
    w = out / name
    w.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(x.T.reshape(nx, nx, nx, n_time).astype(np.float32), np.eye(4)),
        w / "d.nii.gz",
    )
    nib.save(nib.Nifti1Image(np.ones((nx, nx, nx), np.uint8), np.eye(4)), w / "m.nii.gz")
    ica = w / "ica"
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ", "OMP_NUM_THREADS": "1"}
    with open(w / "melodic.out", "w") as log:
        p = subprocess.Popen(
            [
                "melodic",
                "-i",
                str(w / "d.nii.gz"),
                "-o",
                str(ica),
                "-m",
                str(w / "m.nii.gz"),
                "--nobet",
                "--tr=2",
                "-v",
                "--debug",
                *extra,
            ],  # fmt: skip
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        t0, last = time.time(), None
        while p.poll() is None and time.time() - t0 < 120:
            f = ica / "tmpPPCA"
            if f.exists():
                size = f.stat().st_size
                if size and size == last:
                    break
                last = size
            time.sleep(0.5)
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    return ica


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out", type=Path)
    ap.add_argument("name")
    ap.add_argument("-T", type=int, default=40)
    ap.add_argument("-nx", type=int, default=13)
    ap.add_argument("-seed", type=int, default=0)
    ap.add_argument("-signals", default="", help="comma-separated amplitudes (empty: pure noise)")
    a, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]
    sig = [float(s) for s in a.signals.split(",") if s]
    ica = run(a.out, a.name, a.T, a.nx, a.seed, sig, extra)
    print(a.name, "ok" if (ica / "tmpPPCA").exists() else "NO tmpPPCA", ica)


if __name__ == "__main__":
    main()
