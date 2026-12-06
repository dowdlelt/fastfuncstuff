"""Run Python GLMsingle (types B, C, D) on BIDS runs and time each stage.

Runs in GLMsingle's own environment (FFS_GLMSINGLE_PYTHON), so it imports nothing from
fastfuncstuff. GLMsingle prints a banner as each stage starts; stdout is timestamped as it
arrives, which splits one fit into the stages ffs implements as separate tools
(ffs_hrfopt = type B, ffs_denoise = noise regressors + cross-validation + type C,
ffs_ridge = type D) without patching GLMsingle.

Outputs (in --out): NIfTI maps on the first run's grid, ``pcnum.txt``, ``xvaltrend.txt``,
``conditions.json`` and ``timings.json``. GLMsingle's own file outputs stay off: its
pickles fail past 4 GB.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

# Voxels per chunk: 3x GLMsingle's 50000 (fewer passes; a 100x100x72 grid fit in 5.8 GB
# at the default, so 3x stays within every bench host's RAM).
CHUNKLEN = 150_000

# Banner -> the stage that starts there; a stage ends where the next banner starts.
BANNERS = (
    ("FITTING DIAGNOSTIC RUN-WISE FIR MODEL", "fir"),
    ("FITTING TYPE-A MODEL", "type_a"),
    ("FITTING TYPE-B MODEL", "type_b"),
    ("DETERMINING GLMDENOISE REGRESSORS", "noise_regressors"),
    ("CROSS-VALIDATING DIFFERENT NUMBERS OF REGRESSORS", "pc_xval"),
    ("FITTING TYPE-C MODEL", "type_c"),
    ("FITTING TYPE-D MODEL", "type_d"),
    ("All model types done", "end"),
)


class StampedOut:
    """stdout that records when each banner first appears."""

    def __init__(self, inner):
        self.inner = inner
        self.marks: dict[str, float] = {}
        self._buf = ""

    def write(self, s):
        self._buf = (self._buf + s)[-400:]
        for text, name in BANNERS:
            if name not in self.marks and text in self._buf:
                self.marks[name] = time.monotonic()
        return self.inner.write(s)

    def flush(self):
        self.inner.flush()


def read_events(path: Path, cond_col: str) -> list[tuple[float, float, str]]:
    with open(path, newline="") as f:
        out = []
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                onset = float(r["onset"])
            except (KeyError, ValueError):
                continue
            cond = (r.get(cond_col) or "").strip()
            if cond in ("", "n/a"):
                continue
            d = r.get("duration")
            out.append((onset, float(d) if d not in (None, "", "n/a") else 0.0, cond))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--tr", type=float, required=True)
    ap.add_argument("--stimdur", type=float, required=True)
    ap.add_argument("--cond_col", default="trial_type")
    ap.add_argument("--conditions", nargs="*", help="conditions to model (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--no_percent_bold",
        action="store_true",
        help="fit the data as given (GLMsingle converts to percent BOLD by default)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from glmsingle.glmsingle import GLM_single

    t_load = time.monotonic()
    imgs = [nib.load(p) for p in a.runs]
    data = [np.asarray(im.dataobj, dtype=np.float32) for im in imgs]
    evs = [read_events(Path(p), a.cond_col) for p in a.events]
    conds = a.conditions or sorted({c for ev in evs for *_, c in ev})
    col = {c: i for i, c in enumerate(conds)}
    design, dropped = [], 0
    for d, ev in zip(data, evs, strict=True):
        m = np.zeros((d.shape[-1], len(conds)), np.float32)
        for onset, _, c in ev:
            k = int(round(onset / a.tr))
            if c in col and 0 <= k < m.shape[0]:
                m[k, col[c]] = 1
            elif c in col:
                dropped += 1
        design.append(m)
    load_s = time.monotonic() - t_load

    glm = GLM_single(
        {"wantlibrary": 1, "wantglmdenoise": 1, "wantfracridge": 1,
         "wantfileoutputs": [0, 0, 0, 0], "wantmemoryoutputs": [0, 1, 1, 1],
         "chunklen": CHUNKLEN, "wantpercentbold": 0 if a.no_percent_bold else 1}
    )  # fmt: skip
    stamped = StampedOut(sys.stdout)
    sys.stdout = stamped
    t0 = time.monotonic()
    try:
        res = glm.fit(design, data, a.stimdur, a.tr, outputdir=None, figuredir=None)
    finally:
        sys.stdout = stamped.inner
    t1 = time.monotonic()

    marks = stamped.marks
    order = [n for _, n in BANNERS if n in marks]
    stages = {n: marks[nxt] - marks[n] for n, nxt in zip(order, order[1:], strict=False)}
    stages["setup"] = marks[order[0]] - t0 if order else None
    stages["total"] = t1 - t0
    # The three ffs tools' counterparts: ffs_denoise does the noise pool, the PC
    # cross-validation and the final fit; ffs_ridge the fractional ridge.
    timing = {
        "glmsingle_total": t1 - t0,
        "type_b": stages.get("type_b"),
        "denoise": sum(stages.get(k) or 0.0 for k in ("noise_regressors", "pc_xval", "type_c")),
        "type_d": stages.get("type_d"),
        "stages": stages,
        "load_s": load_s,
    }
    (out / "timings.json").write_text(json.dumps(timing, indent=1))
    (out / "conditions.json").write_text(
        json.dumps({"conditions": conds, "dropped_onsets": dropped, "stimdur": a.stimdur})
    )

    aff = imgs[0].affine

    def save(name, arr):
        arr = np.asarray(arr, np.float32)
        nib.Nifti1Image(arr, aff).to_filename(str(out / f"{name}.nii.gz"))

    b, c, d = res["typeb"], res["typec"], res["typed"]
    cd_scale = 1.0
    if a.no_percent_bold:
        # GLMsingle converts type C and D betas to percent of meanvol whatever
        # wantpercentbold says (glmsingle.py, after the type C/D fits); B honours it.
        mv = np.abs(np.asarray(c["meanvol"], np.float32))
        cd_scale = (mv / 100.0)[..., None]
    save("hrf_index_B", b["HRFindex"])
    save("r2_B", b["R2"])
    save("betas_B", b["betasmd"])
    save("noisepool", c["noisepool"])
    save("r2_C", c["R2"])
    save("betas_C", c["betasmd"] * cd_scale)
    save("fracvalue_D", d["FRACvalue"])
    save("r2_D", d["R2"])
    save("betas_D", d["betasmd"] * cd_scale)
    save("meanvol", b.get("meanvol", c["meanvol"]))
    (out / "pcnum.txt").write_text(f"{int(c['pcnum'])}\n")
    np.savetxt(out / "xvaltrend.txt", np.asarray(c["xvaltrend"]).ravel())
    print(json.dumps(timing["stages"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
