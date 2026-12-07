"""glmsingle: ffs_hrfopt, ffs_denoise and ffs_ridge against Python GLMsingle (types B, C, D).

A unit is one session: every run of one task (up to MAX_RUNS), motion corrected with
ffs_moco to one base volume so the runs line up, then fitted by GLMsingle in one call and
by ffs_single in one call (ffs_hrfopt -> ffs_denoise -> ffs_ridge in one process). Both
report the same three stage times (GLMsingle's from its stage banners,
assets/run_glmsingle_python.py; ffs_single's from its timings file).

Both sides get the same design: per-run events TSVs written here with onsets snapped to
the TR grid and every trial given the session's stimulus duration (GLMsingle takes one
stimdur), the same drift order (GLMsingle's), and unscaled data (GLMsingle's percent
BOLD off, no -do_scale): ffs scales each run by its own mean, which explodes at voxels
that leave the field of view in one run (smoke 12-06).

Judged on brain voxels inside the field of view in every run (each run's mean at least
FOV_FRAC of the voxel's largest run mean). GLMsingle's Python HRF index counts from 0,
ffs's from 1.

GLMsingle runs in its own environment: FFS_GLMSINGLE_PYTHON, else the conda env
``py312_glmsingle`` beside the one running the bench.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .. import census
from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    _stable_rank,
    cpu_threads,
    ffs_threads,
    ffs_version,
    first_steady_volume,
    timed,
    volume_means,
)
from .reml import event_columns, is_baseline

MIN_RUNS = 2
MAX_RUNS = 10
LOCK_TOL_FRAC = 0.1  # an onset within 10% of a TR of the grid counts as locked
LOCK_SHARE = 0.9  # ... and this share of onsets must be
GRID_FACTORS = (1, 2, 3, 4)  # TR/k grids tried for onsets between volumes
DUR_SHARE = 0.9  # one duration must cover this share of trials (GLMsingle: one stimdur)
FOV_FRAC = 0.7
DRIVER = Path(__file__).resolve().parents[1] / "assets" / "run_glmsingle_python.py"
ENV_NAME = "py312_glmsingle"


def glmsingle_python() -> str:
    env = os.environ.get("FFS_GLMSINGLE_PYTHON", "").strip()
    if env:
        return env
    prefix = Path(sys.prefix)
    envs = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
    py = envs / ENV_NAME / "bin" / "python"
    if not py.is_file():
        raise RuntimeError(f"no GLMsingle python: set FFS_GLMSINGLE_PYTHON or create {py}")
    return str(py)


@lru_cache(maxsize=1)
def glmsingle_version() -> str:
    py = glmsingle_python()
    out = subprocess.run(
        [py, "-c", "import importlib.metadata as m; print(m.version('glmsingle'))"],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    # The driver's own hash too: a driver fix must not be served stale stored fits.
    drv = hashlib.sha256(DRIVER.read_bytes()).hexdigest()[:12]
    return f"glmsingle {out.stdout.strip() or '?'} driver {drv}"


def glmsingle_polydeg(nt: int, tr: float) -> int:
    """GLMsingle's default drift order: run minutes / 2, rounded half up."""
    return int(np.floor(nt * tr / 60.0 / 2.0 + 0.5))


@dataclass(frozen=True)
class GsDesign:
    runs: list[list[tuple[float, str]]]  # per run: (onset on the TR grid, condition)
    stimdur: float
    conditions: list[str]
    n_trials: int
    lock_share: float


def _read_trials(events: list[Path], curated: dict | None) -> list[list[tuple[float, float, str]]]:
    """Per run: (onset, duration, condition) of every non-baseline event."""
    trials: list[list[tuple[float, float, str]]] = []
    for p in events:
        with open(p, newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)
            on_c, du_c, co_c = event_columns(list(reader.fieldnames or []), curated)
        if on_c is None:
            raise NotApplicableError(f"no onset column in {p.name}")
        ev = []
        for r in rows:
            try:
                o = float(r[on_c])
                d = r.get(du_c) if du_c else None
                d = 0.0 if d in (None, "", "n/a") else float(d)
            except (KeyError, ValueError):
                continue
            c = ((r.get(co_c) if co_c else None) or "event").strip() or "event"
            if c == "n/a" or is_baseline(c):
                continue
            ev.append((o, d if d == d else 0.0, c))
        trials.append(ev)
    return trials


def _lock_share(onsets: np.ndarray, grid: float) -> float:
    return float(np.mean(np.abs(onsets - np.round(onsets / grid) * grid) <= LOCK_TOL_FRAC * grid))


def grid_factor(events: list[Path], tr: float, curated: dict | None = None) -> int:
    """The smallest k (GRID_FACTORS) whose grid TR/k the onsets lock to; 1 = the TR itself.
    k > 1 means the runs are resampled to TR/k first, as GLMsingle's users do for designs
    whose onsets fall between volumes (ds004496 coco: half a TR)."""
    on = np.array([o for ev in _read_trials(events, curated) for o, _, _ in ev])
    if on.size == 0:
        raise NotApplicableError("no events")
    for k in GRID_FACTORS:
        if _lock_share(on, tr / k) >= LOCK_SHARE:
            return k
    raise NotApplicableError(
        f"onsets lock to no grid down to TR/{GRID_FACTORS[-1]} "
        f"({_lock_share(on, tr):.0%} within {LOCK_TOL_FRAC:.0%} of the TR)"
    )


def select_design(
    events: list[Path], tr: float, nts: list[int], curated: dict | None = None
) -> GsDesign:
    """The shared GLMsingle design on a grid of ``tr`` (the TR, or TR/k after
    resampling), or NotApplicableError when the session is not one."""
    trials = _read_trials(events, curated)
    allev = [e for ev in trials for e in ev]
    if not allev:
        raise NotApplicableError("no events")
    on = np.array([o for o, _, _ in allev])
    off = np.abs(on - np.round(on / tr) * tr)
    lock = float(np.mean(off <= LOCK_TOL_FRAC * tr))
    if lock < LOCK_SHARE:
        raise NotApplicableError(f"onsets not TR-locked ({lock:.0%} within {LOCK_TOL_FRAC:.0%} TR)")
    durs = Counter(round(d, 2) for _, d, _ in allev)
    stimdur, n_mode = durs.most_common(1)[0]
    if n_mode < DUR_SHARE * len(allev):
        raise NotApplicableError(f"durations vary ({n_mode}/{len(allev)} at {stimdur:g} s)")
    if stimdur <= 0:
        stimdur = tr  # impulse events: GLMsingle needs a positive duration
    runs = []
    for ev, nt in zip(trials, nts, strict=True):
        runs.append(
            sorted((round(o / tr) * tr, c) for o, _, c in ev if 0 <= round(o / tr) < nt - 1)
        )
    for i, ev in enumerate(runs, 1):
        if not ev:  # GLMsingle rejects an all-zero design ("must consist of 0s and 1s")
            raise NotApplicableError(f"run {i} has no trials")
        if len({o for o, _ in ev}) < len(ev):  # GLMsingle allows one onset per TR
            raise NotApplicableError(f"two trials on one TR in run {i} (design faster than the TR)")
    in_runs = Counter(c for ev in runs for c in {c for _, c in ev})
    if not any(n >= 2 for n in in_runs.values()):
        raise NotApplicableError("no condition repeats across runs (GLMdenoise/ridge need one)")
    return GsDesign(
        runs=runs,
        stimdur=float(stimdur),
        conditions=sorted(in_runs),
        n_trials=sum(len(r) for r in runs),
        lock_share=lock,
    )


def write_events(design: GsDesign, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, ev in enumerate(design.runs, 1):
        p = out / f"run-{i:02d}_events.tsv"
        p.write_text(
            "onset\tduration\ttrial_type\n"
            + "".join(f"{o:.4f}\t{design.stimdur:g}\t{c}\n" for o, c in ev)
        )
        paths.append(p)
    return paths


def _run_no(n: census.BidsName) -> int:
    try:
        return int(n.ent.get("run", "0"))
    except ValueError:
        return 0


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else None


def score(ref: Path, ffs: Path, runs: list[Path], mask: Path) -> dict[str, float | None]:
    """ffs against GLMsingle on brain voxels inside the field of view in every run."""
    import nibabel as nib

    def load(p: Path) -> np.ndarray:
        return np.asanyarray(nib.Nifti1Image.from_filename(str(p)).dataobj).astype(np.float32)

    brain = load(mask) > 0
    means = np.stack([load(r)[brain].mean(-1) for r in runs], -1)
    keep = means.min(-1) >= FOV_FRAC * means.max(-1)
    fov = np.zeros_like(brain)
    fov[brain] = keep
    m: dict[str, float | None] = {"n_fov_voxels": float(fov.sum()),
                                  "fov_share": float(fov.sum() / max(brain.sum(), 1))}  # fmt: skip

    gi = load(ref / "hrf_index_B.nii.gz")[fov]
    fi = load(Path(f"{ffs}_hrfopt_hrf_index.nii.gz"))
    fi = (fi[..., 0] if fi.ndim == 4 else fi)[fov] - 1
    d = np.abs(gi - fi)
    m["hrf_same"] = float(np.mean(d == 0))
    m["hrf_within1"] = float(np.mean(d <= 1))
    m["r2_b_r"] = _pearson(
        load(ref / "r2_B.nii.gz")[fov], load(Path(f"{ffs}_hrfopt_insample_r2.nii.gz"))[fov]
    )

    pc_ref = int((ref / "pcnum.txt").read_text().split()[0])
    meta = json.loads(Path(f"{ffs}_denoise_denoise_metadata.json").read_text())
    pc_ffs = next(
        (meta[k] for k in ("optimal_pcs", "n_pcs", "pcnum", "optimal_n_pcs") if k in meta), None
    )
    m["pcnum_ref"] = float(pc_ref)
    m["pcnum_ffs"] = None if pc_ffs is None else float(pc_ffs)
    m["pcnum_absdiff"] = None if pc_ffs is None else float(abs(pc_ref - int(pc_ffs)))
    gp = load(ref / "noisepool.nii.gz") > 0
    fp = load(Path(f"{ffs}_denoise_noise_pool_mask.nii.gz")) > 0
    m["noisepool_dice"] = float(2 * (gp & fp).sum() / max(gp.sum() + fp.sum(), 1))

    for t, g, f in (
        ("b", "betas_B", "hrfopt_stats_single_trial"),
        ("c", "betas_C", "denoise_single_trial_betas"),
        ("d", "betas_D", "ridge_single_trial_betas"),
    ):
        G = load(ref / f"{g}.nii.gz")[fov]
        F = load(Path(f"{ffs}_{f}.nii.gz"))[fov]
        if G.shape != F.shape:
            m[f"trials_mismatch_{t}"] = float(F.shape[-1] - G.shape[-1])
            continue
        Gz = (G - G.mean(0)) / (G.std(0) + 1e-12)
        Fz = (F - F.mean(0)) / (F.std(0) + 1e-12)
        sp = (Gz * Fz).mean(0)
        m[f"beta_spatial_r_{t}"] = float(np.median(sp))
        m[f"beta_spatial_r_p5_{t}"] = float(np.percentile(sp, 5))
        Gc = G - G.mean(1, keepdims=True)
        Fc = F - F.mean(1, keepdims=True)
        den = np.sqrt((Gc**2).sum(1) * (Fc**2).sum(1))
        ok = den > 0
        m[f"beta_series_r_{t}"] = float(np.median((Gc * Fc).sum(1)[ok] / den[ok]))
        ff = (F * F).sum(1)
        ok = ff > 0
        m[f"beta_scale_{t}"] = float(np.median((G * F).sum(1)[ok] / ff[ok]))
        del G, F, Gz, Fz, Gc, Fc
    gf = load(ref / "fracvalue_D.nii.gz")[fov]
    fv = load(Path(f"{ffs}_ridge_optimal_frac.nii.gz"))[fov]
    m["frac_r"] = _pearson(gf, fv)
    m["frac_same"] = float(np.mean(np.abs(gf - fv) <= 0.026))  # one 0.05 grid step / 2
    return m


class GlmsingleCheck(Check):
    name = "glmsingle"
    description = "Single-trial GLM: ffs_hrfopt / ffs_denoise / ffs_ridge vs Python GLMsingle"
    needs = [["events", "epi_2d"], ["events", "epi_3d"]]
    sampling = "session"
    reference = "GLMsingle (Python)"
    timeout_s = 8 * 3600.0  # GLMsingle on CPU: 58 min for 5 runs x 150 volumes (12-06)
    ffs_only_ok = True
    report = ReportSpec(
        summary="Single-trial betas on a whole session (runs motion corrected to one base): "
        "ffs_hrfopt, ffs_denoise and ffs_ridge against GLMsingle's types B, C and D, same "
        "design, drift order and unscaled data; judged inside the field of view of every run.",
        tools={"ref": "GLMsingle (Python)", "ffs": "ffs_single (hrfopt, denoise, ridge)"},
        timing={"ref_hrf": "GLMsingle type B", "ffs_hrfopt": "ffs_hrfopt",
                "ref_denoise": "GLMsingle GLMdenoise + type C", "ffs_denoise": "ffs_denoise",
                "ref_ridge": "GLMsingle type D", "ffs_ridge": "ffs_ridge",
                "ref": "GLMsingle (all)", "ffs": "ffs_single (all)"},
        references=("ref", "ref_hrf", "ref_denoise", "ref_ridge"),
        metrics=(
            Metric("reference.hrf_same", "HRF choice, same as GLMsingle (share of voxels)", better="higher"),
            Metric("reference.hrf_within1", "HRF choice within one library step", better="higher"),
            Metric("reference.pcnum_absdiff", "GLMdenoise PC count, |ffs - GLMsingle|", better="lower"),
            Metric("reference.noisepool_dice", "Noise pool Dice", better="higher"),
            Metric("reference.beta_spatial_r_b", "Type B trial betas, median spatial r", better="higher"),
            Metric("reference.beta_spatial_r_c", "Type C trial betas, median spatial r", better="higher"),
            Metric("reference.beta_spatial_r_d", "Type D trial betas, median spatial r", better="higher"),
            Metric("reference.beta_scale_d", "Type D betas, scale GLMsingle / ffs", better="none", line=1.0, line_label="1"),
            Metric("reference.frac_r", "Ridge fraction map, r", better="higher"),
        ),
        speedup=(("ffs_hrfopt", "ref_hrf"), ("ffs_denoise", "ref_denoise"), ("ffs_ridge", "ref_ridge"), ("ffs", "ref")),
        difficulty=("reference.n_trials", "trials"),
        code=("fastfuncstuff.cli.single", "fastfuncstuff.cli.hrfopt", "fastfuncstuff.cli.denoise",
              "fastfuncstuff.cli.ridge",
              "fastfuncstuff.benchmark.checks.glmsingle"),
    )  # fmt: skip

    # -- planning ------------------------------------------------------------

    def unit_inputs(self, files, index):
        raise NotImplementedError("glmsingle plans whole sessions (plan)")

    def plan(self, manifest, index, n):
        """Up to ``n`` sessions per qualifying acquisition (runs of one task in one
        session, at least MIN_RUNS with events), distinct subjects first."""
        wanted = {a["id"] for a in manifest["acquisitions"] if self.qualifies(manifest, a)}
        sessions: dict[str, dict[tuple, list[census.BidsName]]] = {}
        for nm in index.names:
            if nm.ext not in census._IMAGE_EXT or nm.datatype != "func":
                continue
            if nm.ent.get("part") == "phase" or nm.suffix == "phase":
                continue
            if nm.ent.get("echo") not in (None, "1"):
                continue
            aid = census.acquisition_id(nm)
            if aid not in wanted or not index.matching(nm, ".tsv", suffix="events"):
                continue
            sk = (nm.ent.get("sub"), nm.ent.get("ses"))
            sessions.setdefault(aid, {}).setdefault(sk, []).append(nm)
        ds = manifest["dataset_id"]
        units = []
        for aid, by in sorted(sessions.items()):
            ok = {
                sk: sorted(r, key=_run_no)[:MAX_RUNS] for sk, r in by.items() if len(r) >= MIN_RUNS
            }
            order = sorted(ok, key=lambda sk: _stable_rank(ds, aid, *map(str, sk)))
            picked, seen = [], set()
            for sk in order:
                if len(picked) < n and sk[0] not in seen:
                    picked.append(sk)
                    seen.add(sk[0])
            for sk in order:
                if len(picked) < n and sk not in picked:
                    picked.append(sk)
            for sk in picked:
                inputs: list[str] = []
                for nm in ok[sk]:
                    inputs.append(nm.rel)
                    inputs += [m.rel for m in index.matching(nm, ".json")]
                    inputs += [m.rel for m in index.matching(nm, ".tsv", suffix="events")[-1:]]
                key = {"acq": aid, "sub": sk[0], "ses": sk[1], "n_runs": len(ok[sk])}
                units.append((key, list(dict.fromkeys(inputs))))
        return units

    # -- running ------------------------------------------------------------

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        images: list[tuple[census.BidsName, Path]] = []
        for rel, p in inputs.items():
            nm = census.parse_name(rel)
            if nm is not None and rel.endswith((".nii", ".nii.gz")):
                images.append((nm, p))
        images.sort(key=lambda x: _run_no(x[0]))
        ev_names = [
            (census.parse_name(rel), p) for rel, p in inputs.items() if rel.endswith("_events.tsv")
        ]
        events = []
        for nm, _ in images:
            hit = [p for e, p in ev_names if e and all(nm.ent.get(k) == v for k, v in e.entities)]
            if not hit:
                raise NotApplicableError(f"no events for {Path(nm.rel).name}")
            events.append(max(hit, key=lambda p: len(p.name)))
        if len(images) < MIN_RUNS:
            raise NotApplicableError(f"{len(images)} runs (need {MIN_RUNS})")
        meta = self.read_meta(inputs)
        tr = meta.get("RepetitionTime")
        if not isinstance(tr, (int, float)) or tr <= 0:
            raise NotApplicableError(f"TR={tr!r}")
        if self.curation.get("stimulus_model"):
            raise NotApplicableError("curated non-event stimulus model")
        tr = float(tr)

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        trimmed = []
        for i, (_, p) in enumerate(images):
            sub = work / f"trim{i:02d}"
            sub.mkdir(exist_ok=True)
            img, _ = self.trim_noise(p, sub, log, res)
            trimmed.append(img)
        nts = [int(nib.Nifti1Image.from_filename(str(p)).shape[3]) for p in trimmed]
        cols = self.curation.get("events_columns") or {}
        k = grid_factor(events, tr, cols)
        slice_times = meta.get("SliceTiming")
        if k > 1 and not slice_times:
            raise NotApplicableError(f"onsets on a TR/{k} grid but no SliceTiming to resample with")
        select_design(events, tr / k, [nt * k for nt in nts], cols)  # fail before moco

        # Line the runs up: every run to one steady volume of the first.
        prep = work / "prep"
        prep.mkdir(exist_ok=True)
        base = prep / "base.nii"
        b0 = first_steady_volume(volume_means(trimmed[0]))
        timed(["3dbucket", "-overwrite", "-prefix", str(base), f"{trimmed[0]}[{b0}]"], work, log)
        runs = []
        for i, p in enumerate(trimmed, 1):
            out = prep / f"run-{i:02d}.nii"
            timed(["ffs_moco", "-input", str(p), "-base", str(base), "-prefix", str(out),
                   "-device", device], work, log, timeout_s=self.timeout_s)  # fmt: skip
            runs.append(out)
            res.artifacts.append((out, "regenerable"))
        if k > 1:
            # Onsets between volumes: slice-time correct to the start of each TR (-tzero 0,
            # so the onsets need no offset) and resample to TR/k; both tools fit that.
            st = prep / "slicetimes.txt"
            st.write_text("".join(f"{float(t):.6f}\n" for t in slice_times))
            fine = []
            for i, p in enumerate(runs, 1):
                out = prep / f"run-{i:02d}_tr{k}.nii"
                timed(["ffs_slicetime", "-input", str(p), "-tpattern", str(st), "-tzero", "0",
                       "-resample", f"{tr / k:g}", "-prefix", str(out), "-device", device],
                      work, log, timeout_s=self.timeout_s)  # fmt: skip
                fine.append(out)
                res.artifacts.append((out, "regenerable"))
            runs = fine
            tr = tr / k
            nts = [int(nib.Nifti1Image.from_filename(str(p)).shape[3]) for p in runs]
        design = select_design(events, tr, nts, cols)
        ev_files = write_events(design, work / "design")
        degs = {glmsingle_polydeg(nt, tr) for nt in nts}
        mean, mask = prep / "mean.nii", prep / "mask.nii"
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(runs[0])], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)

        ref = work / "ref"
        ref_names = ["hrf_index_B", "r2_B", "betas_B", "noisepool", "r2_C", "betas_C",
                     "fracvalue_D", "r2_D", "betas_D", "meanvol"]  # fmt: skip
        ref_outs = [ref / f"{n}.nii.gz" for n in ref_names] + [
            ref / "pcnum.txt",
            ref / "xvaltrend.txt",
            ref / "timings.json",
            ref / "conditions.json",
        ]
        if self.with_reference:
            threads = cpu_threads()
            prov: dict = {"tool": "GLMsingle (Python)", "version": glmsingle_version()}
            t_ref = timed_ref(
                [glmsingle_python(), str(DRIVER), "--runs", *map(str, runs),
                 "--events", *map(str, ev_files), "--tr", f"{tr:g}",
                 "--stimdur", f"{design.stimdur:g}", "--no_percent_bold", "--out", str(ref)],
                ref_outs, work, log, version=glmsingle_version(), threads=threads,
                provenance=prov, timeout_s=self.timeout_s,
            )  # fmt: skip
            if t_ref is not None:
                st = json.loads((ref / "timings.json").read_text())
                res.timings += [
                    ("ref", "cpu", float(st["glmsingle_total"]), threads),
                    ("ref_hrf", "cpu", float(st["type_b"]), threads),
                    ("ref_denoise", "cpu", float(st["denoise"]), threads),
                    ("ref_ridge", "cpu", float(st["type_d"]), threads),
                ]
            res.provenance["ref"] = prov
            res.artifacts += [
                (p, "keep" if p.suffix in (".txt", ".json") else "regenerable") for p in ref_outs
            ]

        ffs = work / "ffs"
        ffs.mkdir(exist_ok=True)
        common = ["-input", *map(str, runs), "-events", *map(str, ev_files), "-tr", f"{tr:g}"]
        if len(degs) == 1:
            common += ["-polort", str(degs.pop())]
        stem = ffs / "single"
        # One call, as GLMsingle is one call; its stage times come from ffs_single's own
        # timings file, the total is the command's wall time (process start included).
        t_all = timed([sys.executable, "-m", "fastfuncstuff.cli.single", *common, "-prefix",
                       str(stem), "-device", device], work, log, timeout_s=self.timeout_s)  # fmt: skip
        st = json.loads(Path(f"{stem}_timings.json").read_text())
        d0, th = device.split(",")[0], ffs_threads(device)
        res.timings += [("ffs_hrfopt", d0, float(st["hrfopt"]), th),
                        ("ffs_denoise", d0, float(st["denoise"]), th),
                        ("ffs_ridge", d0, float(st["ridge"]), th), ("ffs", d0, t_all, th)]  # fmt: skip

        metrics: dict[str, float | None] = {
            "n_runs": float(len(runs)), "n_trials": float(design.n_trials),
            "n_conditions": float(len(design.conditions)), "stimdur_s": design.stimdur,
            "lock_share": design.lock_share, "tr_s": tr, "grid_factor": float(k),
        }  # fmt: skip
        if self.with_reference:
            metrics.update(score(ref, stem, runs, mask))
        res.metrics["reference"] = metrics
        kept = Path(f"{stem}_denoise_denoise_metadata.json")
        res.artifacts += [(p, "regenerable") for p in ffs.iterdir() if p.is_file() and p != kept]
        res.artifacts += [(kept, "keep"), (mask, "keep"),
                          (mean, "regenerable"), (base, "regenerable"), (log, "keep")]  # fmt: skip
        res.artifacts += [(p, "keep") for p in ev_files]
        res.provenance["ffs"] = {
            "tool": "ffs_hrfopt+ffs_denoise+ffs_ridge",
            **ffs_version(),
            "device": device,
        }
        return res
