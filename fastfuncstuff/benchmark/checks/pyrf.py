"""pyrf: ffs_pyrf against analyzePRF (MATLAB) on whole pRF sessions.

A unit is one session: every run of one retinotopy task (up to MAX_RUNS), motion corrected
with ffs_moco to one base volume. BIDS has no aperture file, so where each run's stimulus
aperture lives is curated per acquisition (manifest ``curated.apertures``; census.py).
Every aperture is block-averaged to ~100 x 100 once, here, and both tools read that same
array.

Two ffs fits:
- ffs_default: the configuration a user runs (HRF library, screen, cross-validation) over
  an automask of the session. Its screen map picks the voxels analyzePRF gets.
- ffs (parity): analyzePRF's model choices on analyzePRF's voxels -- canonical HRF, its
  drift degree, unscaled data -- so the two fits see identical numbers. This is the fit
  that shows the math is right.

analyzePRF costs ~0.3 s per voxel on 6 workers, so it cannot take a brain. It gets three
groups, sampled inside the automask from the default fit's screen R2 and labelled per
voxel (``groups.nii.gz``; 1 core, 2 edge, 3 null), and every reference metric is reported
per group:
- core: screen R2 above SCREEN_CORE, the voxels the screen keeps (capped at N_CORE);
- edge: the voxels of the band SCREEN_EDGE..SCREEN_CORE nearest the threshold (a random
  draw is all noise: ~99% of a brain sits within 0.02 of zero), the margin where both tools'
  numerical corners showed up before (float underflow at tiny exponents, receptive fields
  off the screen, infinite gains);
- null: a sample below SCREEN_EDGE, where both tools should find nothing.

Judged with an independent float64 evaluator of analyzePRF's model (prf_evaluator), never
either tool's own R2: whichever parameters score higher found the better optimum of the
same objective. Positions are compared where both fits explain more than R2_GOOD percent.
"""

from __future__ import annotations

import csv
import hashlib
import os
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .. import census
from .. import prf_evaluator as ev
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
    timed,
)

MIN_RUNS = 2
MAX_RUNS = 6  # analyzePRF's cost is linear in time points as well as voxels
APERTURE_PX = 100  # analyzePRF's recommended resolution; ffs_pyrf's -stim_downsample default
SCREEN_CORE = 0.1  # ffs_pyrf -screen in the default fit (docs/prf_validation)
SCREEN_EDGE = -0.05
GROUPS = {"core": 1, "edge": 2, "null": 3}
GROUP_CAP = {"core": 12000, "edge": 3000, "null": 500}  # ~1 h of analyzePRF on 6 workers
R2_GOOD = 20.0  # percent, both fits, before positions are compared
# A voxel counts as won or lost only past 1 R2 point plus 5% of its better fit: two
# optimisers on a noisy voxel differ by more than a fixed 0.5 points without either
# being wrong, and a 40%-R2 voxel that moves by 0.6 points has not got worse.
TIE_POINTS, TIE_FRAC = 1.0, 0.05
# both tools bound the exponent at 0.001; a fit there sits where the objective is flat
EXPT_FLOOR = 0.002

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DRIVER_SH = ASSETS / "run_analyzeprf.sh"
DRIVER_M = ASSETS / "run_analyzeprf.m"
ANALYZEPRF_DIR = Path.home() / "Dropbox/Resources/code/matlab_toolboxes/analyzePRF"


def analyzeprf_dir() -> Path:
    return Path(os.environ.get("ANALYZEPRF_DIR") or ANALYZEPRF_DIR)


@lru_cache(maxsize=1)
def analyzeprf_version() -> str:
    """analyzePRF has no version string: the hash of its entry file stands in for one."""
    p = analyzeprf_dir() / "analyzePRF.m"
    try:
        return "analyzePRF " + hashlib.sha1(p.read_bytes()).hexdigest()[:12]
    except OSError:
        return "analyzePRF (not found)"


def prf_workers() -> int:
    """parpool size: FFS_PRF_WORKERS, else physical cores within this worker's budget."""
    import psutil

    env = os.environ.get("FFS_PRF_WORKERS")
    if env:
        return int(env)
    return max(1, min(psutil.cpu_count(logical=False) or 4, cpu_threads()))


# -- apertures ---------------------------------------------------------------


def _run_no(n: census.BidsName) -> int:
    try:
        return int(n.ent.get("run", "0"))
    except ValueError:
        return 0


def _format_entities(template: str, nm: census.BidsName) -> str:
    return template.format(sub=nm.ent.get("sub", ""), ses=nm.ent.get("ses", ""),
                           run=nm.ent.get("run", ""), task=nm.ent.get("task", ""))  # fmt: skip


def aperture_rels(recipe: dict, runs: list[census.BidsName]) -> list[str]:
    """Every aperture file a session's runs can need, for fetching with the unit."""
    if "file" in recipe:
        return list(dict.fromkeys(_format_entities(recipe["file"], nm) for nm in runs))
    if "files" in recipe:
        return list(recipe["files"])
    raise ValueError(f"aperture recipe needs 'file' or 'files': {recipe}")


def run_aperture_rel(recipe: dict, nm: census.BidsName, events: Path | None) -> str:
    """The aperture file of one run: named by its entities, or by a column of its events."""
    if "file" in recipe:
        return _format_entities(recipe["file"], nm)
    col = recipe.get("events_column")
    if not col:
        files = list(recipe["files"])
        if len(files) != 1:
            raise ValueError("several aperture 'files' need an 'events_column' to pick from")
        return files[0]
    if events is None:
        raise NotApplicableError(f"no events.tsv to read the aperture of {Path(nm.rel).name}")
    with open(events, newline="") as f:
        values = {row.get(col, "").strip() for row in csv.DictReader(f, delimiter="\t")}
    values.discard("")
    values.discard("n/a")
    if len(values) != 1:
        raise NotApplicableError(f"{Path(events).name}: column {col!r} names {sorted(values)}")
    return recipe.get("events_prefix", "") + values.pop()


def load_aperture(path: Path, variable: str | None = None) -> np.ndarray:
    """A ``rows x cols x frames`` aperture movie from .mat (v5 or v7.3), NIfTI or .npy."""
    name = path.name.lower()
    if name.endswith(".npy"):
        a = np.load(path)
    elif name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        a = np.asarray(nib.Nifti1Image.from_filename(str(path)).dataobj).squeeze()
    elif name.endswith(".mat"):
        import scipy.io as sio

        try:
            m = sio.loadmat(path, variable_names=[variable] if variable else None)
            keys = [k for k in m if not k.startswith("__")]
            a = m[variable] if variable else m[keys[0]]
        except NotImplementedError:  # v7.3 = HDF5, stored transposed
            import h5py

            with h5py.File(path, "r") as f:
                a = np.asarray(f[variable or next(iter(f))]).transpose()
    else:
        raise ValueError(f"unknown aperture format: {path}")
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 3:
        raise ValueError(f"{path.name}: aperture shape {a.shape}, want rows x cols x frames")
    return a


def downsample(movie: np.ndarray, target: int = APERTURE_PX) -> np.ndarray:
    """ffs_pyrf's own block average, applied once so both tools read identical pixels."""
    import torch

    from ...design.prf import downsample_aperture

    out, _ = downsample_aperture(torch.from_numpy(np.ascontiguousarray(movie)), target)
    return out.numpy().astype(np.float32)


# -- voxel groups ------------------------------------------------------------


def sample_groups(screen: np.ndarray, brain: np.ndarray, seed: int) -> np.ndarray:
    """Group label per voxel (0 = not sent to analyzePRF), each group its screen-R2 band
    inside the brain mask capped at GROUP_CAP: a stable random sample for core and null,
    the highest screens for edge."""
    rng = np.random.default_rng(seed)
    ok = brain & np.isfinite(screen)
    bands = {
        "core": ok & (screen > SCREEN_CORE),
        "edge": ok & (screen > SCREEN_EDGE) & (screen <= SCREEN_CORE),
        "null": ok & (screen <= SCREEN_EDGE),
    }
    labels = np.zeros(screen.shape, np.int8)
    for g, band in bands.items():
        idx = np.flatnonzero(band)
        if idx.size > GROUP_CAP[g] and g == "edge":
            top = np.argsort(-screen.flat[idx], kind="stable")[: GROUP_CAP[g]]
            idx = np.sort(idx[top])
        elif idx.size > GROUP_CAP[g]:
            idx = np.sort(rng.choice(idx, GROUP_CAP[g], replace=False))
        labels.flat[idx] = GROUPS[g]
    return labels


def write_stable_mat(path: Path, contents: dict) -> None:
    """savemat, keeping an existing file whose data are identical: the 128-byte header
    carries a creation time, and the reference store keys on the file's bytes."""
    import scipy.io as sio

    tmp = path.with_name(path.name + ".tmp")
    sio.savemat(tmp, contents, do_compression=False)
    if path.is_file() and path.read_bytes()[128:] == tmp.read_bytes()[128:]:
        tmp.unlink()
    else:
        tmp.replace(path)


def _finite_mean(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def _median(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _logr(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    return float(np.corrcoef(np.log(a[ok]), np.log(b[ok]))[0, 1])


def group_metrics(
    labels: np.ndarray,
    r2_ffs: np.ndarray,
    r2_ref: np.ndarray,
    ffs: dict[str, np.ndarray],
    ref: dict[str, np.ndarray],
) -> dict[str, float | None]:
    """Per-group agreement of two fits on the same voxels (all arrays per fitted voxel).

    ``ffs``/``ref`` hold ``angle`` (deg), ``eccentricity`` and ``rfsize`` (pixels),
    ``finite`` (every parameter finite) and optionally ``exponent`` (its share at the bound
    is reported); ``ffs`` may hold ``converged``. R2 values are the evaluator's, in percent."""
    out: dict[str, float | None] = {}
    for g, code in GROUPS.items():
        m = labels == code
        n = int(m.sum())
        out[f"n_{g}"] = float(n)
        out[f"nonfinite_ffs_{g}"] = float((~ffs["finite"][m]).sum())
        out[f"nonfinite_ref_{g}"] = float((~ref["finite"][m]).sum())
        for side, d in (("ffs", ffs), ("ref", ref)):
            if "exponent" in d:
                out[f"expt_floor_{side}_{g}"] = (
                    float((d["exponent"][m] <= EXPT_FLOOR).mean()) if n else None
                )
        if "converged" in ffs:
            out[f"converged_ffs_{g}"] = _finite_mean(ffs["converged"][m])
        both = m & np.isfinite(r2_ffs) & np.isfinite(r2_ref)
        d = r2_ffs[both] - r2_ref[both]
        nb = max(int(both.sum()), 1)
        out[f"dr2_median_{g}"] = _median(d)
        out[f"ffs_better_{g}"] = float((d > 0.5).sum() / nb) if both.any() else None
        out[f"ffs_worse_{g}"] = float((d < -0.5).sum() / nb) if both.any() else None
        out[f"ffs_worse3_{g}"] = float((d < -3).sum() / nb) if both.any() else None
        tie = TIE_POINTS + TIE_FRAC * np.maximum(r2_ffs[both], r2_ref[both]).clip(min=0)
        # symmetric: losses net of wins, so a scatter centred on the diagonal (two optimisers
        # landing in different minima) scores about 0 rather than failing on its losses alone
        out[f"ffs_net_worse_{g}"] = (
            float(((d < -tie).sum() - (d > tie).sum()) / nb) if both.any() else None
        )
        out[f"r2_ffs_median_{g}"] = _median(r2_ffs[m])
        out[f"r2_ref_median_{g}"] = _median(r2_ref[m])
        good = both & (r2_ffs > R2_GOOD) & (r2_ref > R2_GOOD)
        good &= np.isfinite(ffs["angle"]) & np.isfinite(ref["angle"])
        out[f"n_good_{g}"] = float(good.sum())
        if good.sum() >= 10:
            out[f"ang_circ_r_{g}"] = ev.circ_corr(ffs["angle"][good], ref["angle"][good])
            out[f"ang_absdiff_median_{g}"] = float(
                np.median(np.abs(ev.ang_diff(ffs["angle"][good], ref["angle"][good])))
            )
            out[f"ecc_logr_{g}"] = _logr(ffs["eccentricity"][good], ref["eccentricity"][good])
            out[f"rfsize_logr_{g}"] = _logr(ffs["rfsize"][good], ref["rfsize"][good])
        else:
            for k in ("ang_circ_r", "ang_absdiff_median", "ecc_logr", "rfsize_logr"):
                out[f"{k}_{g}"] = None
    return out


def _bucket(prefix: Path) -> Path:
    for ext in (".nii.gz", ".nii"):
        p = Path(f"{prefix}{ext}")
        if p.exists():
            return p
    raise FileNotFoundError(f"{prefix}.nii[.gz]")


def read_bricks(path: Path, names: list[str], index: np.ndarray) -> dict[str, np.ndarray]:
    """Named sub-bricks of an ffs bucket at the flat voxel ``index``."""
    import nibabel as nib

    from ...io.headers import read_brick_labels

    img = nib.Nifti1Image.from_filename(str(path))
    labels = read_brick_labels(img)
    data = np.asarray(img.dataobj, dtype=np.float64)
    data = data.reshape(-1, data.shape[3] if data.ndim == 4 else 1)
    out = {}
    for n in names:
        if n not in labels:
            raise KeyError(f"{path.name} has no sub-brick {n!r} (has {labels})")
        out[n] = data[index, labels.index(n)]
    return out


class PyrfCheck(Check):
    name = "pyrf"
    description = "pRF: ffs_pyrf vs analyzePRF (MATLAB) on core / edge / null voxel groups"
    needs = [["@task:^(ret|prf|wedge|ring|bars?$)"]]
    sampling = "session"
    reference = "analyzePRF (MATLAB)"
    timeout_s = 10 * 3600.0
    ffs_only_ok = True
    report = ReportSpec(
        summary="pRF fits on a whole session (runs motion corrected to one base): ffs_pyrf "
        "with analyzePRF's model choices against analyzePRF on the same voxels, judged by an "
        "independent float64 evaluator per voxel group (core: screen R2 > 0.1; edge: "
        "-0.05..0.1; null: below).",
        tools={"ref": "analyzePRF", "ffs": "ffs_pyrf (parity)", "ffs_default": "ffs_pyrf"},
        timing={"ref": "analyzePRF", "ffs": "ffs_pyrf (parity)", "ffs_default": "ffs_pyrf"},
        references=("ref",),
        metrics=(
            Metric("reference.dr2_median_core", "Core: median R2 difference, ffs - analyzePRF (points)", better="none", line=0.0, line_label="0"),
            Metric("reference.ffs_net_worse_core", "Core: share where ffs is worse, net of where it is better (tie: 1 R2 point + 5% of the fit)", better="lower", line=0.05, headline=True, note="Symmetric: a voxel is a loss or a win only past the tie; wins cancel losses."),
            Metric("reference.ffs_worse_core", "Core: share where ffs is worse by > 0.5 R2 points", better="lower"),
            Metric("reference.ffs_better_core", "Core: share where ffs is better by > 0.5 R2 points", better="higher"),
            Metric("reference.ang_circ_r_core", "Core: polar angle, circular r", better="higher"),
            Metric("reference.rfsize_logr_core", "Core: pRF size, r of logs", better="higher"),
            Metric("reference.expt_floor_ffs_core", "Core: ffs share with the exponent at its bound", better="lower"),
            Metric("reference.expt_floor_ref_core", "Core: analyzePRF share with the exponent at its bound", better="lower"),
            Metric("reference.converged_ffs_core", "Core: ffs share converged", better="higher"),
            Metric("reference.dr2_median_edge", "Edge: median R2 difference (points)", better="none", line=0.0, line_label="0"),
            Metric("reference.ffs_worse_edge", "Edge: share where ffs is worse by > 0.5 R2 points", better="lower"),
            Metric("reference.ffs_worse3_edge", "Edge: share where ffs is worse by > 3 R2 points", better="lower"),
            Metric("reference.expt_floor_ffs_edge", "Edge: ffs share with the exponent at its bound", better="lower"),
            Metric("reference.expt_floor_ref_edge", "Edge: analyzePRF share with the exponent at its bound", better="lower"),
            Metric("reference.converged_ffs_edge", "Edge: ffs share converged", better="higher"),
            Metric("reference.r2_ffs_median_null", "Null: ffs median R2 (percent)", better="lower"),
            Metric("reference.r2_ref_median_null", "Null: analyzePRF median R2 (percent)", better="lower"),
            Metric("intrinsic.xval_r2_core_ffs_default", "Core: ffs_pyrf default, median held-out R2 (%)", better="higher"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_core", "core voxels"),
        code=("fastfuncstuff.cli.pyrf", "fastfuncstuff.benchmark.checks.pyrf"),
    )  # fmt: skip

    # -- planning ------------------------------------------------------------

    def unit_inputs(self, files, index):
        raise NotImplementedError("pyrf plans whole sessions (plan)")

    def plan(self, manifest, index, n):
        """Up to ``n`` sessions per qualifying acquisition with a curated aperture recipe
        (runs of one task in one session, at least MIN_RUNS), distinct subjects first."""
        recipes = {
            a["id"]: census.unit_curation(manifest, a["id"])["aperture"]
            for a in manifest["acquisitions"]
            if self.qualifies(manifest, a)
        }
        recipes = {k: v for k, v in recipes.items() if v}
        sessions: dict[str, dict[tuple, list[census.BidsName]]] = {}
        for nm in index.names:
            if nm.ext not in census._IMAGE_EXT or nm.datatype != "func":
                continue
            if nm.ent.get("part") == "phase" or nm.suffix == "phase":
                continue
            if nm.ent.get("echo") not in (None, "1"):
                continue
            aid = census.acquisition_id(nm)
            if aid in recipes:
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
                inputs += aperture_rels(recipes[aid], ok[sk])
                key = {"acq": aid, "sub": sk[0], "ses": sk[1], "n_runs": len(ok[sk])}
                units.append((key, list(dict.fromkeys(inputs))))
        return units

    # -- running ------------------------------------------------------------

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        recipe = self.curation.get("aperture")
        if not recipe:
            raise NotApplicableError("no curated aperture recipe for this acquisition")
        images: list[tuple[census.BidsName, Path]] = []
        for rel, p in inputs.items():
            nm = census.parse_name(rel)
            if nm is not None and nm.datatype == "func" and rel.endswith((".nii", ".nii.gz")):
                images.append((nm, p))
        images.sort(key=lambda x: _run_no(x[0]))
        if len(images) < MIN_RUNS:
            raise NotApplicableError(f"{len(images)} runs (need {MIN_RUNS})")
        ev_names = [
            (census.parse_name(rel), p) for rel, p in inputs.items() if rel.endswith("_events.tsv")
        ]
        meta = self.read_meta(inputs)
        tr = meta.get("RepetitionTime")
        if not isinstance(tr, (int, float)) or tr <= 0:
            raise NotApplicableError(f"TR={tr!r}")
        tr = float(tr)

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        prep = work / "prep"
        prep.mkdir(exist_ok=True)

        # Apertures first: a session whose stimulus cannot be read fails before moco.
        variable = recipe.get("variable")
        apertures, sources = [], []
        for nm, _ in images:
            hit = [p for e, p in ev_names if e and all(nm.ent.get(k) == v for k, v in e.entities)]
            rel = run_aperture_rel(recipe, nm, max(hit, key=lambda p: len(p.name)) if hit else None)
            if rel not in inputs:
                raise NotApplicableError(f"aperture {rel} was not fetched with the unit")
            apertures.append(downsample(load_aperture(inputs[rel], variable)))
            sources.append(rel)
        if len({a.shape[:2] for a in apertures}) != 1:
            raise NotApplicableError(f"apertures differ in size: {[a.shape for a in apertures]}")

        trimmed = []
        for i, (_, p) in enumerate(images):
            sub = work / f"trim{i:02d}"
            sub.mkdir(exist_ok=True)
            img, _ = self.trim_noise(p, sub, log, res)
            trimmed.append(img)
        nts = [int(nib.Nifti1Image.from_filename(str(p)).shape[3]) for p in trimmed]
        for i, (a, nt) in enumerate(zip(apertures, nts, strict=True)):
            if a.shape[2] < nt:
                raise NotApplicableError(
                    f"run {i + 1}: {a.shape[2]} aperture frames for {nt} volumes"
                )
            apertures[i] = a[:, :, :nt]  # trailing frames past the run (noise scans trimmed)
        degs = {ev.analyzeprf_polydeg(nt, tr) for nt in nts}
        if len(degs) != 1:
            raise NotApplicableError(f"runs need different drift degrees {sorted(degs)}")
        degree = degs.pop()
        stims = []
        for i, a in enumerate(apertures, 1):
            p = prep / f"aperture-{i:02d}.npy"
            np.save(p, a)
            stims.append(p)
            res.artifacts.append((p, "regenerable"))

        runs = self.align_runs(trimmed, prep, work, log, res, device)
        mean, mask = prep / "mean.nii", prep / "mask.nii"
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(runs[0])], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        d0, th = device.split(",")[0], ffs_threads(device)
        fit_in = ["-input", *map(str, runs), "-stimulus", *map(str, stims)]

        # The fit a user runs; its screen map picks analyzePRF's voxels.
        dflt = work / "ffs_default"
        dflt.mkdir(exist_ok=True)
        t_def = timed(["ffs_pyrf", *fit_in, "-mask", str(mask), "-screen", f"{SCREEN_CORE:g}",
                       "-save_screen", "-prefix", str(dflt / "prf"), "-device", device],
                      work, log, timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs_default", d0, t_def, th))
        screen_img = nib.Nifti1Image.from_filename(str(_bucket(dflt / "prf_screen")))
        screen = np.asarray(screen_img.dataobj, np.float64).reshape(screen_img.shape[:3])
        brain = (
            np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj).reshape(screen.shape) > 0
        )
        seed = int(_stable_rank("pyrf", *map(str, key.values()))[:12], 16)
        labels = sample_groups(screen, brain, seed)
        groups = prep / "groups.nii.gz"
        nib.save(nib.Nifti1Image(labels, screen_img.affine), groups)
        fitmask = prep / "fitmask.nii"
        nib.save(nib.Nifti1Image((labels > 0).astype(np.uint8), screen_img.affine), fitmask)
        index = np.flatnonzero(labels.reshape(-1) > 0)
        glabels = labels.reshape(-1)[index]
        counts = {g: int((glabels == c).sum()) for g, c in GROUPS.items()}
        res.provenance["groups"] = {"screen_core": SCREEN_CORE, "screen_edge": SCREEN_EDGE,
                                    "cap": GROUP_CAP, "n": counts, "seed": seed,
                                    "brain_voxels": int(brain.sum())}  # fmt: skip

        # Parity: analyzePRF's voxels, model choices and units.
        par = work / "ffs"
        par.mkdir(exist_ok=True)
        t_par = timed(["ffs_pyrf", *fit_in, "-mask", str(fitmask), "-hrf", "canonical",
                       "-dont_scale", "-xval", "none", "-polort", str(degree),
                       "-prefix", str(par / "prf"), "-device", device],
                      work, log, timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs", d0, t_par, th))

        data = [
            np.asarray(nib.Nifti1Image.from_filename(str(r)).dataobj, np.float32).reshape(-1, nt)[
                index
            ]
            for r, nt in zip(runs, nts, strict=True)
        ]
        metrics: dict[str, float | None] = {"n_runs": float(len(runs)), "tr_s": tr,
                                            "polydeg": float(degree),
                                            "n_brain": float(brain.sum())}  # fmt: skip
        dflt_maps = read_bricks(_bucket(dflt / "prf"), ["xval_r2"], index)
        res.metrics["intrinsic"] = {
            # the bucket stores a fraction; percent, like every other R2 here
            "xval_r2_core_ffs_default": _median(
                100 * dflt_maps["xval_r2"][glabels == GROUPS["core"]]
            )
        }

        ref = work / "ref"
        ref.mkdir(exist_ok=True)
        apr_in, apr_out = ref / "apr_input.mat", ref / "apr_output.mat"
        if self.with_reference:
            cell = np.empty((len(data), 1), dtype=object)
            scell = np.empty((len(data), 1), dtype=object)
            for i, (d, a) in enumerate(zip(data, apertures, strict=True)):
                cell[i, 0], scell[i, 0] = d, a
            write_stable_mat(apr_in, {"stimulus": scell, "data": cell, "tr": tr,
                                      "maxpolydeg": float(degree)})  # fmt: skip
            workers = prf_workers()
            os.environ.setdefault("FFS_PRF_WORKERS", str(workers))
            prov: dict = {"tool": "analyzePRF (MATLAB)", "version": analyzeprf_version(),
                          "dir": str(analyzeprf_dir()), "seedmode": 2, "workers": workers}  # fmt: skip
            t_ref = timed_ref(
                ["bash", str(DRIVER_SH), str(DRIVER_M), str(apr_in), str(apr_out)],
                [apr_out], ref, log, version=analyzeprf_version(), threads=workers,
                provenance=prov, timeout_s=self.timeout_s,
            )  # fmt: skip
            if t_ref is not None:
                res.timings.append(("ref", "cpu", t_ref, workers))
            res.provenance["ref"] = prov
            metrics.update(
                self.score(apr_out, par / "prf", index, glabels, data, apertures, degree)
            )
            res.artifacts += [(apr_in, "regenerable"), (apr_out, "keep")]
        res.metrics["reference"] = metrics

        res.artifacts += [(_bucket(par / "prf"), "keep"), (_bucket(dflt / "prf"), "host"),
                          (_bucket(dflt / "prf_screen"), "keep"), (groups, "keep"),
                          (fitmask, "regenerable"), (mask, "keep"), (mean, "regenerable"),
                          (prep / "base.nii", "regenerable"), (log, "keep")]  # fmt: skip
        res.provenance["apertures"] = {"recipe": recipe, "files": sources,
                                       "shape": list(apertures[0].shape[:2]),
                                       "frames": [int(a.shape[2]) for a in apertures]}  # fmt: skip
        res.provenance["ffs"] = {"tool": "ffs_pyrf", **ffs_version(), "device": device,
                                 "default": shlex.join(["-screen", f"{SCREEN_CORE:g}"]),
                                 "parity": f"-hrf canonical -dont_scale -xval none -polort {degree}"}  # fmt: skip
        return res

    @staticmethod
    def score(
        apr_out: Path,
        par_prefix: Path,
        index: np.ndarray,
        glabels: np.ndarray,
        data: list[np.ndarray],
        apertures: list[np.ndarray],
        degree: int,
    ) -> dict[str, float | None]:
        """Both tools' parameters through the one evaluator, per voxel group."""
        import scipy.io as sio

        o = sio.loadmat(apr_out)
        rp = o["params"].astype(np.float64).reshape(5, -1).T  # (1, 5, V) -> (V, 5)
        hrf = o["hrf"].ravel().astype(np.float64)
        ref_raw = rp[:, [0, 1, 2, 4]]  # row, col, sigma, n (gain refitted by the evaluator)
        f = read_bricks(_bucket(par_prefix), ["x", "y", "sigma", "exponent", "angle",
                                              "eccentricity", "rfsize", "gn_converged"], index)  # fmt: skip
        resmx = max(apertures[0].shape[:2])
        ffs_raw = ev.ffs_to_raw(f["x"], f["y"], f["sigma"], f["exponent"], resmx)
        series = np.concatenate(data, axis=1)
        r2_ffs = ev.score_params(ffs_raw, series, apertures, hrf, degree)
        r2_ref = ev.score_params(ref_raw, series, apertures, hrf, degree)
        ffs = {"angle": f["angle"], "eccentricity": f["eccentricity"], "rfsize": f["rfsize"],
               "finite": np.isfinite(ffs_raw).all(1), "exponent": f["exponent"],
               "converged": f["gn_converged"]}  # fmt: skip
        ref = {"angle": o["ang"].ravel().astype(np.float64),
               "eccentricity": o["ecc"].ravel().astype(np.float64),
               "rfsize": o["rfsize"].ravel().astype(np.float64),
               "finite": np.isfinite(rp).all(1),
               # its expt is posrect(n, 0.001): a raw n below the bound, negative too, is at it
               "exponent": o["expt"].ravel().astype(np.float64)}  # fmt: skip
        out = group_metrics(glabels, r2_ffs, r2_ref, ffs, ref)
        out["apr_elapsed_s"] = float(np.squeeze(o["elapsed"]))
        out["apr_workers"] = float(np.squeeze(o["nworkers"]))
        return out
