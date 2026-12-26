"""deconvolve: ffs_deconvolve against 3dDeconvolve on identical TENT(0, W, n_knots) fits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..report_spec import Metric, ReportSpec
from ..validation import _pearson_r, compare_timeseries_4d
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    afni_version,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
)
from .reml import _conditions, _label, event_columns

MIN_TR = 0.2
MAX_TR = 3.5
MIN_COND_EVENTS = 4
MAX_MED_DURATION_S = 10.0
MAX_DECONV_CONDS = 6


@dataclass(frozen=True)
class DeconvDesign:
    conditions: dict[str, list[tuple[float, float]]]
    labels: list[str]
    window_s: float
    n_knots: int
    polort: int


def design_is_solvable(
    onsets: list[list[float]], tr: float, nt: int, window: float, knots: int, polort: int
) -> bool:
    """Whether the volumes sample enough lags to fix every ``TENT(0, W, K)`` knot of a design.

    Events that all fall at one phase of the TR sample one lag per step: 8 lags for the 9
    knots of ds000030's breath hold. 3dDeconvolve rates that matrix GOOD and returns knots of
    +-7,700,000, ffs_deconvolve warns and takes the smallest solution; neither is the HRF.
    Of 86 such runs the unsolvable ones sit at 1e-12 here and the others at 0.018 or more."""
    t = np.arange(nt) * tr
    cols = [np.polynomial.legendre.legvander(np.linspace(-1, 1, nt), polort)]
    for ev in onsets:
        lag = np.subtract.outer(t, np.round(ev, 3))[..., None]  # as written for both tools
        tent = np.clip(1 - np.abs(lag / (window / (knots - 1)) - np.arange(knots)), 0, None)
        cols.append((tent * ((lag >= 0) & (lag <= window))).sum(1))
    x = np.hstack(cols)
    norm = np.linalg.norm(x, axis=0)
    return bool(norm.all() and np.linalg.svd(x / norm, compute_uv=False)[-1] > 1e-6)


def select_deconv_design(
    events: Path, tr: float | None, nt: int, curated: dict | None = None
) -> DeconvDesign:
    """Choose a well-posed shared ``TENT(0, window_s, n_knots)`` design or raise NotApplicableError."""
    if not isinstance(tr, (int, float)) or not (MIN_TR <= float(tr) <= MAX_TR):
        raise NotApplicableError(f"TR={tr!r} outside TENT range [{MIN_TR}, {MAX_TR}] s")
    tr_f = float(tr)
    raw_conds = _conditions(events, curated)
    kept: dict[str, list[tuple[float, float]]] = {}
    for k, every in raw_conds.items():
        # 3dDeconvolve ignores times outside the run; ffs_deconvolve keeps an earlier event
        # whose response reaches into it. Give both the same events (ds003709: 3 in the run,
        # 10 in the 16 s before it, r 0.2-0.9 on that condition and 1.0 on the others).
        ev = [(o, d) for o, d in every if 0 <= o <= (nt - 1) * tr_f]
        if len(ev) < MIN_COND_EVENTS:
            continue
        med_d = float(np.median([d for _, d in ev]))
        if med_d <= MAX_MED_DURATION_S:
            kept[k] = ev
        if len(kept) >= MAX_DECONV_CONDS:
            break
    if not kept:
        hdr = events.read_text().splitlines()[0].split("\t")
        raise NotApplicableError(
            f"no event-related condition (>= {MIN_COND_EVENTS} trials, median dur <= {MAX_MED_DURATION_S}s; "
            f"cols {event_columns(hdr, curated)})"
        )
    med_dur = float(np.median([d for ev in kept.values() for _, d in ev]))
    k_steps = max(4, min(12, round((min(med_dur, 6.0) + 12.0) / tr_f)))
    window_s = round(k_steps * tr_f, 4)
    n_knots = k_steps + 1
    if nt * tr_f < 3.0 * window_s:
        raise NotApplicableError(
            f"run duration {nt * tr_f:.1f}s < 3x window ({3.0 * window_s:.1f}s)"
        )
    if len(kept) * n_knots >= 0.5 * nt:
        raise NotApplicableError(
            f"too many TENT regressors ({len(kept)}x{n_knots}) for {nt} time points"
        )
    polort = 1 + int((nt * tr_f) // 150.0)
    onsets = [[o for o, _ in ev] for ev in kept.values()]
    if not design_is_solvable(onsets, tr_f, nt, window_s, n_knots, polort):
        raise NotApplicableError(f"events sample too few lags to solve {n_knots} TENT knots")

    labels: list[str] = []
    used: set[str] = set()
    for i, tt in enumerate(kept, 1):
        lbl = _label(tt, i)
        if lbl in used:
            lbl = f"{lbl}_{i}"
        used.add(lbl)
        labels.append(lbl)
    return DeconvDesign(
        conditions=kept, labels=labels, window_s=window_s, n_knots=n_knots, polort=polort
    )


class DeconvolveCheck(Check):
    name = "deconvolve"
    description = "HRF deconvolution: ffs_deconvolve vs 3dDeconvolve (identical TENT basis)"
    needs = [["events", "epi_2d"], ["events", "epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dDeconvolve"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    report = ReportSpec(
        summary="Impulse-response estimation on event-related BOLD runs: ffs_deconvolve against "
        "3dDeconvolve with identical TENT(0, W, K) basis and polort.",
        tools={"ref": "3dDeconvolve (TENT)", "ffs": "ffs_deconvolve (TENT)"},
        timing={"ref": "3dDeconvolve (TENT)", "ffs": "ffs_deconvolve (TENT)"},
        references=("ref",),
        metrics=(
            Metric("reference.iresp_temporal_r_median", "Estimated HRF timecourse, median r with 3dDeconvolve",
                   better="higher", line=0.95, line_label="0.95", headline=True),
            Metric("reference.iresp_temporal_r_min_cond", "Worst condition's median temporal r",
                   better="higher", line=0.95, line_label="0.95"),
            Metric("reference.iresp_spatial_mid_r_min", "Mid-lag HRF spatial map, lowest r across conditions",
                   better="higher", line=0.95, line_label="0.95"),
            Metric("reference.iresp_nrms_max", "Estimated HRF NRMS difference (max over conditions)",
                   better="lower", line=0.01, line_label="1%", headline=True),
        ),
        speedup=(("ffs", "ref"),),
        timing_marks=(("ref", "jobs"),),  # one core before 12-23: 3dDeconvolve ignores OMP
        difficulty=("reference.n_regressors", "TENT regressors"),
        code=("fastfuncstuff.cli.deconvolve", "fastfuncstuff.design.matrices", "fastfuncstuff.benchmark.checks.deconvolve"),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        ev = index.matching(first, ".tsv", suffix="events")
        return (
            [first.rel] + [m.rel for m in index.matching(first, ".json")] + [m.rel for m in ev[-1:]]
        )

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        image = next(p for rel, p in inputs.items() if rel.endswith((".nii", ".nii.gz")))
        events = next((p for rel, p in inputs.items() if rel.endswith("_events.tsv")), None)
        if events is None:
            raise NotApplicableError("no events file among inputs")
        meta = self.read_meta(inputs)
        tr = meta.get("RepetitionTime")
        if meta.get("MRAcquisitionType") == "3D" and isinstance(tr, (int, float)) and tr < 0.3:
            raise NotApplicableError(f"3D run with shot TR={tr} s")
        if self.curation.get("stimulus_model"):
            raise NotApplicableError("curated non-event stimulus model")

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        tdir = work / "timing"
        tdir.mkdir(exist_ok=True)
        res = UnitResult()
        image, _ = self.trim_noise(image, work, log, res)
        nt = int(nib.Nifti1Image.from_filename(str(image)).shape[3])

        cols = self.curation.get("events_columns") or {}
        design = select_deconv_design(
            events, tr if isinstance(tr, (int, float)) else None, nt, cols
        )
        tr_f = float(tr)

        # Both tools fit the series as acquired inside one mask. Not scaled to percent of
        # the mean: that rewrote the whole run per unit (single-threaded gzip) and the
        # scores compare the two tools on one shared input either way.
        mean, mask = work / "mean.nii.gz", work / "mask.nii.gz"
        if not self.reuse_prepared(work, mean, mask):
            timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(image)], work, log)
            timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)

        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)

        onset_files: list[Path] = []
        stim_args: list[str] = ["-num_stimts", str(len(design.conditions))]
        iresp_args: list[str] = []
        model_spec = f"TENT(0,{design.window_s:g},{design.n_knots})"
        for i, ((_, ev), lbl) in enumerate(
            zip(design.conditions.items(), design.labels, strict=True), 1
        ):
            tf = tdir / f"c{i:02d}.1D"
            tf.write_text(" ".join(f"{o:.3f}" for o, _ in ev) + "\n")
            onset_files.append(tf)
            stim_args += ["-stim_times", str(i), str(tf), model_spec, "-stim_label", str(i), lbl]
            iresp_args += ["-iresp", str(i), str(ref_dir / f"iresp_{lbl}.nii.gz")]

        threads = cpu_threads()
        if self.with_reference:
            try:
                t_ref = timed(
                    [
                        "3dDeconvolve", "-overwrite", "-force_TR", f"{tr_f:g}",
                        "-input", str(image), "-mask", str(mask), "-polort", str(design.polort),
                        "-float", "-noFDR", "-jobs", str(threads), *stim_args, *iresp_args,
                        "-bucket", str(ref_dir / "stats.nii.gz"),
                    ],
                    work, log, timeout_s=self.timeout_s,
                )  # fmt: skip
            except RuntimeError as e:
                # Collinear TENT columns (events locked to each other, ds000031 breathe
                # in/out) have no unique betas, so there is nothing to compare; -GOFORIT
                # would only make 3dDeconvolve pick one arbitrary solution.
                if "GOFORIT" in str(e):
                    raise NotApplicableError(
                        "TENT design collinear (3dDeconvolve matrix warnings)"
                    ) from e
                raise
            res.timings.append(("ref", "cpu", t_ref, threads))
            res.artifacts.append((ref_dir / "stats.nii.gz", "regenerable"))
            res.provenance["ref"] = {
                "tool": "3dDeconvolve",
                "version": afni_version("3dDeconvolve"),
                "model": model_spec,
            }

        ffs_pref = ffs_dir / "dec"
        t_ffs = timed(
            [
                "ffs_deconvolve",
                "-input", str(image),
                "-onsets", *(str(p) for p in onset_files),
                "-labels", *design.labels,
                "-model", "TENT",
                "-window", "0", f"{design.window_s:g}",
                "-tent-n-basis", str(design.n_knots),
                "-polort", str(design.polort),
                "-tr", f"{tr_f:g}",
                "-mask", str(mask),
                "-dont_scale",
                "-prefix", str(ffs_pref),
                "-device", device,
            ],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))

        metrics: dict[str, float | None] = {
            "n_conditions": float(len(design.labels)),
            "n_knots": float(design.n_knots),
            "n_regressors": float(len(design.labels) * design.n_knots),
        }
        if self.with_reference:
            m_arr = np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj) > 0
            mid_lag = design.n_knots // 2
            temp_meds, mid_rs, nrms_vals = [], [], []
            for lbl in design.labels:
                rp = ref_dir / f"iresp_{lbl}.nii.gz"
                fp = Path(f"{ffs_pref}_iresp_{lbl}.nii.gz")
                res.artifacts += [(rp, "regenerable"), (fp, "regenerable")]
                ct = compare_timeseries_4d(rp, fp, mask_path=mask)
                if "median_r" in ct:
                    temp_meds.append(float(ct["median_r"]))
                ra = np.squeeze(
                    np.asarray(nib.Nifti1Image.from_filename(str(rp)).dataobj, dtype=np.float64)
                )
                fa = np.squeeze(
                    np.asarray(nib.Nifti1Image.from_filename(str(fp)).dataobj, dtype=np.float64)
                )
                if ra.shape == fa.shape and ra.ndim == 4 and ra.shape[3] > mid_lag:
                    mid_rs.append(_pearson_r(ra[..., mid_lag][m_arr], fa[..., mid_lag][m_arr]))
                    rm, fm = ra[m_arr], fa[m_arr]
                    denom = float(np.sqrt(np.mean(rm * rm)))
                    if denom > 1e-12:
                        nrms_vals.append(float(np.sqrt(np.mean((fm - rm) ** 2)) / denom))

            if temp_meds:
                metrics["iresp_temporal_r_median"] = float(np.median(temp_meds))
                metrics["iresp_temporal_r_min_cond"] = float(min(temp_meds))
            if mid_rs:
                metrics["iresp_spatial_mid_r_min"] = float(min(mid_rs))
            if nrms_vals:
                metrics["iresp_nrms_max"] = float(max(nrms_vals))
        else:
            for lbl in design.labels:
                res.artifacts.append((Path(f"{ffs_pref}_iresp_{lbl}.nii.gz"), "regenerable"))

        res.metrics["reference"] = metrics
        res.artifacts += [
            (mean, "regenerable"),
            (mask, "keep"),
            (log, "keep"),
        ]
        res.artifacts += [(p, "keep") for p in onset_files]
        res.provenance["ffs"] = {
            "tool": "ffs_deconvolve",
            **ffs_version(),
            "model": model_spec,
            "device": device,
        }
        return res
