"""reml: ffs_reml against 3dREMLfit, on AFNI's design matrix and on ffs's own.

Unit: one run with BIDS events. The frozen inputs are the run as acquired (noise volumes
trimmed), a 3dAutomask of its mean, and the X matrix 3dDeconvolve builds from the
events (``-x1D_stop``). No percent scaling: both tools get the same series, and every
score is scale-free (r, Dice on t, the through-origin slope, ARMA a/b). Both tools read exactly those three files, so the comparison is
the GLM and its ARMA(1,1) noise model alone: no design construction, no preprocessing.

Two ffs variants: ``-afni_mode`` (AFNI's banded R and (a,b) grid, the parity target) and
the default (ffs's exact noise model), whose distance from AFNI is a reported difference,
not a failure.

Betas, t and F are scored apart, OLS and REML, paired by sub-brick label
(validation.compare_glm_buckets): r per kind, the betas' scale, and the Dice of |t| > 3.1.
A third arm, ffs_events, has ffs_reml build its own design from the same kept events
(baseline rows such as rest or fixation are not modelled, by either tool), so design
construction is judged against 3dDeconvolve's as well.

Rvar bricks compared in order a, b, lambda, stdev; a and b alone sit on a flat lambda
ridge, so lambda and stdev are the meaningful parity numbers (see stages/glm.py).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from ..report_spec import Metric, ReportSpec
from ..validation import compare_bucket_volumes, compare_glm_buckets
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

MAX_CONDITIONS = 12
MIN_EVENTS = 2
# Rows that mark the baseline rather than a condition: not modelled, so they are the
# implicit baseline, as an analyst would set it up. A name is baseline when its first
# word is one of these ("rest", "REST block", "null-trial", "ITI"), or it starts with
# an unambiguous one run together ("fixationcross"); "restaurant" is a condition.
BASELINE_WORDS = frozenset({"rest", "fix", "fixation", "baseline", "null", "blank", "iti",
                            "isi", "pause", "wait", "break", "crosshair", "off"})  # fmt: skip
BASELINE_PREFIXES = ("fixation", "baseline")


def is_baseline(trial_type: str) -> bool:
    words = re.findall(r"[a-z0-9]+", trial_type.lower())
    return bool(words) and (words[0] in BASELINE_WORDS or words[0].startswith(BASELINE_PREFIXES))


FFS_VARIANTS = {"ffs": ["-afni_mode"], "ffs_default": []}
# The similar-design arm: ffs_reml builds X from the kept events (SPMG1, Legendre drift at
# AFNI's -polort A order) against AFNI's BLOCK/GAM/dmBLOCK X. Noise model on AFNI's grid,
# so what differs from the parity side is the design alone.
FFS_EVENTS_ARGS = ["-afni_mode"]


# Non-BIDS spellings seen in private trees (MassedEvents9pt4T: event_onset, stimulus);
# BIDS names win when present. The columns used go into the unit's provenance.
ONSET_COLS = ("onset", "event_onset", "onset_s", "onsets")
CONDITION_COLS = ("trial_type", "stimulus", "condition", "event_type", "stim_type")


def event_columns(
    header: list[str], curated: dict | None = None
) -> tuple[str | None, str | None, str | None]:
    """(onset, duration, condition) column names: the curated ``events_columns`` mapping
    first (a curated condition of None = one condition), then the known aliases, matched
    without regard to case."""
    lower = {h.lower(): h for h in reversed(header)}  # case-blind: ds000210 "Condition"
    pick = lambda opts: next((lower[c] for c in opts if c in lower), None)  # noqa: E731
    cur = curated or {}
    cols = (
        cur["onset"] if "onset" in cur else pick(ONSET_COLS),
        cur["duration"] if "duration" in cur else pick(("duration",)),
        cur["trial_type"] if "trial_type" in cur else pick(CONDITION_COLS),
    )
    missing = [c for c in cols if c is not None and c not in header]
    if missing:
        raise ValueError(f"curated events_columns {missing} not in the header {header}")
    return cols


def _conditions(
    events_tsv: Path, curated: dict | None = None
) -> dict[str, list[tuple[float, float]]]:
    """condition -> [(onset, duration)], the commonest first; n/a and baseline rows
    (:func:`is_baseline`) dropped."""
    with open(events_tsv, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
        onset_col, dur_col, cond_col = event_columns(list(reader.fieldnames or []), curated)
    if onset_col is None:
        return {}
    out: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        try:
            onset = float(r[onset_col])
            d = r.get(dur_col) if dur_col else None
            dur = 0.0 if d in (None, "", "n/a") else float(d)
        except (KeyError, ValueError):
            continue
        tt = ((r.get(cond_col) if cond_col else None) or "event").strip()
        if tt in ("", "n/a"):
            tt = "event"
        if is_baseline(tt):
            continue
        out.setdefault(tt, []).append((onset, dur if dur == dur else 0.0))  # NaN -> 0
    keep = sorted((k for k in out if len(out[k]) >= MIN_EVENTS), key=lambda k: -len(out[k]))
    return {k: out[k] for k in keep[:MAX_CONDITIONS]}


def _gam(t):
    """AFNI's GAM impulse response (p=8.6, q=0.547), peak 1."""
    import numpy as np

    t = np.clip(t, 0, None)
    return (t / (8.6 * 0.547)) ** 8.6 * np.exp(8.6 - t / 0.547)


def sinusoid_regressors(
    blocks: list[tuple[float, float]], freq_hz: float, tr: float, nt: int, dt: float = 0.05
):
    """Boxcar, sine and cosine of ``freq_hz`` inside each (onset, duration) block, each
    convolved with GAM and sampled at the volume times: a phase-free model of a stimulus
    whose drive oscillates (ds004645: checkerboard contrast at 0.05 Hz for 240 s)."""
    import numpy as np

    t = np.arange(0, nt * tr + 40, dt)
    box = np.zeros_like(t)
    ph = np.zeros_like(t)
    for on, dur in blocks:
        inside = (t >= on) & (t < on + dur)
        box[inside] = 1.0
        ph[inside] = 2 * np.pi * freq_hz * (t[inside] - on)
    h = _gam(np.arange(0, 30, dt))
    out = {}
    for name, w in (("block", box), ("sin", box * np.sin(ph)), ("cos", box * np.cos(ph))):
        y = np.convolve(w, h)[: t.size] * dt
        out[name] = np.interp(np.arange(nt) * tr, t, y)
    return out


def _label(tt: str, i: int) -> str:
    safe = "".join(c if c.isalnum() else "_" for c in tt)[:24].strip("_")
    return safe or f"c{i}"


def _stim_args(conds: dict[str, list[tuple[float, float]]], tdir: Path) -> list[str]:
    args = ["-num_stimts", str(len(conds))]
    for i, (tt, ev) in enumerate(conds.items(), 1):
        durs = {round(d, 3) for _, d in ev}
        f = tdir / f"c{i:02d}.1D"
        if len(durs) == 1:
            d = durs.pop()
            f.write_text(" ".join(f"{o:.3f}" for o, _ in ev) + "\n")
            model = f"BLOCK({d:g},1)" if d >= 0.1 else "GAM"
            args += ["-stim_times", str(i), str(f), model]
        else:  # varying durations: married onset:duration, amplitude 1 per event
            f.write_text(" ".join(f"{o:.3f}:{d:.3f}" for o, d in ev) + "\n")
            args += ["-stim_times_AM1", str(i), str(f), "dmBLOCK(1)"]  # AM1 reads the :dur
        args += ["-stim_label", str(i), _label(tt, i)]
    return args


def write_kept_events(conds: dict[str, list[tuple[float, float]]], path: Path) -> None:
    """The modelled events as a plain BIDS TSV, trial types renamed to AFNI's stim labels
    (:func:`_label`) so ffs's bucket labels pair with 3dREMLfit's."""
    rows = ["onset\tduration\ttrial_type"]
    for i, (tt, ev) in enumerate(conds.items(), 1):
        rows += [f"{o:.3f}\t{d:.3f}\t{_label(tt, i)}" for o, d in ev]
    path.write_text("\n".join(rows) + "\n")


def _lowest_and_median(st: dict) -> tuple[float, float]:
    """Lowest r over every scored brick kind, and the median of the kinds' medians."""
    lows = [
        st[k]
        for k in ("coef_min_r", "tstat_min_r", "fstat_min_r", "fstat_full_r")
        if st[k] is not None
    ]
    meds = [
        st[k] for k in ("coef_median_r", "tstat_median_r", "fstat_median_r") if st[k] is not None
    ]
    nan = float("nan")
    return (min(lows) if lows else nan, sorted(meds)[len(meds) // 2] if meds else nan)


class RemlCheck(Check):
    name = "reml"
    description = "GLM: ffs_reml vs 3dREMLfit on the same 3dDeconvolve X matrix"
    needs = [["events"]]
    sampling = "breadth"
    reference = "AFNI 3dREMLfit"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    report = ReportSpec(
        summary="GLM with ARMA(1,1) noise on a task run: ffs_reml against 3dREMLfit. Same "
        "3dDeconvolve design matrix (parity settings; _default is ffs's own noise model), and "
        "_events: ffs building its own design from the same events.",
        tools={},
        timing={"ref": "3dREMLfit", "ffs": "ffs_reml (parity)", "ffs_default": "ffs_reml",
                "ffs_events": "ffs_reml (own design)"},
        references=("ref",),
        metrics=(
            Metric("reference.reml_coef_min_r", "REML betas, lowest r over conditions", better="higher"),
            Metric("reference.reml_tstat_min_r", "REML t, lowest r over conditions", better="higher", line=0.99, headline=True),
            Metric("reference.reml_fstat_full_r", "REML full-model F, r", better="higher"),
            Metric("reference.reml_tstat_dice", "REML |t| > 3.1, lowest Dice", better="higher",
                   note="Overlap of the suprathreshold voxels: the agreement a thresholded map shows."),
            Metric("reference.reml_coef_slope", "REML betas, scale against 3dREMLfit", better="none",
                   line=1.0, note="Median through-origin slope; r alone is blind to scale."),
            Metric("reference.ols_tstat_min_r", "OLS t, lowest r over conditions", better="higher"),
            Metric("reference.a_r", "ARMA a, r with 3dREMLfit", better="higher"),
            Metric("reference.b_r", "ARMA b, r with 3dREMLfit", better="higher"),
            Metric("reference.reml_tstat_min_r_default", "REML t (ffs noise model), lowest r", better="higher"),
            Metric("reference.reml_tstat_min_r_events", "REML t (ffs's own design), lowest r", better="higher",
                   note="ffs_reml -events (SPMG1) against 3dDeconvolve's BLOCK/GAM design: "
                   "design construction and HRF shape included."),
            Metric("reference.reml_tstat_dice_events", "REML |t| > 3.1 (ffs's own design), lowest Dice",
                   better="higher"),
        ),
        speedup=(("ffs", "ref"), ("ffs_default", "ref")),
        difficulty=("reference.n_regressors", "regressors"),
        code=("fastfuncstuff.cli.reml", "fastfuncstuff.benchmark.checks.reml"),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        ev = index.matching(first, ".tsv", suffix="events")
        return (
            [first.rel]
            + [m.rel for m in index.matching(first, ".json")]
            + [m.rel for m in ev[-1:]]  # the most specific events file
        )

    def _model_stim_args(self, model, key, events, image, tr, tdir) -> list[str]:
        import nibabel as nib
        import numpy as np

        if model.get("kind") != "sinusoid":
            raise ValueError(f"unknown curated stimulus model {model.get('kind')!r}")
        freq = float((model.get("freq_hz_subjects") or {}).get(key.get("sub"), model["freq_hz"]))
        with open(events, newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            on, du, _ = event_columns(
                list(reader.fieldnames or []), self.curation.get("events_columns")
            )
            blocks = [(float(r[on]), float(r[du])) for r in reader]
        nt = nib.Nifti1Image.from_filename(str(image)).shape[3]
        regs = sinusoid_regressors(blocks, freq, float(tr), nt)
        args = ["-num_stimts", str(len(regs))]
        for i, (name, y) in enumerate(regs.items(), 1):
            f = tdir / f"{name}.1D"
            np.savetxt(f, y, fmt="%.6f")
            args += ["-stim_file", str(i), str(f), "-stim_label", str(i), f"{name}{freq:g}Hz"]
        return args

    def run(self, key, inputs, work, device):
        image = next(p for rel, p in inputs.items() if rel.endswith((".nii", ".nii.gz")))
        events = next((p for rel, p in inputs.items() if rel.endswith("_events.tsv")), None)
        if events is None:
            raise NotApplicableError("no events file among the inputs")
        meta = self.read_meta(inputs)
        tr = meta.get("RepetitionTime")
        if meta.get("MRAcquisitionType") == "3D" and isinstance(tr, (int, float)) and tr < 0.3:
            # Some 3D sidecars (and headers) carry the per-shot TR; every onset would then
            # fall past the run's end and the design comes out all zeros.
            raise ValueError(
                f"3D run with RepetitionTime {tr} s: the shot TR, not the volume TR; "
                "fix the sidecar (or curated block) before this run can be modelled"
            )
        model = self.curation.get("stimulus_model")
        cols = self.curation.get("events_columns") or {}
        conds = {} if model else _conditions(events, cols)
        if not model and not conds:
            raise NotApplicableError(
                f"no condition with >= {MIN_EVENTS} events in {events.name} (columns "
                f"{event_columns(events.read_text().splitlines()[0].split(chr(9)), cols)}); "
                "set curated events_columns, or exclude_units if it is not a design"
            )
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        tdir = work / "timing"
        tdir.mkdir(exist_ok=True)
        res = UnitResult()
        image, _ = self.trim_noise(image, work, log, res)

        # Frozen inputs: the series as acquired, its mask, the design. Not scaled to percent
        # of the mean: that rewrote the whole run per unit (and per sweep copy) for scores
        # that do not depend on it.
        mean, mask = work / "mean.nii.gz", work / "mask.nii.gz"
        if not self.reuse_prepared(work, mean, mask):
            timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(image)], work, log)
            timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        # Scored only where the series varies: a voxel constant all run (saturated at
        # 4095 on ds001555) has no signal, and both tools' statistics there are noise.
        # max - min, not -stdev: 3dTstat detrends first, leaving float noise on a constant.
        sd, scored = work / "range.nii.gz", work / "scored_mask.nii.gz"
        timed(["3dTstat", "-overwrite", "-max", "-min", "-prefix", str(sd), str(image)],
              work, log)  # fmt: skip
        timed(["3dcalc", "-overwrite", "-a", str(mask), "-b", f"{sd}[0]", "-c", f"{sd}[1]",
               "-expr", "step(a)*step(b-c)", "-prefix", str(scored)], work, log)  # fmt: skip
        if model:
            stim = self._model_stim_args(model, key, events, image, tr, tdir)
        else:
            stim = _stim_args(conds, tdir)
        xmat = work / "X.xmat.1D"
        timed(
            ["3dDeconvolve", "-overwrite",
             # the sidecar TR (curated if wrong), not the header's: MassedEvents' header
             # carries the 3D shot TR too. 3dDeconvolve refuses -force_TR after -input.
             *(["-force_TR", f"{float(tr):g}"] if isinstance(tr, (int, float)) else []),
             "-input", str(image), "-polort", "A", *stim, "-x1D", str(xmat), "-x1D_stop"],
            work, log, timeout_s=600,
        )  # fmt: skip

        ref = work / "ref"
        ref.mkdir(exist_ok=True)
        threads = cpu_threads()
        if self.with_reference:
            t_ref = timed(
                ["3dREMLfit", "-overwrite", "-matrix", str(xmat), "-input", str(image),
                 "-mask", str(mask), "-tout", "-fout", "-nofdr", "-Obuck", str(ref / "ols.nii.gz"),
                 "-Rbuck", str(ref / "reml.nii.gz"), "-Rvar", str(ref / "var.nii.gz")],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))

        # Identical design: AFNI's X fed to ffs. Similar design: ffs builds its own from
        # the same kept events (ffs_events), so design construction is judged too.
        designs = {side: ["-matrix", str(xmat), *extra] for side, extra in FFS_VARIANTS.items()}
        if not model and isinstance(tr, (int, float)):
            kept = work / "events_kept.tsv"
            write_kept_events(conds, kept)
            designs["ffs_events"] = ["-events", str(kept), "-TR", f"{float(tr):g}",
                                     *FFS_EVENTS_ARGS]  # fmt: skip
        for side, design in designs.items():
            out = work / side
            out.mkdir(exist_ok=True)
            t = timed(
                ["ffs_reml", "-input", str(image), *design, "-mask", str(mask),
                 "-tout", "-fout", "-no_guard", "-Obuck", str(out / "ols.nii.gz"),
                 "-Rbuck", str(out / "reml.nii.gz"), "-Rvar", str(out / "var.nii.gz"),
                 "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append((side, device.split(",")[0], t, ffs_threads(device)))

        from ..stages.glm import THRESHOLDS as T

        if self.with_reference:
            for side in designs:
                sfx = "" if side == "ffs" else "_" + side.removeprefix("ffs_")
                out = work / side
                # Paired by label: an -events bucket orders its bricks its own way.
                stats = {
                    b: compare_glm_buckets(ref / f"{b}.nii.gz", out / f"{b}.nii.gz", scored)
                    for b in ("ols", "reml")
                }
                var = compare_bucket_volumes(
                    ref / "var.nii.gz", out / "var.nii.gz", mask_path=scored
                )
                vr = {
                    n: e["r"]
                    for n, e in zip(("a", "b", "lambda", "stdev"), var["per_brick"], strict=False)
                }
                o_min, o_med = _lowest_and_median(stats["ols"])
                r_min, r_med = _lowest_and_median(stats["reml"])
                m = {
                    f"ols_min_r{sfx}": o_min, f"ols_median_r{sfx}": o_med,
                    f"reml_min_r{sfx}": r_min, f"reml_median_r{sfx}": r_med,
                    f"lambda_r{sfx}": vr.get("lambda"), f"stdev_r{sfx}": vr.get("stdev"),
                    f"a_r{sfx}": vr.get("a"), f"b_r{sfx}": vr.get("b"),
                }  # fmt: skip
                if side == "ffs":
                    m["old_gate_pass"] = float(
                        o_min >= T["ols_beta_min_r"]
                        and r_min >= T["reml_beta_min_r"]
                        and (vr.get("lambda") or 0) >= T["reml_lambda_min_r"]
                        and (vr.get("stdev") or 0) >= T["reml_stdev_min_r"]
                    )
                for b, st in stats.items():
                    m |= {f"{b}_{k}{sfx}": v for k, v in st.items()}
                res.metrics.setdefault("reference", {}).update(m)
            res.artifacts += [
                (ref / f, "keep") for f in ("ols.nii.gz", "reml.nii.gz", "var.nii.gz")
            ]
            res.provenance["ref"] = {
                "tool": "3dREMLfit",
                "version": afni_version("3dREMLfit"),
                "design": "3dDeconvolve -polort A -x1D_stop",
            }
        res.metrics.setdefault("reference", {})["n_conditions"] = len(conds) if not model else 1.0
        first_row = next(ln for ln in xmat.read_text().splitlines() if ln and ln[0] != "#")
        res.metrics["reference"]["n_regressors"] = len(first_row.split())

        res.artifacts.append((mean, "regenerable"))
        for d in (work / s for s in designs):
            res.artifacts += [(d / f, "keep") for f in ("ols.nii.gz", "reml.nii.gz", "var.nii.gz")]
        res.artifacts += [(mask, "keep"), (scored, "keep"), (xmat, "keep"), (log, "keep")]
        res.artifacts.append((sd, "regenerable"))
        res.artifacts += [(p, "keep") for p in sorted(tdir.glob("*.1D"))]
        res.provenance["ffs"] = {
            "tool": "ffs_reml", **ffs_version(), "variants": FFS_VARIANTS,
            "events_arm": FFS_EVENTS_ARGS, "device": device,
        }  # fmt: skip
        res.provenance["inputs_prep"] = {
            "scaling": "none (series as acquired); mask = 3dAutomask of the 3dTstat mean",
            "scored": "mask voxels whose series is not constant (3dTstat max > min)",
            "conditions": {k: len(v) for k, v in conds.items()},
            "event_columns": event_columns(events.read_text().splitlines()[0].split("\t"), cols),
            "stimulus_model": model,
        }
        return res
