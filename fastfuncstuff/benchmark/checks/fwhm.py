"""fwhm: ffs_util_fwhm against AFNI 3dFWHMx on real BOLD residuals.

Also provides ``prepare_residuals`` so ``clustsim`` and ``localacf`` share the exact
same frozen-residual preparation without touching ``reml.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..report_spec import Metric, ReportSpec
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
from .reml import MIN_EVENTS, _conditions, _stim_args

MIN_VOLUMES = 20


def prepare_residuals(
    check: Check,
    inputs: dict[str, Path],
    work: Path,
    log: Path,
    res: UnitResult,
    *,
    curation: dict | None = None,
) -> tuple[Path, Path, str]:
    """Produce frozen ``(resid, mask, resid_kind)`` inside ``work``, in one ffs pass.

    ``ffs_util_tproject`` reads the run once (trailing noise volumes dropped by a
    sub-brick selector), automasks it (3dAutomask, bit for
    bit), scales to percent change and projects out the model: the task design that
    ``3dDeconvolve -x1D_stop`` builds when usable events and a TR exist, else
    ``-polort A`` alone. That is the OLS ``3dDeconvolve -errts`` series (max |diff|
    2e-4 at sd 12 on HiHiFaces) for ~9 s instead of ~200 s of 3dTcat + 3dTstat +
    3dAutomask + 3dcalc + 3dDeconvolve + 3dTcat. Both sides of the check read it, so
    the residual route is not part of the comparison.
    """
    import sys

    import nibabel as nib

    image = next(p for rel, p in inputs.items() if rel.endswith((".nii", ".nii.gz")))
    events = next((p for rel, p in inputs.items() if rel.endswith("_events.tsv")), None)
    meta = check.read_meta(inputs)
    tr = meta.get("RepetitionTime")
    if meta.get("MRAcquisitionType") == "3D" and isinstance(tr, (int, float)) and tr < 0.3:
        raise NotApplicableError(f"3D run with shot TR={tr} s")

    k, nt = check.noise_count(image, res)
    n_use = nt - k
    if n_use < MIN_VOLUMES:
        raise NotApplicableError(f"only {n_use} volumes (< {MIN_VOLUMES})")
    if not isinstance(tr, (int, float)) or tr <= 0:
        tr = float(nib.Nifti1Image.from_filename(str(image)).header.get_zooms()[3])

    mask, resid = work / "mask.nii.gz", work / "resid.nii.gz"
    cur = curation if curation is not None else check.curation
    cols = cur.get("events_columns") or {}
    model = cur.get("stimulus_model")
    conds = _conditions(events, cols) if (events is not None and not model) else {}
    design: list[str] = []
    if conds:
        tdir = work / "timing"
        tdir.mkdir(exist_ok=True)
        xmat = work / "X.xmat.1D"
        timed(
            ["3dDeconvolve", "-nodata", str(n_use), f"{float(tr):g}", "-polort", "A",
             *_stim_args(conds, tdir), "-x1D", str(xmat), "-x1D_stop"],
            work, log, timeout_s=600,
        )  # fmt: skip
        design = ["-ortvec", str(xmat), "design"]
        res.artifacts += [(p, "keep") for p in sorted(tdir.glob("*.1D"))]
        res.artifacts.append((xmat, "keep"))
        resid_kind = "task_errts"
    else:
        resid_kind = "rest_polort"
    try:
        timed(
            [sys.executable, "-m", "fastfuncstuff.cli.util_tproject",
             "-input", f"{image}[0..{n_use - 1}]", "-tr", f"{float(tr):g}",
             "-automask", "-save_mask", str(mask), "-scale", "-polort", "auto", *design,
             "-device", "cpu", "-prefix", str(resid), "-quiet"],
            work, log, timeout_s=600,
        )  # fmt: skip
    except RuntimeError as e:
        # A derived series (VASO CBV, ds004539) has no signal baseline: automask and percent
        # scaling assume raw EPI, and smoothness of such a series is not what is benchmarked.
        if "no positive baseline" in str(e):
            raise NotApplicableError("input has no positive baseline (a derived series)") from e
        raise
    res.provenance["residuals"] = {
        "tool": "ffs_util_tproject", "kind": resid_kind, "volumes": n_use,
        "model": "3dDeconvolve -x1D_stop design + polort A" if conds else "polort A",
    }  # fmt: skip
    res.artifacts += [(resid, "regenerable"), (mask, "keep")]
    return resid, mask, resid_kind


def _numeric_lines(text: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("#", "+", "*", "$")):
            continue
        parts = s.split()
        if len(parts) != 4:
            continue
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    return rows


def parse_fwhmx_stdout(text: str) -> dict[str, float]:
    """Parse classic FWHM and ACF rows printed by ``3dFWHMx -ShowMeClassicFWHM -acf NULL``."""
    rows = _numeric_lines(text)
    if len(rows) < 2:
        raise ValueError(f"expected >=2 numeric lines from 3dFWHMx, got {len(rows)}: {text!r}")
    classic, acf = rows[-2], rows[-1]
    return {
        "classic_x": classic[0],
        "classic_y": classic[1],
        "classic_z": classic[2],
        "classic_fwhm": classic[3],
        "a": acf[0],
        "b": acf[1],
        "c": acf[2],
        "fwhm": acf[3],
    }


def parse_acf1d(path: Path) -> tuple[float, float, float, float]:
    """Parse the data row written by ``ffs_util_fwhm -acf1D`` (``a b c FWHM``)."""
    rows = _numeric_lines(path.read_text())
    if not rows:
        raise ValueError(f"no numeric ACF row in {path}")
    a, b, c, fwhm = rows[-1]
    return a, b, c, fwhm


def _rel_diff(a: float, b: float) -> float | None:
    if not (np.isfinite(a) and np.isfinite(b)) or abs(b) < 1e-12:
        return None
    return float(abs(a - b) / abs(b))


class FwhmCheck(Check):
    name = "fwhm"
    description = (
        "Spatial smoothness: ffs_util_fwhm vs 3dFWHMx (-acf + classic FWHM) on real residuals"
    )
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dFWHMx"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    report = ReportSpec(
        summary="Overall mixed-ACF and Forman smoothness on frozen BOLD residuals: "
        "ffs_util_fwhm against AFNI 3dFWHMx.",
        tools={"ref": "3dFWHMx", "ffs": "ffs_util_fwhm"},
        timing={"ref": "3dFWHMx", "ffs": "ffs_util_fwhm"},
        references=("ref",),
        metrics=(
            Metric("reference.acf_fwhm_rel_diff", "ACF FWHM relative difference vs 3dFWHMx",
                   better="lower", line=0.05, line_label="5%", headline=True),
            Metric("reference.acf_a_abs_diff", "ACF Gaussian weight a, |Δ| vs 3dFWHMx",
                   better="lower", line=0.05, line_label="0.05"),
            Metric("reference.acf_b_rel_diff", "ACF Gaussian σ b, relative diff vs 3dFWHMx",
                   better="lower", line=0.05, line_label="5%"),
            Metric("reference.acf_c_rel_diff", "ACF exponential c, relative diff vs 3dFWHMx",
                   better="lower", line=0.05, line_label="5%"),
            Metric("reference.classic_fwhm_rel_diff", "Classic Forman FWHM relative diff vs 3dFWHMx",
                   better="lower", line=0.05, line_label="5%"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_mask_voxels", "masked voxels"),
        # ebb52d61: CPU passes 2.4x faster; older runs time the old code (same numbers)
        since="ebb52d61",
        code=("fastfuncstuff.cli.util_fwhm", "fastfuncstuff.stats.fwhmx", "fastfuncstuff.benchmark.checks.fwhm"),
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

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        resid, mask, resid_kind = prepare_residuals(self, inputs, work, log, res)
        m_arr = np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj) > 0
        n_mask = int(m_arr.sum())
        if n_mask < 100:
            raise NotApplicableError(f"mask too small ({n_mask} voxels)")

        threads = cpu_threads()
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)

        ref_parsed: dict[str, float] | None = None
        if self.with_reference:
            ref_log = ref_dir / "fwhmx.txt"
            t_ref = timed(
                [
                    "3dFWHMx", "-overwrite", "-mask", str(mask),
                    "-ShowMeClassicFWHM", "-acf", "NULL", "-input", str(resid),
                ],
                work, ref_log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            ref_parsed = parse_fwhmx_stdout(ref_log.read_text())
            res.artifacts.append((ref_log, "keep"))
            res.provenance["ref"] = {"tool": "3dFWHMx", "version": afni_version("3dFWHMx")}

        ffs_log = ffs_dir / "fwhm.txt"
        acf1d = ffs_dir / "acf.1D"
        t_ffs = timed(
            [
                "ffs_util_fwhm", "-input", str(resid), "-mask", str(mask),
                "-acf1D", str(acf1d), "-device", device,
            ],
            work, ffs_log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        a_f, b_f, c_f, fwhm_f = parse_acf1d(acf1d)
        ffs_rows = _numeric_lines(ffs_log.read_text())
        classic_f = ffs_rows[-2][3] if len(ffs_rows) >= 2 else float("nan")
        res.artifacts += [(acf1d, "keep"), (ffs_log, "keep"), (log, "keep")]

        metrics: dict[str, float | None] = {
            "acf_a_ffs": a_f,
            "acf_b_ffs": b_f,
            "acf_c_ffs": c_f,
            "acf_fwhm_ffs": fwhm_f,
            "n_mask_voxels": float(n_mask),
            "is_task_resid": float(resid_kind == "task_errts"),
            "min_events_gate": float(MIN_EVENTS),
        }
        if ref_parsed is not None:
            metrics.update(
                {
                    "acf_a_ref": ref_parsed["a"],
                    "acf_b_ref": ref_parsed["b"],
                    "acf_c_ref": ref_parsed["c"],
                    "acf_fwhm_ref": ref_parsed["fwhm"],
                    "acf_a_abs_diff": float(abs(a_f - ref_parsed["a"])),
                    "acf_b_rel_diff": _rel_diff(b_f, ref_parsed["b"]),
                    "acf_c_rel_diff": _rel_diff(c_f, ref_parsed["c"]),
                    "acf_fwhm_rel_diff": _rel_diff(fwhm_f, ref_parsed["fwhm"]),
                    "classic_fwhm_rel_diff": _rel_diff(classic_f, ref_parsed["classic_fwhm"]),
                }
            )
        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {
            "tool": "ffs_util_fwhm",
            **ffs_version(),
            "device": device,
            "resid_kind": resid_kind,
        }
        return res
