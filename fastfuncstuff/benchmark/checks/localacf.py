"""localacf: ffs_util_localstat (-stat ACF) against AFNI 3dLocalACF on real residuals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..report_spec import Metric, ReportSpec
from ..validation import _pearson_r
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    afni_version,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
    timed_cached,
)
from .fwhm import prepare_residuals

MAX_MASK_VOXELS = 400_000  # guard CPU 3dLocalACF against ultra-high-res whole-brain runs
MAX_TIMEPOINTS = 120
MIN_TIMEPOINTS = 39  # 3dLocalACF.c refuses shorter series (ERROR_exit at nt < 39)
NBHD = "SPHERE(-6.5)"
BRICK_NAMES = ("a", "b", "c", "fwhm", "fwqm")


class LocalAcfCheck(Check):
    name = "localacf"
    description = "Local spatial ACF maps: ffs_util_localstat vs 3dLocalACF on real residuals"
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dLocalACF"
    ffs_only_ok = True
    timeout_s = 3600.0
    report = ReportSpec(
        summary="Per-voxel mixed-ACF parameters (a, b, c, FWHM, FWQM) inside a spherical "
        "neighborhood: ffs_util_localstat against AFNI 3dLocalACF.",
        tools={"ref": "3dLocalACF", "ffs": "ffs_util_localstat"},
        timing={"ref": "3dLocalACF", "ffs": "ffs_util_localstat"},
        references=("ref",),
        metrics=(
            Metric("reference.fwhm_r", "Local FWHM map, r with 3dLocalACF",
                   better="higher", line=0.95, line_label="0.95"),
            Metric("reference.fwhm_med_abs_diff_mm", "Local FWHM |Δ| median (mm)",
                   better="lower", line=0.25, line_label="0.25 mm"),
            Metric("reference.a_r", "Local ACF a map, r with 3dLocalACF", better="higher"),
            Metric("reference.c_r", "Local ACF c map, r with 3dLocalACF", better="higher"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_mask_voxels", "masked voxels"),
        code=("fastfuncstuff.cli.util_localstat", "fastfuncstuff.stats.localstat", "fastfuncstuff.benchmark.checks.localacf"),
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
        if n_mask < 200:
            raise NotApplicableError(f"mask too small ({n_mask} voxels)")
        if n_mask > MAX_MASK_VOXELS:
            raise NotApplicableError(f"mask {n_mask} voxels > {MAX_MASK_VOXELS} cap for 3dLocalACF")

        nt = int(nib.Nifti1Image.from_filename(str(resid)).shape[3])
        if self.with_reference and nt < MIN_TIMEPOINTS:
            raise NotApplicableError(
                f"{nt} residual volumes < {MIN_TIMEPOINTS} (3dLocalACF minimum)"
            )
        if nt > MAX_TIMEPOINTS:
            resid_sub = work / f"resid_{MAX_TIMEPOINTS}.nii.gz"
            timed(
                [
                    "3dTcat",
                    "-overwrite",
                    "-prefix",
                    str(resid_sub),
                    f"{resid}[0..{MAX_TIMEPOINTS - 1}]",
                ],
                work,
                log,
            )
            res.artifacts.append((resid_sub, "regenerable"))
            resid = resid_sub

        threads = cpu_threads()
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)
        ref_out, ffs_out = ref_dir / "lacf.nii.gz", ffs_dir / "lacf.nii.gz"

        if self.with_reference:
            t_ref = timed_cached(
                ["3dLocalACF", "-nbhd", NBHD, "-mask", str(mask), "-input", str(resid), "-prefix", str(ref_out)],
                ref_dir / "fit.timing.json", [ref_out], work, log,
                timeout_s=self.timeout_s, env={"OMP_NUM_THREADS": str(threads)},
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            res.artifacts += [(ref_out, "regenerable"), (ref_dir / "fit.timing.json", "keep")]
            res.provenance["ref"] = {
                "tool": "3dLocalACF",
                "version": afni_version("3dLocalACF"),
                "nbhd": NBHD,
            }

        t_ffs = timed(
            ["ffs_util_localstat", "-stat", "ACF", "-nbhd", NBHD, "-mask", str(mask),
             "-input", str(resid), "-prefix", str(ffs_out), "-device", device],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        res.artifacts += [(ffs_out, "regenerable"), (log, "keep")]

        metrics: dict[str, float | None] = {
            "n_mask_voxels": float(n_mask),
            "nt": float(min(nt, MAX_TIMEPOINTS)),
        }
        if self.with_reference:
            ra = np.squeeze(
                np.asarray(nib.Nifti1Image.from_filename(str(ref_out)).dataobj, dtype=np.float64)
            )
            fa = np.squeeze(
                np.asarray(nib.Nifti1Image.from_filename(str(ffs_out)).dataobj, dtype=np.float64)
            )
            for idx, bname in enumerate(BRICK_NAMES):
                if idx >= ra.shape[3] or idx >= fa.shape[3]:
                    continue
                rv, fv = ra[..., idx][m_arr], fa[..., idx][m_arr]
                valid = np.isfinite(rv) & np.isfinite(fv)
                metrics[f"{bname}_r"] = (
                    _pearson_r(rv[valid], fv[valid]) if valid.sum() >= 10 else None
                )
                if bname == "fwhm" and valid.any():
                    metrics["fwhm_med_abs_diff_mm"] = float(
                        np.median(np.abs(fv[valid] - rv[valid]))
                    )

        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {
            "tool": "ffs_util_localstat",
            **ffs_version(),
            "device": device,
            "nbhd": NBHD,
            "resid_kind": resid_kind,
        }
        return res
