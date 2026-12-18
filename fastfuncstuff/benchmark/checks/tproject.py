"""tproject: ffs_util_tproject against AFNI 3dTproject on real runs.

Both tools read the same run (trailing noise volumes dropped by a sub-brick selector),
the same 3dAutomask mask, the same TR, and the same recipe: per-run Legendre drift at
AFNI's automatic degree (1 + floor(run_seconds / 150)) plus a 0.01-0.1 Hz passband --
the resting-state cleaning most pipelines run. The passband is where the two
implementations differ most (3dTproject projects sines and cosines; ffs zeros FFT bins
of an uncensored run and projects the band-filtered drift, an exact identity), so it is
the part worth testing across every acquisition.

Parity is judged with ``-recipe afni`` (3dTproject's damped pseudo-inverse); the default
exact projection is the one timed, and its agreement is kept as ``*_exact``: at polort >= 5
on long runs AFNI leaves drift in that the exact projection removes, so there the default
differs from 3dTproject on purpose.
"""

from __future__ import annotations

import math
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
    timed_cached,
)

PASSBAND = (0.01, 0.1)
MIN_VOLUMES = 40
CHUNK = 20_000  # voxels per block when comparing outputs, to bound host memory


def voxel_agreement(ref: np.ndarray, ffs: np.ndarray) -> dict[str, float]:
    """Per-voxel r and differences between two ``(V, T)`` residual sets.

    The scale is each voxel's reference standard deviation, so a 9.4 T run in raw
    scanner units and a scaled 3 T run are judged alike. Voxels the reference leaves
    constant (sd 0) are left out.
    """
    rs, worst, ratios = [], 0.0, []
    for a0 in range(0, ref.shape[0], CHUNK):
        a = ref[a0 : a0 + CHUNK].astype(np.float64)
        b = ffs[a0 : a0 + CHUNK].astype(np.float64)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        sa, sb = np.sqrt((a * a).mean(1)), np.sqrt((b * b).mean(1))
        ok = sa > 0
        if not ok.any():
            continue
        a, b, sa, sb = a[ok], b[ok], sa[ok], sb[ok]
        rs.append((a * b).mean(1) / np.maximum(sa * sb, 1e-30))
        worst = max(worst, float((np.abs(a - b).max(1) / sa).max()))
        ratios.append(sb / sa)
    if not rs:
        raise NotApplicableError("reference residuals are constant everywhere")
    r, ratio = np.concatenate(rs), np.concatenate(ratios)
    return {
        "voxel_r_median": float(np.median(r)),
        "voxel_r_p01": float(np.percentile(r, 1)),
        "voxel_r_min": float(r.min()),
        "max_abs_diff_rel": worst,
        "sd_ratio_median": float(np.median(ratio)),
    }


class TprojectCheck(Check):
    name = "tproject"
    description = "Nuisance projection (polort + passband): ffs_util_tproject vs 3dTproject"
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dTproject"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    timeout_s = 3600.0
    # What is projected besides the drift: the bench's resting-state recipe by default;
    # ffs_demo turns the passband off and adds the six motion parameters (3dvolreg, shared).
    passband: tuple[float, float] | None = PASSBAND
    motion: bool = False
    report = ReportSpec(
        summary="Per-run drift (polort A) and a 0.01-0.1 Hz passband projected out of a "
        "real run: ffs_util_tproject against AFNI 3dTproject, same mask and input.",
        tools={"ref": "3dTproject", "ffs": "ffs_util_tproject"},
        timing={"ref": "3dTproject", "ffs": "ffs_util_tproject"},
        references=("ref",),
        metrics=(
            Metric("reference.voxel_r_p01", "Voxel r with 3dTproject, 1st percentile",
                   better="higher", line=0.999, line_label="0.999", headline=True),
            Metric("reference.voxel_r_median", "Voxel r with 3dTproject, median",
                   better="higher"),
            # No line: on unscaled runs float32 rounding against a large mean reaches a
            # few % of sd in the quietest voxels (8% at r 0.99999 on TASKFORCE rest).
            Metric("reference.max_abs_diff_rel", "Max |Δ| / voxel sd", better="lower"),
            Metric("reference.sd_ratio_median", "Residual sd, ffs / 3dTproject (median)"),
            Metric("reference.voxel_r_p01_exact",
                   "Default (exact projection): voxel r with 3dTproject, 1st percentile",
                   better="higher"),
            Metric("reference.sd_ratio_median_exact",
                   "Default (exact projection): residual sd, ffs / 3dTproject (median)"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_voxel_trs", "masked voxels x TRs"),
        code=("fastfuncstuff.cli.util_tproject", "fastfuncstuff.connectivity.prep",
              "fastfuncstuff.benchmark.checks.tproject"),
        since="c30fac3e",  # parity on -recipe afni; older runs compared the exact default
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        return [first.rel] + [m.rel for m in index.matching(first, ".json")]

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        image = next(p for rel, p in inputs.items() if rel.endswith((".nii", ".nii.gz")))
        meta = self.read_meta(inputs)
        tr = meta.get("RepetitionTime")
        if not isinstance(tr, (int, float)) or tr <= 0:
            tr = float(nib.Nifti1Image.from_filename(str(image)).header.get_zooms()[3])
        if meta.get("MRAcquisitionType") == "3D" and tr < 0.3:
            raise NotApplicableError(f"3D run with shot TR={tr} s")
        k, nt = self.noise_count(image, res)
        n_use = nt - k
        if n_use < MIN_VOLUMES:
            raise NotApplicableError(f"only {n_use} volumes (< {MIN_VOLUMES})")
        src = f"{image}[0..{n_use - 1}]"
        polort = 1 + math.floor(n_use * tr / 150.0)

        mean, mask = work / "mean.nii.gz", work / "mask.nii.gz"
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), src], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        m_arr = np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj) > 0
        n_mask = int(m_arr.sum())
        if n_mask < 200:
            raise NotApplicableError(f"mask too small ({n_mask} voxels)")
        res.artifacts += [(mean, "regenerable"), (mask, "keep")]

        band_flag = (
            ["-passband", f"{self.passband[0]:g}", f"{self.passband[1]:g}"] if self.passband else []
        )
        ort_ref: list[str] = []
        ort_ffs: list[str] = []
        if self.motion:  # one set of motion estimates, shared and untimed
            mot = work / "motion.1D"
            timed(["3dvolreg", "-overwrite", "-base", "0", "-1Dfile", str(mot),
                   "-prefix", "NULL", src], work, log)  # fmt: skip
            ort_ref, ort_ffs = ["-ort", str(mot)], ["-ortvec", str(mot), "motion"]
            res.artifacts.append((mot, "keep"))
        threads = cpu_threads()
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)
        ref_out, ffs_out = ref_dir / "clean.nii.gz", ffs_dir / "clean.nii.gz"
        if self.with_reference:
            t_ref = timed_cached(
                ["3dTproject", "-overwrite", "-input", src, "-mask", str(mask),
                 "-TR", f"{tr:g}", "-polort", str(polort), *band_flag, *ort_ref,
                 "-prefix", str(ref_out)],
                ref_dir / "fit.timing.json", [ref_out], work, log,
                timeout_s=self.timeout_s, env={"OMP_NUM_THREADS": str(threads)},
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            res.artifacts += [(ref_out, "regenerable"), (ref_dir / "fit.timing.json", "keep")]
            res.provenance["ref"] = {"tool": "3dTproject", "version": afni_version("3dTproject")}

        t_ffs = timed(
            ["ffs_util_tproject", "-input", src,
             "-mask", str(mask), "-tr", f"{tr:g}", "-polort", str(polort),
             *band_flag, *ort_ffs, "-prefix", str(ffs_out), "-device", device, "-quiet"],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        res.artifacts += [(ffs_out, "regenerable"), (log, "keep")]
        afni_out = ffs_dir / "clean_afni.nii.gz"
        if self.with_reference:  # the parity arm: 3dTproject's own (damped) arithmetic
            timed(
                ["ffs_util_tproject", "-input", src,
                 "-mask", str(mask), "-tr", f"{tr:g}", "-polort", str(polort),
                 *band_flag, *ort_ffs, "-recipe", "afni", "-prefix", str(afni_out),
                 "-device", device, "-quiet"],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.artifacts.append((afni_out, "regenerable"))

        metrics: dict[str, float | None] = {
            "n_mask_voxels": float(n_mask),
            "nt": float(n_use),
            "n_voxel_trs": float(n_mask * n_use),
            "polort": float(polort),
            "tr": float(tr),
        }
        if self.with_reference:
            flat = m_arr.reshape(-1, order="F")

            def rows(p: Path) -> np.ndarray:
                img = nib.Nifti1Image.from_filename(str(p))
                arr = np.asarray(img.dataobj, dtype=np.float32)
                return arr.reshape(-1, arr.shape[-1], order="F")[flat]

            ref_rows = rows(ref_out)
            metrics.update(voxel_agreement(ref_rows, rows(afni_out)))
            exact = voxel_agreement(ref_rows, rows(ffs_out))
            metrics.update({f"{k}_exact": v for k, v in exact.items()})
        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {
            "tool": "ffs_util_tproject", **ffs_version(), "device": device,
            "polort": polort, "passband": list(self.passband or ()), "motion": self.motion,
            "parity_recipe": "afni",
        }  # fmt: skip
        return res
