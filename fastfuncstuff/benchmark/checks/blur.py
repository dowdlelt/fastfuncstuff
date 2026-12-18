"""Spatial blur check: ffs_util_blur against 3dmerge -1blur_fwhm and 3dBlurInMask.

AFNI keeps blurring as its own step (afni_proc's blur block), so the blur is judged on
its own: the whole-grid Gaussian against 3dmerge, and diffusion inside the run's
automask against 3dBlurInMask. Both ffs blurs are ports of the AFNI arithmetic, so the
judge is the worst voxel's difference relative to the reference's range -- float32
rounding is ~1e-7 of it, and anything near 1e-4 is a different blur.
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
    timed,
    timed_cached,
)

FWHM_GRID = 4.0  # afni_proc's default blur size
FWHM_MASK = 6.0
MIN_VOLUMES = 20


def _agreement(ref: Path, ffs: Path) -> dict[str, float]:
    """Worst |ffs - ref| over the reference's range, and r over the nonzero voxels,
    read one slab of volumes at a time."""
    import nibabel as nib

    a_img = nib.Nifti1Image.from_filename(str(ref))
    f_img = nib.Nifti1Image.from_filename(str(ffs))
    nt = a_img.shape[3] if len(a_img.shape) > 3 else 1
    worst = rng = 0.0
    sab = saa = sbb = 0.0
    for t0 in range(0, nt, 64):
        sl = (..., slice(t0, min(t0 + 64, nt))) if nt > 1 else (...,)
        a = np.asarray(a_img.dataobj[sl], dtype=np.float64)
        b = np.asarray(f_img.dataobj[sl], dtype=np.float64)
        worst = max(worst, float(np.abs(a - b).max()))
        rng = max(rng, float(np.abs(a).max()))
        nz = a != 0
        da, db = a[nz] - a[nz].mean(), b[nz] - b[nz].mean()
        sab, saa, sbb = sab + (da * db).sum(), saa + (da * da).sum(), sbb + (db * db).sum()
    return {
        "max_abs_diff_rel": worst / max(rng, 1e-30),
        "r": sab / max(np.sqrt(saa * sbb), 1e-30),
    }


class BlurCheck(Check):
    name = "blur"
    description = "Spatial blur: ffs_util_blur vs 3dmerge -1blur_fwhm and 3dBlurInMask"
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dmerge / 3dBlurInMask"
    ffs_only_ok = False
    timeout_s = 3600.0
    report = ReportSpec(
        summary=f"A real run blurred {FWHM_GRID:g} mm over the whole grid (3dmerge "
        f"-1blur_fwhm) and {FWHM_MASK:g} mm inside its automask (3dBlurInMask), against "
        "ffs_util_blur on the same input and mask.",
        tools={"ref": "3dmerge", "ffs": "ffs_util_blur"},
        timing={
            "ref": "3dmerge -1blur_fwhm",
            "ffs": "ffs_util_blur",
            "ref_mask": "3dBlurInMask",
            "ffs_mask": "ffs_util_blur -mask",
        },
        references=("ref", "ref_mask"),
        metrics=(
            Metric("reference.grid_max_abs_diff_rel", "Whole grid: max |Δ| / range, vs 3dmerge",
                   better="lower", line=1e-5, line_label="1e-5", headline=True),
            Metric("reference.mask_max_abs_diff_rel",
                   "In mask: max |Δ| / range, vs 3dBlurInMask", better="lower", line=1e-5,
                   line_label="1e-5"),
            Metric("reference.grid_r", "Whole grid: r with 3dmerge", better="higher"),
            Metric("reference.mask_r", "In mask: r with 3dBlurInMask", better="higher"),
        ),
        speedup=(("ffs", "ref"), ("ffs_mask", "ref_mask")),
        difficulty=("reference.n_voxel_trs", "voxels x TRs"),
        code=("fastfuncstuff.cli.util_blur", "fastfuncstuff.processing.blur",
              "fastfuncstuff.benchmark.checks.blur"),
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
        k, nt = self.noise_count(image, res)
        n_use = nt - k
        if n_use < MIN_VOLUMES:
            raise NotApplicableError(f"only {n_use} volumes (< {MIN_VOLUMES})")
        # Float input, shared and untimed: afni_proc's blur block reads volreg's float
        # output, and on integer input 3dmerge rounds its blur back to integers before
        # -datum float (2e-4 of the range on a 7T run, all of it AFNI's rounding).
        src = str(work / "input_float.nii")
        timed(["3dcalc", "-overwrite", "-a", f"{image}[0..{n_use - 1}]", "-expr", "a",
               "-datum", "float", "-prefix", src], work, log)  # fmt: skip
        res.artifacts.append((Path(src), "regenerable"))
        mean, mask = work / "mean.nii.gz", work / "mask.nii.gz"
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), src], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        res.artifacts += [(mean, "regenerable"), (mask, "keep")]
        shape = nib.Nifti1Image.from_filename(str(mean)).shape[:3]

        threads = cpu_threads()
        dev = device.split(",")[0]
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)
        r_grid, r_mask = ref_dir / "grid.nii.gz", ref_dir / "mask.nii.gz"
        f_grid, f_mask = ffs_dir / "grid.nii.gz", ffs_dir / "mask.nii.gz"
        env = {"OMP_NUM_THREADS": str(threads)}
        if self.with_reference:
            t = timed_cached(["3dmerge", "-overwrite", "-1blur_fwhm", f"{FWHM_GRID:g}", "-doall",
                              "-prefix", str(r_grid), src],
                             ref_dir / "grid.timing.json", [r_grid], work, log,
                             timeout_s=self.timeout_s, env=env)  # fmt: skip
            res.timings.append(("ref", "cpu", t, threads))
            t = timed_cached(["3dBlurInMask", "-overwrite", "-float", "-input", src, "-mask",
                              str(mask), "-FWHM", f"{FWHM_MASK:g}", "-prefix", str(r_mask)],
                             ref_dir / "mask.timing.json", [r_mask], work, log,
                             timeout_s=self.timeout_s, env=env)  # fmt: skip
            res.timings.append(("ref_mask", "cpu", t, threads))
            res.artifacts += [(r_grid, "regenerable"), (r_mask, "regenerable"),
                              (ref_dir / "grid.timing.json", "keep"),
                              (ref_dir / "mask.timing.json", "keep")]  # fmt: skip
            res.provenance["ref"] = {"tool": "3dmerge, 3dBlurInMask",
                                     "version": afni_version("3dmerge")}  # fmt: skip

        t = timed(["ffs_util_blur", "-input", src, "-fwhm", f"{FWHM_GRID:g}", "-prefix",
                   str(f_grid), "-device", device, "-quiet"], work, log,
                  timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs", dev, t, ffs_threads(device)))
        t = timed(["ffs_util_blur", "-input", src, "-fwhm", f"{FWHM_MASK:g}", "-mask",
                   str(mask), "-prefix", str(f_mask), "-device", device, "-quiet"], work, log,
                  timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs_mask", dev, t, ffs_threads(device)))
        res.artifacts += [(f_grid, "regenerable"), (f_mask, "regenerable"), (log, "keep")]

        metrics: dict[str, float | None] = {
            "nt": float(n_use),
            "n_voxel_trs": float(np.prod(shape) * n_use),
        }
        if self.with_reference:
            for side, (a, b) in (("grid", (r_grid, f_grid)), ("mask", (r_mask, f_mask))):
                for k_, v in _agreement(a, b).items():
                    metrics[f"{side}_{k_}"] = v
        res.metrics["reference"] = metrics
        return res
