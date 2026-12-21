"""outcount: ffs_util_outcount against AFNI 3dToutcount on real runs.

afni_proc's recipe: outlier voxels per volume inside each tool's own automask, after an L1
fit of Legendre drift at AFNI's automatic degree. Both solve the same linear program, so the
counts themselves are compared, volume by volume, with the volumes a 10% censor would drop.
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

MIN_VOLUMES = 40
CENSOR = 0.1  # afni_proc's usual -regress_censor_outliers range is 0.05-0.1


def count_agreement(ref: np.ndarray, ffs: np.ndarray) -> dict[str, float]:
    """Two outlier-fraction series (one value per volume)."""
    if ref.shape != ffs.shape:
        raise ValueError(f"{ref.shape[0]} volumes from the reference, {ffs.shape[0]} from ffs")
    d = np.abs(ref - ffs)
    flat = ref.std() == 0 or ffs.std() == 0
    return {
        "fraction_max_abs_diff": float(d.max()),
        "fraction_median_abs_diff": float(np.median(d)),
        "volumes_equal": float((d == 0).mean()),
        "fraction_r": float("nan") if flat else float(np.corrcoef(ref, ffs)[0, 1]),
        "censored_differently": float(((ref > CENSOR) != (ffs > CENSOR)).sum()),
    }


class OutcountCheck(Check):
    name = "outcount"
    description = "Outlier voxels per volume: ffs_util_outcount vs 3dToutcount"
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dToutcount"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    timeout_s = 3600.0
    report = ReportSpec(
        summary="Fraction of brain voxels that are outliers in each volume of a real run, "
        "after an L1 drift fit: ffs_util_outcount against AFNI 3dToutcount.",
        tools={"ref": "3dToutcount", "ffs": "ffs_util_outcount"},
        timing={"ref": "3dToutcount", "ffs": "ffs_util_outcount"},
        references=("ref",),
        metrics=(
            Metric("reference.fraction_max_abs_diff",
                   "Outlier fraction, largest difference over volumes", log=True,
                   note="Both write five decimals, so 0 means the same number in every volume."),
            Metric("reference.volumes_equal", "Volumes with the same outlier fraction",
                   better="higher"),
            Metric("reference.censored_differently",
                   "Volumes a 10% censor would drop in one tool only"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.nt", "volumes"),
        code=("fastfuncstuff.cli.util_outcount", "fastfuncstuff.benchmark.checks.outcount"),
        info=(("reference.fraction_max_abs_diff", "", ""),),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        return [first.rel] + [m.rel for m in index.matching(first, ".json")]

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        ref_dir, ffs_dir = work / "ref", work / "ffs"
        for d in (ref_dir, ffs_dir):
            d.mkdir(parents=True, exist_ok=True)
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

        ref_out, ffs_out = ref_dir / "outcount.1D", ffs_dir / "outcount.1D"
        if self.with_reference:
            threads = cpu_threads()
            t_ref = timed_cached(
                ["bash", "-c", '3dToutcount -automask -fraction -legendre -polort "$1" "$2" > "$3"',
                 "3dToutcount", str(polort), src, str(ref_out)],
                ref_dir / "count.timing.json", [ref_out], work, log,
                timeout_s=self.timeout_s, env={"OMP_NUM_THREADS": str(threads)},
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            res.artifacts += [(ref_out, "keep"), (ref_dir / "count.timing.json", "keep")]
            res.provenance["ref"] = {"tool": "3dToutcount", "version": afni_version("3dToutcount")}
        t_ffs = timed(
            ["ffs_util_outcount", "-input", src, "-outlier_polort", str(polort),
             "-prefix", str(ffs_out), "-device", device, "-quiet"],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        res.artifacts += [(ffs_out, "keep"), (log, "keep")]

        metrics: dict[str, float | None] = {
            "nt": float(n_use), "polort": float(polort), "tr": float(tr),
        }  # fmt: skip
        if self.with_reference:
            metrics.update(count_agreement(np.loadtxt(ref_out), np.loadtxt(ffs_out)))
        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {
            "tool": "ffs_util_outcount", **ffs_version(), "device": device, "polort": polort,
        }  # fmt: skip
        return res
