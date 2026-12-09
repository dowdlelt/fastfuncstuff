"""clustsim: ffs_clustsim against AFNI 3dClustSim on real BOLD brain masks and ACFs.

Reuses ``prepare_residuals`` from ``fwhm`` to obtain a realistic residual series and
empirical ``(a, b, c)`` ACF parameters once, then runs both simulators on the exact same
``mask`` and ``(a, b, c)``. Also exports ``compare_clustsim_tables`` for ``group.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ...stats.clustsim import ClustSimTable, parse_clustsim_niml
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
from .fwhm import parse_fwhmx_stdout, prepare_residuals

PTHR = ("0.01", "0.005", "0.002", "0.001", "0.0005")
ATHR = ("0.05", "0.01")
NITER = 10000
NNS = (1, 2, 3)
SIDED = ("1sided", "2sided", "bisided")
SIDED_MAP = {"1sided": "1-sided", "2sided": "2-sided", "bisided": "bi-sided"}


def compare_clustsim_tables(
    ref_tables: dict[tuple[int, str], ClustSimTable],
    ffs_tables: dict[tuple[int, str], ClustSimTable],
) -> dict[str, float | None]:
    """Compare matching ``(nn, sidedness)`` ClustSim tables between AFNI and ffs."""
    rel_by_key: dict[tuple[int, str], float] = {}
    all_rels: list[np.ndarray] = []

    for key, rtab in ref_tables.items():
        ftab = ffs_tables.get(key)
        if ftab is None:
            continue
        p_idx = [rtab.pthr.index(p) for p in rtab.pthr if p in ftab.pthr]
        a_idx = [rtab.athr.index(a) for a in rtab.athr if a in ftab.athr]
        fp_idx = [ftab.pthr.index(rtab.pthr[i]) for i in p_idx]
        fa_idx = [ftab.athr.index(rtab.athr[j]) for j in a_idx]
        if not p_idx or not a_idx:
            continue
        rv = rtab.sizes[np.ix_(p_idx, a_idx)]
        fv = ftab.sizes[np.ix_(fp_idx, fa_idx)]
        valid = np.isfinite(rv) & np.isfinite(fv) & (rv > 0)
        if not valid.any():
            continue
        rels = np.abs(fv[valid] - rv[valid]) / rv[valid]
        rel_by_key[key] = float(np.median(rels))
        all_rels.append(rels)

    max_rel = float(max(float(r.max()) for r in all_rels)) if all_rels else None
    p001_abs: float | None = None
    r_bis = ref_tables.get((1, "bi-sided"))
    f_bis = ffs_tables.get((1, "bi-sided"))
    if r_bis is not None and f_bis is not None:
        rs = r_bis.min_size(0.001, 0.05)
        fs = f_bis.min_size(0.001, 0.05)
        if rs is not None and fs is not None:
            p001_abs = float(abs(fs - rs))

    return {
        "nn1_bisided_rel_diff_med": rel_by_key.get((1, "bi-sided")),
        "nn2_bisided_rel_diff_med": rel_by_key.get((2, "bi-sided")),
        "nn3_bisided_rel_diff_med": rel_by_key.get((3, "bi-sided")),
        "nn1_1sided_rel_diff_med": rel_by_key.get((1, "1-sided")),
        "max_rel_diff": max_rel,
        "p001_a05_nn1_bisided_abs_diff": p001_abs,
    }


def _read_niml_dir(prefix: Path) -> dict[tuple[int, str], ClustSimTable]:
    tables: dict[tuple[int, str], ClustSimTable] = {}
    for nn in NNS:
        for tag in SIDED:
            p = Path(f"{prefix}.NN{nn}_{tag}.niml")
            if p.exists():
                tab = parse_clustsim_niml(p.read_text())
                if tab is not None:
                    tables[(nn, SIDED_MAP[tag])] = tab
    return tables


class ClustsimCheck(Check):
    name = "clustsim"
    description = "Monte-Carlo cluster thresholds: ffs_clustsim vs 3dClustSim (-acf) on real masks"
    needs = [["epi_2d"], ["epi_3d"]]
    sampling = "breadth"
    reference = "AFNI 3dClustSim"
    ffs_only_ok = True
    timeout_s = 3600.0
    report = ReportSpec(
        summary="Monte-Carlo cluster-size thresholds across NN1/2/3 on real BOLD masks with "
        "residuals-derived (a, b, c) ACF parameters: ffs_clustsim against AFNI 3dClustSim.",
        tools={"ref": "3dClustSim", "ffs": "ffs_clustsim"},
        timing={"ref": "3dClustSim", "ffs": "ffs_clustsim"},
        references=("ref",),
        metrics=(
            Metric("reference.nn1_bisided_rel_diff_med",
                   "NN1 bi-sided cluster threshold, median relative diff",
                   better="lower", line=0.05, line_label="5%", headline=True),
            Metric("reference.nn2_bisided_rel_diff_med",
                   "NN2 bi-sided cluster threshold, median relative diff",
                   better="lower", line=0.05, line_label="5%"),
            Metric("reference.nn3_bisided_rel_diff_med",
                   "NN3 bi-sided cluster threshold, median relative diff",
                   better="lower", line=0.05, line_label="5%"),
            Metric("reference.p001_a05_nn1_bisided_abs_diff",
                   "|Δ voxels| at p=0.001, alpha=0.05 (NN1 bi-sided)",
                   better="lower"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_mask_voxels", "masked voxels"),
        code=("fastfuncstuff.cli.clustsim", "fastfuncstuff.stats.clustsim", "fastfuncstuff.benchmark.checks.clustsim"),
        since="fa4ea17e",  # -recipe afni: older runs measured AFNI's kernel crop (~5-6%)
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
        n_mask = int((np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj) > 0).sum())
        if n_mask < 500:
            raise NotApplicableError(f"mask too small for ClustSim ({n_mask} voxels)")

        # Extract realistic (a, b, c) once from frozen residuals
        acf_log = work / "acf_prep.txt"
        timed(
            ["3dFWHMx", "-overwrite", "-mask", str(mask), "-ShowMeClassicFWHM", "-acf", "NULL", "-input", str(resid)],
            work, acf_log, timeout_s=300,
        )  # fmt: skip
        parsed = parse_fwhmx_stdout(acf_log.read_text())
        a_v = min(0.99, max(0.01, parsed["a"]))
        b_v, c_v = parsed["b"], parsed["c"]
        if not (np.isfinite(b_v) and np.isfinite(c_v) and b_v > 0.1 and c_v > 0.1):
            raise NotApplicableError(
                f"degenerate empirical ACF ({parsed['a']:.3f}, {b_v:.3f}, {c_v:.3f})"
            )

        threads = cpu_threads()
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)
        ref_pref, ffs_pref = ref_dir / "cs", ffs_dir / "cs"

        ref_tables: dict[tuple[int, str], ClustSimTable] | None = None
        if self.with_reference:
            ref_expected = [Path(f"{ref_pref}.NN{nn}_{s}.niml") for nn in NNS for s in SIDED]
            t_ref = timed_cached(
                [
                    "3dClustSim", "-mask", str(mask),
                    "-acf", f"{a_v:.6g}", f"{b_v:.6g}", f"{c_v:.6g}",
                    "-iter", str(NITER), "-niml", "-pthr", *PTHR, "-athr", *ATHR,
                    "-prefix", str(ref_pref),
                ],
                ref_dir / "fit.timing.json", ref_expected, work, log,
                timeout_s=self.timeout_s, env={"OMP_NUM_THREADS": str(threads)},
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            ref_tables = _read_niml_dir(ref_pref)
            res.artifacts += [(p, "keep") for p in ref_expected if p.exists()]
            res.artifacts.append((ref_dir / "fit.timing.json", "keep"))
            res.provenance["ref"] = {"tool": "3dClustSim", "version": afni_version("3dClustSim")}

        jobs_args = ["-jobs", str(max(1, threads - 1))] if device.startswith("cpu") else []
        t_ffs = timed(
            [
                "ffs_clustsim", "-mask", str(mask),
                "-acf", f"{a_v:.6g}", f"{b_v:.6g}", f"{c_v:.6g}",
                "-niter", str(NITER), "-pthr", *PTHR, "-athr", *ATHR,
                "-prefix", str(ffs_pref), *jobs_args, "-device", device,
                # 3dClustSim's field: its kernel crop leaves the Nyquist band unfilled
                "-recipe", "afni",
            ],
            work, log, timeout_s=self.timeout_s,
            env={"FFS_NUM_THREADS": str(threads)} if device.startswith("cpu") else os.environ,
        )  # fmt: skip
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        ffs_tables = _read_niml_dir(ffs_pref)
        res.artifacts += [
            (Path(f"{ffs_pref}.NN{nn}_{s}.niml"), "keep") for nn in NNS for s in SIDED
        ]
        res.artifacts += [(acf_log, "keep"), (log, "keep")]

        metrics: dict[str, float | None] = {
            "n_mask_voxels": float(n_mask),
            "acf_a": float(a_v),
            "acf_b": float(b_v),
            "acf_c": float(c_v),
            "acf_fwhm": float(parsed["fwhm"]),
        }
        if ref_tables is not None:
            metrics.update(compare_clustsim_tables(ref_tables, ffs_tables))
        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {
            "tool": "ffs_clustsim",
            **ffs_version(),
            "device": device,
            "niter": NITER,
            "resid_kind": resid_kind,
        }
        return res
