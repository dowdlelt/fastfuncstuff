"""bbr: ffs_bbr against FSL epi_reg on EPI-to-T1w alignment, starting from ffs_allineate."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ..report_spec import Metric, ReportSpec
from ..validation import _pearson_r
from .allineate import (
    ARGS as ALLINEATE_ARGS,
)
from .allineate import (
    IN_BRAIN_MIN,
    POS_FRAC_MIN,
    _is_inversion,
    boundary_contrast,
    epi_in_brain,
)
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


class BbrCheck(Check):
    name = "bbr"
    description = "Boundary-based refinement: ffs_bbr (wm, wm+tissue) vs FSL epi_reg"
    needs = [["epi_2d", "@ds:anat_t1"], ["epi_3d", "@ds:anat_t1"]]
    sampling = "breadth"
    reference = "FSL epi_reg"
    ffs_only_ok = True
    report = ReportSpec(
        summary="EPI-to-T1w affine refinement from an ffs_allineate starting point: "
        "ffs_bbr (-target wm and wm+tissue) against FSL epi_reg.",
        tools={"init": "ffs_allineate", "ref": "FSL epi_reg", "ffs": "ffs_bbr (wm)",
               "ffs_tissue": "ffs_bbr (wm+tissue)"},
        timing={"ref": "FSL epi_reg", "ffs": "ffs_bbr (wm)", "ffs_tissue": "ffs_bbr (wm+tissue)"},
        references=("init", "ref"),
        metrics=(
            Metric("truth.wm_contrast_{tool}", "EPI GM-WM contrast across the T1 WM boundary",
                   better="higher", line=0.0, line_label="same sign"),
            Metric("truth.delta_wm_contrast_{tool}", "WM contrast gain over initial affine",
                   better="higher", line=0.0, line_label="0"),
            Metric("truth.epi_in_brain_{tool}", "Share of bright EPI voxels in T1 brain mask",
                   better="higher", line=IN_BRAIN_MIN, line_label=f"{IN_BRAIN_MIN:g}"),
            Metric("truth.aligned_{tool}", "Pass rate (in brain & positive WM contrast)",
                   better="higher"),
            Metric("reference.aligned_r_{tool}", "Aligned EPI, r with FSL epi_reg inside brain",
                   better="higher"),
        ),
        speedup=(("ffs", "ref"), ("ffs_tissue", "ref")),
        difficulty=("data.n_brain_voxels", "T1 brain voxels"),
        code=("fastfuncstuff.cli.bbr", "fastfuncstuff.processing.bbr", "fastfuncstuff.benchmark.checks.bbr"),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        sub, ses = first.ent.get("sub"), first.ent.get("ses")
        t1s = [
            n
            for n in index.names
            if n.datatype == "anat" and n.suffix == "T1w" and n.ent.get("sub") == sub
            and n.ext in (".nii", ".nii.gz")
        ]  # fmt: skip
        if not t1s:
            return []
        t1s.sort(key=lambda n: (_is_inversion(n), n.ent.get("ses") != ses, len(n.entities), n.rel))
        return [first.rel, t1s[0].rel]

    def plan(self, manifest, index, n):
        return [(k, i) for k, i in super().plan(manifest, index, n) if len(i) == 2]

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        epi, t1 = (inputs[r] for r in list(inputs)[:2])
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        mean = work / "epi_mean.nii.gz"
        seg_dir = work / "seg"
        seg_dir.mkdir(exist_ok=True)
        seg = seg_dir / "t1"
        brain = Path(f"{seg}_brain.nii.gz")
        mask_p = Path(f"{seg}_brainmask.nii.gz")
        c1, c2, c3 = Path(f"{seg}_c1.nii.gz"), Path(f"{seg}_c2.nii.gz"), Path(f"{seg}_c3.nii.gz")
        wm_bin = seg_dir / "wm_mask.nii.gz"

        res = UnitResult()
        epi, _ = self.trim_noise(epi, work, log, res)
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(epi)], work, log)

        tpm = os.environ.get("FFS_TPM")
        if not tpm:
            raise RuntimeError("FFS_TPM (SPM's tpm/TPM.nii) is needed for the T1 strip & PVEs")
        if not brain.exists():
            timed(
                ["ffs_segment", "-input", str(t1), "-tpm", tpm, "-prefix", str(seg),
                 "-brain", "-no_invwarp", "-device", device],
                work, log, timeout_s=1800,
            )  # fmt: skip

        b_img = nib.Nifti1Image.from_filename(str(brain))
        mask = np.asarray(nib.Nifti1Image.from_filename(str(mask_p)).dataobj) > 0
        wm = np.asarray(nib.Nifti1Image.from_filename(str(c2)).dataobj, dtype=np.float32)
        if int(mask.sum()) < 500 or int((wm > 0.5).sum()) < 200:
            raise NotApplicableError("segmentation brain/WM mask too small for BBR")
        nib.save(nib.Nifti1Image((wm > 0.5).astype(np.uint8), b_img.affine), wm_bin)

        init_dir = work / "init"
        init_dir.mkdir(exist_ok=True)
        init_img, init_aff = init_dir / "al.nii.gz", init_dir / "al.aff12.1D"
        # The matrix is kept but the image is regenerable: a rerun after a prune has only
        # the matrix (every epyc7 -sides ffs bbr unit failed on the missing image, 12-02).
        if not (init_aff.exists() and init_img.exists()):
            timed(
                ["ffs_allineate", "-base", str(brain), "-source", str(mean),
                 "-prefix", str(init_img), "-1Dmatrix_save", str(init_aff),
                 *ALLINEATE_ARGS, "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip

        threads = cpu_threads()
        dev = device.split(",")[0]
        aligned_paths: dict[str, Path] = {"init": init_img}

        if self.with_reference:
            ref_dir = work / "ref"
            ref_dir.mkdir(exist_ok=True)
            ref_out = ref_dir / "epi2struct"
            ref_img = Path(f"{ref_out}.nii.gz")
            t_ref = timed_cached(
                ["epi_reg", f"--epi={mean}", f"--t1={t1}", f"--t1brain={brain}",
                 f"--wmseg={wm_bin}", f"--out={ref_out}"],
                ref_dir / "fit.timing.json", [ref_img], ref_dir, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
            aligned_paths["ref"] = ref_img
            res.artifacts += [(ref_img, "regenerable"), (ref_dir / "fit.timing.json", "keep")]
            res.provenance["ref"] = {"tool": "epi_reg", "fsl_env": os.environ.get("FSLDIR", "")}

        for side, extra in (
            ("ffs", ["-target", "wm"]),
            (
                "ffs_tissue",
                [
                    "-wm_pve",
                    str(c2),
                    "-gm_pve",
                    str(c1),
                    "-csf_pve",
                    str(c3),
                    "-target",
                    "wm",
                    "tissue",
                ],
            ),
        ):
            d = work / side
            d.mkdir(exist_ok=True)
            pref = d / "bbr"
            out_img = Path(f"{pref}_epi_in_anat.nii.gz")
            out_aff = Path(f"{pref}_epi2anat.aff12.1D")
            t_f = timed(
                ["ffs_bbr", "-epi", str(mean), "-1Dmatrix", str(init_aff),
                 "-wm_mask", str(wm_bin), "-anat", str(brain), *extra,
                 "-prefix", str(pref), "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append((side, dev, t_f, ffs_threads(device)))
            aligned_paths[side] = out_img
            res.artifacts += [(out_img, "regenerable"), (out_aff, "keep")]

        bvox = np.sqrt((b_img.affine[:3, :3] ** 2).sum(0))
        truth: dict[str, float | None] = {}
        ref_metrics: dict[str, float | None] = {}
        imgs = {
            s: np.asarray(nib.Nifti1Image.from_filename(str(p)).dataobj, dtype=np.float32)
            for s, p in aligned_paths.items()
        }
        for s, arr in imgs.items():
            in_b = epi_in_brain(arr, mask, bvox)
            bc = boundary_contrast(arr, wm, mask, bvox)
            ok = (in_b >= IN_BRAIN_MIN) and (bc["pos_frac"] >= POS_FRAC_MIN)
            truth[f"epi_in_brain_{s}"] = in_b
            truth[f"wm_contrast_{s}"] = bc["contrast"]
            truth[f"wm_pos_frac_{s}"] = bc["pos_frac"]
            truth[f"aligned_{s}"] = float(ok)

        init_c = truth.get("wm_contrast_init")
        for s in ("ffs", "ffs_tissue"):
            c_s = truth.get(f"wm_contrast_{s}")
            truth[f"delta_wm_contrast_{s}"] = (
                float(c_s - init_c)
                if (
                    c_s is not None
                    and init_c is not None
                    and np.isfinite(c_s)
                    and np.isfinite(init_c)
                )
                else None
            )

        if self.with_reference and "ref" in imgs:
            ref_arr = imgs["ref"]
            for s in ("ffs", "ffs_tissue"):
                ref_metrics[f"aligned_r_{s}"] = _pearson_r(ref_arr[mask], imgs[s][mask])

        res.metrics["truth"] = truth
        res.metrics["reference"] = ref_metrics
        res.metrics["data"] = {"n_brain_voxels": float(mask.sum())}
        res.artifacts += [
            (mean, "regenerable"),
            (wm_bin, "regenerable"),
            (init_img, "regenerable"),
            (init_aff, "keep"),
            (log, "keep"),
        ]
        res.provenance["ffs"] = {"tool": "ffs_bbr", **ffs_version(), "afni": afni_version("3dTstat"),
                                 "device": device}  # fmt: skip
        return res
