"""nwarp: ffs_nwarp against AFNI 3dNwarpApply on identical frozen warps and affines.

Tests 4 regimes per unit across diverse 2D/3D/oblique BOLD + T1 grids onto 2 mm MNI:
1. 4D BOLD full 4-transform chain (``mni_WARP + t12mni + epi2t1 + motion``) with ``wsinc5`` (timed).
2. 3D EPI mean 3-transform chain (``mni_WARP + t12mni + epi2t1``) with ``cubic``.
3. Inverse chain (``INV(epi2t1) INV(t12mni) mni_WARPINV``) back to EPI grid with ``wsinc5``.
4. Integer 4-quadrant labels composed onto 2 mm MNI template grid with ``NN``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..report_spec import Metric, ReportSpec
from ..validation import _pearson_r
from .allineate import _is_inversion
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
from .warp_mni import template_path
from .warp_pair import boundary_distances

MAX_BOLD_VOLS = 40


def label_dice_micro(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return ``(micro_dice_nonzero, exact_match_frac)`` on two integer label arrays."""
    ia = np.asarray(a, dtype=np.int32)
    ib = np.asarray(b, dtype=np.int32)
    nz = (ia > 0) | (ib > 0)
    exact = float((ia[nz] == ib[nz]).mean()) if nz.any() else 1.0
    denom = int((ia > 0).sum() + (ib > 0).sum())
    if denom == 0:
        return 1.0, exact
    dice = float(2.0 * ((ia > 0) & (ib == ia)).sum() / denom)
    return dice, exact


def _volume_nrms(ref: np.ndarray, test: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    rv = np.asarray(ref[mask], dtype=np.float64)
    fv = np.asarray(test[mask], dtype=np.float64)
    valid = np.isfinite(rv) & np.isfinite(fv)
    rv, fv = rv[valid], fv[valid]
    if rv.size < 10:
        return float("nan"), float("nan"), float("nan")
    diff = np.abs(fv - rv)
    scale = float(np.sqrt(np.mean(rv * rv)))
    nrms = float(np.sqrt(np.mean(diff * diff)) / scale) if scale > 1e-12 else float("nan")
    return _pearson_r(rv, fv), nrms, float(np.percentile(diff, 99))


def _quadrant_labels(mask: np.ndarray) -> np.ndarray:
    nx, ny, nz = mask.shape
    lab = np.zeros(mask.shape, dtype=np.int16)
    cx, cy = nx // 2, ny // 2
    xi, yi = np.ogrid[:nx, :ny]
    right = (xi >= cx)[:, :, None]
    ant = (yi >= cy)[:, :, None]
    lab[mask & (~right) & (~ant)] = 1
    lab[mask & right & (~ant)] = 2
    lab[mask & (~right) & ant] = 3
    lab[mask & right & ant] = 4
    return lab


class NwarpCheck(Check):
    name = "nwarp"
    description = (
        "Warp application & composition: ffs_nwarp vs 3dNwarpApply (4D wsinc5, cubic, INV, NN)"
    )
    needs = [["epi_2d", "@ds:anat_t1"], ["epi_3d", "@ds:anat_t1"]]
    sampling = "breadth"
    reference = "AFNI 3dNwarpApply"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    report = ReportSpec(
        summary="Applying and composing the exact same nonlinear warp + affine chain across "
        "cross-grid/oblique 4D BOLD and integer labels: ffs_nwarp against 3dNwarpApply.",
        tools={"ref": "3dNwarpApply", "ffs": "ffs_nwarp"},
        timing={"ref": "3dNwarpApply (4D wsinc5)", "ffs": "ffs_nwarp (4D wsinc5)"},
        references=("ref",),
        metrics=(
            Metric("reference.wsinc5_4d_r", "4D BOLD wsinc5 chain, r with 3dNwarpApply",
                   better="higher", line=0.999, line_label="0.999", headline=True),
            Metric("reference.wsinc5_4d_nrms", "4D BOLD wsinc5 chain, NRMS vs 3dNwarpApply",
                   better="lower", line=0.02, line_label="2%"),
            Metric("reference.inv_aff_r", "Inverse chain (INV aff + WARPINV) wsinc5, r with 3dNwarpApply",
                   better="higher", line=0.999, line_label="0.999"),
            Metric("reference.nn_label_dice", "Integer label NN Dice vs 3dNwarpApply",
                   better="higher", line=0.999, line_label="0.999"),
            Metric("reference.nn_label_hd95_mm", "Integer label NN boundary HD95 (mm) vs 3dNwarpApply",
                   better="lower", line=2.0, line_label="2 mm"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_bold40_voxels", "4D output voxels"),
        code=("fastfuncstuff.cli.nwarp", "fastfuncstuff.processing.nwarpforge", "fastfuncstuff.benchmark.checks.nwarp"),
        since="233a9541",  # EPI-to-anat -cost lpc+ZZ back to lpc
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
        prep = work / "prep"
        prep.mkdir(exist_ok=True)
        res = UnitResult()

        epi, _ = self.trim_noise(epi, work, log, res)
        e_img = nib.Nifti1Image.from_filename(str(epi))
        nt = int(e_img.shape[3]) if e_img.ndim == 4 else 1
        if nt < 4:
            raise NotApplicableError(f"need >= 4 volumes, got {nt}")

        n_take = min(nt, MAX_BOLD_VOLS)
        bold40 = prep / "bold40.nii.gz"
        bold40_vr = prep / "bold40_vr.nii.gz"
        motion_aff = prep / "motion.aff12.1D"
        epi_mean, epi_mask = prep / "epi_mean.nii.gz", prep / "epi_mask.nii.gz"
        epi_labels, t1_2mm = prep / "epi_labels.nii.gz", prep / "t1_2mm.nii.gz"
        epi_aff, aff12 = prep / "epi_aff.nii.gz", prep / "epi2t1.aff12.1D"
        mni_raw, mni_2mm = prep / "mni_raw.nii.gz", prep / "mni_2mm.nii.gz"
        t1_mni_aff, t12mni = prep / "t1_mni_aff.nii.gz", prep / "t12mni.aff12.1D"
        mni_pref = prep / "mni_qw.nii.gz"
        mni_warp = prep / "mni_qw_WARP.nii.gz"
        mni_warpinv = prep / "mni_qw_WARPINV.nii.gz"

        # A sweep copy takes the solo run's whole chain; the steps below then find their
        # outputs and skip (an -overwrite into a hardlink would write the solo run's file).
        if not self.reuse_prepared_dir(work, "prep"):
            timed(
                ["3dTcat", "-overwrite", "-prefix", str(bold40), f"{epi}[0..{n_take - 1}]"],
                work, log,
            )  # fmt: skip
            timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(epi_mean), str(bold40)],
                  work, log)  # fmt: skip
            timed(["3dAutomask", "-overwrite", "-prefix", str(epi_mask), str(epi_mean)], work, log)
        em = nib.Nifti1Image.from_filename(str(epi_mean))
        mk = np.asarray(nib.Nifti1Image.from_filename(str(epi_mask)).dataobj) > 0
        if int(mk.sum()) < 100:
            raise NotApplicableError("EPI automask empty")
        if not epi_labels.exists():
            nib.save(nib.Nifti1Image(_quadrant_labels(mk), em.affine), epi_labels)

        if not motion_aff.exists():
            timed(
                [
                    "3dvolreg", "-overwrite", "-base", "0",
                    "-1Dmatrix_save", str(motion_aff), "-prefix", str(bold40_vr), str(bold40),
                ],
                work, log,
            )  # fmt: skip
        if not t1_2mm.exists():
            timed(["3dresample", "-overwrite", "-dxyz", "2", "2", "2", "-rmode", "Li",
                   "-input", str(t1), "-prefix", str(t1_2mm)], work, log)  # fmt: skip
        if not mni_2mm.exists():
            tpl = template_path()
            timed(["3dbucket", "-overwrite", "-prefix", str(mni_raw), f"{tpl}[1]"], work, log)
            timed(["3dresample", "-overwrite", "-dxyz", "2", "2", "2", "-rmode", "Cu",
                   "-input", str(mni_raw), "-prefix", str(mni_2mm)], work, log)  # fmt: skip
        if not aff12.exists():
            timed(["ffs_allineate", "-base", str(t1_2mm), "-source", str(epi_mean),
                   "-rigid", "-cost", "lpc", "-source_automask", "-prefix", str(epi_aff),
                   "-1Dmatrix_save", str(aff12), "-device", device], work, log)  # fmt: skip
        if not t12mni.exists():
            timed(["ffs_allineate", "-base", str(mni_2mm), "-source", str(t1_2mm),
                   "-affine", "-cost", "lpa", "-source_automask", "-prefix", str(t1_mni_aff),
                   "-1Dmatrix_save", str(t12mni), "-device", device], work, log)  # fmt: skip
        if not (mni_warp.exists() and mni_warpinv.exists()):
            if not t1_mni_aff.exists():
                # A finished unit prunes the image but keeps the matrix, so a rerun gets
                # here without it. Rebuild from the saved matrix instead of refitting
                # (ffs_allineate is not bit-reproducible and t12mni is part of the chain).
                timed(["3dAllineate", "-overwrite", "-source", str(t1_2mm), "-master", str(mni_2mm),
                       "-1Dmatrix_apply", str(t12mni), "-final", "wsinc5",
                       "-prefix", str(t1_mni_aff)], work, log)  # fmt: skip
            timed(["3dQwarp", "-overwrite", "-base", str(mni_2mm), "-source", str(t1_mni_aff),
                   "-minpatch", "35", "-maxlev", "1", "-iwarp", "-prefix", str(mni_pref)], work, log)  # fmt: skip

        chain_4d = f"{mni_warp} {t12mni} {aff12} {motion_aff}"
        chain_3d = f"{mni_warp} {t12mni} {aff12}"
        chain_inv = f"INV({aff12}) INV({t12mni}) {mni_warpinv}"
        threads = cpu_threads()
        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)

        def _run_pair(
            side: str,
            src: Path,
            nwarp_str: str,
            master: Path,
            interp: str,
            out_p: Path,
            *,
            timed_cache_stamp: Path | None = None,
        ) -> float:
            if side == "ref":
                cmd = ["3dNwarpApply", "-overwrite", "-source", str(src), "-nwarp", nwarp_str,
                       "-master", str(master), "-interp", interp, "-prefix", str(out_p)]  # fmt: skip
                if timed_cache_stamp is not None:
                    return timed_cached(
                        cmd, timed_cache_stamp, [out_p], work, log, timeout_s=self.timeout_s
                    )
                return timed(cmd, work, log, timeout_s=self.timeout_s)
            cmd = ["ffs_nwarp", "-source", str(src), "-nwarp", nwarp_str,
                   "-master", str(master), "-interp", interp, "-prefix", str(out_p), "-device", device]  # fmt: skip
            return timed(cmd, work, log, timeout_s=self.timeout_s)

        outputs = {
            "4d": ("wsinc5", bold40, chain_4d, mni_2mm, "bold40_w.nii.gz"),
            "cubic": ("cubic", epi_mean, chain_3d, mni_2mm, "mean_cubic.nii.gz"),
            "inv": ("wsinc5", mni_2mm, chain_inv, epi_mean, "inv_wsinc5.nii.gz"),
            "nn": ("NN", epi_labels, chain_3d, mni_2mm, "labels_nn.nii.gz"),
        }
        sides = ("ref", "ffs") if self.with_reference else ("ffs",)
        for side in sides:
            d = ref_dir if side == "ref" else ffs_dir
            for tag, (interp, src, nws, master, fname) in outputs.items():
                stamp = (d / "fit.timing.json") if (side == "ref" and tag == "4d") else None
                dt = _run_pair(
                    side,
                    src,
                    nws,
                    master,
                    interp,
                    d / fname,
                    timed_cache_stamp=stamp,
                )
                if tag == "4d":
                    res.timings.append(
                        (
                            side,
                            "cpu" if side == "ref" else device.split(",")[0],
                            dt,
                            threads if side == "ref" else ffs_threads(device),
                        )
                    )
                res.artifacts.append((d / fname, "regenerable"))

        if self.with_reference:
            res.artifacts.append((ref_dir / "fit.timing.json", "keep"))
            res.provenance["ref"] = {
                "tool": "3dNwarpApply",
                "version": afni_version("3dNwarpApply"),
            }

        res.artifacts += [
            (p, "regenerable")
            for p in (
                bold40, bold40_vr, epi_mean, epi_labels, t1_2mm,
                mni_raw, mni_2mm, epi_aff, t1_mni_aff, mni_pref, mni_warp, mni_warpinv,
            )
        ]  # fmt: skip
        res.artifacts += [
            (motion_aff, "keep"),
            (aff12, "keep"),
            (t12mni, "keep"),
            (epi_mask, "keep"),
            (log, "keep"),
        ]

        mni_shape = nib.Nifti1Image.from_filename(str(mni_2mm)).shape[:3]
        metrics: dict[str, float | None] = {"n_bold40_voxels": float(np.prod(mni_shape) * n_take)}
        if self.with_reference:
            r4d = np.asarray(
                nib.Nifti1Image.from_filename(str(ref_dir / "bold40_w.nii.gz")).dataobj,
                dtype=np.float32,
            )
            f4d = np.asarray(
                nib.Nifti1Image.from_filename(str(ffs_dir / "bold40_w.nii.gz")).dataobj,
                dtype=np.float32,
            )
            m4 = np.broadcast_to((np.abs(r4d[..., 0]) > 0)[..., None], r4d.shape)
            r_v, nrms_v, p99_v = _volume_nrms(r4d, f4d, m4)
            metrics.update(
                {"wsinc5_4d_r": r_v, "wsinc5_4d_nrms": nrms_v, "wsinc5_4d_p99_abs_diff": p99_v}
            )

            rc = np.asarray(
                nib.Nifti1Image.from_filename(str(ref_dir / "mean_cubic.nii.gz")).dataobj,
                dtype=np.float32,
            )
            fc = np.asarray(
                nib.Nifti1Image.from_filename(str(ffs_dir / "mean_cubic.nii.gz")).dataobj,
                dtype=np.float32,
            )
            cr, cnrms, _ = _volume_nrms(rc, fc, np.abs(rc) > 0)
            metrics.update({"cubic_r": cr, "cubic_nrms": cnrms})

            ri = np.asarray(
                nib.Nifti1Image.from_filename(str(ref_dir / "inv_wsinc5.nii.gz")).dataobj,
                dtype=np.float32,
            )
            fi = np.asarray(
                nib.Nifti1Image.from_filename(str(ffs_dir / "inv_wsinc5.nii.gz")).dataobj,
                dtype=np.float32,
            )
            ir, inrms, _ = _volume_nrms(ri, fi, mk & (np.abs(ri) > 0))
            metrics.update({"inv_aff_r": ir, "inv_aff_nrms": inrms})

            rl_img = nib.Nifti1Image.from_filename(str(ref_dir / "labels_nn.nii.gz"))
            rl = np.squeeze(np.asarray(rl_img.dataobj))
            fl = np.squeeze(
                np.asarray(nib.Nifti1Image.from_filename(str(ffs_dir / "labels_nn.nii.gz")).dataobj)
            )
            dice, exact = label_dice_micro(rl, fl)
            zooms = tuple(float(z) for z in rl_img.header.get_zooms()[:3])
            labs = np.union1d(np.unique(rl), np.unique(fl))
            labs = labs[labs > 0].astype(np.int32)
            if labs.size:
                hd, msd = boundary_distances(
                    rl.astype(np.int32), fl.astype(np.int32), labs, spacing=zooms
                )
                hd95 = float(np.nanmean(hd)) if np.isfinite(hd).any() else None
                msd_v = float(np.nanmean(msd)) if np.isfinite(msd).any() else None
            else:
                hd95, msd_v = None, None
            metrics.update(
                {
                    "nn_label_dice": dice,
                    "nn_exact_match_frac": exact,
                    "nn_label_hd95_mm": hd95,
                    "nn_label_msd_mm": msd_v,
                }
            )

        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {"tool": "ffs_nwarp", **ffs_version(), "device": device}
        return res
