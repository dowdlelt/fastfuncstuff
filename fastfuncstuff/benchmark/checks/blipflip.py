"""blipflip: ffs_blipflip against FSL topup (b02b0.cnf) on reverse phase-encoding pairs.

Unit: one session's ``fmap/*_dir-*_epi`` pair with opposite PhaseEncodingDirection. The
frozen input is the first volume of each, cropped to even dimensions when needed (topup's
subsampling demands it), written once and given to both tools.

Judges:
- reference: field (Hz) and corrected-mean agreement with topup, inside the brain.
- consistency: after correction the two polarities should be the same image. Each tool's
  corrected up vs down (r, and RMS difference over mean intensity) against the uncorrected
  pair's, scored identically for both tools, so this judge can say which is better.
- warp: the same, from each tool's displacement alone, put through one resampler that also
  rescales brightness by the stretch. The delivered images cannot compare geometry across
  tools: topup and blipflip rescale and 3dQwarp does not, and without it even topup's own
  warp scores no better than no correction (0.64 against 0.64, ds003787, 2026-12-23).
"""

from __future__ import annotations

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

from ...io.headers import total_readout_time
from .. import census
from ..arms import QWARP_PM, available
from ..report_spec import Metric, ReportSpec
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    _stable_rank,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
)

TOPUP_CONFIG = "b02b0.cnf"
FFS_ARGS = ["-config", "standard", "-estmov"]  # b02b0 estimates movement at coarse levels
# Two arms. "ffs_workhard" is the tool's default since 415812a5 and headlines the report;
# "ffs" is the -fast tier ("standard" is its old name), kept because its smoothness sits on
# topup b02b0's scale. The metric keys keep their old names so stored units still count.
FFS_VARIANTS = {"ffs": FFS_ARGS, "ffs_workhard": ["-config", "workhard", "-estmov"]}
# AFNI's arm: afni_proc.py -blip_reverse_dset's steps (afnipy/db_mod.py) as they are used in
# practice, with a finer patch (its default is 9) and no motion off the phase-encoding axis,
# which is all blipflip and topup allow. Runs at afni_proc's own settings were the arm
# "qwarp"; the new key keeps the two apart.
QWARP_ARGS = ["-plusminus", "-pmNAMES", "Rev", "For", "-pblur", "0.05", "0.05",
              "-blur", "-1", "-1", "-noweight", "-minpatch", "7"]  # fmt: skip


def qwarp_args(pe: str) -> list[str]:
    """3dQwarp's x, y, z are the dataset's own axes in storage order, as BIDS i, j, k are."""
    keep = {"i": "X", "j": "Y", "k": "Z", "x": "X", "y": "Y", "z": "Z"}[pe[0]]
    return [*QWARP_ARGS, *(f"-no{a}dis" for a in "XYZ" if a != keep)]


@cache
def _topup_help() -> str:
    try:
        r = subprocess.run(["topup", "--help"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout + r.stderr


def topup_threads(threads: int) -> list[str]:
    """topup runs on one core unless told otherwise; FSL before 6.0.6 has no such flag."""
    return [f"--nthr={threads}"] if "--nthr" in _topup_help() else []


def _pe_vector(pe: str) -> list[int]:
    axis = {"i": 0, "j": 1, "k": 2, "x": 0, "y": 1, "z": 2}[pe[0]]
    v = [0, 0, 0]
    v[axis] = -1 if pe.endswith("-") else 1
    return v


def _meta(paths: list[Path]) -> dict:
    out: dict = {}
    for p in paths:
        out.update(json.loads(p.read_text()))
    return out


def _r(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def pull_along_pe(img: np.ndarray, shift: np.ndarray, axis: int) -> np.ndarray:
    """``img`` sampled ``shift`` voxels further along ``axis``, times the local stretch: the
    signal a distorted voxel holds is spread over the tissue it came from."""
    from scipy.ndimage import map_coordinates

    at = np.indices(img.shape, dtype=np.float64)
    at[axis] += shift
    stretch = (1.0 + np.gradient(shift, axis=axis)).clip(0.0, None)
    return map_coordinates(img, at, order=3, mode="nearest") * stretch


def _is_phase_image(meta: dict, data: np.ndarray) -> bool:
    """Detect mislabelled phase images (e.g. ds001499 sub-CSI1 ses-16 run-03 fmap-epi,
    which carries Siemens wrapped phase [-4096, 4092] and ImageType ['ORIGINAL','PRIMARY','P','ND']
    without BIDS part-phase)."""
    img_type = meta.get("ImageType")
    if isinstance(img_type, list):
        tokens = {str(t).upper() for t in img_type}
        is_phase = "P" in tokens or "PHASE" in tokens
        is_mag = "M" in tokens or "MAGNITUDE" in tokens
        if is_phase and not is_mag:
            return True
        if is_mag and not is_phase:
            return False
    # Magnitude EPI is non-negative (aside from tiny air ringing); wrapped phase spans
    # large symmetric negative and positive values.
    nz = data[data != 0]
    if nz.size:
        p98 = float(np.percentile(np.abs(nz), 98))
        sig = nz[np.abs(nz) > 0.05 * p98] if p98 > 0 else nz
        if sig.size and float((sig < 0).mean()) > 0.25:
            return True
    return False


class BlipflipCheck(Check):
    name = "blipflip"
    description = "Distortion correction: ffs_blipflip vs FSL topup (b02b0) on reverse-PE pairs"
    needs = [["@ds:fmap_epi"]]
    sampling = "breadth"
    reference = "FSL topup"
    ffs_only_ok = True
    qwarp_arm = True  # 3dQwarp -plusminus beside topup, when AFNI is on the host
    report = ReportSpec(
        summary="Field from a blip-up/blip-down pair: ffs_blipflip (default, -fast) against "
        "topup b02b0; judged by how well the corrected pair agrees and by the field itself.",
        tools={"raw": "uncorrected", "topup": "topup", "qwarp_pe": "3dQwarp -plusminus",
               "ffs_workhard": "ffs_blipflip (default)", "ffs": "ffs_blipflip -fast"},
        timing={"ref": "topup", "ref_qwarp_pe": "3dQwarp -plusminus",
                "ffs_workhard": "ffs_blipflip (default)", "ffs": "ffs_blipflip -fast"},
        references=("raw", "topup", "ref", "qwarp_pe", "ref_qwarp_pe"),
        metrics=(
            Metric("consistency.updown_r_{tool}", "Corrected up vs down, r", better="higher",
                   note="The two corrected images should be one image; raw shows the start."),
            Metric("consistency.updown_nrms_{tool}", "Corrected up vs down, normalised RMS"),
            Metric("warp.updown_r_{tool}", "Up vs down from each tool's warp alone, r",
                   better="higher",
                   note="Every warp through one resampler that rescales brightness by the "
                   "stretch. Head motion the tool also fitted is not applied."),
            Metric("reference.field_r_workhard", "Field, r with topup's (default)",
                   better="higher"),
            Metric("reference.field_median_abs_diff_hz_workhard",
                   "Field, median |difference| from topup (Hz, default)"),
            Metric("reference.field_r", "Field, r with topup's (-fast)", better="higher"),
            Metric("reference.field_median_abs_diff_hz",
                   "Field, median |difference| from topup (Hz, -fast)"),
            Metric("reference.field_r_qwarp_pe", "3dQwarp's field (PE displacement), r with topup's",
                   better="higher"),
        ),
        speedup=(("ffs_workhard", "ref"), ("ffs", "ref"), ("ffs_workhard", "ref_qwarp_pe")),
        timing_marks=(("ref", "nthr"),),  # one core before 12-23
        code=("fastfuncstuff.cli.blipflip", "fastfuncstuff.benchmark.checks.blipflip"),
        judged=(
            ("consistency.updown_nrms_{tool}", "ffs_workhard", "topup", 0.005),
        ),
        info=(
            ("reference.field_r_workhard", "", ""),
            ("consistency.updown_nrms_{tool}", "ffs_workhard", "topup"),
        ),
    )  # fmt: skip

    def plan(self, manifest, index, n):
        """Up to ``n`` pairs per fmap acquisition label, distinct subjects first."""
        groups: dict[tuple, list[census.BidsName]] = {}
        for nm in index.names:
            if nm.datatype != "fmap" or nm.suffix != "epi" or nm.ext not in census._IMAGE_EXT:
                continue
            if nm.ent.get("part") == "phase" or nm.ent.get("echo", "1") != "1":
                continue
            k = tuple(nm.ent.get(e) for e in ("sub", "ses", "acq", "run"))
            groups.setdefault(k, []).append(nm)
        by_acq: dict[str | None, list[tuple]] = {}
        for k, files in groups.items():
            dirs = {f.ent.get("dir") for f in files}
            if len(files) >= 2 and len(dirs) >= 2:
                by_acq.setdefault(k[2], []).append(k)
        ds = manifest["dataset_id"]
        units = []
        for acq, keys in sorted(by_acq.items(), key=lambda kv: str(kv[0])):
            order = sorted(keys, key=lambda k: _stable_rank(ds, str(acq), *map(str, k)))
            picked, subs = [], set()
            for k in order:
                if len(picked) < n and k[0] not in subs:
                    picked.append(k)
                    subs.add(k[0])
            for k in order:
                if len(picked) < n and k not in picked:
                    picked.append(k)
            for k in picked:
                files = sorted(groups[k], key=lambda f: f.ent.get("dir", ""))
                # One file per direction: the first of each.
                seen, pair = set(), []
                for f in files:
                    if f.ent.get("dir") not in seen:
                        seen.add(f.ent.get("dir"))
                        pair.append(f)
                pair = pair[:2]
                inputs = []
                for f in pair:
                    inputs.append(f.rel)
                    inputs += [m.rel for m in index.matching(f, ".json")]
                key = {"acq": f"fmap-{acq or 'epi'}", "sub": k[0], "ses": k[1], "run": k[3]}
                units.append((key, inputs))
        return units

    def run(self, key, inputs, work, device):
        import nibabel as nib

        images = [rel for rel in inputs if not rel.endswith(".json")]
        if len(images) != 2:
            raise ValueError(f"expected 2 images, got {images}")
        work.mkdir(parents=True, exist_ok=True)
        ref, ffs = work / "topup", work / "ffs"
        ref.mkdir(exist_ok=True)
        ffs.mkdir(exist_ok=True)
        log = work / "commands.log"

        # Frozen input: first volume of each, cropped to even dims, saved once.
        vols, pes, ro = [], [], []
        affine = None
        for rel in images:
            img = nib.Nifti1Image.from_filename(str(inputs[rel]))
            data = np.asarray(img.dataobj, dtype=np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            meta = _meta(
                [inputs[r] for r in inputs if r.endswith(".json") and self._applies(r, rel)]
            )
            meta.update(self.curation.get("sidecar") or {})
            meta.update(self.file_overrides(rel))
            if _is_phase_image(meta, data):
                raise NotApplicableError(
                    f"{rel} is a phase image (ImageType={meta.get('ImageType')}), not magnitude EPI"
                )
            pe = meta.get("PhaseEncodingDirection")
            if not pe:
                raise ValueError(f"no PhaseEncodingDirection for {rel}")
            pes.append(pe)
            n_pe = data.shape[{"i": 0, "j": 1, "k": 2}[pe[0]]]
            ro.append(total_readout_time(meta, n_pe=n_pe))
            vols.append(data)
            affine = img.affine
        if pes[0][0] != pes[1][0] or pes[0] == pes[1]:
            raise ValueError(f"not a reverse-PE pair: {pes}")
        even = tuple(s - (s % 2) for s in vols[0].shape)
        vols = [v[: even[0], : even[1], : even[2]] for v in vols]
        readout = ro[0] or ro[1]
        ro_note = (
            "sidecar" if readout else "missing: 0.05 s assumed (Hz scale arbitrary, same for both)"
        )
        if readout and not 0.01 <= readout <= 0.2:
            # topup refuses outside 0.01-0.2 s (ds001499 sidecars say 0.00065 s); field r and
            # up/down consistency do not depend on the scale, only the Hz numbers do
            ro_note = f"implausible sidecar {readout:g} s: 0.05 s assumed (Hz scale arbitrary)"
            readout = None
        readout = readout or 0.05
        up, down = work / "up.nii.gz", work / "down.nii.gz"
        for p, v in ((up, vols[0]), (down, vols[1])):
            nib.save(nib.Nifti1Image(v, affine), p)
        both = work / "both.nii.gz"
        nib.save(nib.Nifti1Image(np.stack(vols, -1), affine), both)
        acqp = work / "acqparams.txt"
        acqp.write_text(
            "".join(f"{' '.join(map(str, _pe_vector(pe)))} {readout:.6f}\n" for pe in pes)
        )

        res = UnitResult()
        threads = cpu_threads()
        if self.with_reference:
            t_ref = timed(
                ["topup", f"--imain={both}", f"--datain={acqp}", f"--config={TOPUP_CONFIG}",
                 *topup_threads(threads),
                 f"--out={ref / 'tu'}", f"--fout={ref / 'field'}", f"--iout={ref / 'unwarped'}"],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append(("ref", "cpu", t_ref, threads))
        qw_dir = None
        if self.with_reference and self.qwarp_arm and available(QWARP_PM):
            qw_dir = self._run_qwarp(up, down, pes[0], work, log, res, threads)
        for side, args in FFS_VARIANTS.items():
            out = work / side
            out.mkdir(exist_ok=True)
            t_ffs = timed(
                ["ffs_blipflip", "-blip_up", str(up), "-blip_down", str(down), "-pe_dir", pes[0],
                 "-readout", f"{readout:.6f}", *args, "-prefix", str(out / "dc"), "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append((side, device.split(",")[0], t_ffs, ffs_threads(device)))

        def load(p: Path) -> np.ndarray:
            return np.asarray(nib.Nifti1Image.from_filename(str(p)).dataobj, dtype=np.float64)

        ff_field = load(ffs / "dc_field.nii.gz")
        ff_unw = load(ffs / "dc_unwarped.nii.gz")
        if ff_unw.ndim == 4 and ff_unw.shape[-1] != 2 and ff_unw.shape[0] == 2:
            ff_unw = np.moveaxis(ff_unw, 0, -1)
        raw = np.stack(vols, -1).astype(np.float64)

        ff_mean = ff_unw.mean(-1)
        if self.with_reference:
            tu_field = load(ref / "field.nii.gz")
            tu_unw = load(ref / "unwarped.nii.gz")  # (x, y, z, 2)
            mean_tu = tu_unw.mean(-1)
            thr = 0.1 * np.percentile(mean_tu, 98)
            mask = (mean_tu > thr) & (ff_mean > thr)
        else:
            thr = 0.1 * np.percentile(ff_mean, 98)
            mask = ff_mean > thr

        def consistency(pair: np.ndarray) -> tuple[float, float]:
            a, b = pair[..., 0][mask], pair[..., 1][mask]
            return _r(a, b), float(np.sqrt(np.mean((a - b) ** 2)) / np.mean((a + b) / 2))

        r_raw, nrms_raw = consistency(raw)
        r_ff, nrms_ff = consistency(ff_unw)
        wh_field = load(work / "ffs_workhard" / "dc_field.nii.gz")
        wh_unw = load(work / "ffs_workhard" / "dc_unwarped.nii.gz")
        if wh_unw.ndim == 4 and wh_unw.shape[-1] != 2 and wh_unw.shape[0] == 2:
            wh_unw = np.moveaxis(wh_unw, 0, -1)
        r_wh, nrms_wh = consistency(wh_unw)
        pe_ax = {"i": 0, "j": 1, "k": 2}[pes[0][0]]
        up_sign = -1.0 if pes[0].endswith("-") else 1.0

        def warp_r(shift_up: np.ndarray, shift_down: np.ndarray) -> float:
            a = pull_along_pe(raw[..., 0], shift_up, pe_ax)
            return _r(a[mask], pull_along_pe(raw[..., 1], shift_down, pe_ax)[mask])

        def field_r(field_hz: np.ndarray) -> float:  # topup's sign: along the PE polarity
            shift = up_sign * readout * field_hz
            return warp_r(shift, -shift)

        warp = {"updown_r_raw": r_raw, "updown_r_ffs": field_r(ff_field),
                "updown_r_ffs_workhard": field_r(wh_field)}  # fmt: skip
        cons: dict[str, float] = {
            "updown_r_raw": r_raw, "updown_r_ffs": r_ff,
            "updown_nrms_raw": nrms_raw, "updown_nrms_ffs": nrms_ff,
            "updown_r_ffs_workhard": r_wh, "updown_nrms_ffs_workhard": nrms_wh,
        }  # fmt: skip
        if self.with_reference:
            r_tu, nrms_tu = consistency(tu_unw)
            cons["updown_r_topup"] = r_tu
            cons["updown_nrms_topup"] = nrms_tu
            warp["updown_r_topup"] = field_r(tu_field)
            fdiff = (ff_field - tu_field)[mask]
            res.metrics["reference"] = {
                "field_r": _r(ff_field[mask], tu_field[mask]),
                "field_median_abs_diff_hz": float(np.median(np.abs(fdiff))),
                "field_p95_abs_diff_hz": float(np.percentile(np.abs(fdiff), 95)),
                "field_topup_p95_abs_hz": float(np.percentile(np.abs(tu_field[mask]), 95)),
                "corrected_mean_r": _r(ff_mean[mask], mean_tu[mask]),
                "field_r_workhard": _r(wh_field[mask], tu_field[mask]),
                "field_median_abs_diff_hz_workhard": float(
                    np.median(np.abs((wh_field - tu_field)[mask]))
                ),
                "mask_voxels": float(mask.sum()),
            }
            res.artifacts += [
                (ref / "unwarped.nii.gz", "regenerable"),
                (ref / "field.nii.gz", "keep"),
                (ref / "tu_movpar.txt", "keep"),
            ]
            res.provenance["ref"] = {"tool": "topup", "config": TOPUP_CONFIG, "fsl": _fsl_version()}
        else:
            res.metrics["reference"] = {"mask_voxels": float(mask.sum())}
        if qw_dir is not None:
            qw_unw = np.stack([load(qw_dir / "up_dc.nii.gz"), load(qw_dir / "down_dc.nii.gz")], -1)
            cons["updown_r_qwarp_pe"], cons["updown_nrms_qwarp_pe"] = consistency(qw_unw)
            qw_field = _pe_field_hz(qw_dir / "blip_warp_For_WARP.nii.gz", up, pes[0], readout)
            qw_rev = _pe_field_hz(qw_dir / "blip_warp_Rev_WARP.nii.gz", up, pes[0], readout)
            warp["updown_r_qwarp_pe"] = warp_r(qw_field * readout, qw_rev * readout)
            ref_m = res.metrics["reference"]
            if self.with_reference:
                r_q = _r(qw_field[mask], tu_field[mask])
                # the warp's sign convention is AFNI's own: score the field's shape
                ref_m["field_r_qwarp_pe"] = abs(r_q)
                ref_m["field_sign_qwarp_pe"] = float(np.sign(r_q))
                ref_m["corrected_mean_r_qwarp_pe"] = _r(qw_unw.mean(-1)[mask], mean_tu[mask])
            res.artifacts += [(qw_dir / "up_dc.nii.gz", "regenerable"),
                              (qw_dir / "down_dc.nii.gz", "regenerable"),
                              (qw_dir / "blip_warp_For_WARP.nii.gz", "keep")]  # fmt: skip
            res.provenance["ref_qwarp_pe"] = {"tool": "3dQwarp -plusminus", "args": qwarp_args(pes[0]),
                                           "version": QWARP_PM.version(),
                                           "recipe": "afni_proc.py -blip_reverse_dset, "
                                           "-minpatch 7, PE axis only"}  # fmt: skip
        res.metrics["consistency"] = cons
        res.metrics["warp"] = warp

        for p in (both, up, down, ffs / "dc_unwarped.nii.gz",
                  ffs / "dc_warp.nii.gz", ffs / "dc_invwarp.nii.gz",
                  *(work / "ffs_workhard" / f"dc_{n}.nii.gz" for n in ("unwarped", "warp", "invwarp"))):  # fmt: skip
            res.artifacts.append((p, "regenerable"))
        for p in (ffs / "dc_field.nii.gz", ffs / "dc_mean.nii.gz",
                  work / "ffs_workhard" / "dc_field.nii.gz", acqp, log):  # fmt: skip
            res.artifacts.append((p, "keep"))
        res.provenance["ffs"] = {
            "tool": "ffs_blipflip",
            **ffs_version(),
            "args": FFS_ARGS,
            "variants": FFS_VARIANTS,
            "device": device,
        }
        res.provenance["inputs_prep"] = {
            "volume": "first of each", "cropped_to": list(even), "pe": pes, "readout": ro_note,
        }  # fmt: skip
        return res

    def _run_qwarp(
        self, up: Path, down: Path, pe: str, work: Path, log: Path, res, threads
    ) -> Path:
        """afni_proc's blip steps on the frozen pair, timed whole: automask both, the
        midpoint warp, each image through its half (``up`` is the forward/base)."""
        d = work / "qwarp"
        d.mkdir(exist_ok=True)
        mu, md = d / "up_masked.nii.gz", d / "down_masked.nii.gz"
        warp = d / "blip_warp.nii.gz"
        cmds = [
            ["3dAutomask", "-overwrite", "-prefix", str(d / "mask_up.nii.gz"), "-apply_prefix", str(mu), str(up)],
            ["3dAutomask", "-overwrite", "-prefix", str(d / "mask_down.nii.gz"), "-apply_prefix", str(md), str(down)],
            ["3dQwarp", "-overwrite", *qwarp_args(pe), "-source", str(md), "-base", str(mu), "-prefix", str(warp)],
            ["3dNwarpApply", "-overwrite", "-quintic", "-nwarp", str(d / "blip_warp_For_WARP.nii.gz"),
             "-source", str(up), "-prefix", str(d / "up_dc.nii.gz")],
            ["3dNwarpApply", "-overwrite", "-quintic", "-nwarp", str(d / "blip_warp_Rev_WARP.nii.gz"),
             "-source", str(down), "-prefix", str(d / "down_dc.nii.gz")],
        ]  # fmt: skip
        t = sum(timed(c, work, log, timeout_s=self.timeout_s) for c in cmds)
        res.timings.append(("ref_qwarp_pe", "cpu", t, threads))
        return d

    @staticmethod
    def _applies(json_rel: str, image_rel: str) -> bool:
        j, i = census.parse_name(json_rel), census.parse_name(image_rel)
        return j is not None and i is not None and census._applies(j, i)


def _pe_field_hz(warp_path: Path, grid: Path, pe: str, readout: float) -> np.ndarray:
    """An AFNI half-warp as a field in Hz: its displacement along the phase-encoding axis
    (mm, DICOM order in the file, so x and y flip into the image's RAS) over the voxel
    size and the readout time. 3dQwarp moves voxels in all three directions; only the PE
    component is a field. The warp sits on 3dQwarp's padded grid: it is cut back to
    ``grid``'s, which shares its axes and voxel size."""
    import nibabel as nib

    img = nib.Nifti1Image.from_filename(str(warp_path))
    g = nib.Nifti1Image.from_filename(str(grid))
    i0 = np.rint(np.linalg.solve(img.affine, g.affine[:, 3])[:3]).astype(int)
    cut = tuple(slice(a, a + n) for a, n in zip(i0, g.shape[:3], strict=True))
    disp = np.asarray(img.dataobj, dtype=np.float64).reshape(*img.shape[:3], 3)[cut]
    disp = disp * np.array([-1.0, -1.0, 1.0])
    col = np.asarray(img.affine, float)[:3, {"i": 0, "j": 1, "k": 2}[pe[0]]]
    vox = float(np.linalg.norm(col))
    return (disp @ (col / vox)) / vox / readout


def _fsl_version() -> str:
    try:
        return (Path(os.environ.get("FSLDIR", "")) / "etc" / "fslversion").read_text().strip()
    except OSError:
        return ""
