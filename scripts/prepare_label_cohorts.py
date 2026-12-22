"""LPBA40 and IBSR18 as NIfTI cohorts: one brain and one label map per subject, on one grid.

    prepare_label_cohorts.py RAW OUT      RAW holds LPBA40/ and IBSR18/ as downloaded

LPBA40's labels live in "delineation space", but the stripped brain shipped there has no
cerebellum or brainstem. The native one does, so it is resampled (once) onto the label grid
through the AIR matrix. Images are neurological: x runs left to right.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from fastfuncstuff.processing.affine import apply_affine_interp

# The delineation grid is a rigid fit to MNI305; Analyze carries no origin, so use the
# 181x217x181 template's own.
DELINEATION = np.array([[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)


def read_analyze(stem: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = stem.with_name(stem.name + ".hdr").read_bytes()
    hdr = nib.AnalyzeHeader(raw[:348], endianness="<" if raw[0] == 0x5C else ">")
    shape = tuple(int(n) for n in hdr["dim"][1:4])
    data = gzip.decompress(stem.with_name(stem.name + ".img.gz").read_bytes())
    vol = np.frombuffer(data, hdr.get_data_dtype()).reshape(shape, order="F")
    return vol, np.asarray(hdr.get_zooms()[:3], float)


def read_air(path: Path, native_vox: np.ndarray) -> np.ndarray:
    """delineation voxel -> native voxel.

    AIR stores the inverse of what the file name says ("invert_air" is in its comment), in
    units of the native image's smallest voxel edge.
    """
    e = np.frombuffer(path.read_bytes()[:128], "<f8").reshape(4, 4).T
    cubic = np.diag([*(native_vox / native_vox.min()), 1.0])
    return np.linalg.inv(e @ cubic)


def resample(vol: np.ndarray, to_native: np.ndarray, shape, interp: str) -> np.ndarray:
    t = torch.from_numpy(vol.astype(np.float32).transpose(2, 1, 0).copy())
    m = torch.from_numpy(to_native).float()
    out = apply_affine_interp(t, m, interp=interp, output_shape=shape[::-1], zero_outside=True)
    return out.numpy().transpose(2, 1, 0)


def save(vol: np.ndarray, affine: np.ndarray, path: Path, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(dtype, np.integer):
        vol = np.rint(vol)
    img = nib.Nifti1Image(vol.astype(dtype), affine)
    img.header.set_xyzt_units("mm")
    img.set_sform(affine, 2)
    img.set_qform(affine, 2)
    nib.save(img, path)


def lpba40(raw: Path, out: Path) -> dict:
    report = {}
    for d in sorted((raw / "delineation_space").glob("S??")):
        s = d.name
        nat = raw / "native_space" / s
        labels, _ = read_analyze(d / f"{s}.delineation.structure.label")
        theirs, _ = read_analyze(d / f"{s}.delineation.skullstripped")
        brain, vox = read_analyze(nat / f"{s}.native.brain.bfc")
        mask, _ = read_analyze(nat / f"{s}.native.brain.mask")
        head, _ = read_analyze(nat / f"{s}.native.mri")
        tissue, _ = read_analyze(nat / "tissue" / f"{s}.native.tissue")
        m = read_air(nat / "transforms" / f"{s}.delineation.to.native.air", vox)
        inside = resample(mask > 0, m, labels.shape, "linear") > 0.5
        warped = np.clip(resample(brain, m, labels.shape, "wsinc5"), 0, None) * inside
        sid = s.lower()
        save(warped, DELINEATION, out / "cohorts/LPBA40" / f"{sid}.nii.gz", np.int16)
        save(labels, DELINEATION, out / "cohorts/LPBA40" / f"{sid}_seg.nii.gz", np.uint8)
        extra = out / "extra/LPBA40"
        full = np.clip(resample(head, m, labels.shape, "wsinc5"), 0, None)
        save(full, DELINEATION, extra / f"{sid}_head.nii.gz", np.int16)
        pv = resample(tissue, m, labels.shape, "linear")
        save(pv, DELINEATION, extra / f"{sid}_tissue.nii.gz", np.float32)
        x = np.arange(labels.shape[0])[:, None, None]
        lab = (labels > 0) & (labels < 181)
        left, right = lab & (labels % 2 == 1), lab & (labels % 2 == 0)
        both = theirs > 0
        report[sid] = {
            "native_vox": vox.round(4).tolist(),
            "r_with_shipped_brain": float(np.corrcoef(warped[both], theirs[both])[0, 1]),
            "labels": int(len(np.unique(labels)) - 1),
            "labelled_outside_brain": float((~inside & (labels > 0)).sum() / (labels > 0).sum()),
            "cerebellum_brainstem_in_brain": float(inside[labels >= 181].mean()),
            "cerebellum_in_shipped_brain": float(both[labels >= 181].mean()),
            "left_x": float((x * left).sum() / left.sum()),
            "right_x": float((x * right).sum() / right.sum()),
        }
        print(sid, report[sid], flush=True)
    return report


def ibsr18(raw: Path, out: Path) -> dict:
    report = {}
    for d in sorted(raw.rglob("IBSR_??")):
        if not d.is_dir():
            continue
        s, sid = d.name, "i" + d.name[-2:]

        def load(kind: str, s=s, d=d):
            img = nib.as_closest_canonical(nib.load(d / f"{s}_{kind}.nii.gz"))
            return np.asarray(img.dataobj).squeeze(), img.affine

        brain, aff = load("ana_strip")
        labels, la = load("seg_ana")
        head, ha = load("ana")
        tri, _ = load("segTRI_fill_ana")
        tri_raw, _ = load("segTRI_ana")
        mask, _ = load("ana_brainmask")
        save(brain, aff, out / "cohorts/IBSR18" / f"{sid}.nii.gz", np.int16)
        save(labels, aff, out / "cohorts/IBSR18" / f"{sid}_seg.nii.gz", np.uint8)
        extra = out / "extra/IBSR18"
        save(head, aff, extra / f"{sid}_head.nii.gz", np.int16)
        save(tri, aff, extra / f"{sid}_tissue.nii.gz", np.uint8)
        save(tri_raw, aff, extra / f"{sid}_tissue_nofill.nii.gz", np.uint8)
        save(mask > 0, aff, extra / f"{sid}_mask.nii.gz", np.uint8)
        b = brain > 0
        x = np.arange(labels.shape[0])[:, None, None]
        lw, rw = labels == 2, labels == 41
        report[sid] = {
            "vox": np.abs(np.diag(aff)[:3]).round(4).tolist(),
            "shape": list(brain.shape),
            "affines_agree": bool(np.allclose(aff, la) and np.allclose(aff, ha, atol=0.02)),
            "r_head_vs_strip": float(np.corrcoef(head[b], brain[b])[0, 1]),
            "labels": np.unique(labels).tolist(),
            "labelled_outside_brain": float((~b & (labels > 0)).sum() / (labels > 0).sum()),
            "left_x": float((x * lw).sum() / lw.sum()),
            "right_x": float((x * rw).sum() / rw.sum()),
        }
        print(sid, report[sid], flush=True)
    return report


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    result = {"LPBA40": lpba40(raw / "LPBA40", out), "IBSR18": ibsr18(raw / "IBSR18", out)}
    (out / "checks.json").write_text(json.dumps(result, indent=1))
