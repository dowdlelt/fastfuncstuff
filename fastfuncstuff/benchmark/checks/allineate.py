"""allineate: ffs_allineate against AFNI's EPI-to-anatomy recipe, mean EPI to the T1w.

Unit: one run. Frozen inputs: the run's mean (3dTstat) and the subject's T1w stripped
once by ``ffs_segment -brain`` (bias-corrected, inside GM+WM+CSF > 0.95). Not
3dSkullStrip: on a 7T T1 (ds004645) it removed the cerebellum, occipital and inferior
temporal lobes, where the slab EPI sat.

Reference: align_epi_anat.py as afni_proc.py runs it (anat2epi, EPI strip by 3dAutomask,
-volreg off -tshift off, ``-anat_has_skull no`` as after @SSwarper) with the options
afni_proc's help recommends for EPI to anatomy, ``-cost lpc+ZZ -giant_move``. On an EPI
that covers only part of the brain the plain centre-of-mass shift drags the slab to the
brain's middle, so the matching ``-partial_*`` flag limits cmass to the covered axes
(AFNI's own advice; see ``partial_axes``). Both tools fit rigid (``-rigid_body`` /
``-rigid``), as autoproc does; their 12-parameter default is not what anyone here aligns an
EPI to its own T1 with. Its EPI-to-anatomy matrix is applied to the
mean with wsinc5 on the T1 grid, as ffs writes its own output. ffs_allineate runs rigid LPC, LPA and auto with the same source mask and interpolation. Bare 3dAllineate is not run: EPI to
anatomy is align_epi_anat's job, not 3dAllineate's (it aligned 24 of 51 units here), so
it measured misuse rather than AFNI.

Judge (reference): RMS displacement in mm between ffs's and the reference's affines over
the stripped T1's brain voxels, and the correlation of the two aligned means. ffs_allineate's
search is stochastic (CMA-ES), so a unit is one draw: report the distribution over
units, not a per-unit pass.

Judge (yardstick): each tool's aligned mean scored against the stripped T1 by one
program (3dAllineate -allcostX -nocmass, no source automask: with it ls is 0.52 for an
image against itself). Histogram costs (hel, nmi, mi) are the comparison, since neither
tool optimises them; AFNI's allcostX lpc/lpa/ls are recorded too (lpc reads normally on
real pairs, -0.54 for a bare 3dAllineate fit on the first unit, but +24 for an image against
itself, so not for self-pairs). Lower is better except mi (AFNI prints it unsigned).

Judge (truth, tissue boundary): none of the above sees a fit that moves the data off the
brain. allcostX scores only the voxels the two images share, so on the ds004645 slab it
preferred a bare 3dAllineate fit (-0.17) with the slab off the brain over ffs's on-brain fit
(-0.07). Two checks that need no cost either tool optimises: the share of the aligned
EPI's bright voxels inside the T1 brain (dilated 3 mm), and the GM-WM contrast of the
aligned EPI across the T1's WM boundary (c2 = 0.5), sampled 1.5 mm either side along the
boundary normal. T2*-weighted GM is brighter than WM, so a right fit reads positive and a
wrong one near zero; only boundary points inside the EPI's field of view count, so slabs
are judged where they are.

Judge (truth, edges; recorded, no verdict yet): the tissue judge needs GM brighter than WM,
which short-TR EPI does not have (TR 0.556 ds006947: boundary pos_frac 0.50 even at the
right pose, 12-04). Edges need no contrast sign: the correlation of the aligned EPI's
gradient magnitude with the stripped T1's, inside the brain and the EPI's field of view
(the stripped T1 keeps a defaced face's block mosaic out of it). A shift control (the pose
must beat itself moved 2-8 mm) was tried and dropped: distorted EPI is never a clean rigid
edge optimum, and 2 mm shifts beat visibly right poses on 2 of 3 ds006947 units.

The headers' own pose ("header": same world coordinates, no fit) is scored like a tool, and
every fit records how far it moved from it: same-session headers are often right (ds006947),
but not always, so the bench measures when they can be trusted.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np

from ..arms import NIIMATH, available
from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from .base import (
    Check,
    UnitResult,
    afni_version,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
)

# Rigid (6 DoF) for both tools: an EPI and a T1 of one head differ by pose, not by scale or
# shear (distortion is not affine), and autoproc's own EPI->anat step is -rigid. Both tools
# default to a 12-parameter affine (align_epi_anat's -Allineate_opts carries -warp aff),
# which let align_epi_anat scale Forest unit 662 by 1.13 to fit a slab.
FFS_ARMS = {
    side: ["-rigid", "-cost", cost, "-source_automask", "-final", "wsinc5"]
    for side, cost in (("ffs", "lpc"), ("ffs_lpa", "lpa"), ("ffs_auto", "auto"))
}
ARGS = FFS_ARMS["ffs"]
# lpa (|local r|) as a second ffs arm: on contrast-free short-TR EPI lpc has no inverse
# contrast to find and slid ds006947 slabs 23-72 mm off; lpa landed on the header pose (12-04).
NIIMATH_LPC = ["-cost", "lpc", "-source_automask"]  # niimath on align_epi_anat's (and ffs's) cost

# align_epi_anat.py as afni_proc.py writes it (db_mod.py, align block) plus the options
# its help recommends for EPI to anatomy; the -partial_* flag is added per unit.
AEA_ARGS = ["-anat2epi", "-epi2anat", "-epi_base", "0", "-epi_strip", "3dAutomask",
            "-anat_has_skull", "no", "-volreg", "off", "-tshift", "off",
            "-cost", "lpc+ZZ", "-giant_move", "-rigid_body", "-suffix", "_al"]  # fmt: skip

# An EPI axis shorter than this share of the brain's extent along the same world axis
# counts as partial. Measured on the benchmark's EPIs (11-25): whole-brain runs span
# 119-149 mm in I-S, slabs 30-104 mm (HiHiFaces, ds004645); a T1 brain is ~140 mm.
PARTIAL_FRAC = 0.8
PARTIAL_FLAG = {"z": "-partial_axial", "y": "-partial_coronal", "x": "-partial_sagittal"}


YARD_COSTS = ("hel", "nmi", "mi", "lpc", "lpa", "ls")

# Tissue-judge verdict. Set on 10 fits known right or wrong by eye (ds002785, ds006926,
# ds004645 slabs; 11-24): right fits read in-brain 0.87-0.97 and positive-contrast share
# 0.64-0.85, wrong ones 0.00-0.20 and ~0.50 (or too few boundary points to score).
IN_BRAIN_MIN = 0.7
POS_FRAC_MIN = 0.6


def parse_allcost(text: str) -> dict[str, float]:
    """``name = value`` lines of 3dAllineate -allcostX output."""
    out = {}
    for ln in text.splitlines():
        parts = ln.split("=")
        if len(parts) == 2 and parts[0].strip() in YARD_COSTS:
            out[parts[0].strip()] = float(parts[1])
    return out


def read_aff12(path) -> np.ndarray:
    """4x4 from the last row of an AFNI .aff12.1D (DICOM/RAI, base -> source)."""
    rows = [ln.split() for ln in open(path) if ln.strip() and not ln.lstrip().startswith("#")]
    m = np.eye(4)
    m[:3, :] = np.asarray(rows[-1][:12], dtype=float).reshape(3, 4)
    return m


def write_aff12(path, m: np.ndarray) -> None:
    Path(path).write_text(" ".join(f"{v:.8g}" for v in m[:3].ravel()) + "\n")


def world_to_aff12(m: np.ndarray, base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """A fixed-world -> moving-world map (NIfTI RAS mm) as AFNI's base -> source aff12, which
    works in each dataset's cardinal (de-obliqued) frame and in DICOM RAI."""
    from ...processing.nwarpforge import compute_cardinal_affine

    cb, cs = compute_cardinal_affine(base_affine), compute_cardinal_affine(source_affine)
    ras = cs @ np.linalg.inv(source_affine) @ m @ base_affine @ np.linalg.inv(cb)
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ ras @ flip


def header_aff12(base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """The aff12 of the headers' own placement: both images where their headers put them."""
    return world_to_aff12(np.eye(4), base_affine, source_affine)


def edge_alignment(
    epi: np.ndarray, t1: np.ndarray, brain: np.ndarray, vox_mm, sigma_mm: float = 1.5
) -> float:
    """Edge agreement of an aligned EPI with the stripped T1 (same grid), sign-free: the
    correlation of the two gradient magnitudes (both blurred ``sigma_mm``) over the brain
    dilated 3 mm, inside the EPI's field of view shrunk by 3 blurs so the slab's own cut
    edge never counts."""
    from scipy import ndimage

    vox = np.asarray(vox_mm, dtype=float)
    step = max(1, int(round(1.6 / float(vox.mean()))))  # work near 1.6 mm: edges, not texture

    def grad(v):
        v = ndimage.gaussian_filter(np.asarray(v, dtype=np.float32), sigma_mm / vox)
        v = v[::step, ::step, ::step]
        return np.sqrt(sum(ndimage.sobel(v, a) ** 2 for a in range(3)))

    fov = np.abs(epi) > 1e-6 * float(np.abs(epi).max() or 1.0)
    grown = ndimage.binary_dilation(brain, iterations=max(1, round(3.0 / float(vox.mean()))))
    vs = vox * step
    fov_s = fov[::step, ::step, ::step]
    shrink = max(1, int(round(3 * sigma_mm / float(vs.mean()))))
    region = ndimage.binary_erosion(fov_s, iterations=shrink) & grown[::step, ::step, ::step]
    if region.sum() < 500:
        return float("nan")
    x, y = grad(epi)[region], grad(t1)[region]
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30))


def niimath_json_to_aff12(path, base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """niimath -allineate -savemat (fixed world -> moving world, true NIfTI RAS mm) as AFNI's
    base -> source aff12: the same direction, but AFNI works in each dataset's cardinal
    (de-obliqued) frame and in DICOM RAI. On an oblique EPI the two differ by the obliquity
    (37 degrees on ds000030 sub-50056), so a plain axis flip is not enough."""
    import json

    m = np.asarray(json.loads(Path(path).read_text())["fixed_to_moving"], dtype=float)
    return world_to_aff12(m, base_affine, source_affine)


def epi_in_brain(epi: np.ndarray, brain: np.ndarray, vox_mm, dilate_mm: float = 3.0) -> float:
    """Share of the aligned EPI's bright voxels (> 30% of its 98th percentile) inside
    ``brain`` dilated by ``dilate_mm`` (scalp and dura sit just outside a strip)."""
    from scipy import ndimage

    pos = epi[epi > 0]
    if pos.size == 0:
        return float("nan")
    bright = epi > 0.3 * np.percentile(pos, 98)
    it = max(1, round(dilate_mm / float(np.mean(vox_mm))))
    grown = ndimage.binary_dilation(brain, iterations=it)
    return float((bright & grown).sum() / max(1, bright.sum()))


def boundary_contrast(
    epi: np.ndarray,
    wm: np.ndarray,
    brain: np.ndarray,
    vox_mm,
    d_mm: float = 1.5,
    max_pts: int = 200_000,
) -> dict[str, float]:
    """GM-WM contrast of ``epi`` across the WM boundary of ``wm`` (posterior, same grid).

    Per boundary point: (gm - wm) / mean(gm, wm) of the EPI sampled ``d_mm`` outside and
    inside along the c2 gradient. Points whose samples fall outside the EPI's field of
    view (zero) are dropped. Returns the median contrast, the share of positive points
    and the point count (a slab that misses the brain has few).
    """
    from scipy import ndimage

    vox = np.asarray(vox_mm, dtype=float)
    g = np.stack(np.gradient(ndimage.gaussian_filter(wm.astype(np.float32), 1.0)), 0)
    g /= vox[:, None, None, None]  # per mm
    pts = np.argwhere((wm > 0.4) & (wm < 0.6) & brain)
    if len(pts) > max_pts:
        pts = pts[:: len(pts) // max_pts + 1]
    gp = g[:, pts[:, 0], pts[:, 1], pts[:, 2]].T
    norm = np.linalg.norm(gp, axis=1)
    keep = norm > 1e-6
    pts, n = pts[keep], gp[keep] / norm[keep, None]  # n points into WM
    step = d_mm * n / vox  # voxels
    out_wm = ndimage.map_coordinates(epi, (pts + step).T, order=1, mode="constant")
    out_gm = ndimage.map_coordinates(epi, (pts - step).T, order=1, mode="constant")
    ok = (out_wm > 0) & (out_gm > 0)
    if ok.sum() < 100:
        return {"contrast": float("nan"), "pos_frac": float("nan"), "n_pts": float(ok.sum())}
    c = (out_gm[ok] - out_wm[ok]) / (0.5 * (out_gm[ok] + out_wm[ok]))
    return {"contrast": float(np.median(c)), "pos_frac": float((c > 0).mean()),
            "n_pts": float(ok.sum())}  # fmt: skip


def _session(rel: str) -> str | None:
    m = re.search(r"(?:^|/)ses-([^/_]+)", rel)
    return m.group(1) if m else None


def _is_inversion(name) -> bool:
    return "inv" in name.ent or bool(re.fullmatch(r"inv-?\d+", name.ent.get("acq", "").lower()))


def partial_axes(epi_affine, epi_shape, brain_affine, brain_mask, frac=PARTIAL_FRAC) -> str:
    """World axes ("x", "y", "z", RAS order) along which the EPI's field of view is shorter
    than ``frac`` of the brain's extent.

    Each EPI voxel axis is assigned to the world axis it points along most (an oblique slab
    is still partial along its own short axis, whose world bounding box is inflated by the
    tilt); its length is compared to the brain mask's world extent on that axis."""
    from nibabel.affines import apply_affine

    a = np.asarray(epi_affine, dtype=float)[:3, :3]
    vox = np.sqrt((a**2).sum(0))
    ijk = np.argwhere(brain_mask)
    if ijk.size == 0:
        raise ValueError("empty brain mask — segmentation produced no brain voxels")
    w = apply_affine(brain_affine, ijk)
    bvox = np.sqrt((np.asarray(brain_affine)[:3, :3] ** 2).sum(0))
    brain_ext = w.max(0) - w.min(0) + bvox.mean()
    out = set()
    for i in range(3):
        ax = int(np.argmax(np.abs(a[:, i])))
        if vox[i] * epi_shape[i] < frac * brain_ext[ax]:
            out.add("xyz"[ax])
    return "".join(sorted(out))


def partial_flag(axes: str) -> list[str]:
    """align_epi_anat.py's flag for ``partial_axes``: one partial axis has its own flag
    (cmass then moves only along the covered axes), more than one leaves AFNI to judge."""
    if not axes:
        return []
    return [PARTIAL_FLAG[axes]] if len(axes) == 1 else ["-partial_coverage"]


def rms_displacement(m1: np.ndarray, m2: np.ndarray, pts_rai: np.ndarray) -> float:
    d = (m1 - m2)[:3] @ np.c_[pts_rai, np.ones(len(pts_rai))].T
    return float(np.sqrt((d**2).sum(0).mean()))


class AllineateCheck(Check):
    name = "allineate"
    description = "Affine EPI->T1w: ffs_allineate vs align_epi_anat.py"
    needs = [["@ds:anat_t1"]]
    sampling = "breadth"
    reference = "AFNI align_epi_anat.py (lpc+ZZ -giant_move, -partial_* per unit)"
    ffs_only_ok = True
    report = ReportSpec(
        summary="Mean EPI to the subject's stripped T1w, rigid: ffs_allineate LPC, LPA and auto against "
        "align_epi_anat.py -rigid_body (lpc+ZZ -giant_move, -partial_* where the EPI covers part "
        "of the brain).",
        tools={"ref": "align_epi_anat.py", "niimath": "niimath -allineate",
               "niimath_lpc": "niimath -allineate -cost lpc", "ffs": "ffs_allineate -cost lpc",
               "ffs_auto": "ffs_allineate -cost auto", "ffs_lpa": "ffs_allineate -cost lpa", "header": "headers (no fit)"},
        timing={"ref": "align_epi_anat.py", "ref_niimath": "niimath -allineate",
                "ref_niimath_lpc": "niimath -allineate -cost lpc", "ffs": "ffs_allineate -cost lpc",
                "ffs_auto": "ffs_allineate -cost auto", "ffs_lpa": "ffs_allineate -cost lpa"},
        references=("ref", "niimath", "ref_niimath", "niimath_lpc", "ref_niimath_lpc", "header"),
        metrics=(
            Metric("truth.aligned_{tool}", "Aligned (tissue judge)", better="higher", kind="rate",
                   note=f"EPI's bright voxels inside the brain (> {IN_BRAIN_MIN:g}) and GM brighter "
                   f"than WM at > {POS_FRAC_MIN:g} of WM-boundary points; needs no cost either tool fits."),
            Metric("truth.epi_in_brain_{tool}", "EPI bright voxels inside the brain (share)",
                   better="higher", line=IN_BRAIN_MIN),
            Metric("truth.wm_contrast_{tool}", "GM-WM contrast across the WM boundary",
                   better="higher", line=0.0,
                   note="Aligned EPI sampled 1.5 mm either side of the T1's WM boundary; "
                   "T2*-weighted GM is brighter, so a right fit reads positive."),
            Metric("truth.edge_r_{tool}", "Edge agreement with the T1 (gradient r)",
                   better="higher",
                   note="Gradient magnitude of the aligned EPI against the stripped T1's, in the "
                   "brain and the EPI's field of view; sign-free, so short-TR EPI is scored too."),
            Metric("reference.header_rms_{tool}_mm", "Distance from the headers' pose (mm)",
                   better="none", log=True,
                   note="RMS displacement over the T1 brain between the fit and where the "
                   "headers alone put the EPI; read with data.same_session."),
            Metric("reference.affine_rms_when_ref_aligned_mm",
                   "ffs vs align_epi_anat (ref aligned), RMS displacement (mm)",
                   better="lower", line=2.0, line_label="2 mm", log=True,
                   note="RMS distance between the two affines over the T1's brain voxels, "
                   "restricted to units where align_epi_anat passed the tissue judge.", headline=True),
            Metric("reference.affine_rms_auto_when_ref_aligned_mm",
                   "Auto vs align_epi_anat (ref aligned), RMS displacement (mm)",
                   better="lower", line=2.0, line_label="2 mm", log=True),
            Metric("reference.affine_rms_mm", "ffs vs align_epi_anat, RMS displacement (mm)",
                   better="none", log=True,
                   note="Context only: RMS distance across all units including ref failures."),
        ),
        speedup=(("ffs", "ref"), ("ffs", "ref_niimath"), ("ffs", "ref_niimath_lpc"), ("ffs_lpa", "ref"), ("ffs_auto", "ref")),
        difficulty=("data.epi_extent_min_mm", "EPI extent along its thinnest axis (mm)"),
        code=("fastfuncstuff.cli.allineate", "fastfuncstuff.benchmark.checks.allineate"),
        since="233a9541",  # -cost lpc+ZZ back to lpc,
        judged=(
            ("truth.aligned_{tool}", "ffs", "ref", 0.0),
            ("truth.aligned_{tool}", "ffs_auto", "ref", 0.0),
        ),
    )  # fmt: skip

    def _run_arms(self, brain, mean, work, log, res, threads) -> dict[str, Path]:
        """Extra references this host has, rigid like the others, writing plain NIfTI so gzip
        stays out of the timing: niimath at its defaults (-cost fast, cubic output), and again
        with align_epi_anat's and ffs's cost (lpc, source automask), so its speed is also
        judged on the same problem. Each leaves al.nii on the T1 grid and al.aff12.1D (RAI,
        base->source)."""
        import nibabel as nib

        sides: dict[str, Path] = {}
        variants = [(arm, name, extra) for arm in available(NIIMATH)
                    for name, extra in ((arm.name, []), (f"{arm.name}_lpc", NIIMATH_LPC))]  # fmt: skip
        for arm, name, extra in variants:
            d = work / name
            d.mkdir(exist_ok=True)
            outs = [d / "al.nii", d / "al.json"]
            cmd = [str(arm.path()), str(mean), "-gz", "0", "-p", str(threads), "-allineate",
                   str(brain), "-warp", "shr", *extra, "-savemat", str(outs[1]), str(outs[0])]  # fmt: skip
            t = timed_ref(
                cmd, outs, work, log, version=arm.version(), threads=threads,
                provenance=res.provenance.setdefault(f"ref_store_{arm.name}", {}),
                timeout_s=self.timeout_s,
            )  # fmt: skip
            if t is not None:
                res.timings.append((f"ref_{name}", "cpu", t, threads))
            write_aff12(d / "al.aff12.1D", niimath_json_to_aff12(
                outs[1], nib.load(str(brain)).affine, nib.load(str(mean)).affine))  # fmt: skip
            res.provenance[f"ref_{name}"] = {"tool": arm.name, "version": arm.version(),
                                             "args": cmd[1:]}  # fmt: skip
            res.artifacts.append((outs[1], "keep"))
            sides[name] = d
        return sides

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
        # An MP2RAGE inversion saved as T1w (acq-inv1, Forest) is proton-density-like, not
        # the anatomy anyone aligns to; without this it wins the tie alphabetically over uni.
        t1s.sort(key=lambda n: (_is_inversion(n), n.ent.get("ses") != ses, len(n.entities), n.rel))
        return [first.rel, t1s[0].rel]

    def plan(self, manifest, index, n):
        return [(k, i) for k, i in super().plan(manifest, index, n) if len(i) == 2]

    def run(self, key, inputs, work, device):
        import nibabel as nib
        from nibabel.affines import apply_affine

        epi, t1 = (inputs[r] for r in list(inputs)[:2])
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        mean = work / "epi_mean.nii.gz"
        seg = work / "seg" / "t1"
        brain, wm = Path(f"{seg}_brain.nii.gz"), Path(f"{seg}_c2.nii.gz")
        res = UnitResult()
        epi, _ = self.trim_noise(epi, work, log, res)
        if not self.reuse_prepared(work, mean):
            timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(epi)], work, log)
        tpm = os.environ.get("FFS_TPM")  # provenance names it on a reused strip too
        if not self.reuse_prepared_dir(work, "seg"):
            if not tpm:
                raise RuntimeError("FFS_TPM (SPM's tpm/TPM.nii) is needed for the T1 strip")
            seg.parent.mkdir(exist_ok=True)
            timed(["ffs_segment", "-input", str(t1), "-tpm", tpm, "-prefix", str(seg), "-brain",
                   "-no_invwarp", "-device", device], work, log, timeout_s=1800)  # fmt: skip

        threads = cpu_threads()
        out = {s: work / s for s in ("ref", *FFS_ARMS)}
        for d in out.values():
            d.mkdir(exist_ok=True)

        b = nib.Nifti1Image.from_filename(str(brain))
        mask = np.asarray(nib.Nifti1Image.from_filename(f"{seg}_brainmask.nii.gz").dataobj) > 0
        e = nib.Nifti1Image.from_filename(str(mean))
        axes = partial_axes(e.affine, e.shape[:3], b.affine, mask)
        if self.with_reference:
            aea_args = [*AEA_ARGS, *partial_flag(axes)]
            # align_epi_anat names its outputs after the inputs' prefixes, in -output_dir.
            # Cached (minutes per unit), so `work -redo allineate -tools ffs` refits ffs alone.
            # Through the reference store (minutes per unit): `work -redo allineate -tools
            # ffs` and other hosts reuse the fit while its inputs are byte-identical.
            ver = afni_version("3dAllineate")
            store = res.provenance.setdefault("ref_store", {})
            t = timed_ref(
                ["align_epi_anat.py", "-overwrite", "-anat", str(brain), "-epi", str(mean),
                 "-output_dir", str(out["ref"]), *aea_args],
                [out["ref"] / "epi_mean_al_mat.aff12.1D"], work, log, version=ver,
                threads=threads, provenance=store, timeout_s=self.timeout_s,
            )  # fmt: skip
            # copyfile, not copy: the stored matrix is read-only and copy() would carry that over
            (out["ref"] / "al.aff12.1D").unlink(missing_ok=True)
            shutil.copyfile(out["ref"] / "epi_mean_al_mat.aff12.1D", out["ref"] / "al.aff12.1D")
            t_apply = timed_ref(
                ["3dAllineate", "-overwrite", "-base", str(brain), "-source", str(mean),
                 "-1Dmatrix_apply", str(out["ref"] / "al.aff12.1D"), "-master", str(brain),
                 "-final", "wsinc5", "-prefix", str(out["ref"] / "al.nii.gz")],
                [out["ref"] / "al.nii.gz"], work, log, version=ver, threads=threads,
                provenance=store, timeout_s=self.timeout_s,
            )  # fmt: skip
            if t is not None and t_apply is not None:
                res.timings.append(("ref", "cpu", t + t_apply, threads))
            res.artifacts.append((out["ref"] / "epi_mean_al_mat.aff12.1D", "keep"))
            res.provenance["ref"] = {
                "tool": "align_epi_anat.py", "version": afni_version("3dAllineate"),
                "args": aea_args, "apply": "3dAllineate -1Dmatrix_apply -final wsinc5",
            }  # fmt: skip
        version = ffs_version()
        for side, args in FFS_ARMS.items():
            t = timed(
                ["ffs_allineate", "-base", str(brain), "-source", str(mean),
                 "-prefix", str(out[side] / "al.nii.gz"),
                 "-1Dmatrix_save", str(out[side] / "al.aff12.1D"), *args, "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            res.timings.append((side, device.split(",")[0], t, ffs_threads(device)))
            res.provenance[side] = {
                "tool": "ffs_allineate",
                **version,
                "args": args,
                "device": device,
            }

        # the headers' own pose, scored like a tool
        from nibabel.processing import resample_from_to

        out["header"] = work / "header"
        out["header"].mkdir(exist_ok=True)
        write_aff12(out["header"] / "al.aff12.1D", header_aff12(b.affine, e.affine))
        nib.save(resample_from_to(e, b, order=1), str(out["header"] / "al.nii.gz"))

        al = {s: out[s] / "al.nii.gz" for s in ("ref", *FFS_ARMS, "header")}
        arm_sides = (
            self._run_arms(brain, mean, work, log, res, threads) if self.with_reference else {}
        )
        for s, d in arm_sides.items():
            out[s], al[s] = d, d / "al.nii"
        sides = (
            ("ref", *FFS_ARMS, "header", *arm_sides)
            if self.with_reference
            else (*FFS_ARMS, "header")
        )
        ijk = np.argwhere(mask)[:: max(1, int(mask.sum() // 200000))]
        ras = apply_affine(b.affine, ijk)
        rai = ras * np.array([-1.0, -1.0, 1.0])
        mats = {s: read_aff12(out[s] / "al.aff12.1D") for s in sides}
        imgs = {s: np.asarray(nib.Nifti1Image.from_filename(str(al[s])).dataobj)
                for s in sides}  # fmt: skip
        m_ffs = mats["ffs"]
        c = imgs["ffs"]
        ref_metrics: dict[str, float] = {
            "ffs_rms_from_identity_mm": rms_displacement(m_ffs, np.eye(4), rai),
            # isotropic scale: 1 under -rigid; kept as a guard that the fit really was rigid
            "scale_ffs": float(abs(np.linalg.det(m_ffs[:3, :3])) ** (1 / 3)),
        }
        if self.with_reference:
            m_ref = mats["ref"]
            a = imgs["ref"]
            x, y = a[mask].astype(float), c[mask].astype(float)
            x, y = x - x.mean(), y - y.mean()
            ref_metrics.update(
                {
                    "affine_rms_mm": rms_displacement(m_ref, m_ffs, rai),
                    "aligned_r": float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())),
                    "ref_rms_from_identity_mm": rms_displacement(m_ref, np.eye(4), rai),
                    "scale_ref": float(abs(np.linalg.det(m_ref[:3, :3])) ** (1 / 3)),
                }
            )
            ref_metrics["affine_rms_auto_mm"] = rms_displacement(m_ref, mats["ffs_auto"], rai)
            ref_metrics["aligned_r_auto"] = float(np.corrcoef(x, imgs["ffs_auto"][mask])[0, 1])
            for s in arm_sides:
                ref_metrics[f"affine_rms_vs_ref_{s}"] = rms_displacement(m_ref, mats[s], rai)
                ref_metrics[f"affine_rms_vs_ffs_{s}"] = rms_displacement(m_ffs, mats[s], rai)
        m_hdr = mats["header"]
        for s in sides:
            if s != "header":
                ref_metrics[f"header_rms_{s}_mm"] = rms_displacement(mats[s], m_hdr, rai)
        res.metrics["reference"] = ref_metrics
        # How much of the problem the EPI poses: a thin slab or partial field of view is the
        # hard case for both tools, so failures are read against coverage.
        vox = np.sqrt((e.affine[:3, :3] ** 2).sum(0))
        ext = vox * np.asarray(e.shape[:3])
        data_metrics: dict[str, float] = {
            "epi_extent_min_mm": float(ext.min()), "epi_extent_max_mm": float(ext.max()),
            "epi_n_min_axis": float(min(e.shape[:3])), "epi_voxel_max_mm": float(vox.max()),
            # share of the T1 brain inside the EPI's field of view under each fit
            "brain_coverage_ffs": float((np.abs(c[mask]) > 0).mean()),
            # axes align_epi_anat was told are partial (bit per axis: x=1, y=2, z=4)
            "partial_axes": float(sum(1 << "xyz".index(k) for k in axes)),
            # EPI and T1 from one session: the case where the headers are most likely right
            "same_session": float(_session(list(inputs)[0]) == _session(list(inputs)[1])),
        }  # fmt: skip
        if self.with_reference:
            data_metrics["brain_coverage_ref"] = float((np.abs(imgs["ref"][mask]) > 0).mean())
        res.metrics["data"] = data_metrics
        yard: dict[str, float | None] = {}
        for s in sides:
            ylog = out[s] / "allcost.txt"
            timed(["3dAllineate", "-base", str(brain), "-source", str(al[s]),
                   "-cost", "lpc", "-nocmass", "-allcostX"], out[s], ylog)  # fmt: skip
            for k, v in parse_allcost(ylog.read_text()).items():
                yard[f"{k}_{s}"] = v
        if self.with_reference:
            for k in ("hel", "nmi", "mi"):
                if f"{k}_ref" in yard and f"{k}_ffs" in yard:
                    yard[f"{k}_ffs_minus_ref"] = yard[f"{k}_ffs"] - yard[f"{k}_ref"]
        res.metrics["yardstick"] = yard

        # tissue judge: needs no cost either tool optimises (see the module docstring)
        wmv = np.asarray(nib.Nifti1Image.from_filename(str(wm)).dataobj, dtype=np.float32)
        bvox = np.sqrt((b.affine[:3, :3] ** 2).sum(0))
        truth: dict[str, float] = {}
        t1b = np.asarray(b.dataobj, dtype=np.float32)
        for s, img in imgs.items():
            e_al = np.asarray(img, dtype=np.float32)
            truth[f"edge_r_{s}"] = edge_alignment(e_al, t1b, mask, bvox)
            truth[f"epi_in_brain_{s}"] = epi_in_brain(e_al, mask, bvox)
            for k, v in boundary_contrast(e_al, wmv, mask, bvox).items():
                truth[f"wm_{k}_{s}"] = v
            pf = truth[f"wm_pos_frac_{s}"]
            truth[f"aligned_{s}"] = float(
                truth[f"epi_in_brain_{s}"] > IN_BRAIN_MIN and pf == pf and pf > POS_FRAC_MIN
            )
        res.metrics["truth"] = truth
        if self.with_reference:
            for suffix in ("", "_auto"):
                ref_metrics[f"affine_rms{suffix}_when_ref_aligned_mm"] = (
                    ref_metrics[f"affine_rms{suffix}_mm"]
                    if truth["aligned_ref"] > 0.5
                    else float("nan")
                )
        res.artifacts += [(out[s] / "allcost.txt", "keep") for s in sides]
        res.artifacts += [(al[s], "regenerable") for s in sides]
        res.artifacts += [(out[s] / "al.aff12.1D", "keep") for s in sides]
        res.artifacts += [(mean, "keep"), (log, "keep")]
        res.artifacts += [(f, "regenerable") for f in sorted(seg.parent.glob("*.nii.gz"))]
        res.provenance["inputs_prep"] = {
            "epi": "3dTstat -mean",
            "t1": "ffs_segment -brain (bias-corrected, GM+WM+CSF > 0.95)",
            "tpm": tpm,
        }
        return res
