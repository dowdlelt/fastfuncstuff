"""allineate_mni: a same-contrast affine, subject T1 brain to the MNI152 2009 template.

The allineate check is EPI to T1, inverse contrast, where the cost is the hard part. This is
the other everyday job, T1 to a T1 template, where a user knows the contrast and picks lpa.
Both tools get the same recipe: ffs_autoproc -do_mni's affine (warp_mni.MNI_AFFINE), which
is written in 3dAllineate's own flags, so 3dAllineate runs it unchanged.

Unit: one Mindboggle-101 subject (the warp_mni cohort and plan): its brain extraction, its
manual DKT31 labels. Judges:
- reference: how far apart the two affines put the template's brain (RMS displacement over
  the template mask, mm); the headline, since an affine both tools should find is a port test.
- truth-ish: the warped brain's mask Dice with the template's, and its r with the template,
  per tool (both tools optimise intensity, so r is reported, not judged).
The labels each affine carries into the template are kept for a cohort label score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from .allineate import rms_displacement
from .base import UnitResult, afni_version, cpu_threads, ffs_threads, ffs_version, timed
from .warp_mni import MNI_AFFINE, WarpMniCheck, _load, template_path

# MNI_AFFINE in 3dAllineate's spelling: ffs's -affine is 3dAllineate's default
# -warp affine_general, and ffs's -tbest is 3dAllineate's -twobest.
AFNI_AFFINE = ["-warp", "affine_general", "-cost", "lpa", "-source_automask", "-autoweight",
               "-cmass", "-twobest", "16", "-final", "wsinc5"]  # fmt: skip


class AllineateMniCheck(WarpMniCheck):
    name = "allineate_mni"
    description = "Same-contrast affine, T1 brain to MNI: ffs_allineate vs 3dAllineate (lpa)"
    reference = "AFNI 3dAllineate, ffs_autoproc's MNI affine recipe (lpa, 12 DoF)"
    ffs_only_ok = True
    timeout_s = 3600.0
    report = ReportSpec(
        summary="Subject T1 brain to the MNI152 2009 template, 12-parameter affine with lpa: "
        "ffs_allineate and 3dAllineate on the identical recipe (ffs_autoproc -do_mni's).",
        tools={"ref": "3dAllineate", "ffs": "ffs_allineate"},
        timing={"ref": "3dAllineate (lpa affine)", "ffs": "ffs_allineate (lpa affine)"},
        references=("ref",),
        metrics=(
            Metric("reference.affine_rms_mm", "ffs vs 3dAllineate, RMS displacement over the template brain (mm)",
                   better="lower", line=2.0, headline=True,
                   note="How far apart the two affines put each template brain voxel."),
            Metric("truth.brain_dice_{tool}", "Warped brain mask, Dice with the template's", better="higher"),
            Metric("truth.template_r_{tool}", "Warped brain, r with the template", better="higher"),
        ),
        speedup=(("ffs", "ref"),),
        code=("fastfuncstuff.cli.allineate", "fastfuncstuff.benchmark.checks.allineate_mni"),
        since_device=(("mps", "feafc84e"),),  # Metal runs the CPU's search
        judged=(("truth.brain_dice_{tool}", "ffs", "ref", 0.005),),
    )  # fmt: skip

    def run(self, key, inputs, work, device):
        import nibabel as nib
        from nibabel.affines import apply_affine

        brain, labels = (inputs[r] for r in list(inputs)[1:3])
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        prep = work / "prep"
        prep.mkdir(exist_ok=True)
        tpl = template_path()
        T, TM = prep / "tmpl_brain.nii.gz", prep / "tmpl_mask.nii.gz"
        timed(["3dbucket", "-overwrite", "-prefix", str(T), f"{tpl}[0]"], work, log)
        timed(["3dbucket", "-overwrite", "-prefix", str(TM), f"{tpl}[3]"], work, log)
        timg = nib.Nifti1Image.from_filename(str(TM))
        tmask = np.asarray(timg.dataobj) > 0
        tvals = _load(T).astype(np.float64)
        res = UnitResult()
        dev = device.split(",")[0]
        threads = cpu_threads()

        out = {"ref": work / "ref", "ffs": work / "ffs"}
        for d in out.values():
            d.mkdir(exist_ok=True)
        mats: dict[str, Path] = {}
        warped: dict[str, Path] = {}
        if self.with_reference:
            al, aff = out["ref"] / "brain_al.nii", out["ref"] / "brain_al.aff12.1D"
            store = res.provenance.setdefault("ref_store", {})
            t = timed_ref(
                ["3dAllineate", "-base", str(T), "-source", str(brain), "-prefix", str(al),
                 "-1Dmatrix_save", str(aff), *AFNI_AFFINE],
                [aff], work, log, version=afni_version("3dAllineate"), threads=threads,
                provenance=store, timeout_s=self.timeout_s,
            )  # fmt: skip
            if t is not None:
                res.timings.append(("ref", "cpu", t, threads))
            # the store keeps the matrix alone; the image is remade from it, off the clock
            rw = out["ref"] / "brain_al_apply.nii"
            timed(["3dAllineate", "-overwrite", "-master", str(T), "-source", str(brain),
                   "-1Dmatrix_apply", str(aff), "-final", "wsinc5", "-prefix", str(rw)],
                  work, log)  # fmt: skip
            mats["ref"], warped["ref"] = aff, _gz_or(rw)
            res.provenance["ref"] = {"tool": "3dAllineate", "version": afni_version("3dAllineate"),
                                     "args": AFNI_AFFINE}  # fmt: skip
        al, aff = out["ffs"] / "brain_al.nii", out["ffs"] / "brain_al.aff12.1D"
        t = timed(
            ["ffs_allineate", "-base", str(T), "-source", str(brain), "-prefix", str(al),
             "-1Dmatrix_save", str(aff), *MNI_AFFINE, "-device", device],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        res.timings.append(("ffs", dev, t, ffs_threads(device)))
        mats["ffs"], warped["ffs"] = aff, _gz_or(al)
        res.provenance["ffs"] = {"tool": "ffs_allineate", **ffs_version(), "args": MNI_AFFINE}

        truth: dict[str, float] = {}
        a = tvals[tmask] - tvals[tmask].mean()
        for tool, w_path in warped.items():
            w = _load(w_path).astype(np.float64)
            m = w > 0.05 * np.percentile(w[w > 0], 99)
            b = w[tmask] - w[tmask].mean()
            truth[f"brain_dice_{tool}"] = float(2 * (m & tmask).sum() / (m.sum() + tmask.sum()))
            truth[f"template_r_{tool}"] = float(
                (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
            )
            lab = out[tool] / "labels_affine_mni.nii"
            timed(["3dAllineate", "-overwrite", "-master", str(T), "-source", str(labels),
                   "-1Dmatrix_apply", str(mats[tool]), "-final", "NN", "-prefix", str(lab)],
                  work, log)  # fmt: skip
            res.artifacts += [(_gz_or(lab), "keep"), (mats[tool], "keep"), (w_path, "regenerable")]
        res.metrics["truth"] = truth
        if "ref" in mats:
            ijk = np.argwhere(tmask)[::8]
            ras = apply_affine(timg.affine, ijk)
            rai = ras * np.array([-1.0, -1.0, 1.0])  # AFNI matrices act on DICOM (RAI) mm
            m = {k: _aff12(p) for k, p in mats.items()}
            res.metrics["reference"] = {"affine_rms_mm": rms_displacement(m["ffs"], m["ref"], rai)}
        return res


def _gz_or(p: Path) -> Path:
    """The bench gzips a timed .nii after the clock; take whichever exists."""
    gz = p.with_name(p.name + ".gz")
    return gz if gz.exists() else p


def _aff12(path: Path) -> np.ndarray:
    """A 3dAllineate -1Dmatrix_save file (one row of 12) as a 4x4."""
    rows = [
        ln for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    v = np.array(rows[0].split(), float)
    return np.vstack([v.reshape(3, 4), [0, 0, 0, 1]])
