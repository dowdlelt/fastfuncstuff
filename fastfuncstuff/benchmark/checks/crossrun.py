"""crossrun, crossrun_warp: one run's mean EPI onto another's, rigid and then nonlinear.

The same head, sequence and contrast twice, within a session or across two: the small,
everyday registration between motion correction and a group of runs. Like with like, as in
blipflip, so the image itself can judge.

Unit: an ordered pair of runs (A the base, B the source) of one subject and acquisition.

Frozen inputs: the first WINDOW steady volumes of each run, split into interleaved halves.
Odd volumes make the image every tool is given (``fit``), even volumes the image it is scored
on (``score``). The halves share the anatomy, the head pose and the distortion but not the
thermal noise, so a warp that matches noise gains nothing. They do share slow physiology and
any motion inside the window: the judge is held out from noise, not from everything.

crossrun (rigid, ffs_autoproc's cross-run recipe, written in 3dAllineate's own flags):
- reference: RMS distance over A's brain between ffs's and 3dAllineate's poses.
- consistency.nrms: A's score half against B's, moved by each tool's matrix through one
  applier (3dAllineate, wsinc5), as RMS difference over the mean.
- consistency.inverse_mm: B to A followed by A to B should be nothing at all. A tool that
  never moves passes this one, so it is read next to nrms.

crossrun_warp (every nonlinear tool from one shared 3dAllineate pose):
- consistency.nrms: as above, through 3dNwarpApply for every tool, the affine and warp
  composed so each result is interpolated once, the affine-only row included.
- null.disp_rms: each tool also warps A's odd half onto its even half, where the right
  answer is no movement; what it invents is its noise floor.
- deformation: folding and the spread of log det J (warp_pair's judges).

Both images are written on de-obliqued headers for crossrun_warp: AFNI works in that frame
and ITK in the true one, and the tools must see one geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import census
from ..arms import NIIMATH, available
from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from ..validation import image_agreement
from .allineate import (
    header_aff12,
    niimath_json_to_aff12,
    read_aff12,
    rms_displacement,
    write_aff12,
)
from .base import (
    Check,
    UnitResult,
    _stable_rank,
    afni_version,
    compress_keep,
    cpu_threads,
    ffs_threads,
    ffs_version,
    first_steady_volume,
    timed,
    trailing_noise_count,
    volume_means,
)

WINDOW = 40  # volumes, half to fit and half to score
MIN_WINDOW = 10

# ffs_autoproc's "xrun" options; -rigid is 3dAllineate's -warp shift_rotate
FFS_RIGID = ["-rigid", "-cost", "lpa", "-source_automask", "-autoweight", "-final", "wsinc5"]
AFNI_RIGID = ["-warp", "shift_rotate", "-cost", "lpa", "-source_automask", "-autoweight",
              "-final", "wsinc5"]  # fmt: skip
FFS_ARMS = {
    "ffs": FFS_RIGID,
    "ffs_auto": ["-rigid", "-cost", "auto", "-source_automask", "-final", "wsinc5"],
}

# antsRegistrationSyN.sh's nonlinear stage without its 8x level: an EPI grid is 30-70 slices,
# and 8x leaves 4 of them. formwarp gets the same settings, flag for flag, in its own style:
# "-style ants" is ANTs' engine without our handling of a clipped field of view, and an EPI
# run moved onto another nearly always has one.
ANTS_SYN = ["-t", "SyN[0.1,3,0]", "-c", "[70x50x20,1e-6,10]", "-f", "4x2x1", "-s", "2x1x0vox"]
FORMWARP_SYN = ["-style", "ffs", "-grad_step", "0.1", "-update_var", "3", "-total_var", "0",
                "-metric", "cc", "-cc_radius", "4", "-shrink", "4x2x1", "-smooth", "2x1x0",
                "-iters", "70x50x20", "-conv_thresh", "1e-6", "-conv_window", "10"]  # fmt: skip
# No blur: 3dQwarp clips its cost at r = 0.99933 (thd_incorrelate.c MYatanh) and stops there,
# and two runs smoothed by its default 2.345 voxels already pass it, so it would not warp.
# Unequal blur (0 3, the template recipe) makes two halves of one run differ by 5 mm of warp.
QWARP_ARGS = ["-minpatch", "9", "-blur", "0", "0"]
NL_TOOLS: dict[str, tuple[str, list[str]]] = {
    "qwarp_afni": ("ffs_qwarp", [*QWARP_ARGS, "-qwarp_recipe", "afni"]),
    "qwarp": ("ffs_qwarp", QWARP_ARGS),
    "formwarp": ("ffs_formwarp", ["-save_warp", *FORMWARP_SYN]),
    "optiwarp_hs": ("ffs_optiwarp", ["-save_warp", "-force", "hs", "-metric", "lpa"]),
}


def _autoproc_demons() -> list[str]:
    """What ffs_autoproc runs between runs by default, so the bench follows its recipe."""
    from ...autoproc.config import nl_stage_opts

    opts = nl_stage_opts("optiwarp_demons", "xrun_nl").split()
    i = opts.index("-final_interp")  # images are resampled by the judge, not the tool
    return ["-save_warp", "-force", "demons", *opts[:i], *opts[i + 2 :]]


def pair_runs(names: list[census.BidsName], ds: str, n: int) -> list[tuple[str, tuple, tuple]]:
    """(scope, base run, source run) of one acquisition: up to ``n`` pairs within a session
    and ``n`` across two, distinct subjects first. A run is (sub, ses, run, file)."""
    runs: dict[tuple, census.BidsName] = {}
    for nm in sorted(names, key=lambda f: int(f.ent.get("echo", "1"))):
        runs.setdefault((nm.ent.get("sub"), nm.ent.get("ses"), nm.ent.get("run")), nm)
    items = sorted(((*k, nm) for k, nm in runs.items()), key=lambda r: tuple(map(str, r[:3])))
    out = []
    for scope in ("within", "across"):
        pairs = [
            (a, b)
            for a in items
            for b in items
            if a[:3] != b[:3] and a[0] == b[0] and (a[1] == b[1]) == (scope == "within")
        ]
        pairs.sort(key=lambda p: _stable_rank(ds, *map(str, (*p[0][:3], *p[1][:3]))))
        picked: list = []
        subs: set = set()
        for p in pairs:
            if len(picked) < n and p[0][0] not in subs:
                picked.append(p)
                subs.add(p[0][0])
        taken = {frozenset((p[0][:3], p[1][:3])) for p in picked}
        for p in pairs:  # A to B and B to A are one pair
            if len(picked) < n and frozenset((p[0][:3], p[1][:3])) not in taken:
                picked.append(p)
                taken.add(frozenset((p[0][:3], p[1][:3])))
        out += [(scope, a, b) for a, b in picked]
    return out


def scaled_nrms(base: np.ndarray, other: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(RMS difference over the mean, r) in ``mask``, ``other`` scaled to the base's mean:
    two runs differ in receive gain, which is not misalignment."""
    a, b = base[mask].astype(float), other[mask].astype(float)
    b = b * (a.mean() / b.mean())
    return float(np.sqrt(np.mean((a - b) ** 2)) / a.mean()), float(np.corrcoef(a, b)[0, 1])


def common_mask(base: np.ndarray, moved: dict[str, np.ndarray]) -> np.ndarray:
    """Bright voxels of the base, 2 in from the edge, that at least half the results cover.

    A run that moved leaves slices at the end of the stack empty for every tool: not an error.
    Half, not all, so one tool that threw the brain away is scored on what it lost."""
    from scipy.ndimage import binary_erosion

    m = binary_erosion(base > 0.2 * np.percentile(base, 98), iterations=2)
    cover = np.mean([v != 0 for v in moved.values()], axis=0)
    return m & (cover >= 0.5)


def _load(p: Path) -> np.ndarray:
    import nibabel as nib

    return np.asarray(nib.Nifti1Image.from_filename(str(p)).dataobj).squeeze()


class _PairCheck(Check):
    """Planning and frozen inputs shared by the rigid and the nonlinear check."""

    needs = [[]]
    sampling = "breadth"

    def unit_inputs(self, files, index):
        raise NotImplementedError("crossrun plans pairs of runs (plan)")

    def plan(self, manifest, index, n):
        ds = manifest["dataset_id"]
        wanted = {a["id"] for a in manifest["acquisitions"] if self.qualifies(manifest, a)}
        by: dict[str, list[census.BidsName]] = {}
        for nm in index.names:
            # cbv alternates two contrasts volume by volume: its mean is neither
            if nm.ext not in census._IMAGE_EXT or nm.datatype != "func" or nm.suffix != "bold":
                continue
            if nm.ent.get("part") == "phase":
                continue
            aid = census.acquisition_id(nm)
            if aid in wanted:
                by.setdefault(aid, []).append(nm)
        units = []
        for aid, names in sorted(by.items()):
            for scope, a, b in pair_runs(names, ds, n):
                key = {"acq": aid, "sub": a[0], "ses": a[1], "run": a[2],
                       "ses_b": b[1], "run_b": b[2], "scope": scope}  # fmt: skip
                units.append((key, [a[3].rel, b[3].rel]))
        return units

    def halves(self, src: Path, stem: Path, work: Path, log: Path, res: UnitResult) -> dict:
        """The run's window as two mean images, ``<stem>_fit.nii`` and ``<stem>_score.nii``."""
        out = {h: stem.with_name(f"{stem.name}_{h}.nii") for h in ("fit", "score")}
        means = volume_means(src)
        noise = self.curation.get("noise_volumes")
        noise = trailing_noise_count(means) if noise is None else int(noise)
        b0 = first_steady_volume(means)
        n = min(WINDOW, len(means) - noise - b0) // 2 * 2
        if n < MIN_WINDOW:
            raise ValueError(f"{src.name}: {n} steady volumes, {MIN_WINDOW} needed")
        if not self.reuse_prepared(work, *out.values()):
            for h, first in (("fit", b0), ("score", b0 + 1)):
                timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(out[h]),
                       f"{src}[{first}..{b0 + n - 1}(2)]"], work, log)  # fmt: skip
        res.provenance[f"window_{stem.name}"] = {"first": b0, "volumes": n}
        return out

    def keep_halves(self, res: UnitResult, *halves: dict[str, Path]) -> None:
        """The frozen inputs are small and rescore everything: kept, gzipped once scored."""
        res.artifacts += [(compress_keep(p), "keep") for h in halves for p in h.values()]


class CrossrunCheck(_PairCheck):
    name = "crossrun"
    description = "Rigid EPI to EPI across runs or sessions: ffs_allineate vs 3dAllineate (lpa)"
    reference = "AFNI 3dAllineate, ffs_autoproc's cross-run recipe (lpa, 6 DoF)"
    ffs_only_ok = False  # the reference takes seconds
    report = ReportSpec(
        summary="One run's mean EPI to another's of the same subject and acquisition, rigid: "
        "ffs_allineate and 3dAllineate on one recipe, fitted on odd volumes, scored on even.",
        tools={"header": "headers (no fit)", "ref": "3dAllineate", "niimath": "niimath -allineate",
               "ffs": "ffs_allineate", "ffs_auto": "ffs_allineate -cost auto"},
        timing={"ref": "3dAllineate (cross-run)", "ref_niimath": "niimath -allineate (cross-run)",
                "ffs": "ffs_allineate (cross-run)", "ffs_auto": "ffs_allineate -cost auto (cross-run)"},
        references=("header", "ref", "niimath", "ref_niimath"),
        metrics=(
            Metric("reference.affine_rms_mm", "ffs vs 3dAllineate, RMS displacement over the brain (mm)",
                   log=True, note="How far apart the two poses put each brain voxel."),
            Metric("consistency.nrms_{tool}", "Aligned run vs base run, normalised RMS",
                   note="Even volumes, moved by the pose fitted on odd ones, one interpolator."),
            Metric("consistency.r_{tool}", "Aligned run vs base run, r", better="higher"),
            Metric("consistency.inverse_mm_{tool}", "There and back again, RMS displacement (mm)",
                   log=True, note="B to A followed by A to B; the right answer is 0."),
            Metric("data.header_rms_mm", "Distance the reference moved the run (mm)", better="none", log=True),
        ),
        speedup=(("ffs", "ref"), ("ffs", "ref_niimath"), ("ffs_auto", "ref")),
        difficulty=("data.header_rms_mm", "distance between the runs (mm)"),
        code=("fastfuncstuff.cli.allineate", "fastfuncstuff.benchmark.checks.crossrun"),
        since_arm=(("ffs_auto", "72b50d19"),),
        info=(
            ("reference.affine_rms_mm", "", ""),
            ("consistency.nrms_{tool}", "ffs", "ref"),
            ("consistency.inverse_mm_{tool}", "ffs", "ref"),
        ),
    )  # fmt: skip

    def _fit(self, side, base, source, d, res, work, log, device, record) -> Path:
        """One tool's rigid fit of ``source`` to ``base``; the base -> source aff12."""
        import nibabel as nib

        d.mkdir(exist_ok=True, parents=True)
        aff, img = d / "al.aff12.1D", d / "al.nii"
        threads = cpu_threads()
        if side in FFS_ARMS:
            t: float | None = timed(
                ["ffs_allineate", "-base", str(base), "-source", str(source), "-prefix", str(img),
                 "-1Dmatrix_save", str(aff), *FFS_ARMS[side], "-device", device],
                work, log, timeout_s=self.timeout_s,
            )  # fmt: skip
            dev, n_thr = device.split(",")[0], ffs_threads(device)
        elif side == "ref":
            t = timed_ref(
                ["3dAllineate", "-overwrite", "-base", str(base), "-source", str(source),
                 "-prefix", str(img), "-1Dmatrix_save", str(aff), *AFNI_RIGID],
                [aff], work, log, version=afni_version("3dAllineate"), threads=threads,
                provenance=res.provenance.setdefault("ref_store", {}), timeout_s=self.timeout_s,
            )  # fmt: skip
            dev, n_thr = "cpu", threads
        else:
            js = d / "al.json"
            t = timed_ref(
                [str(NIIMATH.path()), str(source), "-gz", "0", "-p", str(threads), "-allineate",
                 str(base), "-warp", "shr", "-savemat", str(js), str(img)],
                [js], work, log, version=NIIMATH.version(), threads=threads,
                provenance=res.provenance.setdefault("ref_store_niimath", {}),
                timeout_s=self.timeout_s,
            )  # fmt: skip
            affines = [nib.Nifti1Image.from_filename(str(x)).affine for x in (base, source)]
            write_aff12(aff, niimath_json_to_aff12(js, *affines))
            dev, n_thr = "cpu", threads
        if record and t is not None:
            res.timings.append((f"ref_{side}" if side == NIIMATH.name else side, dev, t, n_thr))  # fmt: skip
        res.artifacts += [(aff, "keep"), (img, "regenerable")]
        return aff

    def run(self, key, inputs, work, device):
        import nibabel as nib
        from nibabel.affines import apply_affine

        src_a, src_b = (inputs[r] for r in list(inputs)[:2])
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        a = self.halves(src_a, work / "a", work, log, res)
        b = self.halves(src_b, work / "b", work, log, res)
        ia, ib = (nib.Nifti1Image.from_filename(str(x["fit"])) for x in (a, b))

        sides = ["ref"] if self.with_reference else []
        sides += [NIIMATH.name] if self.with_reference and available(NIIMATH) else []
        sides += list(FFS_ARMS)
        mats: dict[str, np.ndarray] = {"header": header_aff12(ia.affine, ib.affine)}
        back: dict[str, np.ndarray] = {}
        for s in sides:
            mats[s] = read_aff12(self._fit(s, a["fit"], b["fit"], work / s, res, work, log, device, True))  # fmt: skip
            back[s] = read_aff12(self._fit(s, b["fit"], a["fit"], work / s / "back", res, work, log, device, False))  # fmt: skip

        base = _load(a["score"])
        moved = {}
        for s, m in mats.items():
            d = work / s
            d.mkdir(exist_ok=True)
            write_aff12(d / "pose.aff12.1D", m)
            timed(["3dAllineate", "-overwrite", "-master", str(a["fit"]), "-source", str(b["score"]),
                   "-1Dmatrix_apply", str(d / "pose.aff12.1D"), "-final", "wsinc5",
                   "-prefix", str(d / "score.nii")], work, log)  # fmt: skip
            moved[s] = _load(d / "score.nii")
            res.artifacts.append((d / "score.nii", "regenerable"))
        mask = common_mask(base, moved)
        cons: dict[str, float | None] = {}
        for s, v in moved.items():
            cons[f"nrms_{s}"], cons[f"r_{s}"] = scaled_nrms(base, v, mask)

        ijk = np.argwhere(base > 0.2 * np.percentile(base, 98))
        ijk = ijk[:: max(1, len(ijk) // 20000)]
        from ...io.dsetinfo import cardinal_affine

        rai = apply_affine(cardinal_affine(ia.affine), ijk) * np.array([-1.0, -1.0, 1.0])
        for s, m in back.items():
            cons[f"inverse_mm_{s}"] = rms_displacement(m @ mats[s], np.eye(4), rai)
        res.metrics["consistency"] = cons
        data = {"across_sessions": float(key.get("scope") == "across"),
                "mask_voxels": float(mask.sum()),
                "voxel_min_mm": float(min(ia.header.get_zooms()[:3]))}  # fmt: skip
        if "ref" in mats:
            res.metrics["reference"] = {
                "affine_rms_mm": rms_displacement(mats["ffs"], mats["ref"], rai),
                "affine_rms_auto_mm": rms_displacement(mats["ffs_auto"], mats["ref"], rai),
            }
            data["header_rms_mm"] = rms_displacement(mats["ref"], mats["header"], rai)
            res.provenance["ref"] = {"tool": "3dAllineate", "version": afni_version("3dAllineate"),
                                     "args": AFNI_RIGID}  # fmt: skip
        res.metrics["data"] = data
        res.provenance["ffs"] = {"tool": "ffs_allineate", **ffs_version(), "args": FFS_ARMS,
                                 "device": device}  # fmt: skip
        self.keep_halves(res, a, b)
        res.artifacts.append((log, "keep"))
        return res


class CrossrunWarpCheck(_PairCheck):
    name = "crossrun_warp"
    description = (
        "Nonlinear EPI to EPI across runs or sessions: 3dQwarp / ANTs SyN vs every ffs warp tool"
    )
    reference = "AFNI 3dQwarp and antsRegistration SyN"
    ffs_only_ok = True
    report = ReportSpec(
        summary="What is left between two runs after one shared rigid pose: every nonlinear tool, "
        "fitted on odd volumes, scored on even ones, and once more where the right answer is no warp.",
        tools={"affine": "rigid only", "3dqwarp": "3dQwarp", "ants": "ANTs SyN",
               "qwarp_afni": "ffs_qwarp (afni)", "qwarp": "ffs_qwarp", "formwarp": "ffs_formwarp",
               "optiwarp": "ffs_optiwarp (autoproc)", "optiwarp_hs": "ffs_optiwarp (hs)"},
        timing={"ref_3dqwarp": "3dQwarp (EPI)", "ref": "ANTs SyN (EPI)",
                "ffs_qwarp_afni": "ffs_qwarp (afni, EPI)", "ffs_qwarp": "ffs_qwarp (EPI)",
                "ffs_formwarp": "ffs_formwarp (EPI)", "ffs_optiwarp": "ffs_optiwarp (autoproc, EPI)",
                "ffs_optiwarp_hs": "ffs_optiwarp (hs, EPI)"},
        references=("affine", "3dqwarp", "ants", "ref", "ref_3dqwarp"),
        metrics=(
            Metric("consistency.nrms_{tool}", "Warped run vs base run, normalised RMS",
                   note="Even volumes through the warp fitted on odd ones, one interpolator."),
            Metric("consistency.r_{tool}", "Warped run vs base run, r", better="higher"),
            Metric("null.disp_rms_{tool}", "Movement invented between two halves of one run (mm)",
                   log=True, note="The halves are interleaved volumes, so the right answer is 0."),
            Metric("deformation.disp_rms_{tool}", "Size of the warp over the brain (mm)", better="none"),
            Metric("deformation.logjac_sd_{tool}", "Spread of log det J in the brain (SD)"),
            Metric("deformation.fold_frac_{tool}", "Folded voxels (share)"),
            Metric("agreement.image_r_qwarp_afni", "Warped image, r with 3dQwarp's (ffs_qwarp -qwarp_recipe afni)",
                   better="higher"),
            Metric("agreement.image_r_formwarp", "Warped image, r with ANTs SyN's (ffs_formwarp, same settings)",
                   better="higher"),
        ),
        tradeoff=(("consistency.nrms_{tool}", "deformation.logjac_sd_{tool}"),),
        speedup=(("ffs_qwarp_afni", "ref_3dqwarp"), ("ffs_qwarp", "ref_3dqwarp"),
                 ("ffs_formwarp", "ref"), ("ffs_optiwarp", "ref"), ("ffs_optiwarp_hs", "ref")),
        code=("fastfuncstuff.cli.qwarp", "fastfuncstuff.cli.optiwarp", "fastfuncstuff.cli.formwarp",
              "fastfuncstuff.benchmark.checks.crossrun"),
        since_arm=(("ffs_qwarp_afni", "132c6b5a"),),  # the recipe follows 3dQwarp's own cost
        info=(
            ("agreement.image_r_qwarp_afni", "", ""),
            ("consistency.nrms_{tool}", "qwarp_afni", "3dqwarp"),
            ("agreement.image_r_formwarp", "", ""),
            ("consistency.nrms_{tool}", "formwarp", "ants"),
        ),
    )  # fmt: skip

    def _warp(self, tool, base, source, d, res, work, log, device, record) -> Path:
        """Fit ``source`` to ``base`` with one tool; its warp in AFNI's layout."""
        from ..fireants_mni import itk_to_afni_warp

        d.mkdir(exist_ok=True, parents=True)
        threads = cpu_threads()
        dev, n_thr = "cpu", threads
        warp = d / "nl_WARP.nii.gz"
        if tool == "3dqwarp":
            side = "ref_3dqwarp"
            t = timed_ref(
                ["3dQwarp", "-overwrite", "-base", str(base), "-source", str(source),
                 "-prefix", str(d / "nl.nii.gz"), *QWARP_ARGS],
                [warp], work, log, version=afni_version("3dQwarp"), threads=threads,
                provenance=res.provenance.setdefault("ref_store_3dqwarp", {}),
                timeout_s=self.timeout_s,
            )  # fmt: skip
        elif tool == "ants":
            side = "ref"
            from .warp_pair import _ants_version

            itk = d / "ants_0Warp.nii.gz"
            t = timed_ref(
                ["antsRegistration", "-d", "3", "-o", f"[{d / 'ants_'},{d / 'ants_w.nii.gz'}]",
                 "-n", "Linear", "-u", "0", "-z", "1", "-w", "[0.005,0.995]",
                 "-m", f"CC[{base},{source},1,4]", *ANTS_SYN],
                [itk], work, log, version=_ants_version(), threads=threads,
                provenance=res.provenance.setdefault("ref_store", {}), timeout_s=self.timeout_s,
                env={"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(threads)},
            )  # fmt: skip
            itk_to_afni_warp(str(itk), str(warp))
        else:
            side = f"ffs_{tool}"
            cli, args = NL_TOOLS[tool] if tool in NL_TOOLS else ("ffs_optiwarp", _autoproc_demons())
            prefix = d / "nl" if cli == "ffs_qwarp" else d / "nl.nii.gz"
            t = timed([cli, "-base", str(base), "-source", str(source), "-prefix", str(prefix),
                       *args, "-device", device], work, log, timeout_s=self.timeout_s)  # fmt: skip
            dev, n_thr = device.split(",")[0], ffs_threads(device)
        if record and t is not None:
            res.timings.append((side, dev, t, n_thr))
        res.artifacts.append((warp, "host"))
        res.artifacts += [(p, "regenerable") for p in d.glob("*.nii*") if p != warp]
        return warp

    def _on_base(self, warp: Path, base: Path, work: Path, log: Path, res) -> np.ndarray:
        """The warp's displacements (mm) on the base grid; tools store padded grids."""
        out = warp.with_name("warp_on_base.nii")
        timed(["3dresample", "-overwrite", "-master", str(base), "-rmode", "NN",
               "-input", str(warp), "-prefix", str(out)], work, log)  # fmt: skip
        res.artifacts.append((out, "regenerable"))
        return _load(out).astype(np.float64)

    def run(self, key, inputs, work, device):
        import nibabel as nib

        from ...io.dsetinfo import cardinal_affine
        from .warp_pair import deformation_judges

        src_a, src_b = (inputs[r] for r in list(inputs)[:2])
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        prep = work / "prep"
        prep.mkdir(exist_ok=True)
        img: dict[str, Path] = {}
        halves = {
            r: self.halves(s, work / r, work, log, res) for r, s in (("a", src_a), ("b", src_b))
        }
        for run, half in halves.items():
            for h, p in half.items():
                i = nib.Nifti1Image.from_filename(str(p))
                img[f"{run}_{h}"] = prep / f"{run}_{h}.nii"
                nib.save(nib.Nifti1Image(np.asarray(i.dataobj, dtype=np.float32).squeeze(),
                                         cardinal_affine(i.affine)), str(img[f"{run}_{h}"]))  # fmt: skip
        A, S = img["a_fit"], img["a_score"]
        aff, start = prep / "b_al.aff12.1D", prep / "b_al.nii"
        timed(["3dAllineate", "-overwrite", "-base", str(A), "-source", str(img["b_fit"]),
               "-prefix", str(start), "-1Dmatrix_save", str(aff), *AFNI_RIGID], work, log)  # fmt: skip

        tools = (["3dqwarp", "ants"] if self.with_reference else []) + [*NL_TOOLS, "optiwarp"]
        moved, disp, detj, null = {}, {}, {}, {}

        def apply(chain: str, src: Path, out: Path) -> Path:
            timed(["3dNwarpApply", "-overwrite", "-nwarp", chain, "-source", str(src),
                   "-master", str(A), "-wsinc5", "-prefix", str(out)], work, log)  # fmt: skip
            res.artifacts.append((out, "regenerable"))
            return out

        # 3dNwarpApply refuses a chain of matrices alone
        moved["affine"] = _load(
            apply(f"IDENT({A}) {aff}", img["b_score"], prep / "affine_score.nii")
        )
        fitted: dict[str, Path] = {}
        for t in tools:
            d = work / t
            warp = self._warp(t, A, start, d, res, work, log, device, True)
            moved[t] = _load(apply(f"{warp} {aff}", img["b_score"], d / "score.nii"))
            fitted[t] = d / "score.nii"
            disp[t] = self._on_base(warp, A, work, log, res)
            jac = d / "jac.nii"
            timed(["3dNwarpFuncs", "-overwrite", "-nwarp", str(warp), "-bulk", "-prefix", str(jac)],
                  work, log)  # fmt: skip
            detj[t] = self._on_base(jac, A, work, log, res) + 1.0  # bulk = det J - 1
            res.artifacts.append((jac, "regenerable"))
            null[t] = self._on_base(
                self._warp(t, S, A, d / "null", res, work, log, device, False), A, work, log, res
            )

        base = _load(S)
        mask = common_mask(base, moved)

        def size(v: np.ndarray) -> float:
            return float(np.sqrt((v[mask] ** 2).sum(-1).mean()))

        cons: dict[str, float | None] = {}
        for t, v in moved.items():
            cons[f"nrms_{t}"], cons[f"r_{t}"] = scaled_nrms(base, v, mask)
        deform: dict[str, float | None] = {}
        for t in tools:
            j = deformation_judges(detj[t], mask)
            deform |= {f"{k}_{t}": j[k] for k in ("fold_frac", "logjac_sd")}
            deform[f"disp_rms_{t}"] = size(disp[t])
        res.metrics["consistency"] = cons
        res.metrics["deformation"] = deform
        res.metrics["null"] = {f"disp_rms_{t}": size(v) for t, v in null.items()}
        res.metrics["agreement"] = {
            f"image_r_{f}": image_agreement(fitted[r], fitted[f])
            for f, r in (("qwarp_afni", "3dqwarp"), ("formwarp", "ants"))
            if r in fitted
        }
        res.metrics["data"] = {"across_sessions": float(key.get("scope") == "across"),
                               "mask_voxels": float(mask.sum()),
                               "min_axis": float(min(base.shape))}  # fmt: skip
        res.artifacts += [(p, "regenerable") for p in (*img.values(), start)]
        self.keep_halves(res, *halves.values())
        res.artifacts += [(aff, "keep"), (log, "keep")]
        res.provenance["ref"] = {"tool": "antsRegistration", "args": ANTS_SYN}
        res.provenance["ref_3dqwarp"] = {"tool": "3dQwarp", "version": afni_version("3dQwarp"),
                                         "args": QWARP_ARGS}  # fmt: skip
        res.provenance["ffs"] = {"tools": {k: [c, *a] for k, (c, a) in NL_TOOLS.items()}
                                 | {"optiwarp": ["ffs_optiwarp", *_autoproc_demons()]},
                                 **ffs_version(), "device": device}  # fmt: skip
        res.provenance["inputs_prep"] = {
            "window": f"first {WINDOW} steady volumes, odd to fit, even to score",
            "start": "3dAllineate rigid lpa, shared by every tool",
            "headers": "de-obliqued, so AFNI and ITK read one geometry",
        }
        return res
