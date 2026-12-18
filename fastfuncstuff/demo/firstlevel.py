"""firstlevel: a single-subject task analysis end to end, AFNI's chain against ffs's.

The afni_proc.py route from a design matrix to clusters you can name, step for step:

==============  ===========================================  ==========================
step            AFNI                                         ffs
==============  ===========================================  ==========================
blur            3dmerge -1blur_fwhm 4                        ffs_reml -do_blur 4 -blur_kernel afni
GLM             3dREMLfit -Rbuck -Rerrts                     ffs_reml -clustsim
smoothness      3dFWHMx -detrend -acf on the residuals       (inside ffs_reml)
thresholds      3dClustSim -acf a b c                        (inside ffs_reml)
clusters        3dClusterize, p 0.001 bisided NN1, alpha .05 the same, ffs's table
responses       3dDeconvolve TENT, averaged in the clusters  ffs_deconvolve TENT
==============  ===========================================  ==========================

ffs_reml estimates the residual ACF from residuals it already holds, then simulates, so
one command replaces three. The smoothness step is also timed on its own (3dFWHMx against
ffs_util_fwhm on AFNI's residuals), because it is the step people check by hand.

Both sides read one frozen design (3dDeconvolve -x1D_stop on the run's events) and one
mask, so the GLMs differ only by the tools. The clusters use 3dClusterize for both,
each with its own tool's minimum size, so a different cluster map means a different
table or statistic, not a different clusterer. The TENT responses are averaged inside
AFNI's clusters for both tools, so the curves are compared on the same voxels.

ffs runs with AFNI's blur kernel and 3dClustSim's null field (-blur_kernel afni,
-clustsim_recipe afni): this is afni_proc's analysis, run by ffs. Its own defaults differ
on purpose -- an exact-ACF null makes thresholds 2-7% smaller than 3dClustSim's, whose
kernel crop leaves the Nyquist band unfilled (wiki: ClustSim vs 3dClustSim).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..benchmark.checks.base import (
    Check,
    NotApplicableError,
    UnitResult,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
)
from ..benchmark.checks.fwhm import parse_acf1d, parse_fwhmx_stdout
from ..benchmark.checks.reml import _conditions, _label, _stim_args
from ..benchmark.report_spec import Metric, ReportSpec

PVAL = 0.001
ALPHA = 0.05
NN = 1
N_ROIS = 4
TENT_STEP_TR = 2  # a knot every two volumes
TENT_AFTER_S = 15.0  # how long past the event's end the response is followed


def _brick(dset: Path, label: str) -> int:
    """Index of the sub-brick named ``label`` (3dinfo, so AFNI's own naming rules)."""
    out = subprocess.run(
        ["3dinfo", "-label2index", label, str(dset)], capture_output=True, text=True
    ).stdout.split()
    if not out or not out[-1].lstrip("-").isdigit() or int(out[-1]) < 0:
        raise ValueError(f"no sub-brick {label!r} in {dset.name}")
    return int(out[-1])


def _clusterize(bucket: Path, label: str, nvox: float, prefix: Path, work: Path):
    """3dClusterize at PVAL bisided, NN1, at least ``nvox`` voxels: the cluster map."""
    t = _brick(bucket, f"{label}#0_Tstat")
    c = _brick(bucket, f"{label}#0_Coef")
    report = prefix.with_suffix(".txt")
    timed(["3dClusterize", "-overwrite", "-inset", str(bucket), "-ithr", str(t), "-idat",
           str(c), "-NN", str(NN), "-bisided", "p=" + f"{PVAL:g}", "-clust_nvox",
           str(int(np.ceil(nvox))), "-pref_map", str(prefix) + ".nii.gz"],
          work, report)  # fmt: skip
    return Path(str(prefix) + ".nii.gz")


def _min_size(tables, sided: str = "bi-sided") -> float:
    from ..stats.clustsim import clustsim_min_size

    tab = tables[(NN, sided)]
    size = clustsim_min_size(tab.pthr, tab.athr, tab.sizes, PVAL, ALPHA)
    if size is None:
        raise ValueError("the ClustSim table does not reach p=0.001, alpha=0.05")
    return size


class FirstLevelCheck(Check):
    name = "firstlevel"
    description = "Task GLM to clusters to responses: afni_proc's chain against ffs's"
    needs = [["events", "epi_2d"]]
    reference = "AFNI 3dREMLfit + 3dFWHMx + 3dClustSim; 3dDeconvolve TENT"
    ffs_only_ok = False
    timeout_s = 3600.0
    # The condition whose t-map is clustered and whose response is drawn; None picks the
    # condition with the longest events (a block, when the design has one).
    condition: str | None = None
    # Model only the condition, not every one: a block design that also lists the
    # events inside its blocks (ds006926's flashes and presses) leaves the block's own
    # regressor almost nothing to explain beyond them.
    only_condition: bool = False
    # afni_proc's volreg block and motion regressors: 3dvolreg once (shared, untimed --
    # it is moco's comparison, not this one's), then its six parameters in every design.
    motion: bool = False
    blur_fwhm: float = 4.0  # afni_proc's default blur, mm; 0 = none
    report = ReportSpec(
        summary="One run, one design: REML GLM, residual smoothness, ClustSim, clusters, "
        "and TENT responses in the clusters.",
        tools={"ref": "AFNI", "ffs": "ffs"},
        timing={
            "ref": "3dREMLfit + 3dFWHMx + 3dClustSim",
            "ffs": "ffs_reml -clustsim",
            "ref_fwhm": "3dFWHMx -acf",
            "ffs_fwhm": "ffs_util_fwhm -acf",
            "ref_tent": "3dDeconvolve TENT",
            "ffs_tent": "ffs_deconvolve TENT",
        },
        references=("ref", "ref_fwhm", "ref_tent"),
        metrics=(
            Metric("reference.cluster_dice", "Clusters, Dice of ffs's map with AFNI's",
                   better="higher", line=0.9, headline=True),
            Metric("reference.tstat_r", "t-statistic, r with 3dREMLfit's", better="higher",
                   line=0.99),
            Metric("reference.min_cluster_rel_diff", "Minimum cluster size, ffs vs AFNI "
                   "(relative)", better="lower"),
            Metric("reference.acf_fwhm_rel_diff", "ACF FWHM, ffs_util_fwhm vs 3dFWHMx "
                   "(relative)", better="lower", line=0.02),
            Metric("reference.tent_r_median", "TENT response in the clusters, r (median ROI)",
                   better="higher", line=0.99),
        ),
        speedup=(("ffs", "ref"), ("ffs_fwhm", "ref_fwhm"), ("ffs_tent", "ref_tent")),
        code=("fastfuncstuff.cli.reml", "fastfuncstuff.cli.deconvolve",
              "fastfuncstuff.demo.firstlevel"),
    )  # fmt: skip

    def run(self, key, inputs, work, device):
        import nibabel as nib

        image = next(p for rel, p in inputs.items() if rel.endswith((".nii", ".nii.gz")))
        events = next((p for rel, p in inputs.items() if rel.endswith("_events.tsv")), None)
        if events is None:
            raise NotApplicableError("no events file among the inputs")
        tr = self.read_meta(inputs).get("RepetitionTime")
        if not isinstance(tr, (int, float)):
            raise NotApplicableError("no RepetitionTime in the sidecars")
        conds = _conditions(events, self.curation.get("events_columns") or {})
        if not conds:
            raise NotApplicableError("no modelled condition in the events")
        labels = {tt: _label(tt, i) for i, tt in enumerate(conds, 1)}
        if self.condition is not None:
            tt = self.condition
        else:
            tt = max(conds, key=lambda k: float(np.median([d for _, d in conds[k]])))
        if tt not in conds:
            raise ValueError(f"condition {tt!r} not among {list(conds)}")
        if self.only_condition:
            conds = {tt: conds[tt]}
            labels = {tt: labels[tt]}
        lab = labels[tt]

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        image, _ = self.trim_noise(image, work, log, res)
        nt = int(nib.Nifti1Image.from_filename(str(image)).shape[3])
        ort: list[str] = []
        if self.motion:
            reg, mot = work / "volreg.nii.gz", work / "motion.1D"
            timed(["3dvolreg", "-overwrite", "-base", "0", "-1Dfile", str(mot), "-prefix",
                   str(reg), str(image)], work, log, timeout_s=self.timeout_s)  # fmt: skip
            image, ort = reg, ["-ortvec", str(mot), "motion"]

        # -- frozen, shared: mean, mask, design ------------------------------------------
        mean, mask, xmat = work / "mean.nii.gz", work / "mask.nii.gz", work / "X.xmat.1D"
        tdir = work / "timing"
        tdir.mkdir(exist_ok=True)
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(image)], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        timed(["3dDeconvolve", "-overwrite", "-force_TR", f"{float(tr):g}", "-input",
               str(image), "-polort", "A", *_stim_args(conds, tdir), *ort, "-x1D", str(xmat),
               "-x1D_stop"], work, log, timeout_s=600)  # fmt: skip
        afni, ffs = work / "afni", work / "ffs"
        afni.mkdir(exist_ok=True)
        ffs.mkdir(exist_ok=True)
        threads = cpu_threads()
        dev = device.split(",")[0]

        # -- AFNI: blur, GLM, smoothness, thresholds --------------------------------------
        blurred, t_blur = image, 0.0
        if self.blur_fwhm:
            blurred = afni / "blur.nii.gz"
            t_blur = timed(["3dmerge", "-overwrite", "-1blur_fwhm", f"{self.blur_fwhm:g}",
                            "-doall", "-prefix", str(blurred), str(image)], work, log,
                           env={"OMP_NUM_THREADS": str(threads)})  # fmt: skip
        a_buck, errts = afni / "reml.nii.gz", afni / "errts.nii.gz"
        t_glm = timed(["3dREMLfit", "-overwrite", "-matrix", str(xmat), "-input", str(blurred),
                       "-mask", str(mask), "-tout", "-nofdr", "-Rbuck", str(a_buck),
                       "-Rerrts", str(errts)], work, log, timeout_s=self.timeout_s)  # fmt: skip
        acf_txt = afni / "fwhmx.txt"
        t_fwhm = timed(["3dFWHMx", "-overwrite", "-mask", str(mask), "-ShowMeClassicFWHM",
                        "-acf", str(afni / "acf_curve.1D"), "-input", str(errts)], work, acf_txt)  # fmt: skip
        acf = parse_fwhmx_stdout(acf_txt.read_text())
        a_v, b_v, c_v = (acf[k] for k in ("a", "b", "c"))
        cs = afni / "cs"
        t_cs = timed(["3dClustSim", "-overwrite", "-mask", str(mask), "-acf", f"{a_v:.6g}",
                      f"{b_v:.6g}", f"{c_v:.6g}", "-niml", "-prefix", str(cs)],
                     work, log, timeout_s=self.timeout_s,
                     env={"OMP_NUM_THREADS": str(threads)})  # fmt: skip
        res.timings.append(("ref", "cpu", t_blur + t_glm + t_fwhm + t_cs, threads))
        res.timings.append(("ref_fwhm", "cpu", t_fwhm, threads))
        res.provenance["ref"] = {"steps": {"3dmerge": t_blur, "3dREMLfit": t_glm, "3dFWHMx": t_fwhm,
                                           "3dClustSim": t_cs}}  # fmt: skip

        # -- ffs: the same three in one ---------------------------------------------------
        f_buck = ffs / "reml.nii.gz"
        t_ffs = timed(["ffs_reml", "-input", str(image), "-matrix", str(xmat), "-mask",
                       str(mask), *(["-do_blur", f"{self.blur_fwhm:g}", "-blur_kernel", "afni"] if self.blur_fwhm else []),
                       "-tout", "-Rbuck", str(f_buck), "-clustsim",
                       "-clustsim_prefix", str(ffs / "cs"), "-clustsim_recipe", "afni", "-device", device],
                      work, log, timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs", dev, t_ffs, ffs_threads(device)))
        f_acf = ffs / "acf_on_afni_errts.1D"
        t_ffwhm = timed(["ffs_util_fwhm", "-input", str(errts), "-mask", str(mask), "-acf1D",
                         str(f_acf), "-acf_curve", str(ffs / "acf_curve.1D"), "-device", device],
                        work, ffs / "fwhm.txt")  # fmt: skip
        res.timings.append(("ffs_fwhm", dev, t_ffwhm, ffs_threads(device)))
        fa, fb, fc, f_fwhm = parse_acf1d(f_acf)

        # -- clusters: each tool's statistic at its own table's size ----------------------
        from ..benchmark.checks.clustsim import _read_niml_dir
        from ..stats.clustsim import read_clustsim_tables_from

        a_tab = _read_niml_dir(cs)
        f_tab = read_clustsim_tables_from(f_buck)
        a_min, f_min = _min_size(a_tab), _min_size(f_tab)
        a_cl = _clusterize(a_buck, lab, a_min, afni / "clusters", work)
        f_cl = _clusterize(f_buck, lab, f_min, ffs / "clusters", work)

        def load(p: Path) -> np.ndarray:
            return np.squeeze(np.asarray(nib.Nifti1Image.from_filename(str(p)).dataobj))

        m = load(mask) > 0
        a_map, f_map = load(a_cl), load(f_cl)
        a_in, f_in = a_map > 0, f_map > 0
        dice = 2 * (a_in & f_in).sum() / max(1, a_in.sum() + f_in.sum())
        ta = load(a_buck)[..., _brick(a_buck, f"{lab}#0_Tstat")]
        tf = load(f_buck)[..., _brick(f_buck, f"{lab}#0_Tstat")]
        t_r = float(np.corrcoef(ta[m], tf[m])[0, 1])
        ref_img = nib.Nifti1Image.from_filename(str(mask))
        for side, tmap in ((afni, ta), (ffs, tf)):  # for the figure
            nib.Nifti1Image(tmap.astype(np.float32), ref_img.affine).to_filename(
                str(side / "tstat.nii.gz")
            )

        # -- responses: TENT locked to the condition, averaged in AFNI's largest clusters --
        ev = conds[tt]
        dur = float(np.median([d for _, d in ev]))
        step = TENT_STEP_TR * float(tr)
        n_knots = int(np.ceil((dur + TENT_AFTER_S) / step)) + 1
        window = round((n_knots - 1) * step, 4)
        onsets = tdir / "tent_onsets.1D"
        onsets.write_text(" ".join(f"{o:.3f}" for o, _ in ev) + "\n")
        polort = 1 + int(nt * float(tr) // 150.0)
        spec = f"TENT(0,{window:g},{n_knots})"
        a_iresp = afni / f"iresp_{lab}.nii.gz"
        # both read AFNI's blurred series: this step compares the deconvolution alone
        t_atent = timed(["3dDeconvolve", "-overwrite", "-force_TR", f"{float(tr):g}", "-input",
                         str(blurred), "-mask", str(mask), "-polort", str(polort), "-float",
                         "-noFDR", "-num_stimts", "1", "-stim_times", "1", str(onsets), spec,
                         "-stim_label", "1", lab, *ort, "-iresp", "1", str(a_iresp), "-bucket",
                         str(afni / "tent.nii.gz")], work, log,
                        timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ref_tent", "cpu", t_atent, threads))
        t_ftent = timed(["ffs_deconvolve", "-input", str(blurred), "-onsets", str(onsets),
                         "-labels", lab, "-model", "TENT", "-window", "0", f"{window:g}",
                         "-tent-n-basis", str(n_knots), "-polort", str(polort), *ort, "-tr",
                         f"{float(tr):g}", "-mask", str(mask), "-dont_scale", "-prefix",
                         str(ffs / "dec"), "-device", device], work, log,
                        timeout_s=self.timeout_s)  # fmt: skip
        res.timings.append(("ffs_tent", dev, t_ftent, ffs_threads(device)))
        f_iresp = ffs / f"dec_iresp_{lab}.nii.gz"

        base = load(mean)
        ai, fi = load(a_iresp), load(f_iresp)
        ids, sizes = np.unique(a_map[a_map > 0], return_counts=True)
        rois = [int(i) for i in ids[np.argsort(-sizes)][:N_ROIS]]
        curves, rs = [], []
        for i in rois:
            sel = a_map == i
            scale = 100.0 / max(float(base[sel].mean()), 1e-6)  # percent of the ROI mean
            # 3dDeconvolve's -iresp is sampled every TR, ffs's at the knots: compare at knots
            knots = np.arange(n_knots) * step
            ca_tr = ai[sel].mean(0) * scale
            ca = np.interp(knots, np.arange(ca_tr.size) * float(tr), ca_tr)
            cf = fi[sel].mean(0) * scale
            peak = np.unravel_index(np.argmax(np.where(sel, np.abs(ta), 0)), sel.shape)
            curves.append({"roi": i, "n_vox": int(sel.sum()), "peak_ijk": [int(v) for v in peak],
                           "sign": float(np.sign(ta[peak])), "afni": ca.tolist(), "afni_tr": ca_tr.tolist(),
                           "ffs": cf.tolist()})  # fmt: skip
            rs.append(float(np.corrcoef(ca, cf)[0, 1]))
        (work / "tent_curves.json").write_text(__import__("json").dumps({
            "condition": tt, "label": lab, "tr": float(tr), "window_s": window,
            "n_knots": n_knots, "duration_s": dur, "rois": curves}))  # fmt: skip

        res.metrics["reference"] = {
            "cluster_dice": float(dice),
            "tstat_r": t_r,
            "n_clusters_afni": float(len(ids)),
            "n_clusters_ffs": float(len(np.unique(f_map[f_map > 0]))),
            "min_cluster_afni": a_min,
            "min_cluster_ffs": f_min,
            "min_cluster_rel_diff": abs(f_min - a_min) / a_min,
            "acf_a": a_v, "acf_b": b_v, "acf_c": c_v, "acf_fwhm_afni": acf["fwhm"],
            "acf_a_ffs": fa, "acf_b_ffs": fb, "acf_c_ffs": fc, "acf_fwhm_ffs": f_fwhm,
            "acf_fwhm_rel_diff": abs(f_fwhm - acf["fwhm"]) / acf["fwhm"],
            "tent_r_median": float(np.median(rs)) if rs else float("nan"),
            "tent_r_min": float(min(rs)) if rs else float("nan"),
        }  # fmt: skip
        res.provenance["design"] = {"condition": tt, "label": lab, "tent": spec,
                                    "pval": PVAL, "alpha": ALPHA, "nn": NN}  # fmt: skip
        res.provenance["ffs"] = {"tool": "ffs_reml", **ffs_version(), "device": device}
        for p in (a_buck, f_buck, a_cl, f_cl, mean, mask, xmat, a_iresp, f_iresp, log):
            res.artifacts.append((p, "keep"))
        res.artifacts.append((errts, "regenerable"))
        return res


def acf_curve(a: float, b: float, c: float, r: np.ndarray) -> np.ndarray:
    """AFNI's mixed ACF model: a Gaussian of width b plus (1-a) of an exponential."""
    return a * np.exp(-(r * r) / (2 * b * b)) + (1 - a) * np.exp(-r / c)
