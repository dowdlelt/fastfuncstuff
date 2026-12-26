"""moco: ffs_moco against 3dvolreg on the raw run, both with heptic interpolation.

The frozen input is the raw first-echo magnitude itself, so nothing upstream can differ.
Judged against the reference (motion parameters, matrices, mean image, corrected series).
Synthetic-truth scoring (scripts/moco_truth) is the next judge to add.
"""

from __future__ import annotations

from pathlib import Path

from ..arms import MCFLIRT, NIIMATH, available
from ..refstore import file_sha256, get_values, put_values, store_root, timed_ref
from ..report_spec import Metric, ReportSpec
from ..validation import (
    brain_displacement,
    compare_1d_params,
    compare_aff12_series,
    compare_volumes,
)
from .base import (
    Check,
    UnitResult,
    afni_version,
    compress_keep,
    cpu_threads,
    ffs_threads,
    ffs_version,
    first_steady_volume,
    timed,
    volume_means,
)

# validation.brain_displacement's scores
DISPLACEMENT = (
    "disp_rms_median_mm",
    "disp_rms_p95_mm",
    "disp_rms_max_mm",
    "disp_voxel_max_mm",
)

MOTION_PARAM_NAMES = ["roll", "pitch", "yaw", "dS", "dL", "dP"]

# Same settings as the old stage (stages/moco.py), whose thresholds stay the fastbench gate.
# The base volume is chosen per run (first steady-state volume), not fixed at 0.
REF_ARGS = ["-heptic"]
FFS_ARGS = ["-interp", "heptic", "-final", "heptic", "-save_mean"]
FFS_VASO_ARGS = [
    "-vaso",
    "-interp",
    "heptic",
    "-final",
    "heptic",
    "-vaso_save_unshifted",
]


def _tstat_mean(series: Path, mean: Path, work: Path, log: Path):
    """The maker of a by-value reference's mean (3dTstat, untimed), run while the series
    exists."""
    return lambda: timed(["3dTstat", "-overwrite", "-prefix", str(mean), str(series)], work, log)


def _is_cbv_path(src) -> bool:
    from ...cli_utils import parse_prefix

    return parse_prefix(str(src)).stem.endswith("_cbv")


def _score_realdata(src, series: dict[str, Path], motion_1d: Path) -> dict[str, float | None]:
    """motion_locked_variance on the brain of the raw mean, eroded 2 voxels so the tools'
    different edge fill (zeros, nearest, clipped) stays out of the score."""
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import binary_erosion

    from ..validation import motion_locked_variance

    img = nib.load(str(src))
    mean = np.asarray(img.dataobj, dtype=np.float32).mean(-1)
    mask = binary_erosion(mean > 0.1 * np.quantile(mean, 0.98), iterations=2)
    mp = np.loadtxt(motion_1d, comments="#").reshape(-1, 6)
    regs = np.c_[mp, np.r_[np.zeros((1, 6)), np.diff(mp, axis=0)]]
    tr = float(img.header.get_zooms()[3]) if len(img.header.get_zooms()) > 3 else 2.0
    return motion_locked_variance(series, regs, tr or 2.0, mask)


def _realdata_version() -> str:
    """What a stored reference series' scores depend on besides its own key: this scorer's
    code. A change makes the stored scores miss, and the reference is refit once."""
    import hashlib
    import inspect

    from ..validation import motion_locked_variance

    src = inspect.getsource(_score_realdata) + inspect.getsource(motion_locked_variance)
    return hashlib.sha1(src.encode()).hexdigest()[:12]


def _score_moco_pair(
    ref_motion, ref_aff12, ref_mean, ffs_motion, ffs_aff12, ffs_mean
) -> dict[str, float | None]:
    """Parameters, matrices and the mean image: what a by-value reference keeps (the
    corrected series is not stored; its own scores are, see :meth:`MocoCheck._realdata`)."""
    mp = compare_1d_params(str(ref_motion), str(ffs_motion))
    af = compare_aff12_series(str(ref_aff12), str(ffs_aff12))
    mv = compare_volumes(str(ref_mean), str(ffs_mean))
    m: dict[str, float | None] = {
        "motion_min_r": mp.get("min_r"),
        "motion_mean_r": mp.get("mean_r"),
        "aff12_max_trans_mm": af.get("max_trans_diff"),
        "aff12_max_rot": af.get("max_rot_diff"),
        "mean_image_r": mv.get("r"),
        **brain_displacement(ref_aff12, ffs_aff12, ref_mean),
    }
    for name, r in zip(MOTION_PARAM_NAMES, mp.get("per_column_r", []), strict=False):
        m[f"motion_r_{name}"] = r
    from ..stages.moco import THRESHOLDS as T

    m["old_gate_pass"] = float(
        (m["mean_image_r"] is not None and m["mean_image_r"] >= T["mean_image_min_r"])
        and (m["motion_mean_r"] is not None and m["motion_mean_r"] >= T["motion_param_mean_r"])
        and (
            m["aff12_max_trans_mm"] is not None
            and m["aff12_max_trans_mm"] <= T["aff12_max_trans_diff_mm"]
        )
        and (m["aff12_max_rot"] is not None and m["aff12_max_rot"] <= T["aff12_max_rot_diff"])
    )
    return m


def _detect_vaso_first(means, trim: int | None = None) -> str:
    """In tissue, nulled is darker than BOLD: whichever parity is brighter is BOLD."""
    import numpy as np

    m = np.asarray(means, dtype=float)
    if trim is not None and trim + 2 <= m.size:
        # Advance to an even index >= trim so index-0 parity matches the raw file.
        start = trim + (trim % 2)
    else:
        start = 4 if m.size >= 8 else 0
    even = float(np.median(m[start::2]))
    odd = float(np.median(m[start + 1 :: 2]))
    return "bold" if even > odd else "nulled"


def _vaso_pair_tr(header_info: dict) -> float:
    zooms = header_info["header"].get_zooms()
    hdr_tr = float(zooms[3]) if len(zooms) > 3 else 0.0
    return max(hdr_tr * 2.0, 2.0) if hdr_tr > 0 else 2.0


def _vaso_ffs_cmd(
    src, prefix, first: str, trim: int, pair_tr: float, base: int, device: str
) -> list[str]:
    return [
        "ffs_moco", *FFS_VASO_ARGS,
        "-vaso_first", first, "-vaso_trim", str(trim), "-pair_tr", f"{pair_tr:g}",
        "-base", str(base), "-input", str(src), "-prefix", str(prefix), "-device", device,
    ]  # fmt: skip


class MocoCheck(Check):
    name = "moco"
    description = "Motion correction: ffs_moco vs 3dvolreg (heptic), raw run as input"
    needs = [[]]  # any functional run
    sampling = "breadth"
    reference = "AFNI 3dvolreg"
    ffs_only_ok = False  # reference ~1 min or less: -sides ffs runs it whole
    report = ReportSpec(
        summary="Raw run, registered to its first steady-state volume: ffs_moco against 3dvolreg, "
        "both heptic.",
        tools={"volreg": "3dvolreg", "niimath": "niimath -moco", "mcflirt": "mcflirt", "ffs": "ffs_moco"},
        timing={"ref": "3dvolreg", "ref_niimath": "niimath -moco", "ref_mcflirt": "mcflirt",
                "ffs": "ffs_moco"},
        references=("ref", "volreg", "niimath", "mcflirt", "ref_niimath", "ref_mcflirt"),
        metrics=(
            Metric("reference.aff12_max_trans_mm", "Largest translation difference (mm)",
                   log=True,
                   note="Over all volumes, between the two tools' base-to-source matrices."),
            Metric("reference.aff12_max_rot", "Largest rotation-block difference",
                   line=0.05, line_label="gate", log=True,
                   note="Largest element difference of the matrices' 3x3 blocks."),
            Metric("reference.disp_rms_median_mm", "Distance from 3dvolreg over the brain, typical volume (mm)",
                   log=True, note="RMS over the brain's voxels of the distance between where the two "
                   "tools put them; the median over the run's volumes."),
            Metric("reference.disp_rms_p95_mm", "Distance from 3dvolreg over the brain, 95th percentile of volumes (mm)",
                   log=True, note="The same distance, at the level 95% of the run's volumes stay "
                   "under: one odd volume does not set it."),
            Metric("reference.disp_rms_max_pct_voxel",
                   "Distance from 3dvolreg over the brain, worst volume (% of a voxel)",
                   line=5.0, line_label="gate", log=True, headline=True,
                   note="The distance in the run's worst volume, against the edge of a cube of "
                   "the run's voxel volume. Up to 5% matches (0.1 mm at 2 mm voxels); 5 to 10% "
                   "just misses."),
            Metric("reference.disp_rms_max_mm", "Distance from 3dvolreg over the brain, worst volume (mm)",
                   line=0.1, line_label="5% of a 2 mm voxel", log=True,
                   note="The same distance in mm."),
            Metric("reference.mean_image_r", "Mean corrected image, r with 3dvolreg's",
                   better="higher", line=0.98, line_label="gate"),
            Metric("reference.motion_min_r", "Motion parameters, lowest r over the six",
                   better="higher"),
            Metric("realdata.motion_r2_{tool}", "Motion-locked variance left (median partial R²)",
                   note="One regressor set for every tool (3dvolreg's six parameters and their "
                   "differences) beyond drift; lower is better at matched smoothness."),
            Metric("realdata.fwhm_{tool}", "Smoothness of the corrected series (FWHM, voxels)",
                   better="none", note="Interpolation smoothing also lowers motion R²."),
        ),
        speedup=(("ffs", "ref"), ("ffs", "ref_niimath"), ("ffs", "ref_mcflirt")),
        code=("fastfuncstuff.cli.moco", "fastfuncstuff.benchmark.checks.moco"),
        judged=(
            ("realdata.motion_r2_{tool}", "ffs", "mcflirt", 0.002),
            ("realdata.motion_r2_{tool}", "ffs", "volreg", 0.002),
            ("realdata.motion_r2_{tool}", "ffs", "niimath", 0.002),
        ),
        info=(("reference.disp_rms_p95_mm", "", ""),),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        return [first.rel]

    def _run_vaso(self, src: Path, work: Path, device: str) -> UnitResult:
        from ...processing import vaso as vaso_lib
        from ...processing.io import load_image, save_image

        ref, ffs = work / "ref", work / "ffs"
        ref.mkdir(parents=True, exist_ok=True)
        ffs.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()

        if getattr(self, "curation", None) and self.curation.get("noise_volumes") is not None:
            src, _ = self.trim_noise(src, work, log, res)
        data, header_info = load_image(str(src))
        means = vaso_lib.volume_means(data)
        n_noise = vaso_lib.trailing_noise_volumes(means)
        if n_noise:
            data = data[: data.shape[0] - n_noise]
            means = means[: means.size - n_noise]
        trim = vaso_lib.detect_steady_state(means)
        first = _detect_vaso_first(means, trim=trim)
        split = vaso_lib.split_streams(data, first=first, trim=trim)
        pair_tr = _vaso_pair_tr(header_info)
        base = 0
        res.provenance["vaso"] = {
            "first": first, "trim": trim, "n_noise": n_noise,
            "n_discarded": split.n_discarded, "n_tail": split.n_tail,
            "n_pairs": split.n_pairs, "pair_tr": pair_tr, "base_index": base,
        }  # fmt: skip
        res.provenance["base_volume"] = {
            "index": base,
            "rule": "first pair after vaso steady-state trim",
        }

        threads = cpu_threads()
        ref_in = {"nulled": ref / "nulled_in.nii", "bold": ref / "bold_in.nii"}
        if self.with_reference:
            t_ref: float | None = 0.0
            save_image(split.nulled.contiguous(), str(ref_in["nulled"]), header_info=header_info)
            save_image(split.bold.contiguous(), str(ref_in["bold"]), header_info=header_info)
            for name in ("nulled", "bold"):
                outs = [
                    ref / f"{name}_moco.nii",
                    ref / f"{name}_motion.1D",
                    ref / f"{name}_moco.aff12.1D",
                ]
                mean = ref / f"{name}_mean.nii"
                t = timed_ref(
                    [
                        "3dvolreg", "-overwrite", *REF_ARGS, "-base", str(base),
                        "-prefix", str(outs[0]), "-1Dfile", str(outs[1]),
                        "-1Dmatrix_save", str(outs[2]), str(ref_in[name]),
                    ],
                    outs, work, log, version=afni_version(), threads=threads,
                    provenance=res.provenance.setdefault("ref_store", {}), timeout_s=self.timeout_s,
                    keep=outs[1:], derive=([mean], _tstat_mean(outs[0], mean, work, log)),
                )  # fmt: skip
                t_ref = None if t is None or t_ref is None else t_ref + t
            if t_ref is not None:
                res.timings.append(("ref", "cpu", t_ref, threads))

        ffs_cmd = _vaso_ffs_cmd(src, ffs / "moco.nii", first, trim, pair_tr, base, device)
        t_ffs = timed(ffs_cmd, work, log, timeout_s=self.timeout_s)
        # Unshifted BOLD matches 3dvolreg on BOLD's own acquisition times.
        timed(
            [
                "3dTstat",
                "-overwrite",
                "-prefix",
                str(ffs / "mean_moco_bold_unshifted.nii"),
                str(ffs / "moco_bold_unshifted.nii"),
            ],
            work,
            log,
        )
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))

        if self.with_reference:
            scores = {
                "nulled": _score_moco_pair(
                    ref / "nulled_motion.1D",
                    ref / "nulled_moco.aff12.1D",
                    ref / "nulled_mean.nii",
                    ffs / "moco_null_motion.1D",
                    ffs / "moco_null.aff12.1D",
                    ffs / "mean_moco_null.nii",
                ),
                "bold": _score_moco_pair(
                    ref / "bold_motion.1D",
                    ref / "bold_moco.aff12.1D",
                    ref / "bold_mean.nii",
                    ffs / "moco_bold_motion.1D",
                    ffs / "moco_bold.aff12.1D",
                    ffs / "mean_moco_bold_unshifted.nii",
                ),
            }

            def _agg(key: str, fn) -> float | None:
                vals = [scores[c][key] for c in ("nulled", "bold") if scores[c][key] is not None]
                return float(fn(vals)) if vals else None

            m: dict[str, float | None] = {
                "motion_min_r": _agg("motion_min_r", min),
                "motion_mean_r": _agg("motion_mean_r", lambda v: sum(v) / len(v)),
                "aff12_max_trans_mm": _agg("aff12_max_trans_mm", max),
                "aff12_max_rot": _agg("aff12_max_rot", max),
                "mean_image_r": _agg("mean_image_r", min),
                **{k: _agg(k, max) for k in DISPLACEMENT},
                "old_gate_pass": float(
                    bool(scores["nulled"]["old_gate_pass"])
                    and bool(scores["bold"]["old_gate_pass"])
                ),
            }
            for name in MOTION_PARAM_NAMES:
                m[f"motion_r_{name}"] = _agg(f"motion_r_{name}", min)
            for contrast, sc in scores.items():
                for k, v in sc.items():
                    m[f"{contrast}_{k}"] = v
            res.metrics["reference"] = m
            for p in (
                ref_in["nulled"],
                ref_in["bold"],
                ref / "nulled_moco.nii",
                ref / "bold_moco.nii",
            ):
                res.artifacts.append((p, "regenerable"))
            for p in (
                ref / "nulled_motion.1D",
                ref / "bold_motion.1D",
                ref / "nulled_moco.aff12.1D",
                ref / "bold_moco.aff12.1D",
                ref / "nulled_mean.nii",
                ref / "bold_mean.nii",
            ):
                if p.exists():
                    res.artifacts.append((compress_keep(p), "keep"))
            res.provenance["ref"] = {
                "tool": "3dvolreg (split nulled + bold)",
                "version": afni_version("3dvolreg"),
                "args": REF_ARGS,
            }

        for p in (
            ffs / "moco_null.nii",
            ffs / "moco_bold.nii",
            ffs / "moco_bold_unshifted.nii",
            ffs / "moco_vaso.nii",
        ):
            res.artifacts.append((p, "regenerable"))
        for p in (
            ffs / "moco_null_motion.1D",
            ffs / "moco_bold_motion.1D",
            ffs / "moco_bold_motion_aligned.1D",
            ffs / "moco_null.aff12.1D",
            ffs / "moco_bold.aff12.1D",
            ffs / "mean_moco_null.nii",
            ffs / "mean_moco_bold.nii",
            ffs / "mean_moco_bold_unshifted.nii",
            ffs / "mean_moco_vaso.nii",
            ffs / "moco_motion_compare.tsv",
            log,
        ):
            if p.exists():
                res.artifacts.append((compress_keep(p), "keep"))

        res.provenance["ffs"] = {
            "tool": "ffs_moco -vaso", **ffs_version(), "args": FFS_VASO_ARGS, "device": device,
            "note": "single-run process: timing includes interpreter and compile warm-up",
        }  # fmt: skip
        return res

    def _run_arms(
        self, src, base, work, log, res, threads, arms=(NIIMATH, MCFLIRT), refit=False
    ) -> dict[str, Path]:
        """The extra references this host has (niimath, mcflirt), each at its defaults,
        writing uncompressed NIfTI like the others so gzip stays out of the timings."""
        series = {}
        for arm in available(*arms):
            d = work / arm.name
            d.mkdir(exist_ok=True)
            exe = str(arm.path())
            if arm is NIIMATH:
                outs = [d / "moco.nii", d / "motion.1D"]
                cmd = [exe, str(src), "-gz", "0", "-p", str(threads), "-moco", "-ref", str(base),
                       "-1Dfile", str(outs[1]), str(outs[0])]  # fmt: skip
                env, n_thr = None, threads
            else:
                outs = [d / "moco.nii", d / "moco.par"]
                cmd = [
                    exe,
                    "-in",
                    str(src),
                    "-out",
                    str(d / "moco"),
                    "-refvol",
                    str(base),
                    "-plots",
                ]
                env, n_thr = {"FSLOUTPUTTYPE": "NIFTI"}, 1
            t = timed_ref(
                cmd, outs, work, log, version=arm.version(), threads=n_thr, env=env,
                provenance=res.provenance.setdefault(f"ref_store_{arm.name}", {}),
                timeout_s=self.timeout_s, keep=outs[1:], refit=refit,
            )  # fmt: skip
            if t is not None:
                res.timings.append((f"ref_{arm.name}", "cpu", t, n_thr))
            res.provenance[f"ref_{arm.name}"] = {"tool": arm.name, "version": arm.version(),
                                                 "args": cmd[1:]}  # fmt: skip
            res.artifacts.append((outs[0], "regenerable"))
            res.artifacts.append((outs[1], "keep"))
            series[arm.name] = outs[0]
        return series

    def _run_volreg(self, src, base, ref, work, log, res, threads, refit=False) -> None:
        outs = [ref / "moco.nii", ref / "motion.1D", ref / "moco.aff12.1D"]
        t_ref = timed_ref(
            [
                "3dvolreg", "-overwrite", *REF_ARGS, "-base", str(base), "-prefix", str(outs[0]),
                "-1Dfile", str(outs[1]), "-1Dmatrix_save", str(outs[2]), str(src),
            ],
            outs, work, log, version=afni_version(), threads=threads,
            provenance=res.provenance.setdefault("ref_store", {}), timeout_s=self.timeout_s,
            keep=outs[1:], derive=([ref / "mean.nii"], _tstat_mean(outs[0], ref / "mean.nii", work, log)),
            refit=refit,
        )  # fmt: skip
        if t_ref is not None:
            res.timings.append(("ref", "cpu", t_ref, threads))

    def _realdata(self, src, base, series, work, log, res, threads) -> dict[str, float | None]:
        """Motion-locked variance and smoothness of every corrected series. A reference's
        series is not stored (by value), so its scores are, on its store entry, under the
        scorer's version and the regressors (3dvolreg's parameters); a hit missing them
        refits that reference once."""
        ref = work / "ref"
        root = store_root(work)
        stores = {
            "volreg": "ref_store",
            "niimath": "ref_store_niimath",
            "mcflirt": "ref_store_mcflirt",
        }
        key = {n: res.provenance.get(p, {}).get("store_key") for n, p in stores.items()}
        tag = f"realdata|{_realdata_version()}|{file_sha256(ref / 'motion.1D')}"

        def stored(n):
            return get_values(root, key.get(n), f"{tag}|{n}")

        lost = [
            n for n, p in series.items() if n in stores and not p.is_file() and stored(n) is None
        ]
        if "volreg" in lost:
            self._run_volreg(src, base, ref, work, log, res, threads, refit=True)
        if arms := [a for a in (NIIMATH, MCFLIRT) if a.name in lost]:
            self._run_arms(src, base, work, log, res, threads, tuple(arms), refit=True)
        present = {n: p for n, p in series.items() if p.is_file()}
        m = _score_realdata(src, present, ref / "motion.1D")
        for n in series:
            if n not in stores:
                continue
            if n in present:
                put_values(root, key.get(n), f"{tag}|{n}",
                           {k: v for k, v in m.items() if k.endswith(f"_{n}")})  # fmt: skip
            else:
                m.update(stored(n) or {})
        return m

    def run(self, key, inputs, work, device):
        (src,) = inputs.values()
        if _is_cbv_path(src):
            return self._run_vaso(Path(src), work, device)
        ref, ffs = work / "ref", work / "ffs"
        ref.mkdir(parents=True, exist_ok=True)
        ffs.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()
        src, _ = self.trim_noise(src, work, log, res)
        base = first_steady_volume(volume_means(src))
        res.provenance["base_volume"] = {
            "index": base,
            "rule": "first volume within 5% of the run median mean",
        }

        threads = cpu_threads()
        from concurrent.futures import ThreadPoolExecutor

        # 3dvolreg and mcflirt are single-threaded: run them side by side on separate cores
        # (~67 + 48 s a unit, 12-03). mcflirt keeps its own log so the $/# wall pairs in
        # commands.log stay in order for the reference store's adoption. ffs and niimath
        # (multi-threaded) still run alone, after both, so their timings stay clean.
        side = None
        if self.with_reference:
            mc_log = work / "commands.mcflirt.log"
            with ThreadPoolExecutor(1) as pool:
                side = pool.submit(
                    self._run_arms, src, base, work, mc_log, res, threads, (MCFLIRT,)
                )
                self._run_volreg(src, base, ref, work, log, res, threads)
            if mc_log.is_file():
                res.artifacts.append((mc_log, "keep"))
        side_series = side.result() if side is not None else {}

        t_ffs = timed(
            [
                "ffs_moco", *FFS_ARGS, "-base", str(base), "-input", str(src), "-prefix", str(ffs / "moco.nii"),
                "-1Dfile", str(ffs / "motion.1D"), "-1Dmatrix_save", str(ffs / "moco.aff12.1D"),
                "-device", device,
            ],
            work, log, timeout_s=self.timeout_s,
        )  # fmt: skip
        (ffs / "mean_moco.nii").replace(ffs / "mean.nii")
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))

        if self.with_reference:
            series = {"volreg": ref / "moco.nii", "ffs": ffs / "moco.nii"}
            series |= self._run_arms(src, base, work, log, res, threads, (NIIMATH,))
            series |= side_series
            res.metrics["realdata"] = self._realdata(src, base, series, work, log, res, threads)
            res.metrics["reference"] = _score_moco_pair(
                ref / "motion.1D",
                ref / "moco.aff12.1D",
                ref / "mean.nii",
                ffs / "motion.1D",
                ffs / "moco.aff12.1D",
                ffs / "mean.nii",
            )
            res.artifacts.append((ref / "moco.nii", "regenerable"))
            for p in (ref / "motion.1D", ref / "moco.aff12.1D", ref / "mean.nii"):
                res.artifacts.append((compress_keep(p), "keep"))
            res.provenance["ref"] = {
                "tool": "3dvolreg",
                "version": afni_version("3dvolreg"),
                "args": REF_ARGS,
            }

        res.artifacts.append((ffs / "moco.nii", "regenerable"))
        for p in (ffs / "motion.1D", ffs / "moco.aff12.1D", ffs / "mean.nii", log):
            res.artifacts.append((compress_keep(p), "keep"))

        res.provenance["ffs"] = {
            "tool": "ffs_moco", **ffs_version(), "args": FFS_ARGS, "device": device,
            "note": "single-run process: timing includes interpreter and compile warm-up",
        }  # fmt: skip
        return res
