"""nordic: ffs_nordic against MATLAB NIFTI_NORDIC on magnitude + phase runs.

The frozen input is the raw first-echo magnitude and its phase. Both tools get the same
trailing noise-volume count: curated, else detected (``trailing_noise_count``). Unlike the
other checks, the noise volumes are kept, because NORDIC estimates thermal noise from them.

Judges:
- reference: the median per-voxel time-series r of the denoised signal volumes, and the
  g-factor map r. Settings are those of the old stage (stages/nordic.py), so the numbers
  read on the fastbench scale.
- intrinsic: median tSNR in the automask (signal volumes) for the raw run, the reference
  and each ffs variant. It is scored the same way for every side. tSNR alone cannot say
  which denoiser is right (removing signal also raises tSNR), but a large gap between the
  tools is a finding.

MATLAB holds the complex series in double, about 16 bytes x voxels x volumes several times
over. A run whose estimate exceeds MATLAB_MAX_GB fails the unit before MATLAB starts, so
an overnight run under a MemoryMax cap is never killed whole.

``nordic_mag`` is the same comparison without phase, which most shared data lacks: MATLAB's
``magnitude_only`` (its phase argument must be given but is never opened) against
``-magnitude-only``.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import replace

import numpy as np

from ... import site_config
from ..fetch import sha256
from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from .base import (
    Check,
    UnitResult,
    cpu_threads,
    ffs_threads,
    ffs_version,
    matlab_exe,
    timed_cached,
    trailing_noise_count,
    volume_means,
)

# under the overnight service MemoryMax (scripts/bench_overnight.sh, 200G) with room for
# the check's own float32 copies; override per host with FFS_MATLAB_MAX_GB
MATLAB_MAX_GB = float(os.environ.get("FFS_MATLAB_MAX_GB") or 160)
MATLAB_COPIES = 4  # complex double working copies NIFTI_NORDIC holds at its peak (estimate)

REF_ARGA = {"temporal_phase": 1, "phase_filter_width": 10, "NORDIC": 1, "save_gfactor_map": 1}
# ffs flags that reproduce MATLAB's estimator and g-factor overlap (old stage)
FFS_PARITY = ["-temporal-phase", "1", "-phase-filter-width", "10", "-noise-sigma-first-vol",
              "-gfactor-patch-overlap", "2", "-decomp-method", "eigh"]  # fmt: skip
FFS_VARIANTS = {"ffs": FFS_PARITY, "ffs_default": []}


def _is_phase(f) -> bool:
    return f.ent.get("part") == "phase" or f.suffix == "phase"


def ts_corr_median(a: np.ndarray, b: np.ndarray, mask: np.ndarray, keep: int) -> float:
    """Median per-voxel time-series r over the first ``keep`` volumes, slice by slice."""
    from ..stages.nordic import _ts_corr_median

    return _ts_corr_median(a, b, mask, keep)


def median_tsnr(x: np.ndarray, mask: np.ndarray, keep: int) -> float:
    v = x[..., :keep][mask].astype(np.float64)
    sd = v.std(axis=1)
    ok = sd > 0
    return float(np.median(v.mean(axis=1)[ok] / sd[ok])) if ok.any() else float("nan")


def matlab_gb(shape: tuple[int, ...]) -> float:
    return float(np.prod(shape)) * 16 * MATLAB_COPIES / 1e9


class NordicCheck(Check):
    name = "nordic"
    description = "NORDIC: ffs_nordic vs MATLAB NIFTI_NORDIC on magnitude + phase"
    needs = [["phase"]]
    sampling = "breadth"
    reference = "MATLAB NIFTI_NORDIC"
    report = ReportSpec(
        summary="NORDIC on magnitude + phase: ffs_nordic (parity, default) against MATLAB "
        "NIFTI_NORDIC.",
        tools={"raw": "raw", "ref": "NIFTI_NORDIC", "ffs": "ffs_nordic (parity)",
               "ffs_default": "ffs_nordic"},
        timing={"ref": "NIFTI_NORDIC", "ffs": "ffs_nordic (parity)", "ffs_default": "ffs_nordic"},
        references=("raw", "ref"),
        metrics=(
            Metric("intrinsic.tsnr_{tool}", "Median tSNR", better="higher", log=True),
            Metric("reference.ts_median_r", "Denoised series, median r with MATLAB", better="higher", line=0.98, headline=True),
            Metric("reference.gfactor_r", "g-factor map, r with MATLAB", better="higher"),
        ),
        speedup=(("ffs", "ref"), ("ffs_default", "ref")),
        code=("fastfuncstuff.cli.nordic", "fastfuncstuff.benchmark.checks.nordic"),
    )  # fmt: skip
    timeout_s = 4 * 3600.0
    magnitude_only = False

    def unit_inputs(self, files, index):
        mags = [f for f in files if not _is_phase(f)]
        first = sorted(mags, key=lambda f: int(f.ent.get("echo", "1")))[0]
        echo = first.ent.get("echo", "1")
        phase = [f for f in files if _is_phase(f) and f.ent.get("echo", "1") == echo]
        rels = [first.rel] + [m.rel for m in index.matching(first, ".json")]
        if self.magnitude_only:
            return rels
        return rels + [p.rel for p in phase[:1]]

    def run(self, key, inputs, work, device):
        import nibabel as nib

        imgs = [r for r in inputs if r.endswith((".nii", ".nii.gz"))]
        phase_rel = next(
            (r for r in imgs if "part-phase" in r or r.endswith("_phase.nii.gz")), None
        )
        mag_rel = next(r for r in imgs if r != phase_rel)
        if phase_rel is None and not self.magnitude_only:
            raise ValueError("no phase image among the inputs")
        mag = inputs[mag_rel]
        phase = None if self.magnitude_only else inputs[phase_rel]
        shape = nib.Nifti1Image.from_filename(str(mag)).shape
        if self.with_reference and matlab_gb(shape) > MATLAB_MAX_GB:
            raise ValueError(
                f"MATLAB NORDIC needs ~{matlab_gb(shape):.0f} GB for {shape} "
                f"(cap {MATLAB_MAX_GB:g} GB): too big for an unattended run"
            )
        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        res = UnitResult()

        curated = self.curation.get("noise_volumes")
        detected = trailing_noise_count(volume_means(mag))
        k = int(curated) if curated is not None else detected
        res.provenance["noise_volumes"] = {"used": k, "detected": detected, "curated": curated,
                                           "n_volumes": shape[3], "kept_for_denoising": True}  # fmt: skip

        def run_ffs() -> dict:
            outs = {}
            for side, extra in FFS_VARIANTS.items():
                d = work / side
                d.mkdir(exist_ok=True)
                source = ["-magnitude-only"] if phase is None else ["-input-phase", str(phase)]
                cmd = ["ffs_nordic", "-input-magn", str(mag), *source, "-prefix", str(d / "nordic"), "-noise-volume-last", str(k),
                       "-save-gfactor-map", *extra, "-device", device]  # fmt: skip
                t = timed_cached(cmd, d / "stamp.json", [d / "nordic.nii.gz"], work, log,
                                 timeout_s=self.timeout_s)  # fmt: skip
                res.timings.append((side, device.split(",")[0], t, ffs_threads(device)))
                outs[side] = (d / "nordic.nii.gz", d / "nordic_gfactor.nii.gz")
            return outs

        if not self.with_reference:  # a thread sweep: ffs alone, no MATLAB
            for p, gp in run_ffs().values():
                res.artifacts += [(p, "regenerable"), (gp, "keep")]
            return res

        # MATLAB writes beside its cwd: give it symlinks with plain names
        ref = work / "ref"
        ref.mkdir(exist_ok=True)
        ext = ".nii.gz" if str(mag).endswith(".gz") else ".nii"
        for name, src in (("mag", mag), ("phase", phase)):
            if src is None:
                continue
            dst = ref / f"{name}{ext}"
            dst.unlink(missing_ok=True)
            dst.symlink_to(src)
        # NIFTI_NORDIC writes its output in the magnitude's datatype, so an integer input
        # comes back rounded to integers (ds006947: a g-factor of 6 distinct values, time
        # series r 0.92). Hand it a float32 copy; the phase datatype does not reach the output.
        mag_img = nib.Nifti1Image.from_filename(str(mag))
        if np.issubdtype(mag_img.get_data_dtype(), np.integer):
            (ref / f"mag{ext}").unlink()
            ext_mag = ".nii"
            f32 = nib.Nifti1Image(np.asarray(mag_img.dataobj, dtype=np.float32), mag_img.affine,
                                  mag_img.header)  # fmt: skip
            f32.set_data_dtype(np.float32)
            f32.header.set_slope_inter(1.0, 0.0)
            nib.save(f32, ref / "mag.nii")
            res.provenance["ref_input_cast"] = {"mag": f"{mag_img.get_data_dtype()} -> float32"}
        else:
            ext_mag = ext
        del mag_img
        threads = cpu_threads()
        toolbox = site_config.get("nordic")
        if self.with_reference and toolbox is None:
            raise RuntimeError("no NIFTI_NORDIC toolbox: run ffs_util_config")
        arga = {**REF_ARGA, "noise_volume_last": k}
        phase_arg, phase_sha = f"phase{ext}", ""
        if phase is None:
            arga["magnitude_only"] = 1
            phase_arg = "unused"
        else:
            phase_sha = f" phase:{sha256(phase)}"
        script = (
            f"maxNumCompThreads({threads}); addpath(genpath('{toolbox}')); "
            + " ".join(f"ARGA.{a} = {v};" for a, v in arga.items())
            + f" NIFTI_NORDIC('mag{ext_mag}', '{phase_arg}', 'nordic', ARGA);"
        )
        out_ref, gf_ref = ref / "nordic.nii", ref / "gfactor_nordic.nii"
        matlab = matlab_exe()
        # Through the reference store, so an ffs change never refits MATLAB (4-10 min a
        # long run): the unit's own copy is pruned as regenerable, and a cache kept only
        # there sent every redo back to MATLAB. The script names its inputs as plain
        # 'mag.nii' inside one string, which the store's path hashing cannot see, so
        # their bytes go into the version or every unit would share one key.
        prov: dict = {}
        version = f"NIFTI_NORDIC {toolbox} mag:{sha256(mag)}{phase_sha}"
        t_ref = timed_ref(
            [matlab, "-batch", script], [out_ref, gf_ref], ref, log,
            version=version, threads=threads, provenance=prov, timeout_s=self.timeout_s,
        )  # fmt: skip
        if t_ref is not None:
            res.timings.append(("ref", "cpu", t_ref, threads))

        outs = run_ffs()

        load = lambda p: np.asarray(nib.Nifti1Image.from_filename(str(p)).dataobj, np.float32)  # noqa: E731
        raw, r = load(mag), load(out_ref)
        keep = shape[3] - k
        import torch

        from ...processing.mask import automask

        cpu = torch.device("cpu")
        mean = torch.from_numpy(np.ascontiguousarray(raw[..., :keep].mean(axis=3)))
        mask = automask(mean, device=cpu).numpy().astype(bool)
        intr: dict[str, float | None] = {"tsnr_raw": median_tsnr(raw, mask, keep),
                                         "tsnr_ref": median_tsnr(r, mask, keep)}  # fmt: skip
        refm: dict[str, float | None] = {}
        g_ref = load(gf_ref).squeeze() if gf_ref.exists() else None
        for side, (p, gp) in outs.items():
            f = load(p)
            sfx = "" if side == "ffs" else f"_{side.removeprefix('ffs_')}"
            refm[f"ts_median_r{sfx}"] = ts_corr_median(
                r, f, mask & (r[..., :keep].std(3) > 0), keep
            )
            intr[f"tsnr_{side}"] = median_tsnr(f, mask, keep)
            if g_ref is not None and gp.exists():
                g = load(gp).squeeze()
                m = (g_ref > 0) & mask
                refm[f"gfactor_r{sfx}"] = (
                    float(np.corrcoef(g_ref[m], g[m])[0, 1]) if m.sum() > 10 else None
                )
        refm["noise_volumes"] = float(k)
        res.metrics["reference"] = refm
        res.metrics["intrinsic"] = intr

        res.artifacts += [(out_ref, "regenerable"), (log, "keep")]
        if gf_ref.exists():
            res.artifacts.append((gf_ref, "keep"))
        for p, gp in outs.values():
            res.artifacts += [(p, "regenerable"), (gp, "keep")]
        res.provenance["ref"] = {"tool": "NIFTI_NORDIC (MATLAB)", "toolbox": toolbox,
                                 "ARGA": arga, "threads": threads, **prov}  # fmt: skip
        res.provenance["ffs"] = {"tool": "ffs_nordic", **ffs_version(), "device": device,
                                 "variants": {s: shlex.join(a) for s, a in FFS_VARIANTS.items()}}  # fmt: skip
        return res


class NordicMagCheck(NordicCheck):
    name = "nordic_mag"
    description = "NORDIC without phase: ffs_nordic -magnitude-only vs MATLAB NIFTI_NORDIC"
    needs = [["epi_2d"], ["epi_3d"]]
    magnitude_only = True
    report = replace(
        NordicCheck.report,
        summary="NORDIC on magnitude alone: ffs_nordic -magnitude-only (parity, default) "
        "against MATLAB NIFTI_NORDIC with magnitude_only.",
        # named apart from the magnitude + phase runs, which share the figures
        tools={**NordicCheck.report.tools, "ffs": "ffs_nordic (no phase, parity)",
               "ffs_default": "ffs_nordic (no phase)"},
        timing={**NordicCheck.report.timing, "ffs": "ffs_nordic (no phase, parity)",
                "ffs_default": "ffs_nordic (no phase)"},
    )  # fmt: skip
