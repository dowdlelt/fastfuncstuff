"""micare: ffs_micare against tedana on raw multi-echo runs.

Both get the same motion-corrected echoes and mask, and run on tedana's defaults (loglin T2*,
MA-PCA order by AIC, FastICA with seed 42, the tedana_orig tree). Frozen input, untimed:
1. trailing noise volumes and the unsteady start dropped;
2. ffs_moco on the first echo, its motion applied to every echo;
3. 3dAutomask of the corrected first echo.

tedana with a fixed seed repeats itself exactly, but another seed relabels components (3 to 18
of 15 to 85 on four runs, 2026-12-23), so labels are only compared at one seed, two ways:
- given tedana's own components (``-mix``): kappa, rho and the decision tree alone. No chance
  is left in it, so any difference is ours;
- each tool on its own ICA: the whole pipeline, components paired by their time courses.

T2* comes first: it sets the echo weights, so it must match before anything later can.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..refstore import timed_ref
from ..report_spec import Metric, ReportSpec
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    cpu_threads,
    ffs_threads,
    ffs_version,
    first_steady_volume,
    timed,
    volume_means,
)

MIN_ECHOES = 3
MIN_VOLUMES = 60  # fewer leave ICA too little to find
OUTPUTS = (
    "T2starmap.nii.gz",
    "desc-optcom_bold.nii.gz",
    "desc-denoised_bold.nii.gz",
    "desc-ICA_mixing.tsv",
    "desc-tedana_metrics.tsv",
)


def _row_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation over time of each voxel (rows), those that vary in both."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    d = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    ok = d > 0
    return (a * b).sum(1)[ok] / d[ok]


def load_side(folder: Path, mask: np.ndarray) -> dict[str, Any]:
    import nibabel as nib
    import pandas as pd

    def vol(name: str) -> np.ndarray:
        img = nib.Nifti1Image.from_filename(str(folder / name))
        return np.asarray(img.dataobj, dtype=np.float32).squeeze()[mask]

    table = pd.read_table(folder / "desc-tedana_metrics.tsv")
    return {
        "t2s": vol("T2starmap.nii.gz"),
        "optcom": vol("desc-optcom_bold.nii.gz"),
        "denoised": vol("desc-denoised_bold.nii.gz"),
        "mixing": pd.read_table(folder / "desc-ICA_mixing.tsv")[table["Component"]].to_numpy(),
        "label": table["classification"].to_numpy().astype(str),
        "varex": table["variance explained"].to_numpy(dtype=float),
    }


def echo_weights(t2s: np.ndarray, tes: list[float]) -> np.ndarray:
    """(voxels, echoes) share of each echo in the combination: TE exp(-TE / T2*)."""
    te = np.asarray(tes)
    w = te * np.exp(-te / t2s[:, None].astype(float))
    return w / w.sum(1, keepdims=True)


def t2star_agreement(ref: dict, ffs: dict, tes: list[float]) -> dict[str, float]:
    """T2* and the echo weights it sets. The weights are the test: where the signal does not
    decay T2* is any large number (617 s against 610 s in one voxel of ds002278)."""
    a, b = ref["t2s"], ffs["t2s"]
    both = (a > 0) & (b > 0)
    d = np.abs(b[both] - a[both]) / a[both]
    dw = np.abs(echo_weights(a[both], tes) - echo_weights(b[both], tes))
    return {
        "echo_weight_max_diff": float(dw.max()),
        "t2star_max_rel_diff": float(d.max()),
        "t2star_p99_rel_diff": float(np.percentile(d, 99)),
        "t2star_same_voxels": float(((a > 0) == (b > 0)).mean()),
        "optcom_r_min": float(_row_r(ref["optcom"], ffs["optcom"]).min()),
    }


def component_agreement(ref: dict, ffs: dict) -> dict[str, float]:
    """Components paired one to one by |r| of their time courses. One left without a partner
    counts as labelled differently."""
    from scipy.optimize import linear_sum_assignment

    n, k = ref["mixing"].shape[1], ffs["mixing"].shape[1]
    r = np.abs(np.corrcoef(ref["mixing"].T, ffs["mixing"].T)[:n, n:])
    i, j = linear_sum_assignment(-r)
    same = np.zeros(n, dtype=bool)
    same[i] = ref["label"][i] == ffs["label"][j]
    out = {
        "n_comp_ref": float(n),
        "n_comp_diff": float(k - n),
        "labels_changed": float((~same).sum() + max(k - n, 0)),
        "labels_changed_varex": float(ref["varex"][~same].sum()),
        "matched_r_min": float(r[i, j].min()),
    }
    den = _row_r(ref["denoised"], ffs["denoised"])
    out["denoised_r_median"] = float(np.median(den))
    out["denoised_r_p01"] = float(np.percentile(den, 1))
    return out


class MicareCheck(Check):
    name = "micare"
    description = "Multi-echo ICA denoising: ffs_micare vs tedana on motion-corrected echoes"
    needs = [["multi_echo"]]
    sampling = "breadth"
    reference = "tedana"
    timeout_s = 4 * 3600.0
    report = ReportSpec(
        summary="Multi-echo ICA denoising of a motion-corrected run on tedana's defaults: "
        "ffs_micare against tedana, same echoes, mask and seed.",
        tools={"ffs": "ffs_micare"},
        timing={"ref": "tedana", "ffs": "ffs_micare"},
        timing_marks=(("ref", "n-threads"),),  # one thread before 12-24; six are 13% faster
        references=("ref",),
        metrics=(
            Metric("reference.echo_weight_max_diff", "Echo weight from T2*, largest difference",
                   line=1e-4, log=True, headline=True,
                   note="Each echo's share of the combined series, 0 to 1, over every voxel."),
            Metric("reference.t2star_p99_rel_diff", "T2*, 99th percentile relative difference",
                   log=True),
            Metric("mixing.labels_changed", "Components labelled differently, same components",
                   line=0.0, headline=True,
                   note="ffs_micare is given tedana's own components, so only the metrics and "
                   "the decision tree are compared."),
            Metric("reference.labels_changed", "Components labelled differently, own ICA",
                   note="Paired by time course. tedana itself relabels 3 to 18 when its seed "
                   "changes (four runs, 2026-12-23)."),
            Metric("reference.denoised_r_median", "Denoised series, r with tedana's (median voxel)",
                   better="higher"),
        ),
        speedup=(("ffs", "ref"),),
        difficulty=("reference.n_comp_ref", "components"),
        code=("fastfuncstuff.cli.micare", "fastfuncstuff.benchmark.checks.micare"),
        info=(("reference.echo_weight_max_diff", "", ""),),
    )  # fmt: skip

    def unit_inputs(self, files, index):
        mags = [f for f in files if f.ent.get("part") != "phase" and f.suffix != "phase"]
        out: list[str] = []
        for f in sorted(mags, key=lambda f: int(f.ent.get("echo", "1"))):
            out += [
                r for r in (f.rel, *(m.rel for m in index.matching(f, ".json"))) if r not in out
            ]
        return out

    def _echo_time(self, rel: str, inputs: dict[str, Path]) -> float:
        """This echo's own EchoTime, in seconds (its sidecars, shallowest first)."""
        from .. import census

        me = census.parse_name(rel)
        meta: dict[str, Any] = {}
        for r, p in inputs.items():
            j = census.parse_name(r) if r.endswith(".json") else None
            if j is not None and me is not None and census._applies(j, me):
                meta.update(json.loads(p.read_text()))
        meta.update(self.curation.get("sidecar") or {})
        meta.update(self.file_overrides(rel))
        te = meta.get("EchoTime")
        if not isinstance(te, (int, float)) or te <= 0:
            raise NotApplicableError(f"no EchoTime for {rel}")
        return float(te) if te < 1 else float(te) / 1000.0

    def run(self, key, inputs, work, device):
        import nibabel as nib

        from ...external import require

        images = [r for r in inputs if r.endswith((".nii", ".nii.gz"))]
        tes = [self._echo_time(r, inputs) for r in images]
        if len(images) < MIN_ECHOES:
            raise NotApplicableError(f"{len(images)} echoes (< {MIN_ECHOES})")
        if any(b <= a for a, b in zip(tes, tes[1:], strict=False)):
            raise NotApplicableError(f"echo times do not rise: {tes}")
        work.mkdir(parents=True, exist_ok=True)
        log, res = work / "commands.log", UnitResult()

        # -- frozen input (untimed, shared) ------------------------------------------------
        first, rest = self.trim_noise(
            inputs[images[0]], work, log, res, also=tuple(inputs[r] for r in images[1:])
        )
        means = volume_means(first)
        start = first_steady_volume(means)
        n_vols = len(means) - start
        if n_vols < MIN_VOLUMES:
            raise NotApplicableError(f"only {n_vols} steady volumes (< {MIN_VOLUMES})")
        raw = [first, *rest]
        if start:
            for i, src in enumerate(raw):
                raw[i] = work / f"steady{i + 1}.nii"
                timed(["3dTcat", "-overwrite", "-prefix", str(raw[i]), f"{src}[{start}..$]"],
                      work, log)  # fmt: skip
                res.artifacts.append((raw[i], "regenerable"))
        timed(["ffs_moco", "-input", *map(str, raw), "-reg_echo", "1", "-prefix",
               str(work / "moco.nii"), "-device", device], work, log,
              timeout_s=self.timeout_s)  # fmt: skip
        echoes = [work / f"moco.echo-{i + 1}.nii" for i in range(len(raw))]
        mask_p = work / "mask.nii.gz"
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask_p), str(echoes[0])], work, log)
        mask = np.asarray(nib.Nifti1Image.from_filename(str(mask_p)).dataobj).squeeze() > 0
        te_words = [f"{t:.6g}" for t in tes]

        # -- tedana ------------------------------------------------------------------------
        ref_dir, ffs_dir, mix_dir = (work / d for d in ("tedana", "ffs", "ffs_mix"))
        for d in (ref_dir, ffs_dir, mix_dir):
            d.mkdir(exist_ok=True)
        exe = require("tedana")
        store = res.provenance.setdefault("ref_store", {})
        t_ref = timed_ref(
            [exe, "-d", *map(str, echoes), "-e", *te_words, "--mask", str(mask_p),
             "--no-reports", "--overwrite", "--n-threads", str(cpu_threads()),
             "--out-dir", str(ref_dir)],
            [ref_dir / n for n in OUTPUTS], work, log, version=_tedana_version(exe),
            threads=cpu_threads(), provenance=store, timeout_s=self.timeout_s,
        )  # fmt: skip
        if t_ref is not None:
            res.timings.append(("ref", "cpu", t_ref, cpu_threads()))

        # -- ffs_micare, on its own ICA and on tedana's components -------------------------
        ffs = ["ffs_micare", "-input", *map(str, echoes), "-tes", *te_words, "-mask", str(mask_p),
               "-device", device]  # fmt: skip
        t_ffs = timed([*ffs, "-out_dir", str(ffs_dir)], work, log, timeout_s=self.timeout_s)
        res.timings.append(("ffs", device.split(",")[0], t_ffs, ffs_threads(device)))
        timed([*ffs, "-mix", str(ref_dir / "desc-ICA_mixing.tsv"), "-out_dir", str(mix_dir)],
              work, log, timeout_s=self.timeout_s)  # fmt: skip

        ref = load_side(ref_dir, mask)
        own, given = load_side(ffs_dir, mask), load_side(mix_dir, mask)
        res.metrics["reference"] = {
            **t2star_agreement(ref, own, tes), **component_agreement(ref, own),
            "n_echoes": float(len(tes)), "nt": float(n_vols), "mask_voxels": float(mask.sum()),
        }  # fmt: skip
        res.metrics["mixing"] = component_agreement(ref, given)

        for d in (ref_dir, ffs_dir):
            res.artifacts += [(d / n, "keep") for n in OUTPUTS if n.endswith(".tsv")]
            res.artifacts.append((d / "T2starmap.nii.gz", "keep"))
        res.artifacts += [(mix_dir / "desc-tedana_metrics.tsv", "keep"), (mask_p, "keep"),
                          (log, "keep")]  # fmt: skip
        res.artifacts += [(p, "regenerable") for p in echoes]
        res.artifacts += [(d / n, "regenerable") for d in (ref_dir, ffs_dir, mix_dir)
                          for n in OUTPUTS if n.endswith("_bold.nii.gz")]  # fmt: skip
        res.provenance["prep"] = {
            "first_volume": start, "moco": "ffs_moco -reg_echo 1", "tes_s": tes,
            "mask": "3dAutomask of the corrected first echo",
        }  # fmt: skip
        res.provenance["ref"] = {"tool": "tedana", "version": _tedana_version(exe),
                                 "args": ["--no-reports", "defaults"]}  # fmt: skip
        res.provenance["ffs"] = {"tool": "ffs_micare", **ffs_version(), "device": device}
        return res


def _tedana_version(exe: str) -> str:
    import subprocess

    out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120)
    return (out.stdout or out.stderr).strip().splitlines()[-1]
