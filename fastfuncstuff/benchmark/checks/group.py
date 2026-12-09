"""group: ffs_group against AFNI 3dttest++ (two-sample+cov, Welch, paired, and -clustsim)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ...stats.clustsim import (
    ClustSimTable,
    parse_clustsim_1d,
    parse_clustsim_niml,
    read_clustsim_tables_from,
)
from ..report_spec import Metric, ReportSpec
from ..validation import compare_bucket_volumes
from .allineate import _is_inversion
from .base import (
    Check,
    NotApplicableError,
    UnitResult,
    _stable_rank,
    afni_version,
    cpu_threads,
    ffs_threads,
    ffs_version,
    timed,
    timed_cached,
)
from .clustsim import SIDED, SIDED_MAP, compare_clustsim_tables
from .warp_mni import template_path

GROUP_SIZE = 16
CLUSTSIM_NITER = 10000


def _read_ttest_clustsim(dset_path: Path, sim_prefix: Path) -> dict[tuple[int, str], ClustSimTable]:
    """Read ClustSim tables from a dataset header or 3dttest++'s fallback .niml sidecars."""
    if dset_path.exists():
        found = read_clustsim_tables_from(dset_path)
        if found:
            return found
    found = {}
    for nn in (1, 2, 3):
        for tag in SIDED:
            for cand in sorted(sim_prefix.parent.glob(f"{sim_prefix.name}*.NN{nn}_{tag}.niml")):
                tab = parse_clustsim_niml(cand.read_text())
                if tab is not None:
                    found[(nn, SIDED_MAP[tag])] = tab
                    break
            if (nn, SIDED_MAP[tag]) in found:
                continue
            for cand in sorted(sim_prefix.parent.glob(f"{sim_prefix.name}*.NN{nn}_{tag}.1D")):
                tab = parse_clustsim_1d(cand.read_text(), nn, SIDED_MAP[tag])
                if tab is not None:
                    found[(nn, SIDED_MAP[tag])] = tab
                    break
    return found


def _bucket_diffs(ref_path: Path, ffs_path: Path, mask: Path) -> dict[str, float | None]:
    """Return max |diff| and Pearson r on mean/effect (brick 0) and test stat (brick 1)."""
    import nibabel as nib

    cmp = compare_bucket_volumes(ref_path, ffs_path, mask_path=mask)
    per = cmp.get("per_brick") or []
    m_arr = np.asarray(nib.Nifti1Image.from_filename(str(mask)).dataobj) > 0
    ra = np.squeeze(
        np.asarray(nib.Nifti1Image.from_filename(str(ref_path)).dataobj, dtype=np.float64)
    )
    fa = np.squeeze(
        np.asarray(nib.Nifti1Image.from_filename(str(ffs_path)).dataobj, dtype=np.float64)
    )
    b0_max = float(np.max(np.abs(fa[..., 0][m_arr] - ra[..., 0][m_arr]))) if ra.ndim == 4 else None
    b1_max = (
        float(np.max(np.abs(fa[..., 1][m_arr] - ra[..., 1][m_arr])))
        if ra.ndim == 4 and ra.shape[3] > 1 and fa.shape[3] > 1
        else None
    )
    return {
        "b0_max_diff": b0_max,
        "b1_max_diff": b1_max,
        "b1_r": float(per[1]["r"]) if len(per) > 1 else None,
    }


class GroupCheck(Check):
    name = "group"
    description = "Group stats & permutation ClustSim: ffs_group vs 3dttest++ on 2 mm MNI maps"
    needs = [["@ds:labels_cohort_head"], ["@ds:labels_cohort"], ["@ds:anat_t1"]]
    sampling = "breadth"
    reference = "AFNI 3dttest++"
    ffs_only_ok = True
    timeout_s = 3600.0
    report = ReportSpec(
        summary="Group t-tests (two-sample + covariate, Welch, paired) and 10,000-permutation "
        "-clustsim on 16 MNI-aligned subject maps: ffs_group against AFNI 3dttest++.",
        tools={"ref": "3dttest++", "ffs": "ffs_group"},
        timing={
            "ref": "3dttest++ (2samp+cov)",
            "ffs": "ffs_group (2samp+cov)",
            "ref_clustsim": "3dttest++ -Clustsim",
            "ffs_clustsim": "ffs_group -clustsim",
        },
        references=("ref", "ref_clustsim"),
        metrics=(
            Metric("reference.twosamp_t_max_diff", "Two-sample+cov Tstat, max |Δ| vs 3dttest++",
                   better="lower", line=1e-4, line_label="1e-4", headline=True),
            Metric("reference.welch_z_max_diff", "Two-sample Welch Zscr, max |Δ| vs 3dttest++",
                   better="lower", line=1e-4, line_label="1e-4"),
            Metric("reference.paired_t_max_diff", "Paired Tstat, max |Δ| vs 3dttest++",
                   better="lower", line=1e-4, line_label="1e-4"),
            Metric("reference.clustsim_nn1_bisided_rel_diff_med",
                   "Permutation ClustSim NN1 bi-sided median rel diff",
                   better="lower", line=0.05, line_label="5%"),
            Metric("reference.clustsim_p001_a05_nn1_bisided_abs_diff",
                   "Permutation ClustSim |Δ vox| at p=0.001, alpha=0.05",
                   better="lower"),
        ),
        speedup=(("ffs", "ref"), ("ffs_clustsim", "ref_clustsim")),
        difficulty=("reference.n_mask_voxels", "2 mm MNI voxels"),
        code=("fastfuncstuff.cli.group", "fastfuncstuff.stats.clustsim", "fastfuncstuff.benchmark.checks.group"),
    )  # fmt: skip

    def plan(self, manifest, index, n):
        ds = manifest["dataset_id"]
        cohort = manifest.get("cohort") or []
        if cohort:
            ordered = sorted(cohort, key=lambda s: _stable_rank(ds, s["id"]))
            chunks = [ordered[i : i + GROUP_SIZE] for i in range(0, len(ordered), GROUP_SIZE)]
            units = []
            for gi, ch in enumerate(c for c in chunks if len(c) == GROUP_SIZE):
                units.append(
                    (
                        {"acq": manifest.get("cohort_acq", "T1w-head"), "group": f"g{gi:02d}"},
                        [s["image"] for s in ch],
                    )
                )
            return units[:n]

        if index is None:
            return []
        by_sub: dict[str, list[Any]] = {}
        for nm in index.names:
            if nm.datatype == "anat" and nm.suffix == "T1w" and nm.ext in (".nii", ".nii.gz"):
                sub = nm.ent.get("sub")
                if sub:
                    by_sub.setdefault(sub, []).append(nm)
        picks: list[tuple[str, str]] = []
        for sub, files in by_sub.items():
            files.sort(key=lambda f: (_is_inversion(f), len(f.entities), f.rel))
            picks.append((sub, files[0].rel))
        picks.sort(key=lambda item: _stable_rank(ds, item[0]))
        chunks = [picks[i : i + GROUP_SIZE] for i in range(0, len(picks), GROUP_SIZE)]
        units = []
        for gi, ch in enumerate(c for c in chunks if len(c) == GROUP_SIZE):
            units.append(({"acq": "anat-T1w", "group": f"g{gi:02d}"}, [rel for _, rel in ch]))
        return units[:n]

    def run(
        self, key: dict[str, Any], inputs: dict[str, Path], work: Path, device: str
    ) -> UnitResult:
        import nibabel as nib

        subj_inputs = list(inputs.values())[:GROUP_SIZE]
        if len(subj_inputs) < GROUP_SIZE:
            raise NotApplicableError(f"need {GROUP_SIZE} subjects, got {len(subj_inputs)}")

        work.mkdir(parents=True, exist_ok=True)
        log = work / "commands.log"
        prep = work / "prep"
        prep.mkdir(exist_ok=True)
        res = UnitResult()

        tpl = template_path()
        t_raw, m_raw = prep / "tmpl_raw.nii.gz", prep / "mask_raw.nii.gz"
        t_2mm, m_2mm = prep / "tmpl_2mm.nii.gz", prep / "mask_2mm.nii.gz"
        timed(["3dbucket", "-overwrite", "-prefix", str(t_raw), f"{tpl}[0]"], work, log)
        timed(["3dbucket", "-overwrite", "-prefix", str(m_raw), f"{tpl}[3]"], work, log)
        timed(["3dresample", "-overwrite", "-dxyz", "2", "2", "2", "-rmode", "Cu",
               "-input", str(t_raw), "-prefix", str(t_2mm)], work, log)  # fmt: skip
        timed(["3dresample", "-overwrite", "-dxyz", "2", "2", "2", "-rmode", "NN",
               "-input", str(m_raw), "-prefix", str(m_2mm)], work, log)  # fmt: skip

        m_arr = np.asarray(nib.Nifti1Image.from_filename(str(m_2mm)).dataobj) > 0
        subjs: list[tuple[str, Path]] = []
        cov_lines = ["subj age"]
        for i, src in enumerate(subj_inputs):
            lbl = f"s{i:02d}"
            raw_al = prep / f"{lbl}_al.nii.gz"
            norm_al = prep / f"{lbl}_norm.nii.gz"
            sm_al = prep / f"{lbl}.nii.gz"
            if not sm_al.exists():
                timed(
                    ["ffs_allineate", "-base", str(t_2mm), "-source", str(src),
                     "-cost", "lpa", "-source_automask", "-final", "wsinc5",
                     "-prefix", str(raw_al), "-device", device],
                    work, log, timeout_s=600,
                )  # fmt: skip
                im_obj = nib.Nifti1Image.from_filename(str(raw_al))
                arr = np.asarray(im_obj.dataobj, dtype=np.float32)
                in_vals = arr[m_arr]
                med = float(np.median(in_vals[in_vals > 0])) if (in_vals > 0).any() else 1.0
                norm = np.where(m_arr, arr / max(med, 1e-6) * 100.0, 0.0).astype(np.float32)
                nib.save(nib.Nifti1Image(norm, im_obj.affine), norm_al)
                timed(
                    ["3dBlurInMask", "-overwrite", "-FWHM", "4", "-mask", str(m_2mm),
                     "-input", str(norm_al), "-prefix", str(sm_al)],
                    work, log,
                )  # fmt: skip
            subjs.append((lbl, sm_al))
            cov_lines.append(f"{lbl} {22.0 + (i * 3.7) % 19.0:.2f}")
            res.artifacts += [
                (raw_al, "regenerable"),
                (norm_al, "regenerable"),
                (sm_al, "regenerable"),
            ]

        cov_path = prep / "covs.txt"
        cov_path.write_text("\n".join(cov_lines) + "\n")
        res.artifacts += [
            (t_raw, "regenerable"),
            (m_raw, "regenerable"),
            (t_2mm, "regenerable"),
            (m_2mm, "keep"),
            (cov_path, "keep"),
            (log, "keep"),
        ]

        set_a = [item for lbl, p in subjs[:8] for item in (lbl, str(p))]
        set_b = [item for lbl, p in subjs[8:] for item in (lbl, str(p))]
        set_all = [item for lbl, p in subjs for item in (lbl, str(p))]

        ref_dir, ffs_dir = work / "ref", work / "ffs"
        ref_dir.mkdir(exist_ok=True)
        ffs_dir.mkdir(exist_ok=True)
        threads = cpu_threads()
        dev = device.split(",")[0]

        def _run_both(
            name: str,
            args_body: list[str],
            *,
            timed_cs: bool = False,
            extra_ffs: list[str] = (),
        ) -> tuple[Path | None, Path]:
            f_out = ffs_dir / f"{name}.nii.gz"
            f_cmd = [
                "ffs_group",
                "-overwrite",
                *args_body,
                *extra_ffs,
                "-prefix",
                f_out.name,
                "-device",
                device,
            ]
            r_out = ref_dir / f"{name}.nii.gz"
            if self.with_reference:
                r_extra = ["-Clustsim", "-prefix_clustsim", "cs_sim"] if timed_cs else []
                # 3dttest++ -Clustsim rejects an absolute -prefix; cwd=ref_dir keeps both relative.
                r_cmd = ["3dttest++", "-overwrite", *args_body, *r_extra, "-prefix", r_out.name]
                if timed_cs:
                    dt_r = timed_cached(
                        r_cmd,
                        ref_dir / f"{name}.timing.json",
                        [r_out],
                        ref_dir,
                        log,
                        timeout_s=self.timeout_s,
                        env={"OMP_NUM_THREADS": str(threads)},
                    )
                    res.timings.append(("ref_clustsim", "cpu", dt_r, threads))
                elif name == "two":
                    dt_r = timed(r_cmd, ref_dir, log, timeout_s=self.timeout_s)
                    res.timings.append(("ref", "cpu", dt_r, threads))
                else:
                    timed(r_cmd, ref_dir, log, timeout_s=self.timeout_s)
                res.artifacts.append((r_out, "regenerable"))
            else:
                r_out = None

            dt_f = timed(f_cmd, ffs_dir, log, timeout_s=self.timeout_s)
            if timed_cs:
                res.timings.append(("ffs_clustsim", dev, dt_f, ffs_threads(device)))
            elif name == "two":
                res.timings.append(("ffs", dev, dt_f, ffs_threads(device)))
            res.artifacts.append((f_out, "regenerable"))
            return r_out, f_out

        r_two, f_two = _run_both(
            "two",
            [
                "-mask",
                str(m_2mm),
                "-covariates",
                str(cov_path),
                "-center",
                "DIFF",
                "-setA",
                "G1",
                *set_a,
                "-setB",
                "G2",
                *set_b,
            ],
        )
        r_welch, f_welch = _run_both(
            "welch",
            ["-mask", str(m_2mm), "-unpooled", "-setA", "G1", *set_a, "-setB", "G2", *set_b],
        )
        r_pair, f_pair = _run_both(
            "paired", ["-mask", str(m_2mm), "-paired", "-setA", "G1", *set_a, "-setB", "G2", *set_b]
        )
        r_cs, f_cs = _run_both(
            "cs",
            ["-mask", str(m_2mm), "-setA", "G1", *set_all],
            timed_cs=True,
            extra_ffs=["-clustsim", "-niter", str(CLUSTSIM_NITER)],
        )

        metrics: dict[str, float | None] = {
            "n_mask_voxels": float(m_arr.sum()),
            "n_subjects": float(GROUP_SIZE),
        }
        if self.with_reference and r_two and r_welch and r_pair and r_cs:
            d_two = _bucket_diffs(r_two, f_two, m_2mm)
            d_welch = _bucket_diffs(r_welch, f_welch, m_2mm)
            d_pair = _bucket_diffs(r_pair, f_pair, m_2mm)
            metrics.update(
                {
                    "twosamp_beta_max_diff": d_two["b0_max_diff"],
                    "twosamp_t_max_diff": d_two["b1_max_diff"],
                    "twosamp_t_r": d_two["b1_r"],
                    "welch_z_max_diff": d_welch["b1_max_diff"],
                    "paired_t_max_diff": d_pair["b1_max_diff"],
                }
            )
            r_tabs = _read_ttest_clustsim(r_cs, ref_dir / "cs_sim")
            f_tabs = read_clustsim_tables_from(f_cs)
            cs_cmp = compare_clustsim_tables(r_tabs, f_tabs)
            metrics.update({f"clustsim_{k}": v for k, v in cs_cmp.items()})
            res.artifacts.append((ref_dir / "cs.timing.json", "keep"))
            res.artifacts += [(p, "keep") for p in sorted(ref_dir.glob("cs_sim*.NN*.1D"))]
            res.provenance["ref"] = {"tool": "3dttest++", "version": afni_version("3dttest++")}

        res.metrics["reference"] = metrics
        res.provenance["ffs"] = {"tool": "ffs_group", **ffs_version(), "device": device,
                                 "clustsim_niter": CLUSTSIM_NITER}  # fmt: skip
        return res
