#!/usr/bin/env python3
"""
ffs_group — group-level tests on one map per subject (3dttest++).

One-sample, two-sample (pooled or ``-unpooled`` Welch), and ``-paired`` tests,
with numeric covariates centred the 3dttest++ way.  The output bucket has
3dttest++'s sub-brick order, labels and degrees of freedom, so it drops into
an AFNI workflow unchanged::

    ffs_group -setA vis s01 s01.nii.gz'[vis#0_Coef]' s02 s02.nii.gz'[vis#0_Coef]' ... \\
              -mask group_mask.nii.gz -prefix vis_ttest

    ffs_group -setA ctl/*.nii.gz -setB pat/*.nii.gz -labelA ctl -labelB pat \\
              -covariates covs.txt -center SAME -prefix ctl_vs_pat

Surface data (.gii) work the same way: clusters follow mesh edges and are
measured in mm^2 -- for data on a template mesh (onavg, fsaverage) connected on
the template's midthickness and measured in the subjects' mean area per vertex, on
the subject's own mesh for native-mesh data, or on -surf_geom.  -etac_blur is a
heat-kernel FWHM along the surface (the subjects' mm on a template), and ClustSim
tables go into each GIfTI's metadata where pyrsos reads them.

Sets come in 3dttest++'s two forms: the long form (``-setA LABEL subj dset
subj dset ...``) names every subject, which ``-covariates`` matches on; the
short form (``-setA dset dset ...``) labels each subject by its file name,
truncated to 12 characters as 3dttest++ does.  Sub-brick selectors may be
indices (``[3]``) or labels (``[vis#0_Coef]``).

The design behind the tool (model x inference, ETAC, MEMA) is in the wiki
note [[Group-level inference]].
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg

if TYPE_CHECKING:
    import numpy as np

_NIFTI_SUFFIXES = (".nii.gz", ".nii.zst", ".nii", ".HEAD", ".BRIK", ".BRIK.gz", ".mgz")


def build_parser() -> FfsArgumentParser:
    p = FfsArgumentParser(prog="ffs_group", description=__doc__, formatter_class=FfsHelpFormatter)

    inp = p.add_argument_group("Inputs")
    inp.add_argument(
        "-setA",
        nargs="+",
        required=True,
        metavar="ITEM",
        help="First set: 'LABEL subj dset subj dset ...' (long form) or 'dset dset ...'.",
    )
    inp.add_argument(
        "-setB",
        nargs="+",
        metavar="ITEM",
        help="Second set, same forms.  Gives a two-sample (or -paired) test of A-B.",
    )
    inp.add_argument("-labelA", help="Set A's label for the short form (default SetA).")
    inp.add_argument("-labelB", help="Set B's label for the short form (default SetB).")
    inp.add_argument(
        "-brick",
        metavar="SEL",
        help="Sub-brick to read from every dataset that has no [..] of its own: an "
        "index or a label, e.g. -brick 'vis#0_Coef'.  Saves quoting a selector on "
        "every file of a glob.  Both sets use it unless -brickA / -brickB say otherwise.",
    )
    inp.add_argument(
        "-brickA",
        metavar="SEL",
        help="As -brick, for set A only (overrides -brick there).  For a paired test "
        "of two conditions in the same buckets: -setA sub*.nii.gz -setB "
        "sub*.nii.gz -brickA 'face#0_Coef' -brickB 'house#0_Coef' -paired.",
    )
    inp.add_argument(
        "-brickB",
        metavar="SEL",
        help="As -brick, for set B only (overrides -brick there).",
    )
    inp.add_argument(
        "-mask",
        help="Analysis mask.  Default: every voxel (or vertex) with data in every "
        "input, i.e. nonzero and finite in all of them.  A 0 is where a subject has "
        "no data (outside its brain mask or slab), and testing it as a value would "
        "pull the group mean toward zero.  Note that 3dttest++ uses the union.",
    )
    inp.add_argument(
        "-hemi_pair",
        choices=("auto", "off"),
        default="auto",
        help="Surface input (.gii) naming one hemisphere (...lh.func.gii): auto finds "
        "each file's partner beside it and tests both hemispheres as one cortex -- one "
        "permutation null whose maximum is taken over both, so -clustsim and -etac are "
        "whole-cortex family-wise -- and writes every output as PREFIX.lh / PREFIX.rh.  "
        "Falls back to the one hemisphere given when any partner is missing.  off: test "
        "exactly what was given (e.g. -setA lh -setB rh -paired for laterality).",
    )
    inp.add_argument(
        "-surf_geom",
        metavar="MESH",
        help="Surface input (.gii): the mesh cluster areas and blur distances are "
        "measured on, ideally a midthickness (?h.midthickness.surf.gii).  Default: "
        "for data on a template mesh (fsaverage, onavg-ico64; named in the files' "
        "metadata) adjacency and blur on the template's own midthickness, areas the "
        "mean over the subjects' own cortex on its vertices (PREFIX.<hemi>."
        "vertex_area.shape.gii -- an averaged template is shrunken, ~60%% of real "
        "cortex); for native-mesh data the mesh its 'geometry' metadata names.  "
        "Clusters are "
        "then connected over mesh edges and measured in mm^2, and -etac_blur is a "
        "heat-kernel FWHM along the surface (in mm of the subjects' cortex on a "
        "template mesh).",
    )

    test = p.add_argument_group("Test")
    pair = test.add_mutually_exclusive_group()
    pair.add_argument(
        "-paired",
        action="store_true",
        help="Paired test: subject k of A with subject k of B (a one-sample test of A-B).",
    )
    pair.add_argument(
        "-unpooled",
        action="store_true",
        help="Separate variances for A and B (Welch, Satterthwaite dof).  Every "
        "t brick is written as z, as in 3dttest++.",
    )
    test.add_argument(
        "-covariates",
        metavar="FILE",
        help="Table: header line, then 'label value value ...' per subject.  Rows "
        "are matched to the set labels; extra rows are ignored, a missing one is an "
        "error.  Numeric columns only.  With two sets each set gets its own slopes, "
        "and the A-B block reports their differences.",
    )
    test.add_argument(
        "-center",
        choices=("DIFF", "SAME", "NONE"),
        type=str.upper,
        help="Covariate centering: DIFF removes each set's own mean, SAME the "
        "mean over both sets, NONE nothing (the mean bricks are then the value "
        "at covariate = 0).  Default DIFF for -model ols (3dttest++), SAME for "
        "-model mema (3dMEMA).",
    )
    test.add_argument("-toz", action="store_true", help="Write t statistics as z.")

    model = p.add_argument_group("Model")
    model.add_argument(
        "-model",
        choices=("ols", "mema"),
        default="ols",
        help="ols: the 3dttest++ t-test on one map per subject.  mema: the 3dMEMA "
        "mixed-effects model, which weights each subject by its own precision "
        "(beta and t per subject) plus a between-subject variance tau^2 per voxel.  "
        "MEMA's two-set model has one tau^2 and shared covariate slopes; its "
        "difference is reported as A-B (3dMEMA itself writes B-A).",
    )
    model.add_argument(
        "-mema_reml",
        choices=("always", "shortcut", "never"),
        default="always",
        help="Where MEMA estimates tau^2 by REML.  3dMEMA uses REML only where a "
        "moments-estimate |z| > 1.3 and keeps the moments estimate elsewhere, which "
        "puts a seam in the map at 1.3; 'always' removes it (cost: a few REML "
        "iterations per voxel).  'shortcut' reproduces 3dMEMA to float precision.",
    )
    model.add_argument(
        "-no_HKtest",
        action="store_true",
        help="MEMA: skip the Hartung-Knapp variance adjustment (3dMEMA's default is on).",
    )

    inf = p.add_argument_group("Cluster inference (permutation; -model ols)")
    inf.add_argument(
        "-clustsim",
        action="store_true",
        help="Attach 3dClustSim-format cluster-size tables built from a "
        "permutation null (3dttest++ -Clustsim); pyrsos and AFNI then report "
        "each cluster's corrected alpha as you move the threshold.  A dataset holds "
        "one table set, so the output bucket's tables are for its main test (A-B, "
        "or the one-sample mean); every other t brick is also written to its own "
        "PREFIX.<label> file (e.g. PREFIX.G1_mean, PREFIX.G1-G2_age) carrying "
        "tables from that test's own null.  The .1D/.niml side files go in "
        "PREFIX.clustsim/.  Works for every model: with -model mema each "
        "permutation refits tau^2 (minutes rather than seconds at full brain size).",
    )
    inf.add_argument(
        "-etac",
        action="store_true",
        help="Global ETAC (3dttest++ -ETAC): several p-thresholds, figures of merit "
        "and blurs thresholded jointly at one family-wise FPR.  Writes "
        "PREFIX.ETAC, the result: the z map, ETAC_FWE_Z (a z whose p is the "
        "family-wise p, so a viewer p threshold of 0.05 shows the 5%% "
        "survivors), ETAC_FWE_p, and a cluster-id brick per -etac_fpr goal; "
        "PREFIX.ETAC.clusters.tsv (extent, peak, centre of mass in RAS mm, FWE "
        "p, the sub-tests each cluster passed); and PREFIX.etac/ with "
        "3dttest++'s 0/1 ETACmask / ETACmaskALL files and the thresholds.",
    )
    inf.add_argument(
        "-etac_blur",
        nargs="+",
        type=float,
        metavar="FWHM",
        help="Extra Gaussian blurs (mm FWHM, inside the mask), one ETAC case "
        "each; 0 is the unblurred input.  Default: 0 only.  Blur adds in "
        "quadrature to what the inputs already have.  With -clustsim, each "
        "nonzero blur also writes PREFIX.B<fwhm> -- the same test on the blurred "
        "inputs -- carrying its own ClustSim tables (3dttest++'s layout); the "
        "main output's tables are for the unblurred data.",
    )
    inf.add_argument(
        "-etac_pthr",
        nargs="+",
        type=float,
        metavar="P",
        help="Voxelwise p-thresholds (default 0.010 0.009 ... 0.001, 3dXClustSim's).",
    )
    inf.add_argument(
        "-etac_hpow",
        nargs="+",
        type=int,
        choices=(0, 1, 2),
        default=[2],
        help="Figures of merit: sum |z|^h over the cluster; 0 is size (default 2).",
    )
    inf.add_argument(
        "-etac_nn",
        type=int,
        choices=(1, 2, 3),
        default=2,
        help="Voxel connectivity (volumes; on a surface clusters follow the mesh edges).",
    )
    inf.add_argument(
        "-etac_sid",
        type=int,
        choices=(1, 2),
        default=2,
        help="2: two-sided, clusters join both signs (one mask, 2sid).  1: "
        "one-sided, positive and negative masks (1pos, 1neg) each at the FPR.",
    )
    inf.add_argument(
        "-etac_fpr",
        nargs="+",
        type=float,
        default=[5.0],
        metavar="PCT",
        help="Family-wise false-positive goal(s) in percent (default 5).",
    )
    inf.add_argument(
        "-etac_splitfrac",
        type=float,
        default=0.0,
        help="Set thresholds on the first fraction of iterations and measure the "
        "FPR on the rest (0.2-0.8); 0, the default as in AFNI, uses all for both.",
    )
    inf.add_argument(
        "-tfce",
        action="store_true",
        help="Threshold-free cluster enhancement (Smith & Nichols 2009) of the main "
        "test's z, with a family-wise p from the max-TFCE permutation null.  Writes "
        "PREFIX.TFCE: Z, TFCE, TFCE_FWE_Z (a z whose two-tailed p is the FWE p, so a "
        "viewer p of 0.05 shows the 5%% survivors) and TFCE_FWE_p.  On a surface the "
        "extent is cortical area.",
    )
    inf.add_argument(
        "-tfce_E",
        type=float,
        default=None,
        metavar="E",
        help="Extent exponent.  Default 0.5 on a volume, 1 on a surface.",
    )
    inf.add_argument("-tfce_H", type=float, default=2.0, metavar="H", help="Height exponent.")
    inf.add_argument(
        "-tfce_stat",
        choices=("z", "t"),
        default="z",
        help="Map to enhance.  z works for every model (MEMA and -unpooled have a dof "
        "per voxel).  t is what FSL randomise enhances; with -null_residuals reduced it "
        "reproduces randomise -T (pooled OLS only).  TFCE is not invariant to the t->z "
        "map: z compresses large t, which changed 939 survivors to 1176 on one set.",
    )
    inf.add_argument(
        "-tfce_nn",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Voxel connectivity (volumes; on a surface clusters follow the mesh edges).",
    )
    inf.add_argument(
        "-tfce_sid",
        type=int,
        choices=(1, 2),
        default=2,
        help="2: both tails enhanced (negative TFCE for negative z) against the null "
        "of max |TFCE|.  1: the positive tail only.",
    )
    inf.add_argument(
        "-tfce_steps",
        type=int,
        default=100,
        metavar="N",
        help="Integration steps below the largest observed |z|; every permutation "
        "is integrated on the same step.",
    )
    inf.add_argument(
        "-niter",
        type=int,
        default=10080,
        help="Permutations for -clustsim / -etac / -tfce (default 10080, as 3dttest++).",
    )
    inf.add_argument("-seed", type=int, default=0, help="Permutation seed.")
    inf.add_argument(
        "-null_residuals",
        choices=("full", "reduced"),
        default="full",
        help="What -clustsim / -etac / -tfce flip and permute (-model ols).  full: "
        "residuals of the whole model, as 3dttest++.  reduced: residuals of the "
        "model without the tested effect (Freedman-Lane, as FSL randomise); for a "
        "plain one-sample test that is the data itself.  reduced leaves the "
        "effect's variance in the null, so it is more conservative where there is "
        "an effect (measured: 933 vs 1226 TFCE survivors on one synthetic set).",
    )

    out = p.add_argument_group("Output")
    out.add_argument("-prefix", required=True, help="Output bucket (.nii.gz by default).")
    out.add_argument("-overwrite", action="store_true", help="Replace an existing output.")

    misc = p.add_argument_group("Execution")
    add_device_arg(misc)
    misc.add_argument("-verb", type=int, default=1, choices=(0, 1, 2), help="Verbosity.")
    return p


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------


def _split_selector(spec: str) -> tuple[str, str | None]:
    m = re.match(r"^(.*?)'?\[([^\]]*)\]'?$", spec)
    return (m.group(1), m.group(2)) if m else (spec, None)


def _exists(spec: str) -> bool:
    path, _ = _split_selector(spec)
    return Path(path).exists() or Path(path + ".HEAD").exists()


def short_label(spec: str) -> str:
    """3dttest++'s short-form subject label: the file prefix, 12 characters."""
    name = Path(_split_selector(spec)[0]).name
    for suf in _NIFTI_SUFFIXES:
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    name = re.sub(r"\+(orig|tlrc|acpc)$", "", name)
    return name[:12]


def with_brick(spec: str, brick: str | None) -> str:
    """Apply the ``-brick`` default to a spec that has no selector of its own."""
    if brick is None or _split_selector(spec)[1] is not None:
        return spec
    return f"{spec}[{brick}]"


def parse_set(
    items: list[str],
    default_label: str,
    label_flag: str | None,
    want_t: bool = False,
    brick: str | None = None,
):
    """``(set_label, [subject labels], [[spec] or [beta, t]])`` from a -setX value.

    Long form ``LABEL subj d [t] subj d [t] ...``; short form ``d [t] d [t] ...``
    with each subject labelled by its first dataset's file name.  With
    ``want_t`` (MEMA) a subject's t-stat may be given explicitly — the dataset
    right after its beta — or left out, and then it is found in the beta's own
    bucket (:func:`find_tstat`).
    """
    items = list(items)
    long_form = not _exists(items[0])
    if long_form:
        label, rest = items[0], items[1:]
        if label_flag:
            raise ValueError(f"set {label!r} is in long form: drop -label{default_label[-1]}")
    else:
        label, rest = label_flag or default_label, items

    subj: list[str] = []
    groups: list[list[str]] = []
    k = 0
    while k < len(rest):
        if long_form:
            if k + 1 >= len(rest):
                raise ValueError(f"set {label!r}: subject {rest[k]!r} has no dataset")
            name, k = rest[k], k + 1
        else:
            name = None
        d = rest[k]
        if not _exists(d):
            raise ValueError(f"set {label!r}: no such dataset {d!r}")
        grp = [with_brick(d, brick)]
        k += 1
        if want_t and _is_tstat(grp[0]):
            raise ValueError(
                f"set {label!r}: {grp[0]} is marked as a t statistic; MEMA needs the "
                "coefficient (its t-stat is found from it)"
            )
        if want_t and k < len(rest) and _exists(rest[k]):
            # Short form pairs only a t from the beta's own file: two adjacent
            # betas from different subjects must never be read as (beta, t).
            same_file = _split_selector(rest[k])[0] == _split_selector(d)[0]
            if long_form or (same_file and _is_tstat(rest[k])):
                grp.append(rest[k])
                k += 1
        subj.append(name if name is not None else short_label(d))
        groups.append(grp)
    if not groups:
        raise ValueError(f"set {label!r} is empty")
    if want_t:
        groups = [g if len(g) == 2 else [g[0], find_tstat(g[0])] for g in groups]
    return label, subj, groups


def _brick_meta(path: str):
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.headers import read_brick_labels, read_brick_stataux

    img = load_nifti(path)
    return read_brick_labels(img), read_brick_stataux(img), img


def _resolve_index(spec: str) -> tuple[str, int | None, list[str], dict]:
    """``(path, sub-brick index or None, labels, stataux)`` of a spec."""
    import numpy as np

    path, sel = _split_selector(spec)
    labels, aux, img = _brick_meta(path)
    if sel is None:
        n = int(np.prod(img.shape[3:])) if len(img.shape) > 3 else 1
        return path, (0 if n == 1 else None), labels, aux
    if re.fullmatch(r"\s*\d+\s*", sel):
        return path, int(sel), labels, aux
    if sel in labels:
        return path, labels.index(sel), labels, aux
    raise ValueError(f"{path}: no sub-brick labelled {sel!r}")


def _is_tstat(spec: str) -> bool:
    """Whether a spec names a t-statistic brick (stat code fitt, or *Tstat label)."""
    try:
        _, idx, labels, aux = _resolve_index(spec)
    except (ValueError, OSError):
        return False
    if idx is None:
        return False
    if idx in aux:
        return aux[idx][0] == 3
    return idx < len(labels) and labels[idx].endswith("Tstat")


def find_tstat(beta_spec: str) -> str:
    """The t-stat brick that goes with a coefficient brick, from the same bucket.

    By label first (``X_Coef`` → ``X_Tstat``, the 3dDeconvolve / 3dREMLfit /
    ffs_reml convention), else the next sub-brick if the header says it is a t
    statistic.  Anything else is refused — guessing a brick is how a group
    analysis silently runs on the wrong numbers.
    """
    path, idx, labels, aux = _resolve_index(beta_spec)
    if idx is None:
        raise ValueError(f"{beta_spec}: several sub-bricks; select the coefficient (or use -brick)")
    lab = labels[idx] if idx < len(labels) else ""
    if lab.endswith("_Coef"):
        want = lab[: -len("_Coef")] + "_Tstat"
        if want in labels:
            return f"{path}[{labels.index(want)}]"
    nxt = idx + 1
    if aux.get(nxt, (None,))[0] == 3:
        return f"{path}[{nxt}]"
    found = f"label {lab!r}" if lab else f"sub-brick {idx}"
    raise ValueError(
        f"{beta_spec}: cannot find its t-stat ({found}; no matching _Tstat label and "
        f"sub-brick {nxt} is not marked as a t statistic).  Give it explicitly after the beta."
    )


def load_volume(spec: str):
    """One 3-D volume ``(data, img)``; label selectors resolved against the header."""
    import numpy as np

    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.headers import read_brick_labels

    path, sel = _split_selector(spec)
    if sel is not None and not re.fullmatch(r"[\d,.$()\s]+", sel):
        img = load_nifti(path)
        labels = read_brick_labels(img)
        if sel not in labels:
            raise ValueError(f"{path}: no sub-brick labelled {sel!r} (have {labels[:8]}...)")
        idx = labels.index(sel)
        data = np.asanyarray(img.dataobj)
        data = data.reshape(*data.shape[:3], -1)[..., idx]
        return np.asarray(data, dtype=np.float32), img
    img = load_nifti(spec)
    data = np.asanyarray(img.dataobj)
    if data.ndim > 3 and int(np.prod(data.shape[3:])) != 1:
        raise ValueError(f"{spec}: {int(np.prod(data.shape[3:]))} volumes; select one with [..]")
    return np.asarray(data.reshape(data.shape[:3]), dtype=np.float32), img


def read_covariates(path: str, labels: list[str]):
    """``(names, [n, q] values)`` for the given subject labels, in their order."""
    import numpy as np

    lines = [ln.split() for ln in Path(path).read_text().splitlines()]
    lines = [ln for ln in lines if ln and not ln[0].startswith("#")]
    if len(lines) < 2:
        raise ValueError(f"{path}: needs a header line and at least one row")
    names = tuple(lines[0][1:])
    table = {}
    for row in lines[1:]:
        if len(row) != len(names) + 1:
            raise ValueError(
                f"{path}: row {row[0]!r} has {len(row) - 1} values, header {len(names)}"
            )
        try:
            table[row[0]] = [float(v) for v in row[1:]]
        except ValueError as err:
            raise ValueError(
                f"{path}: row {row[0]!r} is not all numeric (dataset covariates are not supported)"
            ) from err
    missing = [lab for lab in labels if lab not in table]
    if missing:
        raise ValueError(f"{path}: no row for subject(s) {missing[:5]}")
    return names, np.array([table[lab] for lab in labels], dtype=np.float64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except ValueError as err:
        print(f"❌ ERROR: {err}", file=sys.stderr)
        sys.exit(1)


def run(args) -> None:
    import numpy as np
    import torch

    from fastfuncstuff.cli_utils import parse_prefix, setup_device
    from fastfuncstuff.stats.group_ttest import TtestDesign, run_ttest, to_z_bricks

    surface = any(_split_selector(t)[0].endswith(".gii") for t in args.setA)
    prefix = parse_prefix(args.prefix, default_ext=".func.gii" if surface else ".nii.gz")
    if (args.paired or args.unpooled) and not args.setB:
        raise ValueError("-paired and -unpooled need -setB")
    mema = args.model == "mema"
    if not mema and (args.no_HKtest or args.mema_reml != "always"):
        raise ValueError("-no_HKtest and -mema_reml apply to -model mema only")
    center = args.center or ("SAME" if mema else "DIFF")
    if mema and any(b > 0 for b in (args.etac_blur or ())):
        raise ValueError(
            "-etac_blur > 0 is OLS-only: blurring a beta changes its within-subject "
            "variance in a way its t map does not record"
        )
    if mema and args.null_residuals != "full":
        raise ValueError("-null_residuals reduced is for -model ols")
    if not args.etac and args.etac_pthr is not None:
        raise ValueError("-etac_pthr needs -etac")
    if not (args.etac or args.clustsim) and args.etac_blur is not None:
        raise ValueError("-etac_blur needs -etac or -clustsim")
    if args.brickB is not None and not args.setB:
        raise ValueError("-brickB needs -setB")
    brick_a = args.brick if args.brickA is None else args.brickA
    brick_b = args.brick if args.brickB is None else args.brickB
    la, subj_a, dsets_a = parse_set(args.setA, "SetA", args.labelA, mema, brick_a)
    lb, subj_b, dsets_b = (None, [], [])
    if args.setB:
        lb, subj_b, dsets_b = parse_set(args.setB, "SetB", args.labelB, mema, brick_b)
        if lb == la:
            raise ValueError(f"both sets are labelled {la!r}")
        if dsets_a == dsets_b:
            # The same files with no per-set brick: A-B would be zero everywhere.
            raise ValueError(
                "-setA and -setB read the same sub-bricks; give each its own with "
                "-brickA / -brickB (or [..] selectors)"
            )
    pairing = _hemi_pairing(args, surface, [d for grp in dsets_a + dsets_b for d in grp])
    if pairing is not None:
        stem = _strip_hemi(prefix.stem)
        if stem != prefix.stem:
            prefix = parse_prefix(stem + prefix.nifti_ext, default_ext=prefix.nifti_ext)
    args.prefix_stem = prefix.stem
    args.written = []  # every output, split into .lh / .rh at the end when paired
    out_path = Path(prefix.stem + prefix.nifti_ext)
    finals = [Path(f"{prefix.stem}.{h}{prefix.nifti_ext}") for h in pairing.hemis] if pairing else [out_path]  # fmt: skip
    if not args.overwrite and (there := [str(f) for f in finals if f.exists()]):
        raise ValueError(f"{', '.join(there)} exists (use -overwrite)")
    load = pairing.load if pairing else load_volume

    # No TF32: every product here contracts over the N subjects, so it buys nothing,
    # and its 10-bit mantissa moved covariate / pooled two-sample t by up to 9e-3
    # against 3dttest++ on CUDA (exact on the CPU), nulls included.
    device = setup_device(args.device, tf32=False)
    # vols[s][j]: subject s, dataset j (j=0 the map/beta, j=1 MEMA's t).
    vols_a = [[load(d) for d in grp] for grp in dsets_a]
    vols_b = [[load(d) for d in grp] for grp in dsets_b]
    ref_img = vols_a[0][0][1]
    shape = vols_a[0][0][0].shape
    for grp, vols in zip(dsets_a + dsets_b, vols_a + vols_b, strict=True):
        for spec, (v, _) in zip(grp, vols, strict=True):
            if v.shape != shape:
                raise ValueError(f"{spec}: grid {v.shape} differs from {shape}")

    if args.mask:
        mask_vol, _ = load(args.mask)
        if mask_vol.shape != shape:
            raise ValueError(f"mask grid {mask_vol.shape} differs from the data {shape}")
        mask = mask_vol != 0
    # Where an input is 0 (or not finite) it has no data -- outside that subject's
    # brain mask, slab or surface coverage -- and a 0 entered as data pulls the mean
    # toward zero there. So the default is the intersection, not 3dttest++'s union.
    covered = np.ones(shape, dtype=bool)
    for vols in vols_a + vols_b:
        for v, _ in vols:
            covered &= (v != 0) & np.isfinite(v)
    unit = "vertices" if surface else "voxels"
    if not args.mask:
        mask = covered
        if args.verb:
            union = np.zeros(shape, dtype=bool)
            for vols in vols_a + vols_b:
                union |= vols[0][0] != 0
            print(f"[ffs_group] mask: {int(mask.sum())} {unit} with data in every input "
                  f"({int(union.sum())} in any)", file=sys.stderr)  # fmt: skip
    elif args.verb and (gaps := int((mask & ~covered).sum())):
        print(f"[ffs_group] note: {gaps} {unit} in -mask lack data (0 or not finite) "
              "in at least one input; those zeros enter the test as values",
              file=sys.stderr)  # fmt: skip
    n_vox = int(mask.sum())
    if n_vox == 0:
        raise ValueError(
            "empty mask"
            if args.mask
            else f"no {unit} have data in every input (pass -mask to choose the region)"
        )
    geom = _geometry(args, surface, dsets_a[0][0], ref_img, mask, pairing,
                     group=[grp[0] for grp in dsets_a + dsets_b])  # fmt: skip
    if (
        args.verb
        and any(b > 0 for b in args.etac_blur or ())
        and getattr(geom, "areas", None) is not None
    ):
        print(f"[ffs_group] -etac_blur in mm of the subjects' cortex: the template mesh is "
              f"{1 / geom.length_scale():.2f}x their size, blurred at FWHM x that",
              file=sys.stderr)  # fmt: skip

    # MEMA's REML wants float64 (on MPS that means the CPU: linalg_device).
    from fastfuncstuff.utils import linalg_device

    dev = linalg_device(device) if mema else device
    dt = torch.float64 if mema else torch.float32

    def stack(vols, j):
        arr = np.stack([v[j][0][mask] for v in vols])
        return torch.as_tensor(arr, device=dev).to(dt)

    cov_a = cov_b = None
    names: tuple[str, ...] = ()
    if args.covariates:
        names, cov_a = read_covariates(args.covariates, subj_a)
        if subj_b:
            _, cov_b = read_covariates(args.covariates, subj_b)

    design = TtestDesign(
        n_a=len(vols_a),
        n_b=len(vols_b),
        label_a=la,
        label_b=lb or "SetB",
        paired=args.paired,
        unpooled=args.unpooled,
        cov_a=cov_a,
        cov_b=cov_b,
        cov_names=names,
        center=center,
    )
    if args.verb:
        kind = (
            ("paired" if args.paired else "Welch" if args.unpooled else "two-sample")
            if design.two_sets
            else "one-sample"
        )
        cov = f", covariates {', '.join(names)} (center {center})" if names else ""
        print(
            f"[ffs_group] {args.model} {kind}: {la} n={design.n_a}"
            + (f", {lb} n={design.n_b}" if design.two_sets else "")
            + f", {n_vox} {unit}{cov}",
            file=sys.stderr,
        )

    if mema:
        from fastfuncstuff.stats.group_mema import run_mema

        bricks, fit = run_mema(
            design,
            stack(vols_a, 0),
            stack(vols_a, 1),
            stack(vols_b, 0) if vols_b else None,
            stack(vols_b, 1) if vols_b else None,
            knha=not args.no_HKtest,
            reml=args.mema_reml,
        )
        if args.toz:
            bricks = to_z_bricks(bricks)
        if args.verb and args.mema_reml != "never":
            n_bad = int((~fit.converged).sum())
            msg = f"[ffs_group] REML on {int(fit.reml.sum())}/{n_vox} {unit}"
            if n_bad:
                msg += f"; {n_bad} did not converge in 200 iterations and keep the moments tau^2"
            print(msg, file=sys.stderr)
    else:
        bricks = run_ttest(design, stack(vols_a, 0), stack(vols_b, 0) if vols_b else None,
                           toz=args.toz)  # fmt: skip

    out = np.zeros((*shape, len(bricks)), dtype=np.float32)
    for kb, b in enumerate(bricks):
        out[..., kb][mask] = b.data.detach().cpu().numpy()
    stataux = {kb: b.stat for kb, b in enumerate(bricks) if b.stat is not None}
    _save(
        args,
        out,
        out_path,
        affine=ref_img.affine,
        header=ref_img.header,
        brick_labels=[b.label for b in bricks],
        brick_stataux=stataux,
    )
    if args.verb:
        print(f"[ffs_group] wrote {out_path} ({len(bricks)} sub-bricks)", file=sys.stderr)

    if args.clustsim or args.etac or args.tfce:
        ya, yb = stack(vols_a, 0), stack(vols_b, 0) if vols_b else None
        ta = stack(vols_a, 1) if mema else None
        tb = stack(vols_b, 1) if mema and vols_b else None
        model_kw = dict(model=args.model, ta=ta, tb=tb, knha=not args.no_HKtest,
                        reml=args.mema_reml, residuals=args.null_residuals)  # fmt: skip
        if args.clustsim:
            _clustsim(args, design, ya, yb, model_kw, mask, geom, bricks, out_path, prefix,
                      ref_img)  # fmt: skip
        if args.etac:
            _run_etac(args, design, ya, yb, model_kw, mask, geom, prefix.stem,
                      prefix.nifti_ext, ref_img)  # fmt: skip
        if args.tfce:
            _run_tfce(args, design, ya, yb, model_kw, mask, geom, bricks, prefix.stem,
                      prefix.nifti_ext, ref_img)  # fmt: skip
    if pairing is not None:
        from fastfuncstuff.processing.ribbon_sample import split_merged_surface

        for merged in dict.fromkeys(args.written):
            split_merged_surface(merged)
            merged.unlink()
        if args.verb:
            print(f"[ffs_group] split {len(set(args.written))} output(s) into "
                  f"{' / '.join(pairing.hemis)} files", file=sys.stderr)  # fmt: skip


def _save(args, data, path, **kw) -> None:
    """save_nifti, remembering the file: a paired-hemisphere run splits each one."""
    from fastfuncstuff.io.afni import save_nifti

    save_nifti(data, path, **kw)
    args.written.append(Path(path))


@dataclass
class _HemiPairing:
    """Both hemispheres of every surface input, tested as one cortex."""

    hemis: tuple[str, ...] = ("lh", "rh")

    def specs(self, spec: str) -> list[str]:
        """``spec`` and its partner, in hemisphere order, selector kept."""
        from fastfuncstuff.processing.ribbon_sample import hemisphere_partner

        path, sel = _split_selector(spec)
        tail = f"[{sel}]" if sel is not None else ""
        out = [hemisphere_partner(path, h) + tail for h in self.hemis]
        if missing := [o for o in out if not _exists(o)]:
            raise ValueError(f"{spec}: no hemisphere partner {missing[0]} (-hemi_pair off "
                             "to test one hemisphere)")  # fmt: skip
        return out

    def load(self, spec: str):
        """The hemispheres stacked vertex-wise (lh first) -- one mesh with no edge
        across the midline -- and the first hemisphere's image for its header."""
        import numpy as np

        parts = [load_volume(s) for s in self.specs(spec)]
        return np.concatenate([d for d, _ in parts], axis=0), parts[0][1]


def _hemi_pairing(args, surface: bool, specs: list[str]) -> _HemiPairing | None:
    """-hemi_pair auto: pair when every input names one hemisphere, all the same one,
    and every partner exists; None (test what was given) otherwise."""
    if not surface or args.hemi_pair == "off":
        return None
    from fastfuncstuff.processing.ribbon_sample import hemisphere_of

    found = [hemisphere_of(_split_selector(s)[0]) for s in specs]
    if any(f is None for f in found):
        return None
    if len({f[0] for f in found if f}) > 1:
        # On a symmetric template lh and rh have the same vertex count, so nothing
        # downstream would notice them being tested against each other.
        raise ValueError(
            "the inputs name both hemispheres.  List one (...lh...) and each partner is "
            "found beside it; for a deliberate lh-vs-rh test pass -hemi_pair off"
        )
    pairing = _HemiPairing()
    for spec in specs:
        try:
            pairing.specs(spec)
        except ValueError as err:
            if args.verb:
                print(f"[ffs_group] note: {err}; testing the given hemisphere alone",
                      file=sys.stderr)  # fmt: skip
            return None
    return pairing


def _strip_hemi(stem: str) -> str:
    """``grp.lh`` -> ``grp``: a paired run adds .lh / .rh itself."""
    from fastfuncstuff.processing.ribbon_sample import _HEMI_COMPONENT

    p = Path(stem)
    m = list(_HEMI_COMPONENT.finditer(p.name))
    if len(m) != 1:
        return stem
    a, b = m[0].span()
    name = p.name
    if a > 0 and name[a - 1] in "._-":
        a -= 1
    elif b < len(name) and name[b] in "._-":
        b += 1
    return str(p.with_name(name[:a] + name[b:])) if name[:a] + name[b:] else stem


def _geometry(args, surface, spec, ref_img, mask, pairing=None, group=()):
    """Volume grid, or the mesh a surface input lives on (fingerprint-checked).

    ``group``: every subject's map, whose own cortex sets the area per vertex of
    data on a template mesh (see :func:`_surface_mesh`).

    Paired hemispheres become one mesh: each hemisphere's own (template or
    subject) midthickness, the second's vertex indices offset by the first's
    count. No edge joins them, so no cluster or blur crosses the midline, and the
    outputs carry the vertex ranges split_merged_surface cuts them back apart by."""
    from fastfuncstuff.stats.cluster_inference import SurfaceGeometry, VolumeGeometry

    if not surface:
        if args.surf_geom:
            raise ValueError("-surf_geom is for surface (.gii) input")
        return VolumeGeometry(mask, ref_img.header.get_zooms()[:3])
    from fastfuncstuff.io.gifti import set_surface_meta, surface_meta

    if pairing is None:
        mesh = _surface_mesh(args, spec, surface_meta(ref_img.header) or {}, mask.size,
                             group=group)  # fmt: skip
        set_surface_meta(ref_img.header, mesh.out_meta)
        return SurfaceGeometry(mesh.vertices, mesh.faces, mask.reshape(-1), areas=mesh.areas)

    import json

    import numpy as np

    from fastfuncstuff.io.gifti import mesh_fingerprint
    from fastfuncstuff.processing.ribbon_sample import MERGED_HEMIS_KEY

    geoms = pairing.specs(args.surf_geom) if args.surf_geom else [None] * len(pairing.hemis)
    meshes, bounds, at = [], [], 0
    for hemi, hspec, sg in zip(pairing.hemis, pairing.specs(spec), geoms, strict=True):
        data, img = load_volume(hspec)
        k = pairing.hemis.index(hemi)
        m = _surface_mesh(args, hspec, surface_meta(img.header) or {}, data.size, surf_geom=sg,
                          group=[pairing.specs(g)[k] for g in group])  # fmt: skip
        meshes.append(m)
        n = len(m.vertices)
        bounds.append({"hemi": hemi, "start": at, "stop": at + n,
                       "mesh_fingerprint": m.out_meta.get("mesh_fingerprint", ""),
                       "geometry": m.out_meta.get("geometry", "")})  # fmt: skip
        if m.out_meta.get("vertex_area"):
            bounds[-1]["vertex_area"] = m.out_meta["vertex_area"]
        at += n
    vertices = np.concatenate([m.vertices for m in meshes])
    faces = np.concatenate([m.faces + b["start"] for m, b in zip(meshes, bounds, strict=True)])
    areas = None
    if any(m.areas is not None for m in meshes):
        from fastfuncstuff.surface.mesh import vertex_areas

        areas = np.concatenate([m.areas if m.areas is not None
                                else vertex_areas(m.vertices, m.faces) for m in meshes])  # fmt: skip
    meta = {k: v for k, v in meshes[0].out_meta.items()
            if k not in ("geometry", "hemisphere", "vertex_area")}  # fmt: skip
    meta["mesh_fingerprint"] = mesh_fingerprint(faces, len(vertices))
    meta[MERGED_HEMIS_KEY] = json.dumps(bounds)
    meta["inference_scope"] = "+".join(pairing.hemis)  # one null over both hemispheres
    set_surface_meta(ref_img.header, meta)
    args.hemi_bounds = [(b["hemi"], b["start"], b["stop"]) for b in bounds]
    if args.verb:
        print("[ffs_group] hemispheres paired: "
              + " + ".join(f"{b['hemi']} {b['stop'] - b['start']}" for b in bounds)
              + " vertices, one null over both", file=sys.stderr)  # fmt: skip
    return SurfaceGeometry(vertices, faces, mask.reshape(-1), areas=areas)


#: Metadata that describes the one subject whose file a surface output's header was
#: copied from -- wrong on a group result that lives on a template mesh.
_SUBJECT_META = ("subject", "white_sha1", "pial_sha1", "source")


@dataclass
class _SurfMesh:
    vertices: np.ndarray
    faces: np.ndarray
    out_meta: dict  # the outputs' GIfTI metadata, its geometry pointing at this mesh
    hemi: str | None
    areas: np.ndarray | None = None  # mm^2 per vertex when not the mesh's own


def _surface_mesh(args, spec: str, meta: dict, n_vertices: int, surf_geom=None,
                  group=()) -> _SurfMesh:  # fmt: skip
    """The mesh a surface input's cluster areas and blur distances are measured on.

    -surf_geom when given. Otherwise data on a template mesh (``mesh`` in its
    metadata, e.g. onavg-ico64) are connected and blurred on the template's own
    midthickness, written beside the output (PREFIX.<hemi>.midthickness.surf.gii),
    and measured in the mean area per vertex of the ``group``'s own cortex
    (PREFIX.<hemi>.vertex_area.shape.gii, named by the outputs' ``vertex_area``
    metadata so the viewer sizes clusters the same way). A coordinate-averaged
    template is smoothed and shrunken: on onavg-ico64 it holds 52.5k of a
    subject's 84k mm^2 and gets single vertices wrong by 0.8-3.3x, undoing the
    even sampling onavg was built for (see the wiki's Feilong 2024). Taking one
    subject's ``geometry`` instead would size every cluster on whoever came first.
    Native-mesh data (sessions of one subject) keep that subject's own mesh.
    """
    from fastfuncstuff.io.gifti import (
        data_geometry,
        mesh_fingerprint,
        save_gifti_data,
        save_gifti_surface,
    )
    from fastfuncstuff.processing.ribbon_sample import hemisphere_of

    surf_geom = surf_geom or args.surf_geom
    path = _split_selector(spec)[0]
    found = hemisphere_of(path)
    hemi = meta.get("hemisphere") or (found[0] if found else None)
    out_meta = dict(meta)
    template = meta.get("mesh") not in (None, "", "native") and not surf_geom
    if template and hemi and meta.get("subject"):
        from fastfuncstuff.processing.surface_projection import template_midthickness

        try:
            vertices, faces, source = template_midthickness(meta["mesh"], meta["subject"], hemi)
        except FileNotFoundError as err:
            template = False
            if args.verb:
                print(f"[ffs_group] note: {err}; measuring areas on the mesh {path} "
                      "points at instead", file=sys.stderr)  # fmt: skip
        else:
            want = meta.get("mesh_fingerprint")
            if len(vertices) != n_vertices or (
                want and want != mesh_fingerprint(faces, len(vertices))
            ):
                raise ValueError(f"{source} is not the {meta['mesh']} mesh {path} was sampled on")
            geom_file = Path(f"{args.prefix_stem}.{hemi}.midthickness.surf.gii").absolute()
            save_gifti_surface(geom_file, vertices, faces,
                               {"surface": "midthickness", "mesh": meta["mesh"],
                                "source": str(source)})  # fmt: skip
            for key in _SUBJECT_META:
                out_meta.pop(key, None)
            out_meta["geometry"] = str(geom_file)
            areas, n_subj = _group_vertex_area(args, group, hemi, n_vertices, meta, faces)
            if areas is not None:
                area_file = Path(f"{args.prefix_stem}.{hemi}.vertex_area.shape.gii").absolute()
                save_gifti_data(area_file, areas, {"mesh": meta["mesh"], "hemisphere": hemi,
                                "measure": "mean midthickness area per vertex (mm2)",
                                "n_subjects": str(n_subj)}, time_series=False)  # fmt: skip
                out_meta["vertex_area"] = str(area_file)
            else:
                out_meta.pop("vertex_area", None)
            if args.verb:
                print(f"[ffs_group] {hemi}: {meta['mesh']} template mesh ({source})"
                      + ("" if areas is None else
                         f"; areas = mean of {n_subj} subjects' cortex, {areas.sum():,.0f} mm^2"),
                      file=sys.stderr)  # fmt: skip
            return _SurfMesh(vertices, faces, out_meta, hemi, areas)
    elif template and args.verb:
        print(f"[ffs_group] note: {path} is on {meta['mesh']} but names no hemisphere "
              "or subject to find the template by; using the mesh it points at",
              file=sys.stderr)  # fmt: skip
    vertices, faces = data_geometry(path, meta, n_vertices, surf_geom)
    if surf_geom:
        out_meta["geometry"] = str(Path(surf_geom).absolute())
    return _SurfMesh(vertices, faces, out_meta, hemi)


def _group_vertex_area(args, group, hemi, n_vertices, meta, faces) -> tuple[np.ndarray | None, int]:
    """Mean midthickness area per vertex over the subjects' own cortex on the template.

    Each subject's file points (``geometry``) at its cortex resampled onto the
    template's vertices; one mesh per distinct pointer, so a subject listed in both
    sets (paired) counts once. Those that cannot be read are left out with a note;
    ``(None, 0)`` when none can, and the template's own areas stand.
    """
    import numpy as np

    from fastfuncstuff.io.gifti import data_geometry, gifti_header, mesh_fingerprint
    from fastfuncstuff.surface.mesh import vertex_areas

    total, seen, missing = None, set(), []
    for spec in group:
        path = _split_selector(spec)[0]
        try:
            m = gifti_header(path).meta
            if m.get("mesh") != meta.get("mesh") or not m.get("geometry"):
                raise ValueError(f"{path} names no {meta.get('mesh')} geometry")
            where = os.path.realpath(os.path.join(os.path.dirname(path), m["geometry"]))
            if where in seen:
                continue
            v, f = data_geometry(path, m, n_vertices)
            if mesh_fingerprint(f, len(v)) != mesh_fingerprint(faces, n_vertices):
                raise ValueError(f"{where} is not the template's triangulation")
        except (OSError, ValueError) as err:
            missing.append(str(err))
            continue
        seen.add(where)
        a = vertex_areas(np.asarray(v, np.float64), np.asarray(f, np.int64))
        total = a if total is None else total + a
    if missing and args.verb:
        print(f"[ffs_group] note: {hemi}: {len(missing)} input(s) give no cortex to measure "
              f"area on ({missing[0]}); "
              + (f"mean of the other {len(seen)}" if seen else "using the template's own"),
              file=sys.stderr)  # fmt: skip
    return (None, 0) if total is None else (total / len(seen), len(seen))


def _clustsim(args, design, ya, yb, model_kw, mask, geom, bricks, out_path, prefix,
              ref_img) -> None:  # fmt: skip
    """Tables for every t brick: the main test in the bucket, the rest in their own files.

    A dataset carries one ClustSim table set, so the bucket's tables describe
    its main test; every other (estimate, t) pair goes to PREFIX.<label>, whose
    name says which test its tables belong to.  Each null comes from the same
    estimator as its brick (pooled / Welch OLS, MEMA refitting tau^2).
    """
    import numpy as np

    from fastfuncstuff.stats.group_inference import brick_nulls

    if args.verb and model_kw["model"] == "mema":
        print("[ffs_group] MEMA null: tau^2 refitted for every permutation", file=sys.stderr)
    nulls = brick_nulls(design, ya=ya, yb=yb, n_iter=args.niter, seed=args.seed, **model_kw)
    for bn in nulls:
        if bn.main:
            path = out_path
        else:
            pair = bricks[bn.brick : bn.brick + 2]
            safe = re.sub(r"[^A-Za-z0-9._+-]", "_", pair[0].label.replace(":b", ""))
            path = Path(f"{prefix.stem}.{safe}{prefix.nifti_ext}")
            out = np.zeros((*mask.shape, 2), dtype=np.float32)
            for kb, b in enumerate(pair):
                out[..., kb][mask] = b.data.detach().cpu().numpy()
            _save(args, out, path, affine=ref_img.affine, header=ref_img.header,
                       brick_labels=[b.label for b in pair],
                       brick_stataux={1: pair[1].stat} if pair[1].stat else None)  # fmt: skip
        _attach_tables(args, bn.source, geom, path)
        if args.verb and not bn.main:
            print(f"[ffs_group] {path}: {bn.label} with its own ClustSim tables", file=sys.stderr)
    for fwhm in sorted(set(args.etac_blur or ())):
        if fwhm > 0:
            _clustsim_blur_case(args, design, ya, yb, mask, geom, fwhm, prefix, ref_img)


def _attach_tables(args, source, geom, path) -> None:
    from fastfuncstuff.stats.clustsim import attach_clustsim_tables
    from fastfuncstuff.stats.group_ttest import PermutationFields

    _warn_distinct(args, source.n_distinct)
    # The .1D / .niml / .mask / 3drefit side files (18 per table set) go in one
    # PREFIX.clustsim/ folder; the tables themselves live in each file's header.
    path = Path(path)
    folder = Path(str(args.prefix_stem) + ".clustsim")
    if geom.kind == "surface":
        from fastfuncstuff.stats.surface_clustsim import (
            permutation_area_tables,
            write_area_tables,
        )

        res = permutation_area_tables(source, args.niter, geom, device=source.device,
                                      verbose=args.verb >= 1)  # fmt: skip
        write_area_tables(path, res, folder)
        return
    # Only the NIfTI extension: Path.suffixes also counts ".G1_mean", which
    # once named every per-brick table set "PREFIX.CSim" and let them overwrite.
    name = re.sub(r"\.nii(\.gz|\.zst)?$", "", path.name)
    attach_clustsim_tables(
        geom.mask,
        geom.voxdims,
        None,
        prefix=folder / f"{name}.CSim",
        refit=path,
        n_iter=args.niter,
        device=source.device,
        seed=args.seed,
        commandline=" ".join(sys.argv),
        verbose=args.verb >= 1,
        simulator=PermutationFields(source, geom.mask),
    )


def _clustsim_blur_case(args, design, ya, yb, mask, geom, fwhm, prefix, ref_img) -> None:
    """PREFIX.B<fwhm>: the test re-run on blurred inputs, with its own tables."""
    import numpy as np

    from fastfuncstuff.stats.etac import case_label
    from fastfuncstuff.stats.group_ttest import run_ttest

    blur = geom.smoother(fwhm, ya.device)
    ya_b = blur(ya)
    yb_b = blur(yb) if yb is not None else None
    bricks = run_ttest(design, ya_b, yb_b, toz=args.toz)
    path = Path(f"{prefix.stem}.{case_label(fwhm)}{prefix.nifti_ext}")
    out = np.zeros((*mask.shape, len(bricks)), dtype=np.float32)
    for kb, b in enumerate(bricks):
        out[..., kb][mask] = b.data.detach().cpu().numpy()
    _save(args, out, path, affine=ref_img.affine, header=ref_img.header,
               brick_labels=[b.label for b in bricks],
               brick_stataux={kb: b.stat for kb, b in enumerate(bricks) if b.stat})  # fmt: skip
    from fastfuncstuff.stats.group_inference import brick_nulls

    (bn,) = brick_nulls(design, model="ols", ya=ya_b, yb=yb_b, n_iter=args.niter,
                        seed=args.seed, main_only=True,
                        residuals=args.null_residuals)  # fmt: skip
    _attach_tables(args, bn.source, geom, path)


def _warn_distinct(args, n_distinct: float) -> None:
    if args.verb and n_distinct < args.niter:
        print(
            f"[ffs_group] note: only {n_distinct:.0f} distinct relabelings exist for "
            f"this design; {args.niter} iterations repeat some of them",
            file=sys.stderr,
        )


def _run_tfce(args, design, ya, yb, model_kw, mask, geom, bricks, stem, ext, ref_img) -> None:
    """PREFIX.TFCE: the main test's z, its TFCE, and the max-TFCE family-wise p.

    The null maps come from the same estimator as the test (pooled / Welch OLS,
    MEMA refitting tau^2), exactly as -clustsim's do.
    """
    import numpy as np
    from scipy.stats import norm

    from fastfuncstuff.io.afni import stat_type_to_stataux
    from fastfuncstuff.stats.group_inference import brick_nulls, brick_to_z
    from fastfuncstuff.stats.tfce import step_for, tfce_inference

    (bn,) = brick_nulls(design, ya=ya, yb=yb, n_iter=args.niter, seed=args.seed,
                        main_only=True, **model_kw)  # fmt: skip
    _warn_distinct(args, bn.source.n_distinct)
    source = bn.source
    if args.tfce_stat == "t":
        from fastfuncstuff.stats.group_ttest import OlsNull

        if not isinstance(source, OlsNull):
            raise ValueError("-tfce_stat t needs a pooled OLS test (-model ols, no -unpooled)")
        z = bricks[bn.brick + 1].data.detach().float().cpu().numpy()
        source = source.t_maps
    else:
        z = brick_to_z(bricks[bn.brick + 1]).cpu().numpy()
    two = args.tfce_sid == 2
    per_map = getattr(bn.source, "bytes_per_map", None)
    res = tfce_inference(
        z, source, args.niter, geom, nn=args.tfce_nn, E=args.tfce_E, H=args.tfce_H,
        two_sided=two, dh=step_for(z if two else np.clip(z, 0, None), args.tfce_steps),
        device=bn.source.device, source_bytes=int(per_map()) if callable(per_map) else 0,
        verbose=args.verb >= 1,
    )  # fmt: skip
    sign = np.where(res.tfce < 0, -1.0, 1.0)
    fwe_z = sign * norm.isf(np.clip(res.p_fwe, 1e-300, 1.0) / 2.0)
    out = np.zeros((*mask.shape, 4), np.float32)
    for k, v in enumerate((z, res.tfce, fwe_z, res.p_fwe)):
        out[..., k][mask] = v
    fizt = stat_type_to_stataux("fizt", ())
    path = Path(f"{stem}.TFCE{ext}")
    _save(args, out, path, affine=ref_img.affine, header=ref_img.header,
          brick_labels=[f"{args.tfce_stat.upper()}_{bn.label}", "TFCE", "TFCE_FWE_Z",
                        "TFCE_FWE_p"],
          brick_stataux={0: bricks[bn.brick + 1].stat if args.tfce_stat == "t" else fizt,
                         2: fizt})  # fmt: skip
    if args.verb:
        n05 = int((res.p_fwe <= 0.05).sum())
        print(f"[ffs_group] {path}: TFCE (E={res.E:g}, H={res.H:g}, dh={res.dh:.4g}); "
              f"{n05} {'vertices' if geom.kind == 'surface' else 'voxels'} at FWE p <= 0.05", file=sys.stderr)  # fmt: skip


def _run_etac(args, design, ya, yb, model_kw, mask, geom, stem, ext, ref_img) -> None:
    """Write PREFIX.ETAC (the result), PREFIX.ETAC.clusters.tsv, and PREFIX.etac/.

    The bucket is what gets opened: the z map, thresholded in the viewer by
    ETAC_FWE_Z, a z-equivalent of the family-wise p whose two-tailed p *is*
    that FWE p -- so a p box at 0.05 shows exactly the 5% ETAC survivors, at
    any goal, without a second run.  The AFNI-named 0/1 masks and the
    threshold record go in the side folder.
    """
    import json

    import numpy as np
    import torch
    from nibabel.affines import apply_affine
    from scipy.stats import norm

    from fastfuncstuff.io.afni import stat_type_to_stataux
    from fastfuncstuff.stats.etac import (
        DEFAULT_PTHR,
        EtacOptions,
        describe_clusters,
        run_group_etac,
        survivor_labels,
    )

    opts = EtacOptions(
        pthr=tuple(args.etac_pthr) if args.etac_pthr else DEFAULT_PTHR,
        hpows=tuple(sorted(set(args.etac_hpow))),
        nn=args.etac_nn,
        sided=args.etac_sid,
        fpr=tuple(args.etac_fpr),
        splitfrac=args.etac_splitfrac,
    )
    blurs = tuple(args.etac_blur) if args.etac_blur else (0.0,)
    res = run_group_etac(design, ya, yb, geom, None, blurs=blurs, opts=opts,
                         n_iter=args.niter, seed=args.seed, device=ya.device,
                         verbose=args.verb >= 1, **model_kw)  # fmt: skip
    _warn_distinct(args, res.n_distinct)
    shape = mask.shape
    surface = geom.kind == "surface"
    folder = Path(f"{stem}.etac")
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(stem).name
    geo = dict(affine=ref_img.affine, header=ref_img.header)

    def grid(vals, dtype=np.float32):
        out = np.zeros((*shape, len(vals)), dtype=dtype)
        for k, v in enumerate(vals):
            out[..., k][mask] = v
        return out

    # AFNI's own files, as uint8: the masks 3dttest++ -ETAC writes.
    sub_labels = [f"{c}_p{p:.4g}" for c in res.case_labels for p in opts.pthr]
    for (goal, side), (union, per) in res.masks.items():
        tag = f"global.{side}.{goal:g}perc"
        _save(args, grid([union], np.uint8)[..., 0], folder / f"{name}.ETACmask.{tag}{ext}", **geo)
        _save(args, grid(list(per), np.uint8), folder / f"{name}.ETACmaskALL.{tag}{ext}",
                   brick_labels=sub_labels, **geo)  # fmt: skip

    # The result bucket.
    p = res.fwe_p
    fwe_z = res.fwe_sign * norm.isf(np.clip(p, 1e-300, 1.0) / 2.0)
    goals = list(opts.fpr)
    labels = {g: survivor_labels(res, g, geom) for g in goals}
    bricks = [res.z_obs[res.display_case].float().cpu().numpy(), fwe_z, p,
              *(labels[g] for g in goals)]  # fmt: skip
    names = [f"Z_{res.display_case}", "ETAC_FWE_Z", "ETAC_FWE_p",
             *(f"ETAC_clust_{g:g}perc" for g in goals)]  # fmt: skip
    fizt = stat_type_to_stataux("fizt", ())
    bucket = Path(f"{stem}.ETAC{ext}")
    _save(args, grid(bricks), bucket, brick_labels=names, brick_stataux={0: fizt, 1: fizt}, **geo)

    # The cluster table.
    if surface:
        coords = geom.vertices[geom.mask]
        weight = geom.weights(torch.device("cpu")).double().numpy()
        index = np.flatnonzero(geom.mask).astype(str)
        if getattr(args, "hemi_bounds", None):  # merged numbering -> "lh:1234"
            at = np.flatnonzero(geom.mask)
            index = np.empty(len(at), dtype=object)
            for hemi, start, stop in args.hemi_bounds:
                sel = (at >= start) & (at < stop)
                index[sel] = [f"{hemi}:{i - start}" for i in at[sel]]
        n_col, size_col, idx_col = "n_vert", "area_mm2", "peak_vertex"
    else:
        ijk = np.argwhere(mask)
        coords = apply_affine(ref_img.affine, ijk)
        weight = np.full(len(ijk), float(np.prod(geom.voxdims)))
        index = np.array([",".join(map(str, v)) for v in ijk])
        n_col, size_col, idx_col = "n_vox", "size_mm3", "peak_ijk"
    cols = [
        "fpr_goal",
        "cluster",
        "sign",
        n_col,
        size_col,
        "z_peak",
        idx_col,
        "peak_R",
        "peak_A",
        "peak_S",
        "cm_R",
        "cm_A",
        "cm_S",
        "fwe_p",
        "strictest_pthr",
        "subtests",
    ]
    lines = ["\t".join(cols)]
    for g in goals:
        rows = describe_clusters(res, g, labels[g], coords, weight)
        for r in rows:
            lines.append("\t".join([
                f"{g:g}", str(r["cluster"]), r["sign"], str(r["n"]), f"{r['size']:.1f}",
                f"{r['z_peak']:.3f}", index[r["peak"]], *(f"{v:.1f}" for v in r["peak_mm"]),
                *(f"{v:.1f}" for v in r["cm_mm"]), f"{r['fwe_p']:.4g}",
                f"{r['strictest_pthr']:.4g}", ";".join(r["subtests"]),
            ]))  # fmt: skip
        if args.verb:
            print(f"[ffs_group] ETAC FPR {g:g}%: {len(rows)} clusters, "
                  f"{int((labels[g] > 0).sum())} {'vertices' if surface else 'voxels'}",
                  file=sys.stderr)  # fmt: skip
    table = Path(f"{stem}.ETAC.clusters.tsv")
    table.write_text("\n".join(lines) + "\n")

    record = {
        "outputs": {
            "result": bucket.name,
            "result_bricks": names,
            "clusters": table.name,
            "afni_masks": folder.name,
        },
        "fwe_p": {
            "meaning": "smallest family-wise FPR at which ETAC keeps the voxel; "
            "threshold at q to get the mask for an FPR goal of q",
            "floor": 1.0 / res.n_test,
            "n_test": res.n_test,
            "unreached": "1.0: no cluster through the voxel passes even at the "
            "most lenient tail fraction the search may use",
        },
        "coordinates": "mm, RAS+ (NIfTI); cm = centre of mass"
        + (" over vertex areas" if surface else ""),
        "display_case": res.display_case,
        "n_iter": res.n_iter,
        "seed": args.seed,
        "nn": opts.nn if not surface else "mesh edges",
        "space": geom.kind,
        "fom_unit": "voxels" if not surface else "mm2 (area-weighted)",
        "sided": opts.sided,
        "min_clust": opts.min_clust,
        "hpow": list(opts.hpows),
        "pthr": list(opts.pthr),
        "zthr": [float(z) for z in opts.zthr],
        "cases": list(res.case_labels),
        "goals": [
            {
                "fpr_goal": t.fpr_goal,
                "fpr_achieved": t.fpr,
                "tfrac": t.tfrac,
                "thresholds": {
                    c: {f"{p:.4g}": {f"h{h}": float(t.thr[ic, ip, ih])
                                     for ih, h in enumerate(opts.hpows)}
                        for ip, p in enumerate(opts.pthr)}
                    for ic, c in enumerate(res.case_labels)
                },
            }
            for t in res.thresholds
        ],
    }  # fmt: skip
    (folder / f"{name}.ETAC.thresholds.json").write_text(json.dumps(record, indent=1))
    if args.verb:
        print(f"[ffs_group] wrote {bucket} (open it; threshold ETAC_FWE_Z at p 0.05) "
              f"and {table}", file=sys.stderr)  # fmt: skip


if __name__ == "__main__":
    main()
