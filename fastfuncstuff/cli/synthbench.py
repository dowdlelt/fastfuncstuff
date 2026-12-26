"""ffs_synthbench: put ffs registration through known synthetic transforms of real images.

Real anatomy, synthetic geometry: a parent image is acquired twice onto voxel grids, one
copy moved by a transform the bench chose, both degraded (noise, bias, contrast, partial
coverage), and the tool's answer is scored against the transform itself. No reference
tool is needed to say what is right, because the truth is built in. Everything runs in
memory; ``-save_cases`` writes the pairs for viewing or for tools outside ffs.

Usage:
    # Capture range of rigid allineate: rotation x translation, two configurations
    ffs_synthbench -suite allineate -parent na01.nii.gz -rot 0,15,30,45 -shift 0,20,40 \\
        -arm rigid "allineate -rigid" -arm lpc "allineate -rigid -cost lpc" -out cap.tsv

    # Partial coverage and inverted contrast, 40 random draws from the factorial
    ffs_synthbench -suite allineate -parent na01.nii.gz na02.nii.gz -slab 1,0.5,0.25 \\
        -contrast none,invert -slab_offset -0.2,0,0.2 -n 40 -out slab.tsv

    # Nonlinear recovery: amplitude x spatial scale, random velocity fields, noise control
    ffs_synthbench -suite warp -parent na01.nii.gz -family svf,identity -amp 1,3,6 \\
        -scale 10,20,40 -arm hs "optiwarp -force hs" -arm syn "formwarp" -out warp.tsv

    # Mess it up: every nuisance mixed at random, an EPI mean against itself
    ffs_synthbench -preset epi_warp_mess -parent epi_mean.nii.gz -n 20 -out mess.tsv

    # Did a change help? Rerun an older table's cases with today's code, each case five times
    ffs_synthbench -against old.tsv -parent epi_mean.nii.gz -nudge 4 -out new.tsv

    # Motion along a real path, three independent readouts, slices timed one by one
    ffs_synthbench -suite moco -parent epi_08mm.nii.gz -trace motion.1D -nvol 40 \\
        -readout box,kspace,gauss -timing slice -out moco.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg

DEFAULT_ARMS = {
    "allineate": [("rigid", "allineate -rigid")],
    "warp": [("hs", "optiwarp -force hs"), ("demons", "optiwarp"), ("syn", "formwarp")],
    "moco": [("heptic", "moco")],
    "equivariance": [("rigid", "allineate -rigid")],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from fastfuncstuff.cli_utils import add_verbose_arg
    from fastfuncstuff.synth.suites import SUITES

    p = FfsArgumentParser(
        prog="ffs_synthbench",
        description=__doc__.split("\n\nUsage:")[0],
        epilog="Usage:" + __doc__.split("\n\nUsage:")[1],
    )
    from fastfuncstuff.synth.suites import PRESETS

    p.add_argument(
        "-suite",
        default=None,
        choices=sorted(SUITES),
        help="The suite (implied by -preset or -cases).",
    )
    p.add_argument(
        "-preset",
        default=None,
        choices=sorted(PRESETS),
        help="A tier's axis grid and arms: anat_rigid, anat_warp, epi_t1 (EPI-like "
        "source made from the T1), epi_t1_hard (plus oblique, partial FoV, "
        "histogram). The *_mess presets mix every nuisance at once, one image against "
        "itself, and need -n. Axis flags and -arm override it.",
    )
    p.add_argument(
        "-cases",
        default=None,
        metavar="TSV",
        help="Instead of drawing: rerun exactly the recipes (parent, axes, seed) of a "
        "results TSV, e.g. a regression set of past failures, with the -arm(s) given "
        "or each row's own arm.",
    )
    p.add_argument(
        "-against",
        default=None,
        metavar="OLD_TSV",
        help="Rerun the cases of an older results TSV (as -cases does), then say which were "
        "gained and lost. Run the old table with the old version of the code.",
    )
    p.add_argument(
        "-compare",
        nargs=2,
        default=None,
        metavar=("OLD_TSV", "NEW_TSV"),
        help="Only compare two results tables of the same cases; nothing is fitted.",
    )
    p.add_argument(
        "-nudge",
        type=int,
        default=0,
        metavar="N",
        help="allineate: fit every case N more times, from headers moved by a thousandth of a "
        "millimetre. A case whose fits disagree is a coin flip and counts for neither side. "
        "Costs N more fits a case.",
    )
    p.add_argument("-parent", nargs="+", default=[], metavar="NII",
                   help="Parent images (a sibling <stem>_brainmask/_mask is its brain "
                   "mask; else nonzero voxels of a stripped image; else automask).")  # fmt: skip
    p.add_argument("-pair", nargs=2, action="append", default=[], metavar=("BASE", "SOURCE"),
                   help="equivariance: a real pair from one session (a T1 and an EPI mean; a "
                   "4-D source is averaged). Repeatable.")  # fmt: skip
    p.add_argument("-arm", nargs=2, action="append", metavar=("NAME", "CMD"),
                   help="A configuration to run on every case: NAME and the tool's command "
                   "line without inputs and outputs, e.g. -arm lpc 'allineate -rigid -cost "
                   "lpc'. Repeatable; all arms see identical pairs. Default: allineate: "
                   "'allineate -rigid'; warp: optiwarp -force hs, optiwarp, formwarp.")  # fmt: skip
    g = p.add_argument_group("Perturbation axes (comma-separated values; runs are their factorial)")
    seen: set[str] = set()
    for axes in SUITES.values():
        for name, ax in axes.items():
            if name in seen:
                continue
            seen.add(name)
            others = [s for s, a in SUITES.items() if name in a]
            g.add_argument(f"-{name}", default=None, metavar="V,...",
                           help=f"{ax.help} [{'/'.join(others)}; default "
                           f"{','.join(str(v) for v in ax.default)}]")  # fmt: skip
    p.add_argument("-n", type=int, default=None,
                   help="Draw N cases per parent from the factorial instead of running all of it.")  # fmt: skip
    p.add_argument("-paired", action="store_true",
                   help="Seed a case by its geometry alone: the same move or warp under every "
                   "noise, contrast and bias level, so levels compare like with like.")  # fmt: skip
    p.add_argument("-repeats", type=int, default=1,
                   help="Independent draws (transform direction, noise) per case.")  # fmt: skip
    p.add_argument(
        "-seed", type=int, default=0, help="Base seed; a case's own seed derives from its recipe."
    )
    p.add_argument(
        "-out", default=None, help="Results TSV (one row per case and arm). Default: stdout."
    )
    p.add_argument("-save_cases", default=None, metavar="DIR",
                   help="Write each pair (base, source, truth, recipe) to DIR.")  # fmt: skip
    p.add_argument("-replay", default=None, metavar="TSV",
                   help="Instead of a sweep: rebuild the worst cases of a results TSV from their "
                   "recipes (give the same -parent/-pair), refit them and draw panels.")  # fmt: skip
    p.add_argument("-worst", type=int, default=3, help="-replay: cases per arm to draw.")
    p.add_argument("-figures", default=None, metavar="DIR",
                   help="-replay: where the panels go [default: beside the TSV].")  # fmt: skip
    p.add_argument("-ok_mm", type=float, default=0.5,
                   help="allineate: a fit is right when its 95th-percentile error is below this.")  # fmt: skip
    add_device_arg(p)
    add_verbose_arg(p)
    return p.parse_args(argv)


def _axis_values(args, suite: str) -> dict[str, list]:
    from fastfuncstuff.synth.suites import PRESETS, SUITES

    preset = PRESETS[args.preset][1] if args.preset else {}
    out = {}
    for name, ax in SUITES[suite].items():
        raw = getattr(args, name)
        if raw is None and name in preset:
            raw = ",".join(preset[name])
        vals = ax.default if raw is None else [v.strip() for v in str(raw).split(",") if v.strip()]
        out[name] = [ax.kind(v) for v in vals]
    return out


def _arms(args) -> list[tuple[str, str, str]]:
    """(name, tool, tool args)."""
    from fastfuncstuff.synth.suites import PRESETS, TOOLS

    arms = args.arm or (PRESETS[args.preset][2] if args.preset else DEFAULT_ARMS[args.suite])
    out = []
    for name, cmd in arms:
        tool, _, rest = cmd.strip().partition(" ")
        tool = tool.removeprefix("ffs_")
        if tool not in TOOLS[args.suite]:
            raise SystemExit(f"-arm {name}: {tool!r} is not a tool of the {args.suite} suite")
        out.append((name, tool, rest))
    return out


def _save_case(root: Path, tag: str, pair, recipe: dict) -> None:
    from fastfuncstuff.processing.io import save_image

    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    save_image(pair.base.cpu(), d / "base.nii.gz", header_info=pair.base_header)
    save_image(pair.source.cpu(), d / "source.nii.gz", header_info=pair.source_header)
    save_image(pair.mask.float(), d / "mask.nii.gz", header_info=pair.base_header)
    if isinstance(pair.truth, np.ndarray):
        np.savetxt(d / "truth_ijk.txt", pair.truth.reshape(-1, 4), fmt="%.10f")
    elif pair.truth is not None:  # equivariance: the truth is the arm's baseline fit
        np.save(d / "truth_field.npy", pair.truth.numpy())
    (d / "recipe.json").write_text(json.dumps(recipe, indent=1, default=str))


def _summary(rows: list[dict], axes: dict[str, list], suite: str, ok_mm: float) -> str:
    varying = [k for k, v in axes.items() if len(v) > 1]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    lines = []

    def stats(sub: list[dict]) -> str:
        good = [r for r in sub if not r.get("error")]
        nerr = len(sub) - len(good)
        tail = f"  crashed {nerr}" if nerr else ""
        if not good:
            return f"n={len(sub):3d}{tail}"
        if suite != "warp":
            e = np.array([r["err_p95_mm"] for r in good])
            ok = np.mean(e <= ok_mm)
            return (f"n={len(sub):3d}  right {100 * ok:5.1f}%  median p95 {np.median(e):7.3f} mm"
                    f"  worst {e.max():8.2f} mm  {np.median([r['seconds'] for r in good]):5.1f} s{tail}")  # fmt: skip
        epe = np.array([r["epe_mean_mm"] for r in good])
        rec = np.array([r["recovered"] for r in good], dtype=float)
        slope = np.array([r["slope"] for r in good], dtype=float)
        folds = sum(1 for r in good if r["folds"] > 0)
        rec_s = f"{np.nanmedian(rec):6.2f}" if np.isfinite(rec).any() else "     -"
        sl_s = f"{np.nanmedian(slope):5.2f}" if np.isfinite(slope).any() else "    -"
        return (f"n={len(sub):3d}  EPE {np.median(epe):6.3f} mm  recovered {rec_s}  slope {sl_s}"
                f"  folding cases {folds}  {np.median([r['seconds'] for r in good]):5.1f} s{tail}")  # fmt: skip

    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        lines.append(f"{arm:>10s}  {stats(sub)}")
        for k in varying:
            for v in dict.fromkeys(axes[k]):
                part = [r for r in sub if r[k] == v]
                if part:
                    lines.append(f"{'':>10s}    {k}={v!s:<8} {stats(part)}")
    return "\n".join(lines)


def _replay(args, parents, device) -> int:
    """Draw the worst ``-worst`` rows per arm of a results TSV: every case is rebuilt from
    its recipe (parent checksum, axis values, seed), so nothing big had to be kept."""
    from fastfuncstuff.synth import compare, figures
    from fastfuncstuff.synth.suites import BUILDERS, PAIRED, SUITES, baseline, run_arm

    with open(args.replay, newline="") as f:
        rows = [
            r
            for r in compare.first_fits(list(csv.DictReader(f, delimiter="\t")))
            if not r.get("error")
        ]
    rows = [r for r in rows if r["suite"] == args.suite]
    by_sha = {par.sha: par for par in parents}
    key = "epe_mean_mm" if args.suite == "warp" else "err_p95_mm"
    out = Path(args.figures) if args.figures else Path(args.replay).with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = sorted((r for r in rows if r["arm"] == arm), key=lambda r: -float(r[key]))
        for r in mine[: args.worst]:
            par = by_sha.get(r["parent_sha"])
            if par is None:
                print(f"skip {r['parent']}: not among -parent/-pair", file=sys.stderr)
                continue
            params = {k: ax.kind(r[k]) if r.get(k, "") != "" else ax.default[0]
                      for k, ax in SUITES[args.suite].items()}  # fmt: skip
            seed = int(r["seed"])
            tool = r["tool"].removeprefix("ffs_")
            pair = BUILDERS[args.suite](par, params, seed, device)
            truth = baseline(par, tool, r["args"], device)[0] if args.suite in PAIRED else None
            keep: dict = {}
            metrics, _ = run_arm(args.suite, tool, r["args"], pair, device, truth=truth, keep=keep)
            items = [f"{k}={params[k]}" for k in params]
            axes_txt = "\n".join("  ".join(items[i : i + 6]) for i in range(0, len(items), 6))
            tag = f"{arm}_{par.name}_{seed:08x}"
            if args.suite == "warp":
                title = (f"{arm}: {r['args'] or tool}   {par.name}\n{axes_txt}\n"
                         f"EPE {metrics['epe_mean_mm']:.2f} mm, recovered {metrics['recovered']:.2f}")  # fmt: skip
                figures.render_warp(out / f"{tag}.png", title, pair.base.cpu(), pair.source.cpu(),
                                    keep["estimate"], pair.truth, pair.mask, pair.base_grid)  # fmt: skip
            else:
                est, true, start = (
                    figures.pull_matrix(pair.source, pair.source_grid, pair.base_grid, m)
                    for m in (keep["estimate"], pair.truth, pair.start)
                )
                title = (f"{arm}: {r['args']}   {par.name}\n{axes_txt}\n"
                         f"error p95 {metrics['err_p95_mm']:.2f} mm (start {metrics['start_p95_mm']:.1f} mm)")  # fmt: skip
                figures.render_linear(out / f"{tag}.png", title, pair.base.cpu(), est, true, start,
                                      pair.mask)  # fmt: skip
            print(out / f"{tag}.png", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    from tqdm import tqdm

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.synth.parents import load_parent
    from fastfuncstuff.synth.score import linear_error_mm, mask_points
    from fastfuncstuff.synth.suites import (
        BUILDERS,
        GENERATOR_VERSION,
        MAX_FACTORIAL,
        METRICS,
        PAIRED,
        SUITES,
        RealPair,
        baseline,
        case_seed,
        draw_cases,
        nudged,
        run_arm,
        seed_params,
    )
    from fastfuncstuff.tool_versions import TOOL_VERSIONS
    from fastfuncstuff.utils import REGISTRATION_TF32

    args = parse_args(argv)
    from fastfuncstuff.synth import compare
    from fastfuncstuff.synth.suites import PRESETS

    if args.compare:
        print(compare.report(*(compare.read_rows(p) for p in args.compare), args.ok_mm))
        return 0
    if args.against:
        if args.cases:
            raise SystemExit("-against reruns its own cases: give it or -cases, not both")
        args.cases = args.against
    case_rows: list[dict] = []
    if args.cases:
        case_rows = compare.first_fits(compare.read_rows(args.cases))
        if not case_rows:
            raise SystemExit(f"-cases {args.cases}: no rows")
        args.suite = args.suite or case_rows[0]["suite"]
    if args.preset:
        suite = PRESETS[args.preset][0]
        if args.suite and args.suite != suite:
            raise SystemExit(f"-preset {args.preset} is a {suite} preset, not {args.suite}")
        args.suite = suite
    if not args.suite:
        raise SystemExit("give -suite, -preset or -cases")
    if args.nudge and args.suite != "allineate":
        raise SystemExit("-nudge moves the source's header: it is for the allineate suite")
    device = setup_device(args.device, tf32=REGISTRATION_TF32)
    axes = _axis_values(args, args.suite)
    arms = _arms(args)
    if args.suite in PAIRED:
        if not args.pair:
            raise SystemExit(f"-suite {args.suite} takes real pairs: -pair BASE SOURCE")
        parents = [RealPair(load_parent(b), load_parent(s)) for b, s in args.pair]
    else:
        if not args.parent:
            raise SystemExit(f"-suite {args.suite} needs -parent")
        parents = [load_parent(p) for p in args.parent]
    if args.replay:
        if args.suite == "moco":
            raise SystemExit("-replay draws no panels for moco; rerun rows with -cases")
        return _replay(args, parents, device)
    baselines: dict = {}  # (pair, arm) -> (matrix, how far it moved from the headers, mm)
    plan = []
    row_arm: dict[int, tuple[str, str, str]] = {}
    if case_rows:
        by_sha = {par.sha: par for par in parents}
        if args.arm:  # the given arms run on every case once, however many arms had it
            case_rows = list({compare.case_key(r): r for r in case_rows}.values())
        for r in case_rows:
            par = by_sha.get(r["parent_sha"])
            if par is None:
                print(f"-cases: skip {r['parent']}: not among -parent", file=sys.stderr)
                continue
            params = {k: ax.kind(r[k]) if k in r and r[k] != "" else ax.default[0]
                      for k, ax in SUITES[args.suite].items()}  # fmt: skip
            if not args.arm:
                row_arm[len(plan)] = (r["arm"], r["tool"].removeprefix("ffs_"), r["args"])
            plan.append((par, params, int(r["seed"])))
    else:
        total = math.prod(len(v) for v in axes.values())
        if args.n is None and total > MAX_FACTORIAL:
            raise SystemExit(f"{total:,} combinations per parent: give -n to draw some of them")
        for i, par in enumerate(parents):
            # A mess is learnt from its spread: every parent draws its own mix. The other
            # sweeps give all parents the same cases, so parents compare.
            mix = i if (args.preset or "").endswith("_mess") else 0
            for params in draw_cases(axes, args.n, args.seed + 1000 * mix):
                for rep in range(args.repeats):
                    key = seed_params(args.suite, params, args.paired)
                    plan.append((par, params, case_seed(par.sha, key, args.seed + rep)))

    out = open(args.out, "w", newline="") if args.out else sys.stdout  # noqa: SIM115
    writer = None
    rows: list[dict] = []
    save_root = Path(args.save_cases) if args.save_cases else None
    n_fits = len(plan) * (1 if row_arm else len(arms)) * (args.nudge + 1)
    bar = tqdm(total=n_fits, desc="ffs_synthbench", leave=True,
               disable=n_fits < 2 or args.verb < 1, file=sys.stderr)  # fmt: skip
    t_all = time.monotonic()
    try:
        for i, (par, params, seed) in enumerate(plan):
            recipe = {"suite": args.suite, "parent": par.name, "parent_sha": par.sha,
                      "generator": GENERATOR_VERSION, "seed": seed, **params}  # fmt: skip
            pair = BUILDERS[args.suite](par, params, seed, device)
            if save_root is not None:
                _save_case(save_root, f"{par.name}_{seed:08x}", pair, recipe)
            fits = [(*arm, k) for arm in ([row_arm[i]] if i in row_arm else arms)
                    for k in range(args.nudge + 1)]  # fmt: skip
            for name, tool, targs, k in fits:
                row = {**recipe, "arm": name, "tool": f"ffs_{tool}",
                       "tool_version": TOOL_VERSIONS.get(f"ffs_{tool}", ""), "args": targs,
                       "nudge": k}  # fmt: skip
                try:
                    truth = None
                    if args.suite in PAIRED:
                        key = (par.name, name)
                        if key not in baselines:
                            m0, p0 = baseline(par, tool, targs, device)
                            moved = linear_error_mm(
                                m0, p0.start, p0.source_grid, mask_points(p0.mask)
                            )
                            baselines[key] = (m0, float(moved.mean()))
                        truth = baselines[key][0]
                        row["baseline_from_header_mm"] = round(baselines[key][1], 4)
                    seen = nudged(pair, k, seed) if k else pair
                    metrics, dt = run_arm(args.suite, tool, targs, seen, device, truth=truth)
                    row.update(seconds=round(dt, 3), error="", **metrics)
                except Exception as exc:  # a crash is a blind spot too: record it, go on
                    row.update(seconds=float("nan"), error=f"{type(exc).__name__}: {exc}"[:300])
                rows.append(row)
                if writer is None:  # fixed columns: a crash row has no metrics to name them
                    cols = [*recipe, "arm", "tool", "tool_version", "args", "nudge", "seconds", "error",
                            *METRICS[args.suite]]  # fmt: skip
                    writer = csv.DictWriter(out, fieldnames=cols, delimiter="\t", restval="")
                    writer.writeheader()
                writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) and math.isfinite(v) else v)
                                 for k, v in row.items()})  # fmt: skip
                out.flush()
                bar.update(1)
    finally:
        bar.close()
        if out is not sys.stdout:
            out.close()
    if args.verb >= 1 and rows:
        print(f"\n{len(plan)} cases x {len(arms)} arms in {time.monotonic() - t_all:.0f} s on {device}",
              file=sys.stderr)  # fmt: skip
        print(_summary(rows, axes, args.suite, args.ok_mm), file=sys.stderr)
        if args.nudge:
            print(f"\nOver {args.nudge + 1} fits of each case:", file=sys.stderr)
            print(compare.steadiness(rows, args.ok_mm), file=sys.stderr)
    if args.against and rows:
        print(compare.report(compare.read_rows(args.against), rows, args.ok_mm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
