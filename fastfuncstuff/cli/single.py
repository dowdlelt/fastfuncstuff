"""ffs_single: single-trial betas in one call (HRF per voxel, GLMdenoise, fractional ridge).

ffs_hrfopt -> ffs_denoise -> ffs_ridge, run in one process on one data set, with
GLMsingle's recipe as the defaults: the 20-curve HRF library chosen per voxel by
in-sample R² of the single-trial fit; noise components from voxels the on-off model does
not explain (threshold learned from the data); the component count by cross-validated
single-trial betas; a ridge fraction per voxel, rescaled to the unregularized betas.

Outputs are each stage's own, under ``{prefix}_hrfopt``, ``{prefix}_denoise`` and
``{prefix}_ridge`` (the final betas: ``{prefix}_ridge_single_trial_betas``), plus
``{prefix}_timings.json`` with each stage's wall time. Each stage is the standalone tool,
so its options and outputs are documented there (``ffs_ridge -help``).

Any other flag is passed to every stage that has it, so the design stays the same in
all three: ``-round_durations 0`` or ``-event_ignore fixation`` reaches ffs_hrfopt,
ffs_denoise and ffs_ridge alike. ``-hrfopt_opts``, ``-denoise_opts`` and ``-ridge_opts``
take a quoted string of flags for one stage only. Flags given either way come after
ffs_single's own choices for that stage, so they override them.

Example:
    ffs_single -input run1.nii.gz run2.nii.gz -events run1_events.tsv run2_events.tsv \\
        -prefix out/sub01
    ffs_single -input run*.nii.gz -events run*_events.tsv -prefix out/sub01 \\
        -round_durations 0 -event_ignore fixation -ridge_opts '-mask brain.nii.gz'
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg, option_string_value

STAGES = {
    "hrfopt": "fastfuncstuff.cli.hrfopt",
    "denoise": "fastfuncstuff.cli.denoise",
    "ridge": "fastfuncstuff.cli.ridge",
}
# The flags that chain the stages together; passing one through would cut the chain.
RESERVED = {"-input", "-events", "-prefix", "-hrf_opt", "-denoise"}


def create_parser() -> FfsArgumentParser:
    # No abbreviations: a stage's flag that is a prefix of one of ours would be eaten.
    p = FfsArgumentParser(
        prog="ffs_single",
        description=__doc__.split("\n\n")[0],
        epilog="\n\n".join(__doc__.split("\n\n")[2:]),
        allow_abbrev=False,
    )
    p.add_argument("-input", nargs="+", required=True, help="fMRI runs (NIfTI), one per run.")
    p.add_argument("-events", nargs="+", required=True, help="BIDS *_events.tsv, one per run.")
    p.add_argument("-prefix", required=True, help="Output prefix (a directory part is created).")
    p.add_argument("-tr", type=float, help="Repetition time (s); default: from the header.")
    p.add_argument(
        "-polort", type=int, help="Legendre drift order for every run (default: per run)."
    )
    p.add_argument("-mask", help="Brain mask (default: none, as GLMsingle).")
    p.add_argument(
        "-do_scale",
        action="store_true",
        help="Scale each run to percent signal change (default: fit the data as given).",
    )
    p.add_argument(
        "-cv_metric",
        default="sse",
        choices=["sse", "cod", "corr", "corr2"],
        help="Cross-validation score for the PC count and the ridge fraction (default:"
        " sse, GLMsingle's).",
    )
    p.add_argument(
        "-max_comps", type=int, default=10, help="Most noise components tried (default: 10)."
    )
    p.add_argument("-pcstop", type=float, default=1.05, help="ffs_denoise -pcstop (default: 1.05).")
    add_device_arg(p)
    for stage in STAGES:
        option_string_value(
            p.add_argument(
                f"-{stage}_opts",
                default=None,
                metavar="'OPTS'",
                help=f"Extra ffs_{stage} flags, as one quoted string, for that stage only.",
            )
        )
    return p  # fmt: skip


def _stage_parsers() -> dict[str, argparse.ArgumentParser]:
    import importlib

    parsers = {}
    for stage, module in STAGES.items():
        parser = importlib.import_module(module).create_parser()
        parser._ffs_apply_spelling_aliases()  # both spellings of every flag
        parsers[stage] = parser
    return parsers


def _is_flag(parser: argparse.ArgumentParser, token: str) -> bool:
    return token.startswith("-") and not parser._negative_number_matcher.match(token)


def route_extra_flags(
    extras: list[str], parsers: dict[str, argparse.ArgumentParser]
) -> dict[str, list[str]]:
    """Split flags ffs_single does not own into per-stage argv lists.

    A flag goes to every stage whose parser has it (either spelling), with as many
    values as that parser's action takes. A flag no stage has, or one that wires the
    stages together, is an error rather than something silently dropped.
    """
    out: dict[str, list[str]] = {stage: [] for stage in parsers}
    any_parser = next(iter(parsers.values()))
    i = 0
    while i < len(extras):
        token = extras[i]
        if not _is_flag(any_parser, token):
            raise SystemExit(f"ffs_single: unexpected value {token!r} (no flag before it)")
        flag, _, inline = token.partition("=")
        owners = [s for s, p in parsers.items() if flag in p._option_string_actions]
        if not owners:
            raise SystemExit(
                f"ffs_single: {flag} is not a flag of ffs_hrfopt, ffs_denoise or ffs_ridge"
            )
        action = parsers[owners[0]]._option_string_actions[flag]
        if any(o in RESERVED for o in action.option_strings) or flag in RESERVED:
            raise SystemExit(f"ffs_single: {flag} is set by ffs_single itself")
        j = i + 1
        if not inline:
            nargs = action.nargs
            if nargs is None:
                nargs = 1
            if isinstance(nargs, int):
                j = i + 1 + nargs
            else:  # ?, *, +: everything up to the next flag
                while j < len(extras) and not _is_flag(any_parser, extras[j]):
                    j += 1
                    if nargs == "?":
                        break
        group = extras[i:j]
        for stage in owners:
            out[stage] += group
        i = j
    return out


def _stage(module: str, argv: list[str]) -> float:
    """Run one ffs tool's main() in this process; its wall seconds."""
    import importlib

    import torch

    mod = importlib.import_module(module)
    saved = sys.argv
    sys.argv = [module.rsplit(".", 1)[-1], *argv]
    t = time.perf_counter()
    try:
        mod.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise SystemExit(f"ffs_single: {module} failed (exit {e.code})") from None
    finally:
        sys.argv = saved
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t


def main(argv: list[str] | None = None) -> None:
    args, extras = create_parser().parse_known_args(argv)
    # Checked before anything runs: an unexpanded pattern (fish has no {01..12})
    # reaches here as one literal name and otherwise shows up only as a count mismatch.
    missing = [f for f in [*args.input, *args.events] if not Path(f.split("[")[0]).exists()]
    if missing:
        raise SystemExit(
            "ffs_single: no such file: "
            + " ".join(missing)
            + (
                "\n  (a shell pattern that was not expanded?)"
                if any("{" in f or "*" in f for f in missing)
                else ""
            )
        )
    if len(args.input) != len(args.events):
        raise SystemExit(f"ffs_single: {len(args.input)} runs but {len(args.events)} events files")
    parsers = _stage_parsers()
    passed = route_extra_flags(extras, parsers)
    for stage in STAGES:
        own = shlex.split(getattr(args, f"{stage}_opts") or "")
        bad = sorted(t.partition("=")[0] for t in own if t.partition("=")[0] in RESERVED)
        if bad:
            raise SystemExit(f"ffs_single: {' '.join(bad)} is set by ffs_single itself")
        passed[stage] += own
        if passed[stage]:
            print(f"ffs_single: ffs_{stage} also gets: {shlex.join(passed[stage])}")
    Path(args.prefix).parent.mkdir(parents=True, exist_ok=True)
    common = ["-input", *args.input, "-events", *args.events]
    for flag, val in (
        ("-device", args.device),
        ("-tr", args.tr),
        ("-polort", args.polort),
        ("-mask", args.mask),
    ):
        if val is not None:
            common += [flag, str(val)]
    if args.do_scale:
        common.append("-do_scale")
    hp, dp, rp = (f"{args.prefix}_{s}" for s in ("hrfopt", "denoise", "ridge"))
    t0 = time.perf_counter()
    times = {
        "hrfopt": _stage("fastfuncstuff.cli.hrfopt", [*common, "-prefix", hp, "-hrf_mode", "library",
                                                       "-select", "full", "-single_trials",
                                                       *passed["hrfopt"]]),
        "denoise": _stage("fastfuncstuff.cli.denoise", [*common, "-prefix", dp, "-single_trials",
                                                         "-hrf_opt", hp, "-cv_metric", args.cv_metric,
                                                         "-pcstop", str(args.pcstop),
                                                         "-max_comps", str(args.max_comps),
                                                         "-brainthresh", "99", "0.1",
                                                         *passed["denoise"]]),
        "ridge": _stage("fastfuncstuff.cli.ridge", [*common, "-prefix", rp, "-single_trials",
                                                     "-cv_metric", args.cv_metric, "-hrf_opt", hp,
                                                     "-denoise", dp, "-autoscale",
                                                     *passed["ridge"]]),
    }  # fmt: skip
    times["total"] = time.perf_counter() - t0
    Path(f"{args.prefix}_timings.json").write_text(json.dumps(times, indent=1))
    print(
        "ffs_single: "
        + ", ".join(f"{k} {v:.1f} s" for k, v in times.items())
        + f"\n  final betas: {rp}_single_trial_betas.nii.gz"
    )


if __name__ == "__main__":
    main()
