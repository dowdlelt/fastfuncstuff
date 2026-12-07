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

Example:
    ffs_single -input run1.nii.gz run2.nii.gz -events run1_events.tsv run2_events.tsv \\
        -prefix out/sub01
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser


def create_parser() -> FfsArgumentParser:
    p = FfsArgumentParser(prog="ffs_single", description=__doc__.split("\n\n")[0])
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
    p.add_argument(
        "-device", default="cuda", help="cuda, cuda,N, cpu, cpu,N or mps (default: cuda)."
    )
    return p  # fmt: skip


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
    args = create_parser().parse_args(argv)
    if len(args.input) != len(args.events):
        raise SystemExit(f"ffs_single: {len(args.input)} runs but {len(args.events)} events files")
    Path(args.prefix).parent.mkdir(parents=True, exist_ok=True)
    common = ["-input", *args.input, "-events", *args.events, "-device", args.device]
    for flag, val in (("-tr", args.tr), ("-polort", args.polort), ("-mask", args.mask)):
        if val is not None:
            common += [flag, str(val)]
    if args.do_scale:
        common.append("-do_scale")
    hp, dp, rp = (f"{args.prefix}_{s}" for s in ("hrfopt", "denoise", "ridge"))
    t0 = time.perf_counter()
    times = {
        "hrfopt": _stage("fastfuncstuff.cli.hrfopt", [*common, "-prefix", hp, "-hrf_mode", "library",
                                                       "-select", "full", "-single_trials"]),
        "denoise": _stage("fastfuncstuff.cli.denoise", [*common, "-prefix", dp, "-single_trials",
                                                         "-hrf_opt", hp, "-cv_metric", args.cv_metric,
                                                         "-pcstop", str(args.pcstop),
                                                         "-max_comps", str(args.max_comps),
                                                         "-brainthresh", "99", "0.1"]),
        "ridge": _stage("fastfuncstuff.cli.ridge", [*common, "-prefix", rp, "-single_trials",
                                                     "-cv_metric", args.cv_metric, "-hrf_opt", hp,
                                                     "-denoise", dp, "-autoscale"]),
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
