"""ffs_demo: see what fastfuncstuff does on this machine, against the tools you know.

Downloads a few public datasets (OpenNeuro runs at 3T and 7T, Mindboggle-101 heads from
OSF), runs the toolbox's benchmark comparisons on them with whatever reference packages are
installed (AFNI, FSL, ANTs, FireANTs, niimath, SPM, MATLAB NORDIC), prints every command as
it runs, and writes figures, movies and an index.html.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastfuncstuff import site_config
from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg


def build_parser() -> FfsArgumentParser:
    p = FfsArgumentParser(
        prog="ffs_demo",
        description=__doc__,
        formatter_class=FfsHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ffs_demo                       # everything this machine can run (~45-60 min)\n"
            "  ffs_demo -quick                # three comparisons and the codecs (~3-5 min)\n"
            "  ffs_demo -only moco allineate  # just these\n"
            "  ffs_demo -list                 # what it would run, and what is missing\n"
            "\n"
            "Every comparison is a benchmark check (fastfuncstuff/benchmark/checks): the same\n"
            "commands and judges the toolbox is validated with. Outputs are written\n"
            "uncompressed inside the clock for both sides, then compressed."
        ),
    )
    p.add_argument("-out", type=Path, default=None,
                   help="Folder for figures, movies, index.html and every output "
                        "(default ./ffs_demo_<date>).")  # fmt: skip
    p.add_argument("-cache", type=Path, default=None,
                   help="Where downloaded data is kept between runs "
                        "($FFS_DEMO_CACHE, default ~/.cache/ffs_demo; about 1.2 GB).")  # fmt: skip
    add_device_arg(p, default="auto")
    p.add_argument("-quick", action="store_true", help="Only the quick set.")
    p.add_argument("-only", nargs="+", metavar="NAME", default=None, help="Only these items.")
    p.add_argument("-list", action="store_true", help="Show the plan and exit.")
    p.add_argument("-no_warm", action="store_true",
                   help="Start every ffs tool cold, without the ffs_daemon fork server.")  # fmt: skip
    p.add_argument("-no_movies", action="store_true", help="Skip the movie re-runs.")
    p.add_argument("-no_compression", action="store_true", help="Skip the codec race.")
    p.add_argument("-redraw", type=Path, metavar="DIR", default=None,
                   help="Redraw the figures and index.html of a finished demo folder from its "
                        "results.json and outputs, running nothing.")  # fmt: skip
    return p


def redraw(out: Path) -> int:
    import json

    from fastfuncstuff.demo import figures, report, runner

    doc = json.loads((out / "results.json").read_text())
    by_name = {it.name: it for it in runner.load_items()[1]}
    results = [runner.ItemResult(**r) for r in doc["items"]]
    for r in results:
        if r.status == "done" and r.name in by_name:
            r.figures = [str(p) for p in figures.make(by_name[r.name], r, out)]
    if (out / "compression.json").exists():
        report.compression_figure(json.loads((out / "compression.json").read_text()), out)
    meta = doc.get("meta", {"device": "", "when": ""})
    report.speed_figure(results, out, meta["device"])
    runner.save_results(results, out)
    print(report.index_html(results, out, meta))
    return 0


def _device(spec: str) -> tuple[str, str]:
    """The spec handed to every ffs tool (``auto`` resolved here) and a display name."""
    from fastfuncstuff.demo.tools import device_summary

    kind, name = device_summary(spec)
    return (kind if spec in ("auto", "") else spec), f"{kind.upper()}: {name}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.redraw is not None:
        return redraw(args.redraw)
    from fastfuncstuff.demo import all_checks, runner, tools
    from fastfuncstuff.demo.runner import BOLD, DIM, GREEN, RESET, YELLOW, say

    datasets, items = runner.load_items()
    names = {it.name for it in items}
    if args.only:
        if bad := [n for n in args.only if n not in names]:
            say(f"unknown item(s): {', '.join(bad)}; choose from {', '.join(sorted(names))}")
            return 2
        items = [it for it in items if it.name in args.only]
    elif args.quick:
        items = [it for it in items if it.quick]

    site_config.apply_environment()
    device, device_name = _device(args.device)
    have = tools.available()
    say(f"{BOLD}fastfuncstuff demo{RESET}  {DIM}{device_name}{RESET}")
    say()
    say(f"{BOLD}Reference packages{RESET}")
    for pkg in tools.PACKAGES:
        found = have[pkg.key]
        mark = f"{GREEN}found{RESET}  " if found else f"{DIM}missing{RESET}"
        say(f"  {mark} {pkg.label:<10} {DIM}{pkg.role}{RESET}")
    say()
    say(f"{BOLD}Plan{RESET}")
    for it in items:
        missing = [n for n in it.needs if not have.get(n)]
        lacking = [n for n in it.requires if not have.get(n)]
        quotes = "times" if isinstance(it.bench_ref, list) else "time"
        how = "ffs and reference"
        if lacking:
            how = f"{YELLOW}skipped: needs {', '.join(lacking)}{RESET}"
        elif it.ffs_only or (missing and it.bench_ref):
            how = f"ffs only (reference {quotes} from the bench)"
        elif missing and not all_checks()[it.check].ffs_only_ok:
            how = f"{YELLOW}skipped: needs {', '.join(missing)}{RESET}"
        elif missing:
            how = "ffs only"
        say(f"  {it.name:<10} {it.title:<44} {DIM}{how}{RESET}")
    if not args.no_compression:
        say(
            f"  {'codecs':<10} {'Saving and loading a run':<44} {DIM}gzip, pigz, ISA-L, zstd{RESET}"
        )
    if args.list:
        return 0

    cache = args.cache or Path(
        site_config.configured("demo_cache") or Path.home() / ".cache" / "ffs_demo"
    )
    out = args.out or Path.cwd() / f"ffs_demo_{time.strftime('%Y%m%d_%H%M')}"
    # Absolute: the comparisons run in their own folders, where a relative path is another place.
    out, cache = Path(out).resolve(), Path(cache).resolve()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    say()
    say(f"{DIM}outputs in {out}; downloads cached in {cache}{RESET}")
    t0 = time.monotonic()
    results = runner.run_all(items, datasets, out, cache, device, warm=not args.no_warm,
                             movies=not args.no_movies)  # fmt: skip

    from fastfuncstuff.demo import report

    if not args.no_compression:
        say()
        say(f"{BOLD}[codecs] Saving and loading a run{RESET}")
        from fastfuncstuff.benchmark.fetch import fetch
        from fastfuncstuff.demo.compress import race

        hero = next(it for it in runner.load_items()[1] if it.name == "moco")
        paths, _ = fetch(runner.manifest_for(datasets, hero.dataset), hero.inputs[:1], cache)
        comp = race(paths[hero.inputs[0]], out)
        report.compression_figure(comp, out)

    from fastfuncstuff.benchmark.checks.base import ffs_version

    meta = {"device": device_name, "when": time.strftime("%Y-%m-%d %H:%M"),
            "version": ffs_version().get("ffs_sha", "")[:10], "have": {k: bool(v) for k, v in have.items()},
            "wall_s": time.monotonic() - t0}  # fmt: skip
    report.speed_figure(results, out, device_name)
    report.write_meta(out, meta)
    page = report.index_html(results, out, meta)
    say()
    done = [r for r in results if r.status == "done"]
    say(f"{BOLD}Done{RESET} in {(time.monotonic() - t0) / 60:.1f} min: {len(done)} of {len(results)} "
        f"comparisons. Open {BOLD}{page}{RESET}")  # fmt: skip
    return 0 if len(done) == len(results) or results == [] else 1


if __name__ == "__main__":
    sys.exit(main())
