"""Run exported benchmark folders in order, with a live view of the entire queue."""

import argparse
import sqlite3
import sys
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg


def build_parser():
    p = FfsArgumentParser(prog="ffs_bigbench", description=__doc__)
    p.add_argument("folders", type=Path, nargs="+", help="Exported host sets, in execution order.")
    p.add_argument(
        "-checks", nargs="+", help="Only these checks, in this order within each folder."
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "-plan", action="store_true", help="Preview the queue and worker commands without writing."
    )
    mode.add_argument(
        "-watch", action="store_true", help="Follow an active run without launching workers."
    )
    add_device_arg(p)
    p.add_argument("-workers", type=int, help="CPU pool size (0 = automatic). GPUs use one worker.")
    p.add_argument("-threads", type=int, help="Threads per worker (CPU pool defaults to four).")
    p.add_argument(
        "-endless",
        action="store_true",
        help="For a queue too long to finish: every check gets about the same share of the time, "
        "instead of one check after another, and the disk stays level. Scores, times and "
        "versions are kept, files only for the first 3 units of each check. The reference "
        "store is not used. The submit folder is refreshed every 30 minutes. Stop with "
        "-until or Ctrl-C and start again any time.",
    )
    p.add_argument("-until", help="Stop claiming at local HH:MM or ISO date and time.")
    p.add_argument(
        "-max_units", type=int, help="Limit the whole queue for a short test, using one worker."
    )
    p.add_argument(
        "-sides",
        choices=["all", "ffs"],
        default="all",
        help="Skip slow references where supported with ffs.",
    )
    p.add_argument(
        "-cold",
        dest="warm",
        action="store_false",
        help="Start every ffs tool cold. By default each worker runs them through a private "
        "ffs_daemon (the intended usage), whatever FFS_DAEMON says.",
    )
    # the default since 2026-12-16; still accepted from older scripts
    p.add_argument("-warm", dest="warm", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(warm=True)
    p.add_argument(
        "-reset_running",
        action="store_true",
        help="Recover interrupted claims only after verifying all old workers exited.",
    )
    p.add_argument("-retry_failed", action="store_true", help="Retry previously failed units once.")
    p.add_argument(
        "-no_submit", action="store_true", help="Skip creating a sync folder after each host set."
    )
    return p


def main(argv=None):
    from fastfuncstuff.benchmark.bigbench import execute

    p = build_parser()
    args = p.parse_args(argv)
    try:
        return execute(args)
    except KeyboardInterrupt:
        if not args.watch:
            print(
                "Interrupted. Check that workers exited, then resume with -reset_running.",
                file=sys.stderr,
            )
        return 130
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
