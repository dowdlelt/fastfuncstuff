"""CLI for managing the fastfuncstuff warm runtime (``ffs_daemon``).

Commands:
    ffs_daemon start     Start the daemon in the background
    ffs_daemon stop      Stop the running fork server
    ffs_daemon restart   Restart the daemon (picks up code edits)
    ffs_daemon status    Show daemon PID, uptime, and requests served
    ffs_daemon env       Print shell exports (``eval "$(ffs_daemon env)"``)
    ffs_daemon run       Run the daemon in the foreground
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import tempfile

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.daemon import (
    DEFAULT_IDLE_TIMEOUT,
    default_socket_path,
    query_daemon,
    serve,
    start_background,
    stop_daemon,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = FfsArgumentParser(
        prog="ffs_daemon",
        description=(
            "Keep Python dependencies warm for ffs_* commands. On macOS, start "
            "enables automatic discovery of warm workers (macOS beta) in this installation. "
            "Other POSIX systems use a fork server with FFS_DAEMON=1. "
            "Set FFS_DAEMON=0 to bypass either backend."
        ),
        epilog=(
            "Examples:\n"
            "  # Start for an interactive shell:\n"
            "  ffs_daemon start\n"
            '  eval "$(ffs_daemon env)"  # optional on macOS\n'
            "\n"
            "  # Scoped daemon inside a bash script (exits cleanly with the script):\n"
            '  eval "$(ffs_daemon start -scoped)"\n'
            '  trap "ffs_daemon stop >/dev/null 2>&1 || true" EXIT\n'
            "\n"
            "  # Check status / stop:\n"
            "  ffs_daemon status\n"
            "  ffs_daemon stop\n"
        ),
        formatter_class=FfsHelpFormatter,
    )
    parser.add_argument(
        "action",
        choices=["start", "stop", "restart", "status", "env", "run", "_serve"],
        help="Daemon lifecycle command (start, stop, restart, status, env, run).",
    )
    parser.add_argument(
        "-socket",
        default=None,
        metavar="PATH",
        help="Unix domain socket path (default: $FFS_DAEMON_SOCK or per-user runtime path).",
    )
    parser.add_argument(
        "-scoped",
        action="store_true",
        help="With start: allocate a private socket path and print shell exports "
        "(FFS_DAEMON=1, FFS_DAEMON_SOCK, FFS_DAEMON_PID) for eval.",
    )
    parser.add_argument(
        "-idle_timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT,
        metavar="SECONDS",
        help="Auto-exit after this many idle seconds with no active jobs (0 = never).",
    )
    parser.add_argument(
        "-ready_fd",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def _resolve_target_socket(args: argparse.Namespace) -> str:
    if args.socket:
        return args.socket
    env_sock = os.environ.get("FFS_DAEMON_SOCK", "").strip()
    if env_sock:
        return env_sock
    return default_socket_path()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.action == "_serve":
        return serve(
            args.socket,
            idle_timeout=args.idle_timeout,
            ready_fd=args.ready_fd,
        )

    if args.action == "run":
        sock = _resolve_target_socket(args)
        print(f"ffs_daemon listening at {sock} (pid {os.getpid()})", flush=True)
        return serve(sock, idle_timeout=args.idle_timeout)

    if args.action == "start":
        if args.scoped and not args.socket:
            d = tempfile.mkdtemp(
                prefix="ffs_daemon_scoped_", dir="/tmp" if sys.platform == "darwin" else None
            )
            os.chmod(d, 0o700)
            sock = os.path.join(d, "daemon.sock")
        else:
            sock = _resolve_target_socket(args)
        info = start_background(sock, idle_timeout=args.idle_timeout)
        if args.scoped:
            print("export FFS_DAEMON=1")
            print(f"export FFS_DAEMON_SOCK={shlex.quote(info['socket'])}")
            print(f"export FFS_DAEMON_PID={info['pid']}")
        else:
            print(
                f"ffs_daemon running (pid {info['pid']}, {info['preloaded']} modules preloaded, "
                f"socket {info['socket']})"
            )
            if sys.platform == "darwin" and sock == default_socket_path():
                print("Available automatically to commands in this installation.")
            else:
                print('Enable in this shell with: eval "$(ffs_daemon env)"')
        return 0

    if args.action == "stop":
        sock = _resolve_target_socket(args)
        if stop_daemon(sock):
            print(f"ffs_daemon stopped ({sock})")
            return 0
        print(f"ffs_daemon is not running ({sock})")
        return 0

    if args.action == "restart":
        sock = _resolve_target_socket(args)
        stop_daemon(sock)
        info = start_background(sock, idle_timeout=args.idle_timeout)
        print(
            f"ffs_daemon restarted (pid {info['pid']}, {info['preloaded']} modules preloaded, "
            f"socket {info['socket']})"
        )
        return 0

    if args.action == "status":
        sock = _resolve_target_socket(args)
        info = query_daemon("status", sock_path=sock)
        if info is None:
            print(f"ffs_daemon is not running ({sock})")
            return 1
        print(
            f"ffs_daemon running: pid={info['pid']} uptime={info['uptime_s']:.1f}s "
            f"requests={info['requests']} active={info['active_children']} "
            f"preloaded={info['preloaded']} socket={info['socket']}"
        )
        if info.get("backend") == "persistent":
            print(
                f"backend=persistent (macOS beta) workers={info['workers']} idle={info['idle']} "
                f"queued={info['queued']} single_use={info.get('single_use', 0)} "
                f"recycled={info['recycled']} "
                f"worker_rss={info['worker_rss'] / 1024**2:.0f} MiB (last reported)"
            )
        return 0

    if args.action == "env":
        sock = _resolve_target_socket(args)
        print("export FFS_DAEMON=1")
        print(f"export FFS_DAEMON_SOCK={shlex.quote(sock)}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
