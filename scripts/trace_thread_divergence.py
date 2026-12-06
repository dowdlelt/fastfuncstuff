"""Find the first function whose output moves with the CPU thread count.

Runs an ffs CLI with every function of the named modules wrapped: each call records a
digest of its tensor inputs and outputs. Run once per thread count, then compare:

    python scripts/trace_thread_divergence.py record -threads 1 -out t1.jsonl \
        -modules fastfuncstuff.processing.segment -- ffs_segment -input ... -device cpu,1
    python scripts/trace_thread_divergence.py record -threads 2 -out t2.jsonl ... -device cpu,2
    python scripts/trace_thread_divergence.py compare t1.jsonl t2.jsonl

compare walks both call sequences in order and reports the first call whose inputs match
and whose outputs do not: that function (or something it calls that is not wrapped) is
where the thread count gets in. Wrap the module that holds it and re-record to narrow.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import inspect
import json
import os
import sys
from pathlib import Path


def _digest(obj, torch) -> list[str]:
    """Digests of every tensor in obj (nested tuples/lists/dicts), in order."""
    out: list[str] = []

    def walk(x):
        if isinstance(x, torch.Tensor):
            t = x.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            t = t.contiguous()
            if t.is_complex():
                t = torch.view_as_real(t)
            if t.dtype == torch.bfloat16:
                t = t.float()
            h = hashlib.blake2b(t.numpy().tobytes(), digest_size=8).hexdigest()
            out.append(f"{tuple(t.shape)}:{h}")
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(x[k])
        elif isinstance(x, float):
            out.append(repr(x))

    walk(obj)
    return out


def record(args: argparse.Namespace) -> int:
    n = str(args.threads)
    for k in ("FFS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = n
    import torch

    torch.set_num_threads(args.threads)
    log = open(args.out, "w")
    counts: dict[str, int] = {}
    depth = [0]

    def wrap(name, fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            if depth[0] >= args.max_depth:
                return fn(*a, **kw)
            i = counts[name] = counts.get(name, 0) + 1
            if i > args.max_calls:
                return fn(*a, **kw)
            log.write(
                json.dumps(
                    {"e": "in", "f": name, "i": i, "d": depth[0], "h": _digest((a, kw), torch)}
                )
                + "\n"
            )
            depth[0] += 1
            try:
                res = fn(*a, **kw)
            finally:
                depth[0] -= 1
            log.write(
                json.dumps({"e": "out", "f": name, "i": i, "d": depth[0], "h": _digest(res, torch)})
                + "\n"
            )
            return res

        inner.__wrapped_by_trace__ = True
        return inner

    originals = {}
    for modname in args.modules:
        mod = importlib.import_module(modname)
        for attr, fn in list(vars(mod).items()):
            if (
                inspect.isfunction(fn)
                and fn.__module__ == modname
                and not getattr(fn, "__wrapped_by_trace__", False)
            ):
                originals[fn] = wrap(f"{modname.rsplit('.', 1)[-1]}.{attr}", fn)
                setattr(mod, attr, originals[fn])
    # `from x import f` copies: patch them wherever ffs modules hold the same object
    for m in list(sys.modules.values()):
        if m is None or not getattr(m, "__name__", "").startswith("fastfuncstuff"):
            continue
        for attr, val in list(vars(m).items()):
            if inspect.isfunction(val) and val in originals:
                setattr(m, attr, originals[val])

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    from importlib.metadata import entry_points

    ep = next(e for e in entry_points(group="console_scripts") if e.name == cmd[0])
    sys.argv = cmd
    main = ep.load()
    # entry points imported after patching still see wrapped module globals
    for m in list(sys.modules.values()):
        if m is None or not getattr(m, "__name__", "").startswith("fastfuncstuff"):
            continue
        for attr, val in list(vars(m).items()):
            if inspect.isfunction(val) and val in originals:
                setattr(m, attr, originals[val])
    try:
        rc = main()
    finally:
        log.close()
    return int(rc or 0)


def compare(args: argparse.Namespace) -> int:
    """Report the first event of run A whose twin in run B differs.

    Events are matched by (entry/exit, function, call number), not position: helpers that
    run only above one thread (lane pools) add calls of their own without shifting any
    other function's count. A differing ``out`` whose ``in`` matched: the leak is inside
    that call (in code that is not itself wrapped). A differing ``in``: the leak is in
    the caller's own code between the previous matching event and this call.
    """
    a = [json.loads(line) for line in open(args.a)]
    b = {(r["e"], r["f"], r["i"]): r for r in map(json.loads, open(args.b))}
    prev = None
    shown = 0
    for k, r in enumerate(a):
        s = b.get((r["e"], r["f"], r["i"]))
        if s is None:
            continue
        if r["h"] == s["h"]:
            prev = r
            continue
        where = "inside this call" if r["e"] == "out" else "in the caller, before this call"
        print(f"event {k}: {r['e']:3s} {r['f']} call {r['i']} depth {r['d']} differs -> leak {where}")
        if prev:
            print(f"  previous matching event: {prev['e']} {prev['f']} call {prev['i']}")
        bad = [j for j, (x, y) in enumerate(zip(r["h"], s["h"], strict=False)) if x != y]
        print(f"  tensors differing: {bad[:10]} of {len(r['h'])}: {[r['h'][j] for j in bad[:3]]}")
        shown += 1
        if shown >= args.n:
            break
    if not shown:
        print("no differing event")
    print(f"events: {len(a)} vs {len(b)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("-threads", type=int, required=True)
    r.add_argument("-out", type=Path, required=True)
    r.add_argument("-modules", nargs="+", required=True)
    r.add_argument(
        "-max_calls", type=int, default=200, help="per function; later calls run unwrapped"
    )
    r.add_argument("-max_depth", type=int, default=99, help="skip calls nested deeper than this")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("-n", type=int, default=5, help="leaks to list")
    args = p.parse_args()
    return record(args) if args.mode == "record" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
