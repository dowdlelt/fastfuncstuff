"""Run one ffs tool on a pretend smaller GPU, and log each memory plan against its real peak.

    python scripts/memory_audit.py 6 plan.json ffs_reml -input run.nii.gz ... -device cuda

The first argument is the card's size in GB: PyTorch is capped there and the free memory the
planners read is reduced to match, so what would fail on that card fails here. The JSON holds
one record per chunk decision (operation, caller, chunk, planned bytes, peak bytes until the
next decision) and the tool's total. With ``-device cpu`` the peaks are host RAM.

Two questions it answers (2026-12-21): which estimate is wrong, and whether a tool's *output*
depends on free memory. Run a tool at two sizes and compare the files: that is how the
in-flight copy in ffs_nordic was found.
"""

import atexit
import functools
import importlib
import json
import sys
import threading
import time
import traceback
from importlib.metadata import entry_points

import psutil
import torch

import fastfuncstuff.memory as M


def main() -> None:
    cap, log, tool = float(sys.argv[1]) * 2**30, sys.argv[2], sys.argv[3]
    argv = sys.argv[3:]
    cuda = torch.cuda.is_available() and "cuda" in " ".join(argv)
    if cuda:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
        driver_info = torch.cuda.mem_get_info

        def capped_info(device=None):
            free, _ = driver_info(device)
            return max(0, min(free, int(cap) - torch.cuda.memory_reserved())), int(cap)

        torch.cuda.mem_get_info = capped_info

    process = psutil.Process()
    rss = [process.memory_info().rss]

    def sample() -> None:
        while True:
            rss[0] = max(rss[0], process.memory_info().rss)
            time.sleep(0.02)

    threading.Thread(target=sample, daemon=True).start()
    records: list[dict] = []
    current: dict = {}
    formula = ["", 0.0]  # the bytes_per_* that answered last, and what it said

    def close() -> None:
        if not current:
            return
        if cuda:
            torch.cuda.synchronize()
        now = torch.cuda.max_memory_allocated() if cuda else rss[0]
        records.append({**current, "peak": now - current["base"]})
        current.clear()

    def begin(op: str, chunk: int, scale: int = 1) -> None:
        close()
        frame = sys._getframe(2)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        else:
            rss[0] = process.memory_info().rss
        current.update(
            op=op, where=f"{frame.f_code.co_filename.split('fastfuncstuff/')[-1]}:{frame.f_lineno}",
            chunk=chunk, formula=formula[0], plan=int(formula[1] * chunk * scale),
            base=torch.cuda.memory_allocated() if cuda else rss[0],
        )  # fmt: skip

    def noting(name, fn):
        @functools.wraps(fn)
        def wrapped(*a, **k):
            out = fn(*a, **k)
            formula[:] = [name, out]
            return out

        return wrapped

    def planning(name, fn):
        @functools.wraps(fn)
        def wrapped(*a, **k):
            formula[:] = ["", 0.0]
            out = fn(*a, **k)
            begin(k.get("operation", name), int(out) if isinstance(out, (int, float)) else 0,
                  2 if k.get("use_double") else 1)  # fmt: skip
            return out

        return wrapped

    for name in dir(M):
        if name.startswith("bytes_per_"):
            setattr(M, name, noting(name, getattr(M, name)))
    planners = (
        "_chunk",
        "_batch",
        "_batch_size",
        "chunk_size",
        "chunk_estimator",
        "plan_nordic_llr_memory",
    )
    for name in dir(M):
        if name.endswith(planners) and callable(getattr(M, name)) and not name.startswith("_"):
            setattr(M, name, planning(name, getattr(M, name)))

    error: list[str | None] = [None]

    def save() -> None:
        close()
        used = torch.cuda.max_memory_reserved() if cuda else rss[0]
        with open(log, "w") as f:
            json.dump(
                {"tool": tool, "cap": cap, "error": error[0], "total": used, "plans": records}, f
            )
        print(
            f"memory_audit: {tool} used {used / 2**30:.1f} GB"
            + (f", {error[0]}" if error[0] else "")
        )
        for r in sorted(records, key=lambda r: -r["peak"])[:5]:
            print(
                f"  {r['op']} ({r['where']}): planned {r['plan'] / 2**30:.2f}, peak {r['peak'] / 2**30:.2f} GB"
            )

    atexit.register(save)
    (entry,) = entry_points(group="console_scripts", name=tool)
    sys.argv = argv
    try:
        getattr(importlib.import_module(entry.module), entry.attr)()
    except Exception as exc:
        error[0] = f"{type(exc).__name__}: {str(exc)[:200]}"
        traceback.print_exc()


if __name__ == "__main__":
    main()
