"""Where does a tool's ordinary memory (RAM) peak, and how many copies of its input is that?

    python scripts/ram_audit.py out.json ffs_moco -input run.nii.gz -prefix x.nii.gz -device cpu

Samples the process's own memory every 10 ms with the innermost fastfuncstuff function on the
main thread, then prints each function that set a new high, in order. "Copies" is the peak
above start-up divided by the inputs' size as float32: 2 is one input plus one output held
whole, and anything well over that is a copy somebody forgot. The page cache does not count,
memory-mapped input does (it is reclaimable: ``file`` in the table).
"""

import json
import os
import sys
import threading
import time
from importlib.metadata import entry_points
from pathlib import Path

PAGE = os.sysconf("SC_PAGE_SIZE")


def usage() -> tuple[int, int]:
    """(anonymous, file-backed) resident bytes: the first is what the tool really holds."""
    f = Path("/proc/self/statm").read_text().split()
    return (int(f[1]) - int(f[2])) * PAGE, int(f[2]) * PAGE


def where(ident: int) -> str:
    frame, names = sys._current_frames().get(ident), []
    while frame is not None:
        if (
            "fastfuncstuff" in frame.f_code.co_filename
            and "ram_audit" not in frame.f_code.co_filename
        ):
            names.append(
                f"{Path(frame.f_code.co_filename).stem}.{frame.f_code.co_name}:{frame.f_lineno}"
            )
        frame = frame.f_back
    return " < ".join(names[:3])


def input_bytes(argv: list[str]) -> int:
    import nibabel as nib
    import numpy as np

    total = 0
    for a in argv:
        p = a.split("[")[0]
        if p.endswith((".nii", ".nii.gz", ".nii.zst")) and Path(p).exists():
            from fastfuncstuff.io.afni import load_nifti_header_only

            shape = load_nifti_header_only(p).shape
            total += int(np.prod(shape)) * 4 if len(shape) > 3 and shape[3] > 1 else 0
    del nib
    return total


def main() -> None:
    log, tool, argv = sys.argv[1], sys.argv[2], sys.argv[2:]
    size = input_bytes(argv[1:])
    (entry,) = entry_points(group="console_scripts", name=tool)
    run = entry.load()
    base, main_thread, high, trail, done = usage()[0], threading.main_thread().ident, [0], [], []
    t0 = time.perf_counter()

    def sample() -> None:
        while not done:
            anon, mapped = usage()
            if anon > high[0] * 1.02 + 2**20:
                high[0] = anon
                trail.append((time.perf_counter() - t0, anon - base, mapped, where(main_thread)))
            time.sleep(0.01)

    threading.Thread(target=sample, daemon=True).start()
    sys.argv = argv
    code = 0
    try:
        code = run() or 0
    except SystemExit as e:
        code = e.code or 0
    done.append(True)
    peak, copies = high[0] - base, (high[0] - base) / size if size else float("nan")
    last: dict[str, tuple] = {}
    for t, anon, mapped, at in trail:
        last[at] = (t, anon, mapped)
    print(
        f"\n=== {tool}: exit {code}, {time.perf_counter() - t0:.1f} s, input {size / 1e9:.2f} GB as float32, peak {peak / 1e9:.2f} GB = {copies:.1f} copies"
    )
    for at, (t, anon, mapped) in list(last.items())[-8:]:
        print(f"  {t:7.1f} s  {anon / 1e9:6.2f} GB  (file {mapped / 1e9:.2f})  {at}")
    Path(log).write_text(
        json.dumps(
            {
                "tool": tool,
                "argv": argv,
                "input": size,
                "peak": peak,
                "copies": copies,
                "seconds": time.perf_counter() - t0,
                "trail": trail,
            }
        )
    )


if __name__ == "__main__":
    main()
