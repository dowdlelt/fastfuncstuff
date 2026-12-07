"""``work -watch``: progress bars over one or more running benchmark worklists.

Read-only: it polls each ``worklist.sqlite`` and never writes, so it can sit beside the
shell scripts that do the running (or on atlas01, over a synced folder). It prints the
``-progress`` table of each worklist once, then one bar per check that still has work, and
a one-line summary as each check finishes."""

from __future__ import annotations

import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .worklist import progress_of

WORKLIST = "worklist.sqlite"


def find_worklists(paths: list[Path]) -> dict[str, Path]:
    """Label -> worklist for each path: a worklist file, a bench root holding one, or a
    folder of roots (a hostsets folder: every child with a worklist)."""
    found: dict[str, Path] = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            found[p.parent.name] = p
        elif (p / WORKLIST).is_file():
            found[p.name] = p / WORKLIST
        else:
            for q in sorted(p.glob(f"*/{WORKLIST}")):
                found[q.parent.name] = q
    return found


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return db


def _top_errors(db: sqlite3.Connection, check: str, n: int = 2) -> str:
    rows = db.execute(
        "SELECT error FROM units WHERE check_name=? AND status='failed'", (check,)
    ).fetchall()
    first = Counter((r["error"] or "?").strip().splitlines()[-1][:70] for r in rows)
    return "; ".join(f"{k} (x{v})" if v > 1 else k for k, v in first.most_common(n))


class Watch:
    """The state between polls: a bar per (worklist, check) with work left at first sight."""

    def __init__(self, paths: list[Path], out=None):
        self.paths = paths
        self.out = out if out is not None else sys.stderr
        self.bars: dict[tuple[str, str], Any] = {}
        self.started: dict[tuple[str, str], float] = {}
        self.finished: set[tuple[str, str]] = set()
        self.seen: set[str] = set()

    def _bar(self, key: tuple[str, str], total: int):
        from tqdm import tqdm

        label, check = key
        bar = tqdm(
            total=total,
            desc=f"{label:<18.18} {check:<11.11}",
            position=len(self.bars),
            leave=True,
            dynamic_ncols=True,
            file=self.out,
            bar_format="{desc} {bar} {n_fmt:>4}/{total_fmt:<4}",
        )
        self._status(bar, "")
        self.bars[key] = bar
        self.started[key] = time.time()
        return bar

    @staticmethod
    def _status(bar, text: str) -> None:
        # In the format, not set_postfix: tqdm prefixes a postfix with ", "
        bar.bar_format = "{desc} {bar} {n_fmt:>4}/{total_fmt:<4}  " + text.replace("{", "{{")
        bar.refresh()

    def _write(self, line: str) -> None:
        from tqdm import tqdm

        tqdm.write(line, file=self.out)

    def tick(self, now: float | None = None) -> list[str]:
        """Poll every worklist once; returns the summaries of checks that just finished."""
        from .work import _hms, format_progress

        now = time.time() if now is None else now
        done_lines: list[str] = []
        polled = []
        for label, path in find_worklists(self.paths).items():
            try:
                db = _connect(path)
                polled.append((label, db, progress_of(db, now)))
            except sqlite3.Error:
                continue  # mid-write or not yet created: next poll
            if label not in self.seen:  # first sight, before any bar: what it holds
                self.seen.add(label)
                self._write(f"== {label}  ({path.parent})\n{format_progress(polled[-1][2])}\n")
        for label, db, rows in polled:
            try:
                workers = max(1, sum(r["running"] for r in rows))
                for r in rows:
                    key = (label, r["check"])
                    left = r["pending"] + r["running"]
                    if key in self.finished or (key not in self.bars and not left):
                        continue
                    total = left + r["done"] + r["failed"] + r["excluded"]
                    bar = self.bars.get(key) or self._bar(key, total)
                    bar.total = total
                    bar.n = total - left
                    if left:
                        eta = r["pending"] * r["median_s"] / workers if r["median_s"] else None
                        bits = [f"run {r['running']}"]
                        if r["failed"]:
                            bits.append(f"fail {r['failed']}")
                        bits.append(f"median {_hms(r['median_s'])}")
                        if r["pending"]:
                            bits.append(f"eta {_hms(eta)}")
                        old = r["oldest_running_s"]
                        if old and r["median_s"] and old > 5 * r["median_s"]:
                            bits.append(f"slow unit {_hms(old)}")
                        self._status(bar, " · ".join(bits))
                        continue
                    self.finished.add(key)
                    self._status(bar, f"done in {_hms(now - self.started[key])}")
                    line = (
                        f"✓ {label}/{r['check']}: {r['done']} done, {r['failed']} failed, "
                        f"{r['excluded']} excluded · median {_hms(r['median_s'])}"
                    )
                    if r["failed"]:
                        line += f"\n    failures: {_top_errors(db, r['check'])}"
                    done_lines.append(line)
                    self._write(line)
            finally:
                db.close()
        return done_lines

    def idle(self) -> bool:
        return bool(self.bars) and len(self.finished) == len(self.bars)

    def close(self) -> None:
        for bar in self.bars.values():
            bar.close()


def watch(paths: list[Path], interval: float = 10.0) -> int:
    """Poll until every check with work has finished (or Ctrl-C)."""
    w = Watch(paths)
    if not find_worklists(paths):
        print(f"no {WORKLIST} under {', '.join(map(str, paths))}", file=sys.stderr)
        return 1
    try:
        while True:
            w.tick()
            if w.idle() or (w.seen and not w.bars):
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        w.close()
    if w.seen and not w.bars:
        print("nothing left to run", file=sys.stderr)
    return 0
