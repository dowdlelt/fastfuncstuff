"""Extra reference tools ("arms") a check runs when the host has them.

A check keeps one main reference (3dvolreg for moco); arms add more tools judged the same
way, so a unit can answer "faster than whom, better than whom" against several. A host
without a tool skips its arm; installs can arrive one host at a time. Each tool is found
through its own environment variable first (``FFS_BENCH_NIIMATH=/path/to/niimath``), so a
non-interactive bench job does not depend on the shell's PATH, then through PATH.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache

from ..site_config import configured


@dataclass(frozen=True)
class ExternalTool:
    name: str  # arm name: metric suffix and timing side ref_<name>
    exe: str
    env_var: str

    def path(self) -> str | None:
        key = "niimath" if self.name == "niimath" else ""
        env = os.environ.get(self.env_var, "").strip() or (key and configured(key))
        if env:
            return env if os.access(env, os.X_OK) else None
        return shutil.which(self.exe)

    def version(self) -> str:
        p = self.path()
        return "" if p is None else _version(self.name, p)


@lru_cache(maxsize=16)
def _version(name: str, path: str) -> str:
    if name == "niimath":
        # first line of the bare usage text: "Chris Rorden's niimath version v1.0.20261016 ..."
        out = subprocess.run([path], capture_output=True, text=True, timeout=30)
        first = (out.stdout or out.stderr).splitlines()[:1]
        words = first[0].split() if first else []
        return next((w for w in words if w.startswith("v") and w[1:2].isdigit()), "")
    if name == "qwarp":
        out = subprocess.run([path, "-ver"], capture_output=True, text=True, timeout=30).stdout
        return out.split("version=")[-1].split()[0] if "version=" in out else ""
    if name in FSL_TOOLS:
        fsldir = os.environ.get("FSLDIR")
        try:
            return "FSL " + open(f"{fsldir}/etc/fslversion").read().split(":")[0].strip()
        except (OSError, TypeError):
            return "FSL ?"
    return ""


NIIMATH = ExternalTool("niimath", "niimath", "FFS_BENCH_NIIMATH")
MCFLIRT = ExternalTool("mcflirt", "mcflirt", "FFS_BENCH_MCFLIRT")
QWARP_PM = ExternalTool("qwarp", "3dQwarp", "FFS_BENCH_3DQWARP")
FSL_TOOLS = {"mcflirt", "flirt", "fnirt", "slicetimer"}


def available(*tools: ExternalTool) -> list[ExternalTool]:
    return [t for t in tools if t.path() is not None]
