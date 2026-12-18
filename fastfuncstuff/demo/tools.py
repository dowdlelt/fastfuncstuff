"""What this machine has: reference packages on PATH, the compute device, the codecs.

The demo runs a comparison only when its reference is here; ``work -doctor`` can ask the
same questions. Each package is found by one executable that only it ships, so a stray
copy of a common name (``gzip``) cannot stand in for a whole package.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

TPM_URL = "https://raw.githubusercontent.com/spm/spm/main/tpm/TPM.nii"


@dataclass(frozen=True)
class Package:
    key: str  # what items.yaml names in ``needs``
    label: str
    probe: str  # an executable only this package ships ('' = found another way)
    role: str  # one phrase: what it is the reference for

    def path(self) -> str | None:
        if self.key == "spm":
            return spm_dir()
        if self.key == "nordic":
            return nordic_dir()
        if self.key == "niimath":  # the bench's own lookup: $FFS_BENCH_NIIMATH, then PATH
            from ..benchmark.arms import NIIMATH

            return NIIMATH.path()
        if self.key == "fireants":
            spec = importlib.util.find_spec("fireants")
            return spec.origin if spec is not None else None
        return shutil.which(self.probe)


PACKAGES = (
    Package("afni", "AFNI", "3dvolreg", "3dvolreg, align_epi_anat.py, 3dClustSim, 3dNwarpApply"),
    Package("fsl", "FSL", "mcflirt", "mcflirt, MELODIC, topup"),
    Package("ants", "ANTs", "antsRegistration", "SyN"),
    Package("niimath", "niimath", "niimath", "a fast C implementation of common steps"),
    Package("matlab", "MATLAB", "matlab", "SPM, NORDIC, GLMsingle"),
    Package("spm", "SPM", "", "unified segmentation"),
    Package("nordic", "NIFTI_NORDIC", "", "NORDIC denoising"),
    Package("fireants", "FireANTs", "", "GPU SyN"),
    Package("pigz", "pigz", "pigz", "parallel gzip"),
    Package("zstd", "zstd", "zstd", "Zstandard"),
)
BY_KEY = {p.key: p for p in PACKAGES}


def spm_dir() -> str | None:
    """SPM's folder ($FFS_SPM_DIR) when MATLAB is here to run it."""
    from ..benchmark.checks.segment import MATLAB, SPM_DIR

    matlab = os.environ.get("FFS_MATLAB", MATLAB)
    if not (shutil.which(matlab) or Path(matlab).is_file()):
        return None
    return str(SPM_DIR) if (SPM_DIR / "spm.m").is_file() else None


def nordic_dir() -> str | None:
    """The NIFTI_NORDIC toolbox when MATLAB is here to run it."""
    from ..benchmark.checks.nordic import MATLAB, NORDIC_TOOLBOX

    matlab = os.environ.get("FFS_MATLAB", MATLAB)
    if not (shutil.which(matlab) or Path(matlab).is_file()):
        return None
    return str(NORDIC_TOOLBOX) if (NORDIC_TOOLBOX / "NIFTI_NORDIC.m").is_file() else None


def available() -> dict[str, str | None]:
    return {p.key: p.path() for p in PACKAGES}


def tpm_path(cache: Path) -> Path | None:
    """SPM's tissue priors: $FFS_TPM, SPM's own copy, or one this demo downloaded."""
    if env := os.environ.get("FFS_TPM"):
        return Path(env)
    if (d := spm_dir()) and (p := Path(d) / "tpm" / "TPM.nii").is_file():
        return p
    p = cache / "spm_tpm" / "TPM.nii"
    return p if p.is_file() else None


def fetch_tpm(cache: Path) -> Path:
    from ..benchmark.fetch import download

    p = cache / "spm_tpm" / "TPM.nii"
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + ".part")
    download(TPM_URL, part)
    part.replace(p)
    return p


def device_summary(spec: str) -> tuple[str, str]:
    """``(device type, its name)``: the GPU's name, or the CPU model."""
    import torch

    from ..benchmark.arch import _get_cpu_model
    from ..cli_utils import parse_device_arg

    dev = parse_device_arg(spec)[0]
    if dev.type == "cuda":
        return "cuda", torch.cuda.get_device_name(dev)
    if dev.type == "mps":
        return "mps", f"Apple GPU (Metal) on {_get_cpu_model()}"
    return "cpu", f"{_get_cpu_model()}, {os.cpu_count()} threads"
