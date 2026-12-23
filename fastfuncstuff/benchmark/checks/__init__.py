"""Benchmark checks: one tool, compared on identical frozen inputs, judged one or more ways.

A check declares what a dataset must offer (``needs``), how it draws units
(``sampling``), and how to run and score one unit. The worklist and runner do the rest.
"""

from __future__ import annotations

from .allineate import AllineateCheck
from .allineate_mni import AllineateMniCheck
from .base import Check, UnitResult
from .blipflip import BlipflipCheck
from .blur import BlurCheck
from .clustsim import ClustsimCheck
from .crossrun import CrossrunCheck, CrossrunWarpCheck
from .deconvolve import DeconvolveCheck
from .fc import FcCheck
from .fwhm import FwhmCheck
from .glmsingle import GlmsingleCheck
from .group import GroupCheck, GroupClustsimCheck
from .localacf import LocalAcfCheck
from .locomoco import LocomocoCheck
from .melodic import MelodicCheck
from .micare import MicareCheck
from .moco import MocoCheck
from .nordic import NordicCheck, NordicMagCheck
from .nwarp import NwarpCheck
from .outcount import OutcountCheck
from .physio import PhysioCheck
from .pyrf import PyrfCheck
from .qwarp import QwarpCheck
from .reml import RemlCheck
from .segment import SegmentCheck
from .slicetime import SlicetimeCheck
from .thread_sweep import NOT_SWEEPABLE, sweep_check
from .tproject import TprojectCheck
from .warp_mni import WarpMniCheck
from .warp_pair import WarpPairCheck

CHECKS: dict[str, type[Check]] = {
    c.name: c
    for c in (
        MocoCheck,
        SlicetimeCheck,
        BlipflipCheck,
        RemlCheck,
        PhysioCheck,
        QwarpCheck,
        AllineateCheck,
        AllineateMniCheck,
        CrossrunCheck,
        CrossrunWarpCheck,
        NordicCheck,
        NordicMagCheck,
        FcCheck,
        SegmentCheck,
        WarpPairCheck,
        WarpMniCheck,
        LocomocoCheck,
        MelodicCheck,
        MicareCheck,
        FwhmCheck,
        ClustsimCheck,
        LocalAcfCheck,
        NwarpCheck,
        DeconvolveCheck,
        GroupCheck,
        GroupClustsimCheck,
        TprojectCheck,
        OutcountCheck,
        BlurCheck,
        GlmsingleCheck,
        PyrfCheck,
    )
}

# <check>_threads: the same units swept over CPU thread counts (thread_sweep.py).
CHECKS |= {
    f"{n}_threads": sweep_check(c) for n, c in list(CHECKS.items()) if n not in NOT_SWEEPABLE
}

__all__ = ["CHECKS", "Check", "UnitResult"]
