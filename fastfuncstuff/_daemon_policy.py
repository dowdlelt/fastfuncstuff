"""macOS beta. Choose a worker lifetime by entry point, never by executable path.

A tool may return an interpreter to the pool only after review. New tools
consume their worker by default. See docs/daemon-macos.md for the review.
"""

from .daemon import SCRIPT_TO_MODULE


def _modules(names: str) -> frozenset[str]:
    return frozenset(SCRIPT_TO_MODULE["ffs_" + name] for name in names.split())


# Controllers need their own process, signal handling or subprocess environment.
# Completion inspects other entry points. Profiling needs a normal process.
COLD = _modules("autoproc benchmark completion demo design_spec profile util_config")

# No persistent input caches, interpreter-level hooks or global seeding found
# on the reviewed paths. The worker's health checks can still override reuse.
REUSABLE = _modules("""
    build_design info megre nwarp phase_unwrap phasedrift reml slicetime t2smap
    util_autobox util_automask util_b0fmap util_blur util_blursurf
    util_complex util_convert_medic util_cost util_eventcheck util_fwhm util_gmm
    util_localstat util_mp2rage_denoise util_noiseceiling util_outcount
    util_physio2bids util_resample util_shiftcorr util_spikehunt util_surf2layers
    util_surf2vox util_surfmask util_tcorr util_tproject util_updatedof util_warpqc
    z_pcpatch z_sauna
""")

# enable_determinism can exec Python, replacing the worker and losing its
# control socket. apply_selection_spec registers a process-exit callback.
_COLD_OPTIONS = {
    **dict.fromkeys(_modules("allineate formwarp optiwarp qwarp tunewarp"), "deterministic"),
    **dict.fromkeys(_modules("denoise hrfopt"), "selection_spec"),
}


def needs_cold(module: str, argv: list[str]) -> bool:
    if module in COLD:
        return True
    option = _COLD_OPTIONS.get(module)
    if option:
        # FfsArgumentParser accepts both separators and unambiguous prefixes.
        for arg in argv:
            if arg.startswith("-"):
                flag = arg.partition("=")[0].lstrip("-").replace("-", "_")
                if flag and option.startswith(flag):
                    return True
    return False
