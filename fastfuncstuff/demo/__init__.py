"""ffs_demo: the benchmark checks run live on public data, told as a showcase."""


def all_checks() -> dict:
    """The bench's checks and the demo's own (stories the bench does not score yet)."""
    from ..benchmark.checks import CHECKS
    from .firstlevel import FirstLevelCheck

    return {**CHECKS, FirstLevelCheck.name: FirstLevelCheck}
