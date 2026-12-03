"""Single-run ICA recipes: the three choices that set what ``ffs_ica`` keeps.

A recipe fixes (1) the voxel variance normalisation, (2) the effective sample size the
order evidence is scaled by, and (3) the order rule for ``-num_comps auto``. Adding a
variant is one entry in :data:`RECIPES`; ``ffs_ica -recipe NAME`` then offers it.
Explicit ``-varnorm_rank``, ``-smoothness_fwhm`` and ``-num_comps`` modes override the
recipe. Concatenated and tensorial ICA do not use recipes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IcaRecipe:
    name: str
    #: noise rank R and |z| threshold of the voxel divisor; ``None`` rank = total SD
    varnorm_rank: int | None
    varnorm_keep_z: float | None
    #: "resels" (V / (2.5 * RESELS), MELODIC's) or "acf" (ffs's ACF smoothness estimate)
    sample_size: str
    #: order rule for -num_comps auto: "pica" (MELODIC's reading) or "auto" (Laplace + MP)
    order: str
    summary: str


def _recipes() -> dict[str, IcaRecipe]:
    from fastfuncstuff.decomposition.varnorm import THRESHOLD_KEEP_Z, THRESHOLD_SIGNAL_RANK

    return {
        "melodic": IcaRecipe(
            name="melodic",
            varnorm_rank=THRESHOLD_SIGNAL_RANK,
            varnorm_keep_z=THRESHOLD_KEEP_Z,
            sample_size="resels",
            order="pica",
            summary="FSL MELODIC 3.15, reconstructed from its outputs: same divisor, sample "
            "size and order rule (order within 10% of MELODIC's on every run tested)",
        ),
        "ffs": IcaRecipe(
            name="ffs",
            varnorm_rank=None,
            varnorm_keep_z=None,
            sample_size="acf",
            order="auto",
            summary="total-SD normalisation, ACF smoothness and Laplace evidence under a "
            "Marchenko-Pastur ceiling (the earlier default)",
        ),
    }


RECIPE_NAMES = ("melodic", "ffs")
DEFAULT_RECIPE = "melodic"


def get_recipe(name: str | None) -> IcaRecipe:
    recipes = _recipes()
    key = DEFAULT_RECIPE if name is None else str(name)
    if key not in recipes:
        raise ValueError(f"unknown ICA recipe {name!r}; choose from {', '.join(recipes)}")
    return recipes[key]
