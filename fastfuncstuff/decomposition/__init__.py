"""Dimensionality reduction: PCA, FastICA, InfoMax ICA, ICASSO stability analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

# Eager re-exports pulled icasso (scipy.cluster.hierarchy, ~170 ms) into every
# tool touching decomposition.pca or decomposition.ica.
_LAZY: dict[str, str] = {
    "PCA": ".pca",
    "FastICA": ".ica",
    "InfoMaxICA": ".ica",
    "create_ica": ".ica",
    "icasso": ".icasso",
    "icasso_auto_select": ".icasso",
    "icasso_plot": ".icasso",
}

if TYPE_CHECKING:
    from fastfuncstuff.decomposition.ica import FastICA, InfoMaxICA, create_ica
    from fastfuncstuff.decomposition.icasso import icasso, icasso_auto_select, icasso_plot
    from fastfuncstuff.decomposition.pca import PCA

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
