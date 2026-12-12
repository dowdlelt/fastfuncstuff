"""Minimal PEP 562 lazy re-export helper for subpackage ``__init__.py`` files.

Kept dependency-free (stdlib only) so importing any submodule never pulls in
sibling modules' heavy dependencies (torch, scipy, matplotlib, nibabel).
"""

from __future__ import annotations

import importlib
from typing import Any


def lazy_getattr(
    package: str,
    namespace: dict[str, Any],
    lazy_map: dict[str, str],
    name: str,
) -> Any:
    """Resolve ``name`` from ``lazy_map`` on first access and cache in ``namespace``."""
    module_name = lazy_map.get(name)
    if module_name is None:
        raise AttributeError(f"module {package!r} has no attribute {name!r}")
    mod = importlib.import_module(module_name, package)
    value = getattr(mod, name)
    namespace[name] = value
    return value
