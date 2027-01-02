# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified Loader factory; concrete construction is imported only when requested."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..interfaces import StartupContext
from .manifest import (
    ExpectedManifest,
    FinalEntry,
    FinalManifest,
    ManifestEntry,
    WriteGroup,
)

__all__ = [
    "ExpectedManifest",
    "FinalEntry",
    "FinalManifest",
    "ManifestEntry",
    "WriteGroup",
    "Preflight",
    "create_loader",
]

if TYPE_CHECKING:
    from .loader import UnifiedLoader
    from .reader import Preflight


def __getattr__(name: str) -> type[Preflight]:
    """Expose reader metadata without cycling through model-facing construction."""
    if name == "Preflight":
        from .reader import Preflight

        return Preflight
    raise AttributeError(name)


def create_loader(ctx: StartupContext) -> UnifiedLoader:
    """Return a resource-free Loader; build_structure owns construction resources."""
    from .loader import UnifiedLoader

    return UnifiedLoader(ctx)
