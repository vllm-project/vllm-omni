# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Manifest and preflight metadata for unified checkpoint loading."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
]

if TYPE_CHECKING:
    from .reader import Preflight


def __getattr__(name: str) -> type[Preflight]:
    """Expose reader metadata without cycling through model-facing construction."""
    if name == "Preflight":
        from .reader import Preflight

        return Preflight
    raise AttributeError(name)
