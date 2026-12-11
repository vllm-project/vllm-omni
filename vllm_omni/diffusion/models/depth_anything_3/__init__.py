# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Depth Anything 3 multi-view depth and camera estimation.

Exports ``DepthAnything3Pipeline`` lazily, so the config resolver can import
``.checkpoints`` without the pipeline's dependencies.
"""

from __future__ import annotations

__all__ = ["DepthAnything3Pipeline"]


def __getattr__(name: str) -> object:
    """Import and return ``DepthAnything3Pipeline`` on first access.

    Raises:
        AttributeError: ``name`` is not an export of this package.
    """
    if name == "DepthAnything3Pipeline":
        from .pipeline_depth_anything_3 import DepthAnything3Pipeline

        return DepthAnything3Pipeline
    raise AttributeError(name)
