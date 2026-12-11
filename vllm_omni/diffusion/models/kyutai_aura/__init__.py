# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kyutai AURA: speech-driven streaming talking-head video.

The pipeline and transformer exports load lazily, so that the config resolver
can import ``.config`` without the pipeline's dependencies, such as soxr and
PyAV.
"""

from __future__ import annotations

from typing import Any

from .config import KYUTAI_AURA_1_3B, KyutaiAuraConfig, resolve_kyutai_aura_config

__all__ = [
    "KYUTAI_AURA_1_3B",
    "KyutaiAuraConfig",
    "KyutaiAuraPipeline",
    "KyutaiAuraTransformer",
    "get_kyutai_aura_post_process_func",
    "resolve_kyutai_aura_config",
]


def __getattr__(name: str) -> Any:
    """Import and return a pipeline or transformer export on first access.

    Raises:
        AttributeError: ``name`` is not an export of this package.
    """
    if name in ("KyutaiAuraPipeline", "get_kyutai_aura_post_process_func"):
        from . import pipeline_kyutai_aura

        return getattr(pipeline_kyutai_aura, name)
    if name == "KyutaiAuraTransformer":
        from .transformer import KyutaiAuraTransformer

        return KyutaiAuraTransformer
    raise AttributeError(name)
