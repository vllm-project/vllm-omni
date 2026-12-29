# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""SandAI MAGI-2 diffusion support: the Preview model and the released model."""

from __future__ import annotations

from typing import Any

_PREVIEW = ("Magi2Pipeline", "get_magi2_post_process_func")
_BASE = ("Magi2VideoPipeline", "get_magi2_video_post_process_func")

__all__ = [*_BASE, *_PREVIEW]


def __getattr__(name: str) -> Any:
    if name in _PREVIEW:
        from . import pipeline_magi2

        return getattr(pipeline_magi2, name)
    if name in _BASE:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
