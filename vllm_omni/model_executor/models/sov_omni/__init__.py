# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SOV-Omni-1-Mini (Whisper large-v3-turbo + SwiGLU projector + Gemma 4 31B)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.model_executor.models.sov_omni.pipeline import (
    SOV_OMNI_PIPELINE,
    resolve_ultravox_pipeline,
)

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import (
        SovOmniForConditionalGeneration,
    )

__all__ = [
    "SOV_OMNI_PIPELINE",
    "SovOmniForConditionalGeneration",
    "resolve_ultravox_pipeline",
]


def __getattr__(name: str) -> object:
    if name == "SovOmniForConditionalGeneration":
        from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import (
            SovOmniForConditionalGeneration,
        )

        return SovOmniForConditionalGeneration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
