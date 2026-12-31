# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SoulX-FlashHead Lite and Pro image- and speech-conditioned video generation."""

from vllm_omni.diffusion.models.flashhead.pipeline_flashhead import FlashHeadLitePipeline
from vllm_omni.diffusion.models.flashhead.pipeline_flashhead_pro import FlashHeadProPipeline

__all__ = ["FlashHeadLitePipeline", "FlashHeadProPipeline"]
