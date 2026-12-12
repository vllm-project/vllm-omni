# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.

"""SparkStreamer-H3: chunk-causal streaming audio-video diffusion over MiniMax-H3."""

from .config import SparkStreamerConfig
from .pipeline import SparkARPipeline, SparkStreamerH3Pipeline
from .quantization import register_sparkstreamer_quantization

register_sparkstreamer_quantization()

__all__ = [
    "SparkARPipeline",
    "SparkStreamerConfig",
    "SparkStreamerH3Pipeline",
    "register_sparkstreamer_quantization",
]
