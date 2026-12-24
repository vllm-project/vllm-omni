# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.entrypoints.openai.realtime.connection import (
    OpenAIFullDuplexConnection,
    TurnRealtimeConnection,
)

__all__ = ["OpenAIFullDuplexConnection", "TurnRealtimeConnection"]
