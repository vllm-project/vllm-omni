# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.realtime.connection import OpenAIFullDuplexConnection, TurnRealtimeConnection

__all__ = ["OpenAIFullDuplexConnection", "TurnRealtimeConnection"]


def __getattr__(name: str):
    """Load the SDK-based connection only when a turn client requests it."""
    if name in __all__:
        from vllm_omni.entrypoints.openai.realtime.connection import TurnRealtimeConnection

        return TurnRealtimeConnection
    raise AttributeError(name)
