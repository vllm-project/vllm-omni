# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the Realtime API."""

from vllm_omni.entrypoints.openai.realtime.turn.serving import TurnRealtimeHandler as OpenAIRealtimeHandler
from vllm_omni.entrypoints.openai.realtime.turn.serving import reject_realtime_websocket

__all__ = ["OpenAIRealtimeHandler", "reject_realtime_websocket"]
