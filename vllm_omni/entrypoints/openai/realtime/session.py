# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compatibility names for turn-based Realtime session state."""

from vllm_omni.entrypoints.openai.realtime.turn.session import (
    ActiveResponse,
    HistoryLimitError,
    ResponseUsage,
    TurnSessionState,
    merge_session_config,
)

AudioFullDuplexSessionState = TurnSessionState
__all__ = [
    "ActiveResponse",
    "HistoryLimitError",
    "ResponseUsage",
    "AudioFullDuplexSessionState",
    "merge_session_config",
]
