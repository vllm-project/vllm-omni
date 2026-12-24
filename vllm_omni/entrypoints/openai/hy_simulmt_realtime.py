# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the Realtime API."""

from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import (
    HySimulMTRealtimeConnection,
    handle_hy_simulmt_realtime,
    is_hy_simulmt_model,
)

__all__ = ["HySimulMTRealtimeConnection", "handle_hy_simulmt_realtime", "is_hy_simulmt_model"]
