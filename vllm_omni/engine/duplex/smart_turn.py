# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the shared Realtime detectors."""

from vllm_omni.engine.realtime.smart_turn import (
    SMART_TURN_FILENAME,
    SMART_TURN_REPO_ID,
    SMART_TURN_REVISION,
    SMART_TURN_SAMPLE_RATE_HZ,
    SMART_TURN_SHA256,
    SMART_TURN_WINDOW_SAMPLES,
    SMART_TURN_WINDOW_SECONDS,
    SemanticVADUnavailableError,
    SmartTurnBackend,
    SmartTurnBackendProvider,
    logger,
    smart_turn_window,
)

__all__ = [
    "SMART_TURN_FILENAME",
    "SMART_TURN_REPO_ID",
    "SMART_TURN_REVISION",
    "SMART_TURN_SAMPLE_RATE_HZ",
    "SMART_TURN_SHA256",
    "SMART_TURN_WINDOW_SAMPLES",
    "SMART_TURN_WINDOW_SECONDS",
    "SemanticVADUnavailableError",
    "SmartTurnBackend",
    "SmartTurnBackendProvider",
    "logger",
    "smart_turn_window",
]
