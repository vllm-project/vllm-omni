# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the shared Realtime detectors."""

from vllm_omni.engine.realtime.turn_detection import (
    SEMANTIC_VAD_CANDIDATE_SILENCE_MS,
    SEMANTIC_VAD_COMPLETION_THRESHOLD,
    SEMANTIC_VAD_MAX_SILENCE_MS,
    PendingTurnDetectionUpdate,
    SemanticDecision,
    SemanticTurnDetector,
    SemanticVADUnavailableError,
    ServerTurnDetector,
    ServerVADUnavailableError,
    SileroVADBackendProvider,
    SmartTurnBackendProvider,
    TurnDetectionConfig,
    TurnDetectionResult,
    TurnDetectionSegment,
    TurnDetector,
    apply_turn_detection_result,
    configured_realtime_turn_detection,
    normalize_turn_detection_session_payload,
    validate_realtime_turn_detection,
)

__all__ = [
    "PendingTurnDetectionUpdate",
    "SEMANTIC_VAD_CANDIDATE_SILENCE_MS",
    "SEMANTIC_VAD_COMPLETION_THRESHOLD",
    "SEMANTIC_VAD_MAX_SILENCE_MS",
    "SemanticDecision",
    "SemanticTurnDetector",
    "SemanticVADUnavailableError",
    "ServerTurnDetector",
    "ServerVADUnavailableError",
    "SileroVADBackendProvider",
    "SmartTurnBackendProvider",
    "TurnDetectionConfig",
    "TurnDetectionResult",
    "TurnDetectionSegment",
    "TurnDetector",
    "apply_turn_detection_result",
    "configured_realtime_turn_detection",
    "normalize_turn_detection_session_payload",
    "validate_realtime_turn_detection",
]
