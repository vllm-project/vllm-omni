# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the shared Realtime detectors."""

from vllm_omni.engine.realtime.vad import (
    SILERO_VAD_FILENAME,
    SILERO_VAD_MIN_THRESHOLD,
    SILERO_VAD_REPO_ID,
    SILERO_VAD_REVISION,
    SILERO_VAD_SHA256,
    FrameScoreRequest,
    FrameSteps,
    ServerVADUnavailableError,
    SileroStreamingVAD,
    SileroVADBackend,
    SileroVADBackendProvider,
    SileroVADConfig,
    SpeechDetectorBackend,
    StreamingVADResult,
    TorchSileroBackend,
    TurnScoreRequest,
    _SileroVADState,
    logger,
    run_frame_steps,
    score_frames,
)

__all__ = [
    "FrameScoreRequest",
    "FrameSteps",
    "SILERO_VAD_FILENAME",
    "SILERO_VAD_MIN_THRESHOLD",
    "SILERO_VAD_REPO_ID",
    "SILERO_VAD_REVISION",
    "SILERO_VAD_SHA256",
    "ServerVADUnavailableError",
    "SileroStreamingVAD",
    "SileroVADBackend",
    "SileroVADBackendProvider",
    "SileroVADConfig",
    "SpeechDetectorBackend",
    "StreamingVADResult",
    "TorchSileroBackend",
    "TurnScoreRequest",
    "_SileroVADState",
    "logger",
    "run_frame_steps",
    "score_frames",
]
