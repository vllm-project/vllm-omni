# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""RightNowAI/duplex-v0 causal streaming audio encoder and turn controller."""

from vllm_omni.model_executor.models.duplex_v0.checkpoint import (
    DUPLEX_V0_REPO_ID,
    DUPLEX_V0_REVISION,
    AudioEncoderConfig,
    DuplexV0ControllerUnavailableError,
    ResolvedDuplexV0Artifacts,
    TurnControllerConfig,
    load_audio_encoder,
    load_turn_controller,
    read_duplex_v0_checkpoint,
    resolve_duplex_v0_artifacts,
)
from vllm_omni.model_executor.models.duplex_v0.runtime import (
    DuplexV0ControllerBackend,
    DuplexV0ControllerProvider,
    DuplexV0SessionState,
    TurnPrediction,
    pcm16_frame_to_float32,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import (
    ENCODER_OUT_DIM,
    FRAME_MS,
    FRAME_PCM16_BYTES,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TURN_LABELS,
    DuplexV0AudioEncoder,
    DuplexV0TurnController,
    TurnAction,
)

__all__ = [
    "AudioEncoderConfig",
    "DUPLEX_V0_REPO_ID",
    "DUPLEX_V0_REVISION",
    "DuplexV0AudioEncoder",
    "DuplexV0ControllerBackend",
    "DuplexV0ControllerProvider",
    "DuplexV0ControllerUnavailableError",
    "DuplexV0SessionState",
    "DuplexV0TurnController",
    "ENCODER_OUT_DIM",
    "FRAME_MS",
    "FRAME_PCM16_BYTES",
    "FRAME_SAMPLES",
    "ResolvedDuplexV0Artifacts",
    "SAMPLE_RATE_HZ",
    "TURN_LABELS",
    "TurnAction",
    "TurnControllerConfig",
    "TurnPrediction",
    "load_audio_encoder",
    "load_turn_controller",
    "pcm16_frame_to_float32",
    "read_duplex_v0_checkpoint",
    "resolve_duplex_v0_artifacts",
]
