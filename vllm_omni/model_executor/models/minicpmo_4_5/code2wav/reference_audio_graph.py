# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact-shape graph adapters for speaker and S3 reference-audio features."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from copy import copy, deepcopy
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.logger import init_logger

from ..config import read_bool_flag, stage_connector_extra
from ..encoder_cuda_graph import EncoderCudaGraph

if TYPE_CHECKING:
    from s3tokenizer.model_v2 import S3TokenizerV2

    from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_torch import CampplusTorch


logger = init_logger(__name__)


def _fp16_encoder(module: torch.nn.Module, config: VllmConfig) -> torch.nn.Module | None:
    if not read_bool_flag(stage_connector_extra(config), "token2wav_cuda_fp16_reference_encoders", False):
        return None
    param = next(module.parameters(), None)
    if param is None or not param.is_cuda or torch.version.hip is not None:
        return None
    encoder = deepcopy(module).half()
    logger.info("MiniCPM-o CUDA reference encoder %s uses FP16 weights", type(module).__name__)
    return encoder


def _graph_config(vllm_config: VllmConfig) -> VllmConfig:
    # Code2Wav is a generation stage, so its model config need not carry
    # multimodal limits. Supply defaults without mutating the shared config.
    config = copy(vllm_config)
    config.model_config = copy(config.model_config)
    if config.model_config.multimodal_config is None:
        config.model_config.multimodal_config = MultiModalConfig()
    return config


def _precision_policy() -> tuple[bool, ...]:
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.enabled,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
    )


def _weak_callback(owner: object, method_name: str) -> Callable[..., torch.Tensor]:
    """Forward graph callbacks to ``owner`` without holding a strong reference back to it."""
    owner_ref = weakref.ref(owner)
    owner_type = type(owner).__name__

    def _call(*args: torch.Tensor) -> torch.Tensor:
        target = owner_ref()
        if target is None:
            raise ReferenceError(f"{owner_type} has been collected")
        return getattr(target, method_name)(*args)

    return _call


class SpeakerCudaGraph:
    """Keep the shared eager model untouched and own this consumer's graphs.

    Shapes are not padded. A changed precision policy runs eagerly instead of
    replaying kernels captured with another policy. The existing encoder graph
    manager bounds shape admission, isolates streams, and returns owned outputs.
    """

    def __init__(self, speaker: CampplusTorch, vllm_config: VllmConfig, *, max_graphs: int = 4):
        self.speaker = speaker
        self.device = speaker.device
        config = _graph_config(vllm_config)
        self.fp16_encoder = _fp16_encoder(speaker.model, config)
        self.graph = EncoderCudaGraph(_weak_callback(self, "encode_features"), config, max_graphs=max_graphs)
        self._policy: tuple[bool, ...] | None = None

    def encode_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.fp16_encoder is None:
            return self.speaker.model(features)
        return self.fp16_encoder(features.half()).float()

    def _policy_matches(self) -> bool:
        policy = _precision_policy()
        if self._policy is None:
            self._policy = policy
        return policy == self._policy

    @torch.inference_mode()
    def __call__(self, feat: torch.Tensor) -> torch.Tensor:
        if self.device.type != "cuda" or torch.is_autocast_enabled("cuda") or not self._policy_matches():
            return self.speaker(feat)
        from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _h2d_async

        if feat.device.type == "cpu" and not feat.is_pinned():
            feat = _h2d_async(feat, self.device)
        return self.graph(feat.to(self.device, non_blocking=True).unsqueeze(0).float())

    @torch.inference_mode()
    def encode_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """Encode equally long, device-resident references along the ordinary batch dimension."""
        if not self._policy_matches():
            return self.speaker.model(batch)
        return self.graph(batch)


class S3CudaGraph:
    """Keep the original S3 modules, masks, arithmetic and quantizer.

    The caller supplies a single unpadded short reference. The pinned
    s3tokenizer 0.3.0 encoder uses tensor widths for its masks and is capturable
    once the caller has moved its rotary table to the device. The existing
    graph manager bounds shapes and owns replay outputs.
    """

    def __init__(self, tokenizer: S3TokenizerV2, vllm_config: VllmConfig, *, max_graphs: int = 2):
        from s3tokenizer.model_v2 import AudioEncoderV2

        if type(tokenizer.encoder) is not AudioEncoderV2:
            raise ValueError("S3 CUDA graphs require the S3 AudioEncoderV2")
        self.tokenizer = tokenizer
        config = _graph_config(vllm_config)
        self.fp16_encoder = _fp16_encoder(tokenizer.encoder, config)
        self.graph = EncoderCudaGraph(_weak_callback(self, "_forward"), config, max_graphs=max_graphs)
        self._policy: tuple[bool, ...] | None = None

    def encode_tokens(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fp16_encoder is None:
            hidden, lengths = self.tokenizer.encoder(mels, lengths)
        else:
            hidden, lengths = self.fp16_encoder(mels.half(), lengths)
            hidden = hidden.float()
        return self.tokenizer.quantizer.encode(hidden), lengths

    def _forward(self, mels: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        codes, lengths = self.encode_tokens(mels, lengths)
        # The graph manager returns one owned tensor. Keep token and length
        # outputs together so both survive subsequent graph replays.
        return torch.cat((codes, lengths.to(codes.dtype).unsqueeze(1)), dim=1)

    @torch.inference_mode()
    def submit(self, mels: torch.Tensor, lengths: torch.Tensor):
        """Enqueue S3 independently of CAM++ and return a stream for the consumer to join."""
        if not mels.is_cuda or torch.cuda.is_current_stream_capturing():
            return (*self._encode(mels, lengths), None)
        caller = torch.cuda.current_stream(mels.device)
        stream = getattr(self, "_feature_stream", None)
        if stream is None:
            stream = self._feature_stream = torch.cuda.Stream(device=mels.device)
        stream.wait_stream(caller)
        mels.record_stream(stream)
        lengths.record_stream(stream)
        with torch.cuda.stream(stream):
            codes, sizes = self._encode(mels, lengths)
        codes.record_stream(caller)
        sizes.record_stream(caller)
        return codes, sizes, stream

    @torch.inference_mode()
    def __call__(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, sizes, stream = self.submit(mels, lengths)
        if stream is not None:
            torch.cuda.current_stream(mels.device).wait_stream(stream)
        return codes, sizes

    def _encode(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        policy = _precision_policy()
        if self._policy is None:
            self._policy = policy
        if policy != self._policy or torch.is_autocast_enabled("cuda"):
            hidden, code_lengths = self.tokenizer.encoder(mels, lengths)
            return self.tokenizer.quantizer.encode(hidden), code_lengths
        packed = self.graph(mels, lengths)
        return packed[:, :-1], packed[:, -1].to(lengths.dtype)


class NormalizedReferenceCudaGraph:
    def __init__(self, tokenizer: S3CudaGraph, speaker: SpeakerCudaGraph, samples: int, max_rows: int):
        self.tokenize = tokenizer.encode_tokens
        self.embed_speaker = speaker.encode_features
        self.samples = samples
        self.max_rows = min(4, max_rows)
        self.policy = _precision_policy()
        self._layout: tuple[int, int, int, torch.dtype, torch.dtype] | None = None
        self._replay_stream = torch.cuda.Stream(device=speaker.device)
        self._feature_stream = torch.cuda.Stream(device=speaker.device)
        self.graph = EncoderCudaGraph(
            _weak_callback(self, "_forward"), tokenizer.graph.vllm_config, max_graphs=self.max_rows
        )

    def accepts(self, rows: int, samples: int) -> bool:
        return (
            1 <= rows <= self.max_rows
            and samples == self.samples
            and not torch.is_autocast_enabled("cuda")
            and self.policy == _precision_policy()
        )

    def _forward(self, wave: torch.Tensor) -> torch.Tensor:
        from .reference_dsp import reference_dsp_waveforms

        mel, lengths, features, prompt = reference_dsp_waveforms(wave)
        caller = torch.cuda.current_stream(wave.device)
        stream = self._feature_stream
        stream.wait_stream(caller)
        mel.record_stream(stream)
        lengths.record_stream(stream)
        with torch.cuda.stream(stream):
            codes, _ = self.tokenize(mel, lengths)
        codes.record_stream(caller)
        embeddings = self.embed_speaker(features)
        caller.wait_stream(stream)
        self._layout = (codes.shape[1], embeddings.shape[1], prompt.shape[2], codes.dtype, embeddings.dtype)
        return torch.cat((codes.float(), embeddings, prompt.flatten(1)), dim=1)

    @torch.inference_mode()
    def __call__(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        caller = torch.cuda.current_stream(wave.device)
        stream = self._replay_stream
        stream.wait_stream(caller)
        wave.record_stream(stream)
        with torch.cuda.stream(stream):
            packed = self.graph(wave)
        packed.record_stream(caller)
        caller.wait_stream(stream)
        assert self._layout is not None
        token_count, embed_size, mel_bins, code_dtype, embed_dtype = self._layout
        end = token_count + embed_size
        return (
            packed[:, :token_count].to(code_dtype),
            packed[:, token_count:end].to(embed_dtype),
            packed[:, end:].reshape(wave.shape[0], -1, mel_bins),
        )
