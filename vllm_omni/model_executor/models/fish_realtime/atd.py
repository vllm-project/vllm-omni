# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini-ATD (``FishAtdForConditionalGeneration``) for vLLM-Omni MRv2.

Single-stream 320 ms Automatic Turn Detection control-plane model:
- Shared 32-layer causal RoPE sliding-window audio encoder (``FishCausalAudioEncoder``,
  ``output_dim=2560``, slicing encoder frames ``[35:39]`` -> 4 audio slots/chunk)
- Native vLLM dense ``Qwen3_5ForCausalLM`` backbone (32 layers: 24 Gated DeltaNet +
  8 gated full GQA, ``hidden_size=2560``, ``intermediate_size=9216``, tied embeddings)
- 8-row sliced ``turn_head`` (``[8, 2560]`` = 40 KB) mirrored from the tied embedding
  table for the 8 ATD turn token IDs, avoiding the 1.29 GB full-vocab ``lm_head``
  read on every 320 ms chunk step.
- Installs Drama 3's FlashInfer in-place GDN prefill kernel on CUDA-alike GPUs.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_omni.platforms import current_omni_platform

from .audio_encoder import FishCausalAudioEncoder
from .audio_frontend import get_feat_extract_output_lengths
from .configuration_fish_atd import FishAtdConfig
from .decode_chain import DEFAULT_TURN_TOKEN_IDS
from .processing import (
    FishAtdDummyInputsBuilder,
    FishAtdMultiModalProcessor,
    FishAtdProcessingInfo,
    get_fish_atd_audio_placeholder,
)


def _maybe_install_flashinfer_gdn(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Install FlashInfer in-place GDN prefill on CUDA-alike GPUs when compatible."""
    if not current_platform.is_cuda_alike():
        return
    if vllm_config.speculative_config is not None or getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        return
    for module in model.modules():
        if getattr(module, "enable_fused_gdn_decode", False):
            module.enable_fused_gdn_decode = False
    from vllm_omni.model_executor.models.fish_omni.gdn import install_drama3_gdn

    install_drama3_gdn(model)


@MULTIMODAL_REGISTRY.register_processor(
    FishAtdMultiModalProcessor,
    info=FishAtdProcessingInfo,
    dummy_inputs=FishAtdDummyInputsBuilder,
)
class FishAtdForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    HasInnerState,
    IsHybrid,
):
    """Causal audio encoder + native vLLM dense Qwen3.5 hybrid backbone + 8-row turn head."""

    requires_full_prefix_cached_hidden_states = False
    uses_native_kv_cache_only = True
    omni_pooler_payload_include_hidden = False

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "audio_encoder.": "audio_encoder.",
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        return get_fish_atd_audio_placeholder(modality, i)

    @staticmethod
    def _text_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
        root_config: FishAtdConfig = vllm_config.model_config.hf_config  # type: ignore[assignment]
        return vllm_config.with_hf_config(
            root_config.text_config,
            architectures=["Qwen3_5ForCausalLM"],
        )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config: FishAtdConfig = vllm_config.model_config.hf_config  # type: ignore[assignment]
        self.config = config
        td = config.turn_detection or {}
        lo, hi = td.get("chunk_encoder_frames", config.audio_encoder_config.chunk_encoder_frames)
        self.chunk_frame_lo = int(lo)
        self.chunk_frame_hi = int(hi)
        self.chunk_frames = int(config.audio_encoder_config.chunk_frames)
        self._enforce_eager = bool(getattr(vllm_config.model_config, "enforce_eager", False))
        turn_ids = tuple(int(i) for i in td.get("turn_token_ids", DEFAULT_TURN_TOKEN_IDS))
        self.register_buffer("turn_token_ids", torch.tensor(turn_ids, dtype=torch.long), persistent=False)

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_encoder = FishCausalAudioEncoder(config.audio_encoder_config)

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=self._text_vllm_config(vllm_config),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        _maybe_install_flashinfer_gdn(self.language_model.model, vllm_config)

        # 8-row sliced output head (8 x 2560 = 40 KB vs 252,288 x 2560 = 1.29 GB).
        text_cfg: Any = config.text_config
        hidden_size = int(text_cfg["hidden_size"] if isinstance(text_cfg, dict) else text_cfg.hidden_size)
        self.register_buffer(
            "turn_head",
            torch.zeros((len(turn_ids), hidden_size), dtype=self.audio_encoder.conv2d1.weight.dtype),
            persistent=False,
        )
        self._turn_head_synced = False
        # Static-shape FULL CUDA Graph cache for 32L ATD Audio Encoder keyed by batch size B.
        self._encoder_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def sync_turn_head(self) -> bool:
        """Populate the 8-row ``turn_head`` buffer from ``lm_head`` or tied ``embed_tokens``."""
        head_weight = getattr(getattr(self.language_model, "lm_head", None), "weight", None)
        if head_weight is None or head_weight.shape[0] <= int(self.turn_token_ids.max().item()):
            embed = getattr(getattr(self.language_model, "model", None), "embed_tokens", None)
            head_weight = getattr(embed, "weight", None)
        if head_weight is None:
            return False
        if head_weight.shape[0] <= int(self.turn_token_ids.max().item()):
            # Tensor-parallel sharded embedding/head: fall back to full compute_logits().
            return False
        idx = self.turn_token_ids.to(device=head_weight.device)
        sliced = head_weight.index_select(0, idx).detach().clone()
        self.turn_head = sliced
        self._turn_head_synced = True
        return True

    @staticmethod
    def _normalize_audio_inputs(
        audio_feats: object,
        audio_feats_lengths: object,
    ) -> tuple[list[torch.Tensor], list[int]]:
        lengths = [int(length) for length in torch.as_tensor(audio_feats_lengths).flatten()]
        if isinstance(audio_feats, (list, tuple)):
            features = [torch.as_tensor(item) for item in audio_feats]
            features = [item.squeeze(0) if item.ndim == 3 and item.shape[0] == 1 else item for item in features]
        else:
            tensor = torch.as_tensor(audio_feats)
            if tensor.ndim == 2:
                features = [tensor]
            elif tensor.ndim == 3:
                features = [item for item in tensor]
            elif tensor.ndim == 4 and tensor.shape[1] == 1:
                features = [item.squeeze(0) for item in tensor]
            else:
                raise ValueError("audio_feats must be [time, mel], [items, time, mel], or [items, 1, time, mel]")
        if len(features) != len(lengths):
            raise ValueError(f"Received {len(features)} audio feature tensors but {len(lengths)} lengths")
        return features, lengths

    def encode_chunk_window(self, mel_windows: torch.Tensor) -> torch.Tensor:
        """Encode fixed-shape ``[B, n_mels, chunk_frames]`` (default 300) into ``[B, 4, hidden]``.

        Zero host-syncs; all tensor shapes are static for a fixed batch size ``B``,
        enabling FULL CUDA Graph capture of the 32-layer ATD audio encoder.
        """
        if mel_windows.ndim != 3:
            raise ValueError(f"Expected [B, n_mels, frames], got {tuple(mel_windows.shape)}")
        encoded = self.audio_encoder.forward_fixed_windows(mel_windows)
        return encoded[:, self.chunk_frame_lo : self.chunk_frame_hi, :]

    @torch.inference_mode()
    def capture_auxiliary_graphs(self) -> None:
        """Warm the interactive B=1 encoder graph and top-k logprobs Triton kernel before readiness."""
        if not current_omni_platform.is_cuda():
            return
        weight = self.audio_encoder.conv2d1.weight
        if not self._enforce_eager and 1 not in self._encoder_graphs:
            window = weight.new_zeros((1, self.audio_encoder.num_mel_bins, self.chunk_frames))
            self.encode_chunk_window_graphed(window)
        # Pre-compile vLLM's top-k logprobs Triton kernels (_topk_log_softmax_kernel /
        # _ranks_kernel) for ATD's 8-way logprobs step so chunk 0 never stalls >0.5s.
        try:
            from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

            text_cfg: Any = self.config.text_config
            vocab_size = int(text_cfg["vocab_size"] if isinstance(text_cfg, dict) else text_cfg.vocab_size)
            dummy_logits = torch.zeros((1, vocab_size), dtype=torch.float32, device=weight.device)
            dummy_ids = torch.zeros((1,), dtype=torch.int64, device=weight.device)
            compute_topk_scores(dummy_logits, len(self.turn_token_ids), dummy_ids)
        except Exception:
            pass

    def encode_chunk_window_graphed(
        self,
        mel_windows: torch.Tensor,
        *,
        buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    ) -> torch.Tensor:
        """Execute ``encode_chunk_window`` via a per-bucket FULL CUDA Graph on CUDA.

        Pads batch dimension ``B`` up to the smallest bucket in ``buckets``, replays the
        captured 32-layer AudioEncoder graph (zero Python/host kernel launch overhead),
        and slices back to ``[:B]``. Falls back to eager on CPU or ``B > max(buckets)``.
        """
        if not mel_windows.is_cuda:
            return self.encode_chunk_window(mel_windows)
        batch_size = int(mel_windows.shape[0])
        bucket = next((b for b in buckets if b >= batch_size), None)
        if bucket is None:
            return self.encode_chunk_window(mel_windows)

        entry = self._encoder_graphs.get(bucket)
        if entry is None:
            static_in = torch.zeros(
                (bucket, mel_windows.shape[1], mel_windows.shape[2]),
                dtype=mel_windows.dtype,
                device=mel_windows.device,
            )
            # Warm up outside capture on a side stream before recording the graph.
            current_omni_platform.synchronize()
            with torch.inference_mode():
                for _ in range(2):
                    _ = self.encode_chunk_window(static_in)
            current_omni_platform.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.inference_mode():
                static_out = self.encode_chunk_window(static_in)
            self._encoder_graphs[bucket] = (graph, static_in, static_out)
            entry = (graph, static_in, static_out)

        graph, static_in, static_out = entry
        static_in[:batch_size].copy_(mel_windows, non_blocking=True)
        graph.replay()
        return static_out[:batch_size].clone()

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_feats = kwargs.pop("audio_feats", None)
        audio_feats_lengths = kwargs.pop("audio_feats_lengths", None)
        if audio_feats is None:
            return ()
        if audio_feats_lengths is None:
            raise ValueError("audio_feats_lengths is required with audio_feats")
        features, lengths = self._normalize_audio_inputs(audio_feats, audio_feats_lengths)
        # Fast path: standard ATD 320 ms chunks all have static 300-frame mel windows.
        # Dispatch through the static-shape FULL CUDA Graph on CUDA (or zero-varlen eager on CPU).
        if lengths and all(length == self.chunk_frames for length in lengths):
            target_device = self.audio_encoder.conv2d1.weight.device
            target_dtype = self.audio_encoder.conv2d1.weight.dtype
            mel_windows = torch.stack(
                [feat[: self.chunk_frames].transpose(0, 1) for feat in features],
                dim=0,
            ).to(device=target_device, dtype=target_dtype)
            if mel_windows.is_cuda and not self._enforce_eager and not torch.cuda.is_current_stream_capturing():
                encoded_chunks = self.encode_chunk_window_graphed(mel_windows)
            else:
                encoded_chunks = self.encode_chunk_window(mel_windows)
            return tuple(encoded_chunks[i] for i in range(encoded_chunks.shape[0]))

        mel_slices = [feat[:length].transpose(0, 1) for feat, length in zip(features, lengths, strict=True)]
        packed_mel = torch.cat(mel_slices, dim=1)
        lens_tensor = torch.tensor(lengths, dtype=torch.long)
        encoded = self.audio_encoder(packed_mel, lens_tensor)
        out_lens = [int(get_feat_extract_output_lengths(length)) for length in lengths]
        chunks = torch.split(encoded, out_lens, dim=0)
        # Slice [chunk_frame_lo:chunk_frame_hi] (default [35:39] -> 4 audio slots/chunk).
        return tuple(chunk[self.chunk_frame_lo : self.chunk_frame_hi] for chunk in chunks)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if not multimodal_embeddings:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project only the 8 ATD turn tokens via the 40 KB sliced ``turn_head``.

        Scatters the 8 exact turn logits into a ``-inf`` full-vocab tensor so vLLM's
        sampler with ``logprobs=8`` is guaranteed to return all 8 ATD turn events with
        exact 8-way softmax probabilities while avoiding the 1.29 GB full ``lm_head``
        weight read on every 320 ms chunk step. Falls back to the full LM head under TP.
        """
        if not self._turn_head_synced:
            self.sync_turn_head()
        if not self._turn_head_synced:
            return self.language_model.compute_logits(hidden_states)
        turn_logits = self.compute_turn_logits(hidden_states)
        text_cfg: Any = self.config.text_config
        vocab_size = int(text_cfg["vocab_size"] if isinstance(text_cfg, dict) else text_cfg.vocab_size)
        full_logits = torch.full(
            (*turn_logits.shape[:-1], vocab_size),
            float("-inf"),
            dtype=turn_logits.dtype,
            device=turn_logits.device,
        )
        idx = self.turn_token_ids.to(device=turn_logits.device)
        full_logits.index_copy_(-1, idx, turn_logits)
        return full_logits

    def compute_turn_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Fast 8-way ATD turn logits ``[..., 8]`` in fp32 via the 40 KB sliced ``turn_head``."""
        if not self._turn_head_synced:
            self.sync_turn_head()
        if self._turn_head_synced:
            weight = self.turn_head.to(device=hidden_states.device, dtype=hidden_states.dtype)
            return F.linear(hidden_states, weight).float()
        return self.extract_turn_logits(self.language_model.compute_logits(hidden_states))

    def extract_turn_logits(self, full_logits: torch.Tensor) -> torch.Tensor:
        """Select the 8 ATD turn-event/background logits in fp32 from full vocab logits."""
        idx = self.turn_token_ids.to(full_logits.device)
        return full_logits.index_select(-1, idx).float()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        self.sync_turn_head()
        return loaded

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            tower_model=["audio_encoder."],
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLM.get_mamba_state_shape_from_config(cls._text_vllm_config(vllm_config))

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(cls._text_vllm_config(vllm_config))

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[Any, ...]:
        return Qwen3_5ForCausalLM.get_mamba_state_copy_func()


__all__ = ["FishAtdForConditionalGeneration"]
