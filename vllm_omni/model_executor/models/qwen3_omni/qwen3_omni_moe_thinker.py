# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen3-Omni-Moe model (thinker part)."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerConfig,
)
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor,
    Qwen3OmniMoeProcessorKwargs,
)
from transformers.models.whisper import WhisperFeatureExtractor
from vllm.compilation.decorators import support_torch_compile
from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.inputs import PromptType
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import _ACTIVATION_REGISTRY
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_5_omni_thinker import (
    Qwen2_5OmniAudioFeatureInputs,
    Qwen2_5OmniThinkerDummyInputsBuilder,
    Qwen2_5OmniThinkerProcessingInfo,
    merge_interleaved_embeddings,
)
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLProcessingInfo,
)
from vllm.model_executor.models.qwen2_audio import Qwen2AudioProcessingInfo
from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeForCausalLM
from vllm.model_executor.models.qwen3_moe import Qwen3MoeModel as _Qwen3MoeLLMModel
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3Omni_VisionTransformer as _Qwen3Omni_VisionTransformer,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioAttention as _Qwen3OmniMoeAudioAttention,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder as _Qwen3OmniMoeAudioEncoder,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoderLayer as _Qwen3OmniMoeAudioEncoderLayer,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerMultiModalProcessor as _UpstreamQwen3Processor,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItems
from vllm.multimodal.parse import AudioProcessorItems, ImageSize, MultiModalDataItems
from vllm.multimodal.processing.processor import (
    MultiModalPromptUpdates,
    PlaceholderFeaturesInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.utils import set_mm_embedding_modality
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_omni.data_entry_keys import OmniPayload
from vllm_omni.model_executor.models.common.audio_in_video import check_interleaved_audio_video
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
    Qwen2_5OmniConditionalGenerationMixin,
    Qwen2_5OmniThinkerMultiModalDataParser,
    Qwen2_5OmniThinkerMultiModalProcessor,
    _get_request_video_use_audio_in_video,
    _get_video_second_per_grid_t,
)
from vllm_omni.model_executor.models.qwen3_omni.hf_numerics import (
    HFNumericsDecoderLayer,
    HFNumericsRMSNorm,
)
from vllm_omni.model_executor.models.qwen3_omni.quantization import (
    Qwen3OmniNestedSupportsQuant,
)
from vllm_omni.model_executor.models.qwen3_omni.vision_encoder_cudagraph import Qwen3OmniVisionEncoderCudaGraphMixin
from vllm_omni.quantization.component_config import (
    PRE_QUANTIZED_METHODS,
    ComponentQuantizationConfig,
)

try:
    import flash_attn
except (ImportError, ModuleNotFoundError):
    flash_attn = None

logger = init_logger(__name__)

PP_CAPTURE_PREFIX = "capture_"
# Capture index of the word embeddings, i.e. the input to decoder layer 0.
_EMBEDDING_LAYER_INDEX = 0


def _get_capture_key(layer_idx: int) -> str:
    """Return the IntermediateTensors key that carries a layer capture across PP ranks."""
    return f"{PP_CAPTURE_PREFIX}{layer_idx}"


_THINKER_ARCHITECTURE = "Qwen3OmniMoeThinkerForConditionalGeneration"


def _ensure_thinker_architecture(config: PretrainedConfig) -> None:
    """Give the nested Thinker config the architecture required by MoE LoRA."""
    if not config.architectures:
        config.architectures = [_THINKER_ARCHITECTURE]


# Eager ViT attention runs one temporal chunk at a time. Frames do not attend
# to each other, so this matches a single full-video forward. 8192 patches keeps
# the FlashAttention workspace inside the activation headroom left after KV cache
# (a 60x22x40 video is 52800 patches and does not).
_MAX_EAGER_VISION_TOKENS = 8192


class Qwen3Omni_VisionTransformer(_Qwen3Omni_VisionTransformer):
    """Subclass that fixes Qwen2_5_VisionAttention.forward() compatibility.

    Upstream folded ``compute_attn_mask_seqlen`` into inline code when it
    reworked the encoder CUDA-graph stack, so the helper the encoder-graph
    callers rely on is vendored here from the last upstream revision that
    shipped it (62d4bc3c7e).

    The upstream Qwen3_VisionBlock.forward() does not pass the
    ``sequence_lengths`` argument required by the updated
    Qwen2_5_VisionAttention.forward() signature.  This subclass overrides
    ``forward()`` to compute ``sequence_lengths`` via MMEncoderAttention
    (following the pattern in qwen3_vl.py) and calls block internals
    directly so the argument is forwarded correctly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tp_size = get_tensor_model_parallel_world_size()

    def compute_attn_mask_seqlen(self, cu_seqlens: torch.Tensor) -> torch.Tensor | None:
        """Compute max_seqlen only for flash attention backends (vendored from vLLM v0.34.0)."""
        max_seqlen = None
        if self.attn_backend in {
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
        }:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        return max_seqlen

    def prepare_encoder_metadata(self, grid_thw) -> dict[str, torch.Tensor]:
        """Prepare positions and attention metadata outside CUDA graph capture."""
        if not isinstance(grid_thw, torch.Tensor):
            grid_thw = torch.as_tensor(grid_thw, dtype=torch.int32)
        metadata = {}
        if self.apply_vit_abs_pos_embed:
            metadata["pos_embeds"] = self.fast_pos_embed_interpolate(grid_thw)
        rotary_pos_emb_cos, rotary_pos_emb_sin = self.rot_pos_emb(grid_thw)

        rotary_pos_emb_cos = rotary_pos_emb_cos.to(self.device)
        rotary_pos_emb_sin = rotary_pos_emb_sin.to(self.device)

        # Sequence boundaries come from the host grid, so neither the eager
        # path nor a replay reads a device value back.
        grid_thw_np = grid_thw.cpu().numpy().astype(np.int32)
        cu_seqlens_np = np.repeat(grid_thw_np[:, 1] * grid_thw_np[:, 2], grid_thw_np[:, 0]).cumsum(
            axis=0, dtype=np.int32
        )
        cu_seqlens_np = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens_np])
        cu_seqlens_host = torch.from_numpy(cu_seqlens_np)
        if self.device.type == "cpu":
            cu_seqlens = cu_seqlens_host
        else:
            cu_seqlens = async_tensor_h2d(cu_seqlens_host, device=self.device)
        # Attention reads this scalar on the host. Replay keeps the capture
        # budget's bound instead.
        max_seqlen = self.compute_attn_mask_seqlen(cu_seqlens_host)
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend,
            cu_seqlens_np,
            self.device,
        )

        metadata.update(
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        if sequence_lengths is not None:
            metadata["sequence_lengths"] = sequence_lengths
        return metadata

    @staticmethod
    def _eager_vision_chunks(grid_thw: torch.Tensor, max_tokens: int) -> list[tuple[int, int, int, int, int]]:
        """Patch spans ``(offset, count, frames, height, width)`` along time.

        A span never crosses a video, and never splits a frame. One frame that
        is already larger than ``max_tokens`` is returned as its own span.
        """
        chunks: list[tuple[int, int, int, int, int]] = []
        offset = 0
        for raw_t, raw_h, raw_w in grid_thw.detach().to(device="cpu", dtype=torch.int64).tolist():
            frames, height, width = int(raw_t), int(raw_h), int(raw_w)
            frame_tokens = height * width
            if frames <= 0 or frame_tokens <= 0:
                continue
            frames_per_chunk = max(1, max_tokens // frame_tokens)
            for start in range(0, frames, frames_per_chunk):
                taken = min(frames_per_chunk, frames - start)
                count = taken * frame_tokens
                chunks.append((offset, count, taken, height, width))
                offset += count
        return chunks

    def forward(
        self, x: torch.Tensor, grid_thw, *, encoder_metadata: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        # CUDA-graph replay passes metadata for one captured budget. Chunk only
        # the eager path, whose videos are not bounded by that budget.
        if encoder_metadata is not None:
            return self.forward_with_encoder_metadata(x, encoder_metadata)
        if not isinstance(grid_thw, torch.Tensor):
            grid_thw = torch.as_tensor(grid_thw, dtype=torch.int32)
        chunks = self._eager_vision_chunks(grid_thw, _MAX_EAGER_VISION_TOKENS)
        covered = sum(count for _, count, _, _, _ in chunks)
        if covered != x.shape[0]:
            raise RuntimeError(f"vision grid covers {covered} patches, input has {x.shape[0]}")
        if len(chunks) <= 1:
            return self.forward_with_encoder_metadata(x, self.prepare_encoder_metadata(grid_thw))
        outputs = []
        for offset, count, frames, height, width in chunks:
            grid = torch.tensor([[frames, height, width]], dtype=torch.int32)
            outputs.append(
                self.forward_with_encoder_metadata(
                    x[offset : offset + count],
                    self.prepare_encoder_metadata(grid),
                )
            )
        return torch.cat(outputs, dim=0)

    def forward_with_encoder_metadata(self, x: torch.Tensor, metadata: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run patch embedding, vision blocks and all DeepStack mergers."""
        hidden_states = self.patch_embed(x.to(device=self.device, dtype=self.dtype))
        if self.apply_vit_abs_pos_embed:
            hidden_states = hidden_states + metadata["pos_embeds"]
        hidden_states = hidden_states.unsqueeze(1)

        hidden_states_list = []
        deepstack_visual_indexes = self.deepstack_visual_indexes

        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=metadata["cu_seqlens"],
                rotary_pos_emb_cos=metadata["rotary_pos_emb_cos"],
                rotary_pos_emb_sin=metadata["rotary_pos_emb_sin"],
                max_seqlen=metadata["max_seqlen"],
                sequence_lengths=metadata.get("sequence_lengths"),
            )

            if deepstack_visual_indexes is not None and layer_num in deepstack_visual_indexes:
                hidden_states_list.append(hidden_states)

        hidden_states = self.merger(hidden_states)

        if deepstack_visual_indexes is not None:
            processed_hidden_states_list = [hidden_states]
            for idx, x_ds in enumerate(hidden_states_list):
                x_ds = self.merger_list[idx](x_ds)
                processed_hidden_states_list.append(x_ds)
            hidden_states = torch.cat(processed_hidden_states_list, dim=1)

        return hidden_states


class Qwen3OmniMoeAudioAttention(_Qwen3OmniMoeAudioAttention):
    """Subclass that adds quant_config support to audio attention."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        tp_size = get_tensor_model_parallel_world_size()
        disable_tp = self.num_heads % tp_size != 0
        effective_tp = 1 if disable_tp else tp_size
        self.num_local_heads = self.num_heads // effective_tp

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: "
                f"{self.embed_dim} and `num_heads`: {self.num_heads})."
            )

        self.scaling = self.head_dim**-0.5

        # vLLM 0.29 renamed the audio attention projection to ``qkv_proj`` and
        # its stacked mapping rewrites checkpoint ``q_proj``/``k_proj``/
        # ``v_proj`` onto that name, so the module must match or weight loading
        # fails with "no module or parameter named ...self_attn.qkv_proj".
        # The inherited forward also calls ``self.qkv_proj``.
        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.embed_dim,
            head_size=self.head_dim,
            total_num_heads=self.num_heads,
            total_num_kv_heads=self.num_heads,
            bias=True,
            disable_tp=disable_tp,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.out_proj = RowParallelLinear(
            input_size=self.embed_dim,
            output_size=self.embed_dim,
            bias=True,
            disable_tp=disable_tp,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_local_heads,
            head_size=self.head_dim,
            scale=self.scaling,
            prefix=f"{prefix}.attn",
        )


class Qwen3OmniMoeAudioEncoderLayer(_Qwen3OmniMoeAudioEncoderLayer):
    """Subclass that adds quant_config support to audio encoder layers."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self.embed_dim = config.d_model
        self.self_attn = Qwen3OmniMoeAudioAttention(config, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = _ACTIVATION_REGISTRY[config.activation_function]
        tp_size = get_tensor_model_parallel_world_size()
        disable_tp = config.encoder_attention_heads % tp_size != 0
        self.fc1 = ColumnParallelLinear(
            self.embed_dim,
            config.encoder_ffn_dim,
            bias=True,
            disable_tp=disable_tp,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = RowParallelLinear(
            config.encoder_ffn_dim,
            self.embed_dim,
            bias=True,
            disable_tp=disable_tp,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)


class Qwen3OmniMoeAudioEncoder(_Qwen3OmniMoeAudioEncoder):
    """Subclass that adds quant_config support to the audio encoder."""

    def compute_attn_mask_seqlen(
        self,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        max_seqlen = torch.zeros([], device=cu_seqlens.device)
        if self.attn_backend in {
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
        }:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        return max_seqlen

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        nn.Module.__init__(self)

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer
        self.conv_chunksize = config.conv_chunksize

        from vllm.model_executor.models.qwen3_omni_moe_thinker import (
            SinusoidsPositionEmbedding,
        )

        self.positional_embedding = SinusoidsPositionEmbedding(self.max_source_positions, embed_dim)

        # Convolutional layers (not quantized)
        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )
        self.conv2d3 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )

        conv_out_dim = config.downsample_hidden_size * ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2)
        self.conv_out = ReplicatedLinear(
            conv_out_dim,
            config.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.conv_out",
        )

        self.layers = nn.ModuleList(
            [
                Qwen3OmniMoeAudioEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.encoder_layers)
            ]
        )

        self.ln_post = nn.LayerNorm(config.d_model)
        self.proj1 = ReplicatedLinear(
            config.d_model,
            config.d_model,
            quant_config=quant_config,
            prefix=f"{prefix}.proj1",
        )
        self.act = _ACTIVATION_REGISTRY[config.activation_function]
        self.proj2 = ReplicatedLinear(
            config.d_model,
            config.output_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.proj2",
        )

        from vllm.model_executor.models.vision import get_vit_attn_backend

        self.attn_backend = get_vit_attn_backend(
            head_size=config.d_model // config.encoder_attention_heads,
            dtype=torch.get_default_dtype(),
        )

    @torch.inference_mode()
    def warm_up(self) -> None:
        """Initialize audio convolutions with one full mel chunk before serving."""
        frames = 2 * self.n_window
        mel = self.conv2d1.weight.new_zeros((self.num_mel_bins, frames))
        metadata = self.prepare_encoder_metadata([frames])
        self.forward_with_encoder_metadata(mel, metadata)

    def prepare_encoder_metadata(self, feature_lens: Sequence[int]) -> dict[str, object]:
        """Chunk and attention layout for ``forward_with_encoder_metadata``.

        Everything is derived from host-side mel lengths, so the forward pass
        never reads a device value back.
        """
        chunk_size = self.n_window * 2
        chunk_lengths: list[int] = []
        aftercnn_lens: list[int] = []
        for length in feature_lens:
            length = int(length)
            num_chunks = -(-length // chunk_size)
            chunk_lengths += [chunk_size] * (num_chunks - 1) + [length - chunk_size * (num_chunks - 1)]
            aftercnn_lens.append(int(_get_feat_extract_output_lengths(length)))
        chunk_lens_after_cnn = self._get_cnn_output_lengths(np.asarray(chunk_lengths, dtype=np.int64))
        max_len_after_cnn = int(chunk_lens_after_cnn.max())

        # Row-major positions of the valid frames in the padded [chunk, time]
        # grid, the order boolean-mask indexing would produce.
        offsets = np.arange(len(chunk_lengths), dtype=np.int64) * max_len_after_cnn
        valid_index = np.concatenate(
            [offset + np.arange(n, dtype=np.int64) for offset, n in zip(offsets, chunk_lens_after_cnn)]
        )

        window_aftercnn = max_len_after_cnn * (self.n_window_infer // chunk_size)
        cu_chunk_lens = [0]
        for cnn_len in aftercnn_lens:
            cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
            if cnn_len % window_aftercnn:
                cu_chunk_lens.append(cnn_len % window_aftercnn)
        cu_seqlens_host = torch.tensor(cu_chunk_lens, dtype=torch.int32).cumsum(-1, dtype=torch.int32)

        valid_index_host = torch.from_numpy(valid_index)
        device = self.conv2d1.weight.device
        if device.type != "cpu":
            valid_index_host = async_tensor_h2d(valid_index_host, device=device)
            cu_seqlens = async_tensor_h2d(cu_seqlens_host, device=device)
        else:
            cu_seqlens = cu_seqlens_host
        return {
            "chunk_lengths": chunk_lengths,
            "valid_index": valid_index_host,
            "cu_seqlens": cu_seqlens,
            # Attention reads this scalar on the host.
            "max_seqlen": self.compute_attn_mask_seqlen(cu_seqlens_host),
            "aftercnn_lens": aftercnn_lens,
        }

    def forward(
        self,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        aftercnn_lens: torch.Tensor | None = None,
    ):
        return self.forward_with_encoder_metadata(input_features, self.prepare_encoder_metadata(feature_lens.tolist()))

    def forward_with_encoder_metadata(self, input_features: torch.Tensor, metadata: dict[str, object]) -> torch.Tensor:
        return self.forward_chunks(self.pad_chunks(input_features, metadata["chunk_lengths"]), metadata)

    @staticmethod
    def pad_chunks(input_features: torch.Tensor, chunk_lengths: list[int]) -> torch.Tensor:
        """Split ``[mel, frames]`` features into zero-padded ``[chunk, mel, frames]`` chunks."""
        chunk_list = input_features.T.split(chunk_lengths, dim=0)
        return nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)

    def forward_chunks(self, padded_feature: torch.Tensor, metadata: dict[str, object]) -> torch.Tensor:
        """Encode padded chunks; reads ``valid_index``, ``cu_seqlens`` and ``max_seqlen``."""
        padded_feature = padded_feature.unsqueeze(1)

        if padded_feature.size(0) <= self.conv_chunksize:
            padded_embed = F.gelu(self.conv2d1(padded_feature))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
        else:
            padded_embeds = []
            for chunk in padded_feature.split(self.conv_chunksize, dim=0):
                padded_embed = F.gelu(self.conv2d1(chunk))
                padded_embed = F.gelu(self.conv2d2(padded_embed))
                padded_embed = F.gelu(self.conv2d3(padded_embed))
                padded_embeds.append(padded_embed)
            padded_embed = torch.cat(padded_embeds, dim=0)

        b, c, f, t = padded_embed.size()
        padded_embed, _ = self.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))

        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding

        hidden_states = padded_embed.flatten(0, 1).index_select(0, metadata["valid_index"])
        cu_seqlens = metadata["cu_seqlens"]
        max_seqlen = metadata["max_seqlen"]

        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens,
                max_seqlen,
            )

        # ReplicatedLinear returns (output, bias) — unpack
        hidden_states = self.ln_post(hidden_states)
        hidden_states, _ = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states, _ = self.proj2(hidden_states)

        return hidden_states


# Speech input languages supported by Qwen3-Omni
# From: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
ISO639_1_SUPPORTED_LANGS = {
    "en": "English",
    "zh": "Chinese",
    "ko": "Korean",
    "ja": "Japanese",
    "de": "German",
    "ru": "Russian",
    "it": "Italian",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "ms": "Malay",
    "nl": "Dutch",
    "id": "Indonesian",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "ar": "Arabic",
    "ur": "Urdu",
}


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen3MoeLLMModel(_Qwen3MoeLLMModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        hf_numerics = bool(vllm_config.additional_config.get("hf_numerics", False))
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=HFNumericsDecoderLayer if hf_numerics else Qwen3MoeDecoderLayer,
        )
        self.hf_numerics = hf_numerics
        if hf_numerics:
            config = vllm_config.model_config.hf_text_config
            self.norm = HFNumericsRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        capture_layer_indices: Sequence[int] | None = None,
        return_hidden_states: bool = False,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        capture_set = set(capture_layer_indices) if capture_layer_indices else None
        captured_hidden_states: OmniPayload | None = {} if return_hidden_states else None

        if captured_hidden_states is not None and capture_set and intermediate_tensors is not None:
            for layer_idx in capture_set:
                if layer_idx < self.start_layer:
                    hs = captured_hidden_states.setdefault("hidden_states", {})
                    layers = hs.setdefault("layers", {})
                    # Receive buffers are reused on the next step; retain an independent snapshot.
                    layers[layer_idx] = intermediate_tensors[_get_capture_key(layer_idx)].clone()

        for layer_idx, layer in enumerate(self.layers[self.start_layer : self.end_layer]):
            layer_idx = layer_idx + self.start_layer

            if captured_hidden_states is not None and capture_set is not None:
                if layer_idx in capture_set:
                    hs = captured_hidden_states.setdefault("hidden_states", {})
                    layers = hs.setdefault("layers", {})
                    # vLLM defers the residual addition until the next RMSNorm.
                    # Reconstruct the logical decoder state before capturing it.
                    captured = hidden_states.clone() if residual is None else hidden_states + residual
                    layers[layer_idx] = captured.view(-1, captured.shape[-1])

            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
            )

            if deepstack_input_embeds is not None and layer_idx in range(0, len(deepstack_input_embeds)):
                if self.hf_numerics:
                    # The next norm then takes the merged stream with no residual, as in HF.
                    hidden_states = torch.ops.vllm_omni.hf_add_deepstack(
                        hidden_states, residual, deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                    )
                    residual = None
                else:
                    hidden_states = hidden_states + deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]

        if not get_pp_group().is_last_rank:
            captured = (
                {
                    _get_capture_key(index): value
                    for index, value in captured_hidden_states["hidden_states"]["layers"].items()
                }
                if captured_hidden_states
                else {}
            )
            # A local tensors.update(...) survives Dynamo transformation with
            # `update` in co_names, and vLLM's cudagraph-in-compiler guard
            # rejects any `update` as a possible buffer mutation (#8818). Build
            # the dict in one expression instead; the contents are identical.
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual, **captured})
        hidden_states, _ = self.norm(hidden_states, residual)
        if captured_hidden_states is not None:
            return hidden_states, captured_hidden_states
        else:
            return hidden_states, None


class Qwen3MoeLLMForCausalLM(Qwen3MoeForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Qwen3MoeForCausalLM, self).__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3MoeLLMModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        # Pass the prefix so ModelOpt's prefix-based exclude-list can match this
        # head. vLLM 0.23.0 made ParallelLMHead quantizable by NVFP4 (0.22's
        # ModelOpt.get_quant_method only matched LinearBase, so the head was
        # never a quant candidate and the prefix was irrelevant). On 0.23.0 the
        # head is kept BF16 only via the exclude-list (the W4A4 ckpt ignores
        # "*.lm_head"); with prefix="" that match fails, the head is wrongly
        # NVFP4-quantized (FP4-packed -> width 1024), and the BF16 [vocab, 2048]
        # weight fails to load. Mirrors vLLM's stock Qwen3MoeForCausalLM.
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


class Qwen3OmniMoeThinkerProcessingInfo(Qwen2AudioProcessingInfo, Qwen2_5_VLProcessingInfo):
    processor_kwargs_cls = Qwen3OmniMoeProcessorKwargs

    def get_hf_config(self):
        # hf_config is the thinker config itself; the wrapper form predates it.
        return self.ctx.get_hf_config(Qwen3OmniMoeThinkerConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen3OmniMoeProcessor:
        processor = self.ctx.get_hf_processor(
            Qwen3OmniMoeProcessor,
            use_fast=kwargs.pop("use_fast", True),
            **kwargs,
        )
        if not hasattr(processor, "audio_token"):
            processor.audio_token = "<|audio_pad|>"
        if not hasattr(processor, "image_token"):
            processor.image_token = "<|image_pad|>"
        if not hasattr(processor, "video_token"):
            processor.video_token = "<|video_pad|>"
        return processor

    def get_feature_extractor(self, **kwargs: object):
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor  # type: ignore
        assert isinstance(feature_extractor, WhisperFeatureExtractor)
        return feature_extractor

    def get_data_parser(self):
        feature_extractor = self.get_feature_extractor()

        return Qwen2_5OmniThinkerMultiModalDataParser(
            spatial_merge_size=self.get_hf_config().vision_config.spatial_merge_size,
            target_sr=feature_extractor.sampling_rate,
            target_channels=1,
            # Retain PyAV for long-audio latency after vLLM 0.30 changed the default.
            audio_resample_method="pyav",
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None, "image": None, "video": None}

    # Upstream's Qwen2_5OmniThinkerProcessingInfo provides the video dummy-
    # input sizing surface (called by the pinned Qwen2_5OmniThinker video
    # builder during profile_run); this fork derives from the same bases
    # instead of that class, so mirror its implementation verbatim
    # (vllm/model_executor/models/qwen2_5_omni_thinker.py).
    def _get_videos_kwargs(self) -> dict[str, Any]:
        processor = self.get_hf_processor()
        return processor._merge_kwargs(
            self.processor_kwargs_cls,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            **self.ctx.get_merged_mm_kwargs({}),
        )["videos_kwargs"]

    def _get_video_size(self) -> dict[str, int]:
        merged_kwargs = self.ctx.get_merged_mm_kwargs({})
        if merged_kwargs.keys() & {"size", "min_pixels", "max_pixels"}:
            return self._get_vision_size(
                merged_kwargs,
                default_size=self.get_hf_processor().video_processor.size,
            )
        return self._get_videos_kwargs()["size"]

    def get_video_size_with_most_features(self) -> ImageSize:
        return self.get_image_size_with_most_features(max_pixels=self._get_video_size()["longest_edge"])

    get_video_frame_size = Qwen2_5OmniThinkerProcessingInfo.get_video_frame_size

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | None = None,
    ) -> Mapping[str, int] | None:
        mm_counts = mm_counts or {}
        requested_modalities = {m for m, c in mm_counts.items() if c > 0}
        mm_max_tokens: dict[str, int] = {}

        if requested_modalities & {"image", "video"}:
            vl_tokens = Qwen2_5_VLProcessingInfo.get_mm_max_tokens_per_item(
                self,
                seq_len=seq_len,
                mm_counts=mm_counts,
            )
            mm_max_tokens.update({m: vl_tokens[m] for m in ["image", "video"] if m in requested_modalities})

        if "audio" in requested_modalities:
            audio_tokens = Qwen2AudioProcessingInfo.get_mm_max_tokens_per_item(
                self,
                seq_len=seq_len,
                mm_counts=mm_counts,
            )
            if audio_tokens is None:
                feature_extractor = self.get_feature_extractor()
                max_audio_samples = feature_extractor.chunk_length * feature_extractor.sampling_rate
                max_audio_tokens = int(_get_feat_extract_output_lengths(torch.tensor([max_audio_samples])).item())
                audio_tokens = {"audio": max_audio_tokens}
            mm_max_tokens["audio"] = audio_tokens["audio"]

        return mm_max_tokens


Qwen3OmniMoeThinkerDummyInputsBuilder = Qwen2_5OmniThinkerDummyInputsBuilder


class Qwen3OmniMoeThinkerMultiModalProcessor(
    Qwen2_5OmniThinkerMultiModalProcessor,
    _UpstreamQwen3Processor,
):
    # Preserve Omni's per-video overrides while inheriting upstream Qwen3's
    # audio processing through the shared, cooperative Qwen2.5 base.

    def get_updates_use_audio_in_video(
        self,
        thinker_config: PretrainedConfig,
        audio_len: int,
        video_grid_thw: list[int] | torch.Tensor,
        video_second_per_grid_t: float,
    ) -> list[int]:
        shift = 0
        audio_token_id = thinker_config.audio_token_id
        video_token_id = thinker_config.video_token_id
        audio_start_token_id = thinker_config.audio_start_token_id
        audio_end_token_id = thinker_config.audio_end_token_id
        spatial_merge_size = thinker_config.vision_config.spatial_merge_size
        position_id_per_seconds = thinker_config.position_id_per_seconds
        audio_token_indices = np.arange(next(iter([audio_len])))
        curr_video_grid_thw = next(iter([video_grid_thw]))
        height = curr_video_grid_thw[1] // spatial_merge_size
        width = curr_video_grid_thw[2] // spatial_merge_size
        video_token_indices = np.arange(curr_video_grid_thw[0]).reshape(-1, 1, 1)
        video_token_indices = np.broadcast_to(
            video_token_indices, (video_token_indices.shape[0], height, width)
        ).reshape(-1)
        video_token_indices = (
            (video_token_indices + shift) * next(iter([video_second_per_grid_t])) * position_id_per_seconds
        )
        video_data_index, audio_data_index = 0, 0
        updates = [audio_start_token_id]
        while video_data_index < len(video_token_indices) and audio_data_index < len(audio_token_indices):
            if video_token_indices[video_data_index] <= audio_token_indices[audio_data_index]:
                updates += [video_token_id]
                video_data_index += 1
            else:
                updates += [audio_token_id]
                audio_data_index += 1
        if video_data_index < len(video_token_indices):
            updates += [video_token_id] * (len(video_token_indices) - video_data_index)
        if audio_data_index < len(audio_token_indices):
            updates += [audio_token_id] * (len(audio_token_indices) - audio_data_index)
        updates += [audio_end_token_id]
        return updates

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        vocab = tokenizer.get_vocab()

        audio_token = processor.audio_token
        image_token = processor.image_token
        video_token = processor.video_token
        audio_token_id = vocab[audio_token]
        image_token_id = vocab[image_token]
        video_token_id = vocab[video_token]

        out_mm_data = out_mm_kwargs.get_data()
        audio_feature_lengths = out_mm_data.get("audio_feature_lengths")
        feature_attention_mask = out_mm_data.get("feature_attention_mask")
        if audio_feature_lengths is None and feature_attention_mask is None:
            audio_output_lengths = []
        elif audio_feature_lengths is not None:
            audio_output_lens = _get_feat_extract_output_lengths(audio_feature_lengths)
            audio_output_lengths = audio_output_lens.tolist()
        elif feature_attention_mask is not None:
            assert isinstance(feature_attention_mask, torch.Tensor)
            audio_output_lens = _get_feat_extract_output_lengths(feature_attention_mask.sum(-1))
            audio_output_lengths = audio_output_lens.tolist()

        # number of audios read from video.
        audio_in_video_item_idx = 0
        audio_item_idx = 0

        def get_replacement_qwen2_audio(item_idx: int):
            nonlocal audio_item_idx
            item_idx += audio_in_video_item_idx

            audio_item_idx += 1

            num_features = audio_output_lengths[item_idx]
            if num_features == 0:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                audio = audios.get(item_idx)
                raise ValueError(
                    f"The audio {audio} (len={len(audio)}) is too short to be represented inside the model"
                )

            return [audio_token_id] * num_features

        def get_replacement_qwen2_vision(item_idx: int, modality: str):
            grid_thw = out_mm_data[f"{modality}_grid_thw"][item_idx]
            assert isinstance(grid_thw, torch.Tensor)
            merge_length = image_processor.merge_size**2

            token_id = image_token_id if modality == "image" else video_token_id
            return [token_id] * (int(grid_thw.prod()) // merge_length)

        num_videos = len(out_mm_data.get("video_grid_thw", []))
        video_use_audio_in_video = _get_request_video_use_audio_in_video(
            hf_processor_mm_kwargs,
            num_videos,
        )
        thinker_config = self.info.get_hf_config()

        def get_replacement_qwen2_video(item_idx: int):
            nonlocal audio_in_video_item_idx

            if not video_use_audio_in_video[item_idx]:
                return get_replacement_qwen2_vision(item_idx, modality="video")

            audio_num_features = audio_output_lengths[audio_in_video_item_idx]
            video_grid_thw = out_mm_data["video_grid_thw"][item_idx]

            audio_in_video_item_idx += 1

            video_second_per_grid_t = _get_video_second_per_grid_t(
                out_mm_data,
                hf_processor_mm_kwargs,
                item_idx,
                default=2.0,
            )

            placeholder = self.get_updates_use_audio_in_video(
                thinker_config=thinker_config,
                audio_len=audio_num_features,
                video_grid_thw=video_grid_thw,
                video_second_per_grid_t=video_second_per_grid_t,
            )
            return PromptUpdateDetails.select_token_id(placeholder, embed_token_id=video_token_id)

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_qwen2_audio,
            ),
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=partial(get_replacement_qwen2_vision, modality="image"),
            ),
            PromptReplacement(
                modality="video",
                target=[video_token_id],
                replacement=get_replacement_qwen2_video,
            ),
        ]

    def _derive_audio_from_video_placeholders(
        self,
        placeholders: Mapping[str, list[PlaceholderFeaturesInfo]],
        mm_prompt_updates: MultiModalPromptUpdates,
        video_use_audio_in_video: Sequence[bool] | None = None,
    ) -> Mapping[str, list[PlaceholderFeaturesInfo]]:
        """
        Helper to derive audio placeholders from video placeholders when
        use_audio_in_video=True.
        """
        if "video" not in placeholders:
            return placeholders

        num_videos = len(placeholders["video"])
        if video_use_audio_in_video is None:
            video_use_audio_in_video = [True] * num_videos
        elif len(video_use_audio_in_video) != num_videos:
            raise ValueError(
                "use_audio_in_video must contain one boolean per video, "
                f"but found {len(video_use_audio_in_video)} values for "
                f"{num_videos} videos."
            )

        num_audio_in_video = sum(video_use_audio_in_video)
        num_audios = len(mm_prompt_updates.get("audio", []))
        if num_audios != num_audio_in_video:
            raise ValueError(
                "use_audio_in_video requires equal number of audio and video "
                f"items using audio, got {num_audios=}, {num_audio_in_video=}"
            )

        tokenizer = self.info.get_tokenizer()
        processor = self.info.get_hf_processor()
        audio_token_id = tokenizer.get_vocab()[processor.audio_token]
        video_token_id = tokenizer.get_vocab()[processor.video_token]

        result_placeholders = dict(placeholders)
        audio_placeholders = []
        video_placeholders = []

        # Each video using audio is paired with one audio
        audio_idx = 0
        for video_idx, video_placeholder in enumerate(placeholders["video"]):
            # Create is_embed mask selecting only audio tokens
            placeholder_tokens = torch.tensor(video_placeholder.tokens)
            audio_is_embed = placeholder_tokens == audio_token_id
            video_is_embed = placeholder_tokens == video_token_id

            if video_use_audio_in_video[video_idx]:
                audio_placeholder = PlaceholderFeaturesInfo(
                    modality="audio",
                    item_idx=audio_idx,
                    start_idx=video_placeholder.start_idx,
                    tokens=video_placeholder.tokens,
                    is_embed=audio_is_embed,
                )
                audio_placeholders.append(audio_placeholder)
                audio_idx += 1

            video_placeholder_with_mask = PlaceholderFeaturesInfo(
                modality="video",
                item_idx=video_idx,
                start_idx=video_placeholder.start_idx,
                tokens=video_placeholder.tokens,
                is_embed=video_is_embed,
            )
            video_placeholders.append(video_placeholder_with_mask)

        result_placeholders["audio"] = audio_placeholders
        result_placeholders["video"] = video_placeholders
        return result_placeholders

    def _get_raw_input_ids(
        self,
        token_ids: list[int],
        use_audio_in_video: bool = False,
    ) -> list[int]:
        tokenizer = self.info.get_tokenizer()
        vision_bos_token = tokenizer.encode(tokenizer.vision_bos_token)[0]
        vision_eos_token = tokenizer.encode(tokenizer.vision_eos_token)[0]
        audio_bos_token = tokenizer.encode(tokenizer.audio_bos_token)[0]
        audio_eos_token = tokenizer.encode(tokenizer.audio_eos_token)[0]
        audio_token = tokenizer.encode("<|audio_pad|>")[0]
        image_token = tokenizer.encode("<|image_pad|>")[0]
        video_token = tokenizer.encode("<|video_pad|>")[0]

        result = token_ids[:]
        if use_audio_in_video:
            while True:
                start = None
                for i in range(len(result) - 1):
                    if result[i : i + 2] == [vision_bos_token, audio_bos_token]:
                        start = i
                        break
                if start is not None:
                    end = None
                    for i in range(start + 2, len(result) - 1):
                        if result[i : i + 2] == [audio_eos_token, vision_eos_token]:
                            end = i
                            break
                    if end is not None:
                        result = result[:start] + [vision_bos_token, video_token, vision_eos_token] + result[end + 2 :]
                else:
                    break

        for mm_token in [audio_token, image_token, video_token]:
            compressed = []
            for x in result:
                if x != mm_token or (not compressed or compressed[-1] != mm_token):
                    compressed.append(x)
            result = compressed

        return result


class Qwen3OmniMoeConditionalGenerationMixin(Qwen2_5OmniConditionalGenerationMixin):
    def _process_audio_input(
        self,
        audio_input: Qwen2_5OmniAudioFeatureInputs,
    ) -> tuple[torch.Tensor, ...]:
        input_features = audio_input["input_features"]
        # audio_feature_lengths is kept on the CPU, so the chunk layout is
        # built without reading anything back from the device.
        metadata = self.audio_tower.prepare_encoder_metadata(audio_input["audio_feature_lengths"].tolist())
        audio_features = self.audio_tower.forward_with_encoder_metadata(
            input_features.to(self.audio_tower.dtype), metadata
        )
        return audio_features.split(metadata["aftercnn_lens"])


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3OmniMoeThinkerMultiModalProcessor,
    info=Qwen3OmniMoeThinkerProcessingInfo,
    dummy_inputs=Qwen3OmniMoeThinkerDummyInputsBuilder,
)
class Qwen3OmniMoeThinkerForConditionalGeneration(
    nn.Module,
    Qwen3OmniVisionEncoderCudaGraphMixin,
    SupportsMultiModal,
    SupportsPP,
    SupportsLoRA,
    SupportsMRoPE,
    Qwen3OmniMoeConditionalGenerationMixin,
    SupportsTranscription,
    Qwen3OmniNestedSupportsQuant,
):
    # PEFT stores the expert LoRA matrices with an explicit expert dimension.
    is_3d_moe_weight: bool = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "thinker.lm_head.": "language_model.lm_head.",
            "thinker.model.": "language_model.model.",
            "thinker.": "",
        }
    )

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "attn.qkv": [
            "attn.q",
            "attn.k",
            "attn.v",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def merged_lora_spec(self):
        """Expose merged-LoRA capability derived from upstream SupportsLoRA declarations."""
        from vllm_omni.lora.capability import merged_lora_spec_from_ar_model

        return merged_lora_spec_from_ar_model(self)

    supported_languages = ISO639_1_SUPPORTED_LANGS

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        if modality.startswith("audio"):
            return "<|audio_start|><|audio_pad|><|audio_end|>"

        raise ValueError("Only image, video or audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", encoder_only: bool = False):
        super().__init__()
        from vllm_omni.platforms import current_omni_platform

        self.vllm_config = vllm_config  # needed for torch compile forward context
        hf_config = vllm_config.model_config.hf_config
        thinker_config: Qwen3OmniMoeThinkerConfig = getattr(hf_config, "thinker_config", None) or hf_config
        _ensure_thinker_architecture(thinker_config)
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = thinker_config
        self.multimodal_config = multimodal_config
        self.quant_config = quant_config

        options = getattr(vllm_config, "additional_config", None) or {}
        endpoints = options.get("duplex_encoder_endpoints")
        self.encoder_config = options.get("duplex_encoder_config")
        if self.encoder_config is not None:
            if endpoints is not None or vllm_config.parallel_config.tensor_parallel_size != 1:
                raise ValueError(
                    "duplex_encoder_config requires a single-rank Thinker without duplex_encoder_endpoints"
                )
            from vllm_omni.distributed.ec_transfer.client import validate_encoder_config

            validate_encoder_config(self.encoder_config)
        if endpoints is not None:
            from vllm_omni.distributed.ec_transfer.client import validate_encoder_endpoints

            self.encoder_endpoints = validate_encoder_endpoints(endpoints)
        else:
            self.encoder_endpoints = ()
        self.uses_encoder_engine = (not encoder_only) and (
            self.encoder_config is not None or bool(self.encoder_endpoints)
        )
        if self.uses_encoder_engine and not current_omni_platform.is_cuda():
            raise ValueError("An independent Qwen3-Omni encoder engine requires a CUDA Thinker")
        self._encoder_adapter = None

        # Pre-quantized checkpoints (modelopt NVFP4/FP8/MXFP8) only quantize
        # the Thinker LM (language model). Vision and audio encoder weights
        # remain in BF16 and have no corresponding scale tensors in the
        # checkpoint. Dynamic quantization methods (e.g. --quantization fp8)
        # should also only target the language model.

        if isinstance(quant_config, ComponentQuantizationConfig):
            audio_quant_config = quant_config.resolve("audio_tower")
            visual_quant_config = quant_config.resolve("visual")
            language_quant_config = quant_config.resolve("language_model")
        elif quant_config is not None:
            if quant_config.get_name() in PRE_QUANTIZED_METHODS:
                # Pre-quantized: only the Thinker LM is quantized.
                # Vision/audio encoder weights are BF16 with no FP8 scales;
                # passing quant_config to them causes FP8 kernels to run on
                # BF16 weights (producing garbage embeddings). Keep None.
                audio_quant_config = None
                visual_quant_config = None
                language_quant_config = quant_config
            else:
                # Dynamic quantization: scope to language_model only.
                quant_config = ComponentQuantizationConfig(
                    component_configs={"language_model": quant_config},
                    default_config=None,
                )
                vllm_config = replace(vllm_config, quant_config=quant_config)
                audio_quant_config = None
                visual_quant_config = None
                language_quant_config = quant_config.resolve("language_model")
        else:
            audio_quant_config = None
            visual_quant_config = None
            language_quant_config = None

        if self.uses_encoder_engine:
            self.audio_tower = None
        else:
            with self._mark_tower_model(vllm_config, "audio"):
                self.audio_tower = Qwen3OmniMoeAudioEncoder(
                    thinker_config.audio_config,
                    quant_config=audio_quant_config,
                    prefix=maybe_prefix(prefix, "audio_tower"),
                )

        self.use_deepstack = hasattr(thinker_config.vision_config, "deepstack_visual_indexes") and bool(
            thinker_config.vision_config.deepstack_visual_indexes
        )
        self.deepstack_num_level = (
            len(thinker_config.vision_config.deepstack_visual_indexes) if self.use_deepstack else 0
        )
        self.visual_dim = thinker_config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.uses_encoder_engine:
            self.visual = None
            if self.use_deepstack:
                self.deepstack_input_embeds = [
                    torch.zeros(
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        thinker_config.text_config.hidden_size,
                        device=vllm_config.device_config.device,
                    )
                    for _ in range(self.deepstack_num_level)
                ]
                self.deepstack_input_embeds_num_tokens = 0
        else:
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3Omni_VisionTransformer(
                    vision_config=thinker_config.vision_config,
                    norm_eps=getattr(thinker_config.text_config, "rms_norm_eps", 1e-6),
                    quant_config=visual_quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )

                # register buffer for deepstack
                if self.use_deepstack and not encoder_only:
                    # Create the buffers on the target device explicitly. They are
                    # built inside the `_mark_tower_model` block, which runs under
                    # vLLM's meta-device `no_init_weights` context when the image and
                    # video limits are both 0 (audio-only serving), so a bare
                    # torch.zeros(...) would stay on meta and the first profile_run
                    # fails with "Tensor on device meta is not on the expected device".
                    self.deepstack_input_embeds = [
                        torch.zeros(
                            vllm_config.scheduler_config.max_num_batched_tokens,
                            thinker_config.text_config.hidden_size,
                            device=vllm_config.device_config.device,
                        )
                        for _ in range(self.deepstack_num_level)
                    ]
                    self.deepstack_input_embeds_num_tokens = 0

            if not encoder_only:
                self._enable_image_encoder_cudagraph()

        if encoder_only:
            self.language_model = None
            self.make_empty_intermediate_tensors = None
        else:
            with self._mark_language_model(vllm_config):
                lm_vllm_config = vllm_config.with_hf_config(
                    thinker_config.text_config,
                    architectures=["Qwen3MoeForCausalLM"],
                )
                if language_quant_config is not quant_config:
                    lm_vllm_config = replace(lm_vllm_config, quant_config=language_quant_config)
                self.language_model = Qwen3MoeLLMForCausalLM(
                    vllm_config=lm_vllm_config,
                    prefix=maybe_prefix(prefix, "language_model"),
                )

            self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def get_encoder_adapter(self):
        if not self.uses_encoder_engine:
            return None
        if self._encoder_adapter is None:
            from .encoder_client import Qwen3OmniEncoderClient

            self._encoder_adapter = Qwen3OmniEncoderClient(
                self.vllm_config,
                encoder_config=self.encoder_config,
                encoder_endpoints=self.encoder_endpoints,
                device=self.vllm_config.device_config.device,
            )
        return self._encoder_adapter

    def close_encoder_adapter(self) -> None:
        if self._encoder_adapter is not None:
            self._encoder_adapter.close()
            self._encoder_adapter = None

    def _get_deepstack_input_embeds(
        self,
        num_tokens: int,
    ) -> IntermediateTensors | None:
        if not getattr(self, "deepstack_input_embeds", None):
            return None  # If vision tower is skipped
        if num_tokens > self.deepstack_input_embeds[0].size(0):
            self._resize_deepstack_input_embeds(num_tokens)
        n_valid = self.deepstack_input_embeds_num_tokens
        # embed_input_ids runs on unpadded length; forward uses padded num_tokens
        # (vLLM gpu_model_runner). Tail positions have no vision deepstack and must
        # be zero so we do not add stale buffer values or fail the old strict check.
        if num_tokens > n_valid:
            for idx in range(self.deepstack_num_level):
                self.deepstack_input_embeds[idx][n_valid:num_tokens].zero_()

        # get deepstack_input_embeds from buffer, and clear the buffer
        return IntermediateTensors(
            {
                f"deepstack_input_embeds_{idx}": self.deepstack_input_embeds[idx][:num_tokens]
                for idx in range(self.deepstack_num_level)
            }
        )

    def _resize_deepstack_input_embeds(self, num_tokens: int) -> None:
        self.deepstack_input_embeds = [
            torch.zeros(
                num_tokens,
                self.config.text_config.hidden_size,
                device=self.deepstack_input_embeds[0].device,
                dtype=self.deepstack_input_embeds[0].dtype,
            )
            for _ in range(self.deepstack_num_level)
        ]

    def _set_deepstack_input_embeds(self, deepstack_input_embeds: torch.Tensor) -> None:
        if not getattr(self, "deepstack_input_embeds", None):
            return

        # set deepstack_input_embeds to buffer
        num_tokens = deepstack_input_embeds.size(1)
        if num_tokens > self.deepstack_input_embeds[0].size(0):
            self._resize_deepstack_input_embeds(num_tokens)
        for idx in range(self.deepstack_num_level):
            self.deepstack_input_embeds[idx][:num_tokens].copy_(deepstack_input_embeds[idx])
        self.deepstack_input_embeds_num_tokens = num_tokens

    def _clear_deepstack_input_embeds(self, num_tokens: int) -> None:
        if not getattr(self, "deepstack_input_embeds", None):
            return
        if getattr(self, "deepstack_input_embeds_num_tokens", 0) == 0:
            return

        # clear deepstack_input_embeds in buffer (may clear past n_valid for padding)
        if num_tokens > 0:
            buf = self.deepstack_input_embeds[0].size(0)
            clear_len = min(num_tokens, buf)
            for idx in range(self.deepstack_num_level):
                self.deepstack_input_embeds[idx][:clear_len].zero_()
            self.deepstack_input_embeds_num_tokens = 0

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        mm_input_by_modality = {}

        # Preserve the order of modalities if there are multiple of them
        # from the order of kwargs.
        for input_key in kwargs:
            if input_key in ("pixel_values", "image_embeds") and "image" not in mm_input_by_modality:
                mm_input_by_modality["image"] = self._parse_and_validate_image_input(**kwargs)
            if input_key in ("pixel_values_videos", "video_embeds") and "video" not in mm_input_by_modality:
                mm_input_by_modality["video"] = self._parse_and_validate_video_input(**kwargs)
            if input_key in ("input_audio_features",) and "audio" not in mm_input_by_modality:
                mm_input_by_modality["audio"] = self._parse_and_validate_audio_input(**kwargs)
        return mm_input_by_modality

    def get_language_model(self) -> torch.nn.Module:
        return self.language_model

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        if self.uses_encoder_engine:
            return self.get_encoder_adapter().embed_multimodal(**kwargs)
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return []

        # The result multimodal_embeddings is tuple of tensors, with each
        # tensor corresponding to a multimodal data item (image or video).
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        # NOTE: It is important to iterate over the keys in this dictionary
        # to preserve the order of the modalities.
        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
            if modality == "image":
                image_embeddings = self._process_image_input(multimodal_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "video":
                video_embeddings = self._process_video_input(multimodal_input)
                multimodal_embeddings += tuple(video_embeddings)
            if modality == "audio":
                audio_embeddings = self._process_audio_input(multimodal_input)
                multimodal_embeddings += tuple(audio_embeddings)
        return multimodal_embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return self._embed_text_input_ids(
                input_ids,
                self.language_model.embed_input_ids,
                is_multimodal=is_multimodal,
            )

        # Detect interleaved audio-in-video early, since it affects
        # both the deepstack path and the final embedding merge.
        # is_multimodal from the worker may be CPU; bitwise ops need input_ids' device.
        is_mm_device = is_multimodal.to(device=input_ids.device, non_blocking=True)
        video_token_id = self.config.video_token_id
        audio_token_id = self.config.audio_token_id
        is_video = is_mm_device & (input_ids == video_token_id)
        is_audio = is_mm_device & (input_ids == audio_token_id)
        num_video = is_video.sum().item()
        num_audio = is_audio.sum().item()

        is_interleaved = check_interleaved_audio_video(is_video, is_audio, num_video, num_audio)

        # split the feat dim to obtain multi-scale visual feature
        has_vision_embeddings = [
            embeddings.shape[-1] != self.config.text_config.hidden_size for embeddings in multimodal_embeddings
        ]
        has_deepstack_embeddings = self.use_deepstack and self.deepstack_num_level > 0 and any(has_vision_embeddings)
        if has_deepstack_embeddings:
            multiscale_len = self.deepstack_num_level
            multimodal_embeddings_multiscale = []

            if is_interleaved:
                # Use input_ids-based mask for correct vision positions
                # when audio and video tokens are interleaved.
                is_vision = is_video.clone()
            else:
                is_vision = torch.zeros_like(is_multimodal)
                mm_positions = torch.nonzero(is_multimodal, as_tuple=True)[0]
                mm_position_idx = 0

            for index, embeddings in enumerate(multimodal_embeddings):
                num_tokens = embeddings.shape[0]

                # Vision embeddings
                if embeddings.shape[-1] != self.config.text_config.hidden_size:
                    visual_dim = embeddings.shape[-1] // (multiscale_len + 1)
                    multi_dim = visual_dim * multiscale_len
                    embeddings_main, embeddings_multiscale = torch.split(embeddings, [visual_dim, multi_dim], dim=-1)
                    # torch.split returns fresh views, so the `modality` tag the
                    # encoder gather attached (gpu_model_runner._gather_mm_embeddings)
                    # does not survive. merge_interleaved_embeddings groups by that
                    # tag since vLLM #46213, so carry it across the split.
                    modality = getattr(embeddings, "modality", None)
                    if modality is not None:
                        set_mm_embedding_modality(embeddings_main, modality)
                    multimodal_embeddings[index] = embeddings_main
                    multimodal_embeddings_multiscale.append(embeddings_multiscale)
                    if not is_interleaved:
                        current_positions = mm_positions[mm_position_idx : mm_position_idx + num_tokens]
                        is_vision[current_positions] = True

                # Audio embeddings
                else:
                    if not is_interleaved:
                        current_positions = mm_positions[mm_position_idx : mm_position_idx + num_tokens]
                        is_vision[current_positions] = False

                if not is_interleaved:
                    mm_position_idx += num_tokens

        if is_interleaved:
            inputs_embeds = self._embed_text_input_ids(
                input_ids,
                self.language_model.embed_input_ids,
                is_multimodal=is_multimodal,
            )
            inputs_embeds = merge_interleaved_embeddings(
                inputs_embeds,
                multimodal_embeddings,
                is_video,
                is_audio,
                is_mm_device,
            )
        else:
            # multimodal_embeddings now contains the main-scale features.
            inputs_embeds = super().embed_input_ids(
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )

        if has_deepstack_embeddings:
            deepstack_input_embeds = inputs_embeds.new_zeros(
                inputs_embeds.size(0), multiscale_len * inputs_embeds.size(1)
            )
            deepstack_input_embeds = _merge_multimodal_embeddings(
                inputs_embeds=deepstack_input_embeds,
                multimodal_embeddings=multimodal_embeddings_multiscale,
                is_multimodal=is_vision,
            )
            deepstack_input_embeds = (
                deepstack_input_embeds.view(inputs_embeds.shape[0], multiscale_len, visual_dim)
                .permute(1, 0, 2)
                .contiguous()
            )
            self._set_deepstack_input_embeds(deepstack_input_embeds)

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        capture_layer_indices: Sequence[int] | None = None,
        return_hidden_states: bool = False,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        if self.use_deepstack and inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(inputs_embeds.size(0))
        else:
            deepstack_input_embeds = None

        # HACK: Snapshot the embedding capture here, before calling the compiled language model.
        # This is needed for TP > 1, because vLLM's compile integration currently removes the
        # clone on the graph input since it's read only, and enables kernels which write the
        # residual in place, thereby causing the audio output to become corrupted.
        embedding_capture = None
        if (
            return_hidden_states
            and inputs_embeds is not None
            and _EMBEDDING_LAYER_INDEX in (capture_layer_indices or ())
        ):
            embedding_capture = inputs_embeds.clone()
            capture_layer_indices = [index for index in capture_layer_indices if index != _EMBEDDING_LAYER_INDEX]

        model_output = self.language_model.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            capture_layer_indices=capture_layer_indices,
            return_hidden_states=return_hidden_states,
            # args for deepstack
            deepstack_input_embeds=deepstack_input_embeds,
        )

        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))

        if embedding_capture is not None:
            # If we externally captured the embeddings for correct compile behavior, we need to rewrite the correct
            # value back to the corresponding location to ensure read-only clone removal doesn't corrupt values
            if isinstance(model_output, IntermediateTensors):
                model_output[_get_capture_key(_EMBEDDING_LAYER_INDEX)] = embedding_capture
            else:
                model_output[-1]["hidden_states"]["layers"][_EMBEDDING_LAYER_INDEX] = embedding_capture

        if isinstance(model_output, IntermediateTensors):
            return model_output
        hidden_states, captured_hidden_states = model_output
        if capture_layer_indices is None and not return_hidden_states:
            # No capture requested. Return a bare tensor: stock vLLM's
            # GPUModelRunner indexes the forward output directly, so a tuple
            # here breaks non-staged runs that resolve this class through the
            # global registry (e.g. plain `vllm serve` of the thinker).
            return hidden_states
        return hidden_states, captured_hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.uses_encoder_engine:
            weights = (
                (name, weight)
                for name, weight in weights
                if not name.startswith(("thinker.visual.", "thinker.audio_tower.", "visual.", "audio_tower."))
            )
        loader = AutoWeightsLoader(self)
        loaded_weights = loader.load_weights(
            weights,
            mapper=(self.hf_to_vllm_mapper) | WeightsMapper(orig_to_new_prefix={"talker.": None, "code2wav.": None}),
        )

        return loaded_weights

    def _compute_audio_token_count(self, audio_feature_length: int) -> int:
        """Compute audio tokens from feature length using Qwen3-Omni formula."""
        return _get_feat_extract_output_lengths(torch.tensor([audio_feature_length])).item()

    def _get_audio_for_video_mapping(self, mm_features: list[MultiModalFeatureSpec]) -> tuple[dict[int, int], set[int]]:
        """
        Map video offset -> paired audio_feature_length for use_audio_in_video.

        When use_audio_in_video=True, audio is interleaved within video.
        The pairing is based on feature order in mm_features.

        Returns:
            Tuple of (video_offset -> audio_feature_length mapping,
                      set of paired audio offsets to skip)
        """
        videos_with_audio = [
            f
            for f in mm_features
            if f.modality == "video" and f.data.get("use_audio_in_video") and f.data["use_audio_in_video"].data.item()
        ]
        audios = [f for f in mm_features if f.modality == "audio"]

        mapping: dict[int, int] = {}
        paired_audio_offsets: set[int] = set()
        for i, video_f in enumerate(videos_with_audio):
            if i < len(audios):
                audio_len = audios[i].data["audio_feature_lengths"].data.item()
                mapping[video_f.mm_position.offset] = audio_len
                paired_audio_offsets.add(audios[i].mm_position.offset)
        return mapping, paired_audio_offsets

    def iter_mm_features(self, mm_features: list[MultiModalFeatureSpec]) -> Iterator[tuple[int, str, dict[str, Any]]]:
        """
        Iterate over multimodal features sorted by position offset.

        Yields: (offset, modality, feature_data) where feature_data contains:
        - image: {"grid_t", "grid_h", "grid_w", "t_factor",
                  "placeholder_len"}
        - video: {"grid_t", "grid_h", "grid_w", "t_factor",
                  "use_audio_in_video", "audio_feature_length",
                  "placeholder_len"}
        - audio: {"audio_feature_length", "placeholder_len"}
        """
        config = self.config
        spatial_merge_size = config.vision_config.spatial_merge_size
        position_id_per_seconds = config.position_id_per_seconds

        sorted_features = sorted(mm_features, key=lambda f: f.mm_position.offset)
        audio_for_video, paired_audio_offsets = self._get_audio_for_video_mapping(sorted_features)

        for mm_feature in sorted_features:
            offset = mm_feature.mm_position.offset
            modality = mm_feature.modality

            if modality == "image":
                t, h, w = mm_feature.data["image_grid_thw"].data.tolist()
                yield (
                    offset,
                    "image",
                    {
                        "grid_t": t,
                        "grid_h": h // spatial_merge_size,
                        "grid_w": w // spatial_merge_size,
                        "t_factor": position_id_per_seconds,
                        "placeholder_len": mm_feature.mm_position.length,
                    },
                )
            elif modality == "video":
                t, h, w = mm_feature.data["video_grid_thw"].data.tolist()
                second_per_grid_ts = 2.0
                if mm_feature.data.get("second_per_grid_ts"):
                    second_per_grid_ts = mm_feature.data["second_per_grid_ts"].data.item()
                use_audio_in_video = bool(
                    mm_feature.data.get("use_audio_in_video") and mm_feature.data["use_audio_in_video"].data.item()
                )

                yield (
                    offset,
                    "video",
                    {
                        "grid_t": t,
                        "grid_h": h // spatial_merge_size,
                        "grid_w": w // spatial_merge_size,
                        "t_factor": second_per_grid_ts * position_id_per_seconds,
                        "use_audio_in_video": use_audio_in_video,
                        "audio_feature_length": audio_for_video.get(offset),
                        "placeholder_len": mm_feature.mm_position.length,
                    },
                )
            elif modality == "audio":
                if offset not in paired_audio_offsets:
                    audio_len = mm_feature.data["audio_feature_lengths"].data.item()
                    yield (
                        offset,
                        "audio",
                        {
                            "audio_feature_length": audio_len,
                            "placeholder_len": mm_feature.mm_position.length,
                        },
                    )

    def _compute_interleaved_positions(self, start_idx: int, data: dict[str, Any]) -> tuple[np.ndarray, int]:
        """
        Compute positions for interleaved video+audio using Qwen3 token-by-token
        interleaving logic.

        Returns: (position_ids [3, N], total_token_count)
        """
        grid_t = data["grid_t"]
        grid_h = data["grid_h"]
        grid_w = data["grid_w"]
        t_factor = data["t_factor"]
        num_video = grid_t * grid_h * grid_w
        placeholder_len = data.get("placeholder_len")
        if placeholder_len is None:
            audio_feature_length = data["audio_feature_length"]
            audio_len = self._compute_audio_token_count(audio_feature_length)
        else:
            audio_len = max(0, int(placeholder_len) - num_video - 2)

        h_index = np.tile(np.arange(grid_h).reshape(1, -1, 1), (grid_t, 1, grid_w)).flatten()
        w_index = np.tile(np.arange(grid_w).reshape(1, 1, -1), (grid_t, grid_h, 1)).flatten()
        t_index_raw = np.arange(grid_t)
        t_index_scaled = (t_index_raw * t_factor).astype(np.int64)
        t_index = np.repeat(t_index_scaled, grid_h * grid_w)

        video_pos = np.stack([t_index, h_index, w_index]) + start_idx
        audio_pos = np.broadcast_to(np.arange(audio_len), (3, audio_len)) + start_idx

        video_t_values = video_pos[0]
        audio_t_values = audio_pos[0]

        pos_ids_list: list[np.ndarray] = []
        video_idx, audio_idx = 0, 0
        while video_idx < num_video and audio_idx < audio_len:
            if video_t_values[video_idx] <= audio_t_values[audio_idx]:
                pos_ids_list.append(video_pos[:, video_idx : video_idx + 1])
                video_idx += 1
            else:
                pos_ids_list.append(audio_pos[:, audio_idx : audio_idx + 1])
                audio_idx += 1

        if video_idx < num_video:
            pos_ids_list.append(video_pos[:, video_idx:])
        if audio_idx < audio_len:
            pos_ids_list.append(audio_pos[:, audio_idx:])

        total_tokens = num_video + audio_len
        return np.concatenate(pos_ids_list, axis=1), total_tokens

    @classmethod
    def get_speech_to_text_config(cls, model_config: ModelConfig, task_type: str) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config, processor_cls=Qwen3OmniMoeProcessor)
        return SpeechToTextConfig(
            max_audio_clip_s=processor.feature_extractor.chunk_length,
            sample_rate=processor.feature_extractor.sampling_rate,
            min_energy_split_window_size=None,
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        """
        Construct a transcription/translation prompt for Qwen3-Omni.
        """
        audio = stt_params.audio
        stt_config = stt_params.stt_config
        model_config = stt_params.model_config
        language = stt_params.language
        task_type = stt_params.task_type
        to_language = stt_params.to_language
        request_prompt = stt_params.request_prompt
        # Transcribe this audio [into <language>] | for transcription
        # Translate this audio [from <language> into <to_language>] | for translation
        instruction = "Transcribe" if task_type == "transcribe" else "Translate"
        instruction += " this audio"

        # Default to_language to English for translation
        if task_type == "translate" and to_language is None:
            to_language = "en"

        # Get full language names from supported_languages mapping
        full_lang_name = cls.supported_languages.get(language, "")
        full_lang_name_to = cls.supported_languages.get(to_language, "")

        if task_type == "transcribe" and full_lang_name:
            instruction += f" into {full_lang_name}"
        elif task_type == "translate":
            if full_lang_name:
                instruction += f" from {full_lang_name}"
            if full_lang_name_to:
                instruction += f" into {full_lang_name_to}"

        instruction += "."

        if request_prompt:
            instruction += f" {request_prompt}"

        processor = cached_processor_from_config(model_config, processor_cls=Qwen3OmniMoeProcessor)
        # Audio placeholder format: <|audio_start|><|audio_pad|><|audio_end|>
        audio_placeholder = "<|audio_start|><|audio_pad|><|audio_end|>"
        user_content = f"{audio_placeholder}{instruction}"

        messages = [{"role": "user", "content": user_content}]
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        audio_data = (audio, stt_config.sample_rate)
        prompts_dict = {"multi_modal_data": {"audio": audio_data}, "prompt": prompt}
        return cast(PromptType, prompts_dict)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
        **kwargs,
    ) -> tuple[torch.Tensor, int]:
        """Compute M-RoPE input positions using mm_features directly."""
        seq_len = len(input_tokens)

        llm_pos_ids_list: list[np.ndarray] = []
        feature_summaries: list[dict[str, Any]] = []
        st = 0

        for offset, modality, data in self.iter_mm_features(mm_features):
            feature_summaries.append(
                {
                    "offset": offset,
                    "modality": modality,
                    "placeholder_len": data.get("placeholder_len"),
                    "use_audio_in_video": data.get("use_audio_in_video"),
                }
            )
            text_len = offset - st
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0

            if text_len > 0:
                llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)
                st_idx += text_len

            if modality == "audio":
                audio_tokens = self._compute_audio_token_count(data["audio_feature_length"])
                audio_pos = np.broadcast_to(np.arange(audio_tokens), (3, audio_tokens)) + st_idx
                llm_pos_ids_list.append(audio_pos)
                st = offset + int(data.get("placeholder_len", audio_tokens))

            elif modality == "image":
                grid_t = data["grid_t"]
                grid_h = data["grid_h"]
                grid_w = data["grid_w"]
                t_factor = data["t_factor"]

                grid_indices = np.indices((grid_t, grid_h, grid_w))
                if t_factor != 1.0:
                    grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)
                llm_pos_ids_list.append(grid_indices.reshape(3, -1) + st_idx)

                image_len = grid_t * grid_h * grid_w
                st = offset + int(data.get("placeholder_len", image_len))

            elif modality == "video":
                grid_t = data["grid_t"]
                grid_h = data["grid_h"]
                grid_w = data["grid_w"]
                t_factor = data["t_factor"]

                if not data["use_audio_in_video"]:
                    grid_indices = np.indices((grid_t, grid_h, grid_w))
                    if t_factor != 1.0:
                        grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)
                    llm_pos_ids_list.append(grid_indices.reshape(3, -1) + st_idx)

                    video_len = grid_t * grid_h * grid_w
                    st = offset + int(data.get("placeholder_len", video_len))
                else:
                    audio_bos_pos = np.broadcast_to(np.array([st_idx]), (3, 1))
                    llm_pos_ids_list.append(audio_bos_pos)
                    st_idx += 1

                    pos_ids, token_count = self._compute_interleaved_positions(st_idx, data)
                    llm_pos_ids_list.append(pos_ids)
                    st_idx = int(pos_ids.max()) + 1

                    eos_pos = np.broadcast_to(np.array([st_idx]), (3, 1))
                    llm_pos_ids_list.append(eos_pos)

                    st = offset + int(data.get("placeholder_len", token_count + 2))

        if st < seq_len:
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            text_len = seq_len - st
            llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        if llm_positions.shape[1] != seq_len:
            raise RuntimeError(
                "Position ids length mismatch with input ids length: "
                f"positions={llm_positions.shape[1]}, input_ids={seq_len}, "
                f"features={feature_summaries}"
            )

        mrope_position_delta = int(llm_positions.max()) + 1 - seq_len
        return torch.from_numpy(llm_positions), mrope_position_delta

    def get_mm_mapping(self) -> MultiModelKeys:
        """
        Get the module prefix in multimodal models
        """
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.merger",
            tower_model=["visual.", "audio_tower."],
        )
