# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# TODO replace this with vLLM implementation
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.normalization import AdaLayerNormContinuous
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.quantization.component_config import safe_quant_config

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.cache.base import CachedTransformer
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.hsdp_utils import is_transformer_block_module
from vllm_omni.diffusion.distributed.parallel_state import get_classifier_free_guidance_world_size
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,
    SequenceParallelOutput,
)
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.layers.fused_qk_norm_rope import (
    QK_NORM_ROPE_TABLE_KEY,
    _fused_cuda_supported,
    fused_joint_qkv_norm_rope,
    fused_qk_norm_rope,
    fused_qk_norm_rope_min_tokens,
    pack_qk_norm_rope_table,
)
from vllm_omni.diffusion.layers.qwen_select01_modulation import (
    can_use_qwen_select01_triton,
    fused_layernorm_select01,
    fused_residual_layernorm_select01,
    select01_modulation_native,
)
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.diffusion.mixfusion.packed_attention import (
    MIXFUSION_PLAN_KEY,
    MIXFUSION_STREAMS_KEY,
)
from vllm_omni.diffusion.mixfusion.plan import (
    ChunkedOutput,
    MixFusionChunkOutputs,
    MixFusionExpandArg,
    MixFusionExpandRows,
    MixFusionImageRequest,
    MixFusionRoot,
    PerRequestOutput,
)
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# Default token gate: fuse only when B*S >= this; below it host launch overhead
# dominates (#7780). VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS overrides it for both
# the joint and the per-stream path (0 = always fuse; a very large value disables
# fusion), read at forward time.
_FUSED_MIN_TOKENS = 2048


def _fused_min_tokens() -> int:
    return fused_qk_norm_rope_min_tokens(_FUSED_MIN_TOKENS)


def _packed_qk_norm_rope_table(
    vid_freqs: torch.Tensor,
    txt_freqs: torch.Tensor,
    batch_size: int,
    activation_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Pack text/image frequencies into a text-first ``[B*S, D]`` FP32 table.

    Same coefficients and token gate as the per-stream fusion, including the
    ``VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS`` override. ``None`` when the CUDA
    kernel would not run or the joint sequence ``B*(S_txt+S_img)`` is below the
    gate.
    """
    if vid_freqs.dim() == 3:
        # Per-row RoPE tables (MixFusion's chunk-stacked layout): text rows
        # are per request while image rows are per chunk, so one joint table
        # cannot serve both streams.
        return None
    freqs = torch.cat((txt_freqs, vid_freqs), dim=0)
    if batch_size * freqs.shape[0] < _fused_min_tokens():
        return None
    return pack_qk_norm_rope_table(
        freqs.real, freqs.imag, batch_size, dtype=torch.float32, activation_dtype=activation_dtype
    )


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:
        # Inference tensors do not expose version counters.
        return None


def _is_cuda_graph_capturing() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except RuntimeError:
        # Fail closed when the CUDA runtime cannot report capture state.
        return True


@dataclass(eq=False)
class _QwenImageModulationCacheKey:
    timestep: torch.Tensor
    timestep_version: int | None
    guidance: torch.Tensor | None
    guidance_version: int | None
    additional_t_cond: torch.Tensor | None
    additional_t_cond_version: int | None
    hidden_dtype: torch.dtype
    hidden_device: torch.device

    def matches(self, other: _QwenImageModulationCacheKey) -> bool:
        return (
            self.timestep is other.timestep
            and self.timestep_version == other.timestep_version
            and self.guidance is other.guidance
            and self.guidance_version == other.guidance_version
            and self.additional_t_cond is other.additional_t_cond
            and self.additional_t_cond_version == other.additional_t_cond_version
            and self.hidden_dtype == other.hidden_dtype
            and self.hidden_device == other.hidden_device
        )


def _make_qwen_image_modulation_cache_key(
    timestep: torch.Tensor | None,
    guidance: torch.Tensor | None,
    additional_t_cond: torch.Tensor | None,
    hidden_states: torch.Tensor,
) -> _QwenImageModulationCacheKey | None:
    if torch.compiler.is_compiling() or torch.is_grad_enabled() or _is_cuda_graph_capturing():
        return None
    if timestep is None or not isinstance(timestep, torch.Tensor):
        return None
    if guidance is not None and not isinstance(guidance, torch.Tensor):
        return None
    if additional_t_cond is not None and not isinstance(additional_t_cond, torch.Tensor):
        return None
    return _QwenImageModulationCacheKey(
        timestep=timestep,
        timestep_version=_tensor_version(timestep),
        guidance=guidance,
        guidance_version=None if guidance is None else _tensor_version(guidance),
        additional_t_cond=additional_t_cond,
        additional_t_cond_version=None if additional_t_cond is None else _tensor_version(additional_t_cond),
        hidden_dtype=hidden_states.dtype,
        hidden_device=hidden_states.device,
    )


def _qwen_image_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    norm_q: nn.Module,
    norm_k: nn.Module,
    freqs: torch.Tensor,
    rope: RotaryEmbedding,
    eps: float,
    *,
    use_fused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    rotary_dim = freqs.shape[-1] * 2
    batch, seq_len, num_heads, _ = q.shape
    tokens = batch * seq_len
    if (
        use_fused
        and tokens >= _fused_min_tokens()
        and _fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved=True)
    ):
        num_kv_heads = k.shape[2]
        rope_table = torch.cat((freqs.real, freqs.imag), dim=-1)
        if rope_table.dim() == 3:
            # Per-token freqs (mixfusion): every batch row carries its own
            # positions, so no shared-table expand is needed.
            rope_table = rope_table.reshape(tokens, rotary_dim)
        else:
            rope_table = rope_table.unsqueeze(0).expand(batch, -1, -1).reshape(tokens, rotary_dim)
        fused_q, fused_k = fused_qk_norm_rope(
            q.reshape(tokens, num_heads, head_dim),
            k.reshape(tokens, num_kv_heads, head_dim),
            norm_q.weight,
            norm_k.weight,
            rope_table,
            eps,
            interleaved=True,
        )
        return (
            fused_q.reshape(batch, seq_len, num_heads, head_dim),
            fused_k.reshape(batch, seq_len, num_kv_heads, head_dim),
        )

    # Eager path: BF16/activation-dtype RotaryEmbedding on every device.
    # CUDA used to call FP32 complex multiply here; that matches the Diffusers
    # helper in unit tests but drops Omni vs Diffusers pipeline PSNR (#7494).
    q = norm_q(q)
    k = norm_k(k)
    cos = torch.real(freqs).to(q.dtype)
    sin = torch.imag(freqs).to(q.dtype)
    if cos.dim() == 3:
        # Per-token freqs (mixfusion): each batch row has its own positions,
        # but the rope kernels strip a 3-D cos down to cos[0] assuming a shared
        # table — flatten to per-token rows so every row keeps its own angle.
        kv_heads = k.shape[2]
        q = rope(
            q.reshape(tokens, num_heads, head_dim),
            cos.reshape(tokens, -1),
            sin.reshape(tokens, -1),
        ).reshape(q.shape)
        k = rope(
            k.reshape(tokens, kv_heads, head_dim),
            cos.reshape(tokens, -1),
            sin.reshape(tokens, -1),
        ).reshape(k.shape)
        return q, k
    return rope(q, cos, sin), rope(k, cos, sin)


def _normalize_qwen_image_weight_name(name: str) -> str:
    name = name.removeprefix("transformer.")
    if ".to_out.0." in name:
        name = name.replace(".to_out.0.", ".to_out.")
    return name


def _resolve_qwen_image_lookup_name(
    name: str,
    stacked_params_mapping: list[tuple[str, str, str]],
) -> tuple[str, str | None]:
    lookup_name = _normalize_qwen_image_weight_name(name)
    for param_name, weight_name, shard_id in stacked_params_mapping:
        if weight_name not in lookup_name or param_name in lookup_name:
            continue
        return lookup_name.replace(weight_name, param_name), shard_id
    return lookup_name, None


_ROPE_FREQS_CACHE_SIZE = 16
_RopeFreqsCache = OrderedDict[tuple[object, ...], torch.Tensor]


def _cached_rope_freqs(
    cache: _RopeFreqsCache,
    key: tuple[object, ...],
    compute: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Bounded per-module cache for rope frequency tables.

    A method-level ``functools.lru_cache`` keys on ``self`` and keeps the module
    and its device tensors alive after the engine shuts down (#8016).
    """
    freqs = cache.get(key)
    if freqs is not None:
        cache.move_to_end(key)
        return freqs

    freqs = compute()
    cache[key] = freqs
    if len(cache) > _ROPE_FREQS_CACHE_SIZE:
        cache.popitem(last=False)
    return freqs


class ImageRopePrepare(nn.Module):
    """Prepares image hidden_states and RoPE embeddings for sequence parallel.

    This module encapsulates the input linear projection and RoPE computation.
    Similar to Z-Image's UnifiedPrepare, this creates a module boundary where
    _sp_plan can shard outputs via split_output=True.

    The key insight is that hidden_states and vid_freqs must be sharded together
    to maintain dimension alignment for RoPE computation in attention layers.

    Note: Our _sp_plan corresponds to diffusers' _cp_plan (Context Parallelism).
    """

    def __init__(self, img_in: nn.Module, pos_embed: nn.Module):
        super().__init__()
        self.img_in = img_in
        self.pos_embed = pos_embed

    def forward(
        self,
        hidden_states: torch.Tensor,
        img_shapes: list[tuple[int, int, int]],
        txt_seq_lens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare hidden_states and RoPE for SP.

        Args:
            hidden_states: [batch, img_seq_len, channels]
            img_shapes: List of (frame, height, width) tuples
            txt_seq_lens: List of text sequence lengths

        Returns:
            hidden_states: Processed hidden states [batch, img_seq_len, dim]
            vid_freqs: Image RoPE frequencies [img_seq_len, rope_dim]
            txt_freqs: Text RoPE frequencies [txt_seq_len, rope_dim]

        Note: _sp_plan will shard hidden_states and vid_freqs via split_output=True
              txt_freqs is kept replicated for dual-stream attention
        """
        # Apply input projection
        hidden_states = self.img_in(hidden_states)

        # Compute RoPE embeddings
        image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)
        vid_freqs, txt_freqs = image_rotary_emb

        return hidden_states, vid_freqs, txt_freqs


class ModulateIndexPrepare(nn.Module):
    """Prepares modulate_index for sequence parallel when zero_cond_t is enabled.

    This module encapsulates the creation of modulate_index tensor, which is used
    to select different conditioning parameters (shift/scale/gate) for different
    token positions in image editing tasks.

    Similar to Z-Image's UnifiedPrepare and ImageRopePrepare, this creates a module
    boundary where _sp_plan can shard the output via split_output=True.

    The modulate_index must be sharded along the sequence dimension to match the
    sharded hidden_states in SP mode.

    Note: Our _sp_plan corresponds to diffusers' _cp_plan (Context Parallelism).
    """

    def __init__(self, zero_cond_t: bool = False):
        super().__init__()
        self.zero_cond_t = zero_cond_t

    def forward(
        self,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare timestep and modulate_index for SP.

        Args:
            timestep: Timestep tensor [batch]
            img_shapes: List of image shape tuples per batch item.
                Each item is a list of (frame, height, width) tuples.
                For edit models: [[source_shape], [target_shape1, target_shape2, ...]]

        Returns:
            timestep: Doubled timestep if zero_cond_t, else original [batch] or [2*batch]
            modulate_index: Token condition index [batch, seq_len] if zero_cond_t, else None
                - index=0: source image tokens (use normal timestep conditioning)
                - index=1: target image tokens (use zero timestep conditioning)

        Note: _sp_plan will shard modulate_index via split_output=True when SP is enabled.
              The modulate_index sequence dimension must match hidden_states after sharding.
        """
        if self.zero_cond_t:
            # Double the timestep: [timestep, timestep * 0]
            # This creates two sets of conditioning parameters in AdaLayerNorm
            timestep = torch.cat([timestep, timestep * 0], dim=0)

            # Create modulate_index to select conditioning per token position
            # - First image (sample[0]): source image, use index=0 (normal timestep)
            # - Remaining images (sample[1:]): target images, use index=1 (zero timestep)
            modulate_index = torch.tensor(
                [[0] * prod(sample[0]) + [1] * sum([prod(s) for s in sample[1:]]) for sample in img_shapes],
                device=timestep.device,
                dtype=torch.int,
            )
            return timestep, modulate_index

        return timestep, None


class QwenTimestepProjEmbeddings(nn.Module):
    def __init__(
        self,
        embedding_dim,
        use_additional_t_cond: bool = False,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()

        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        # Time embedding MLP is kept full precision (quant_config=None) —
        # small layers that feed per-block modulation; precision-sensitive
        # (see #2728).
        self.timestep_embedder.linear_1 = ReplicatedLinear(
            256,
            embedding_dim,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="timestep_embedder.linear_1",
        )
        self.timestep_embedder.linear_2 = ReplicatedLinear(
            embedding_dim,
            embedding_dim,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="timestep_embedder.linear_2",
        )
        self.use_additional_t_cond = use_additional_t_cond
        if use_additional_t_cond:
            self.addition_t_embedding = nn.Embedding(2, embedding_dim)

    def forward(self, timestep, hidden_states, addition_t_cond=None):
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))  # (N, D)

        conditioning = timesteps_emb
        if self.use_additional_t_cond:
            if addition_t_cond is None:
                raise ValueError("When additional_t_cond is True, addition_t_cond must be provided.")
            addition_t_emb = self.addition_t_embedding(addition_t_cond)
            addition_t_emb = addition_t_emb.to(dtype=hidden_states.dtype)
            conditioning = conditioning + addition_t_emb

        return conditioning


class QwenEmbedLayer3DRope(nn.Module):
    def __init__(self, theta: int, axes_dim: list[int], scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        pos_index = torch.arange(4096)
        neg_index = torch.arange(4096).flip(0) * -1 - 1
        self.pos_freqs = torch.cat(
            [
                self.rope_params(pos_index, self.axes_dim[0], self.theta),
                self.rope_params(pos_index, self.axes_dim[1], self.theta),
                self.rope_params(pos_index, self.axes_dim[2], self.theta),
            ],
            dim=1,
        )
        self.neg_freqs = torch.cat(
            [
                self.rope_params(neg_index, self.axes_dim[0], self.theta),
                self.rope_params(neg_index, self.axes_dim[1], self.theta),
                self.rope_params(neg_index, self.axes_dim[2], self.theta),
            ],
            dim=1,
        )

        self.scale_rope = scale_rope
        self._freqs_cache: _RopeFreqsCache = OrderedDict()

    def rope_params(self, index, dim, theta=10000):
        """
        Args:
            index: [0, 1, 2, 3] 1D Tensor representing the position index of the token
        """
        assert dim % 2 == 0
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)))
        freqs = torch.polar(torch.ones_like(freqs), freqs)
        return freqs

    def forward(self, video_fhw, txt_seq_lens, device):
        """
        Args: video_fhw: [frame, height, width] a list of 3 integers representing the shape of the video Args:
        txt_length: [bs] a list of 1 integers representing the length of the text
        """
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)

        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]

        vid_freqs = []
        max_vid_index = 0
        layer_num = len(video_fhw) - 1
        for idx, fhw in enumerate(video_fhw):
            frame, height, width = fhw
            if idx != layer_num:
                video_freq = self._compute_video_freqs(frame, height, width, idx)
            else:
                ### For the condition image, we set the layer index to -1
                video_freq = self._compute_condition_freqs(frame, height, width)
            video_freq = video_freq.to(device)
            vid_freqs.append(video_freq)

            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)

        max_vid_index = max(max_vid_index, layer_num)
        max_len = max(txt_seq_lens)
        txt_freqs = self.pos_freqs[max_vid_index : max_vid_index + max_len, ...]
        vid_freqs = torch.cat(vid_freqs, dim=0)

        return vid_freqs, txt_freqs

    def _compute_video_freqs(self, frame, height, width, idx=0):
        return _cached_rope_freqs(
            self._freqs_cache,
            ("video", frame, height, width, idx),
            lambda: self._build_video_freqs(frame, height, width, idx),
        )

    def _build_video_freqs(self, frame, height, width, idx=0):
        seq_lens = frame * height * width
        freqs_pos = self.pos_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_neg = self.neg_freqs.split([x // 2 for x in self.axes_dim], dim=1)

        freqs_frame = freqs_pos[0][idx : idx + frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        if self.scale_rope:
            freqs_height = torch.cat([freqs_neg[1][-(height - height // 2) :], freqs_pos[1][: height // 2]], dim=0)
            freqs_height = freqs_height.view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat([freqs_neg[2][-(width - width // 2) :], freqs_pos[2][: width // 2]], dim=0)
            freqs_width = freqs_width.view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)

        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()

    def _compute_condition_freqs(self, frame, height, width):
        return _cached_rope_freqs(
            self._freqs_cache,
            ("condition", frame, height, width),
            lambda: self._build_condition_freqs(frame, height, width),
        )

    def _build_condition_freqs(self, frame, height, width):
        seq_lens = frame * height * width
        freqs_pos = self.pos_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_neg = self.neg_freqs.split([x // 2 for x in self.axes_dim], dim=1)

        freqs_frame = freqs_neg[0][-1:].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        if self.scale_rope:
            freqs_height = torch.cat([freqs_neg[1][-(height - height // 2) :], freqs_pos[1][: height // 2]], dim=0)
            freqs_height = freqs_height.view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat([freqs_neg[2][-(width - width // 2) :], freqs_pos[2][: width // 2]], dim=0)
            freqs_width = freqs_width.view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)

        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()


class QwenEmbedRope(nn.Module):
    def __init__(self, theta: int, axes_dim: list[int], scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        pos_index = torch.arange(4096)
        neg_index = torch.arange(4096).flip(0) * -1 - 1
        self.pos_freqs = torch.cat(
            [
                self.rope_params(pos_index, self.axes_dim[0], self.theta),
                self.rope_params(pos_index, self.axes_dim[1], self.theta),
                self.rope_params(pos_index, self.axes_dim[2], self.theta),
            ],
            dim=1,
        )
        self.neg_freqs = torch.cat(
            [
                self.rope_params(neg_index, self.axes_dim[0], self.theta),
                self.rope_params(neg_index, self.axes_dim[1], self.theta),
                self.rope_params(neg_index, self.axes_dim[2], self.theta),
            ],
            dim=1,
        )

        # DO NOT USING REGISTER BUFFER HERE, IT WILL CAUSE COMPLEX NUMBERS LOSE ITS IMAGINARY PART
        self.scale_rope = scale_rope
        self._freqs_cache: _RopeFreqsCache = OrderedDict()

    def rope_params(self, index: torch.Tensor, dim: int, theta: int = 10000):
        """
        Args:
            index (`torch.Tensor`): [0, 1, 2, 3] 1D Tensor representing the position index of the token
            dim (`int`): Dimension for the rope parameters
            theta (`int`): Theta parameter for rope
        """
        assert dim % 2 == 0
        freqs = torch.outer(
            index,
            1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)),
        )
        freqs = torch.polar(torch.ones_like(freqs), freqs)
        return freqs

    def forward(self, video_fhw, txt_seq_lens, device):
        """
        Args: video_fhw: [frame, height, width] a list of 3 integers representing the shape of the video Args:
        txt_length: [bs] a list of 1 integers representing the length of the text
        """
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)

        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]

        vid_freqs = []
        max_vid_index = 0
        for idx, fhw in enumerate(video_fhw):
            frame, height, width = fhw
            video_freq = self._compute_video_freqs(frame, height, width, idx)
            video_freq = video_freq.to(device)
            vid_freqs.append(video_freq)

            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)

        max_len = max(txt_seq_lens)
        txt_freqs = self.pos_freqs[max_vid_index : max_vid_index + max_len, ...]
        vid_freqs = torch.cat(vid_freqs, dim=0)

        return vid_freqs, txt_freqs

    def _compute_video_freqs(self, frame, height, width, idx=0):
        return _cached_rope_freqs(
            self._freqs_cache,
            (frame, height, width, idx),
            lambda: self._build_video_freqs(frame, height, width, idx),
        )

    def _build_video_freqs(self, frame, height, width, idx=0):
        seq_lens = frame * height * width
        freqs_pos = self.pos_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_neg = self.neg_freqs.split([x // 2 for x in self.axes_dim], dim=1)

        freqs_frame = freqs_pos[0][idx : idx + frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        if self.scale_rope:
            freqs_height = torch.cat(
                [freqs_neg[1][-(height - height // 2) :], freqs_pos[1][: height // 2]],
                dim=0,
            )
            freqs_height = freqs_height.view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat(
                [freqs_neg[2][-(width - width // 2) :], freqs_pos[2][: width // 2]],
                dim=0,
            )
            freqs_width = freqs_width.view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)

        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()


class ColumnParallelApproxGELU(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        approximate: str,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.proj = ColumnParallelLinear(
            dim_in,
            dim_out,
            bias=bias,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj" if prefix else "proj",
        )
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return F.gelu(x, approximate=self.approximate)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int | None = None,
        mult: int = 4,
        activation_fn: str = "gelu-approximate",
        inner_dim: int | None = None,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        assert activation_fn == "gelu-approximate", "Only gelu-approximate is supported."

        inner_dim = inner_dim or int(dim * mult)
        dim_out = dim_out or dim

        layers: list[nn.Module] = [
            ColumnParallelApproxGELU(
                dim,
                inner_dim,
                approximate="tanh",
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.net.0",
            ),
            nn.Identity(),  # placeholder for weight loading
            RowParallelLinear(
                inner_dim,
                dim_out,
                input_is_parallel=True,
                return_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.net.2",
            ),
        ]

        self.net = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class _ReferenceAdaLayerNorm(AdaLayerNorm):
    """Keep PyTorch reduction and activation rounding in the eager reference."""

    def forward_cuda(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x, scale, shift)


class _ReferenceTextQKVMethod(UnquantizedLinearMethod):
    """Separate text GEMMs while retaining packed weights and LoRA dispatch."""

    def __init__(self, original: UnquantizedLinearMethod):
        # Preserve the configured GEMM provider instead of selecting a new one.
        self._gemm_impl = original._gemm_impl

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if envs.VLLM_BATCH_INVARIANT or x.device.type != "cuda" or x.dtype != torch.bfloat16:
            return super().apply(layer, x, bias)
        sizes = layer.output_partition_sizes
        weights = layer.weight.split(sizes, dim=0)
        biases = bias.split(sizes, dim=0) if bias is not None else [None] * len(sizes)
        return torch.cat([self._gemm_impl(layer, x, w, b) for w, b in zip(weights, biases)], dim=-1)


def _reference_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    norm_q: nn.Module,
    norm_k: nn.Module,
    freqs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply reference rounding with shared or per-row complex RoPE tables."""
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

    q_shape, k_shape = q.shape, k.shape
    q, k = norm_q(q), norm_k(k)
    if freqs.ndim == 3:
        # The reference helper broadcasts a shared [S, D/2] table. Flatten
        # rows into tokens so each MixFusion chunk keeps its own positions.
        q = q.flatten(0, 1).unsqueeze(0)
        k = k.flatten(0, 1).unsqueeze(0)
        freqs = freqs.flatten(0, 1)
    # FP32 complex rotation belongs outside compiled/FA paths (#7494).
    return (
        apply_rotary_emb_qwen(q, freqs, use_real=False).reshape(q_shape),
        apply_rotary_emb_qwen(k, freqs, use_real=False).reshape(k_shape),
    )


def _reference_norm_rope(
    value: torch.Tensor,
    norm: nn.Module,
    freqs: torch.Tensor,
) -> torch.Tensor:
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

    shape = value.shape
    value = norm(value)
    if freqs.ndim == 3:
        value = value.flatten(0, 1).unsqueeze(0)
        freqs = freqs.flatten(0, 1)
    return apply_rotary_emb_qwen(value, freqs, use_real=False).reshape(shape)


def _qwen_image_norm_rope(
    value: torch.Tensor,
    norm: nn.Module,
    freqs: torch.Tensor,
    rope: RotaryEmbedding,
) -> torch.Tensor:
    value = norm(value)
    cos = torch.real(freqs).to(value.dtype)
    sin = torch.imag(freqs).to(value.dtype)
    if cos.dim() == 3:
        shape = value.shape
        tokens = shape[0] * shape[1]
        value = rope(
            value.reshape(tokens, shape[2], shape[3]),
            cos.reshape(tokens, -1),
            sin.reshape(tokens, -1),
        )
        return value.reshape(shape)
    return rope(value, cos, sin)


def _split_qkv_projection(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    query_tokens: int | None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    method = getattr(layer, "quant_method", None)
    assert type(layer) is QKVParallelLinear
    assert type(method) in (UnquantizedLinearMethod, _ReferenceTextQKVMethod)
    sizes = layer.output_partition_sizes
    weights = layer.weight.split(sizes, dim=0)
    biases = layer.bias.split(sizes, dim=0) if layer.bias is not None else (None, None, None)
    query = None
    if query_tokens is not None:
        query = method._gemm_impl(layer, hidden_states[:, :query_tokens], weights[0], biases[0])
    key = method._gemm_impl(layer, hidden_states, weights[1], biases[1])
    value = method._gemm_impl(layer, hidden_states, weights[2], biases[2])
    return query, key, value


def _can_split_qkv_projection(layer: nn.Module) -> bool:
    method = getattr(layer, "quant_method", None)
    return (
        type(layer) is QKVParallelLinear
        and type(method) in (UnquantizedLinearMethod, _ReferenceTextQKVMethod)
        and not envs.VLLM_BATCH_INVARIANT
    )


class QwenImageCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,  # query_dim
        num_heads: int,
        head_dim: int,
        added_kv_proj_dim: int,
        window_size: tuple[int, int] = (-1, -1),
        out_bias: bool = True,
        qk_norm: bool = True,
        eps: float = 1e-6,
        pre_only: bool = False,
        context_pre_only: bool = False,
        out_dim: int | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        reference_eager: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.head_dim = head_dim
        self.total_num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        self.to_qkv = QKVParallelLinear(
            hidden_size=dim,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.to_qkv",
        )
        self.query_num_heads = self.to_qkv.num_heads
        self.kv_num_heads = self.to_qkv.num_kv_heads

        self.inner_dim = out_dim if out_dim is not None else head_dim * self.total_num_heads

        assert context_pre_only is not None
        self.add_kv_proj = QKVParallelLinear(
            hidden_size=added_kv_proj_dim,
            head_size=head_dim,
            total_num_heads=num_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.add_kv_proj",
        )
        self.add_query_num_heads = self.add_kv_proj.num_heads
        self.add_kv_num_heads = self.add_kv_proj.num_kv_heads

        assert not context_pre_only
        self.to_add_out = RowParallelLinear(
            self.inner_dim,
            self.dim,
            bias=out_bias,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_add_out",
        )

        assert not pre_only
        self.to_out = RowParallelLinear(
            self.inner_dim,
            self.dim,
            bias=out_bias,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_out.0",
        )

        self.attn = Attention(
            num_heads=self.query_num_heads,
            head_size=self.head_dim,
            softmax_scale=1.0 / (self.head_dim**0.5),
            causal=False,
            num_kv_heads=self.kv_num_heads,
        )
        self.rope = RotaryEmbedding(is_neox_style=False)
        # TORCH_SDPA is the existing conservative correctness reference. Do not
        # change the selected attention backend or compiled/FA arithmetic.
        self.reference_precision = bool(
            reference_eager
            and current_omni_platform.is_cuda()
            and self.attn.attn_backend is not None
            and self.attn.attn_backend.get_name() == "SDPA"
        )
        norm_cls = DiffusersRMSNorm if self.reference_precision else nn.RMSNorm
        self.norm_q = norm_cls(head_dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = norm_cls(head_dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_added_q = norm_cls(head_dim, eps=eps)
        self.norm_added_k = norm_cls(head_dim, eps=eps)
        # Keep QKVParallelLinear and its loaders, TP shards, quantization and
        # outer LoRA wrappers. Only the concrete dense method changes its GEMM
        # partitioning; explicit batch-invariant execution still delegates.
        if self.reference_precision and type(self.add_kv_proj.quant_method) is UnquantizedLinearMethod:
            self.add_kv_proj.quant_method = _ReferenceTextQKVMethod(self.add_kv_proj.quant_method)

        try:
            config = get_forward_context().omni_diffusion_config
            self.parallel_config = config.parallel_config
        except Exception:
            self.parallel_config = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        vid_freqs: torch.Tensor,
        txt_freqs: torch.Tensor,
        hidden_states_mask: torch.Tensor | None = None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        qk_norm_rope_table: torch.Tensor | None = None,
        output_hidden_states_slice: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # The packed MixFusion plan travels on the forward context (the
        # MixFusionDriver arms the step, the root hook fills it in) so this
        # signature stays free of MixFusion threading. No context / no armed
        # step (serial forwards, unit tests) means the packed branch below
        # stays dormant.
        mixfusion_plan = None
        if is_forward_context_available():
            step = get_forward_context().mixfusion_step
            if step is not None:
                mixfusion_plan = step.plan
        can_use_image_prefix = (
            output_hidden_states_slice is not None
            and mixfusion_plan is None
            and _can_split_qkv_projection(self.to_qkv)
            and _can_split_qkv_projection(self.add_kv_proj)
        )
        if can_use_image_prefix:
            if not 0 < output_hidden_states_slice <= hidden_states.shape[1]:
                raise ValueError(
                    "output_hidden_states_slice must be in [1, image sequence length], "
                    f"got {output_hidden_states_slice} for {hidden_states.shape[1]} tokens"
                )
            return self._forward_image_prefix(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                vid_freqs=vid_freqs,
                txt_freqs=txt_freqs,
                output_hidden_states_slice=output_hidden_states_slice,
                hidden_states_mask=hidden_states_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
            )
        img_qkv, _ = self.to_qkv(hidden_states)
        q_size = self.query_num_heads * self.head_dim
        kv_size = self.kv_num_heads * self.head_dim
        img_query, img_key, img_value = img_qkv.split([q_size, kv_size, kv_size], dim=-1)

        txt_qkv, _ = self.add_kv_proj(encoder_hidden_states)
        add_q_size = self.add_query_num_heads * self.head_dim
        add_kv_size = self.add_kv_num_heads * self.head_dim
        txt_query, txt_key, txt_value = txt_qkv.split([add_q_size, add_kv_size, add_kv_size], dim=-1)

        img_query = img_query.unflatten(-1, (self.query_num_heads, self.head_dim))
        img_key = img_key.unflatten(-1, (self.kv_num_heads, self.head_dim))
        img_value = img_value.unflatten(-1, (self.kv_num_heads, self.head_dim))

        txt_query = txt_query.unflatten(-1, (self.add_query_num_heads, self.head_dim))
        txt_key = txt_key.unflatten(-1, (self.add_kv_num_heads, self.head_dim))
        txt_value = txt_value.unflatten(-1, (self.add_kv_num_heads, self.head_dim))

        seq_len_txt = encoder_hidden_states.shape[1]
        sp_active = self.parallel_config is not None and self.parallel_config.sequence_parallel_size > 1
        use_sp_joint_attention = sp_active and not get_forward_context().split_text_embed_in_sp
        # One launch for both streams, writing the joint [B, S_txt+S_img, H, D]
        # Q/K/V attention consumes — no per-stream launches and no cats. Any
        # sequence parallelism keeps the per-stream chain: `vid_freqs` is
        # sharded by `_sp_plan` while `txt_freqs` stays replicated, so a joint
        # table built from the two would not line up with the local tokens.
        use_fused_joint = (
            not self.reference_precision
            and self.qk_norm
            and qk_norm_rope_table is not None
            and not sp_active
            and _fused_cuda_supported(img_query, img_key, self.head_dim, qk_norm_rope_table.shape[-1], interleaved=True)
        )
        if use_fused_joint:
            joint_query, joint_key, joint_value = fused_joint_qkv_norm_rope(
                txt_query,
                txt_key,
                txt_value,
                img_query,
                img_key,
                img_value,
                self.norm_added_q.weight,
                self.norm_added_k.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                qk_norm_rope_table,
                self.eps,
            )
        else:
            if self.reference_precision:
                img_query, img_key = _reference_qk_norm_rope(img_query, img_key, self.norm_q, self.norm_k, vid_freqs)
                txt_query, txt_key = _reference_qk_norm_rope(
                    txt_query, txt_key, self.norm_added_q, self.norm_added_k, txt_freqs
                )
            else:
                img_query, img_key = _qwen_image_qk_norm_rope(
                    img_query,
                    img_key,
                    self.norm_q,
                    self.norm_k,
                    vid_freqs,
                    self.rope,
                    self.eps,
                    use_fused=self.qk_norm,
                )
                txt_query, txt_key = _qwen_image_qk_norm_rope(
                    txt_query,
                    txt_key,
                    self.norm_added_q,
                    self.norm_added_k,
                    txt_freqs,
                    self.rope,
                    self.eps,
                )
            if mixfusion_plan is not None:
                # MixFusion chunked layout: image chunks stay stacked on the
                # local batch dimension while text stays request-level, so
                # the joint cat below cannot apply. The model declares its
                # streams on the adapter; here the text stream rides the
                # extra channel and image chunks stay positional, and the
                # attention layer recovers each request to ``text + image``
                # at its pre/post boundary (the all-to-all position).
                attn_metadata = AttentionMetadata(
                    extra={
                        MIXFUSION_PLAN_KEY: mixfusion_plan,
                        MIXFUSION_STREAMS_KEY: {"text": (txt_query, txt_key, txt_value)},
                    },
                )
                packed_outputs = self.attn(img_query, img_key, img_value, attn_metadata)
                img_attn_output = packed_outputs["image"].flatten(2, 3).to(img_query.dtype)
                txt_attn_output = packed_outputs["text"].flatten(2, 3).to(txt_query.dtype)
                img_attn_output = self.to_out(img_attn_output)
                txt_attn_output = self.to_add_out(txt_attn_output)
                return img_attn_output, txt_attn_output
            joint_query = torch.cat([txt_query, img_query], dim=1)
            joint_key = torch.cat([txt_key, img_key], dim=1)
            joint_value = torch.cat([txt_value, img_value], dim=1)

        if use_sp_joint_attention:
            attn_metadata = AttentionMetadata(
                joint_query=txt_query,
                joint_key=txt_key,
                joint_value=txt_value,
                joint_strategy="front",
            )
            if hidden_states_mask is not None:
                attn_metadata.attn_mask = hidden_states_mask
            if encoder_hidden_states_mask is not None:
                attn_metadata.joint_attn_mask = encoder_hidden_states_mask

            joint_hidden_states = self.attn(img_query, img_key, img_value, attn_metadata)
        else:
            attn_metadata = None
            if hidden_states_mask is not None or encoder_hidden_states_mask is not None:
                mask_list: list[torch.Tensor] = []
                if encoder_hidden_states_mask is not None:
                    mask_list.append(encoder_hidden_states_mask)
                else:
                    mask_list.append(
                        torch.ones(
                            encoder_hidden_states.shape[:2],
                            dtype=torch.bool,
                            device=encoder_hidden_states.device,
                        )
                    )
                if hidden_states_mask is not None:
                    mask_list.append(hidden_states_mask)
                else:
                    mask_list.append(
                        torch.ones(
                            hidden_states.shape[:2],
                            dtype=torch.bool,
                            device=hidden_states.device,
                        )
                    )
                joint_mask = torch.cat(mask_list, dim=1) if len(mask_list) > 1 else mask_list[0]
                attn_metadata = AttentionMetadata(attn_mask=joint_mask)

            joint_hidden_states = self.attn(joint_query, joint_key, joint_value, attn_metadata)

        joint_hidden_states = joint_hidden_states.flatten(2, 3).to(joint_query.dtype)
        txt_attn_output = joint_hidden_states[:, :seq_len_txt, :]
        img_attn_output = joint_hidden_states[:, seq_len_txt:, :]

        img_attn_output = self.to_out(img_attn_output)
        txt_attn_output = self.to_add_out(txt_attn_output)

        return img_attn_output, txt_attn_output

    def _forward_image_prefix(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        vid_freqs: torch.Tensor,
        txt_freqs: torch.Tensor,
        output_hidden_states_slice: int,
        hidden_states_mask: torch.Tensor | None,
        encoder_hidden_states_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        img_query, img_key, img_value = _split_qkv_projection(
            self.to_qkv,
            hidden_states,
            output_hidden_states_slice,
        )
        _, txt_key, txt_value = _split_qkv_projection(
            self.add_kv_proj,
            encoder_hidden_states,
            None,
        )
        assert img_query is not None

        img_query = img_query.unflatten(-1, (self.query_num_heads, self.head_dim))
        img_key = img_key.unflatten(-1, (self.kv_num_heads, self.head_dim))
        img_value = img_value.unflatten(-1, (self.kv_num_heads, self.head_dim))
        txt_key = txt_key.unflatten(-1, (self.add_kv_num_heads, self.head_dim))
        txt_value = txt_value.unflatten(-1, (self.add_kv_num_heads, self.head_dim))

        target_freqs = vid_freqs[:output_hidden_states_slice]
        if self.reference_precision:
            img_query = _reference_norm_rope(img_query, self.norm_q, target_freqs)
            img_key = _reference_norm_rope(img_key, self.norm_k, vid_freqs)
            txt_key = _reference_norm_rope(txt_key, self.norm_added_k, txt_freqs)
        else:
            img_query = _qwen_image_norm_rope(img_query, self.norm_q, target_freqs, self.rope)
            img_key = _qwen_image_norm_rope(img_key, self.norm_k, vid_freqs, self.rope)
            txt_key = _qwen_image_norm_rope(txt_key, self.norm_added_k, txt_freqs, self.rope)

        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)
        attn_metadata = None
        if hidden_states_mask is not None or encoder_hidden_states_mask is not None:
            text_mask = encoder_hidden_states_mask
            if text_mask is None:
                text_mask = torch.ones(
                    encoder_hidden_states.shape[:2],
                    dtype=torch.bool,
                    device=encoder_hidden_states.device,
                )
            image_mask = hidden_states_mask
            if image_mask is None:
                image_mask = torch.ones(
                    hidden_states.shape[:2],
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
            attn_metadata = AttentionMetadata(attn_mask=torch.cat([text_mask, image_mask], dim=1))

        img_attn_output = self.attn(img_query, joint_key, joint_value, attn_metadata)
        img_attn_output = img_attn_output.flatten(2, 3).to(img_query.dtype)
        return self.to_out(img_attn_output), None


def _modulation_linear(dim: int, quant_config: QuantizationConfig | None, prefix: str) -> nn.Module:
    """Build a block's ``dim -> 6 * dim`` AdaLN modulation projection.

    Across 60 blocks, ``img_mod``/``txt_mod`` hold ~1/3 of the DiT weights
    (~13.6 GB in BF16) but only run on the ``[B, dim]`` timestep embedding.
    Shard them column-parallel and all-gather the small output, so each TP rank
    keeps 1/tp of the weights and still gets the full scale/shift/gate.
    Pre-quantized layers (AutoRound ``txt_mod``) stay replicated.
    """
    if quant_config is None:
        return ColumnParallelLinear(
            dim,
            6 * dim,
            bias=True,
            gather_output=True,
            return_bias=False,
            prefix=prefix,
        )
    return ReplicatedLinear(
        dim,
        6 * dim,
        bias=True,
        return_bias=False,
        quant_config=quant_config,
        prefix=prefix,
    )


class QwenImageTransformerBlock(nn.Module):
    reference_precision = False

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
        zero_cond_t: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        reference_eager: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        txt_mod_quant_config = safe_quant_config(quant_config)

        # Image processing modules.
        # The re-quantized W4A16 checkpoint keeps img_mod.1 in full precision.
        self.img_mod = nn.Sequential(
            nn.SiLU(),
            _modulation_linear(dim, quant_config=None, prefix=f"{prefix}.img_mod.1"),
        )
        self.attn = QwenImageCrossAttention(
            dim=dim,
            num_heads=num_attention_heads,
            added_kv_proj_dim=dim,
            context_pre_only=False,
            head_dim=attention_head_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            reference_eager=reference_eager,
        )
        self.reference_precision = self.attn.reference_precision
        norm_cls = _ReferenceAdaLayerNorm if self.reference_precision else AdaLayerNorm
        self.img_norm1 = norm_cls(dim, elementwise_affine=False, eps=eps)
        self.img_norm2 = norm_cls(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(
            dim=dim,
            dim_out=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.img_mlp",
        )

        # Text processing modules.
        # AutoRound keeps txt_mod.1 quantized inside transformer_blocks.
        self.txt_mod = nn.Sequential(
            nn.SiLU(),
            _modulation_linear(dim, quant_config=txt_mod_quant_config, prefix=f"{prefix}.txt_mod.1"),
        )
        self.txt_norm1 = norm_cls(dim, elementwise_affine=False, eps=eps)
        # Text doesn't need separate attention - it's handled by img_attn joint computation
        self.txt_norm2 = norm_cls(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(
            dim=dim,
            dim_out=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.txt_mlp",
        )

        self.zero_cond_t = zero_cond_t
        self._modulation_cache: (
            tuple[
                _QwenImageModulationCacheKey,
                torch.Tensor,
                torch.Tensor,
            ]
            | None
        ) = None

    def _get_modulation_params(
        self,
        temb: torch.Tensor,
        cache_enabled: bool,
        timestep: torch.Tensor | None,
        guidance: torch.Tensor | None,
        additional_t_cond: torch.Tensor | None,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = None
        if cache_enabled and not self.training:
            cache_key = _make_qwen_image_modulation_cache_key(
                timestep,
                guidance,
                additional_t_cond,
                hidden_states,
            )

        if cache_key is None:
            self._modulation_cache = None
        elif self._modulation_cache is not None and self._modulation_cache[0].matches(cache_key):
            _, img_mod_params, txt_mod_params = self._modulation_cache
            self._modulation_cache = None
            return img_mod_params, txt_mod_params

        img_mod_params = self.img_mod(temb)
        txt_temb = torch.chunk(temb, 2, dim=0)[0] if self.zero_cond_t else temb
        txt_mod_params = self.txt_mod(txt_temb)

        if cache_key is not None:
            self._modulation_cache = (cache_key, img_mod_params, txt_mod_params)
        return img_mod_params, txt_mod_params

    def _modulate(self, mod_params):
        """Apply modulation to input tensor"""
        # shift: b d, scale: b d, gate: b d
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        return scale.unsqueeze(1), shift.unsqueeze(1), gate.unsqueeze(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        joint_attention_kwargs: dict[str, Any] | None = None,
        modulate_index: list[int] | None = None,
        hidden_states_mask: torch.Tensor | None = None,
        modulation_cache_enabled: bool = False,
        modulation_timestep: torch.Tensor | None = None,
        modulation_guidance: torch.Tensor | None = None,
        modulation_additional_t_cond: torch.Tensor | None = None,
        output_hidden_states_slice: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Get modulation parameters for both streams
        img_mod_params, txt_mod_params = self._get_modulation_params(
            temb,
            modulation_cache_enabled,
            modulation_timestep,
            modulation_guidance,
            modulation_additional_t_cond,
            hidden_states,
        )

        # Split modulation parameters for norm1 and norm2
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)  # Each [B, 3*dim]
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)  # Each [B, 3*dim]

        # Process image stream - norm1 + modulation
        use_fused_select01 = (
            not self.reference_precision and modulate_index is not None and can_use_qwen_select01_triton(hidden_states)
        )
        if use_fused_select01:
            img_modulated, img_gate1 = fused_layernorm_select01(
                hidden_states,
                img_mod1,
                modulate_index,
                self.img_norm1.eps,
                self.img_norm1.layernorm.weight,
                self.img_norm1.layernorm.bias,
            )
        elif modulate_index is not None:
            img_scale1, img_shift1, img_gate1 = select01_modulation_native(img_mod1, modulate_index)
            img_modulated = self.img_norm1(hidden_states, img_scale1, img_shift1)
        else:
            img_scale1, img_shift1, img_gate1 = self._modulate(img_mod1)
            img_modulated = self.img_norm1(hidden_states, img_scale1, img_shift1)

        # Process text stream - norm1 + modulation
        txt_scale1, txt_shift1, txt_gate1 = self._modulate(txt_mod1)
        txt_modulated = self.txt_norm1(encoder_hidden_states, txt_scale1, txt_shift1)

        # Use QwenAttnProcessor2_0 for joint attention computation
        # This directly implements the DoubleStreamLayerMegatron logic:
        # 1. Computes QKV for both streams
        # 2. Applies QK normalization and RoPE
        # 3. Concatenates and runs joint attention
        # 4. Splits results back to separate streams
        attn_output = self.attn(
            hidden_states=img_modulated,  # Image stream (will be processed as "sample")
            encoder_hidden_states=txt_modulated,  # Text stream (will be processed as "context")
            vid_freqs=image_rotary_emb[0],
            txt_freqs=image_rotary_emb[1],
            hidden_states_mask=hidden_states_mask,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            qk_norm_rope_table=(joint_attention_kwargs or {}).get(QK_NORM_ROPE_TABLE_KEY),
            output_hidden_states_slice=output_hidden_states_slice,
        )

        # QwenAttnProcessor2_0 returns (img_output, txt_output) when encoder_hidden_states is provided
        img_attn_output, txt_attn_output = attn_output

        # Apply attention gates and add residual (like in Megatron)
        use_image_prefix = txt_attn_output is None
        hidden_states_before_attn = hidden_states
        if not use_image_prefix:
            assert txt_attn_output is not None
            if not use_fused_select01:
                hidden_states = hidden_states + img_gate1 * img_attn_output
            encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output
        else:
            assert output_hidden_states_slice is not None
            hidden_states_before_attn = hidden_states_before_attn[:, :output_hidden_states_slice]
            hidden_states = hidden_states[:, :output_hidden_states_slice]
            img_gate1 = img_gate1[:, :output_hidden_states_slice]
            img_attn_output = img_attn_output[:, :output_hidden_states_slice]
            if not use_fused_select01:
                hidden_states = hidden_states + img_gate1 * img_attn_output

        # Process image stream - norm2 + MLP
        if use_fused_select01:
            target_modulate_index = modulate_index
            if use_image_prefix:
                target_modulate_index = target_modulate_index[:, :output_hidden_states_slice]
            img_modulated2, hidden_states, img_gate2 = fused_residual_layernorm_select01(
                img_attn_output,
                hidden_states_before_attn,
                img_gate1,
                img_mod2,
                target_modulate_index,
                self.img_norm2.eps,
                self.img_norm2.layernorm.weight,
                self.img_norm2.layernorm.bias,
            )
        elif modulate_index is not None:
            target_modulate_index = modulate_index
            if use_image_prefix:
                target_modulate_index = target_modulate_index[:, :output_hidden_states_slice]
            img_scale2, img_shift2, img_gate2 = select01_modulation_native(img_mod2, target_modulate_index)
            img_modulated2 = self.img_norm2(hidden_states, img_scale2, img_shift2)
        else:
            img_scale2, img_shift2, img_gate2 = self._modulate(img_mod2)
            img_modulated2 = self.img_norm2(hidden_states, img_scale2, img_shift2)

        img_mlp_output = self.img_mlp(img_modulated2)
        hidden_states = hidden_states + img_gate2 * img_mlp_output

        if not use_image_prefix:
            txt_scale2, txt_shift2, txt_gate2 = self._modulate(txt_mod2)
            txt_modulated2 = self.txt_norm2(encoder_hidden_states, txt_scale2, txt_shift2)
            txt_mlp_output = self.txt_mlp(txt_modulated2)
            encoder_hidden_states = encoder_hidden_states + txt_gate2 * txt_mlp_output

        # Clip to prevent overflow for fp16
        if not use_image_prefix and encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states


# Note: inheriting from CachedTransformer only when we support caching
class QwenImageTransformer2DModel(CachedTransformer):
    """
    The Transformer model introduced in Qwen.

    Args:
        patch_size (`int`, defaults to `2`):
            Patch size to turn the input data into small patches.
        in_channels (`int`, defaults to `64`):
            The number of channels in the input.
        out_channels (`int`, *optional*, defaults to `None`):
            The number of channels in the output. If not specified, it defaults to `in_channels`.
        num_layers (`int`, defaults to `60`):
            The number of layers of dual stream DiT blocks to use.
        attention_head_dim (`int`, defaults to `128`):
            The number of dimensions to use for each attention head.
        num_attention_heads (`int`, defaults to `24`):
            The number of attention heads to use.
        joint_attention_dim (`int`, defaults to `3584`):
            The number of dimensions to use for the joint attention (embedding/channel dimension of
            `encoder_hidden_states`).
        guidance_embeds (`bool`, defaults to `False`):
            Whether to use guidance embeddings for guidance-distilled variant of the model.
        axes_dims_rope (`tuple[int]`, defaults to `(16, 56, 56)`):
            The dimensions to use for the rotary positional embeddings.
    """

    # the small and frequently-repeated block(s) of a model
    # -- typically a transformer layer
    # used for torch compile optimizations
    _repeated_blocks = ["QwenImageTransformerBlock"]
    _layerwise_offload_blocks_attrs = ["transformer_blocks"]
    packed_modules_mapping = {
        "to_qkv": ["to_q", "to_k", "to_v"],
        "add_kv_proj": ["add_q_proj", "add_k_proj", "add_v_proj"],
    }

    _hsdp_shard_conditions = [is_transformer_block_module]

    stacked_params_mapping: list[tuple[str, str, str]] = [
        # (param_name, shard_name, shard_id)
        # self-attn
        (".to_qkv", ".to_q", "q"),
        (".to_qkv", ".to_k", "k"),
        (".to_qkv", ".to_v", "v"),
        # cross-attn
        (".add_kv_proj", ".add_q_proj", "q"),
        (".add_kv_proj", ".add_k_proj", "k"),
        (".add_kv_proj", ".add_v_proj", "v"),
    ]

    # Sequence Parallelism plan (following diffusers' _cp_plan pattern)
    # Similar to Z-Image's UnifiedPrepare, we use ImageRopePrepare to create
    # a module boundary where _sp_plan can shard hidden_states and vid_freqs together.
    #
    # Key insight: hidden_states and vid_freqs MUST be sharded together to maintain
    # dimension alignment for RoPE computation in attention layers.
    #
    # auto_pad=True enables automatic padding when sequence length is not divisible
    # by SP world size. This creates an attention mask stored in ForwardContext
    # that attention layers can use to ignore padding positions.
    #
    # Note: _sp_plan corresponds to diffusers' _cp_plan (Context Parallelism)
    _sp_plan = {
        # Shard ImageRopePrepare outputs (hidden_states and vid_freqs must be sharded together)
        "image_rope_prepare": {
            # hidden_states: auto_pad=True for variable sequence length support
            0: SequenceParallelInput(split_dim=1, expected_dims=3, split_output=True, auto_pad=True),
            # vid_freqs: auto_pad=True to match hidden_states padding
            1: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True, auto_pad=True),
            # txt_freqs (index 2) is NOT sharded - kept replicated for dual-stream attention
        },
        # Shard ModulateIndexPrepare output (modulate_index must be sharded to match hidden_states)
        # This is only active when zero_cond_t=True (image editing models)
        # Output index 1 is modulate_index [batch, seq_len], needs sharding along dim=1
        "modulate_index_prepare": {
            1: SequenceParallelInput(split_dim=1, expected_dims=2, split_output=True, auto_pad=True),
        },
        # Gather output at proj_out
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }

    # MixFusion packed-layout plan (the MixFusion counterpart of _sp_plan, see
    # mixfusion/plan.py). The MixFusionDriver arms a MixFusionStep on the
    # forward context per packed denoise step; these boundary hooks then run
    # the chunk-stacked layout without any MixFusion branching in forward().
    _mixfusion_plan = {
        "": MixFusionRoot(
            request=MixFusionImageRequest(default_true_cfg_scale=4.0),
            disabled_if=("zero_cond_t",),
            required_inputs=("img_shapes", "txt_seq_lens"),
            unsupported_inputs=("image_latents",),
        ),
        # The _sp_plan split_output boundary: run per request, then chunk-stack
        # hidden_states / vid_freqs and stack the per-request txt_freqs.
        "image_rope_prepare": MixFusionChunkOutputs(
            per_request_args=("hidden_states", "img_shapes"),
            outputs=(ChunkedOutput(seq_dim=1), ChunkedOutput(seq_dim=0), PerRequestOutput()),
        ),
        "transformer_blocks.*.img_mod": MixFusionExpandRows(),
        "norm_out": MixFusionExpandArg(arg_name="conditioning_embedding"),
    }

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        patch_size: int = 2,
        in_channels: int = 64,
        out_channels: int | None = 16,
        num_layers: int = 60,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 3584,
        guidance_embeds: bool = False,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        zero_cond_t: bool = False,
        use_additional_t_cond: bool = False,
        use_layer3d_rope: bool = False,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.parallel_config = od_config.parallel_config
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.guidance_embeds = guidance_embeds
        self.quant_config = quant_config

        self.time_text_embed = QwenTimestepProjEmbeddings(
            embedding_dim=self.inner_dim,
            use_additional_t_cond=use_additional_t_cond,
            quant_config=quant_config,
        )

        # Entry projections (image/text) are kept full precision —
        # small sensitive layers at the network boundary (see #2728).
        self.img_in = ReplicatedLinear(
            in_channels,
            self.inner_dim,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="img_in",
        )
        self.txt_in = ReplicatedLinear(
            joint_attention_dim,
            self.inner_dim,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="txt_in",
        )

        self.transformer_blocks = nn.ModuleList(
            [
                QwenImageTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    zero_cond_t=zero_cond_t,
                    quant_config=quant_config,
                    prefix=f"transformer_blocks.{i}",
                    reference_eager=od_config.enforce_eager and od_config.dtype == torch.bfloat16,
                )
                for i in range(num_layers)
            ]
        )

        self.reference_precision = any(block.reference_precision for block in self.transformer_blocks)
        norm_cls = DiffusersRMSNorm if self.reference_precision else nn.RMSNorm
        self.txt_norm = norm_cls(joint_attention_dim, eps=1e-6)
        # Diffusers constructs these complex tables on CPU before moving them;
        # do the same computation rather than copying any reference operand.
        with torch.device("cpu") if self.reference_precision else nullcontext():
            if not use_layer3d_rope:
                self.pos_embed = QwenEmbedRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)
            else:
                self.pos_embed = QwenEmbedLayer3DRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)

        # Final modulation and output projection are kept full precision —
        # they produce the output latent and are precision-sensitive
        # (see #2728).
        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.norm_out.linear = ReplicatedLinear(
            self.inner_dim,
            2 * self.inner_dim,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="norm_out.linear",
        )
        self.proj_out = ReplicatedLinear(
            self.inner_dim,
            patch_size * patch_size * self.out_channels,
            bias=True,
            return_bias=False,
            quant_config=None,
            prefix="proj_out",
        )

        self.gradient_checkpointing = False
        self.zero_cond_t = zero_cond_t

        # ImageRopePrepare module for _sp_plan to shard hidden_states and vid_freqs together
        # This ensures RoPE dimensions align with hidden_states after sharding
        self.image_rope_prepare = ImageRopePrepare(self.img_in, self.pos_embed)

        # ModulateIndexPrepare module for _sp_plan to shard modulate_index
        # This ensures modulate_index dimensions align with hidden_states after sharding
        # Only active when zero_cond_t=True (image editing models)
        self.modulate_index_prepare = ModulateIndexPrepare(zero_cond_t=zero_cond_t)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_shapes: list[tuple[int, int, int]] | None = None,
        txt_seq_lens: list[int] | None = None,
        guidance: torch.Tensor = None,  # TODO: this should probably be removed
        attention_kwargs: dict[str, Any] | None = None,
        additional_t_cond=None,
        output_hidden_states_slice: int | None = None,
        return_dict: bool = True,
    ) -> torch.Tensor | Transformer2DModelOutput | list[torch.Tensor]:
        """
        The [`QwenTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_sequence_length, in_channels)`):
                Input `hidden_states`. Under an armed MixFusion step it is one
                `[num_images, S_i, C]` tensor per request; `image_rope_prepare`
                turns it into the chunk-stacked batch.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_sequence_length, joint_attention_dim)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            encoder_hidden_states_mask (`torch.Tensor` of shape `(batch_size, text_sequence_length)`):
                Mask of the input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            output_hidden_states_slice (`int`, *optional*):
                Image-token prefix consumed by the caller. The final block may compute only this prefix while
                retaining the complete text and image key/value context.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        if output_hidden_states_slice is not None and not 0 < output_hidden_states_slice <= hidden_states.shape[1]:
            raise ValueError(
                "output_hidden_states_slice must be in [1, image sequence length], "
                f"got {output_hidden_states_slice} for {hidden_states.shape[1]} tokens"
            )

        # Set split_text_embed_in_sp = False for dual-stream attention
        # QwenImage uses *dual-stream* (text + image) and runs a *joint attention*.
        # Text embeddings must be replicated across SP ranks for correctness.
        if self.parallel_config.sequence_parallel_size > 1:
            get_forward_context().split_text_embed_in_sp = False

        # Keep the raw inputs for the eager-only modulation cache. Building the
        # key inside each block lets regional torch.compile fail closed.
        modulation_timestep = timestep
        modulation_guidance = guidance
        modulation_additional_t_cond = additional_t_cond
        modulation_cache_enabled = bool(getattr(self, "do_true_cfg", False)) and (
            get_classifier_free_guidance_world_size() == 1
        )

        # Prepare hidden_states and RoPE via ImageRopePrepare module
        # _sp_plan will shard hidden_states and vid_freqs together via split_output=True
        # txt_freqs is kept replicated for dual-stream attention
        hidden_states, vid_freqs, txt_freqs = self.image_rope_prepare(hidden_states, img_shapes, txt_seq_lens)
        image_rotary_emb = (vid_freqs, txt_freqs)

        # Ensure timestep tensor is on the same device and dtype as hidden_states
        timestep = timestep.to(device=hidden_states.device, dtype=hidden_states.dtype)

        # Prepare timestep and modulate_index via ModulateIndexPrepare module
        # _sp_plan will shard modulate_index via split_output=True (when zero_cond_t=True)
        # This ensures modulate_index sequence dimension matches sharded hidden_states
        timestep, modulate_index = self.modulate_index_prepare(timestep, img_shapes)

        encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000

        temb = (
            self.time_text_embed(timestep, hidden_states, additional_t_cond)
            if guidance is None
            else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
        )

        # Check for SP auto_pad: create attention mask dynamically if padding was applied
        # In Ulysses mode, attention is computed on the FULL sequence (after All-to-All)
        hidden_states_mask = None  # default
        ctx = get_forward_context()
        if (
            self.parallel_config is not None
            and self.parallel_config.sequence_parallel_size > 1
            and self.parallel_config.mask_sp_padding
            and ctx.sp_original_seq_len is not None
            and ctx.sp_padding_size > 0
        ):
            # Create mask for the full (padded) sequence
            # valid positions = True, padding positions = False
            batch_size = hidden_states.shape[0]
            padded_seq_len = ctx.sp_original_seq_len + ctx.sp_padding_size
            hidden_states_mask = torch.ones(
                batch_size,
                padded_seq_len,
                dtype=torch.bool,
                device=hidden_states.device,
            )
            hidden_states_mask[:, ctx.sp_original_seq_len :] = False
            if hidden_states_mask.all():
                hidden_states_mask = None
        elif (
            self.parallel_config is not None
            and self.parallel_config.sequence_parallel_size > 1
            and not self.parallel_config.mask_sp_padding
            and ctx.sp_original_seq_len is not None
            and ctx.sp_padding_size > 0
        ):
            logger.warning_once(
                "SP auto-padding applied %d token(s) (seq_len=%d, ulysses_degree=%d). "
                "Padding tokens are not masked from attention (mask_sp_padding=False), "
                "which avoids the varlen attention path but may produce minor numerical differences. "
                "Set parallel_config.mask_sp_padding=True to restore strict masking.",
                ctx.sp_padding_size,
                ctx.sp_original_seq_len,
                self.parallel_config.sequence_parallel_size,
            )

        if encoder_hidden_states_mask is not None and encoder_hidden_states_mask.all():
            encoder_hidden_states_mask = None

        # One packed table per forward for the joint QK RMSNorm + RoPE + cat of
        # every block. Never mutate the caller-owned dict: rebind to a copy.
        qk_norm_rope_table = None
        if not self.reference_precision:
            qk_norm_rope_table = _packed_qk_norm_rope_table(
                image_rotary_emb[0], image_rotary_emb[1], hidden_states.shape[0], hidden_states.dtype
            )
        if qk_norm_rope_table is not None:
            attention_kwargs = {**(attention_kwargs or {}), QK_NORM_ROPE_TABLE_KEY: qk_norm_rope_table}
        elif attention_kwargs is not None:
            attention_kwargs = {k: v for k, v in attention_kwargs.items() if k != QK_NORM_ROPE_TABLE_KEY}

        final_block_slice = output_hidden_states_slice
        if final_block_slice is not None:
            parallel = self.parallel_config
            uses_distributed_dit = (
                parallel.sequence_parallel_size > 1
                or parallel.tensor_parallel_size > 1
                or parallel.cfg_parallel_size > 1
                or parallel.pipeline_parallel_size > 1
                or parallel.data_parallel_size not in (None, 1)
                or parallel.use_hsdp
            )
            if uses_distributed_dit:
                final_block_slice = None
            elif self.transformer_blocks[-1].attn.attn._schedule_configured:
                final_block_slice = None

        for index_block, block in enumerate(self.transformer_blocks):
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=attention_kwargs,
                modulate_index=modulate_index,
                hidden_states_mask=hidden_states_mask,
                modulation_cache_enabled=modulation_cache_enabled,
                modulation_timestep=modulation_timestep,
                modulation_guidance=modulation_guidance,
                modulation_additional_t_cond=modulation_additional_t_cond,
                output_hidden_states_slice=(
                    final_block_slice if index_block == len(self.transformer_blocks) - 1 else None
                ),
            )

        if self.zero_cond_t:
            temb = temb.chunk(2, dim=0)[0]
        # Use only the image part (hidden_states) from the dual-stream blocks
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)
        if output_hidden_states_slice is not None:
            output = output[:, :output_hidden_states_slice]

        # Note: SP gather is handled automatically by _sp_plan's SequenceParallelGatherHook
        # on proj_out output. No manual all_gather needed here.

        return Transformer2DModelOutput(sample=output)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = list(self.stacked_params_mapping)
        # Expose packed shard mappings for LoRA handling of fused projections.
        self.stacked_params_mapping = stacked_params_mapping

        params_dict = dict(self.named_parameters())

        # we need to load the buffers for beta and eps (XIELU)
        for name, buffer in self.named_buffers():
            if name.endswith(".beta") or name.endswith(".eps"):
                params_dict[name] = buffer

        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            original_name = name.removeprefix("transformer.")
            lookup_name, shard_id = _resolve_qwen_image_lookup_name(
                original_name,
                stacked_params_mapping,
            )

            if lookup_name.endswith(".bias") and lookup_name not in params_dict:
                continue

            param = params_dict.get(lookup_name)
            if param is None:
                logger.debug("Skipping unexpected Qwen-Image transformer weight %s", original_name)
                continue

            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is None:
                weight_loader(param, loaded_weight)
            else:
                weight_loader(param, loaded_weight, shard_id)

            loaded_params.add(original_name)
            loaded_params.add(lookup_name)
        return loaded_params
