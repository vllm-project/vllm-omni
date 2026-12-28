# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cosmos3 VFM Transformer for vllm-omni.

Implements the Mixture-of-Transformers architecture with two pathways:
- Understanding (UND): causal self-attention on text tokens (Qwen3-VL backbone)
- Generation (GEN): cross-attention where visual Q attends to [K_und, K_gen]

Ported from the TRT-LLM integration (tekit branch user/shreyasm/cosmos3).
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from cache_dit import ForwardPattern
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    make_layers,
)
from vllm.sequence import IntermediateTensors

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.contracts import DEFAULT_ATTENTION_EXECUTION, StrategyModelSupport
from vllm_omni.diffusion.attention.layer import Attention as FrameworkAttention
from vllm_omni.diffusion.attention.layer import build_attention
from vllm_omni.diffusion.attention.strategy import AttentionOperation, finalize_attention_strategy
from vllm_omni.diffusion.cache.cachedit import CacheDiTAdapterConfig
from vllm_omni.diffusion.data import BlockSparseAttentionSpec, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    get_pipeline_parallel_world_size,
    is_pipeline_first_stage,
    is_pipeline_last_stage,
)
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput, SequenceParallelOutput
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.models.cosmos3.rope import Cosmos3RotaryEmbedding
from vllm_omni.diffusion.models.utils import release_module_parameters_to_meta
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    OffloadStrategy,
    host_weight_runtime_enabled,
    offload_streams_blocks,
    resolve_offload,
    resolve_offload_strategy,
)
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization.component_config import (
    ComponentQuantizationConfig,
    resolve_component_quant_config,
)

from .mixed_precision import (
    Cosmos3MixedPrecisionConfig,
    Cosmos3MixedPrecisionRuntime,
    resolve_mixed_precision_config,
)
from .norm import QKRMSNorm, RMSNorm
from .qkv_fusion import Cosmos3QKVLayoutResolver, NPUPackedQKV, QKVSpec, parse_qkv_fusion_policy

if TYPE_CHECKING:
    from vllm_omni.diffusion.offloader.sequential_backend import SequentialOffloadHook

logger = init_logger(__name__)

COSMOS3_MULTIVIEW_BACKBONE_TYPE = "cosmos3_multiview"


def _pathway_quant_config(
    components: dict[str, QuantizationConfig | None],
    pathway: str,
    fallback: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Leaf overlay, or a scoped router when nested keys exist under ``pathway``.

    Linear layers announce prefixes such as ``language_model.layers.0.mlp``.
    Passing a single pathway leaf would drop more-specific keys the factory
    still accepts (for example ``language_model.layers.0.mlp``). Nested keys
    keep a ``ComponentQuantizationConfig`` so longest-prefix matching still
    selects them; unmatched prefixes use the pathway root or ``fallback``.
    """
    nested = {key: value for key, value in components.items() if key.startswith(f"{pathway}.")}
    has_root = pathway in components
    root = components[pathway] if has_root else fallback
    if not nested:
        return root
    scoped = dict(nested)
    if has_root:
        scoped[pathway] = root
    return ComponentQuantizationConfig(scoped, default_config=root)


def _resolve_cosmos3_quant_configs(
    quant_config: QuantizationConfig | None,
) -> tuple[QuantizationConfig | None, QuantizationConfig | None]:
    """Resolve the Cosmos3 reasoner and generator quantization configs.

    A pipeline-level ``transformer`` entry is the default for both internal
    pathways (same leaf-unwrapping pattern as Flux2 / MiniMax / Boogu). The
    historical ``language_model`` and ``gen_layers`` scopes remain supported as
    exact-key overlays, including explicit ``None`` entries that leave one
    pathway unquantized. Nested keys under those roots keep longest-prefix
    routing via a pathway-scoped ``ComponentQuantizationConfig``.
    """
    if not isinstance(quant_config, ComponentQuantizationConfig):
        return quant_config, quant_config

    transformer_config = resolve_component_quant_config(quant_config, "transformer")
    components = quant_config.component_configs
    return (
        _pathway_quant_config(components, "language_model", transformer_config),
        _pathway_quant_config(components, "gen_layers", transformer_config),
    )


class _PreparedText(NamedTuple):
    """One CFG branch's invariant text metadata, owned by a single diffuse call."""

    length: int
    freqs_und: tuple[torch.Tensor, torch.Tensor]
    freqs_gen: tuple[torch.Tensor, torch.Tensor]


class _GenRequest(NamedTuple):
    cached_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    freqs_gen: tuple[torch.Tensor, torch.Tensor]
    control_weights: tuple[float, ...]
    action_tokens: torch.Tensor | None
    sound_tokens: torch.Tensor | None
    ulysses_size: int


def _get_ulysses_state() -> tuple[int, int, dist.ProcessGroup | None]:
    """Return (ulysses_size, ulysses_rank, ulysses_pg) from vllm-omni parallel state.

    Returns (1, 0, None) when sequence parallelism is not active.
    """
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_sp_group,
        get_ulysses_parallel_rank,
        get_ulysses_parallel_world_size,
    )

    size = get_ulysses_parallel_world_size()
    if size <= 1:
        return 1, 0, None
    return size, get_ulysses_parallel_rank(), get_sp_group().ulysses_group


def _is_sp_active() -> bool:
    """Check whether sequence parallelism is active in the current forward context.

    Follows the Bagel pattern: read ``forward_context.sp_active`` which returns
    True when ``sequence_parallel_size > 1`` even without ``_sp_plan`` hooks.
    """

    if not is_forward_context_available():
        return False
    return get_forward_context().sp_active


def _pp_parallel_active() -> bool:
    """Whether pipeline parallelism is initialized with world_size > 1.

    Serving initializes the PP group (possibly with world_size 1) before the
    transformer is built. CPU tests never initialize it and must keep the
    plain single-rank behavior instead of tripping ``parallel_state`` asserts.
    """
    try:
        return get_pipeline_parallel_world_size() > 1
    except AssertionError:
        return False


def _pp_stage_flags() -> tuple[bool, bool]:
    """``(is_first_stage, is_last_stage)`` with uninitialized PP as single-stage."""
    if not _pp_parallel_active():
        return True, True
    return is_pipeline_first_stage(), is_pipeline_last_stage()


def _tf_config_get(config: Any, key: str, default: Any) -> Any:
    """Read a value from TransformerConfig, dict, or simple namespace."""
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _nested_get(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _nested_get(child, key)
            if found is not None:
                return found
    elif isinstance(value, list | tuple):
        for child in value:
            found = _nested_get(child, key)
            if found is not None:
                return found
    return None


def _od_config_get(od_config: Any, key: str, default: Any = None) -> Any:
    """Read Cosmos3 options from runtime, model, or transformer config."""
    if od_config is None:
        return default
    for attr in ("custom_pipeline_args", "model_config"):
        source = getattr(od_config, attr, None) or {}
        if isinstance(source, dict):
            if key in source:
                return source[key]
            found = _nested_get(source, key)
            if found is not None:
                return found
    tf_model_config = getattr(od_config, "tf_model_config", None)
    if isinstance(tf_model_config, dict):
        if key in tf_model_config:
            return tf_model_config[key]
        found = _nested_get(tf_model_config, key)
        if found is not None:
            return found
    value = _tf_config_get(tf_model_config, key, None)
    return default if value is None else value


def _validate_mixed_precision_runtime(
    config: Cosmos3MixedPrecisionConfig | None,
    od_config: OmniDiffusionConfig,
) -> None:
    if config is None:
        return
    # The policy resolver validates serialized ModelOpt FP8/NVFP4 configs,
    # including hybrid modelopt_mixed configs. A16 uses each linear's
    # local weight partition; Column/RowParallelLinear owns TP communication.
    if int(getattr(od_config, "max_num_seqs", 1)) != 1:
        raise ValueError("Cosmos3 mixed precision currently supports one active request per worker")
    if resolve_offload_strategy(od_config) is OffloadStrategy.DISTRIBUTED_LAYER_WISE:
        raise ValueError(
            "Cosmos3 mixed precision does not support distributed layer-wise offload "
            "because its direct loader bypasses ModelOpt post-load transformations"
        )
    parallel_config = getattr(od_config, "parallel_config", None)
    if bool(getattr(parallel_config, "use_hsdp", False)):
        if resolve_offload_strategy(od_config) is not OffloadStrategy.NONE:
            raise ValueError("Cosmos3 mixed precision with HSDP does not support CPU offload")


def _validate_moe_mixed_precision_runtime(od_config: OmniDiffusionConfig) -> None:
    # Routed experts switch precision through a per-object quant_method.apply
    # override, which these features bypass or replace without notice.
    if getattr(od_config, "lora_path", None):
        raise ValueError(
            "Cosmos3 mixed precision on routed experts does not support LoRA "
            "because the LoRA MoE wrapper replaces the expert quant method"
        )
    cache_backend = getattr(od_config, "cache_backend", None)
    if cache_backend not in (None, "none"):
        raise ValueError(
            "Cosmos3 mixed precision on routed experts does not support Cache-DiT "
            f"or other step caches (cache_backend={cache_backend!r})"
        )


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_sound_gen(od_config: Any) -> bool:
    """Capability gate shared by the pipeline and transformer.

    Explicit ``sound_gen`` flag wins (including an explicit False);
    otherwise infer from the presence of any sound-width key in od_config.
    """
    sound_gen_value = _od_config_get(od_config, "sound_gen", None)
    if sound_gen_value is not None:
        return _as_bool(sound_gen_value)
    for key in ("sound_dim", "io_channels", "vocoder_input_dim", "latent_ch"):
        if _od_config_get(od_config, key, None) is not None:
            return True
    return False


class DomainAwareLinear(nn.Module):
    """Linear projection with one weight/bias pair per action embodiment domain."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_domains: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.num_domains = int(num_domains)
        self.fc = nn.Embedding(self.num_domains, self.output_size * self.input_size, dtype=dtype)
        self.bias = nn.Embedding(self.num_domains, self.output_size, dtype=dtype)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.bias.weight)

    def validate_domain_ids(self, domain_id: torch.Tensor, batch_size: int) -> None:
        """Reject bad request indices on the host before any embedding lookup."""
        ids = domain_id.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if batch_size != ids.shape[0]:
            raise ValueError(
                "Cosmos3 action domain_id batch size must match action tokens: "
                f"tokens={batch_size}, domain_id={ids.shape[0]}."
            )
        if torch.any((ids < 0) | (ids >= self.num_domains)):
            raise ValueError(f"Cosmos3 action domain_id must be in [0, {self.num_domains}), got {ids.tolist()}.")

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor, *, domain_ids_validated: bool = False) -> torch.Tensor:
        if domain_id.ndim == 0:
            domain_id = domain_id.unsqueeze(0)
        domain_id = domain_id.to(device=x.device, dtype=torch.long).reshape(-1)
        if not domain_ids_validated:
            if x.shape[0] != domain_id.shape[0]:
                raise ValueError(
                    "Cosmos3 action domain_id batch size must match action tokens: "
                    f"tokens={x.shape[0]}, domain_id={domain_id.shape[0]}."
                )
            if torch.any((domain_id < 0) | (domain_id >= self.num_domains)):
                raise ValueError(
                    f"Cosmos3 action domain_id must be in [0, {self.num_domains}), got {domain_id.tolist()}."
                )

        weight = self.fc(domain_id).view(domain_id.shape[0], self.input_size, self.output_size)
        bias = self.bias(domain_id).view(domain_id.shape[0], self.output_size)
        if x.ndim == 2:
            return torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        if x.ndim == 3:
            return torch.bmm(x, weight) + bias.unsqueeze(1)
        raise ValueError(f"Cosmos3 DomainAwareLinear expected rank-2 or rank-3 input, got {tuple(x.shape)}.")


# ---------------------------------------------------------------------------
# Rotary Position Embeddings (mRoPE)
# ---------------------------------------------------------------------------
def compute_mrope_position_ids_text(
    num_tokens: int,
    temporal_offset: int,
) -> tuple[torch.Tensor, int]:
    """Generate 3D mRoPE position IDs for text tokens.

    Text tokens: all three axes (t, h, w) share the same monotonically
    increasing position IDs.
    """
    ids = torch.arange(num_tokens, dtype=torch.long) + temporal_offset
    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()
    return mrope_ids, temporal_offset + num_tokens


def compute_mrope_position_ids_vision(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 0,
    temporal_position_period: int | None = None,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for vision tokens.

    Creates a (t, h, w) position grid with spatial indices reset per segment
    (Qwen3VL-style). Flattened in t-major order. When
    ``temporal_position_period`` is set, camera-major frame indexes wrap at
    that period before optional FPS scaling so corresponding views align.
    """
    if temporal_position_period is not None and temporal_position_period <= 0:
        raise ValueError(f"Cosmos3 temporal_position_period must be positive, got {temporal_position_period}.")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Cosmos3 vision FPS must be finite and positive, got {fps!r}.")
    fps_modulation = enable_fps_modulation and fps is not None

    if fps_modulation:
        tps = fps / temporal_compression_factor
        effective_base_tcf = (
            base_temporal_compression_factor
            if base_temporal_compression_factor is not None
            else temporal_compression_factor
        )
        base_tps = base_fps / effective_base_tcf
        frame_indices = torch.arange(grid_t, dtype=torch.float32)
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            ((frame_indices + start_frame_offset) / tps * base_tps + temporal_offset)
            .view(-1, 1)
            .expand(-1, grid_h * grid_w)
            .flatten()
        )
    else:
        frame_indices = torch.arange(grid_t, dtype=torch.long)
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            frame_indices.view(-1, 1).expand(-1, grid_h * grid_w).flatten() + int(temporal_offset) + start_frame_offset
        )

    h_index = torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()

    if fps_modulation:
        mrope_ids = torch.stack([t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0)
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)

    next_offset = math.floor(mrope_ids.max().item()) + 1
    return mrope_ids, next_offset


def compute_mrope_position_ids_sound(
    grid_t: int,
    temporal_offset: int | float,
    sound_latent_fps: float,
    base_fps: float = 24.0,
    temporal_compression_factor_sound: int = 1,
    enable_fps_modulation: bool = True,
) -> tuple[torch.Tensor, int | float]:
    """Generate mRoPE IDs for sound tokens as a (T, 1, 1) grid."""
    return compute_mrope_position_ids_vision(
        grid_t=grid_t,
        grid_h=1,
        grid_w=1,
        temporal_offset=temporal_offset,
        fps=sound_latent_fps,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor_sound,
        base_temporal_compression_factor=temporal_compression_factor_sound,
        enable_fps_modulation=enable_fps_modulation,
    )


def compute_mrope_position_ids_action(
    grid_t: int,
    temporal_offset: int | float,
    action_fps: float | None,
    base_fps: float = 24.0,
    base_temporal_compression_factor: int = 4,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 1,
) -> tuple[torch.Tensor, int | float]:
    """Generate mRoPE IDs for action tokens as a frame-rate (T, 1, 1) grid."""
    return compute_mrope_position_ids_vision(
        grid_t=grid_t,
        grid_h=1,
        grid_w=1,
        temporal_offset=temporal_offset,
        fps=action_fps,
        base_fps=base_fps,
        temporal_compression_factor=1,
        base_temporal_compression_factor=base_temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
        start_frame_offset=start_frame_offset,
    )


class Qwen3VLTextRotaryEmbedding(nn.Module):
    """Multi-dimensional rotary position embedding for Qwen3-VL."""

    def __init__(
        self,
        *,
        head_dim: int,
        rope_theta: float,
        mrope_section: list[int],
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.mrope_section = mrope_section
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim)
        )
        self.attention_scaling = 1.0
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_interleaved_mrope(self, freqs: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        """Reorganize from chunked [TTT...HHH...WWW] to interleaved [THTHW...]."""
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-style RoPE: (x * cos) + (rotate_half(x) * sin).

    Sim-Bimanual imports this helper directly to retain its native RoPE path.

    Args:
        q: [B, S, h, D]
        k: [B, S, H_kv, D]
        cos: [1, S, 1, D] or broadcastable
        sin: [1, S, 1, D] or broadcastable
    """
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _broadcast_und_kv(
    cached_kv: list[tuple[torch.Tensor, torch.Tensor]],
    batch_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Expand batch-1 UND K/V to the GEN batch as views; return other caches unchanged.

    T2I ``num_outputs_per_prompt > 1`` encodes the shared prompt once, so
    the cache stays batch 1 while the GEN pathway runs ``batch_size`` latents.
    """
    if batch_size == 1 or not cached_kv or cached_kv[0][0].shape[0] != 1:
        return cached_kv
    return [
        (key.expand(batch_size, *key.shape[1:]), value.expand(batch_size, *value.shape[1:])) for key, value in cached_kv
    ]


# ---------------------------------------------------------------------------
# Timestep Embedder
# ---------------------------------------------------------------------------
class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: int = 10000,
    ) -> None:
        super().__init__()
        # Preserve checkpoint-compatible parameter names.
        self.linear_1 = nn.Linear(frequency_embedding_size, hidden_size, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size

        half = frequency_embedding_size // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None] * self.freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.linear_2(self.act(self.linear_1(t_freq)))


# ---------------------------------------------------------------------------
# GatedMLP (replaces TRT-LLM GatedMLP)
# ---------------------------------------------------------------------------
class Cosmos3GatedMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_proj",
        )
        self.up_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Cosmos3NPUFusedGatedMLP(nn.Module):
    stacked_params_mapping = (("gate_up_proj", "gate_proj", 0), ("gate_up_proj", "up_proj", 1))

    def __init__(self, hidden_size: int, intermediate_size: int, prefix: str) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            gather_output=False,
            return_bias=False,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            return_bias=False,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_up_proj(x)))


def _make_mlp(mlp_cls, *, hidden_size, intermediate_size, prefix, quant_config, allow_packed_ffn: bool = True):
    if (
        allow_packed_ffn
        and mlp_cls is Cosmos3GatedMLP
        and quant_config is None
        and current_omni_platform.is_npu()
        and get_tensor_model_parallel_world_size() == 1
    ):
        return Cosmos3NPUFusedGatedMLP(hidden_size, intermediate_size, prefix)
    return mlp_cls(
        hidden_size=hidden_size, intermediate_size=intermediate_size, prefix=prefix, quant_config=quant_config
    )


# ---------------------------------------------------------------------------
# Attention Modules
# ---------------------------------------------------------------------------
class _Cosmos3AttentionProjections(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        qkv_layout: QKVSpec,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rotary_embedding = Cosmos3RotaryEmbedding()

        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads_local = self.num_heads // tp_size
        self.num_kv_heads_local = self.num_kv_heads // tp_size

        plan = qkv_layout if isinstance(qkv_layout, NPUPackedQKV) else None
        self.eagle_op = plan.eagle if plan is not None else None
        self.qkv_layout = "packed" if plan is not None else qkv_layout
        if self.qkv_layout == "packed":
            self.stacked_params_mapping = [(".to_qkv", f".to_{shard}", shard) for shard in ("q", "k", "v")]
            self.to_qkv = QKVParallelLinear(
                hidden_size,
                head_dim,
                num_attention_heads,
                total_num_kv_heads=num_key_value_heads,
                bias=False,
                return_bias=False,
                quant_config=plan.config if plan is not None else quant_config,
                prefix=f"{prefix}.to_qkv",
            )
            self.num_kv_heads_local = self.to_qkv.num_kv_heads
            return

        self.to_q = ColumnParallelLinear(
            hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_q",
        )
        self.to_k = ColumnParallelLinear(
            hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_k",
        )
        self.to_v = ColumnParallelLinear(
            hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_v",
        )

    def project_qkv(
        self, hidden_states: torch.Tensor, *, packed: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qkv_layout == "split":
            q, k, v = self.to_q(hidden_states), self.to_k(hidden_states), self.to_v(hidden_states)
        else:
            kv_width = self.num_kv_heads_local * self.head_dim
            if packed is None:
                packed = self.to_qkv(hidden_states)
            q, k, v = packed.split((self.num_heads_local * self.head_dim, kv_width, kv_width), dim=-1)
        return (
            q.unflatten(-1, (self.num_heads_local, self.head_dim)),
            k.unflatten(-1, (self.num_kv_heads_local, self.head_dim)),
            v.unflatten(-1, (self.num_kv_heads_local, self.head_dim)),
        )

    def _project_with_rope(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        qk_norm: bool,
        cache_v: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.eagle_op is not None and qk_norm and self.norm_q.variance_epsilon == self.norm_k.variance_epsilon:
            packed = self.to_qkv(hidden_states)
            result = self.eagle_op(
                packed, self.norm_q.weight, self.norm_k.weight, cos, sin, self.norm_q.variance_epsilon
            )
            if result is not None:
                return result
            q, k, v = self.project_qkv(hidden_states, packed=packed)
        else:
            q, k, v = self.project_qkv(hidden_states)

        if cache_v and self.qkv_layout == "packed":
            v = v.clone(memory_format=torch.contiguous_format)
        if qk_norm:
            q, k = self.norm_q(q), self.norm_k(k)
        q, k = self.rotary_embedding(q, k, cos, sin)
        return q, k, v


class Cosmos3CausalAttention(_Cosmos3AttentionProjections):
    """Understanding pathway: causal self-attention on text tokens.

    Returns (output, K, V) where K/V are post-norm, post-RoPE for the
    generation pathway's cross-attention.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        use_und_k_norm_for_gen: bool = False,
        quant_config: QuantizationConfig | None = None,
        qkv_layout: QKVSpec = "split",
        prefix: str = "",
        operation: AttentionOperation | None = None,
    ) -> None:
        super().__init__(
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, quant_config, prefix, qkv_layout
        )
        self.to_out = RowParallelLinear(
            self.num_heads * self.head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_out",
        )

        self.norm_q = QKRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.norm_k = QKRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm_und_for_gen = RMSNorm(self.head_dim, eps=rms_norm_eps) if use_und_k_norm_for_gen else None

        # skip_sequence_parallel=True because the UND pathway is
        # computed once and replicated across SP ranks.
        # Only the GEN pathway is sequence-sharded.
        self.attn = build_attention(
            num_heads=self.num_heads_local,
            head_size=self.head_dim,
            causal=True,
            role="cosmos3.und",
            operation=operation,
            role_category="self",
            softmax_scale=1.0 / (self.head_dim**0.5),
            num_kv_heads=self.num_kv_heads_local,
            skip_sequence_parallel=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = hidden_states.shape

        q, k, v = self._project_with_rope(hidden_states, freqs_cos, freqs_sin, qk_norm=True, cache_v=True)
        if self.k_norm_und_for_gen is not None:
            k = F.rms_norm(
                k,
                (self.head_dim,),
                self.k_norm_und_for_gen.weight,
                eps=self.k_norm_und_for_gen.variance_epsilon,
            )

        out = self.attn(q, k, v).reshape(B, S, -1)
        return self.to_out(out), k, v


class Cosmos3CrossAttention(_Cosmos3AttentionProjections):
    """Generation pathway: full attention where visual Q attends to all K/V.

    * **Non-SP path**: explicit ``cat([k_und, k_gen])``.  Text conditioning is
      always present because K/V are physically concatenated.

    * **SP path** (Ulysses active): ``k_und``/``v_und`` are passed as
      ``joint_key``/``joint_value`` in ``AttentionMetadata``.  The Ulysses
      wrapper head-slices the replicated UND K/V and performs all-to-all on the
      sharded GEN Q/K/V so every query sees the full context.
    """

    attention_execution = DEFAULT_ATTENTION_EXECUTION

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        quant_config: QuantizationConfig | None = None,
        qk_norm: bool = True,
        qkv_layout: QKVSpec = "split",
        prefix: str = "",
        operation: AttentionOperation | None = None,
    ) -> None:
        super().__init__(
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, quant_config, prefix, qkv_layout
        )
        self.to_out = RowParallelLinear(
            self.num_heads * self.head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_out",
        )

        self.qk_norm = qk_norm
        if self.qk_norm:
            self.norm_q = QKRMSNorm(self.head_dim, eps=rms_norm_eps)
            self.norm_k = QKRMSNorm(self.head_dim, eps=rms_norm_eps)

        # GEN already supplies BSND tensors; keep that layout in Ascend flash attention.
        attention_layout = "BSND" if current_omni_platform.is_npu() else None
        # Attention consumes the rank-local heads produced by the TP projections.
        self.attn = build_attention(
            num_heads=self.num_heads_local,
            head_size=self.head_dim,
            causal=False,
            # Keep legacy per_role.self routing; exact roles opt into overrides.
            role="cosmos3.gen",
            operation=operation,
            role_category="self",
            softmax_scale=1.0 / (self.head_dim**0.5),
            num_kv_heads=self.num_kv_heads_local,
            qkv_layout=attention_layout,
        )
        # Multi-control attention operates on one full [control_i, target]
        # sequence at a time. Keep those sequences replicated when Ulysses is
        # active; sharding the concatenated [control_1, ..., control_N, target]
        # layout would split the per-control ranges across ranks.
        self.multi_control_attn = build_attention(
            num_heads=self.num_heads_local,
            head_size=self.head_dim,
            causal=False,
            role="cosmos3.gen_multi_control",
            operation=replace(
                operation, identity=operation.identity + ".multi_control", role="cosmos3.gen_multi_control"
            )
            if operation is not None
            else None,
            role_category="self",
            softmax_scale=1.0 / (self.head_dim**0.5),
            num_kv_heads=self.num_kv_heads_local,
            prefix=f"{prefix}.multi_control_attn",
            skip_sequence_parallel=True,
            qkv_layout=attention_layout,
        )

    # TODO(follow-up): collapse _forward_local and _forward_sp into a single
    # joint-based path when NoParallelAttention can process joint_key/value.
    # Currently the non-SP path must concatenate the replicated UND K/V explicitly,
    # while the SP path passes it as joint_*.

    # -- Non-SP path: explicit K/V concatenation + framework Attention --------

    def _forward_local(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        B, S_gen = q.shape[:2]
        k_all = torch.cat([k_und, k], dim=1)
        v_all = torch.cat([v_und, v], dim=1)

        metadata = AttentionMetadata(extra={"protected_kv_prefix": k_und.shape[1]})
        out = self.attn.for_layout(attention_layout)(
            q,
            k_all,
            v_all,
            metadata,
        )
        return out.reshape(B, S_gen, -1)

    # -- SP path: framework Attention with joint_key/value -------------------

    def _forward_sp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        B, S_gen = q.shape[:2]

        # Zero-length joint_query satisfies the Ulysses contract
        # (joint_query, joint_key, joint_value must all be present) without
        # adding text tokens to Q.  joint_len=0 keeps post_attention on the
        # standard reverse-all-to-all path (no joint-output splitting).
        joint_q = q.new_empty(B, 0, self.num_heads_local, self.head_dim)

        suffix_padding = 0
        gen_mask = None
        joint_mask = None
        sparse_sp_padding = 0
        if is_forward_context_available():
            ctx = get_forward_context()
            if attention_layout is not None or isinstance(
                getattr(self.attn, "attn_spec", None), BlockSparseAttentionSpec
            ):
                sparse_sp_padding = ctx.sp_padding_size
            elif ctx.sp_original_seq_len is not None and ctx.sp_padding_size > 0:
                parallel = ctx.omni_diffusion_config.parallel_config if ctx.omni_diffusion_config else None
                if (
                    parallel is not None
                    and parallel.ulysses_degree > 1
                    and parallel.ring_degree == parallel.allgather_degree == 1
                    and parallel.ulysses_mode == "strict"
                ):
                    suffix_padding = ctx.sp_padding_size
                else:
                    padded_seq_len = ctx.sp_original_seq_len + ctx.sp_padding_size
                    gen_mask = torch.ones(B, padded_seq_len, dtype=torch.bool, device=q.device)
                    gen_mask[:, ctx.sp_original_seq_len :] = False
                    # UND K/V are trimmed to the common real text length before GEN
                    # attention, so every remaining joint key is valid.
                    joint_mask = torch.ones(B, k_und.shape[1], dtype=torch.bool, device=q.device)

        attn_metadata = AttentionMetadata(
            attn_mask=gen_mask,
            joint_attn_mask=joint_mask,
            joint_query=joint_q,
            joint_key=k_und,
            joint_value=v_und,
            joint_strategy="front",
            ulysses_suffix_padding=suffix_padding,
            extra={"protected_kv_prefix": k_und.shape[1], "ulysses_sp_padding": sparse_sp_padding},
        )
        attention = self.attn.for_layout(attention_layout)
        out = attention(q, k, v, attn_metadata)
        return out.reshape(B, S_gen, -1)

    def _forward_multiview(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        multiview_layout: Any,
    ) -> torch.Tensor:
        del q, k, v, k_und, v_und, multiview_layout
        raise TypeError("The base Cosmos3 transformer does not support multiview attention layouts.")

    def _forward_multi_control(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        control_token_sizes: tuple[int, ...],
        control_weights: tuple[float, ...],
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        """Run independent attention per control and weight target outputs.

        For control ``i``, both its queries and the target queries attend to
        ``[text, control_i, target]``. Each control keeps the output from its
        own pass, while target outputs are combined using normalized weights.
        """
        if len(control_token_sizes) != len(control_weights):
            raise ValueError(
                "Cosmos3 control token sizes and weights must have the same length: "
                f"sizes={len(control_token_sizes)}, weights={len(control_weights)}."
            )
        control_tokens = sum(control_token_sizes)
        if control_tokens <= 0 or control_tokens >= q.shape[1]:
            raise ValueError(
                "Cosmos3 multi-control attention requires non-empty control and target token ranges, "
                f"got control_tokens={control_tokens}, total_tokens={q.shape[1]}."
            )

        q_target = q[:, control_tokens:]
        k_target = k[:, control_tokens:]
        v_target = v[:, control_tokens:]
        control_outputs: list[torch.Tensor] = []
        target_output: torch.Tensor | None = None
        metadata = AttentionMetadata(extra={"protected_kv_prefix": k_und.shape[1]})
        start = 0
        for size, weight in zip(control_token_sizes, control_weights, strict=True):
            if size <= 0:
                raise ValueError(f"Cosmos3 control token sizes must be positive, got {control_token_sizes}.")
            end = start + size
            q_control = q[:, start:end]
            k_control = k[:, start:end]
            v_control = v[:, start:end]
            q_pair = torch.cat([q_control, q_target], dim=1)
            k_pair = torch.cat([k_und, k_control, k_target], dim=1)
            v_pair = torch.cat([v_und, v_control, v_target], dim=1)
            pair_output = self.multi_control_attn.for_layout(attention_layout)(
                q_pair,
                k_pair,
                v_pair,
                metadata,
            )
            control_outputs.append(pair_output[:, :size])
            weighted_target = pair_output[:, size:] * weight
            target_output = weighted_target if target_output is None else target_output + weighted_target
            start = end

        if start != control_tokens or target_output is None:
            raise RuntimeError("Cosmos3 multi-control attention failed to cover all control token ranges.")
        output = torch.cat([*control_outputs, target_output], dim=1)
        return output.reshape(q.shape[0], q.shape[1], -1)

    # -- Public forward: routes to the appropriate path ----------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        control_token_sizes: tuple[int, ...] | None = None,
        control_weights: tuple[float, ...] | None = None,
        multiview_layout: Any | None = None,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, S_gen_local, hidden_size] (may be sequence-sharded)
            k_und: [B, S_und, H_kv_local, D] pre-computed UND keys (TP-sharded, post-norm/RoPE);
                may be a batch-1 cache expanded to B as a view
            v_und: [B, S_und, H_kv_local, D] pre-computed UND values (TP-sharded); same as k_und
            freqs_cos: [B, S_gen_local, 1, D]
            freqs_sin: [B, S_gen_local, 1, D]
        """
        B, S_gen, _ = hidden_states.shape

        q, k, v = self._project_with_rope(hidden_states, freqs_cos, freqs_sin, qk_norm=self.qk_norm)

        if multiview_layout is not None:
            if control_token_sizes is not None or control_weights is not None:
                raise ValueError("Cosmos3 multiview attention cannot use the multi-control attention path.")
            out = self._forward_multiview(q, k, v, k_und, v_und, multiview_layout)
        elif control_token_sizes is not None or control_weights is not None:
            if control_token_sizes is None or control_weights is None:
                raise ValueError("Cosmos3 multi-control attention requires both control token sizes and weights.")
            out = self._forward_multi_control(
                q,
                k,
                v,
                k_und,
                v_und,
                control_token_sizes,
                control_weights,
                attention_layout,
            )
        elif not self.attention_execution.single_device_strategy and _is_sp_active():
            out = self._forward_sp(q, k, v, k_und, v_und, attention_layout)
        else:
            out = self._forward_local(q, k, v, k_und, v_und, attention_layout)

        return self.to_out(out)


# ---------------------------------------------------------------------------
# Decoder Layers
# ---------------------------------------------------------------------------
class Cosmos3UndDecoderLayer(nn.Module):
    """Understanding pathway decoder layer: causal self-attention + MLP."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        allow_packed_ffn: bool = True,
        use_und_k_norm_for_gen: bool = False,
        quant_config: QuantizationConfig | None = None,
        qkv_layout: QKVSpec = "split",
        prefix: str = "",
        operation: AttentionOperation | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = Cosmos3CausalAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            use_und_k_norm_for_gen=use_und_k_norm_for_gen,
            quant_config=quant_config,
            qkv_layout=qkv_layout,
            prefix=f"{prefix}.self_attn",
            operation=operation,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = _make_mlp(
            Cosmos3GatedMLP,
            allow_packed_ffn=allow_packed_ffn,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (hidden_states, K, V) where K/V are for GEN cross-attention."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        cos, sin = freqs
        attn_out, k, v = self.self_attn(hidden_states, cos, sin)
        hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        hidden_states = residual + self.mlp(hidden_states)

        return hidden_states, k, v


class Cosmos3GenDecoderLayer(nn.Module):
    """Generation pathway decoder layer: cross-attention (to UND K/V) + MLP."""

    def __init__(
        self,
        *,
        layer_idx: int | None = None,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        quant_config: QuantizationConfig | None = None,
        mlp_cls: type[nn.Module] = Cosmos3GatedMLP,
        allow_packed_ffn: bool = True,
        cross_attention_cls: type[nn.Module] = Cosmos3CrossAttention,
        qk_norm: bool = True,
        qkv_layout: QKVSpec = "split",
        prefix: str = "",
        operation: AttentionOperation | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cross_attention = cross_attention_cls(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            quant_config=quant_config,
            qk_norm=qk_norm,
            qkv_layout=qkv_layout,
            prefix=f"{prefix}.cross_attention",
            operation=operation,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = _make_mlp(
            mlp_cls,
            allow_packed_ffn=allow_packed_ffn,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        k_und: torch.Tensor | None = None,
        v_und: torch.Tensor | None = None,
        freqs_cos: torch.Tensor | None = None,
        freqs_sin: torch.Tensor | None = None,
        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        freqs_gen: tuple[torch.Tensor, torch.Tensor] | None = None,
        control_token_sizes: tuple[int, ...] | None = None,
        control_weights: tuple[float, ...] | None = None,
        multiview_layout: Any | None = None,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        if cached_kv is not None:
            if self.layer_idx is None:
                raise ValueError("Cosmos3 GEN layer requires layer_idx when cached_kv is provided.")
            k_und, v_und = cached_kv[self.layer_idx]
        if freqs_gen is not None:
            freqs_cos, freqs_sin = freqs_gen
        if k_und is None or v_und is None or freqs_cos is None or freqs_sin is None:
            raise ValueError("Cosmos3 GEN layer requires k_und/v_und/freqs_cos/freqs_sin.")

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states = self.cross_attention(
            hidden_states,
            k_und=k_und,
            v_und=v_und,
            freqs_cos=freqs_cos,
            freqs_sin=freqs_sin,
            control_token_sizes=control_token_sizes,
            control_weights=control_weights,
            multiview_layout=multiview_layout,
            attention_layout=attention_layout,
        )
        return self._forward_post_attention(hidden_states, residual)

    def _forward_post_attention(self, attn_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        hidden_states = residual + self.mlp(hidden_states)

        return hidden_states


# ---------------------------------------------------------------------------
# Language Model (Understanding pathway)
# ---------------------------------------------------------------------------
class _Cosmos3StagedEmbedding(nn.Embedding):
    """Stage the large UND embedding only when selected for on-demand offload."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self._stager: PinnedModuleStager | None = None

    def load_to_device(self) -> None:
        if self._stager is not None:
            self._stager.load()

    def offload_to_cpu(self) -> None:
        # The backend calls this after checkpoint loading. Snapshotting earlier
        # would retain uninitialized or meta weights instead of the checkpoint.
        if self._stager is None:
            self._stager = PinnedModuleStager(self, get_local_device())
        self._stager.offload()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self._stager is None:
            return super().forward(input)
        try:
            self.load_to_device()
            return super().forward(input)
        finally:
            self.offload_to_cpu()


class Cosmos3LanguageModel(nn.Module):
    """Understanding pathway: a standard causal LM that processes text tokens.

    Returns per-layer K/V tensors for the generation pathway's cross-attention.
    The UND pathway is independent of the denoising step, so its K/V can be
    computed once and reused across all sampling steps.
    """

    _layerwise_offload_blocks_attrs = ["layers"]

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        vocab_size: int,
        rms_norm_eps: float,
        rope_theta: float,
        mrope_section: list[int],
        use_und_k_norm_for_gen: bool = False,
        quant_config: QuantizationConfig | None = None,
        release_completed_blocks_to_meta: bool = False,
        allow_packed_ffn: bool = True,
        resolve_qkv: Cosmos3QKVLayoutResolver | None = None,
        prefix: str = "",
        attention_component: str = "transformer",
        attention_strategy_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = _Cosmos3StagedEmbedding(vocab_size, hidden_size)
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(
            head_dim=head_dim,
            rope_theta=rope_theta,
            mrope_section=mrope_section,
        )
        self.layers = nn.ModuleList()
        for i in range(num_hidden_layers):
            layer = Cosmos3UndDecoderLayer(
                allow_packed_ffn=allow_packed_ffn,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                rms_norm_eps=rms_norm_eps,
                use_und_k_norm_for_gen=use_und_k_norm_for_gen,
                quant_config=quant_config,
                qkv_layout=resolve_qkv(f"{prefix}.layers.{i}.self_attn", quant_config) if resolve_qkv else "split",
                prefix=f"{prefix}.layers.{i}",
                operation=AttentionOperation(
                    f"und.{i}", i, "cosmos3.und", "self", invariant=True, component=attention_component
                )
                if attention_strategy_enabled
                else None,
            )
            if release_completed_blocks_to_meta:
                release_module_parameters_to_meta(layer)
            self.layers.append(layer)
        # TODO: Not used right now, will be used in the future for prompt upsampler.
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        text_ids: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            text_ids: [B, S] token IDs
            freqs: (cos, sin) each [B, S, 1, D]

        Returns:
            List of (K, V) per layer, each [B, S, H_kv, D].

        No padding mask is applied: with right-padding + causal self-attention,
        real query positions only attend to real keys, and the caller trims pad
        K/V via ``max_real_len`` before the GEN cross-attention sees them.
        """
        hidden = self.embed_tokens(text_ids)

        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            hidden, k, v = layer(hidden, freqs)
            cached_kv.append((k, v))

        return cached_kv


# ---------------------------------------------------------------------------
# Main Transformer
# ---------------------------------------------------------------------------
class Cosmos3GenSPPrepare(nn.Module):
    """Module boundary used by _sp_plan to shard GEN states and RoPE together."""

    def forward(
        self,
        hidden_gen: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # A transfer denoising step may run a full-control branch followed by a
        # shorter no-control branch in one ForwardContext. Auto-padding metadata
        # belongs to one branch only and must not truncate a later gather.
        if is_forward_context_available():
            ctx = get_forward_context()
            ctx.sp_padding_size = 0
            ctx.sp_original_seq_len = None
        return hidden_gen, freqs_cos, freqs_sin


class _GenPrepared(NamedTuple):
    """GEN-pathway state shared by normal and cached execution."""

    hidden_gen: torch.Tensor
    time_embed: torch.Tensor
    t: int
    h: int
    w: int
    s_video: int
    s_control: int
    s_action: int
    s_sound: int
    has_control: bool
    has_action: bool
    has_sound: bool
    action_domain_ids: torch.Tensor | None
    ulysses_size: int
    use_multi_control_attention: bool
    multi_control_token_sizes: tuple[int, ...] | None
    multi_control_weights: tuple[float, ...] | None
    # Execution-layout state; set only by Cosmos3VFMTransformer._shard_gen_prep.
    freqs_gen: tuple[torch.Tensor, torch.Tensor] | None = None
    defer_gen_gather: bool = False


class Cosmos3VFMTransformer(nn.Module):
    """Cosmos3 VFM Transformer: UND language model + GEN denoising layers.

    The UND pathway runs once per generation (K/V cached). The GEN pathway
    runs at each denoising step over the target video/image latent stream and
    optional transfer-control, action, and sound latent streams.

    Layerwise offloading uses ``gen_layers`` as the GEN block container.  The
    nested UND language model declares its own ``layers`` container so the two
    pathways are offloaded as independent rings.

    Model-level CPU offload is Cosmos3-local: the UND ``reasoner`` and GEN
    ``generator`` components are swapped at the phase boundaries marked by
    ``with self._offload_context(...)``.

    Sequence parallelism uses ``_sp_plan`` to shard/gather the GEN pathway at
    module boundaries. ``Cosmos3CrossAttention`` checks
    ``forward_context.sp_active`` at runtime and routes to the framework
    ``Attention`` layer (with Ulysses all-to-all) or plain SDPA accordingly.
    """

    attention_strategy_support = StrategyModelSupport(
        prepares_inputs=True, ulysses=True, ring=True, tensor_parallel=True
    )
    attention_execution = DEFAULT_ATTENTION_EXECUTION

    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        # Cosmos3 GEN blocks return only hidden_states.  Per-layer UND K/V
        # conditioning uses the transformer's cache-dit fallback path.
        block_forward_patterns={
            "gen_layers": ForwardPattern.Pattern_3,
        },
        has_separate_cfg=True,
        check_forward_pattern=False,
    )

    _repeated_blocks = ["Cosmos3GenDecoderLayer"]

    _layerwise_offload_blocks_attrs = ["gen_layers"]

    packed_modules_mapping = {}

    _language_model_cls = Cosmos3LanguageModel
    _gen_layer_cls = Cosmos3GenDecoderLayer
    _gen_mlp_cls = Cosmos3GatedMLP
    _supports_packed_ffn = True
    _cross_attention_cls = Cosmos3CrossAttention

    @staticmethod
    def _is_transformer_block(name: str, module) -> bool:
        return ("gen_layers" in name or "language_model.layers" in name) and name.split(".")[-1].isdigit()

    _hsdp_shard_conditions = [_is_transformer_block]

    # Block weights load correctly through each block's own loader: the
    # pipeline's checkpoint key remap is applied per group and no tensor
    # conversion happens only in the root's load_weights. Required by
    # hsdp_weight_load_strategy="pre_sharded".
    _hsdp_pre_sharded_block_load = True

    # Modules whose parameters must NOT be FSDP-sharded at the root level.
    # time_embedder is cast to fp32 by post_load_weights for precision; if it
    # were swept into the root flat-parameter under MixedPrecisionPolicy(param_dtype=bf16),
    # the dtype upcast would be silently reverted, causing dtype mismatch in forward.
    _hsdp_ignored_modules = ["time_embedder"]

    _sp_plan = {
        "gen_sp_prepare": {
            0: SequenceParallelInput(
                split_dim=1,
                expected_dims=3,
                split_output=True,
                auto_pad=True,
                clone_shard=True,
            ),
            1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True, auto_pad=True),
            2: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True, auto_pad=True),
        },
        "gen_sp_gather": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }

    @staticmethod
    def _validate_supported_config(model_config: Any) -> None:
        """Fail loudly when a checkpoint requests an unsupported architecture."""
        expected_values = {
            "qk_norm_for_diffusion": True,
            "qk_norm_for_text": True,
            "position_embedding_type": "unified_3d_mrope",
            "unified_3d_mrope_reset_spatial_ids": True,
            "joint_attn_implementation": "two_way",
        }
        for key, expected in expected_values.items():
            actual = _tf_config_get(model_config, key, expected)
            if actual != expected:
                raise ValueError(f"Unsupported Cosmos3 transformer config: {key}={actual!r}; expected {expected!r}.")

    @classmethod
    def _resolve_rms_norm_eps(cls, model_config: Any) -> float:
        return float(_tf_config_get(model_config, "rms_norm_eps", 1e-6))

    @classmethod
    def _resolve_rope_theta(cls, model_config: Any) -> float:
        return float(_tf_config_get(model_config, "rope_theta", 5_000_000))

    @classmethod
    def _resolve_mrope_section(cls, model_config: Any) -> list[int]:
        rope_scaling = _tf_config_get(model_config, "rope_scaling", {}) or {}
        return list(rope_scaling.get("mrope_section", [24, 20, 20]))

    def _language_model_kwargs(self) -> dict[str, Any]:
        return {}

    def validate_loaded_weights(self, loaded: set[str]) -> None:
        del loaded

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        *,
        read_qkv_scales: Callable[[], dict[str, float]] = dict,
        attention_component: str = "transformer",
        temporal_compression_factor: int | None = None,
        sound_gen: bool = False,
        sound_dim: int | None = None,
        sound_latent_fps: float | None = None,
    ) -> None:
        super().__init__()
        attention_strategy_enabled = (
            getattr(getattr(od_config, "diffusion_attention_config", None), "strategy", None) is not None
        )
        if attention_strategy_enabled and type(self) is not Cosmos3VFMTransformer:
            raise ValueError(f"{type(self).__name__} does not support attention strategies")
        model_config = od_config.tf_model_config
        self._validate_supported_config(model_config)

        self.hidden_size = int(_tf_config_get(model_config, "hidden_size", 4096))
        self.num_hidden_layers = int(_tf_config_get(model_config, "num_hidden_layers", 36))
        self.num_attention_heads = int(_tf_config_get(model_config, "num_attention_heads", 32))
        self.num_key_value_heads = int(_tf_config_get(model_config, "num_key_value_heads", 8))
        self.head_dim = int(_tf_config_get(model_config, "head_dim", 128))
        self.intermediate_size = int(_tf_config_get(model_config, "intermediate_size", 12288))
        self.vocab_size = int(_tf_config_get(model_config, "vocab_size", 151936))
        self.rms_norm_eps = self._resolve_rms_norm_eps(model_config)
        self.rope_theta = self._resolve_rope_theta(model_config)
        self.mrope_section = self._resolve_mrope_section(model_config)
        self.qk_norm_for_diffusion = bool(_tf_config_get(model_config, "qk_norm_for_diffusion", True))
        self.latent_patch_size = int(_tf_config_get(model_config, "latent_patch_size", 2))
        self.latent_channel_size = int(_tf_config_get(model_config, "latent_channel", 48))
        self.timestep_scale = float(_tf_config_get(model_config, "timestep_scale", 0.001))
        self.base_fps = float(_tf_config_get(model_config, "base_fps", 24.0))
        self.sound_gen = sound_gen
        self.sound_dim = sound_dim
        self.sound_latent_fps = sound_latent_fps
        if self.sound_gen and (sound_dim is None or sound_latent_fps is None):
            raise ValueError(
                "Cosmos3VFMTransformer requires an explicit sound_dim and sound_latent_fps when sound_gen is True; "
                "the pipeline must pass Cosmos3SoundTokenizer.latent_ch so the audio projection "
                "layers are sized from the authoritative AVAE latent width."
            )
        action_gen_value = _od_config_get(od_config, "action_gen", None)
        action_dim_value = _od_config_get(od_config, "action_dim", None)
        if action_dim_value is None:
            action_dim_value = _od_config_get(od_config, "max_action_dim", None)
        self.action_gen = _as_bool(action_gen_value) if action_gen_value is not None else False
        self.action_dim = int(action_dim_value if action_dim_value is not None else 64)
        self.num_embodiment_domains = int(_od_config_get(od_config, "num_embodiment_domains", 32))
        if temporal_compression_factor is None:
            temporal_compression_factor = _tf_config_get(model_config, "temporal_compression_factor", 4)
        self.temporal_compression_factor = int(temporal_compression_factor)
        self.temporal_compression_factor_sound = int(
            _tf_config_get(model_config, "temporal_compression_factor_sound", 1)
        )
        self.temporal_compression_factor_sound = int(
            _tf_config_get(model_config, "temporal_compression_factor_sound", 1)
        )
        self.enable_fps_modulation = bool(_tf_config_get(model_config, "enable_fps_modulation", True))
        self.temporal_modality_margin = int(
            _tf_config_get(
                model_config,
                "unified_3d_mrope_temporal_modality_margin",
                15000,
            )
        )
        self.patch_latent_dim = (self.latent_patch_size**2) * self.latent_channel_size

        self.use_und_k_norm_for_gen = _tf_config_get(model_config, "use_und_k_norm_for_gen", None)

        dtype = od_config.dtype
        language_model_quant_config, gen_layers_quant_config = _resolve_cosmos3_quant_configs(
            getattr(od_config, "quantization_config", None)
        )
        use_hsdp = bool(getattr(getattr(od_config, "parallel_config", None), "use_hsdp", False))
        release_completed_blocks_to_meta = (
            use_hsdp and getattr(od_config, "hsdp_weight_load_strategy", "full") == "pre_sharded"
        )
        allow_packed_ffn = not release_completed_blocks_to_meta
        if current_omni_platform.is_npu() and not use_hsdp:
            offload = resolve_offload(od_config)
            allow_packed_ffn = not (
                offload.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
                and offload.offloads(DIT_COMPONENT)
            )
        allow_packed_ffn = allow_packed_ffn and self._supports_packed_ffn
        mixed_precision_config, mixed_precision_source = resolve_mixed_precision_config(od_config)
        if mixed_precision_config is None:
            if mixed_precision_source == "additional_config_disabled":
                logger.info("Cosmos3 checkpoint mixed-precision policy disabled by additional_config")
        else:
            logger.info(
                "Cosmos3 mixed precision active (source=%s): first_steps=%d last_steps=%d reasoner=%s",
                mixed_precision_source,
                mixed_precision_config.first_steps,
                mixed_precision_config.last_steps,
                mixed_precision_config.reasoner,
            )
        _validate_mixed_precision_runtime(mixed_precision_config, od_config)

        # Subclasses and streaming loaders have their own checkpoint contracts.
        policy = parse_qkv_fusion_policy(od_config)
        resolve_qkv = None
        if (
            policy != "off"
            and type(self) is Cosmos3VFMTransformer
            and not release_completed_blocks_to_meta
            and not offload_streams_blocks(od_config)
        ):
            npu_device = eagle = None
            if (
                current_omni_platform.is_npu()
                and dtype == torch.bfloat16
                and self.qk_norm_for_diffusion
                and (self.hidden_size, self.num_attention_heads, self.num_key_value_heads, self.head_dim)
                == (4096, 32, 8, 128)
                and get_tensor_model_parallel_world_size() == 1
                and not _pp_parallel_active()
                and not getattr(od_config, "lora_path", None)
                and not host_weight_runtime_enabled(od_config)
                and mixed_precision_config is None
            ):
                try:
                    from vllm_ascend.utils import get_ascend_device_type
                except ImportError:
                    pass
                else:
                    npu_device = get_ascend_device_type().name
                if npu_device in ("A2", "A3", "A5"):
                    from vllm_omni.diffusion.layers.fused_qk_norm_rope import resolve_full_width_eagle

                    eagle = resolve_full_width_eagle()
                    logger.info("Cosmos3 %s: full-width Eagle available=%s", npu_device, eagle is not None)
            resolve_qkv = Cosmos3QKVLayoutResolver(policy, dtype, read_qkv_scales, npu_device=npu_device, eagle=eagle)

        is_pp_first_rank, is_pp_last_rank = _pp_stage_flags()

        if is_pp_first_rank:
            language_kwargs = self._language_model_kwargs()
            if issubclass(self._language_model_cls, Cosmos3LanguageModel):
                language_kwargs["allow_packed_ffn"] = allow_packed_ffn
            self.language_model = self._language_model_cls(
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                num_hidden_layers=self.num_hidden_layers,
                num_attention_heads=self.num_attention_heads,
                num_key_value_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                vocab_size=self.vocab_size,
                rms_norm_eps=self.rms_norm_eps,
                rope_theta=self.rope_theta,
                mrope_section=self.mrope_section,
                quant_config=language_model_quant_config,
                release_completed_blocks_to_meta=release_completed_blocks_to_meta,
                prefix="language_model",
                **({"resolve_qkv": resolve_qkv} if resolve_qkv else {}),
                **(
                    {"attention_component": attention_component, "attention_strategy_enabled": True}
                    if attention_strategy_enabled
                    else {}
                ),
                **language_kwargs,
            )

            # Video projection layers are small; not worth quantizing.
            self.proj_in = nn.Linear(self.patch_latent_dim, self.hidden_size)
            self.time_embedder = TimestepEmbedder(self.hidden_size)
        else:
            self.language_model = PPMissingLayer()
            self.proj_in = PPMissingLayer()
            self.time_embedder = PPMissingLayer()
        if is_pp_last_rank:
            self.proj_out = nn.Linear(self.hidden_size, self.patch_latent_dim)
        else:
            self.proj_out = PPMissingLayer()

        if self.action_gen:
            self.action_proj_in = (
                DomainAwareLinear(
                    self.action_dim,
                    self.hidden_size,
                    self.num_embodiment_domains,
                    dtype=dtype,
                )
                if is_pp_first_rank
                else PPMissingLayer()
            )
            self.action_proj_out = (
                DomainAwareLinear(
                    self.hidden_size,
                    self.action_dim,
                    self.num_embodiment_domains,
                    dtype=dtype,
                )
                if is_pp_last_rank
                else PPMissingLayer()
            )
            self.action_modality_embed = nn.Parameter(torch.zeros(self.hidden_size, dtype=dtype))
        if self.sound_gen:
            self.audio_proj_in = nn.Linear(self.sound_dim, self.hidden_size) if is_pp_first_rank else PPMissingLayer()
            self.audio_proj_out = nn.Linear(self.hidden_size, self.sound_dim) if is_pp_last_rank else PPMissingLayer()
            self.audio_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))

        def build_gen_layer(layer_idx: int, prefix: str) -> Cosmos3GenDecoderLayer:
            return self._gen_layer_cls(
                layer_idx=layer_idx,
                operation=AttentionOperation(
                    f"gen.{layer_idx}", layer_idx, "cosmos3.gen", "self", component=attention_component
                )
                if attention_strategy_enabled
                else None,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                num_attention_heads=self.num_attention_heads,
                num_key_value_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                rms_norm_eps=self.rms_norm_eps,
                quant_config=gen_layers_quant_config,
                mlp_cls=self._gen_mlp_cls,
                allow_packed_ffn=allow_packed_ffn,
                cross_attention_cls=self._cross_attention_cls,
                qkv_layout=resolve_qkv(f"{prefix}.cross_attention", gen_layers_quant_config)
                if resolve_qkv
                else "split",
                qk_norm=self.qk_norm_for_diffusion,
                prefix=prefix,
            )

        if _pp_parallel_active():
            self.start_layer, self.end_layer, self.gen_layers = make_layers(
                self.num_hidden_layers,
                lambda prefix: build_gen_layer(int(prefix.split(".")[-1]), prefix),
                prefix="gen_layers",
            )
        else:
            # Distributed groups are not initialized (CPU tests) or PP is a
            # single stage: build the full replica, exactly like world_size=1.
            self.start_layer, self.end_layer = 0, self.num_hidden_layers
            self.gen_layers = nn.ModuleList(
                build_gen_layer(i, f"gen_layers.{i}") for i in range(self.num_hidden_layers)
            )
        if release_completed_blocks_to_meta:
            for layer in self.gen_layers[self.start_layer : self.end_layer]:
                release_module_parameters_to_meta(layer)

        if attention_strategy_enabled:
            self._strategy_forward_signature = inspect.signature(type(self).forward)
            finalize_attention_strategy(self)

        gen_attentions = [
            module
            for module in self.gen_layers.modules()
            if isinstance(module, FrameworkAttention) and getattr(module, "role", None) == "cosmos3.gen"
        ]
        if (attention_strategy_enabled and self.attention_execution.ulysses_degree > 1) or (
            gen_attentions and all(isinstance(attn.attn_spec, BlockSparseAttentionSpec) for attn in gen_attentions)
        ):
            # Static sparse and strategy attention remove synthetic padding after all-to-all.
            self._sp_plan = {
                **self._sp_plan,
                "gen_sp_prepare": {
                    index: replace(spec, mask_free_padding=True)
                    for index, spec in self._sp_plan["gen_sp_prepare"].items()
                },
            }
        if resolve_qkv is not None:
            resolve_qkv.report()

        self.mixed_precision_runtime: Cosmos3MixedPrecisionRuntime | None = None
        if mixed_precision_config is not None:
            self.mixed_precision_runtime = Cosmos3MixedPrecisionRuntime(mixed_precision_config)
            self.mixed_precision_runtime.install(self)
            if self.mixed_precision_runtime.has_routed_experts:
                _validate_moe_mixed_precision_runtime(od_config)

        self.norm_moe_gen = RMSNorm(self.hidden_size, eps=self.rms_norm_eps) if is_pp_last_rank else PPMissingLayer()
        self.gen_sp_prepare = Cosmos3GenSPPrepare()
        self.gen_sp_gather = nn.Identity()

        # Cached state (populated on first forward, reused across denoising steps)
        self.cached_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.cached_freqs_gen: tuple[torch.Tensor, torch.Tensor] | None = None

        self._model_cpu_offload_enabled = False
        self._model_cpu_offload_device: torch.device | None = None
        self._model_cpu_offload_mover: SequentialOffloadHook | None = None
        self._active_model_cpu_offload_component: str | None = None

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_gen"],
            self.hidden_size,
        )

    @property
    def device(self) -> torch.device:
        offload_device = getattr(self, "_model_cpu_offload_device", None)
        if getattr(self, "_model_cpu_offload_enabled", False) and offload_device is not None:
            return offload_device
        return next(self.parameters()).device

    def _model_cpu_offload_components(self) -> dict[str, list[nn.Module]]:
        """Cosmos3's mutually-exclusive reasoner/generator component sets."""
        return {
            "reasoner": [self.language_model.layers],
            "generator": [self.gen_layers],
        }

    def _model_cpu_offload_component_tensor_ids(self) -> set[int]:
        component_tensors: set[int] = set()
        for modules in self._model_cpu_offload_components().values():
            for module in modules:
                component_tensors.update(id(param) for param in module.parameters())
                component_tensors.update(id(buffer) for buffer in module.buffers())
        return component_tensors

    def _move_model_cpu_offload_residents(self) -> None:
        """Keep non-reasoner/non-generator weights resident on the target device."""
        component_tensors = self._model_cpu_offload_component_tensor_ids()
        device = self._model_cpu_offload_device
        if device is None:
            return
        with torch.no_grad():
            for param in self.parameters():
                if id(param) not in component_tensors and param.data.device != device:
                    param.data = param.data.to(device, non_blocking=False)
            for buffer in self.buffers():
                if id(buffer) not in component_tensors and buffer.device != device:
                    buffer.data = buffer.data.to(device, non_blocking=False)

    def _offload_model_cpu_component(self, name: str) -> None:
        mover = self._model_cpu_offload_mover
        if mover is None:
            raise RuntimeError("Cosmos3 model CPU offload is not enabled")
        for module in self._model_cpu_offload_components()[name]:
            mover._to_cpu(module)

    def _load_model_cpu_component(self, name: str) -> None:
        mover = self._model_cpu_offload_mover
        if mover is None:
            raise RuntimeError("Cosmos3 model CPU offload is not enabled")
        for module in self._model_cpu_offload_components()[name]:
            mover._to_gpu(module)

    def enable_model_cpu_offload(
        self,
        *,
        device: torch.device,
        pin_memory: bool = True,
        use_hsdp: bool = False,
    ) -> None:
        """Enable Cosmos3 reasoner/generator CPU swapping inside ``forward``."""
        if getattr(self, "_model_cpu_offload_enabled", False):
            return
        if _pp_parallel_active():
            # Non-first stages have no reasoner and never enter the generator
            # offload context, so their GEN layers would stay on CPU.
            raise NotImplementedError(
                "Cosmos3 model-level CPU offload is not supported together with pipeline parallelism; "
                "disable one of them."
            )

        from vllm_omni.diffusion.offloader.sequential_backend import SequentialOffloadHook

        self._model_cpu_offload_device = torch.device(device)
        self._model_cpu_offload_mover = SequentialOffloadHook(
            offload_targets=[],
            device=self._model_cpu_offload_device,
            pin_memory=pin_memory,
            use_hsdp=use_hsdp,
        )
        self._move_model_cpu_offload_residents()
        for name in self._model_cpu_offload_components():
            self._offload_model_cpu_component(name)
        self._model_cpu_offload_enabled = True
        self._active_model_cpu_offload_component = None
        logger.info("Cosmos3 component-level CPU offload enabled on %s", self._model_cpu_offload_device)

    def disable_model_cpu_offload(self) -> None:
        if not getattr(self, "_model_cpu_offload_enabled", False):
            return
        for name in self._model_cpu_offload_components():
            self._load_model_cpu_component(name)
        if self._model_cpu_offload_device is not None and self._model_cpu_offload_device.type != "cpu":
            current_omni_platform.synchronize()
        self._model_cpu_offload_enabled = False
        self._model_cpu_offload_device = None
        self._model_cpu_offload_mover = None
        self._active_model_cpu_offload_component = None

    def _activate_model_cpu_offload_component(self, name: str) -> None:
        if not getattr(self, "_model_cpu_offload_enabled", False):
            return
        components = self._model_cpu_offload_components()
        if name not in components:
            raise ValueError(f"Unknown Cosmos3 offload component: {name!r} (known: {list(components)})")
        if self._active_model_cpu_offload_component == name:
            return
        self._active_model_cpu_offload_component = None
        for other in components:
            if other != name:
                self._offload_model_cpu_component(other)
        self._load_model_cpu_component(name)
        self._active_model_cpu_offload_component = name

    @contextmanager
    def _model_cpu_offload_context(self, name: str) -> Iterator[None]:
        self._activate_model_cpu_offload_component(name)
        yield

    def _offload_context(self, name: str) -> AbstractContextManager[None]:
        if not getattr(self, "_model_cpu_offload_enabled", False):
            return nullcontext()
        return self._model_cpu_offload_context(name)

    # -- Patchify / Unpatchify -----------------------------------------------

    def _pad_to_patch_size(self, h: int, w: int) -> tuple[int, int, int, int]:
        """Returns (hp, wp, H_padded, W_padded)."""
        p = self.latent_patch_size
        H_padded = ((h + p - 1) // p) * p
        W_padded = ((w + p - 1) // p) * p
        return H_padded // p, W_padded // p, H_padded, W_padded

    def patchify(self, latents: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        """[B, C, t, h, w] -> [B, t*hp*wp, p*p*C], padding h/w if needed."""
        B = latents.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel_size
        hp, wp, H_padded, W_padded = self._pad_to_patch_size(h, w)
        if H_padded != h or W_padded != w:
            latents = F.pad(latents, (0, W_padded - w, 0, H_padded - h))

        x = latents.reshape(B, C, t, hp, p, wp, p)
        x = x.permute(0, 2, 3, 5, 4, 6, 1)  # [B, t, hp, wp, p, p, C]
        return x.reshape(B, t * hp * wp, p * p * C)

    def unpatchify(self, tokens: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        """[B, t*hp*wp, p*p*C] -> [B, C, t, h, w], cropping padding if needed."""
        B = tokens.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel_size
        hp, wp, H_padded, W_padded = self._pad_to_patch_size(h, w)

        x = tokens.reshape(B, t, hp, wp, p, p, C)
        x = x.permute(0, 6, 1, 2, 4, 3, 5)  # [B, C, t, hp, p, wp, p]
        x = x.reshape(B, C, t, H_padded, W_padded)

        if H_padded != h or W_padded != w:
            x = x[:, :, :, :h, :w]
        return x

    def pack_sound(self, sound_latents: torch.Tensor) -> torch.Tensor:
        """[B, C_sound, T_sound] -> [B, T_sound, C_sound]."""
        if sound_latents.ndim != 3:
            raise ValueError(f"Cosmos3 sound latents must have shape [B, C, T], got {tuple(sound_latents.shape)}.")
        if sound_latents.shape[1] != self.sound_dim:
            raise ValueError(
                f"Cosmos3 sound latent channel mismatch: expected {self.sound_dim}, got {sound_latents.shape[1]}."
            )
        return sound_latents.permute(0, 2, 1).contiguous()

    @staticmethod
    def unpack_sound(tokens: torch.Tensor) -> torch.Tensor:
        """[B, T_sound, C_sound] -> [B, C_sound, T_sound]."""
        return tokens.permute(0, 2, 1).contiguous()

    def pack_action(self, action_latents: torch.Tensor) -> torch.Tensor:
        """Validate and return action latents as [B, T_action, D_action] tokens."""
        if action_latents.ndim != 3:
            raise ValueError(f"Cosmos3 action latents must have shape [B, T, D], got {tuple(action_latents.shape)}.")
        if action_latents.shape[-1] != self.action_dim:
            raise ValueError(
                f"Cosmos3 action latent dimension mismatch: expected {self.action_dim}, got {action_latents.shape[-1]}."
            )
        return action_latents.contiguous()

    @staticmethod
    def unpack_action(tokens: torch.Tensor) -> torch.Tensor:
        """Return [B, T_action, D_action] action predictions."""
        return tokens.contiguous()

    # -- RoPE computation ----------------------------------------------------

    def encode_und_kv(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        freqs_und: tuple[torch.Tensor, torch.Tensor] | None = None,
        prepared_length: int | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
        """Encode UND text tokens and return K/V trimmed to real prompt length.

        ``freqs_und`` lets the regular Cosmos3 forward reuse the text mRoPE
        frequencies it computes alongside GEN frequencies. Specialized
        pipelines can omit it and reuse the complete UND encoding path.
        """
        if text_ids.ndim != 2 or text_ids.shape != text_mask.shape:
            raise ValueError(
                "Cosmos3 text IDs/mask must have matching rank-two shapes, "
                f"got {tuple(text_ids.shape)} and {tuple(text_mask.shape)}."
            )
        if prepared_length is not None and text_mask.shape[0] == 1:
            min_real_len = max_real_len = prepared_length
        else:
            text_lengths = text_mask.sum(dim=1).long()
            min_real_len = int(text_lengths.min().item())
            max_real_len = int(text_lengths.max().item())
        if min_real_len <= 0:
            raise ValueError("Cosmos3 prompts must contain at least one real text token.")
        if min_real_len != max_real_len:
            raise ValueError(
                "Cosmos3 requires identical real text lengths within a batch "
                f"(got min={min_real_len}, max={max_real_len})."
            )

        if freqs_und is None:
            text_positions = []
            padded_length = text_ids.shape[1]
            for _ in range(text_mask.shape[0]):
                real_len = max_real_len
                position_ids, _ = compute_mrope_position_ids_text(real_len, temporal_offset=0)
                if real_len < padded_length:
                    position_ids = torch.cat(
                        [position_ids, torch.zeros(3, padded_length - real_len, dtype=position_ids.dtype)],
                        dim=1,
                    )
                text_positions.append(position_ids)
            position_ids = torch.stack(text_positions, dim=1).to(text_ids.device)
            rotary_dtype = dtype if dtype is not None else self.proj_in.weight.dtype
            dummy = torch.empty(0, device=text_ids.device, dtype=rotary_dtype)
            cos_und, sin_und = self.language_model.rotary_emb(dummy, position_ids=position_ids)
            freqs_und = cos_und.unsqueeze(2), sin_und.unsqueeze(2)

        with self._offload_context("reasoner"):
            full_kv = self.language_model(text_ids, freqs_und)
        # K/V stay replicated; framework Attention head-slices them through
        # joint_key/value when tensor parallelism is active.
        trimmed_kv = [(key[:, :max_real_len], value[:, :max_real_len]) for key, value in full_kv]
        return trimmed_kv, max_real_len

    def prepare_cfg_text(
        self,
        mask: torch.Tensor,
        length: int,
        video_shape: tuple[int, int, int],
        fps: float | None,
        dtype: torch.dtype,
    ) -> _PreparedText:
        """Prepare one single-row CFG branch before its first denoising step."""
        if not 0 < length <= mask.shape[1]:
            raise ValueError("Cosmos3 prompts must contain a valid number of real text tokens.")
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        und, gen = self._compute_rope_freqs(mask, t, hp, wp, fps, mask.device, dtype, prepared_length=length)
        return _PreparedText(length, und, gen)

    def _compute_rope_freqs(
        self,
        text_mask: torch.Tensor,
        t: int,
        hp: int,
        wp: int,
        fps: float | None,
        device: torch.device,
        dtype: torch.dtype,
        t_action: int | None = None,
        action_start_frame_offset: int = 1,
        action_fps: float | None = None,
        t_sound: int | None = None,
        num_vision_items: int = 1,
        share_vision_temporal_positions: bool = False,
        prepared_length: int | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Compute mRoPE cos/sin for UND text and GEN media pathways."""
        if num_vision_items <= 0:
            raise ValueError(f"Cosmos3 num_vision_items must be positive, got {num_vision_items}.")
        B = text_mask.shape[0]
        S_text = text_mask.shape[1]
        text_lengths = text_mask.sum(dim=1).long() if prepared_length is None else None
        effective_fps = fps if fps is not None and t > 1 else None
        action_frames = int(t_action or 0)
        sound_frames = int(t_sound or 0)

        text_pos_list = []
        gen_pos_list = []
        for b in range(B):
            real_len = int(text_lengths[b].item()) if text_lengths is not None else prepared_length
            assert real_len is not None
            t_pos, t_offset = compute_mrope_position_ids_text(real_len, temporal_offset=0)
            media_temporal_offset = t_offset + self.temporal_modality_margin
            gen_positions = []
            if num_vision_items == 1 or share_vision_temporal_positions:
                v_pos, _ = compute_mrope_position_ids_vision(
                    t,
                    hp,
                    wp,
                    temporal_offset=media_temporal_offset,
                    fps=effective_fps,
                    base_fps=self.base_fps,
                    temporal_compression_factor=self.temporal_compression_factor,
                    enable_fps_modulation=self.enable_fps_modulation,
                )
                gen_positions.extend([v_pos] * num_vision_items)
            else:
                vision_offset: int | float = media_temporal_offset
                for _ in range(num_vision_items):
                    v_pos, vision_offset = compute_mrope_position_ids_vision(
                        t,
                        hp,
                        wp,
                        temporal_offset=vision_offset,
                        fps=effective_fps,
                        base_fps=self.base_fps,
                        temporal_compression_factor=self.temporal_compression_factor,
                        enable_fps_modulation=self.enable_fps_modulation,
                    )
                    gen_positions.append(v_pos)
            if action_frames > 0:
                a_pos, _ = compute_mrope_position_ids_action(
                    action_frames,
                    temporal_offset=media_temporal_offset,
                    action_fps=action_fps if action_fps is not None else fps,
                    base_fps=self.base_fps,
                    base_temporal_compression_factor=self.temporal_compression_factor,
                    enable_fps_modulation=self.enable_fps_modulation,
                    start_frame_offset=action_start_frame_offset,
                )
                gen_positions.append(a_pos)
            if sound_frames > 0:
                s_pos, _ = compute_mrope_position_ids_sound(
                    sound_frames,
                    temporal_offset=media_temporal_offset,
                    sound_latent_fps=self.sound_latent_fps,
                    base_fps=self.base_fps,
                    temporal_compression_factor_sound=getattr(self, "temporal_compression_factor_sound", 1),
                    enable_fps_modulation=self.enable_fps_modulation,
                )
                gen_positions.append(s_pos)
            pos_dtype = gen_positions[0].dtype
            for pos in gen_positions[1:]:
                pos_dtype = torch.promote_types(pos_dtype, pos.dtype)
            v_pos = torch.cat([pos.to(pos_dtype) for pos in gen_positions], dim=1)
            if real_len < S_text:
                t_pos = torch.cat(
                    [t_pos, torch.zeros(3, S_text - real_len, dtype=t_pos.dtype)],
                    dim=1,
                )
            text_pos_list.append(t_pos)
            gen_pos_list.append(v_pos)

        text_pos_ids = torch.stack(text_pos_list, dim=1).to(device)  # [3, B, S_text]
        gen_pos_ids = torch.stack(gen_pos_list, dim=1).to(device)  # [3, B, S_gen]

        rotary_emb = self.language_model.rotary_emb
        _dummy = torch.tensor([], dtype=dtype, device=device)
        cos_und, sin_und = rotary_emb(_dummy, position_ids=text_pos_ids)
        cos_gen, sin_gen = rotary_emb(_dummy, position_ids=gen_pos_ids)

        freqs_und = (cos_und.unsqueeze(2), sin_und.unsqueeze(2))  # (B, S, 1, D)
        freqs_gen = (cos_gen.unsqueeze(2), sin_gen.unsqueeze(2))
        return freqs_und, freqs_gen

    # -- Cache management ----------------------------------------------------

    def reset_cache(self) -> None:
        self.cached_kv = None
        self.cached_freqs_gen = None

    def sound_latent_frames_for_sequence_parallel(
        self,
        *,
        video_shape: tuple[int, int, int],
        sound_frames: int,
        num_vision_items: int = 1,
    ) -> int:
        # Sound is the only modality the packed GEN sequence pairs with here: action and
        # sound are never generated together (the pipeline rejects action+sound), so the
        # base is just the vision tokens.
        #
        # Note: padded frames go through attention and are only trimmed on decode, so SP
        # output is not bit-exact with non-SP (the extra frame perturbs the kept ones).
        from vllm_omni.diffusion.distributed.parallel_state import get_ulysses_parallel_world_size

        ulysses_size = get_ulysses_parallel_world_size()
        if ulysses_size <= 1 or sound_frames <= 0:
            return sound_frames
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        base = num_vision_items * t * hp * wp
        pad = (-(base + sound_frames)) % ulysses_size
        return sound_frames + pad

    def reset_pp_step(self) -> None:
        # PP-aware flag to track if cache is shared across denoising steps
        self._is_first_denoise_step = True

    def _maybe_load_und_cache_from_intermediate_tensors(
        self,
        intermediate_tensors: IntermediateTensors,
    ) -> None:
        """Load UND K/V and GEN RoPE freqs forwarded from an upstream PP stage."""
        if "freqs_cos" not in intermediate_tensors.tensors:
            return
        cos = intermediate_tensors["freqs_cos"]
        sin = intermediate_tensors["freqs_sin"]
        self.cached_freqs_gen = (cos, sin)
        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(self.num_hidden_layers):
            k_key = f"cached_k_{i}"
            v_key = f"cached_v_{i}"
            if k_key not in intermediate_tensors.tensors:
                break
            cached_kv.append((intermediate_tensors[k_key], intermediate_tensors[v_key]))
        if len(cached_kv) != self.num_hidden_layers:
            raise RuntimeError(
                "Cosmos3 PP intermediate tensors are missing UND cache entries "
                f"(expected {self.num_hidden_layers}, got {len(cached_kv)})."
            )
        self.cached_kv = cached_kv

    def _build_pp_intermediate_tensors(self, hidden_gen: torch.Tensor) -> IntermediateTensors:
        """Pack GEN hidden states and UND cache for the next PP stage."""
        tensors: dict[str, torch.Tensor] = {"hidden_gen": hidden_gen}

        # send cache to next stage when first denoising step; callers only
        # invoke this on non-last PP stages.
        include_cache = self._is_first_denoise_step
        if self.cached_kv is not None and include_cache:
            cos, sin = self.cached_freqs_gen
            tensors["freqs_cos"] = cos
            tensors["freqs_sin"] = sin
            for i, (k, v) in enumerate(self.cached_kv):
                tensors[f"cached_k_{i}"] = k
                tensors[f"cached_v_{i}"] = v

        self._is_first_denoise_step = False
        return IntermediateTensors(tensors)

    # -- Forward -------------------------------------------------------------

    def _embed_timestep(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Compute the shared diffusion timestep in FP32 before the model-dtype cast."""
        with torch.autocast(timestep.device.type, enabled=False):
            embedding = self.time_embedder((timestep * self.timestep_scale).float())
        return embedding.to(dtype)

    def _run_gen_layers(
        self,
        hidden_gen: torch.Tensor,
        *,
        freqs_gen: tuple[torch.Tensor, torch.Tensor] | None = None,
        gather_output: bool = True,
        control_token_sizes: tuple[int, ...] | None = None,
        control_weights: tuple[float, ...] | None = None,
        multiview_layout: Any | None = None,
        final_multiview_layout: Any | None = None,
        attention_layout: int | None = None,
        attention_context: _GenRequest | None = None,
    ) -> torch.Tensor:
        """Run the shared GEN stack, including sequence parallelism and cache-dit wrappers.

        ``freqs_gen`` marks ``hidden_gen`` as already in the execution layout
        (see ``_shard_gen_prep``). Without it, the full-layout input is sharded
        here, so callers can pass a temporary that no frame retains during the
        stack. ``gather_output`` applies the SP gather on exit.
        """
        # UND K/V stay replicated; Cosmos3CrossAttention supplies them as
        # joint_key/value for Ulysses head-slicing in the attention backend.
        cached_kv = self.cached_kv if attention_context is None else attention_context.cached_kv
        if cached_kv is None:
            raise RuntimeError("Cosmos3 GEN cache was not initialized before running GEN layers.")
        # A local view: the stored cache (CFG branches, session state, PP
        # transport) stays batch 1.
        und_kv = _broadcast_und_kv(cached_kv, hidden_gen.shape[0])
        if freqs_gen is None:
            hidden_gen, freqs_gen = self._shard_gen_inputs(hidden_gen)
        freqs_cos, freqs_sin = freqs_gen
        layer_kwargs = {
            "control_token_sizes": control_token_sizes,
            "control_weights": control_weights,
            "multiview_layout": multiview_layout,
        }
        if attention_layout is not None:
            layer_kwargs["attention_layout"] = attention_layout
        if len(self.gen_layers) == len(cached_kv):
            # Under PP, gen_layers carries make_layers' PPMissingLayer padding so
            # indices stay global and each rank runs only [start_layer, end_layer).
            # Without PP, zip the full lists (they may even be replaced at runtime,
            # e.g. by tests or cache wrappers).
            if not self.attention_execution.strategy_enabled and _pp_parallel_active():
                own_layers = self.gen_layers[self.start_layer : self.end_layer]
                own_kv = und_kv[self.start_layer : self.end_layer]
                first_index = self.start_layer
            else:
                own_layers = self.gen_layers
                own_kv = und_kv
                first_index = 0
            for index, (layer, (k_und, v_und)) in enumerate(zip(own_layers, own_kv, strict=True), start=first_index):
                if final_multiview_layout is not None and index == len(self.gen_layers) - 1:
                    layer_kwargs["multiview_layout"] = final_multiview_layout
                hidden_gen = layer(
                    hidden_gen,
                    k_und=k_und,
                    v_und=v_und,
                    freqs_cos=freqs_cos,
                    freqs_sin=freqs_sin,
                    **layer_kwargs,
                )
                # Cache-dit's block wrapper may return a tuple; unwrap it.
                if isinstance(hidden_gen, tuple):
                    hidden_gen = hidden_gen[0]
        else:
            # Cache-dit patches gen_layers to a grouped wrapper holding every
            # layer, so a PP rank would run foreign stages' layers.
            if (
                not self.attention_execution.strategy_enabled
                and _pp_parallel_active()
                and (self.start_layer, self.end_layer) != (0, len(und_kv))
            ):
                raise NotImplementedError(
                    "Cosmos3 Cache-Dit is not supported together with pipeline parallelism; disable one of them."
                )
            for layer in self.gen_layers:
                hidden_gen = layer(hidden_gen, cached_kv=und_kv, freqs_gen=(freqs_cos, freqs_sin), **layer_kwargs)
                if isinstance(hidden_gen, tuple):
                    hidden_gen = hidden_gen[0]
        return self.gen_sp_gather(hidden_gen) if gather_output else hidden_gen

    def _shard_gen_inputs(self, hidden_gen: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Shard a full-layout GEN sequence and its cached RoPE for SP execution."""
        if self.cached_freqs_gen is None:
            raise RuntimeError("Cosmos3 GEN cache was not initialized before running GEN layers.")
        hidden_gen, freqs_cos, freqs_sin = self.gen_sp_prepare(hidden_gen, *self.cached_freqs_gen)
        return hidden_gen, (freqs_cos, freqs_sin)

    def prepare_attention_strategy_inputs(self, args, kwargs):
        """Normalize request metadata before entering a complete denoising graph."""
        if "attention_context" in kwargs:
            raise ValueError("Cosmos3 attention_context is owned by request preparation")
        bound = self._strategy_forward_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        values.pop("self")
        if values.pop("attention_layout") is not None or values.pop("attention_context") is not None:
            raise ValueError("Attention layout and context are owned by the strategy runner")
        extra = values.pop("kwargs")
        if extra:
            raise TypeError(f"Unexpected Cosmos3 transformer kwargs: {sorted(extra)}")
        request_values = {key: value for key, value in values.items() if key != "intermediate_tensors"}
        context = self._prepare_gen_request(**request_values)
        return (), {**values, "attention_context": context}

    # -- Forward -------------------------------------------------------------

    def forward_with_attention_layout(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_start_frame_offset: int = 1,
        action_fps: float | None = None,
        sound_latents: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        control_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        transfer_share_vision_temporal_positions: bool = True,
        attention_layout: int | None = None,
        attention_context: _GenRequest | None = None,
        prepared_text: _PreparedText | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | IntermediateTensors:
        """Run the shared Cosmos3 GEN preprocess, stack, and postprocess path."""
        if (
            attention_layout is not None or attention_context is not None
        ) and not self.attention_execution.strategy_enabled:
            raise ValueError("Attention layout and context require a startup strategy")
        if kwargs:
            raise TypeError(f"Unexpected Cosmos3 transformer kwargs: {sorted(kwargs)}")

        is_pp_first, is_pp_last = (True, True) if self.attention_execution.strategy_enabled else _pp_stage_flags()
        if is_pp_first:
            prep = self._gen_preprocess(
                hidden_states,
                timestep,
                text_ids,
                text_mask,
                video_shape,
                fps=fps,
                action_latents=action_latents,
                action_domain_ids=action_domain_ids,
                action_noisy_mask=action_noisy_mask,
                action_timesteps=action_timesteps,
                action_start_frame_offset=action_start_frame_offset,
                action_fps=action_fps,
                sound_latents=sound_latents,
                noisy_frame_mask=noisy_frame_mask,
                control_latents=control_latents,
                control_weights=control_weights,
                transfer_share_vision_temporal_positions=transfer_share_vision_temporal_positions,
                attention_context=attention_context,
                prepared_text=prepared_text,
            )
            prep = self._shard_gen_prep(prep, attention_context=attention_context)
        else:
            if intermediate_tensors is None:
                raise RuntimeError("Cosmos3 GEN PP non-first stages require intermediate_tensors from the prior stage.")
            prep = self._prep_from_pp_intermediate_tensors(
                intermediate_tensors,
                video_shape,
                action_latents=action_latents,
                action_domain_ids=action_domain_ids,
                sound_latents=sound_latents,
                control_latents=control_latents,
                control_weights=control_weights,
            )
            prep = self._shard_gen_prep(prep, attention_context=attention_context)

        hidden_gen = self._run_gen_layers_from_prep(prep, attention_layout, attention_context)
        if not is_pp_last:
            # First / middle PP ranks stop before the final norm and head, and
            # forward the hidden states (plus the UND cache on the first
            # denoising step) to the next stage.
            return self._build_pp_intermediate_tensors(hidden_gen)
        return self._gen_postprocess(self.norm_moe_gen(hidden_gen), prep)

    def _shard_gen_prep(
        self,
        prep: _GenPrepared,
        *,
        defer_gather: bool = False,
        attention_context: _GenRequest | None = None,
    ) -> _GenPrepared:
        """Move prepared GEN inputs into the execution layout.

        Callers must rebind their ``prep`` to the result before running the
        stack: keeping the original would pin the full embedding even though
        the sharded ``hidden_gen`` owns separate storage.

        ``defer_gather`` keeps the stack output rank-local and moves the SP
        gather into ``_gen_postprocess``, so cache residuals stay sharded.
        """
        if prep.freqs_gen is not None or prep.defer_gen_gather:
            raise RuntimeError("Cosmos3 GEN inputs are already in the execution layout.")
        freqs = self.cached_freqs_gen if attention_context is None else attention_context.freqs_gen
        if freqs is None:
            raise RuntimeError("Cosmos3 GEN cache was not initialized before running GEN layers.")
        if prep.use_multi_control_attention or self.attention_execution.single_device_strategy:
            # Multi-control and single-device strategy execution need no SP hooks.
            return prep._replace(freqs_gen=freqs)
        hidden_gen, freqs_cos, freqs_sin = self.gen_sp_prepare(prep.hidden_gen, *freqs)
        return prep._replace(
            hidden_gen=hidden_gen,
            freqs_gen=(freqs_cos, freqs_sin),
            defer_gen_gather=defer_gather,
        )

    def _prep_from_pp_intermediate_tensors(
        self,
        intermediate_tensors: IntermediateTensors,
        video_shape: tuple[int, int, int],
        *,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        sound_latents: torch.Tensor | None = None,
        control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        control_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    ) -> _GenPrepared:
        """Rebuild ``_GenPrepared`` on non-first PP stages.

        The packed hidden states and the UND K/V cache arrive through
        ``intermediate_tensors``; the size metadata is recomputed from the raw
        latents exactly like ``_gen_preprocess`` (pack_action/pack_sound are
        pure reshapes, so the counts match without touching module weights).
        """
        self._maybe_load_und_cache_from_intermediate_tensors(intermediate_tensors)
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        if control_latents is None:
            control_latent_list: list[torch.Tensor] = []
        elif isinstance(control_latents, torch.Tensor):
            control_latent_list = [control_latents]
        else:
            control_latent_list = list(control_latents)
        has_control = len(control_latent_list) > 0
        use_multi_control_attention = len(control_latent_list) > 1
        if use_multi_control_attention:
            control_token_sizes = tuple(t * hp * wp for _ in control_latent_list)
            if control_weights is None:
                multi_control_weights = tuple(1.0 / len(control_latent_list) for _ in control_latent_list)
            else:
                raw_weights = (
                    control_weights.detach().cpu().flatten().tolist()
                    if isinstance(control_weights, torch.Tensor)
                    else list(control_weights)
                )
                weight_sum = sum(float(weight) for weight in raw_weights)
                multi_control_weights = tuple(float(weight) / weight_sum for weight in raw_weights)
        else:
            control_token_sizes = ()
            multi_control_weights = None
        return _GenPrepared(
            hidden_gen=intermediate_tensors["hidden_gen"],
            time_embed=None,
            t=t,
            h=h,
            w=w,
            s_video=t * hp * wp,
            s_control=t * hp * wp * len(control_latent_list),
            s_action=action_latents.shape[1] if action_latents is not None else 0,
            s_sound=sound_latents.shape[2] if sound_latents is not None else 0,
            has_control=has_control,
            has_action=action_latents is not None,
            has_sound=sound_latents is not None,
            action_domain_ids=action_domain_ids,
            ulysses_size=_get_ulysses_state()[0],
            use_multi_control_attention=use_multi_control_attention,
            multi_control_token_sizes=control_token_sizes if use_multi_control_attention else None,
            multi_control_weights=multi_control_weights,
            freqs_gen=None,
        )

    @wraps(forward_with_attention_layout)
    def forward(self, *args, **kwargs):
        runner = getattr(self, "_attention_strategy_runner", None)
        if runner is not None:
            return runner(*args, **kwargs)
        return self.forward_with_attention_layout(*args, **kwargs)

    def _prepare_gen_request(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_start_frame_offset: int = 1,
        action_fps: float | None = None,
        sound_latents: torch.Tensor | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        control_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        transfer_share_vision_temporal_positions: bool = True,
        prepared_text: _PreparedText | None = None,
    ) -> _GenRequest:
        """Prepare validation, positional metadata and cached conditioning before GEN."""
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        if prepared_text is not None:
            max_real_len = prepared_text.length
        elif self.cached_kv is None or text_mask.shape[0] != 1 or not self.attention_execution.host_prepared:
            text_lengths = text_mask.sum(dim=1)
            min_real_len = int(text_lengths.min().item())
            max_real_len = int(text_lengths.max().item())
            if min_real_len != max_real_len:
                raise ValueError(
                    f"Cosmos3 requires identical real text lengths within a batch "
                    f"(got min={min_real_len}, max={max_real_len})."
                )
        else:
            # A single-row batch always has uniform lengths. Reuse its cached
            # length without synchronizing the device on each denoising step.
            max_real_len = self.cached_kv[0][0].shape[1]
        has_action = action_latents is not None
        has_sound = sound_latents is not None
        if control_latents is None:
            control_latent_list: list[torch.Tensor] = []
        elif isinstance(control_latents, torch.Tensor):
            control_latent_list = [control_latents]
        else:
            control_latent_list = list(control_latents)
        has_control = len(control_latent_list) > 0
        if control_weights is None:
            normalized_control_weights = (
                [1.0 / len(control_latent_list)] * len(control_latent_list) if has_control else []
            )
        else:
            if isinstance(control_weights, torch.Tensor):
                raw_control_weights = control_weights.detach().cpu().flatten().tolist()
            else:
                raw_control_weights = list(control_weights)
            if len(raw_control_weights) != len(control_latent_list):
                raise ValueError(
                    "Cosmos3 transfer control_weights length must match control_latents: "
                    f"weights={len(raw_control_weights)}, controls={len(control_latent_list)}."
                )
            normalized_control_weights = [float(weight) for weight in raw_control_weights]
            if any(not math.isfinite(weight) or weight < 0.0 for weight in normalized_control_weights):
                raise ValueError(
                    "Cosmos3 transfer control_weights must be finite and non-negative, "
                    f"got {normalized_control_weights}."
                )
            control_weight_sum = sum(normalized_control_weights)
            if control_weight_sum <= 0.0:
                raise ValueError("Cosmos3 transfer control_weights must have a positive sum.")
            normalized_control_weights = [weight / control_weight_sum for weight in normalized_control_weights]
        use_multi_control_attention = len(control_latent_list) > 1
        if has_control and (has_action or has_sound):
            raise ValueError("Cosmos3 transfer control latents cannot be combined with action or sound latents.")
        if has_action and not self.action_gen:
            raise ValueError(
                "Cosmos3 action generation was requested, but this transformer "
                "was initialized without action modules. Check that the "
                "transformer config enables action_gen."
            )
        if has_sound and not self.sound_gen:
            raise ValueError(
                "Cosmos3 sound generation was requested, but this transformer "
                "was initialized without sound modules. Check that the "
                "transformer config enables sound_gen or defines sound_dim."
            )

        # Query Ulysses state at runtime
        ulysses_size, _, _ = _get_ulysses_state()
        if use_multi_control_attention and ulysses_size > 1:
            logger.warning_once(
                "Cosmos3 multi-control attention requires full [control_i | target] "
                "sequences, so the GEN pathway runs replicated on every Ulysses rank. "
                "Sequence parallelism will not reduce per-rank memory or latency for "
                "multi-control transfer requests."
            )

        # Pack action/sound tokens (no learned weights) up front so the UND
        # cache sizing knows their token lengths.  The modality projections are
        # deferred into the generator offload context below, so model-level
        # offload does not stage GEN weights before swapping to the reasoner.
        action_tokens = None
        sound_tokens = None
        s_action = 0
        s_sound = 0
        if action_latents is not None:
            if action_latents.shape[0] != hidden_states.shape[0]:
                raise ValueError(
                    "Cosmos3 action and video batch sizes must match: "
                    f"video={hidden_states.shape[0]}, action={action_latents.shape[0]}."
                )
            if action_domain_ids is None:
                action_domain_ids = torch.zeros(action_latents.shape[0], dtype=torch.long, device=action_latents.device)
            self.action_proj_in.validate_domain_ids(action_domain_ids, action_latents.shape[0])
            action_tokens = self.pack_action(action_latents)
            s_action = action_tokens.shape[1]
        if sound_latents is not None:
            if sound_latents.shape[0] != hidden_states.shape[0]:
                raise ValueError(
                    "Cosmos3 sound and video batch sizes must match: "
                    f"video={hidden_states.shape[0]}, sound={sound_latents.shape[0]}."
                )
            sound_tokens = self.pack_sound(sound_latents)
            s_sound = sound_tokens.shape[1]

        # Run UND pathway once and cache K/V (replicated across all ranks).
        # freqs_gen (M-RoPE cos/sin) is derived purely from shape/fps and is
        # cached alongside UND K/V by both the bespoke and session-state paths.
        need_kv = self.cached_kv is None
        if need_kv or self.cached_freqs_gen is None:
            if prepared_text is not None:
                freqs_und, freqs_gen = prepared_text.freqs_und, prepared_text.freqs_gen
            else:
                freqs_und, freqs_gen = self._compute_rope_freqs(
                    text_mask,
                    t,
                    hp,
                    wp,
                    fps,
                    hidden_states.device,
                    hidden_states.dtype,
                    t_action=s_action,
                    action_start_frame_offset=action_start_frame_offset,
                    action_fps=action_fps,
                    t_sound=s_sound,
                    num_vision_items=len(control_latent_list) + 1,
                    share_vision_temporal_positions=transfer_share_vision_temporal_positions,
                )
            self.cached_freqs_gen = freqs_gen

            if need_kv:
                self.cached_kv, encoded_text_len = self.encode_und_kv(
                    text_ids,
                    text_mask,
                    dtype=hidden_states.dtype,
                    freqs_und=freqs_und,
                    prepared_length=prepared_text.length if prepared_text is not None else None,
                )
                if encoded_text_len != max_real_len:
                    raise RuntimeError(
                        "Cosmos3 UND encoder returned an inconsistent real text length: "
                        f"{encoded_text_len} != {max_real_len}."
                    )

        return _GenRequest(
            tuple(self.cached_kv),
            self.cached_freqs_gen,
            tuple(normalized_control_weights),
            action_tokens,
            sound_tokens,
            ulysses_size,
        )

    def _gen_preprocess(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_start_frame_offset: int = 1,
        action_fps: float | None = None,
        sound_latents: torch.Tensor | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        control_latents: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        control_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        transfer_share_vision_temporal_positions: bool = True,
        attention_context: _GenRequest | None = None,
        prepared_text: _PreparedText | None = None,
    ) -> _GenPrepared:
        """
        Prepare the packed GEN sequence before its cacheable execution region.

        Args:
            hidden_states: [B, C, t, h, w] noisy latents
            timestep: [B] diffusion timestep
            text_ids: [B, S_text] tokenized text
            text_mask: [B, S_text] attention mask (1=real, 0=pad)
            video_shape: (t, h, w) in latent space
            fps: video frame rate for temporal mRoPE modulation
            action_latents: Optional [B, T_action, D_action] noisy action latents.
            action_domain_ids: Optional [B] embodiment domain IDs for action projections.
            action_noisy_mask: Optional [B, T_action, 1] mask where 1=noisy
                action token and 0=clean conditioned token.
            sound_latents: Optional [B, C_sound, T_sound] noisy sound latents.
            noisy_frame_mask: Optional [B, 1, t, 1, 1] mask where 1=noisy (add
                timestep embedding, predict velocity) and 0=conditioned (clean
                context, skip timestep embedding). None means all target vision
                frames are noisy, as in T2I/T2V.
            control_latents: Optional transfer-control latents. Controls are
                clean vision context and are packed before the noisy target.
            control_weights: Optional non-negative relative weights for
                transfer controls. Values are normalized to sum to one.

        Returns:
            Packed GEN inputs and metadata consumed by the shared execution and
            postprocessing helpers.
        """
        if attention_context is None:
            attention_context = self._prepare_gen_request(
                hidden_states=hidden_states,
                timestep=timestep,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=fps,
                action_latents=action_latents,
                action_domain_ids=action_domain_ids,
                action_noisy_mask=action_noisy_mask,
                action_start_frame_offset=action_start_frame_offset,
                action_fps=action_fps,
                sound_latents=sound_latents,
                noisy_frame_mask=noisy_frame_mask,
                control_latents=control_latents,
                control_weights=control_weights,
                transfer_share_vision_temporal_positions=transfer_share_vision_temporal_positions,
                prepared_text=prepared_text,
            )
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        has_action = action_latents is not None
        has_sound = sound_latents is not None
        if control_latents is None:
            control_latent_list = []
        elif isinstance(control_latents, torch.Tensor):
            control_latent_list = [control_latents]
        else:
            control_latent_list = list(control_latents)
        has_control = bool(control_latent_list)
        use_multi_control_attention = len(control_latent_list) > 1
        normalized_control_weights = attention_context.control_weights
        action_tokens = attention_context.action_tokens
        sound_tokens = attention_context.sound_tokens
        s_action = action_tokens.shape[1] if has_action else 0
        s_sound = sound_tokens.shape[1] if has_sound else 0
        if has_action and action_domain_ids is None:
            action_domain_ids = torch.zeros(action_latents.shape[0], dtype=torch.long, device=action_latents.device)
        with self._offload_context("generator"):
            # Patchify latents and project to hidden space after UND cache
            # construction, so model-level offload does not stage GEN weights
            # before immediately swapping to the reasoner.
            hidden_video = self.proj_in(self.patchify(hidden_states, t, h, w))
            s_video = hidden_video.shape[1]
            s_control = 0
            hidden_controls: list[torch.Tensor] = []
            for idx, control in enumerate(control_latent_list):
                if control.shape != hidden_states.shape:
                    raise ValueError(
                        "Cosmos3 transfer control latent shape must match target latent shape: "
                        f"control[{idx}]={tuple(control.shape)}, target={tuple(hidden_states.shape)}."
                    )
                hidden_control = self.proj_in(
                    self.patchify(control.to(device=hidden_states.device, dtype=hidden_states.dtype), t, h, w)
                )
                hidden_controls.append(hidden_control)
                s_control += hidden_control.shape[1]
            control_token_sizes = tuple(control.shape[1] for control in hidden_controls)
            multi_control_weights = tuple(normalized_control_weights) if use_multi_control_attention else None
            multi_control_token_sizes = control_token_sizes if use_multi_control_attention else None
            hidden_action = None
            hidden_sound = None
            if action_tokens is not None:
                assert action_domain_ids is not None
                hidden_action = self.action_proj_in(action_tokens, action_domain_ids, domain_ids_validated=True)
                hidden_action = hidden_action + self.action_modality_embed.to(hidden_action.dtype)
            if sound_tokens is not None:
                hidden_sound = self.audio_proj_in(sound_tokens)
                hidden_sound = hidden_sound + self.audio_modality_embed.to(hidden_sound.dtype)

            # Timestep embedding (fp32 for precision).
            # For I2V: only add to noisy tokens, not conditioned ones.
            # Conditioned frames are clean context and should not receive
            # the diffusion timestep signal.
            time_embed = self._embed_timestep(timestep, hidden_states.dtype)

            if noisy_frame_mask is not None:
                # Build per-token mask from per-frame mask.
                # noisy_frame_mask: [B, 1, t, 1, 1] → token mask: [B, t*hp*wp, 1]
                token_noisy_mask = (
                    noisy_frame_mask[:, 0, :, 0, 0]  # [B, t]
                    .unsqueeze(-1)  # [B, t, 1]
                    .expand(-1, -1, hp * wp)  # [B, t, hp*wp]
                    .reshape(hidden_video.shape[0], -1, 1)  # [B, t*hp*wp, 1]
                )
                hidden_video = hidden_video + time_embed.unsqueeze(1) * token_noisy_mask
            else:
                hidden_video = hidden_video + time_embed.unsqueeze(1)

            if hidden_action is not None:
                action_time_embed = time_embed.unsqueeze(1)
                if action_timesteps is not None:
                    if action_timesteps.shape != hidden_action.shape[:2]:
                        raise ValueError("action_timesteps must have shape [B, T_action]")
                    with torch.autocast(current_omni_platform.device_type, enabled=False):
                        action_time_embed = (
                            self.time_embedder((action_timesteps.reshape(-1) * self.timestep_scale).float())
                            .reshape(*hidden_action.shape[:2], -1)
                            .to(hidden_action.dtype)
                        )
                if action_noisy_mask is None:
                    hidden_action = hidden_action + action_time_embed
                else:
                    if action_noisy_mask.shape != (hidden_action.shape[0], hidden_action.shape[1], 1):
                        raise ValueError(
                            "Cosmos3 action_noisy_mask must have shape [B, T_action, 1], "
                            f"got {tuple(action_noisy_mask.shape)}."
                        )
                    action_noisy_mask = action_noisy_mask.to(dtype=hidden_action.dtype, device=hidden_action.device)
                    hidden_action = hidden_action + action_time_embed * action_noisy_mask

            if hidden_sound is not None:
                hidden_sound = hidden_sound + time_embed.unsqueeze(1)
            hidden_parts = [*hidden_controls, hidden_video]
            if hidden_action is not None:
                hidden_parts.append(hidden_action)
            if hidden_sound is not None:
                hidden_parts.append(hidden_sound)
            hidden_gen = torch.cat(hidden_parts, dim=1)
            # Concatenation owns its storage. Release the original embeddings
            # before the GEN layers to avoid retaining a second full sequence.
            del hidden_parts, hidden_controls, hidden_video, hidden_action, hidden_sound
            if has_control:
                del hidden_control  # The loop variable also retains the last control.

            return _GenPrepared(
                hidden_gen=hidden_gen,
                time_embed=time_embed,
                t=t,
                h=h,
                w=w,
                s_video=s_video,
                s_control=s_control,
                s_action=s_action,
                s_sound=s_sound,
                has_control=has_control,
                has_action=has_action,
                has_sound=has_sound,
                action_domain_ids=action_domain_ids,
                ulysses_size=attention_context.ulysses_size,
                use_multi_control_attention=use_multi_control_attention,
                multi_control_token_sizes=multi_control_token_sizes,
                multi_control_weights=multi_control_weights,
            )

    def _run_gen_layers_from_prep(
        self, prep: _GenPrepared, attention_layout: int | None = None, attention_context: _GenRequest | None = None
    ) -> torch.Tensor:
        """Run the GEN layers for a prepared state, without the final norm.

        PP first/middle ranks return at this point so the un-normalized hidden
        states can be forwarded to the next stage.
        """
        if prep.freqs_gen is None:
            raise RuntimeError("Cosmos3 GEN inputs must go through _shard_gen_prep before the stack.")
        return self._run_gen_layers(
            prep.hidden_gen,
            freqs_gen=prep.freqs_gen,
            gather_output=not prep.use_multi_control_attention
            and not prep.defer_gen_gather
            and (not self.attention_execution.single_device_strategy),
            control_token_sizes=prep.multi_control_token_sizes,
            control_weights=prep.multi_control_weights,
            attention_layout=attention_layout,
            attention_context=attention_context,
        )

    def _run_gen_stack(
        self, prep: _GenPrepared, attention_layout: int | None = None, attention_context: _GenRequest | None = None
    ) -> torch.Tensor:
        """Execute the cacheable GEN stack, including final norm."""
        runner = getattr(self, "_attention_strategy_runner", None)
        if runner is not None and attention_layout is None:
            return runner.run_cached_stack(self._run_gen_stack, prep, attention_context=attention_context)
        return self.norm_moe_gen(self._run_gen_layers_from_prep(prep, attention_layout, attention_context))

    def _gen_postprocess(
        self,
        hidden_gen: torch.Tensor,
        prep: _GenPrepared,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Project an already-normalized packed GEN state to model outputs."""
        if prep.defer_gen_gather:
            hidden_gen = self.gen_sp_gather(hidden_gen)
        if not prep.has_action and not prep.has_sound and not prep.has_control:
            return self.unpatchify(self.proj_out(hidden_gen), prep.t, prep.h, prep.w)

        split_sizes = []
        if prep.has_control:
            split_sizes.append(prep.s_control)
        split_sizes.append(prep.s_video)
        if prep.has_action:
            split_sizes.append(prep.s_action)
        if prep.has_sound:
            split_sizes.append(prep.s_sound)
        split_hidden = hidden_gen.split(split_sizes, dim=1)
        split_idx = 0
        if prep.has_control:
            split_idx += 1
        hidden_video = split_hidden[split_idx]
        split_idx += 1
        video_pred = self.unpatchify(self.proj_out(hidden_video), prep.t, prep.h, prep.w)
        if prep.has_control:
            return video_pred

        outputs: list[torch.Tensor] = [video_pred]
        if prep.has_action:
            hidden_action = split_hidden[split_idx]
            split_idx += 1
            assert prep.action_domain_ids is not None
            if self.attention_execution.strategy_enabled:
                outputs.append(
                    self.unpack_action(
                        self.action_proj_out(hidden_action, prep.action_domain_ids, domain_ids_validated=True)
                    )
                )
            else:
                outputs.append(self.unpack_action(self.action_proj_out(hidden_action, prep.action_domain_ids)))
        if prep.has_sound:
            hidden_sound = split_hidden[split_idx]
            outputs.append(self.unpack_sound(self.audio_proj_out(hidden_sound)))
        return tuple(outputs)

    def post_load_weights(self) -> None:
        """Post-load processing: ensure correct dtypes."""
        self.time_embedder.to(torch.float32)

    def set_mixed_precision_step(self, step_index: int, num_steps: int) -> None:
        if self.mixed_precision_runtime is not None:
            self.mixed_precision_runtime.set_step(step_index, num_steps)

    def reset_mixed_precision(self) -> None:
        if self.mixed_precision_runtime is not None:
            self.mixed_precision_runtime.reset()
