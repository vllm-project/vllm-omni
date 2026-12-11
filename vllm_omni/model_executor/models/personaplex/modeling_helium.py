# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""vLLM-native PersonaPlex Helium temporal transformer.

The module maps the Moshi temporal LM backbone onto vLLM's Llama-style decoder
components. It intentionally does not include Moshi's text/audio input
embeddings or depformer; PersonaPlex feeds temporal `inputs_embeds` directly.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    make_layers,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

from vllm_omni.model_executor.models.personaplex.configuration_helium import (
    HeliumConfig,
)

__all__ = ["HeliumModel"]


class HeliumRMSNorm(RMSNorm):
    """Moshi-compatible RMSNorm.

    Moshi stores the parameter as `alpha` with shape `[1, 1, hidden]` and
    computes variance and the alpha multiply in fp32 before casting back to the
    input dtype. vLLM's parameter is named `weight`; the loader squeezes alpha.
    """

    def _forward_f32(self, x: torch.Tensor) -> torch.Tensor:
        output_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_f32 = x_f32 * torch.rsqrt(variance + self.variance_epsilon)
        if self.has_weight:
            x_f32 = x_f32 * self.weight.float()
        return x_f32.to(output_dtype)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self._forward_f32(x)
        residual = residual + x
        return self._forward_f32(residual), residual


class HeliumMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported.")
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


def moshi_attention_window(context: int) -> int:
    """How many keys, counting its own, a Moshi streaming query attends to.

    Moshi's ``RingKVCache`` holds ``context`` cells but labels the oldest as the
    next write position, so once it wraps a query attends to the last
    ``context - 1`` keys (``personaplex_temporal._ringkv_positions`` keeps the
    same convention). vLLM's sliding window counts the query too, so this is
    the window that matches Moshi at every position.
    """
    return context - 1


def check_rope_covers_context(max_model_len: int, max_position_embeddings: int) -> None:
    """Refuse a context that would read RoPE past Helium's table.

    vllm-omni lets an explicit max_model_len exceed the config's
    max_position_embeddings (it sets VLLM_ALLOW_LONG_MAX_MODEL_LEN), and vLLM
    then only warns. Helium's rotary table has one row per position, so a
    sequence that grows past it would index out of range mid-call.
    """
    if max_model_len > max_position_embeddings:
        raise ValueError(
            f"max_model_len {max_model_len} exceeds Helium's RoPE table of {max_position_embeddings} "
            "positions; raise max_position_embeddings with it (PersonaPlex Stage 0: "
            "hf_overrides.temporal_config.max_position_embeddings)."
        )


def check_window_bounds_kv_cache(
    max_model_len: int, context: int, kv_cache_layer_config: KVCacheLayerConfig | None
) -> None:
    """Refuse a context past Helium's window unless the layer's KV cache is windowed.

    A call longer than the window relies on the attention layer resolving to
    a ``SlidingWindowManager`` whose params carry the window: only then does
    the KV manager free the pages behind the window. (Upstream #61452 moved
    window reach out of the spec — a windowed layer's spec is a plain
    ``AttentionSpec`` now — so the manager policy is what to check.) With any
    other policy a long call keeps every page until the pool runs out, so
    fail at startup instead.
    """
    if max_model_len <= context:
        return
    window = moshi_attention_window(context)
    params = getattr(getattr(kv_cache_layer_config, "manager_config", None), "params", None)
    if isinstance(params, SlidingWindowManager.Params) and params.sliding_window == window:
        return
    resolved = type(kv_cache_layer_config).__name__
    if kv_cache_layer_config is not None:
        resolved = kv_cache_layer_config.manager_config.manager_cls.__name__
        if isinstance(params, SlidingWindowManager.Params):
            resolved += f"(sliding_window={params.sliding_window})"
    raise ValueError(
        f"max_model_len {max_model_len} runs past Helium's {context}-frame window, which needs a "
        f"SlidingWindowManager of {window} keys so the KV behind the window is freed, but the attention "
        f"backend resolved {resolved}. Use a backend with sliding-window support, or keep "
        f"max_model_len within {context}."
    )


def check_window_bounds_kv_caches(
    max_model_len: int,
    context: int,
    kv_cache_layer_configs: Iterable[KVCacheLayerConfig | None],
    *,
    num_layers: int,
) -> None:
    """Check the resolved KV config of every attention layer on this rank.

    ``kv_cache_layer_configs`` is only consumed when the context exceeds the
    window. A rank that holds layers but yields no config was not checked at
    all, so it is refused too; a rank with no layers (an empty
    pipeline-parallel slice) holds no Helium KV and has nothing to check.
    """
    if max_model_len <= context:
        return
    checked = 0
    for kv_cache_layer_config in kv_cache_layer_configs:
        check_window_bounds_kv_cache(max_model_len, context, kv_cache_layer_config)
        checked += 1
    if checked == 0 and num_layers > 0:
        raise ValueError(
            f"max_model_len {max_model_len} runs past Helium's {context}-frame window, but none of this "
            f"rank's {num_layers} layers exposed an attention layer whose KV cache spec could be checked."
        )


def _get_helium_rope(config: HeliumConfig):
    rope_kwargs = {
        "head_size": config.head_dim,
        "max_position": config.max_position_embeddings,
        "is_neox_style": False,
        "rope_parameters": {"base": config.rope_theta},
    }
    try:
        return get_rope(**rope_kwargs)
    except TypeError:
        # vLLM 0.23 uses `rope_parameters`; this fallback is for older local
        # source trees whose get_rope still takes rotary_dim/base/rope_scaling.
        return get_rope(
            head_size=config.head_dim,
            rotary_dim=config.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            is_neox_style=False,
        )


class HeliumAttention(nn.Module):
    def __init__(
        self,
        config: HeliumConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = _get_helium_rope(config)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=moshi_attention_window(config.sliding_window),
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class HeliumDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: HeliumConfig | None = None,
    ) -> None:
        super().__init__()
        config = config or vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.hidden_size = config.hidden_size

        self.self_attn = HeliumAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            attn_type=AttentionType.DECODER,
        )
        self.mlp = HeliumMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = HeliumRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = HeliumRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def _flatten_inputs(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    if hidden_states.dim() != 3:
        return hidden_states, positions.reshape(-1), None

    batch, seq_len, hidden = hidden_states.shape
    flat_hidden = hidden_states.reshape(batch * seq_len, hidden)
    if positions.dim() == 1:
        if positions.numel() == seq_len:
            flat_positions = positions.unsqueeze(0).expand(batch, seq_len).reshape(-1)
        elif positions.numel() == batch * seq_len:
            flat_positions = positions.reshape(-1)
        else:
            raise ValueError(
                "1D positions must have length S or B*S when inputs_embeds is "
                f"3D, got {positions.numel()} for B={batch}, S={seq_len}."
            )
    else:
        flat_positions = positions.reshape(-1)
    return flat_hidden, flat_positions, (batch, seq_len)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class HeliumModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = HeliumDecoderLayer,
        config: HeliumConfig | None = None,
    ) -> None:
        super().__init__()
        # ``config`` lets a composite model (e.g. the PersonaPlex talker) build the
        # Helium backbone from its temporal sub-config while the engine's top-level
        # hf_config is the composite PersonaPlexConfig. Defaults to the engine's.
        config = config or vllm_config.model_config.hf_config
        check_rope_covers_context(vllm_config.model_config.max_model_len, config.max_position_embeddings)
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = config.vocab_size

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: layer_type(vllm_config=vllm_config, prefix=prefix, config=config),
            prefix=f"{prefix}.layers",
        )
        check_window_bounds_kv_caches(
            vllm_config.model_config.max_model_len,
            config.sliding_window,
            (
                kv_config
                for module in self.modules()
                if isinstance(module, Attention)
                for kv_config in (module.get_kv_cache_config(vllm_config),)
            ),
            num_layers=self.end_layer - self.start_layer,
        )
        if get_pp_group().is_last_rank:
            self.norm = HeliumRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"],
            config.hidden_size,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise ValueError(
            "Helium temporal forward requires inputs_embeds; Moshi token "
            "embeddings are intentionally not part of this vLLM module."
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        unflatten_shape: tuple[int, int] | None = None
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                raise ValueError("HeliumModel.forward requires inputs_embeds.")
            hidden_states, positions, unflatten_shape = _flatten_inputs(
                inputs_embeds,
                positions,
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            positions = positions.reshape(-1)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

        hidden_states, _ = self.norm(hidden_states, residual)
        if unflatten_shape is not None:
            batch, seq_len = unflatten_shape
            hidden_states = hidden_states.reshape(batch, seq_len, -1)
        return hidden_states
