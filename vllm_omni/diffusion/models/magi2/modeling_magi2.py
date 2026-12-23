# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native MAGI-2 Preview diffusion transformer.

The architecture and mHC/MoE equations are adapted from SandAI's Apache-2.0
MAGI-2 Preview implementation.  This modified vLLM-Omni version removes the
external ``inference`` package, MagiCompiler, and SandAI process manager while
preserving the released checkpoint module names and tensor layouts.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from enum import IntEnum
from functools import partial
from typing import Any

import torch
import torch.nn as nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.utils.torch_utils import add_stored_gemm_outputs

from .attention import Magi2PackedAttentionKernel, VarlenHandler
from .common_layers import (
    ElementWiseFourierEmbed,
    MHCTensorTuple,
    ModalityDispatcher,
    make_grouped_linear,
    swiglu7,
)
from .configuration_magi2 import Magi2PreviewConfig
from .layers import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
    MHCHandler,
    MultiModalityRMSNorm,
    apply_rotary_emb,
    try_fused_qkv,
)
from .mhmoe_quant import (
    STATE_KEYS,
    is_dropped_bf16_moe_weight,
    load_conversion_meta,
    load_layer_quant_state,
    quant_buffer_name,
)
from .parallel import (
    Magi2SequenceDispatcher,
    get_magi2_ep_split_indices,
    get_magi2_ulysses_group,
)


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


class Magi2Attention(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        num_modality: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_modality = num_modality
        self.head_dim = config.head_dim
        global_q_size = config.num_heads_q * self.head_dim
        global_kv_size = config.num_heads_kv * self.head_dim

        self.pre_norm = MultiModalityRMSNorm(
            config.hidden_size,
            num_modality=num_modality,
        )
        self.linear_g = make_grouped_linear(
            config.hidden_size,
            config.num_heads_q,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
        )
        self.linear_qkv = make_grouped_linear(
            config.hidden_size,
            global_q_size + 2 * global_kv_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            qkv_splits=(global_q_size, global_kv_size, global_kv_size),
        )
        self.linear_proj = make_grouped_linear(
            global_q_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
        )
        self.tp_group = self.linear_qkv.tp_group
        self.num_heads_q = config.num_heads_q // self.tp_group.world_size
        self.num_heads_kv = config.num_heads_kv // self.tp_group.world_size
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim
        self.sinks = nn.Parameter(torch.empty(config.attention_sink_tokens, self.num_heads_q, dtype=torch.float32))
        if self.tp_group.world_size > 1:
            self.sinks.checkpoint_weight_transform = self._shard_sinks
        self.q_norm = MultiModalityRMSNorm(
            self.head_dim,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        self.k_norm = MultiModalityRMSNorm(
            self.head_dim,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        # MAGI-2's packed CFG sequences, learned sink logits, softcap, and
        # uneven Ulysses splits require a model kernel. Route it through the
        # framework Attention layer so compile/dispatch ownership remains
        # shared while the model kernel owns its specialized communication.
        self.packed_attention = Attention(
            num_heads=self.num_heads_q,
            num_kv_heads=self.num_heads_kv,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=self.head_dim**-0.5,
            qkv_layout="THD",
            skip_sequence_parallel=True,
            disable_kv_quant=True,
            custom_attention=Magi2PackedAttentionKernel(config.attention_softcap),
        )

    def _shard_sinks(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if tuple(checkpoint_tensor.shape) == tuple(self.sinks.shape):
            return checkpoint_tensor
        expected = (self.config.attention_sink_tokens, self.config.num_heads_q)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(f"attention sinks have shape {tuple(checkpoint_tensor.shape)}, expected {expected}")
        start = self.tp_group.rank * self.num_heads_q
        return checkpoint_tensor[:, start : start + self.num_heads_q]

    def project(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.pre_norm(hidden_states, modality_dispatcher)
        gates = self.linear_g(normalized, modality_dispatcher)
        qkv = self.linear_qkv(normalized, modality_dispatcher)
        gates = gates.view(-1, self.num_heads_q, 1)
        if (
            try_fused_qkv is not None
            and not torch.compiler.is_compiling()
            and self.tp_group.world_size == 1
            and self.num_heads_q == self.num_heads_kv == 24
            and self.head_dim == 128
        ):
            fused = try_fused_qkv(qkv, rope, modality_dispatcher, self.q_norm, self.k_norm, self.config.params_dtype)
            if fused is not None:
                return (*fused, gates)

        q, k, v = torch.split(qkv, (self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(-1, self.num_heads_q, self.head_dim)
        k = k.view(-1, self.num_heads_kv, self.head_dim)
        v = v.view(-1, self.num_heads_kv, self.head_dim)

        q = self.q_norm(q, modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher)
        q = modality_dispatcher.inverse_permute(q).unsqueeze(0)
        k = modality_dispatcher.inverse_permute(k).unsqueeze(0)
        v = modality_dispatcher.inverse_permute(v).unsqueeze(0)
        sin, cos = rope.tensor_split(2, dim=-1)
        # The released implementation normalizes Q/K in fp32, applies RoPE,
        # then converts Q/K/V to the checkpoint dtype at the attention
        # boundary.  This conversion is also required by FlashAttention.
        q = apply_rotary_emb(q, cos, sin).squeeze(0).to(self.config.params_dtype)
        k = apply_rotary_emb(k, cos, sin).squeeze(0).to(self.config.params_dtype)
        v = v.squeeze(0).to(self.config.params_dtype)
        return q, k, v, gates

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        varlen_handler: VarlenHandler,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        return self.packed_attention(
            q,
            k,
            v,
            AttentionMetadata(
                extra={
                    "magi2_varlen": varlen_handler,
                    "magi2_split_sizes": cp_split_sizes,
                    "magi2_sink": self.sinks,
                }
            ),
        )

    def output(
        self,
        attention: torch.Tensor,
        gates: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        # Only the token count varies between calls; pinning the head count
        # and head size lets a dynamic-shape compile index the attention output
        # with constants.
        torch._check(attention.shape[1:-1].numel() == self.num_heads_q)
        torch._check(attention.shape[-1] == self.head_dim)
        output = modality_dispatcher.permute(attention)
        output = output * torch.sigmoid(gates)
        output = output.reshape(-1, self.q_size).to(self.config.params_dtype)
        return self.linear_proj(output, modality_dispatcher)


class Magi2MLP(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        num_modality: int,
    ) -> None:
        super().__init__()
        intermediate_size = int(config.hidden_size * config.intermediate_factor * 2 / 3) // 128 * 128
        # Tiny unit-test configurations can be narrower than the release's
        # 128-channel rounding unit while retaining the same formula family.
        if intermediate_size == 0:
            intermediate_size = max(1, int(config.hidden_size * config.intermediate_factor * 2 / 3))
        self.intermediate_size = intermediate_size
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)
        self.up_gate_proj = make_grouped_linear(
            config.hidden_size,
            2 * intermediate_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
        )
        self.down_proj = make_grouped_linear(
            intermediate_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
        )

    def forward(self, hidden_states: torch.Tensor, dispatcher: ModalityDispatcher) -> torch.Tensor:
        hidden_states = self.pre_norm(hidden_states, dispatcher)
        hidden_states = self.up_gate_proj(hidden_states, dispatcher)
        hidden_states = swiglu7(hidden_states)
        return self.down_proj(hidden_states, dispatcher)


class Magi2MultiHeadMoELayer(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        mhmoe_head_parallel_size: int = 1,
        mhmoe_gather_weight: bool = False,
    ) -> None:
        super().__init__()
        moe = config.moe
        self.config = config
        self.mhmoe_head_parallel_size = int(mhmoe_head_parallel_size)
        self.mhmoe_gather_weight = bool(mhmoe_gather_weight)
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=3)
        self.split_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
        )
        self.moe_mlp = Magi2MultiHeadMoE(
            Magi2MultiHeadMoEConfig(
                hidden_size=config.hidden_size,
                num_heads=moe.num_heads,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                expert_intermediate_size=moe.expert_intermediate_size,
                params_dtype=config.params_dtype,
                score_func=moe.score_function,  # type: ignore[arg-type]
                route_norm=moe.normalize_routing_weights,
                route_scale=moe.routing_scale,
                head_parallel_size=self.mhmoe_head_parallel_size,
                gather_weight=self.mhmoe_gather_weight,
            )
        )
        self.merge_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
        )
        self.shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.shared_expert_intermediate_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
        )
        self.shared_expert_fc2 = make_grouped_linear(
            moe.shared_expert_intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
        )
        self.modality_specific_shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.modality_shared_expert_intermediate_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
        )
        self.modality_specific_shared_expert_fc2 = make_grouped_linear(
            moe.modality_shared_expert_intermediate_size,
            config.hidden_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
        )
        # T3/S05: expose this layer to the fused_mhmoe full-pipeline adapter.
        # The NPU MHMoE subclass provides set_full_layer() so the back-reference
        # is not registered as an nn.Module child (that would cycle state_dict).
        set_full_layer = getattr(self.moe_mlp, "set_full_layer", None)
        if callable(set_full_layer):
            set_full_layer(self)
        full_enabled = getattr(self.moe_mlp, "fused_full_enabled", None)
        self._fused_full = bool(full_enabled()) if callable(full_enabled) else False
        # Head-EP exchange sender order resolved once at init: SP-ordered token
        # counts (dispatcher.split_sizes) are re-indexed here so the fused path
        # never needs a per-layer size all-gather + .item().
        self._ep_split_indices: tuple[int, ...] | None = None
        self._sp_world_size = 1
        if self._fused_full and self.mhmoe_head_parallel_size > 1:
            self._init_ep_split_indices()

    def _init_ep_split_indices(self) -> None:
        ep_group = getattr(self.moe_mlp, "ep_group", None)
        if ep_group is None or getattr(ep_group, "group", None) is None:
            return
        sp_group = get_magi2_ulysses_group()
        if sp_group.group is None:
            return
        ep_to_sp = get_magi2_ep_split_indices(ep_group, sp_group)
        if ep_to_sp is None:
            return
        head_groups = int(self.mhmoe_head_parallel_size)
        world_size = int(ep_group.world_size)
        if head_groups <= 1 or world_size % head_groups:
            return
        position_size = world_size // head_groups
        position = int(ep_group.rank) % position_size
        # Matches MHMoEParallelConfig.exchange_groups()[position]: same grid
        # position across head groups, in head-group order.
        exchange_order = tuple(g * position_size + position for g in range(head_groups))
        if any(rank >= len(ep_to_sp) for rank in exchange_order):
            return
        self._sp_world_size = int(sp_group.world_size)
        self._ep_split_indices = tuple(ep_to_sp[rank] for rank in exchange_order)

    def ep_sequence_split_sizes(
        self,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> list[int] | None:
        """Re-index SP-ordered token counts into head-exchange sender order.

        Returns ``None`` when head-EP is inactive or the counts are not a host
        list, which leaves the fused exchange to discover its own counts.
        """

        if self._ep_split_indices is None or not isinstance(cp_split_sizes, list):
            return None
        if len(cp_split_sizes) != self._sp_world_size:
            raise ValueError("MAGI-2 token counts must be in SP group rank order")
        return [cp_split_sizes[index] for index in self._ep_split_indices]

    def _shared_experts(
        self,
        normalized: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        # SwiGLU7 acts on adjacent column pairs, so activating each projection
        # separately keeps both GEMM outputs and the down-projection inputs dense.
        shared = swiglu7(self.shared_expert_fc1(normalized))
        modality = swiglu7(self.modality_specific_shared_expert_fc1(normalized, dispatcher))
        return add_stored_gemm_outputs(
            self.shared_expert_fc2(shared),
            self.modality_specific_shared_expert_fc2(modality, dispatcher),
        )

    def route_input(
        self,
        hidden_states: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self.pre_norm(hidden_states, dispatcher)
        if self._fused_full:
            # The full pipeline performs split linear internally; the second
            # slot carries the pre-norm output into run_moe().
            return normalized, normalized
        return normalized, self.split_linear(normalized)

    def combine(
        self,
        normalized: torch.Tensor,
        routed: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        if self._fused_full:
            # Merge linear and the shared/modality experts already ran inside
            # fused_mhmoe.
            return routed
        return add_stored_gemm_outputs(
            self.merge_linear(routed),
            self._shared_experts(normalized, dispatcher),
        )

    def run_moe(
        self,
        hidden_states: torch.Tensor,
        dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._fused_full:
            split_sizes = self.ep_sequence_split_sizes(cp_split_sizes) if cp_split_sizes is not None else None
            if split_sizes is None:
                return self.moe_mlp(
                    hidden_states,
                    modality_group_sizes=dispatcher.group_size_cpu,
                )
            return self.moe_mlp(
                hidden_states,
                modality_group_sizes=dispatcher.group_size_cpu,
                token_state={"split_sizes": split_sizes},
            )
        return self.moe_mlp(hidden_states)


class Magi2PreAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.video_embedder = nn.Linear(
            config.video_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.text_embedder = nn.Linear(
            config.text_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.audio_embedder = nn.Linear(
            config.audio_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.rope = ElementWiseFourierEmbed(config.head_dim, learnable=False)

    def forward(
        self,
        packed: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Every token belongs to exactly one modality, so the three copies
        # below cover the whole buffer.  Embedding in fp32 and rounding each
        # modality once matches the released cast at the block boundary.
        output = torch.empty(
            packed.shape[0],
            self.adapter_dim,
            dtype=self.config.params_dtype,
            device=packed.device,
        )
        for indices, embedder, in_channels in (
            (text_indices, self.text_embedder, self.config.text_in_channels),
            (audio_indices, self.audio_embedder, self.config.audio_in_channels),
            (video_indices, self.video_embedder, self.config.video_in_channels),
        ):
            if indices.numel():
                tokens = packed[:, :in_channels].index_select(0, indices).float()
                output.index_copy_(0, indices, embedder(tokens).to(output.dtype))
        return output


class Magi2PostAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(
            self.adapter_dim,
            config.video_in_channels,
            bias=False,
            dtype=torch.float32,
        )
        self.final_linear_audio = nn.Linear(
            self.adapter_dim,
            config.audio_in_channels,
            bias=False,
            dtype=torch.float32,
        )
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros(
            hidden_states.shape[0],
            self.final_out_dim,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        if video_indices.numel():
            video = self.final_norm_video(hidden_states.index_select(0, video_indices).float())
            video = self.final_linear_video(video).float()
            output[:, : self.config.video_in_channels].index_copy_(0, video_indices, video)
        if audio_indices.numel():
            audio = self.final_norm_audio(hidden_states.index_select(0, audio_indices).float())
            audio = self.final_linear_audio(audio).float()
            output[:, : self.config.audio_in_channels].index_copy_(0, audio_indices, audio)
        return output


class Magi2TransformerLayer(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        layer_index: int,
        *,
        mhmoe_head_parallel_size: int = 1,
        mhmoe_gather_weight: bool = False,
    ) -> None:
        super().__init__()
        num_modality = 3 if layer_index in config.multimodal_layers else 1
        self.config = config
        self.attention = Magi2Attention(config, num_modality=num_modality)
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MultiHeadMoELayer(
                config,
                mhmoe_head_parallel_size=mhmoe_head_parallel_size,
                mhmoe_gather_weight=mhmoe_gather_weight,
            )
            # T5/S04: weight-store prefetch keys layers by their global index.
            self.mlp.moe_mlp.layer_id = layer_index
            self.region_methods = ("_attention_input", "_moe_input", "_moe_output")
        else:
            self.mlp = Magi2MLP(config, num_modality=num_modality)
            self.region_methods = ("_attention_input", "_dense_output")
        self._init_mhc(num_modality)

    def _init_mhc(self, num_modality: int) -> None:
        streams = self.config.mhc.num_streams
        hidden = self.config.hidden_size
        alpha = self.config.mhc.alpha_init
        for branch in ("attn", "mlp"):
            for coefficient in ("pre", "post", "res"):
                self.register_parameter(
                    f"mhc_alpha_{coefficient}_{branch}",
                    nn.Parameter(torch.full((1,), alpha, dtype=torch.float32)),
                )
            self.register_parameter(
                f"mhc_bias_pre_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_post_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_res_{branch}",
                nn.Parameter(torch.empty(streams, streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_phi_fused_{branch}",
                nn.Parameter(
                    torch.empty(
                        streams * hidden,
                        streams + streams + streams * streams,
                        dtype=torch.float32,
                    )
                ),
            )
        self.mhc_norm = MultiModalityRMSNorm(
            streams * hidden,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        self.mhc_handler = MHCHandler(
            streams,
            hidden,
            sinkhorn_iterations=self.config.mhc.sinkhorn_iterations,
            sinkhorn_epsilon=self.config.mhc.sinkhorn_epsilon,
        )

    def _branch_logits(
        self,
        streams: torch.Tensor,
        branch: str,
        dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.mhc_handler.compute_logits(
            self.mhc_handler.flatten(streams),
            partial(self.mhc_norm, modality_dispatcher=dispatcher),
            getattr(self, f"mhc_phi_fused_{branch}"),
        )

    def _branch_input(
        self,
        streams: torch.Tensor,
        branch: str,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        pre_logits, _, _ = logits
        return self.mhc_handler.apply_pre(
            streams,
            (
                getattr(self, f"mhc_alpha_pre_{branch}"),
                getattr(self, f"mhc_bias_pre_{branch}"),
                pre_logits,
            ),
            out_dtype=streams.dtype,
        )

    def _connect(
        self,
        streams: torch.Tensor,
        output: torch.Tensor,
        branch: str,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        _, post_logits, residual_logits = logits
        post, residual = self.mhc_handler.compute_post_residual(
            (
                getattr(self, f"mhc_alpha_post_{branch}"),
                getattr(self, f"mhc_bias_post_{branch}"),
                post_logits,
            ),
            (
                getattr(self, f"mhc_alpha_res_{branch}"),
                getattr(self, f"mhc_bias_res_{branch}"),
                residual_logits,
            ),
            out_dtype=streams.dtype,
        )
        return self.mhc_handler.hyper_connect(streams, output, post, residual)

    # The layer forward is split into compile regions around the two eager
    # kernels: packed attention and the multi-head MoE.

    def _attention_input(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        streams = hidden_states.reshape(hidden_states.shape[0], self.config.mhc.num_streams, self.config.hidden_size)
        attention_logits = self._branch_logits(streams, "attn", modality_dispatcher)
        attention_input = self._branch_input(streams, "attn", attention_logits)
        q, k, v, gates = self.attention.project(attention_input, rope, modality_dispatcher)
        return streams, attention_logits, q, k, v, gates

    def _mlp_input(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor]:
        attention_output = self.attention.output(attention, gates, modality_dispatcher)
        streams = self._connect(streams, attention_output, "attn", attention_logits)
        mlp_logits = self._branch_logits(streams, "mlp", modality_dispatcher)
        return streams, mlp_logits, self._branch_input(streams, "mlp", mlp_logits)

    def _dense_output(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        streams, mlp_logits, mlp_input = self._mlp_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        streams = self._connect(streams, self.mlp(mlp_input, modality_dispatcher), "mlp", mlp_logits)
        return streams.reshape(streams.shape[0], -1)

    def _moe_input(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor, torch.Tensor]:
        streams, mlp_logits, mlp_input = self._mlp_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        normalized, routed = self.mlp.route_input(mlp_input, modality_dispatcher)
        return streams, mlp_logits, normalized, routed

    def _moe_output(
        self,
        streams: torch.Tensor,
        mlp_logits: MHCTensorTuple,
        normalized: torch.Tensor,
        routed: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        mlp_output = self.mlp.combine(normalized, routed, modality_dispatcher)
        streams = self._connect(streams, mlp_output, "mlp", mlp_logits)
        return streams.reshape(streams.shape[0], -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        streams, attention_logits, q, k, v, gates = self._attention_input(hidden_states, rope, modality_dispatcher)
        attention = self.attention.attend(q, k, v, varlen_handler, cp_split_sizes)
        if not isinstance(self.mlp, Magi2MultiHeadMoELayer):
            return self._dense_output(streams, attention, gates, attention_logits, modality_dispatcher)
        streams, mlp_logits, normalized, routed = self._moe_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        routed = self.mlp.run_moe(routed, modality_dispatcher, cp_split_sizes)
        return self._moe_output(streams, mlp_logits, normalized, routed, modality_dispatcher)


class Magi2TransformerBlock(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        mhmoe_head_parallel_size: int = 1,
        mhmoe_gather_weight: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            Magi2TransformerLayer(
                config,
                index,
                mhmoe_head_parallel_size=mhmoe_head_parallel_size,
                mhmoe_gather_weight=mhmoe_gather_weight,
            )
            for index in range(config.num_layers)
        )

    def __iter__(self):
        """Expose checkpoint-nested layers to the layerwise offload backends."""

        return iter(self.layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = modality_dispatcher.permute(hidden_states)
        # T5/S04: register every MoE layer in the shared weight store before the
        # first layer runs, so prefetch_next() can find layer N+1.
        for layer in self.layers:
            if isinstance(layer.mlp, Magi2MultiHeadMoELayer):
                layer.mlp.moe_mlp.ensure_fused_adapter()
        for layer in self.layers:
            if isinstance(layer.mlp, Magi2MultiHeadMoELayer):
                # Prefetch the current layer (first MoE layer only) and the next
                # layer's routed weights before this layer's attention window.
                layer.mlp.moe_mlp.prefetch_moe_self()
                layer.mlp.moe_mlp.prefetch_moe_next()
            hidden_states = layer(
                hidden_states,
                rope,
                varlen_handler,
                modality_dispatcher,
                cp_split_sizes,
            )
        return modality_dispatcher.inverse_permute(hidden_states)


def _is_magi2_transformer_layer(_name: str, module: nn.Module) -> bool:
    """Shard one Preview layer at a time under the shared FSDP2/HSDP path."""

    return isinstance(module, Magi2TransformerLayer)


class Magi2PreviewTransformer(nn.Module):
    """Native preview DiT with the released checkpoint hierarchy."""

    # ``block`` is the registered child module containing the repeated
    # layers, exposed as the streamable blocks container for layerwise offload.
    _layerwise_offload_blocks_attrs = ["block"]
    _hsdp_shard_conditions = [_is_magi2_transformer_layer]
    _hsdp_preserve_parameter_dtypes = True
    _EP_SHARDED_SUFFIXES = (
        ".moe_mlp.gate",
        ".moe_mlp.W_gate",
        ".moe_mlp.W_up",
        ".moe_mlp.W_down",
        ".moe_mlp.router.expert_bias",
        ".moe_mlp.router.expert_bias_ema",
    )

    def __init__(
        self,
        config: Magi2PreviewConfig | None = None,
        *,
        mhmoe_head_parallel_size: int = 1,
        mhmoe_gather_weight: bool = False,
    ) -> None:
        super().__init__()
        self.config = config or Magi2PreviewConfig()
        self.config.validate()
        self.mhmoe_head_parallel_size = int(mhmoe_head_parallel_size)
        self.mhmoe_gather_weight = bool(mhmoe_gather_weight)
        self._mhmoe_quant_config: dict[str, Any] | None = None
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(
            self.config,
            mhmoe_head_parallel_size=self.mhmoe_head_parallel_size,
            mhmoe_gather_weight=self.mhmoe_gather_weight,
        )
        # SP doubles as MAGI's MoE-head parallel axis. These modules therefore
        # contain different checkpoint slices on each SP rank and must remain
        # rank-local while HSDP shards the replicated parameters around them.
        self._hsdp_ignored_modules = [
            f"block.layers.{index}.mlp.moe_mlp"
            for index, layer in enumerate(self.block.layers)
            if isinstance(layer.mlp, Magi2MultiHeadMoELayer)
        ]

    @property
    def layers(self) -> nn.ModuleList:
        """Expose Preview layers for direct access and compatibility."""

        return self.block.layers

    # ---------------------------------------------------------- T6 quantization
    def _moe_layers(self) -> list[Magi2MultiHeadMoELayer]:
        """Return the MHMoE full layers in transformer block order."""
        return [layer.mlp for layer in self.block.layers if isinstance(layer.mlp, Magi2MultiHeadMoELayer)]

    def set_mhmoe_quant_config(self, quant_config: Mapping[str, Any] | None) -> None:
        """Attach the mixed-quant config to every MHMoE module (NPU only)."""
        if quant_config is not None and not isinstance(quant_config, Mapping):
            raise TypeError(f"mhmoe quant config must be a mapping or None, got {type(quant_config).__name__}")
        self._mhmoe_quant_config = dict(quant_config) if quant_config is not None else None
        for full_layer in self._moe_layers():
            full_layer.moe_mlp.mhmoe_quant_config = (
                dict(self._mhmoe_quant_config) if self._mhmoe_quant_config is not None else None
            )

    @staticmethod
    def _drop_layer_bf16_moe_weights(full_layer: Magi2MultiHeadMoELayer) -> None:
        moe = full_layer.moe_mlp
        for name in ("W_gate", "W_up", "W_down"):
            if getattr(moe, name, None) is not None:
                moe.register_parameter(name, None)
        for name in (
            "shared_expert_fc1",
            "shared_expert_fc2",
            "modality_specific_shared_expert_fc1",
            "modality_specific_shared_expert_fc2",
        ):
            module = getattr(full_layer, name, None)
            if module is not None and isinstance(module, nn.Module):
                if getattr(module, "weight", None) is not None:
                    try:
                        module.register_parameter("weight", None)
                    except (AttributeError, KeyError, TypeError):
                        pass

    def drop_bf16_moe_weights_for_quant(self) -> None:
        """Release BF16 routed/shared weights replaced by quantized buffers."""
        for full_layer in self._moe_layers():
            self._drop_layer_bf16_moe_weights(full_layer)

    def load_mhmoe_quant_weights(self, quant_root: str) -> dict[int, int]:
        """Load S2 offline mixed quant weights layer by layer (local rows only)."""
        if self._mhmoe_quant_config is None:
            raise RuntimeError("set_mhmoe_quant_config must be called before loading quant weights")
        routed_cfg = self._mhmoe_quant_config.get("routed") or {}
        if str(routed_cfg.get("mode")) != "offline":
            raise ValueError(f"load_mhmoe_quant_weights requires mode='offline', got {routed_cfg.get('mode')!r}")
        meta = load_conversion_meta(quant_root)
        layer_meta = meta.get("layers")
        expected_ids = {lid for lid in layer_meta} if isinstance(layer_meta, list) else None
        loaded_bytes: dict[int, int] = {}
        for full_layer in self._moe_layers():
            moe = full_layer.moe_mlp
            layer_id = getattr(moe, "layer_id", None)
            if layer_id is None:
                raise ValueError("MHMoE module is missing layer_id for quant loading")
            if expected_ids is not None and layer_id not in expected_ids:
                raise ValueError(
                    f"conversion.json does not list MoE layer {layer_id}; expected layers {sorted(expected_ids)}"
                )
            row_start = int(getattr(moe, "routed_weight_start", 0))
            row_count = int(getattr(moe, "routed_weight_rows", 0))
            if row_count <= 0:
                raise ValueError(f"layer {layer_id} has invalid routed_weight_rows={row_count}")
            gate_device = moe.gate.device
            target_device = None if gate_device.type == "meta" else gate_device
            state = load_layer_quant_state(
                quant_root,
                layer_id,
                row_start=row_start,
                row_count=row_count,
                device=target_device,
            )
            for key in STATE_KEYS:
                moe.register_buffer(quant_buffer_name(key), state[key].contiguous(), persistent=False)
                loaded_bytes[layer_id] = loaded_bytes.get(layer_id, 0) + int(state[key].numel())
        if self._mhmoe_quant_config.get("routed", {}).get("mode") == "offline":
            self.drop_bf16_moe_weights_for_quant()
        return loaded_bytes

    def prepare_mhmoe_online_quant(self, mindiesd_module: Any = None) -> dict[int, int]:
        """Quantize S3 online local BF16 shards in place into quant buffers."""
        if self._mhmoe_quant_config is None:
            raise RuntimeError("set_mhmoe_quant_config must be called before online quantization")
        routed_cfg = self._mhmoe_quant_config.get("routed") or {}
        if str(routed_cfg.get("mode")) != "online":
            raise ValueError(f"prepare_mhmoe_online_quant requires mode='online', got {routed_cfg.get('mode')!r}")
        if mindiesd_module is None:
            import mindiesd as mindiesd_module  # lazy: NPU-only
        config_cls = getattr(mindiesd_module, "MHMoEQuantConfig", None)
        if config_cls is None or not hasattr(config_cls, "from_dict"):
            raise ImportError("Installed MindIE-SD does not provide MHMoEQuantConfig; upgrade MindIE-SD")
        quantize_fn = getattr(mindiesd_module, "quantize_online_weights", None)
        if quantize_fn is None:
            raise ImportError("Installed MindIE-SD does not provide quantize_online_weights; upgrade MindIE-SD")
        quant_config = config_cls.from_dict(self._mhmoe_quant_config)
        filled_bytes: dict[int, int] = {}
        for full_layer in self._moe_layers():
            moe = full_layer.moe_mlp
            layer_id = int(getattr(moe, "layer_id", 0))
            w_gate = getattr(moe, "W_gate", None)
            w_up = getattr(moe, "W_up", None)
            w_down = getattr(moe, "W_down", None)
            if not all(isinstance(t, torch.Tensor) for t in (w_gate, w_up, w_down)):
                raise RuntimeError(f"layer {layer_id} is missing BF16 W_gate/W_up/W_down for online quantization")
            sh1 = getattr(full_layer.shared_expert_fc1, "weight", None)
            sh2 = getattr(full_layer.shared_expert_fc2, "weight", None)
            md1 = getattr(full_layer.modality_specific_shared_expert_fc1, "weight", None)
            md2 = getattr(full_layer.modality_specific_shared_expert_fc2, "weight", None)
            if not all(isinstance(t, torch.Tensor) for t in (sh1, sh2, md1, md2)):
                raise RuntimeError(f"layer {layer_id} is missing BF16 shared/modality weights for online quantization")
            w_shared_fc1 = torch.cat((sh1.unsqueeze(0), md1.view(3, *sh1.shape)), dim=0).contiguous()
            w_shared_fc2 = torch.cat((sh2.unsqueeze(0), md2.view(3, *sh2.shape)), dim=0).contiguous()
            row_start = int(getattr(moe, "routed_weight_start", 0))
            row_count = int(getattr(moe, "routed_weight_rows", w_gate.shape[0]))
            local_head_start = int(getattr(moe, "local_head_start", 0))
            local_heads = int(getattr(moe, "local_num_heads", 1))
            result = quantize_fn(
                w_gate,
                w_up,
                w_down,
                config=quant_config,
                w_shared_fc1=w_shared_fc1,
                w_shared_fc2=w_shared_fc2,
                modality_group_sizes=(0, 0, 0),
                layer_id=layer_id,
                expert_range=(row_start, row_start + row_count),
                head_range=(local_head_start, local_head_start + local_heads),
                shared_fc1_interleaved=True,
            )
            del w_shared_fc1, w_shared_fc2
            state = {
                "w_gate_q": result.w_gate_weight.weight,
                "w_gate_scale": result.w_gate_weight.scale,
                "w_up_q": result.w_up_weight.weight,
                "w_up_scale": result.w_up_weight.scale,
                "w_down_q": result.w_down_weight.weight,
                "w_down_scale": result.w_down_weight.scale,
                "w_shared_fc1_q": result.shared_expert.w_fc1,
                "w_shared_fc1_scale": result.shared_expert.w_fc1_scale,
                "w_shared_fc2_q": result.shared_expert.w_fc2,
                "w_shared_fc2_scale": result.shared_expert.w_fc2_scale,
            }
            for key in STATE_KEYS:
                tensor = state[key].detach().contiguous()
                moe.register_buffer(quant_buffer_name(key), tensor, persistent=False)
                filled_bytes[layer_id] = filled_bytes.get(layer_id, 0) + int(tensor.numel())
            self._drop_layer_bf16_moe_weights(full_layer)
        return filled_bytes

    def compile_regions(self, **compile_kwargs: Any) -> None:
        """Compile the dense compute between the eager attention and MoE kernels."""

        self.pre_adapter.forward = torch.compile(self.pre_adapter.forward, **compile_kwargs)
        self.post_adapter.forward = torch.compile(self.post_adapter.forward, **compile_kwargs)
        for layer in self.block.layers:
            for name in layer.region_methods:
                setattr(layer, name, torch.compile(getattr(layer, name), **compile_kwargs))

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dispatcher = Magi2SequenceDispatcher()
        x = dispatcher.dispatch(x)
        coords_mapping = dispatcher.dispatch(coords_mapping)
        modality_mapping = dispatcher.dispatch(modality_mapping)
        if time_token_sequence is not None:
            time_token_sequence = dispatcher.dispatch(time_token_sequence)
        assert dispatcher.split_sizes is not None
        cp_split_sizes = dispatcher.split_sizes

        rope = self.pre_adapter.rope(coords_mapping)
        time_mask = modality_mapping == int(Modality.TIME)
        modality_mapping = torch.where(time_mask, int(Modality.TEXT), modality_mapping)
        modality_dispatcher = ModalityDispatcher(modality_mapping, 3)
        video_indices = torch.nonzero(modality_mapping == int(Modality.VIDEO)).flatten()
        audio_indices = torch.nonzero(modality_mapping == int(Modality.AUDIO)).flatten()
        text_indices = torch.nonzero(modality_mapping == int(Modality.TEXT)).flatten()

        hidden_states = self.pre_adapter(x, video_indices, audio_indices, text_indices)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            hidden_states[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(hidden_states.dtype)
        hidden_states = self.block(
            hidden_states,
            rope,
            varlen_handler,
            modality_dispatcher,
            cp_split_sizes,
        )
        output = self.post_adapter(hidden_states, video_indices, audio_indices)
        return dispatcher.undispatch(output)

    def _moe_for_weight(self, name: str) -> Magi2MultiHeadMoE | None:
        if ".moe_mlp." not in name:
            return None
        module_name = name.split(".moe_mlp.", 1)[0] + ".moe_mlp"
        module = dict(self.named_modules()).get(module_name)
        return module if isinstance(module, Magi2MultiHeadMoE) else None

    def validate_loaded_weights(self, loaded_names: set[str]) -> None:
        """Fail closed when the mmap loader misses a Preview tensor."""

        loaded_names = {name.removeprefix("transformer.") for name in loaded_names}
        loaded_names = {f"block.{name}" if name.startswith("layers.") else name for name in loaded_names}
        expected = {name for name, _ in self.named_parameters()}
        missing = expected - loaded_names
        if missing:
            raise ValueError(f"MAGI-2 Preview mmap loading is missing {len(missing)} weights: {sorted(missing)[:8]}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Strictly load and TP/MoE-slice the released Preview checkpoint.

        This is the ordinary loader used by resident and rank-local DLO
        deployments.  DLO+AllGather uses the pipeline's mmap mapping and the
        same per-parameter transforms before orthogonal DP sharding.
        """

        skip_bf16_moe = False
        if self._mhmoe_quant_config is not None:
            # Only S2 (offline) replaces the BF16 MoE tensors: they are dropped
            # in __init__ before loading. S3 (online) still loads this rank's
            # BF16 shard from the checkpoint and quantizes it in
            # prepare_mhmoe_online_quant(); dropping/skipping them here would
            # leave the online path without its source weights.
            skip_bf16_moe = str((self._mhmoe_quant_config.get("routed") or {}).get("mode", "")) == "offline"
        targets = self.state_dict(keep_vars=True)
        loaded: set[str] = set()
        for raw_name, checkpoint_tensor in weights:
            name = raw_name.removeprefix("transformer.")
            if skip_bf16_moe and is_dropped_bf16_moe_weight(name):
                continue
            if name not in targets:
                raise ValueError(f"unexpected MAGI-2 preview checkpoint weight {raw_name!r}")
            target = targets[name]
            checkpoint_transform = getattr(target, "checkpoint_weight_transform", None)
            moe = self._moe_for_weight(name)
            if callable(checkpoint_transform):
                checkpoint_tensor = checkpoint_transform(checkpoint_tensor)
            elif callable(getattr(target, "mmap_weight_transform", None)):
                # T5/S04: honors the per-parameter sharded slice for routed
                # weights while keeping the head-group slice for gate/bias.
                checkpoint_tensor = target.mmap_weight_transform(checkpoint_tensor)
            elif moe is not None and name.endswith(self._EP_SHARDED_SUFFIXES):
                if getattr(moe, "weight_shard_enabled", False) and name.endswith((".W_gate", ".W_up", ".W_down")):
                    checkpoint_tensor = moe.routed_ep_slice(checkpoint_tensor)
                else:
                    checkpoint_tensor = moe.ep_slice(checkpoint_tensor)
            if tuple(target.shape) != tuple(checkpoint_tensor.shape):
                raise ValueError(
                    f"MAGI-2 weight {name!r} has shape {tuple(checkpoint_tensor.shape)}, expected {tuple(target.shape)}"
                )
            with torch.no_grad():
                target.copy_(checkpoint_tensor.to(device=target.device, dtype=target.dtype))
            loaded.add(name)

        if (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower() != "main":
            for module_name, module in self.named_modules():
                if not isinstance(module, Magi2MultiHeadMoE):
                    continue
                module.router.expert_bias.copy_(module.router.expert_bias_ema)
                loaded.add(f"{module_name}.router.expert_bias")

        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.prepare_bf16_weights()

        missing = set(targets) - loaded
        if missing:
            raise ValueError(f"MAGI-2 preview checkpoint is missing {len(missing)} weights: {sorted(missing)[:8]}")
        return loaded


__all__ = [
    "Magi2PreviewTransformer",
    "Modality",
    "VarlenHandler",
]
