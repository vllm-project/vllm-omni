# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native MAGI-2 Preview diffusion transformer.

The architecture and mHC/MoE equations are adapted from SandAI's Apache-2.0
MAGI-2 Preview implementation.  This modified vLLM-Omni version removes the
external ``inference`` package, MagiCompiler, and SandAI process manager while
preserving the released checkpoint module names and tensor layouts.

Runtime quant prefixes (and ``ignored_layers`` entries) keep the released
checkpoint's ``transformer.`` root — e.g.
``transformer.block.layers.0.attention.linear_qkv`` or
``transformer.block.layers.2.mlp.moe_mlp`` (``_QUANT_PREFIX_BASE``).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from enum import IntEnum
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.utils.torch_utils import add_stored_gemm_outputs

from .attention import Magi2PackedAttentionKernel, VarlenHandler
from .common_layers import (
    ElementWiseFourierEmbed,
    Magi2GroupedLinear,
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
)
from .parallel import Magi2SequenceDispatcher

logger = init_logger(__name__)


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


_QUANT_PREFIX_BASE = "transformer"


class Magi2Attention(nn.Module):
    """Modality-grouped attention routed through the packed varlen kernel.

    MAGI-2's packed CFG sequences, learned sink logits, softcap, and uneven
    Ulysses splits require a model kernel, so it is routed through the
    framework Attention layer: compile/dispatch ownership remains shared
    while the model kernel owns its specialized communication.
    ``disable_kv_quant`` stays True on that layer — it guards the framework's
    dense-backend KV quant path, which this model never registers. The 8-bit
    attention selection (``kv_quant_dtype``, the ``diffusion_kv_cache_dtype``
    value) is passed to the model kernel at construction instead of through
    the framework's metadata key, which the shared layer normalizes and strips
    for custom-attention forwards.
    """

    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        num_modality: int,
        quant_config: object | None = None,
        prefix: str = "",
        kv_quant_dtype: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_modality = num_modality
        if kv_quant_dtype == "float":
            kv_quant_dtype = None
        self.kv_quant_dtype = kv_quant_dtype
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
            quant_config=quant_config,
            prefix=f"{prefix}.linear_g",
        )
        self.linear_qkv = make_grouped_linear(
            config.hidden_size,
            global_q_size + 2 * global_kv_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            qkv_splits=(global_q_size, global_kv_size, global_kv_size),
            quant_config=quant_config,
            prefix=f"{prefix}.linear_qkv",
        )
        self.linear_proj = make_grouped_linear(
            global_q_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            quant_config=quant_config,
            prefix=f"{prefix}.linear_proj",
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
        attention_fp8 = bool(getattr(quant_config, "attention_fp8", False)) if quant_config is not None else False
        attention_kv_int8 = (
            bool(getattr(quant_config, "attention_kv_int8", False)) if quant_config is not None else False
        )
        self.packed_attention = Attention(
            num_heads=self.num_heads_q,
            num_kv_heads=self.num_heads_kv,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=self.head_dim**-0.5,
            qkv_layout="THD",
            skip_sequence_parallel=True,
            disable_kv_quant=True,
            custom_attention=Magi2PackedAttentionKernel(
                config.attention_softcap,
                fp8_attention=attention_fp8,
                kv_int8_attention=attention_kv_int8,
                kv_quant_dtype=self.kv_quant_dtype,
            ),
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
        q, k, v = torch.split(qkv, (self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(-1, self.num_heads_q, self.head_dim)
        k = k.view(-1, self.num_heads_kv, self.head_dim)
        v = v.view(-1, self.num_heads_kv, self.head_dim)
        gates = gates.view(-1, self.num_heads_q, 1)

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

    def _packed_attention_extra(
        self,
        varlen_handler: VarlenHandler,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> dict:
        """Metadata extras for the packed kernel.

        The ``diffusion_kv_cache_dtype`` selection is a kernel constructor
        argument, so the framework's ``kv_cache_dtype`` key is not used here.
        """

        extra = {
            "magi2_varlen": varlen_handler,
            "magi2_split_sizes": cp_split_sizes,
            "magi2_sink": self.sinks,
        }
        return extra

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
            AttentionMetadata(extra=self._packed_attention_extra(varlen_handler, cp_split_sizes)),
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
        quant_config: object | None = None,
        prefix: str = "",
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
            quant_config=quant_config,
            prefix=f"{prefix}.up_gate_proj",
        )
        self.down_proj = make_grouped_linear(
            intermediate_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, hidden_states: torch.Tensor, dispatcher: ModalityDispatcher) -> torch.Tensor:
        hidden_states = self.pre_norm(hidden_states, dispatcher)
        hidden_states = self.up_gate_proj(hidden_states, dispatcher)
        hidden_states = swiglu7(hidden_states)
        return self.down_proj(hidden_states, dispatcher)


class Magi2MultiHeadMoELayer(nn.Module):
    def __init__(self, config: Magi2PreviewConfig, *, quant_config: object | None = None, prefix: str = "") -> None:
        super().__init__()
        moe = config.moe
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=3)
        self.split_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            quant_config=quant_config,
            prefix=f"{prefix}.split_linear",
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
            ),
            quant_config=quant_config,
            prefix=f"{prefix}.moe_mlp",
        )
        self.merge_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            quant_config=quant_config,
            prefix=f"{prefix}.merge_linear",
        )
        self.shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.shared_expert_intermediate_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            quant_config=quant_config,
            prefix=f"{prefix}.shared_expert_fc1",
        )
        self.shared_expert_fc2 = make_grouped_linear(
            moe.shared_expert_intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            quant_config=quant_config,
            prefix=f"{prefix}.shared_expert_fc2",
        )
        self.modality_specific_shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.modality_shared_expert_intermediate_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            quant_config=quant_config,
            prefix=f"{prefix}.modality_specific_shared_expert_fc1",
        )
        self.modality_specific_shared_expert_fc2 = make_grouped_linear(
            moe.modality_shared_expert_intermediate_size,
            config.hidden_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            quant_config=quant_config,
            prefix=f"{prefix}.modality_specific_shared_expert_fc2",
        )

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
        return normalized, self.split_linear(normalized)

    def combine(
        self,
        normalized: torch.Tensor,
        routed: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        return add_stored_gemm_outputs(
            self.merge_linear(routed),
            self._shared_experts(normalized, dispatcher),
        )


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
        quant_config: object | None = None,
        kv_quant_dtype: str | None = None,
    ) -> None:
        super().__init__()
        num_modality = 3 if layer_index in config.multimodal_layers else 1
        self.config = config
        prefix = f"{_QUANT_PREFIX_BASE}.block.layers.{layer_index}"
        self.attention = Magi2Attention(
            config,
            num_modality=num_modality,
            quant_config=quant_config,
            prefix=f"{prefix}.attention",
            kv_quant_dtype=kv_quant_dtype,
        )
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MultiHeadMoELayer(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
            self.region_methods = ("_attention_input", "_moe_input", "_moe_output")
        else:
            self.mlp = Magi2MLP(
                config,
                num_modality=num_modality,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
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
        routed = self.mlp.moe_mlp(routed)
        return self._moe_output(streams, mlp_logits, normalized, routed, modality_dispatcher)


class Magi2TransformerBlock(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        quant_config: object | None = None,
        kv_quant_dtype: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            Magi2TransformerLayer(config, index, quant_config=quant_config, kv_quant_dtype=kv_quant_dtype)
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
        for layer in self.layers:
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
        ".moe_mlp.W_gate_scale",
        ".moe_mlp.W_up_scale",
        ".moe_mlp.W_down_scale",
        ".moe_mlp.router.expert_bias",
        ".moe_mlp.router.expert_bias_ema",
    )

    def __init__(
        self,
        config: Magi2PreviewConfig | None = None,
        *,
        quant_config: object | None = None,
        kv_quant_dtype: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config or Magi2PreviewConfig()
        self.config.validate()
        self.quant_config = quant_config
        self.kv_quant_dtype = kv_quant_dtype
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(self.config, quant_config=quant_config, kv_quant_dtype=kv_quant_dtype)
        # SP doubles as MAGI's MoE-head parallel axis. These modules therefore
        # contain different checkpoint slices on each SP rank and must remain
        # rank-local while HSDP shards the replicated parameters around them.
        self._hsdp_ignored_modules = [
            f"block.layers.{index}.mlp.moe_mlp"
            for index, layer in enumerate(self.block.layers)
            if isinstance(layer.mlp, Magi2MultiHeadMoELayer)
        ]
        self._validate_quant_layers(quant_config)

    def _validate_quant_layers(self, quant_config: object | None) -> None:
        """Reject unknown ignored_layers paths before any weights load."""
        ignored = list(getattr(quant_config, "ignored_layers", []) or [])
        if not ignored:
            return
        modules = {f"{_QUANT_PREFIX_BASE}.{name}": module for name, module in self.named_modules()}
        invalid: list[str] = []
        for name in ignored:
            module = modules.get(name)
            if not isinstance(module, (Magi2GroupedLinear, Magi2MultiHeadMoE)):
                invalid.append(name)
        if invalid:
            raise ValueError(
                "ignored_layers requires exact runtime paths (with the 'transformer.' root) of "
                f"MAGI-2 grouped linears or MoE modules; unknown/unsupported paths: {invalid}. "
                'Example: "transformer.block.layers.0.attention.linear_qkv".'
            )

    @property
    def layers(self) -> nn.ModuleList:
        """Expose Preview layers for direct access and compatibility."""

        return self.block.layers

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

        Weights of quantized Magi2GroupedLinear / Magi2MultiHeadMoE modules
        stream-quantize: every weight that lands triggers its module's online
        quantization as soon as the module's LAST parameter arrives,
        releasing the BF16 originals immediately. Without this the pass runs
        only after full BF16 residency (59G/rank) and transiently needs the
        int4 copies on top — a ~85G peak that deadlocks 86G cards
        rank-asymmetrically (observed 2026-12-03: one rank releases to 27G
        while the rest pin at 98.8% and the DP collective wave times out).
        """

        targets = self.state_dict(keep_vars=True)
        loaded: set[str] = set()
        streaming_quant_owners: dict[str, torch.nn.Module] = {}
        streaming_quant_pending: dict[int, set[str]] = {}
        for module_name, module in self.named_modules():
            if not isinstance(module, (Magi2GroupedLinear, Magi2MultiHeadMoE)):
                continue
            params = {f"{module_name}.{part}" for part, _ in module.state_dict(keep_vars=True).items()}
            if not params:
                continue
            streaming_quant_pending[id(module)] = set(params)
            for param in params:
                streaming_quant_owners[param] = module

        def _maybe_stream_quantize(name: str) -> None:
            module = streaming_quant_owners.get(name)
            if module is None:
                return
            pending = streaming_quant_pending[id(module)]
            pending.discard(name)
            is_quantized = module.quant_experts if isinstance(module, Magi2MultiHeadMoE) else module.is_quantized()
            if pending or not is_quantized:
                return
            module.process_quant_weights()
            del streaming_quant_pending[id(module)]

        for raw_name, checkpoint_tensor in weights:
            name = raw_name.removeprefix("transformer.")
            if name not in targets:
                raise ValueError(f"unexpected MAGI-2 preview checkpoint weight {raw_name!r}")
            target = targets[name]
            checkpoint_transform = getattr(target, "checkpoint_weight_transform", None)
            moe = self._moe_for_weight(name)
            if callable(checkpoint_transform):
                checkpoint_tensor = checkpoint_transform(checkpoint_tensor)
            elif moe is not None and name.endswith(self._EP_SHARDED_SUFFIXES):
                checkpoint_tensor = moe.ep_slice(checkpoint_tensor)
            if tuple(target.shape) != tuple(checkpoint_tensor.shape):
                raise ValueError(
                    f"MAGI-2 weight {name!r} has shape {tuple(checkpoint_tensor.shape)}, expected {tuple(target.shape)}"
                )
            with torch.no_grad():
                target.copy_(checkpoint_tensor.to(device=target.device, dtype=target.dtype))
            loaded.add(name)
            _maybe_stream_quantize(name)

        if (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower() != "main":
            for module_name, module in self.named_modules():
                if not isinstance(module, Magi2MultiHeadMoE):
                    continue
                module.router.expert_bias.copy_(module.router.expert_bias_ema)
                loaded.add(f"{module_name}.router.expert_bias")

        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.prepare_bf16_weights()

        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.process_quant_weights()
            elif isinstance(module, Magi2GroupedLinear):
                module.process_quant_weights()

        missing = set(targets) - loaded
        if missing:
            raise ValueError(f"MAGI-2 preview checkpoint is missing {len(missing)} weights: {sorted(missing)[:8]}")
        self._log_quant_load_summary()
        return loaded

    def _log_quant_load_summary(self) -> None:
        """One-line post-load quantization state (Wan2.2 summary-log pattern).

        Reports what actually happened — not what was configured — so a
        silently-BF16 module (ignored_layers, shape fallbacks) is visible.
        """

        formats: dict[str, int] = {}
        grouped_quantized = grouped_serialized = moe_quantized = moe_serialized = 0
        for module in self.modules():
            if isinstance(module, Magi2GroupedLinear) and module.is_quantized():
                grouped_quantized += 1
                grouped_serialized += int(module.mxfp4_serialized)
                formats[module._quant_format()] = formats.get(module._quant_format(), 0) + 1
            elif isinstance(module, Magi2MultiHeadMoE) and module.quant_experts:
                moe_quantized += 1
                moe_serialized += int(getattr(module, "_mxfp4_serialized", False))
                formats[module.quant_format] = formats.get(module.quant_format, 0) + 1
        if not formats:
            return
        serialized = grouped_serialized + moe_serialized
        logger.info(
            "MAGI-2 quantized load ready: %d grouped linears + %d MoE blocks (formats: %s; "
            "%d/%d from serialized checkpoint tensors, rest quantized online at load)",
            grouped_quantized,
            moe_quantized,
            ", ".join(f"{name}={count}" for name, count in sorted(formats.items())),
            serialized,
            grouped_quantized + moe_quantized,
        )


__all__ = [
    "Magi2PreviewTransformer",
    "Modality",
    "VarlenHandler",
]
