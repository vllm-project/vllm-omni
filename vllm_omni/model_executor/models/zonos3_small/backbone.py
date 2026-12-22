# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small 48-layer hybrid backbone: Block AttnRes + GDN/Attention + Dense/Latent MoE."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm.v1.attention.backend import AttentionType

from vllm_omni.model_executor.models.haru.router import BiasedLogitsTopKRouter
from vllm_omni.model_executor.models.zonos3_small.attnres import (
    attnres_bank_store,
    attnres_mix_rms_norm,
    qk_norm_rope,
)
from vllm_omni.model_executor.models.zonos3_small.cute_common import is_cutedsl_sm90_available
from vllm_omni.model_executor.models.zonos3_small.refcomp import rope_table
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig


class Zonos3Attention(nn.Module):
    """Global GQA attention with non-affine QK RMSNorm, per-head temperature scale, and scalar head gate."""

    def __init__(
        self,
        config: Zonos3SmallConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_heads = self.total_num_heads // self.tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qk_norm_eps = config.qk_norm_eps
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.scaling = self.head_dim**-0.5

        total_q_size = self.total_num_heads * self.head_dim
        total_kv_size = self.total_num_kv_heads * self.head_dim
        self.qkvg_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[total_q_size, total_kv_size, total_kv_size, self.total_num_heads],
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkvg_proj",
        )
        self.temperature = nn.Parameter(torch.ones(self.num_heads, dtype=torch.float32))
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.register_buffer(
            "rope_cache",
            rope_table(self.head_dim, self.max_position_embeddings, self.rope_theta),
            persistent=False,
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkvg, _ = self.qkvg_proj(hidden_states)
        q, k, v, gate = qkvg.split([self.q_size, self.kv_size, self.kv_size, self.num_heads], dim=-1)

        q_3d, k_3d = qk_norm_rope(
            q.view(-1, self.num_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            self.temperature,
            self.rope_cache,
            positions,
            eps=self.qk_norm_eps,
        )

        attn_out = self.attn(q_3d.reshape(-1, self.q_size), k_3d.reshape(-1, self.kv_size), v.contiguous())
        attn_out = (attn_out.view(-1, self.num_heads, self.head_dim) * torch.sigmoid(gate).unsqueeze(-1)).reshape(
            -1, self.q_size
        )
        out, _ = self.o_proj(attn_out)
        return out


class Zonos3DenseMLP(nn.Module):
    """Layer-0 dense SwiGLU MLP."""

    def __init__(
        self,
        config: Zonos3SmallConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size, config.intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Zonos3LatentMoE(nn.Module):
    """Latent MoE with fused latent+router projection: ``fc1_router_proj (D->R+E)`` -> ``FusedMoE`` -> ``fc2 (R->D)``.

    The checkpoint's ``gate.norm.weight`` is folded into the router rows of ``fc1_router_proj``
    so each decode step executes a single ``[R+E, D]`` GEMM and multiplies router logits by
    the ``rstd`` scalar already produced in registers by ``attnres_mix_rms_norm``.
    """

    def __init__(
        self,
        config: Zonos3SmallConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.rms_norm_eps = config.rms_norm_eps

        self.fc1_router_proj = ReplicatedLinear(
            input_size=config.hidden_size,
            output_size=config.moe_latent_size + config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.fc1_router_proj",
        )
        self.fc2_latent_proj = ReplicatedLinear(
            input_size=config.moe_latent_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )
        self.register_buffer("expert_bias", torch.zeros(config.num_experts, dtype=torch.float32))

        self.ep_size = get_ep_group().device_group.size()
        tp_size = get_tensor_model_parallel_world_size()
        quant_name = getattr(vllm_config.model_config, "quantization", None)
        self.use_cute_q8 = (
            tp_size == 1
            and self.ep_size == 1
            and quant_name == "int8_per_channel_weight_only"
            and is_cutedsl_sm90_available()
        )
        self.use_cute_nvfp4 = (
            tp_size == 1
            and self.ep_size == 1
            and quant_name == "nvfp4_per_token"
            and config.moe_latent_size == 640
            and config.moe_intermediate_size == 2560
            and config.num_experts == 256
            and config.num_experts_per_tok == 8
            and is_cutedsl_sm90_available()
        )
        if self.use_cute_q8:
            self.register_buffer(
                "cute_w13",
                torch.empty(
                    config.num_experts, 2 * config.moe_intermediate_size, config.moe_latent_size, dtype=torch.int8
                ),
            )
            self.register_buffer(
                "cute_s13",
                torch.empty(config.num_experts, 2 * config.moe_intermediate_size, dtype=torch.float32),
            )
            self.register_buffer(
                "cute_w2",
                torch.empty(config.num_experts, config.moe_latent_size, config.moe_intermediate_size, dtype=torch.int8),
            )
            self.register_buffer(
                "cute_s2",
                torch.empty(config.num_experts, config.moe_latent_size, dtype=torch.float32),
            )
            self.experts: nn.Module | None = None
        elif self.use_cute_nvfp4:
            from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe import (
                HISTORY_EXPERTS,
                NEXT_WEIGHT_WORDS,
                UNIT_BYTES,
                UNITS_PER_EXPERT,
            )

            self.register_buffer(
                "cute_nvfp4_blob",
                torch.empty(config.num_experts, UNITS_PER_EXPERT * UNIT_BYTES, dtype=torch.uint8),
            )
            self.register_buffer(
                "cute_nvfp4_gate_up_scale",
                torch.empty(config.num_experts, dtype=torch.float32),
            )
            self.register_buffer(
                "cute_nvfp4_down_scale",
                torch.empty(config.num_experts, dtype=torch.float32),
            )
            self.register_buffer(
                "cute_nvfp4_history",
                torch.cat(
                    [
                        torch.full((HISTORY_EXPERTS,), -1, dtype=torch.int32),
                        torch.zeros(NEXT_WEIGHT_WORDS, dtype=torch.int32),
                    ]
                ),
            )
            self.experts = None
        else:
            self.experts = FusedMoEFactory(
                num_experts=config.num_experts,
                top_k=config.num_experts_per_tok,
                hidden_size=config.moe_latent_size,
                intermediate_size=config.moe_intermediate_size,
                reduce_results=True,
                renormalize=True,
                quant_config=quant_config,
                prefix=f"{prefix}.experts",
                enable_eplb=vllm_config.parallel_config.enable_eplb,
            )
            if getattr(self.experts, "is_monolithic", False):
                raise ValueError(
                    "Zonos3LatentMoE requires a non-monolithic MoE backend so balancing_biases is honored; "
                    "set `moe_backend: triton` (BF16) or a non-monolithic quantized backend."
                )
            self.experts.router = BiasedLogitsTopKRouter(
                top_k=config.num_experts_per_tok,
                global_num_experts=config.num_experts,
                mlp=self,
                eplb_state=getattr(self.experts.router, "eplb_state", None),
            )

    def forward(self, hidden_states: torch.Tensor, rstd: torch.Tensor | None = None) -> torch.Tensor:
        raw, _ = self.fc1_router_proj(hidden_states)
        router_raw = raw[:, self.latent_size :].float()
        if rstd is None:
            rstd = torch.rsqrt(hidden_states.float().pow(2).mean(dim=-1) + self.rms_norm_eps)
        router_logits = router_raw * rstd[: hidden_states.shape[0], None]
        if self.use_cute_q8:
            from vllm_omni.model_executor.models.zonos3_small.cute_experts import cute_moe_forward

            routed = cute_moe_forward(
                raw,
                router_logits,
                self.expert_bias,
                self.cute_w13,
                self.cute_s13,
                self.cute_w2,
                self.cute_s2,
                self.top_k,
            )
        elif self.use_cute_nvfp4:
            from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe import cute_nvfp4_moe_forward

            routed = cute_nvfp4_moe_forward(
                raw,
                router_logits,
                self.expert_bias,
                self.cute_nvfp4_blob,
                self.cute_nvfp4_gate_up_scale,
                self.cute_nvfp4_down_scale,
                self.cute_nvfp4_history,
                self.top_k,
            )
        else:
            assert self.experts is not None
            latent = raw[:, : self.latent_size].contiguous()
            routed = self.experts(hidden_states=latent, router_logits=router_logits)
        out, _ = self.fc2_latent_proj(routed)
        return out


class Zonos3DecoderLayer(nn.Module):
    """Single Zonos3-Small transformer layer (GDN or Full Attention + Dense or Latent MoE)."""

    def __init__(
        self,
        config: Zonos3SmallConfig,
        vllm_config: VllmConfig,
        layer_idx: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_gdn = config.is_gdn_layer(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.rms_norm_eps = config.rms_norm_eps

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.is_gdn:
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=True,
            )
        else:
            self.self_attn = Zonos3Attention(
                config,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.self_attn",
            )

        if self.is_moe:
            self.mlp: nn.Module = Zonos3LatentMoE(config, vllm_config=vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Zonos3DenseMLP(config, quant_config=vllm_config.quant_config, prefix=f"{prefix}.mlp")

    def forward_mixer(self, positions: torch.Tensor, normed_x: torch.Tensor) -> torch.Tensor:
        if self.is_gdn:
            return self.linear_attn(normed_x)
        return self.self_attn(positions, normed_x)


class Zonos3Backbone(nn.Module):
    """48-layer Zonos3-Small backbone with Block AttnRes cross-block residual mixing."""

    def __init__(self, config: Zonos3SmallConfig, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.layers_per_block = config.layers_per_block
        self.num_blocks = config.num_attnres_blocks
        self.rms_norm_eps = config.rms_norm_eps

        self.depth_queries = nn.Parameter(torch.zeros(config.num_attnres_queries, config.hidden_size))
        self.layers = nn.ModuleList(
            Zonos3DecoderLayer(config, vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            for idx in range(self.num_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        bank: torch.Tensor | None = None,
        bank_logits: torch.Tensor | None = None,
        rstd_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run all 48 layers with cached-logit Block AttnRes mixing; returns final normalized hidden states."""
        n_rows = hidden_states.shape[0]
        if bank is None:
            bank = torch.zeros(
                (n_rows, self.num_blocks, self.hidden_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        else:
            bank = bank[:n_rows]
        if bank_logits is None:
            bank_logits = torch.empty(
                (n_rows, self.num_blocks, self.depth_queries.shape[0]),
                dtype=torch.float32,
                device=hidden_states.device,
            )
        else:
            bank_logits = bank_logits[:n_rows]
        if rstd_buf is None:
            rstd_buf = torch.empty((n_rows,), dtype=torch.float32, device=hidden_states.device)
        else:
            rstd_buf = rstd_buf[:n_rows]

        x = hidden_states
        a_in = torch.empty_like(x)
        f_in = torch.empty_like(x)

        for layer_idx, layer in enumerate(self.layers):
            boundary = self.config.starts_attnres_block(layer_idx)
            if boundary:
                attnres_bank_store(
                    x,
                    bank,
                    bank_logits,
                    self.depth_queries,
                    layer_idx // self.layers_per_block,
                    eps=self.rms_norm_eps,
                )
            attn_blocks = self.config.attnres_bank_before_attn(layer_idx)
            attn_q_idx = 2 * layer_idx
            attnres_mix_rms_norm(
                x,
                bank,
                attn_blocks,
                self.depth_queries[attn_q_idx],
                layer.input_layernorm.weight,
                out=a_in,
                eps=self.rms_norm_eps,
                bank_logits=bank_logits,
                query_idx=attn_q_idx,
            )
            a_out = layer.forward_mixer(positions, a_in)
            h = a_out if boundary else (x + a_out)

            ffn_blocks = self.config.attnres_bank_before_ffn(layer_idx)
            ffn_q_idx = 2 * layer_idx + 1
            attnres_mix_rms_norm(
                h,
                bank,
                ffn_blocks,
                self.depth_queries[ffn_q_idx],
                layer.post_attention_layernorm.weight,
                out=f_in,
                rstd_out=rstd_buf if layer.is_moe else None,
                eps=self.rms_norm_eps,
                bank_logits=bank_logits,
                query_idx=ffn_q_idx,
            )
            f_out = layer.mlp(f_in, rstd_buf) if layer.is_moe else layer.mlp(f_in)
            x = h + f_out

        out = torch.empty_like(x)
        final_q_idx = 2 * self.num_layers
        attnres_mix_rms_norm(
            x,
            bank,
            self.num_blocks,
            self.depth_queries[final_q_idx],
            self.norm.weight,
            out=out,
            eps=self.rms_norm_eps,
            bank_logits=bank_logits,
            query_idx=final_q_idx,
        )
        return out

    def load_backbone_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF ``model.*`` backbone weights into vLLM layers, handling fused/swapped tensors."""
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        loaded: set[str] = set()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        qkv_mapping = {
            ".self_attn.q_proj.": (".self_attn.qkvg_proj.", 0),
            ".self_attn.k_proj.": (".self_attn.qkvg_proj.", 1),
            ".self_attn.v_proj.": (".self_attn.qkvg_proj.", 2),
            ".self_attn.g_proj.": (".self_attn.qkvg_proj.", 3),
        }
        dense_mlp_mapping = {
            ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
            ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
        }
        pending_fc1_router: dict[str, dict[str, torch.Tensor]] = {}

        def _maybe_flush_fc1_router(layer_prefix: str) -> None:
            parts = pending_fc1_router.get(layer_prefix)
            if not parts or len(parts) < 3:
                return
            param_name = f"{layer_prefix}.mlp.fc1_router_proj.weight"
            if param_name in params_dict:
                fc1_w = parts["fc1"]
                gate_w = parts["gate"]
                norm_w = parts["norm"]
                folded = (gate_w.float() * norm_w.float()[None, :]).to(fc1_w.dtype)
                fused = torch.cat((fc1_w, folded), dim=0)
                default_weight_loader(params_dict[param_name], fused)
                loaded.add(param_name)
            del pending_fc1_router[layer_prefix]

        for raw_name, loaded_weight in weights:
            name = raw_name.removeprefix("model.")

            if name.endswith(".mlp.gate.balancing_biases"):
                buf_name = name.replace(".mlp.gate.balancing_biases", ".mlp.expert_bias")
                if buf_name in buffers_dict:
                    buffers_dict[buf_name].copy_(-loaded_weight.float())
                    loaded.add(buf_name)
                continue

            if name.endswith(".mlp.fc1_latent_proj.weight"):
                layer_prefix = name.removesuffix(".mlp.fc1_latent_proj.weight")
                pending_fc1_router.setdefault(layer_prefix, {})["fc1"] = loaded_weight.clone()
                _maybe_flush_fc1_router(layer_prefix)
                continue
            if name.endswith(".mlp.gate.weight"):
                layer_prefix = name.removesuffix(".mlp.gate.weight")
                pending_fc1_router.setdefault(layer_prefix, {})["gate"] = loaded_weight.clone()
                _maybe_flush_fc1_router(layer_prefix)
                continue
            if name.endswith(".mlp.gate.norm.weight"):
                layer_prefix = name.removesuffix(".mlp.gate.norm.weight")
                pending_fc1_router.setdefault(layer_prefix, {})["norm"] = loaded_weight.clone()
                _maybe_flush_fc1_router(layer_prefix)
                continue

            if name.endswith(".self_attn.temperature"):
                if name in params_dict:
                    heads_per_rank = loaded_weight.shape[0] // tp_size
                    shard = loaded_weight[tp_rank * heads_per_rank : (tp_rank + 1) * heads_per_rank]
                    params_dict[name].data.copy_(shard.float())
                    loaded.add(name)
                continue

            if name.endswith(".mlp.experts.gate_up_proj"):
                cute_nvfp4_blob_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.cute_nvfp4_blob")
                if cute_nvfp4_blob_name in buffers_dict:
                    from vllm_omni.model_executor.models.zonos3_small.nvfp4 import quantize_nvfp4
                    from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe import (
                        TILE_BYTES,
                        UNITS_PER_EXPERT,
                        WEIGHT_EXPONENT_SHIFT,
                        nvfp4_moe_workspace,
                        pack_gate_up_tiles,
                        scale_code_table,
                    )
                    from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe_prefill import (
                        nvfp4_moe_prefill_workspace,
                    )

                    blob_buf = buffers_dict[cute_nvfp4_blob_name]
                    scale_buf_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.cute_nvfp4_gate_up_scale")
                    hist_buf_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.cute_nvfp4_history")
                    dev = blob_buf.device
                    table = scale_code_table(dev)
                    gate_up_bytes = UNITS_PER_EXPERT * 2 * TILE_BYTES
                    mult = float(2**WEIGHT_EXPONENT_SHIFT)
                    n_exp = loaded_weight.shape[0]
                    for first in range(0, n_exp, 32):
                        last = min(n_exp, first + 32)
                        packed, bscale, gscale = quantize_nvfp4(loaded_weight[first:last].to(dev))
                        tiles = pack_gate_up_tiles(packed, bscale, table, interleaved_up_gate=False)
                        blob_buf[first:last, :gate_up_bytes].copy_(tiles.reshape(last - first, gate_up_bytes))
                        buffers_dict[scale_buf_name][first:last].copy_(gscale * mult)
                    nvfp4_moe_workspace(dev)
                    nvfp4_moe_prefill_workspace(dev)
                    loaded.add(cute_nvfp4_blob_name)
                    loaded.add(scale_buf_name)
                    loaded.add(hist_buf_name)
                    continue
                cute_w_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.cute_w13")
                if cute_w_name in buffers_dict:
                    cute_s_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.cute_s13")
                    dst_w = buffers_dict[cute_w_name]
                    w_gpu = loaded_weight.to(device=dst_w.device)
                    half = w_gpu.shape[1] // 2
                    gate = w_gpu[:, :half, :]
                    up = w_gpu[:, half:, :]
                    interleaved = torch.stack((up, gate), dim=2).reshape(w_gpu.shape[0], 2 * half, w_gpu.shape[2])
                    w_f32 = interleaved.float()
                    scale = (w_f32.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
                    q_w = (w_f32 / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
                    dst_w.copy_(q_w)
                    buffers_dict[cute_s_name].copy_(scale)
                    del w_gpu, interleaved, w_f32, scale, q_w
                    loaded.add(cute_w_name)
                    loaded.add(cute_s_name)
                    continue
                param_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.experts.routed_experts.w13_weight")
                if param_name not in params_dict:
                    param_name = name.replace(".mlp.experts.gate_up_proj", ".mlp.experts.w13_weight")
                if param_name not in params_dict:
                    raise KeyError(f"Missing MoE w13_weight parameter for checkpoint tensor {raw_name!r}")
                param = params_dict[param_name]
                half = loaded_weight.shape[1] // 2
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                for expert_id in range(loaded_weight.shape[0]):
                    weight_loader(
                        param, loaded_weight[expert_id, :half, :], param_name, shard_id="w1", expert_id=expert_id
                    )
                    weight_loader(
                        param, loaded_weight[expert_id, half:, :], param_name, shard_id="w3", expert_id=expert_id
                    )
                loaded.add(param_name)
                continue

            if name.endswith(".mlp.experts.down_proj"):
                cute_nvfp4_blob_name = name.replace(".mlp.experts.down_proj", ".mlp.cute_nvfp4_blob")
                if cute_nvfp4_blob_name in buffers_dict:
                    from vllm_omni.model_executor.models.zonos3_small.nvfp4 import quantize_nvfp4
                    from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe import (
                        TILE_BYTES,
                        UNITS_PER_EXPERT,
                        WEIGHT_EXPONENT_SHIFT,
                        pack_down_tiles,
                        scale_code_table,
                    )

                    blob_buf = buffers_dict[cute_nvfp4_blob_name]
                    scale_buf_name = name.replace(".mlp.experts.down_proj", ".mlp.cute_nvfp4_down_scale")
                    dev = blob_buf.device
                    table = scale_code_table(dev)
                    gate_up_bytes = UNITS_PER_EXPERT * 2 * TILE_BYTES
                    down_bytes = UNITS_PER_EXPERT * TILE_BYTES
                    mult = float(2**WEIGHT_EXPONENT_SHIFT)
                    n_exp = loaded_weight.shape[0]
                    for first in range(0, n_exp, 32):
                        last = min(n_exp, first + 32)
                        packed, bscale, gscale = quantize_nvfp4(loaded_weight[first:last].to(dev))
                        tiles = pack_down_tiles(packed, bscale, table)
                        blob_buf[first:last, gate_up_bytes:].copy_(tiles.reshape(last - first, down_bytes))
                        buffers_dict[scale_buf_name][first:last].copy_(gscale * mult)
                    loaded.add(cute_nvfp4_blob_name)
                    loaded.add(scale_buf_name)
                    continue
                cute_w_name = name.replace(".mlp.experts.down_proj", ".mlp.cute_w2")
                if cute_w_name in buffers_dict:
                    cute_s_name = name.replace(".mlp.experts.down_proj", ".mlp.cute_s2")
                    dst_w = buffers_dict[cute_w_name]
                    w_f32 = loaded_weight.to(device=dst_w.device, dtype=torch.float32)
                    scale = (w_f32.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
                    q_w = (w_f32 / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
                    dst_w.copy_(q_w)
                    buffers_dict[cute_s_name].copy_(scale)
                    del w_f32, scale, q_w
                    loaded.add(cute_w_name)
                    loaded.add(cute_s_name)
                    continue
                param_name = name.replace(".mlp.experts.down_proj", ".mlp.experts.routed_experts.w2_weight")
                if param_name not in params_dict:
                    param_name = name.replace(".mlp.experts.down_proj", ".mlp.experts.w2_weight")
                if param_name not in params_dict:
                    raise KeyError(f"Missing MoE w2_weight parameter for checkpoint tensor {raw_name!r}")
                param = params_dict[param_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                for expert_id in range(loaded_weight.shape[0]):
                    weight_loader(param, loaded_weight[expert_id], param_name, shard_id="w2", expert_id=expert_id)
                loaded.add(param_name)
                continue

            handled = False
            for src_key, (dst_key, shard_id) in qkv_mapping.items():
                if src_key in name:
                    param_name = name.replace(src_key, dst_key)
                    if param_name in params_dict:
                        param = params_dict[param_name]
                        getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight, shard_id)
                        loaded.add(param_name)
                    handled = True
                    break
            if handled:
                continue

            if ".linear_attn.in_proj_qkv." in name:
                param_name = name.replace(".linear_attn.in_proj_qkv.", ".linear_attn.in_proj_qkvz.")
                if param_name in params_dict:
                    param = params_dict[param_name]
                    wl = getattr(param, "weight_loader", default_weight_loader)
                    key_dim = self.config.linear_num_key_heads * self.config.linear_key_head_dim
                    val_dim = self.config.linear_num_value_heads * self.config.linear_value_head_dim
                    q_w, k_w, v_w = loaded_weight.split([key_dim, key_dim, val_dim], dim=0)
                    wl(param, q_w, 0)
                    wl(param, k_w, 1)
                    wl(param, v_w, 2)
                    loaded.add(param_name)
                continue
            if ".linear_attn.in_proj_z." in name:
                param_name = name.replace(".linear_attn.in_proj_z.", ".linear_attn.in_proj_qkvz.")
                if param_name in params_dict:
                    param = params_dict[param_name]
                    getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight, 3)
                    loaded.add(param_name)
                continue
            if ".linear_attn.in_proj_b." in name:
                param_name = name.replace(".linear_attn.in_proj_b.", ".linear_attn.in_proj_ba.")
                if param_name in params_dict:
                    param = params_dict[param_name]
                    getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight, 0)
                    loaded.add(param_name)
                continue
            if ".linear_attn.in_proj_a." in name:
                param_name = name.replace(".linear_attn.in_proj_a.", ".linear_attn.in_proj_ba.")
                if param_name in params_dict:
                    param = params_dict[param_name]
                    getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight, 1)
                    loaded.add(param_name)
                continue

            for src_key, (dst_key, shard_id) in dense_mlp_mapping.items():
                if src_key in name:
                    param_name = name.replace(src_key, dst_key)
                    if param_name in params_dict:
                        param = params_dict[param_name]
                        getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight, shard_id)
                        loaded.add(param_name)
                    handled = True
                    break
            if handled:
                continue

            if is_pp_missing_parameter(name, self):
                continue
            if name in params_dict:
                param = params_dict[name]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
                loaded.add(name)

        return loaded
