# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small Stage-0 AR model on vLLM Model Runner V2 (audio + text multimodal generation)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsMultiModal
from vllm.model_executor.models.qwen3 import Qwen3MLP
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm.models.kimi_k3.nvidia.ops import attn_res
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from vllm_omni.model_executor.models.haru.router import BiasedLogitsTopKRouter
from vllm_omni.model_executor.models.zonos3_small.audio_tokenizer import (
    Zonos3CodecEncoder,
    resolve_codec_directory,
)
from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    CONTEXT_CODEBOOKS,
    END_TOKEN_ID,
    FRAME_WIDTH,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    TEXT_PAD_TOKEN_ID,
    TEXT_VOCAB_SIZE,
)
from vllm_omni.model_executor.models.zonos3_small.processing import (
    MASK_NAMES,
    Zonos3SmallDummyInputsBuilder,
    Zonos3SmallMultiModalProcessor,
    Zonos3SmallProcessingInfo,
    resample_to_44k,
    text_mask,
)
from vllm_omni.model_executor.models.zonos3_small.reference_encoder import (
    RefcompDequantizer,
    RefcompModule,
    WaveEncoder,
    apply_interleaved_rope,
    load_wave_encoder,
    resolve_wave_encoder_path,
    rope_table,
)
from vllm_omni.model_executor.models.zonos3_small.sampling import (
    compute_audio_step_controls,
    sample_audio_rows,
    sample_text_tokens,
    softcap_logits,
)
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_omni.model_executor.models.zonos3_small.model_state import Zonos3ModelState

logger = init_logger(__name__)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    temperature: torch.Tensor,
    rope_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head query temperature between non-affine RMSNorm and interleaved RoPE."""
    shape = (q.shape[-1],)
    q_norm = F.rms_norm(q.float(), shape, eps=eps) * temperature.abs().view(1, -1, 1)
    k_norm = F.rms_norm(k.float(), shape, eps=eps)
    cos, sin = rope_cache[positions.long()].unsqueeze(1).unbind(-1)
    return apply_interleaved_rope(q_norm, cos, sin).to(q.dtype), apply_interleaved_rope(k_norm, cos, sin).to(k.dtype)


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


class Zonos3LatentMoE(nn.Module):
    """Fuse the latent and router projections, folding gate norm weights into the router at load time."""

    def __init__(
        self,
        config: Zonos3SmallConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        self.latent_size = config.moe_latent_size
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

        enable_eplb = vllm_config.parallel_config.enable_eplb
        router = BiasedLogitsTopKRouter(
            top_k=config.num_experts_per_tok,
            global_num_experts=config.num_experts,
            mlp=self,
            eplb_state=EplbLayerState() if enable_eplb else None,
        )
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=self.latent_size,
            intermediate_size=config.moe_intermediate_size,
            router=router,
            router_logits_dtype=torch.float32,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=enable_eplb,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raw, _ = self.fc1_router_proj(hidden_states)
        rstd = torch.rsqrt(hidden_states.float().square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        router_logits = raw[:, self.latent_size :].float() * rstd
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
        self.is_gdn = config.is_gdn_layer(layer_idx)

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

        if config.is_moe_layer(layer_idx):
            self.mlp: nn.Module = Zonos3LatentMoE(config, vllm_config=vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen3MLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward_mixer(self, positions: torch.Tensor, normed_x: torch.Tensor) -> torch.Tensor:
        if self.is_gdn:
            return self.linear_attn(normed_x)
        return self.self_attn(positions, normed_x)


@torch.library.custom_op("vllm_omni::zonos3_attn_res", mutates_args=())
def _mix_attn_res(
    x: torch.Tensor,
    bank: torch.Tensor,
    scale: torch.Tensor,
    query: torch.Tensor,
    weight: torch.Tensor,
    completed: int,
    eps: float,
) -> torch.Tensor:
    """Keep vLLM's device capability check outside the compiled model graph."""
    if x.is_cuda and x.numel():
        return attn_res(x, None, bank, scale, query, weight, completed, -1, eps, eps)
    sources = torch.cat((bank[:, :completed], x[:, None]), dim=1).float()
    scores = F.rms_norm(sources, (x.shape[-1],), eps=eps) @ query.float()
    mixed = (scores.softmax(dim=1).unsqueeze(-1) * sources).sum(dim=1)
    return F.rms_norm(mixed, (x.shape[-1],), weight.float(), eps=eps).to(x.dtype)


@_mix_attn_res.register_fake
def _mix_attn_res_fake(x: torch.Tensor, *args: object) -> torch.Tensor:
    return torch.empty_like(x)


class Zonos3Backbone(nn.Module):
    """48-layer Zonos3-Small backbone with Block AttnRes cross-block residual mixing."""

    def __init__(self, config: Zonos3SmallConfig, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.depth_queries = nn.Parameter(torch.zeros(config.num_attnres_queries, config.hidden_size))
        self.register_buffer("attnres_scale", torch.ones(config.hidden_size), persistent=False)
        self.layers = nn.ModuleList(
            Zonos3DecoderLayer(config, vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _mix(
        self, x: torch.Tensor, bank: torch.Tensor, completed: int, query_idx: int, norm: nn.RMSNorm
    ) -> torch.Tensor:
        """Mix completed blocks with the current residual using non-affine input normalization."""
        query = self.depth_queries[query_idx]
        eps = self.config.rms_norm_eps
        return _mix_attn_res(x, bank, self.attnres_scale, query, norm.weight, completed, eps)

    def forward(self, positions: torch.Tensor, x: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        bank = bank[: x.shape[0]]
        completed = 0
        for i, layer in enumerate(self.layers):
            boundary = self.config.starts_attnres_block(i)
            normed = self._mix(x, bank, completed, 2 * i, layer.input_layernorm)
            if boundary:
                bank[:, completed].copy_(x)
                completed += 1
            attn = layer.forward_mixer(positions, normed)
            x = attn if boundary else x + attn
            x = x + layer.mlp(self._mix(x, bank, completed, 2 * i + 1, layer.post_attention_layernorm))
        return self._mix(x, bank, completed, -1, self.norm)

    def load_backbone_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF ``model.*`` backbone weights into vLLM layers, handling fused/swapped tensors."""
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        loaded: set[str] = set()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        stacked_mapping = {
            ".self_attn.q_proj.": (".self_attn.qkvg_proj.", 0),
            ".self_attn.k_proj.": (".self_attn.qkvg_proj.", 1),
            ".self_attn.v_proj.": (".self_attn.qkvg_proj.", 2),
            ".self_attn.g_proj.": (".self_attn.qkvg_proj.", 3),
            ".linear_attn.in_proj_qkv.": (".linear_attn.in_proj_qkvz.", (0, 1, 2)),
            ".linear_attn.in_proj_z.": (".linear_attn.in_proj_qkvz.", 3),
            ".linear_attn.in_proj_b.": (".linear_attn.in_proj_ba.", 0),
            ".linear_attn.in_proj_a.": (".linear_attn.in_proj_ba.", 1),
            ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
            ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
        }
        router_parts = {
            "fc1_latent_proj.weight": "fc1",
            "gate.weight": "gate",
            "gate.norm.weight": "norm",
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

            layer_prefix, _, key = name.partition(".mlp.")
            if key in router_parts:
                part = router_parts[key]
                pending_fc1_router.setdefault(layer_prefix, {})[part] = loaded_weight.clone()
                _maybe_flush_fc1_router(layer_prefix)
                continue

            if name.endswith(".self_attn.temperature"):
                if name in params_dict:
                    heads_per_rank = loaded_weight.shape[0] // tp_size
                    shard = loaded_weight[tp_rank * heads_per_rank : (tp_rank + 1) * heads_per_rank]
                    params_dict[name].data.copy_(shard.float())
                    loaded.add(name)
                continue

            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                prefix, projection = name.rsplit(".", 1)
                experts = self.get_submodule(prefix)
                param_names = set(experts.load_weights([(projection, loaded_weight)]))
                if not param_names:
                    raise KeyError(f"Missing MoE parameters for checkpoint tensor {raw_name!r}")
                loaded.update(f"{prefix}.{key}" for key in param_names)
                continue

            handled = False
            for src_key, (dst_key, shard_id) in stacked_mapping.items():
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


class Zonos3Buffers:
    """Fixed-address device buffers for CUDA-graph-safe MRv2 execution."""

    def __init__(
        self,
        *,
        max_num_tokens: int,
        max_num_seqs: int,
        num_attnres_blocks: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.max_num_tokens = max_num_tokens
        self.max_num_seqs = max_num_seqs
        self.dummy_slot = max_num_seqs

        self.attnres_bank = torch.zeros((max_num_tokens, num_attnres_blocks, hidden_size), dtype=dtype, device=device)
        self.token_rows = torch.full(
            (max_num_tokens, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.int64, device=device
        )
        self.token_rows[:, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
        self.token_slots = torch.full((max_num_tokens,), self.dummy_slot, dtype=torch.int64, device=device)
        self.token_from_slot = torch.ones(max_num_tokens, dtype=torch.bool, device=device)
        self.override_embeds = torch.zeros((max_num_tokens, hidden_size), dtype=dtype, device=device)
        self.override_mask = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)

        self.sample_rows = torch.zeros(max_num_seqs, dtype=torch.int64, device=device)
        self.sample_valid = torch.zeros(max_num_seqs, dtype=torch.bool, device=device)
        self.sample_is_audio = torch.ones(max_num_seqs, dtype=torch.bool, device=device)
        self.sample_slots = torch.full((max_num_seqs,), self.dummy_slot, dtype=torch.int64, device=device)
        self.sample_text_mask_id = torch.zeros(max_num_seqs, dtype=torch.int64, device=device)
        self.sampled_text = torch.full((max_num_seqs,), TEXT_PAD_TOKEN_ID, dtype=torch.int64, device=device)
        self.sampled_finished = torch.zeros(max_num_seqs, dtype=torch.bool, device=device)
        self.emitted_audio_frame = torch.full((max_num_seqs, NUM_CODEBOOKS), -1, dtype=torch.int16, device=device)

        self.slot_rows = torch.full(
            (max_num_seqs + 1, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.int64, device=device
        )
        self.slot_rows[:, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
        self.slot_temperature = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)
        self.slot_top_k = torch.full((max_num_seqs + 1,), -1, dtype=torch.int64, device=device)
        self.slot_top_p = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)
        self.slot_seed = torch.zeros(max_num_seqs + 1, dtype=torch.int64, device=device)
        self.slot_step = torch.zeros(max_num_seqs + 1, dtype=torch.int64, device=device)
        self.slot_span_end = torch.full((max_num_seqs + 1,), -1, dtype=torch.int64, device=device)
        self.slot_max_steps = torch.full((max_num_seqs + 1,), 9000, dtype=torch.int64, device=device)
        self.slot_stop_token = torch.full((max_num_seqs + 1,), END_TOKEN_ID, dtype=torch.int64, device=device)
        self.slot_finished = torch.zeros(max_num_seqs + 1, dtype=torch.bool, device=device)
        self.slot_shear_ring = torch.zeros(
            (max_num_seqs + 1, NUM_CODEBOOKS, NUM_CODEBOOKS), dtype=torch.int16, device=device
        )
        self.slot_prefix_force = torch.full(
            (max_num_seqs + 1, NUM_CODEBOOKS - 1, NUM_CODEBOOKS), -1, dtype=torch.int64, device=device
        )
        self.slot_has_prefix = torch.zeros((max_num_seqs + 1,), dtype=torch.bool, device=device)
        self.cb_range = torch.arange(NUM_CODEBOOKS, dtype=torch.int64, device=device)

        self.text_masks = torch.stack([text_mask(name) for name in MASK_NAMES]).to(device=device)


@MULTIMODAL_REGISTRY.register_processor(
    Zonos3SmallMultiModalProcessor,
    info=Zonos3SmallProcessingInfo,
    dummy_inputs=Zonos3SmallDummyInputsBuilder,
)
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Zonos3SmallForConditionalGeneration(nn.Module, HasInnerState, IsHybrid, SupportsMultiModal):
    """Zonos3-Small Stage-0 AR model supporting TTS, voice cloning, ASR, translation, chat, and sound generation."""

    have_multimodal_outputs = True
    mrv2_forward_returns_tensor = True
    omni_pooler_payload_include_hidden = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        if not isinstance(config, Zonos3SmallConfig):
            config = Zonos3SmallConfig(**config.to_dict())
        self.config: Zonos3SmallConfig = config

        self.embed_audio_tokens = nn.Embedding(CONTEXT_CODEBOOKS * config.audio_vocab_size, config.hidden_size)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model = Zonos3Backbone(config, vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model")
        self.refcomp = RefcompModule(config)

        self.lm_head = nn.Linear(config.hidden_size, NUM_CODEBOOKS * AUDIO_VOCAB_SIZE, bias=False)
        self.text_lm_head = nn.Linear(config.hidden_size, TEXT_VOCAB_SIZE, bias=False)

        self._codec_encoder: Zonos3CodecEncoder | None = None
        self._wave_encoder: WaveEncoder | None = None
        self.step_buffers: Zonos3Buffers | None = None
        self._sample_audio_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._sample_graph_pool: tuple[int, int] | None = None

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def ensure_buffers(self, device: torch.device) -> Zonos3Buffers:
        if self.step_buffers is None or self.step_buffers.attnres_bank.device != device:
            sched = self.vllm_config.scheduler_config
            max_tokens = int(getattr(sched, "max_num_batched_tokens", 4096) or 4096)
            max_seqs = int(getattr(sched, "max_num_seqs", 64) or 64)
            model_dtype = self.vllm_config.model_config.dtype
            if not isinstance(model_dtype, torch.dtype):
                model_dtype = torch.bfloat16
            self.step_buffers = Zonos3Buffers(
                max_num_tokens=max_tokens,
                max_num_seqs=max_seqs,
                num_attnres_blocks=self.config.num_attnres_blocks,
                hidden_size=self.config.hidden_size,
                dtype=model_dtype,
                device=device,
            )
        return self.step_buffers

    def create_mrv2_model_state(
        self,
        vllm_config: VllmConfig,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> Zonos3ModelState:
        from vllm_omni.model_executor.models.zonos3_small.model_state import Zonos3ModelState

        self.ensure_buffers(device)
        return Zonos3ModelState(vllm_config, self, encoder_cache, device)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: object = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.embed_tokens(input_ids)

    def embed_multimodal(self, **kwargs: object) -> list[torch.Tensor]:
        """Encode multimodal audio waveforms into compressed ``refcomp`` embeddings."""
        raw_wavs = kwargs.get("audio_wavs")
        raw_lens = kwargs.get("audio_num_samples")
        if raw_wavs is None:
            return []
        if isinstance(raw_wavs, torch.Tensor) and raw_wavs.ndim == 2:
            wav_list: list[object] = list(raw_wavs.unbind(0))
        elif isinstance(raw_wavs, (list, tuple)):
            wav_list = list(raw_wavs)
        else:
            wav_list = [raw_wavs]
        len_list = (
            raw_lens.tolist()
            if isinstance(raw_lens, torch.Tensor)
            else (list(raw_lens) if isinstance(raw_lens, (list, tuple)) else [None] * len(wav_list))
        )
        embeds_out: list[torch.Tensor] = []
        x_user = self.config.refcomp_x_user
        for wav_obj, n_samp in zip(wav_list, len_list, strict=True):
            if not isinstance(wav_obj, torch.Tensor):
                continue
            wav = wav_obj.reshape(-1)
            if isinstance(n_samp, int) and n_samp > 0:
                wav = wav[:n_samp]
            ctx = self.encode_waveform(wav, SAMPLE_RATE_HZ, for_context=True)
            embeds_out.append(self.refcomp.encode_segments([(ctx, x_user)]))
        return embeds_out

    def embed_rows(
        self,
        rows: torch.Tensor,
        override_embeds: torch.Tensor | None = None,
        override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed ``rows [N, 11]`` (audio0 + audio1 + text), apply refcomp overrides, and RMSNorm."""
        a0_ids = rows[:, 0]
        a1_ids = rows[:, 1] + AUDIO_VOCAB_SIZE
        text_ids = rows[:, NUM_CODEBOOKS]
        h = self.embed_audio_tokens(a0_ids) + self.embed_audio_tokens(a1_ids) + self.embed_tokens(text_ids)
        if override_embeds is not None and override_mask is not None:
            h = torch.where(override_mask[:, None], override_embeds.to(h.dtype), h)
        if self.config.embedding_norm:
            h = F.rms_norm(h, (self.config.hidden_size,), eps=self.config.rms_norm_eps)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del input_ids, intermediate_tensors, inputs_embeds
        n_tokens = positions.shape[0]
        buf = self.ensure_buffers(positions.device)

        slots = buf.token_slots[:n_tokens]
        from_slot = buf.token_from_slot[:n_tokens]
        rows = torch.where(from_slot[:, None], buf.slot_rows[slots], buf.token_rows[:n_tokens])
        x = self.embed_rows(rows, buf.override_embeds[:n_tokens], buf.override_mask[:n_tokens])

        return self.model(positions, x, buf.attnres_bank)

    @staticmethod
    def _compute_audio_step_controls(
        buf: Zonos3Buffers,
        s_slots: torch.Tensor,
        steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(cb, cur_end, force_codes, allow_eoa)`` honoring continuation prefix tails."""
        cur_end = buf.slot_span_end[s_slots]
        cb, force_codes, allow_eoa = compute_audio_step_controls(
            buf.cb_range,
            steps,
            cur_end,
            buf.slot_max_steps[s_slots],
            buf.slot_has_prefix[s_slots],
            buf.slot_prefix_force[s_slots],
        )
        return cb, cur_end, force_codes, allow_eoa

    @torch.no_grad()
    def sample_step_on_gpu(
        self,
        hidden: torch.Tensor,
        num_reqs: int,
        *,
        has_audio: bool,
        has_text: bool,
        use_gumbel: bool,
    ) -> None:
        """Run active output head(s), GPU AudioSpan un-shearing, and feedback row update without host sync."""
        n_tokens = hidden.shape[0]
        n_sample = min(num_reqs, n_tokens)
        if n_sample <= 0:
            return
        buf = self.ensure_buffers(hidden.device)
        sample_rows = buf.sample_rows[:n_sample].clamp(max=max(0, n_tokens - 1))
        sample_h = hidden[sample_rows]

        if has_audio and not has_text and use_gumbel and hidden.is_cuda and 1 <= n_sample <= 32:
            entry = self._sample_audio_graphs.get(n_sample)
            if entry is None:
                if self._sample_graph_pool is None:
                    self._sample_graph_pool = torch.cuda.graph_pool_handle()
                static_h = torch.zeros_like(sample_h)
                saved_slots = buf.sample_slots[:n_sample].clone()
                saved_valid = buf.sample_valid[:n_sample].clone()
                buf.sample_slots[:n_sample].fill_(buf.dummy_slot)
                buf.sample_valid[:n_sample].zero_()
                self._sample_step(buf, static_h, has_audio=True, has_text=False, use_gumbel=True)
                torch.accelerator.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._sample_graph_pool):
                    self._sample_step(buf, static_h, has_audio=True, has_text=False, use_gumbel=True)
                buf.sample_slots[:n_sample].copy_(saved_slots)
                buf.sample_valid[:n_sample].copy_(saved_valid)
                entry = (g, static_h)
                self._sample_audio_graphs[n_sample] = entry
            g, static_h = entry
            static_h.copy_(sample_h)
            g.replay()
            return

        self._sample_step(buf, sample_h, has_audio=has_audio, has_text=has_text, use_gumbel=use_gumbel)

    def _sample_step(
        self,
        buf: Zonos3Buffers,
        sample_h: torch.Tensor,
        *,
        has_audio: bool,
        has_text: bool,
        use_gumbel: bool,
    ) -> None:
        """Sample and advance the same request buffers in eager execution and CUDA graph replay."""
        n_sample = sample_h.shape[0]
        s_slots = buf.sample_slots[:n_sample]

        temp = buf.slot_temperature[s_slots]
        top_k = buf.slot_top_k[s_slots]
        top_p = buf.slot_top_p[s_slots]
        seeds = buf.slot_seed[s_slots]
        steps = buf.slot_step[s_slots]

        is_audio = buf.sample_is_audio[:n_sample]
        valid = buf.sample_valid[:n_sample]
        already_fin = buf.slot_finished[s_slots]
        active = valid & (~already_fin)
        next_step = steps + active.to(torch.long)

        next_row = torch.full((n_sample, FRAME_WIDTH), TEXT_PAD_TOKEN_ID, dtype=torch.long, device=sample_h.device)
        if has_audio:
            active_audio = active & is_audio if has_text else active
            cb, cur_end, force_codes, allow_eoa = self._compute_audio_step_controls(buf, s_slots, steps)

            audio_codes = sample_audio_rows(
                sample_h,
                self.lm_head.weight,
                force_codes=force_codes,
                allow_eoa=allow_eoa,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                step_counters=steps,
                softcap=self.config.final_logit_softcapping,
                use_gumbel=use_gumbel,
            )

            is_eoa = audio_codes == AUDIO_EOS_TOKEN_ID
            any_eoa = is_eoa.any(dim=-1)
            c_max = torch.where(is_eoa, cb, -1).max(dim=-1).values
            new_end = (steps - c_max).clamp(min=0)
            upd_end = torch.where(active_audio & (cur_end < 0) & any_eoa, new_end, cur_end)
            buf.slot_span_end[s_slots] = upd_end

            write_row = steps % NUM_CODEBOOKS
            cur_ring = buf.slot_shear_ring[s_slots, write_row]
            buf.slot_shear_ring[s_slots, write_row] = torch.where(
                active[:, None], audio_codes.to(torch.int16), cur_ring
            )
            frame_idx = steps - (NUM_CODEBOOKS - 1)
            emit_frame = active_audio & (frame_idx >= 0) & ((upd_end < 0) | (frame_idx < upd_end))
            ring_rows = (frame_idx[:, None] + cb) % NUM_CODEBOOKS
            unsheared = buf.slot_shear_ring[s_slots[:, None], ring_rows, cb]
            sentinel = torch.full_like(unsheared, -1)
            buf.emitted_audio_frame[:n_sample].copy_(torch.where(emit_frame[:, None], unsheared, sentinel))
            audio_done = (upd_end >= 0) & (next_step > upd_end + (NUM_CODEBOOKS - 1))
            next_row[:, :NUM_CODEBOOKS] = audio_codes
        else:
            buf.emitted_audio_frame[:n_sample].fill_(-1)
            audio_done = torch.zeros((n_sample,), dtype=torch.bool, device=sample_h.device)

        if has_text:
            allowed_text = buf.text_masks[buf.sample_text_mask_id[:n_sample]]
            text_toks = sample_text_tokens(
                sample_h,
                self.text_lm_head.weight,
                allowed_mask=allowed_text,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                step_counters=steps,
                softcap=self.config.final_logit_softcapping,
                use_gumbel=use_gumbel,
            )
            buf.sampled_text[:n_sample].copy_(text_toks)
            text_done = (text_toks == buf.slot_stop_token[s_slots]) | (next_step >= buf.slot_max_steps[s_slots])
            next_text_row = torch.full(
                (n_sample, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.long, device=sample_h.device
            )
            next_text_row[:, NUM_CODEBOOKS] = text_toks
            next_row = torch.where(is_audio[:, None], next_row, next_text_row)
            step_done = torch.where(is_audio, audio_done, text_done)
        else:
            step_done = audio_done

        new_fin = already_fin | (active & step_done)
        buf.slot_finished[s_slots] = new_fin
        buf.sampled_finished[:n_sample].copy_(new_fin)

        existing = buf.slot_rows[s_slots]
        buf.slot_rows[s_slots] = torch.where(active[:, None], next_row, existing)
        buf.slot_step[s_slots] = next_step

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute softcapped text logits for standard vLLM text-only / compatibility paths."""
        return softcap_logits(self.text_lm_head(hidden_states), self.config.final_logit_softcapping)

    def encode_waveform(self, waveform: torch.Tensor, sample_rate: int, *, for_context: bool) -> torch.Tensor:
        """Use wave latents for context when available. Continuation always needs ZAC-1 codes."""
        wav = resample_to_44k(waveform, sample_rate)
        if for_context and self._wave_encoder is not None:
            return self._wave_encoder.encode(wav)
        if self._codec_encoder is None:
            raise RuntimeError("ZAC-1 codec encoder is not loaded; set ZONOS3_CODEC_PATH or pass ref_audio_codes.")
        return self._codec_encoder.encode_waveform(wav)

    def attach_wave_encoder(self) -> None:
        """Load the checkpoint's trained wave encoder when named by ``config.wave_encoder``."""
        wave_file = self.config.wave_encoder
        if not wave_file:
            return
        revision = getattr(self.vllm_config.model_config, "revision", None)
        path = resolve_wave_encoder_path(self.vllm_config.model_config.model, wave_file, revision=revision)
        if path is None:
            raise FileNotFoundError(
                f"Checkpoint config specifies wave_encoder={wave_file!r}, which was not found in "
                f"{self.vllm_config.model_config.model!r}"
            )
        device = self.embed_tokens.weight.device
        self._wave_encoder = load_wave_encoder(path, device)

    def attach_codec_components(self, codec_dir: str | None = None) -> None:
        """Attach ``RefcompDequantizer`` (and optional ``Zonos3CodecEncoder``) from ZAC-1 codec weights."""
        resolved = resolve_codec_directory(
            self.vllm_config.model_config.model,
            explicit_codec_path=codec_dir or self.config.codec_path,
            audio_tokenizer_name_or_path=self.config.audio_tokenizer_name_or_path,
        )
        if resolved is None:
            logger.warning("ZAC-1 codec directory not found; reference audio dequantizer unavailable until attached.")
            return
        device = self.embed_tokens.weight.device
        try:
            self.refcomp.dequantizer = RefcompDequantizer.from_artifact(resolved, device=device)
            logger.info("Attached Zonos3 RefcompDequantizer from %s", resolved)
        except FileNotFoundError:
            logger.debug("No codec_decoder.safetensors in %s; skipping dequantizer attach", resolved)
        try:
            self._codec_encoder = Zonos3CodecEncoder.from_artifact(resolved, device=device)
            logger.info("Attached Zonos3CodecEncoder from %s", resolved)
        except FileNotFoundError:
            logger.debug("No codec_encoder.safetensors in %s; raw waveform encoding disabled", resolved)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        heads = {
            "model.embeddings.embed_audio_tokens.weight": "embed_audio_tokens.weight",
            "model.embeddings.embed_tokens.weight": "embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "text_lm_head.weight": "text_lm_head.weight",
        }
        refcomp_params = dict(self.refcomp.named_parameters())

        def backbone_weights() -> Iterable[tuple[str, torch.Tensor]]:
            # Let MoE loaders quantize and release each layer as the checkpoint streams in.
            for name, tensor in weights:
                if name in heads:
                    param_name = heads[name]
                    default_weight_loader(self.get_parameter(param_name), tensor)
                    loaded.add(param_name)
                elif name.startswith("model.refcomp_"):
                    sub_name = name.removeprefix("model.")
                    if sub_name in refcomp_params:
                        default_weight_loader(refcomp_params[sub_name], tensor)
                        loaded.add(f"refcomp.{sub_name}")
                else:
                    yield name, tensor

        loaded.update(f"model.{key}" for key in self.model.load_backbone_weights(backbone_weights()))

        self.attach_wave_encoder()
        self.attach_codec_components()
        for name, module in (
            ("_wave_encoder", self._wave_encoder),
            ("refcomp.dequantizer", self.refcomp.dequantizer),
            ("_codec_encoder", self._codec_encoder),
        ):
            if module is not None:
                loaded.update(f"{name}.{key}" for key in module.state_dict())
        return loaded
