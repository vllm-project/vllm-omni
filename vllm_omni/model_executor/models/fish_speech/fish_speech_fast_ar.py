# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fast AR (audio_decoder) for Fish Speech S2 Pro.

4-layer transformer that predicts residual codebook codes (1..num_codebooks-1)
autoregressively after each Slow AR step.  Analogous to Qwen3 TTS's
CodePredictor but with its own embedding table, RoPE, and output head.

Uses a tiny per-call KV cache: each AR step forwards one codebook token while
reusing the previous Fast AR keys/values.

Optimisations:
  - Pre-allocated projection / embedding buffer
  - Pre-allocated position_ids
  - Pre-allocated per-layer KV cache for the short codebook loop
  - Inline sampling
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm.triton_utils import HAS_TRITON

from vllm_omni.model_executor.models.common.qwen3_config import stage_options
from vllm_omni.platforms import current_omni_platform

from .configuration_fish_speech import FishSpeechFastARConfig, FishSpeechSlowARConfig

if TYPE_CHECKING:
    from .fused_fast_ar import FusedFastAR

logger = init_logger(__name__)


def _is_nvidia_gpu(device: torch.device) -> bool:
    return current_omni_platform.is_cuda() and device.type == "cuda"


def _fused_fast_ar_requested(vllm_config: VllmConfig) -> bool:
    """Read ``fish_speech_fused_fast_ar`` from the stage's connector ``extra`` or ``additional_config``."""
    options = stage_options(
        getattr(vllm_config.model_config, "stage_connector_config", None),
        getattr(vllm_config, "additional_config", None),
    )
    value = options.get("fish_speech_fused_fast_ar", False)
    if not isinstance(value, bool):
        raise ValueError(f"fish_speech_fused_fast_ar must be true or false, got {value!r}")
    return value


# ===================================================================
#  Standalone Fast AR Layers (no vLLM paged attention)
# ===================================================================


class _FastARAttention(nn.Module):
    """Multi-head attention using F.scaled_dot_product_attention (SDPA).

    Supports fused QKV, RoPE, optional q/k normalization, native GQA, and a
    small one-token decode path for the residual codebook loop.
    Input: [B, seq_len, hidden_size].
    """

    def __init__(self, config: FishSpeechFastARConfig, *, prefix: str = "") -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self._use_gqa = self.num_kv_heads != self.num_heads

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.num_heads,
            total_num_kv_heads=self.num_kv_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=True,
        )
        self.o_proj = RowParallelLinear(
            input_size=self.num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            prefix=f"{prefix}.o_proj",
            disable_tp=True,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,  # Fish Speech uses interleaved (GPT-J) RoPE
            rope_parameters={"rope_theta": config.rope_theta, "rope_type": "default"},
        )
        # Fish Speech Fast AR typically has attention_qk_norm=false.
        if config.attention_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        qkv, _ = self.qkv_proj(hidden_states.reshape(bsz * seq_len, -1))
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.q_norm is not None:
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(q.shape)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(k.shape)

        q, k = self.rotary_emb(position_ids.reshape(-1), q, k)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=self.scaling,
            is_causal=True,
            enable_gqa=self._use_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz * seq_len, -1)
        output, _ = self.o_proj(attn_out)
        return output.view(bsz, seq_len, -1)

    def forward_one(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_pos: int,
    ) -> torch.Tensor:
        bsz = int(hidden_states.shape[0])

        qkv, _ = self.qkv_proj(hidden_states.reshape(bsz, -1))
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.q_norm is not None:
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(q.shape)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(k.shape)

        q, k = self.rotary_emb(position_ids.reshape(-1), q, k)

        q = q.view(bsz, self.num_heads, self.head_dim).unsqueeze(2)
        k = k.view(bsz, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, self.num_kv_heads, self.head_dim)
        k_cache[:bsz, :, cache_pos, :] = k
        v_cache[:bsz, :, cache_pos, :] = v

        attn_out = F.scaled_dot_product_attention(
            q,
            k_cache[:bsz, :, : cache_pos + 1, :],
            v_cache[:bsz, :, : cache_pos + 1, :],
            scale=self.scaling,
            is_causal=False,
            enable_gqa=self._use_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, -1)
        output, _ = self.o_proj(attn_out)
        return output


class _FastARMLP(nn.Module):
    """SiLU-gated MLP, matching Qwen3/LLaMA MLP structure."""

    def __init__(self, config: FishSpeechFastARConfig, *, prefix: str = "") -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size] * 2,
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            disable_tp=True,
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            prefix=f"{prefix}.down_proj",
            disable_tp=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = F.silu(gate) * up
        x, _ = self.down_proj(x)
        return x


class _FastARDecoderLayer(nn.Module):
    """Transformer decoder layer for Fast AR.

    The batched ``forward`` runs SDPA over the full sequence and is cache-free,
    while ``forward_one`` decodes a single step using a per-call KV cache.
    """

    def __init__(self, config: FishSpeechFastARConfig, *, prefix: str = "") -> None:
        super().__init__()
        self.self_attn = _FastARAttention(config, prefix=f"{prefix}.self_attn")
        self.mlp = _FastARMLP(config, prefix=f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    def forward_one(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_pos: int,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_one(hidden_states, position_ids, k_cache, v_cache, cache_pos)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ===================================================================
#  Fast AR Transformer Model
# ===================================================================


class FishSpeechFastARModel(nn.Module):
    """4-layer transformer for residual codebook prediction (re-prefill)."""

    def __init__(self, config: FishSpeechFastARConfig, *, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [_FastARDecoderLayer(config, prefix=f"{prefix}.layers.{i}") for i in range(config.num_hidden_layers)]
        )
        # NOTE: final norm is handled by FishSpeechFastAR.fast_norm (one norm weight
        # in checkpoint: audio_decoder.norm.weight → fast_ar.fast_norm.weight).

    def forward(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids)
        return hidden_states

    def forward_one(
        self,
        input_embed: torch.Tensor,
        position_ids: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        cache_pos: int,
    ) -> torch.Tensor:
        hidden_states = input_embed
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer.forward_one(
                hidden_states,
                position_ids,
                k_caches[layer_idx],
                v_caches[layer_idx],
                cache_pos,
            )
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped.endswith(".bias") and mapped not in params_dict:
                    continue
                if is_pp_missing_parameter(mapped, self):
                    continue
                if mapped.endswith("scale"):
                    mapped = maybe_remap_kv_scale_name(mapped, params_dict)
                    if mapped is None:
                        continue
                param = params_dict.get(mapped)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(mapped)
                break
            else:
                mapped = maybe_remap_kv_scale_name(name, params_dict)
                if mapped is None:
                    continue
                if name.endswith(".bias") and mapped not in params_dict:
                    continue
                if is_pp_missing_parameter(mapped, self):
                    continue
                param = params_dict.get(mapped)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(mapped)
        return loaded_params


# ===================================================================
#  Fast AR Wrapper (optimised re-prefill + torch.compile)
# ===================================================================


class FishSpeechFastAR(nn.Module):
    """vLLM-native Fast AR for Fish Speech (residual codebooks).

    Decode approach: each residual-codebook step forwards one token through
    the 4-layer transformer with a per-call KV cache.

    Optimisations over baseline:
      1. Pre-allocated embedding buffer [B, max_seq, H].
      2. Pre-allocated position_ids.
      3. Per-call KV cache for the short residual-codebook loop.
      4. Inline sampling.
    """

    _fused_requested = False
    _fused: FusedFastAR | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: FishSpeechFastARConfig,
        slow_ar_config: FishSpeechSlowARConfig,
        prefix: str = "fast_ar",
    ) -> None:
        super().__init__()
        self._vllm_config = vllm_config
        self.config = config
        self.slow_ar_config = slow_ar_config

        self.model = FishSpeechFastARModel(config, prefix=f"{prefix}.model")

        # Codebook embeddings for Fast AR (separate from Slow AR's codebook_embeddings).
        self.fast_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)

        # Output projection for residual codes.
        self.fast_output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Layer norm for Fast AR output.
        self.fast_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Projection from Slow AR hidden dim → Fast AR hidden dim.
        # s2-pro has same dim for both (2560) and no fast_project_in in checkpoint,
        # so use identity when dims match.
        if slow_ar_config.hidden_size != config.hidden_size:
            self.fast_project_in = nn.Linear(slow_ar_config.hidden_size, config.hidden_size, bias=True)
        else:
            self.fast_project_in = nn.Identity()

        self._num_codebooks = config.num_codebooks
        self._fast_dim = config.hidden_size

        # Pre-allocated buffers (lazily initialised on first forward).
        self._embed_buf: torch.Tensor | None = None
        self._pos_ids: torch.Tensor | None = None
        self._k_cache: torch.Tensor | None = None
        self._v_cache: torch.Tensor | None = None
        self._compiled_model_fwd: object | None = None
        self._compile_attempted = False
        self._compile_failed = False
        self._disable_compile_for_graph = False
        self._fused_requested = _fused_fast_ar_requested(vllm_config)
        self._fused_skip_logged: set[str] = set()

    def _fused_skip_reason(self) -> str | None:
        weight = self.fast_embeddings.weight
        if not _is_nvidia_gpu(weight.device):
            return "not an NVIDIA CUDA GPU"
        if not HAS_TRITON:
            return "Triton is not available"
        if weight.dtype != torch.bfloat16:
            return "weights are not BF16"
        if self.config.attention_qk_norm:
            return "attention has q/k norm"
        if not isinstance(self.fast_project_in, nn.Identity):
            return "Slow AR and Fast AR widths differ"
        return None

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Build the fused path after the first load and refresh its weights in place after every reload."""
        if not self._fused_requested:
            return
        if self._fused is not None:
            self._fused.refresh_weights(self)
            return
        reason = self._fused_skip_reason()
        if reason is not None:
            self._log_fused_skip(reason)
            return
        from .fused_fast_ar import FusedFastAR

        max_batch = int(self._vllm_config.scheduler_config.max_num_seqs)
        fused = FusedFastAR(self, max_batch)
        fused.warmup((1, 2, 15, 16, max_batch - 1, max_batch))
        self._fused = fused
        logger.info("Fish Speech Fast AR fused path enabled (capacity %d)", max_batch)

    def _log_fused_skip(self, reason: str) -> None:
        if reason not in self._fused_skip_logged:
            self._fused_skip_logged.add(reason)
            logger.warning("Fish Speech Fast AR fused path not used: %s", reason)

    def _ensure_buffers(self, bsz: int, device: torch.device, dtype: torch.dtype) -> None:
        max_seq = self._num_codebooks + 1  # hidden_state + num_codebooks codes
        if (
            self._embed_buf is not None
            and self._pos_ids is not None
            and self._k_cache is not None
            and self._v_cache is not None
            and self._embed_buf.shape[0] >= bsz
            and self._embed_buf.device == device
            and self._embed_buf.dtype == dtype
            and self._pos_ids.shape[0] >= bsz
            and self._pos_ids.shape[1] == max_seq
            and self._pos_ids.device == device
            and self._k_cache.shape[1] >= bsz
            and self._k_cache.device == device
            and self._k_cache.dtype == dtype
        ):
            return
        self._embed_buf = torch.zeros(bsz, max_seq, self._fast_dim, dtype=dtype, device=device)
        self._pos_ids = torch.arange(max_seq, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
        num_layers = self.config.num_hidden_layers
        num_kv_heads = self.config.num_key_value_heads
        head_dim = self.config.head_dim
        self._k_cache = torch.empty(num_layers, bsz, num_kv_heads, max_seq, head_dim, dtype=dtype, device=device)
        self._v_cache = torch.empty_like(self._k_cache)

    def _setup_compile(self) -> None:
        if self._compile_attempted:
            return
        self._compile_attempted = True
        if self._disable_compile_for_graph:
            try:
                self._compiled_model_fwd = torch.compile(
                    self.model.forward,
                    dynamic=True,
                    options={"epilogue_fusion": False},
                )
            except Exception as exc:
                logger.warning("Fast AR torch.compile (graph mode) failed: %s", exc)
                self._compiled_model_fwd = self.model.forward
            return
        try:
            self._compiled_model_fwd = torch.compile(
                self.model.forward,
                mode="default",
                dynamic=True,
                fullgraph=False,
            )
        except Exception as exc:
            self._compile_failed = True
            logger.warning("Failed to enable torch.compile for Fish Speech Fast AR: %s", exc)
            self._compiled_model_fwd = self.model.forward
        else:
            logger.info("Enabled torch.compile for Fish Speech Fast AR forward (mode=default)")

    @torch.inference_mode()
    def warmup_compile(
        self,
        device: torch.device,
        dtype: torch.dtype,
        batch_sizes: tuple[int, ...] = (1,),
    ) -> None:
        self._setup_compile()
        if self._compiled_model_fwd is self.model.forward or self._compile_failed:
            return
        for batch_size in batch_sizes:
            hidden = torch.zeros((batch_size, self.slow_ar_config.hidden_size), device=device, dtype=dtype)
            semantic = torch.full(
                (batch_size,),
                self.slow_ar_config.semantic_begin_id,
                device=device,
                dtype=torch.long,
            )
            self(hidden, semantic, do_sample=False)
        torch.accelerator.synchronize(device)

    @torch.inference_mode()
    def _run_model_one(self, input_embed: torch.Tensor, step_pos_ids: torch.Tensor, cache_pos: int) -> torch.Tensor:
        assert self._k_cache is not None
        assert self._v_cache is not None
        return self.model.forward_one(input_embed, step_pos_ids, self._k_cache, self._v_cache, cache_pos)

    @torch.inference_mode()
    def forward(
        self,
        slow_ar_hidden: torch.Tensor,
        semantic_token_id: torch.Tensor,
        *,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_k: int = 30,
        top_p: float = 0.9,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        generators: Sequence[torch.Generator | None] | None = None,
    ) -> torch.Tensor:
        """Predict residual codebook codes 0..num_codebooks-1 autoregressively.

        Args:
            slow_ar_hidden: [B, hidden_size] last hidden state from Slow AR.
            semantic_token_id: [B] or [B, 1] sampled semantic token IDs (in vocab space).
            generators: one generator per row, for the fused Fast AR only.

        Returns:
            all_codes: [B, num_codebooks] codes for codebooks 0..num_codebooks-1.
                       Code 0 is the semantic code (token - semantic_begin_id).
        """
        bsz = int(slow_ar_hidden.shape[0])
        num_cb = self._num_codebooks
        device = slow_ar_hidden.device
        dtype = slow_ar_hidden.dtype

        semantic_begin = self.slow_ar_config.semantic_begin_id
        semantic_end = self.slow_ar_config.semantic_end_id
        codebook_size = semantic_end - semantic_begin + 1  # 4096
        # Convert vocab-space semantic token to codebook index.
        # Clamp to valid range: im_end or other non-semantic tokens map to 0 (pad).
        semantic_code = (semantic_token_id.reshape(bsz) - semantic_begin).clamp(min=0, max=codebook_size - 1)

        if self._fused is not None:
            if not (do_sample and temperature > 0):
                self._log_fused_skip("sampling off or temperature 0")
            elif bsz > self._fused.max_batch:
                self._log_fused_skip("batch larger than the fused cache")
            else:
                if generator is None and seed is not None:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(seed)
                return self._fused.run(
                    slow_ar_hidden,
                    semantic_code,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator if generators is None else generators,
                )

        all_codes = torch.empty(bsz, num_cb, dtype=torch.long, device=device)
        all_codes[:, 0] = semantic_code

        self._ensure_buffers(bsz, device, dtype)

        embed_buf = self._embed_buf
        pos_ids = self._pos_ids

        # Position 0: projected Slow AR hidden state.
        projected = self.fast_project_in(slow_ar_hidden.reshape(bsz, -1))
        embed_buf[:bsz, 0, :] = projected

        # Position 1: embedding of semantic code.
        code_embed = self.fast_embeddings(semantic_code)
        embed_buf[:bsz, 1, :] = code_embed

        use_sampling = do_sample and temperature > 0
        inv_temperature = 1.0 / max(temperature, 1e-6) if use_sampling else 0.0

        # Create a seeded generator for deterministic residual codebook sampling.
        if generator is None and seed is not None and use_sampling:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        # Residual codebook size (1024) vs semantic codebook size (4096).
        # The fast_output head has codebook_size (4096) outputs, but residual
        # codebooks only have 1024 entries.  Truncate logits for steps > 0.
        residual_codebook_size = 1024

        self._run_model_one(embed_buf[:bsz, 0, :], pos_ids[:bsz, 0], 0)

        for step in range(1, num_cb):
            hidden_out = self._run_model_one(embed_buf[:bsz, step, :], pos_ids[:bsz, step], step)
            logits = self.fast_output(self.fast_norm(hidden_out))

            # Residual codebooks (step >= 1) only have 1024 entries.
            logits = logits[:, :residual_codebook_size]

            if use_sampling:
                scaled = logits * inv_temperature
                if top_k > 0:
                    topk_vals, _ = scaled.topk(min(top_k, scaled.shape[-1]), dim=-1)
                    scaled = scaled.masked_fill(scaled < topk_vals[:, -1:], float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                    sorted_logits[sorted_indices_to_remove] = float("-inf")
                    scaled = sorted_logits.scatter(1, sorted_indices, sorted_logits)
                probs = F.softmax(scaled, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=generator)
            else:
                next_ids = logits.argmax(dim=-1, keepdim=True)

            all_codes[:, step] = next_ids.reshape(bsz)

            if step < num_cb - 1:
                new_embed = self.fast_embeddings(next_ids.reshape(bsz))
                embed_buf[:bsz, step + 1, :] = new_embed

        return all_codes

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights -- Fast AR weights have already been remapped by the parent."""
        with set_current_vllm_config(self._vllm_config):
            params_dict = dict(self.named_parameters(remove_duplicate=False))
            loaded: set[str] = set()

            stacked_params_mapping = [
                ("qkv_proj", "q_proj", "q"),
                ("qkv_proj", "k_proj", "k"),
                ("qkv_proj", "v_proj", "v"),
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
            ]

            for name, loaded_weight in weights:
                if "rotary_emb.inv_freq" in name:
                    continue

                handled = False
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped = name.replace(weight_name, param_name)
                    if mapped not in params_dict:
                        continue
                    param = params_dict[mapped]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    if weight_loader == default_weight_loader:
                        weight_loader(param, loaded_weight)
                    else:
                        weight_loader(param, loaded_weight, shard_id)
                    loaded.add(mapped)
                    handled = True
                    break

                if handled:
                    continue

                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded.add(name)

            return loaded
