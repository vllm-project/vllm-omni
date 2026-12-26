# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS generator: OmniVoice's Qwen3 backbone run as Reverb's prefix-cached sampler.

Reverb-TTS (software-mansion/Reverb-TTS) is a pruned, CFG-distilled OmniVoice.
It reuses OmniVoice's block layout and kernels, and differs from
``OmniVoiceGenerator`` in three ways, each ported from the reference package
(``reverb_tts.model`` and ``reverb_tts.sampler``, Apache-2.0):

- The text embedding is factorized: a ``[vocab, rank]`` table, then a
  ``rank -> hidden`` projection.
- The prompt prefix (text, then reference frames) never attends to the target,
  so it runs once per batch and every pass reuses its keys and values.
- There is no classifier-free guidance. ``num_step`` main passes decide
  codebooks 0-1, withdrawing doubted commits as they go; then two polish passes
  decide codebooks 2-7, with an attention bias towards the reference frames.

Takes are right-padded into one batch and attended with SDPA masks, as in the
reference. Each take draws its noise from its own CPU generator, so a seed
gives the reference package's take on any device.

Ported from reverb-tts 1.0.1 (https://github.com/software-mansion-labs/Reverb-TTS at 2c72a7f9,
PyPI ``reverb-tts``), the package published with the v1.0.0 weights.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.model_executor.models.omnivoice.fused_qkv_rope import fused_qkv_norm_rope
from vllm_omni.model_executor.models.omnivoice.omnivoice_generator import (
    _FUSED_PROJECTIONS,
    _TRITON_AVAILABLE,
    OmniVoiceMLP,
    OmniVoiceRMSNorm,
    _precompute_rope_table,
)
from vllm_omni.transformers_utils.configs.omnivoice import ReverbConfig

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

if _TRITON_AVAILABLE:
    from vllm_omni.model_executor.models.omnivoice.omnivoice_generator import triton_fused_add_rms_norm

logger = init_logger(__name__)

BATCH_FRAMES = 8192


@dataclass(frozen=True)
class ReverbSamplerConfig:
    """How takes are sampled; the defaults are reverb_tts.sampler.SamplerConfig's.

    Attributes:
        steps: Main passes, which decide codebooks 0-1: content and timing.
        remasking: Whether main passes withdraw earlier commits the model has
            come to doubt.
        remask_ratio: Commits withdrawn per new commit, on every main pass but
            the last.
        t_shift: Warps the commit schedule: few commits early, most in the last
            passes.
        codebook_penalty: Per codebook index, so codebook 0 tends to be
            committed before codebook 1.
        position_temperature: Scales confidence and penalty against the Gumbel
            noise.
        polish_bias: Attention bias towards the reference frames, in the polish
            passes only.
        polish_guidance: Codebooks 4-7: weight of (second polish pass - first
            polish pass).
    """

    steps: int = 8
    remasking: bool = True
    remask_ratio: float = 0.25
    t_shift: float = 0.1
    codebook_penalty: float = 5.0
    position_temperature: float = 5.0
    polish_bias: float = 1.0
    polish_guidance: float = 0.5

    def __post_init__(self) -> None:
        """Reject settings the sampler cannot run with."""
        if self.steps < 1:
            raise ValueError(f"steps must be at least 1, got {self.steps}")
        if not 0 <= self.remask_ratio < 1:
            raise ValueError(f"remask_ratio must be in [0, 1), got {self.remask_ratio}")
        if not 0 < self.t_shift <= 1:
            raise ValueError(f"t_shift must be in (0, 1], got {self.t_shift}")
        if self.position_temperature <= 0:
            raise ValueError(f"position_temperature must be positive, got {self.position_temperature}")

    @classmethod
    def from_config(cls, config: ReverbConfig, steps: int | None = None) -> ReverbSamplerConfig:
        """The settings OmniVoice's config also holds come from it, ``steps`` overriding its ``num_step``."""
        return cls(
            steps=config.num_step if steps is None else steps,
            t_shift=config.t_shift,
            codebook_penalty=config.layer_penalty_factor,
            position_temperature=config.position_temperature,
        )


@dataclass
class ReverbPrompt:
    """One take: the prompt's text token ids [T], the reference codes [8, R], the target frames and a seed."""

    ids: torch.Tensor
    reference: torch.Tensor
    frames: int
    seed: int


class FactorizedEmbedding(nn.Module):
    """The text embedding as a rank-r product: a [vocab, r] table, then an r -> hidden projection."""

    def __init__(self, vocab_size: int, hidden_size: int, rank: int):
        super().__init__()
        self.table = nn.Embedding(vocab_size, rank)
        self.project = nn.Linear(rank, hidden_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Look ``ids`` up in the low-rank table and project them to the hidden size."""
        return self.project(self.table(ids))


class ReverbAttention(nn.Module):
    """OmniVoice's packed-QKV Qwen3 attention over a preallocated key/value cache.

    A pass writes its keys and values at ``[start, start + S)`` of the cache and
    attends to ``[0, start + S)``: the prefix pass starts at 0, target passes
    start after the prefix and overwrite the previous pass's slots.

    It calls ``F.scaled_dot_product_attention`` with a dense mask, as
    ``reverb_tts`` does, rather than the shared ``Attention`` layer: target
    passes have more keys than queries, and the polish passes add a float bias
    towards the reference frames, which needs a backend that takes an
    arbitrary float mask.
    """

    def __init__(self, config: ReverbConfig):
        super().__init__()
        self.num_heads = config.llm_num_attention_heads
        self.num_kv_heads = config.llm_num_key_value_heads
        self.head_dim = config.llm_head_dim
        hidden_size = config.llm_hidden_size
        self.qkv_proj = nn.Linear(hidden_size, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False)
        self.q_norm = OmniVoiceRMSNorm(self.head_dim, eps=config.llm_rms_norm_eps)
        self.k_norm = OmniVoiceRMSNorm(self.head_dim, eps=config.llm_rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_rows: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        start: int,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """hidden_states [B, S, hidden], rope_rows [B * S, head_dim] -> [B, S, hidden].

        Every row carries its own position, so the batch runs packed as one
        sequence with one RoPE row per token; K and V come out broadcast across
        their query groups.
        """
        batch, seq_len, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(1, batch * seq_len, -1, self.head_dim)
        q, k, v = fused_qkv_norm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            rope_rows,
            self.q_norm.eps,
            self.num_heads,
            self.num_kv_heads,
        )
        q, k, v = (t[0].view(self.num_heads, batch, seq_len, self.head_dim).transpose(0, 1) for t in (q, k, v))
        keys, values = cache
        end = start + seq_len
        keys[:, :, start:end] = k
        values[:, :, start:end] = v
        out = F.scaled_dot_product_attention(q, keys[:, :, :end], values[:, :, :end], attn_mask=attn_mask)
        return self.o_proj(out.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim))


class ReverbBlock(nn.Module):
    """One Qwen3 block, with OmniVoice's module names so checkpoints map one to one."""

    def __init__(self, config: ReverbConfig):
        super().__init__()
        self.input_layernorm = OmniVoiceRMSNorm(config.llm_hidden_size, eps=config.llm_rms_norm_eps)
        self.self_attn = ReverbAttention(config)
        self.post_attention_layernorm = OmniVoiceRMSNorm(config.llm_hidden_size, eps=config.llm_rms_norm_eps)
        self.mlp = OmniVoiceMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        rope_rows: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        start: int,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(mlp_output, residual)``; the residual add happens in the next norm, as in OmniVoice."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = _add_rms_norm(hidden_states, residual, self.input_layernorm)
        hidden_states = self.self_attn(hidden_states, rope_rows, cache, start, attn_mask)
        hidden_states, residual = _add_rms_norm(hidden_states, residual, self.post_attention_layernorm)
        return self.mlp(hidden_states), residual


def _add_rms_norm(
    hidden_states: torch.Tensor, residual: torch.Tensor, norm: OmniVoiceRMSNorm
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(norm(hidden_states + residual), hidden_states + residual)``, fused on CUDA."""
    if _TRITON_AVAILABLE and hidden_states.is_cuda:
        return triton_fused_add_rms_norm(hidden_states, residual, norm.weight, norm.eps)
    residual = residual + hidden_states
    return norm(residual), residual


class ReverbGenerator(nn.Module):
    """Reverb-TTS generator: codebook tokens from text and a reference voice, without CFG.

    Args:
        config: The checkpoint's Reverb config.
        od_config: Passed by ``OmniVoicePipeline`` as to ``OmniVoiceGenerator``; unused.
    """

    def __init__(self, config: ReverbConfig, od_config: OmniDiffusionConfig | None = None):
        super().__init__()
        self.config = config
        hidden_size = config.llm_hidden_size
        self.text_embedding = FactorizedEmbedding(config.llm_vocab_size, hidden_size, config.text_embedding_rank)
        self.audio_embeddings = nn.Embedding(config.num_audio_codebook * config.audio_vocab_size, hidden_size)
        self.layers = nn.ModuleList([ReverbBlock(config) for _ in range(config.llm_num_hidden_layers)])
        self.norm = OmniVoiceRMSNorm(hidden_size, eps=config.llm_rms_norm_eps)
        self.audio_heads = nn.Linear(hidden_size, config.num_audio_codebook * config.audio_vocab_size, bias=False)
        self.register_buffer(
            "codebook_offsets",
            torch.arange(config.num_audio_codebook) * config.audio_vocab_size,
            persistent=False,
        )
        self._rope_table: torch.Tensor | None = None

    @property
    def model_dtype(self) -> torch.dtype:
        """The dtype the weights were loaded in."""
        return self.audio_heads.weight.dtype

    def _rope_rows(self, positions: torch.Tensor, needed: int) -> torch.Tensor:
        """One [head_dim] RoPE row per position (all below ``needed``), flattened in row-major order."""
        if self._rope_table is None or self._rope_table.shape[0] < needed:
            self._rope_table = _precompute_rope_table(
                self.config.llm_head_dim,
                max(needed, 4096),
                theta=self.config.llm_rope_theta,
                device=positions.device,
            )
        return self._rope_table.index_select(0, positions.flatten()).to(self.model_dtype)

    def _run(
        self,
        embeds: torch.Tensor,
        rope_rows: torch.Tensor,
        cache: list[tuple[torch.Tensor, torch.Tensor]],
        start: int,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the layers over embeds [B, S, hidden], writing each layer's keys and values at ``start``."""
        hidden_states, residual = embeds, None
        for layer, layer_cache in zip(self.layers, cache):
            hidden_states, residual = layer(hidden_states, residual, rope_rows, layer_cache, start, attn_mask)
        return self.norm(hidden_states + residual)

    @torch.inference_mode()
    def generate(self, prompts: Sequence[ReverbPrompt], sampler: ReverbSamplerConfig) -> list[torch.Tensor]:
        """Fill each prompt's fully masked target. Returns one [8, frames] code tensor per take, on the CPU.

        Takes are sorted by target length and batched up to BATCH_FRAMES padded
        frames (a batch's count times its last, longest, target), as the
        reference forms batches (``ReverbTTS.batch_frames``), so a long take
        does not pad many short ones.
        """
        order = sorted(range(len(prompts)), key=lambda j: prompts[j].frames)
        takes: list[torch.Tensor] = [torch.empty(0)] * len(prompts)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and (end + 1 - start) * prompts[order[end]].frames <= BATCH_FRAMES:
                end += 1
            group = [prompts[j] for j in order[start:end]]
            batch = _ReverbBatch(self, group, sampler.polish_bias)
            for j, take in zip(order[start:end], _sample(batch, [prompt.seed for prompt in group], sampler)):
                takes[j] = take
            start = end
        return takes

    def load_weights(self, model_dir: str, device: torch.device) -> None:
        """Load a Reverb checkpoint folder's model.safetensors (fp16 or fp32).

        Every parameter must come from the checkpoint: names are mapped, q/k/v
        and gate/up are packed, and the state dict is loaded strictly. The
        stored ``codebook_layer_offsets`` is dropped for the ``codebook_offsets``
        buffer. Each codebook's head rows are centred, as the reference does on
        load: its softmax is unchanged and its logits stay small enough for bf16.
        """
        from safetensors.torch import load_file

        weights_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at {weights_path}")
        state_dict = load_file(weights_path, device=str(device))
        state_dict.pop("codebook_layer_offsets", None)

        mapped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith("llm.embed_tokens."):
                mapped["text_embedding." + key.removeprefix("llm.embed_tokens.")] = value
            elif key.startswith("llm."):
                mapped[key.removeprefix("llm.")] = value
            else:
                mapped[key] = value

        for index in range(len(self.layers)):
            for fused, shards in _FUSED_PROJECTIONS.items():
                keys = [f"layers.{index}.{shard}.weight" for shard in shards]
                present = [key for key in keys if key in mapped]
                if present and len(present) != len(keys):
                    raise ValueError(f"Reverb checkpoint has {present} but not all of {keys}")
                if present:
                    mapped[f"layers.{index}.{fused}.weight"] = torch.cat([mapped.pop(key) for key in keys])

        codebooks, entries = self.config.num_audio_codebook, self.config.audio_vocab_size
        heads = mapped["audio_heads.weight"].float().view(codebooks, entries, -1)
        mapped["audio_heads.weight"] = (heads - heads.mean(1, keepdim=True)).flatten(0, 1)

        self.load_state_dict(mapped, strict=True)
        logger.info("Reverb generator: loaded %d tensors from %s", len(state_dict), weights_path)


class _ReverbBatch:
    """Prompts padded together on the right: prefix [B, P] (text, then reference frames) and target [B, F].

    Each layer keeps one key/value cache, prefix then target, with K and V
    broadcast across query groups as SDPA takes them. The prefix never attends
    to the target, so it runs once and its keys and values are kept. Every pass
    places the targets at the same positions, so their RoPE rows are looked up
    once.
    """

    def __init__(self, generator: ReverbGenerator, prompts: Sequence[ReverbPrompt], polish_bias: float):
        self.generator, self.n = generator, len(prompts)
        config = generator.config
        self.device, dtype = generator.audio_heads.weight.device, generator.model_dtype
        self.codebooks, self.entries, self.mask_id = (
            config.num_audio_codebook,
            config.audio_vocab_size,
            config.audio_mask_id,
        )
        offsets = generator.codebook_offsets[:, None]
        prefixes = [
            torch.cat(
                [
                    generator.text_embedding(prompt.ids.to(self.device)),
                    generator.audio_embeddings(prompt.reference.to(self.device) + offsets).sum(0),
                ]
            )
            for prompt in prompts
        ]
        prefix_lengths = [prefix.shape[0] for prefix in prefixes]
        lengths = torch.tensor(prefix_lengths, device=self.device)
        references = torch.tensor([prompt.reference.shape[1] for prompt in prompts], device=self.device)
        self.frames = [prompt.frames for prompt in prompts]
        self.P, self.F = max(prefix_lengths), max(self.frames)

        shape = (self.n, config.llm_num_attention_heads, self.P + self.F, config.llm_head_dim)
        self.cache = [
            (torch.empty(shape, dtype=dtype, device=self.device), torch.empty(shape, dtype=dtype, device=self.device))
            for _ in generator.layers
        ]

        keys = torch.arange(self.P, device=self.device)
        valid = keys[None] < lengths[:, None]
        generator._run(
            nn.utils.rnn.pad_sequence(prefixes, batch_first=True),
            generator._rope_rows(keys[None].expand(self.n, -1), self.P + self.F),
            self.cache,
            0,
            valid[:, None, None],
        )

        slots = torch.arange(self.F, device=self.device)
        self.target = slots[None] < torch.tensor(self.frames, device=self.device)[:, None]
        attend = torch.cat([valid, self.target], 1)
        on_reference = (keys[None] >= (lengths - references)[:, None]) & valid
        polish = torch.zeros(attend.shape, dtype=torch.float32, device=self.device).masked_fill(~attend, -math.inf)
        polish[:, : self.P] += polish_bias * on_reference
        self.masks = {False: attend[:, None, None], True: polish[:, None, None].to(dtype)}
        self.rope_rows = generator._rope_rows(lengths[:, None] + slots[None], self.P + self.F)

    def log_probs(self, tokens: torch.Tensor, codebooks: range, polish: bool = False) -> torch.Tensor:
        """One pass over the targets: [B, 8, F] tokens -> [B, len(codebooks), F, 1024] fp32 log-probabilities.

        The mask id is cut from the vocabulary: a masked slot is never a prediction.
        """
        generator = self.generator
        embeds = generator.audio_embeddings(tokens + generator.codebook_offsets[None, :, None]).sum(1)
        hidden = generator._run(embeds, self.rope_rows, self.cache, self.P, self.masks[polish])
        weight = generator.audio_heads.weight[codebooks.start * self.entries : codebooks.stop * self.entries]
        logits = (hidden @ weight.T).float().view(self.n, self.F, len(codebooks), self.entries).transpose(1, 2)
        return logits.log_softmax(-1)[..., : self.mask_id]


def _rank(score: torch.Tensor, descending: bool) -> torch.Tensor:
    """Each entry's rank within its row."""
    order = score.argsort(-1, descending=descending)
    ranks = torch.arange(score.shape[-1], device=score.device).expand_as(order)
    return torch.empty_like(order).scatter_(-1, order, ranks)


def _pass_counts(frames: int, t: list[float], config: ReverbSamplerConfig) -> list[tuple[int, int]]:
    """Per main pass, how many of a take's 2 * frames slots it commits and how many earlier commits it withdraws.

    These depend only on the take's length, so they are counted here rather
    than read back from the device on every pass. Each pass commits its share
    of the slots (the last pass, whatever is left) and, with remasking,
    withdraws ``remask_ratio`` as many as it commits, as in the reference.
    """
    slots, left, counts = 2 * frames, 2 * frames, []
    for step in range(config.steps):
        last = step == config.steps - 1
        commit = left if last else min(left, math.ceil(slots * (t[step + 1] - t[step])))
        withdraw = min(round(config.remask_ratio * commit), slots - left) if config.remasking and not last else 0
        counts.append((commit, withdraw))
        left += withdraw - commit
    return counts


def _sample(batch: _ReverbBatch, seeds: Sequence[int], config: ReverbSamplerConfig) -> list[torch.Tensor]:
    """Reverb's sampler, as reverb_tts.sampler.sample: main passes on codebooks 0-1, then two polish passes.

    Each main pass commits the likeliest masked slots and, with remasking,
    withdraws the held codes the model now finds least likely. The first polish
    pass decides codebooks 2-3; the second decides 4-7, guided against the first
    pass's view of them. Each take's noise is drawn on the CPU in the
    reference's order, so a seed gives the same take on any device, and is
    uploaded once for all passes.
    """
    B, F_, device, mask_id = batch.n, batch.F, batch.device, batch.mask_id
    tokens = torch.full((B, batch.codebooks, F_), mask_id, device=device)
    open_ = batch.target[:, None].expand(-1, 2, -1)
    penalty = config.codebook_penalty * torch.arange(2, device=device)[None, :, None]
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    t = torch.linspace(0, 1, config.steps + 1, dtype=torch.float32)
    t = (config.t_shift * t / (1 - (1 - config.t_shift) * t)).tolist()
    counts = torch.tensor([_pass_counts(f, t, config) for f in batch.frames], device=device).permute(1, 2, 0)
    noise = torch.stack(
        [
            F.pad(torch.rand((config.steps, 2, f), generator=g, dtype=torch.float32), (0, F_ - f))
            for g, f in zip(generators, batch.frames)
        ],
        dim=1,
    ).to(device)

    for step in range(config.steps):
        lp = batch.log_probs(tokens, range(0, 2))
        confidence, prediction = lp.max(-1)
        held = tokens[:, :2]
        masked, revealed = (held == mask_id) & open_, (held != mask_id) & open_
        k, count = counts[step]
        gumbel = -torch.log(-torch.log(noise[step] + 1e-10) + 1e-10)
        score = (
            ((confidence - penalty) / config.position_temperature + gumbel).masked_fill(~masked, -math.inf).flatten(1)
        )
        chosen = ((_rank(score, True) < k[:, None]) & score.isfinite()).view_as(masked)
        updated = torch.where(chosen, prediction, held)
        if config.remasking and step < config.steps - 1:
            likely = lp.gather(-1, held.clamp(max=mask_id - 1).unsqueeze(-1)).squeeze(-1)
            doubted = _rank(likely.masked_fill(~revealed, math.inf).flatten(1), False) < count[:, None]
            updated = updated.masked_fill(doubted.view_as(revealed) & revealed, mask_id)
        tokens[:, :2] = updated

    first = batch.log_probs(tokens, range(2, 8), polish=True)
    tokens[:, 2:4] = first[:, :2].argmax(-1)
    second = batch.log_probs(tokens, range(4, 8), polish=True)
    tokens[:, 4:] = (second + config.polish_guidance * (second - first[:, 2:])).argmax(-1)
    return [tokens[i, :, :f].cpu() for i, f in enumerate(batch.frames)]


__all__ = ["FactorizedEmbedding", "ReverbGenerator", "ReverbPrompt", "ReverbSamplerConfig"]
