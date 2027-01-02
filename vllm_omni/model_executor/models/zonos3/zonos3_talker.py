# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ZONOS3-Mini AR talker with vLLM-managed attention and recurrent state."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.haru.router import BiasedLogitsTopKRouter
from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput, StandardSample
from vllm_omni.worker.warmup import is_warmup_request

from .ar_config import Zonos3Architecture
from .sampling import CONTINUE_TOKEN, STOP_TOKEN, RequestAudio
from .weights import remap_weights

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from .model_state import Zonos3ModelState


class Zonos3Sampler(OmniSampler):
    def __init__(self, sampler: Sampler, model: Zonos3TalkerForConditionalGeneration):
        super().__init__(sampler)
        self.model = model

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        request_ids = input_batch.req_ids[: input_batch.num_reqs]
        if all(is_warmup_request(req_id) for req_id in request_ids):
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if grammar_output is not None or input_batch.num_draft_tokens:
            raise ValueError("ZONOS3 requires one audio row per sampling step")

        logits = self.model.audio_codebook_logits(hidden_states[input_batch.logits_indices])
        sampled, counts, payload = [], [], []
        placeholder = logits.new_full((), CONTINUE_TOKEN, dtype=torch.int64)
        for index, req_id in enumerate(request_ids):
            start, end = input_batch.query_start_loc_np[index : index + 2]
            complete = input_batch.num_computed_tokens_np[index] + end - start >= input_batch.prefill_len_np[index]
            token = placeholder
            codes = logits.new_empty((0, self.model.arch.n_codebooks), dtype=torch.int32)
            state = self.model.requests.get(req_id)
            if complete and state is not None and not is_warmup_request(req_id):
                logit_index = input_batch.cu_num_logits_np[index]
                done = state.step(logits[logit_index])
                token = torch.where(done, STOP_TOKEN, placeholder)
                if state.last_row is None:
                    raise RuntimeError("ZONOS3 sampler produced no audio row")
                codes = state.last_row.unsqueeze(0)
            sampled.append(token)
            counts.append(int(complete))
            payload.append(codes)

        num_sampled = logits.new_tensor(counts, dtype=torch.int32)
        num_rejected = torch.zeros_like(num_sampled)
        output = SamplerOutput(
            sampled_token_ids=torch.stack(sampled).unsqueeze(1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
        return OmniSamplingOutput(
            output,
            num_sampled,
            num_rejected,
            multimodal_outputs={"codes": {"audio": payload}},
            include_hidden_states=False,
            owns_multimodal_outputs=True,
        )


class GlobalAttention(nn.Module):
    def __init__(self, arch: Zonos3Architecture, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = arch.n_heads, arch.n_kv_heads, arch.head_dim
        self.q_size, self.kv_size = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.wq = ReplicatedLinear(arch.dim, self.q_size, bias=False, return_bias=False)
        self.wkv = ReplicatedLinear(arch.dim, 2 * self.kv_size, bias=False, return_bias=False)
        self.gater = ReplicatedLinear(arch.dim, self.heads, bias=False, return_bias=False)
        self.wo = ReplicatedLinear(self.q_size, arch.dim, bias=False, return_bias=False)
        self.temp = nn.Parameter(torch.empty(1, self.heads, 1))
        self.rope = get_rope(
            self.head_dim,
            max_position=arch.max_seqlen,
            rope_parameters={"rope_type": "default", "rope_theta": arch.rope_theta},
            is_neox_style=False,
        )
        self.attn = Attention(
            self.heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.kv_heads,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        q = self.wq(x).reshape(-1, self.heads, self.head_dim)
        k, v = self.wkv(x).split(self.kv_size, dim=-1)
        k = k.reshape(-1, self.kv_heads, self.head_dim)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6) * self.temp.abs()
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        q, k = self.rope(positions, q.flatten(1), k.flatten(1))
        out = self.attn(q, k, v.contiguous()).reshape(-1, self.heads, self.head_dim)
        return self.wo((out * self.gater(x).sigmoid().unsqueeze(-1)).flatten(1))


class DenseFFN(nn.Module):
    def __init__(self, arch: Zonos3Architecture, prefix: str):
        super().__init__()
        self.w_in = MergedColumnParallelLinear(
            arch.dim, [arch.ffn_hidden] * 2, bias=False, return_bias=False, prefix=f"{prefix}.w_in"
        )
        self.w_out = ReplicatedLinear(arch.ffn_hidden, arch.dim, bias=False, return_bias=False)
        self.activation = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.activation(self.w_in(x)))


class LatentMoE(nn.Module):
    def __init__(self, arch: Zonos3Architecture, prefix: str):
        super().__init__()
        self.router_norm = RMSNorm(arch.dim, eps=arch.norm_eps)
        self.gate = GateLinear(arch.dim, arch.n_experts, bias=False, prefix=f"{prefix}.gate")
        self.register_buffer("expert_bias", torch.zeros(arch.n_experts, dtype=torch.float32))
        self.latent_down = ReplicatedLinear(arch.dim, arch.moe_routed_dim, bias=False, return_bias=False)
        self.latent_up = ReplicatedLinear(arch.moe_routed_dim, arch.dim, bias=False, return_bias=False)
        self.experts = FusedMoEFactory(
            num_experts=arch.n_experts,
            top_k=arch.moe_topk,
            hidden_size=arch.moe_routed_dim,
            intermediate_size=arch.moe_hidden,
            renormalize=True,
            router=BiasedLogitsTopKRouter(arch.moe_topk, arch.n_experts, self),
            router_logits_dtype=torch.float32,
            prefix=f"{prefix}.experts",
        )
        if self.experts.is_monolithic:
            raise ValueError("ZONOS3 needs a modular MoE backend for logit-biased top-k routing")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.gate(self.router_norm(x))
        output = self.experts(hidden_states=self.latent_down(x), router_logits=logits.float())
        return self.latent_up(output)


class Block(nn.Module):
    def __init__(self, arch: Zonos3Architecture, vllm_config: VllmConfig, layer: int, prefix: str):
        super().__init__()
        self.uses_gdn = arch.uses_gdn(layer)
        self.attention_norm = RMSNorm(arch.dim, eps=arch.norm_eps)
        self.ffn_norm = RMSNorm(arch.dim, eps=arch.norm_eps)
        if self.uses_gdn:
            self.attention = QwenGatedDeltaNetAttention(
                vllm_config.model_config.hf_text_config,
                vllm_config,
                prefix=f"{prefix}.attention",
                gqa_interleaved_layout=False,
            )
        else:
            self.attention = GlobalAttention(arch, vllm_config, f"{prefix}.attention")
        mlp = DenseFFN if layer == 0 else LatentMoE
        self.feed_forward = mlp(arch, f"{prefix}.feed_forward")

    def mix(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = self.attention_norm(x)
        return self.attention(x) if self.uses_gdn else self.attention(x, positions)


def _check_supported_config(vllm_config: VllmConfig) -> None:
    parallel = vllm_config.parallel_config
    unsupported = {
        "async_scheduling": vllm_config.scheduler_config.async_scheduling,
        "enable_prefix_caching": vllm_config.cache_config.enable_prefix_caching,
        "tensor/pipeline/expert parallelism": (
            parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.enable_expert_parallel
        ),
    }
    enabled = [name for name, active in unsupported.items() if active]
    if enabled:
        raise ValueError(f"ZONOS3-Mini in vLLM-Omni does not allow: {', '.join(enabled)}.")


def attnres(sources: list[torch.Tensor], normalized: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    scores = torch.stack([(source * query).sum(-1, dtype=torch.float32) for source in normalized])
    weights = scores.softmax(0).to(sources[0].dtype)
    mixed = sources[0] * weights[0, :, None]
    for source, weight in zip(sources[1:], weights[1:], strict=True):
        mixed = mixed + source * weight[:, None]
    return mixed


class Zonos3TalkerForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    have_multimodal_outputs = True
    omni_pooler_payload_include_hidden = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        _check_supported_config(vllm_config)
        config = vllm_config.model_config
        hf = config.hf_text_config
        self.arch = c = Zonos3Architecture.from_params(hf.zonos3_params)
        root = Path(config.model)
        direct = (root / "params.json").is_file()
        self.allow_patterns_overrides = ["model.pth" if direct else f"{hf.zonos3_lm_subdir}/model.pth"]
        self.multi_embedder = nn.Module()
        self.multi_embedder.embedders = nn.ModuleList(
            [nn.Embedding(c.audio_vocab, c.dim, padding_idx=c.audio_pad_id) for _ in range(c.n_codebooks)]
            + [nn.Embedding(c.text_rows, c.dim, padding_idx=c.text_vocab)]
        )
        self.speaker_projection = nn.Linear(c.speaker_embedding_dim, c.dim)
        self.condition_embeddings = nn.ModuleList(nn.Embedding(n + 1, c.dim) for n in c.condition_bucket_counts)
        base = f"{prefix}." if prefix else ""
        self.layers = nn.ModuleList(Block(c, vllm_config, i, f"{base}layers.{i}") for i in range(c.n_layers))
        self.block_attnres_queries = nn.Parameter(torch.empty(c.n_sources, c.dim))
        self.out_norm = RMSNorm(c.dim, eps=c.norm_eps)
        self.multi_output = nn.Linear(c.dim, c.n_codebooks * c.audio_vocab, bias=False)
        self.requests: dict[str, RequestAudio] = {}
        self._runner_req_ids: list[str] = []
        self._runner_starts: list[int] = []
        self._runner_offsets: list[int] = []

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForCausalLMBase.get_mamba_state_copy_func()

    def create_mrv2_model_state(
        self, vllm_config: VllmConfig, encoder_cache: EncoderCache | None, device: torch.device
    ) -> Zonos3ModelState:
        from .model_state import Zonos3ModelState

        return Zonos3ModelState(vllm_config, self, encoder_cache, device)

    def prepare_runner_inputs(
        self,
        *,
        req_ids: list[str],
        query_start_loc: Iterable[int],
        num_computed_tokens: Iterable[int],
    ) -> None:
        self._runner_req_ids = list(req_ids)
        self._runner_starts = list(map(int, query_start_loc))
        self._runner_offsets = list(map(int, num_computed_tokens))

    def on_requests_finished(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self.requests.pop(req_id, None)

    def mrv2_custom_sampler(self, sampler: Sampler) -> tuple[Zonos3Sampler, None]:
        return Zonos3Sampler(sampler, self), None

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return self.multi_output.weight.new_zeros((input_ids.shape[0], self.arch.dim))

    def embed_rows(self, rows: torch.Tensor, info: dict | None = None, offset: int = 0) -> torch.Tensor:
        embed = self.multi_embedder.embedders
        x = embed[0](rows[:, 0])
        for index in range(1, len(embed)):
            x = x + embed[index](rows[:, index])
        if info is not None:
            start = int(info["condition_start"])
            for index, bucket in enumerate(info["condition_buckets"]):
                pos = start + index - offset
                if 0 <= pos < len(rows):
                    x[pos] = self.condition_embeddings[index].weight[int(bucket)]
            speaker = info.get("speaker_embedding")
            if speaker is not None:
                pos = int(info["speaker_row"]) - offset
                if 0 <= pos < len(rows):
                    vector = torch.as_tensor(speaker, device=x.device, dtype=x.dtype)
                    x[pos] = self.speaker_projection(vector)
        return F.rms_norm(x, (self.arch.dim,), eps=self.arch.norm_eps)

    def _request_embeddings(self, input_ids: torch.Tensor, infos: list[dict]) -> torch.Tensor:
        x = self.embed_input_ids(input_ids)
        spans = zip(
            self._runner_req_ids,
            self._runner_starts[:-1],
            self._runner_starts[1:],
            self._runner_offsets,
            strict=True,
        )
        for index, (req_id, start, end, offset) in enumerate(spans):
            if is_warmup_request(req_id):
                continue
            info = infos[index] if index < len(infos) else None
            if not info or info.get("req_id") != req_id:
                raise RuntimeError(f"ZONOS3 has no metadata for request {req_id} in this batch")
            if "frame_ids" not in info:
                raise ValueError("ZONOS3 offline prompts must be built with Zonos3PromptBuilder")
            frames = info["frame_ids"]
            state = self.requests.get(req_id)
            if state is None:
                state = RequestAudio(info["sampling_params"], int(info["silence_prefill_frames"]))
                self.requests[req_id] = state
            if offset < len(frames):
                rows = torch.as_tensor(frames[offset : offset + end - start], device=x.device, dtype=torch.long)
                x[start:end] = self.embed_rows(rows, info, offset=offset)
            else:
                if state.last_row is None or end != start + 1:
                    raise RuntimeError("ZONOS3 decode step has no previous audio row")
                row = F.pad(state.last_row, (0, 1), value=self.arch.text_vocab)
                x[start:end] = self.embed_rows(row.unsqueeze(0))
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict] | None = None,
    ) -> torch.Tensor:
        x = inputs_embeds
        if x is None:
            x = self._request_embeddings(input_ids, runtime_additional_information or [])
        sources, normalized = [x], [F.rms_norm(x, (self.arch.dim,), eps=self.arch.norm_eps)]
        queries = iter(self.block_attnres_queries.unbind())
        for block in self.layers:
            attention = block.mix(attnres(sources, normalized, next(queries)), positions)
            sources.append(attention)
            normalized.append(F.rms_norm(attention, (self.arch.dim,), eps=self.arch.norm_eps))
            ffn = block.feed_forward(block.ffn_norm(attnres(sources, normalized, next(queries))))
            sources.append(ffn)
            normalized.append(F.rms_norm(ffn, (self.arch.dim,), eps=self.arch.norm_eps))
        return self.out_norm(attnres(sources, normalized, next(queries)))

    def audio_codebook_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.multi_output(hidden).unflatten(-1, (self.arch.n_codebooks, self.arch.audio_vocab))
        cap = self.arch.loss_softcap
        return cap * (logits / cap).tanh()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.new_zeros((hidden_states.shape[0], self.arch.audio_vocab))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        targets = {**parameters, **dict(self.named_buffers())}
        expected = set(parameters) | {name for name in targets if name.endswith(".expert_bias")}
        loaded: set[str] = set()
        for name, value in remap_weights(weights):
            if name not in expected or name in loaded:
                raise ValueError(f"Unexpected or duplicate ZONOS3 weight {name}")
            default_weight_loader(targets[name], value)
            loaded.add(name)
        if missing := expected - loaded:
            raise ValueError(f"Missing ZONOS3 weights: {sorted(missing)}")
        return loaded
