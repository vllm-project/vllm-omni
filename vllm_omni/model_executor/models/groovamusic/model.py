# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Paged Qwen2 execution for GroovaMusic Producer."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import LlamaConfig
from vllm.model_executor.models.llama import LlamaModel
from vllm.model_executor.models.utils import maybe_prefix

from vllm_omni.worker.runner_assisted_metadata import RunnerAssistedFullAttentionMetadataRequest

from .acoustic import AudioEncoder, PatchFlow, Weights
from .vae import MsVAE, WindowDecoder


def _load_backbone(cfg, vllm_config, prefix, tensors, residual=False):
    lm = cfg.lm_config
    count = getattr(cfg, "residual_lm_num_layers", 8) if residual else lm.num_hidden_layers
    config = LlamaConfig(
        vocab_size=1 if residual else lm.vocab_size,
        hidden_size=lm.hidden_size,
        intermediate_size=lm.intermediate_size,
        num_hidden_layers=count,
        num_attention_heads=lm.num_attention_heads,
        num_key_value_heads=lm.num_key_value_heads,
        head_dim=getattr(lm, "head_dim", None) or lm.hidden_size // lm.num_attention_heads,
        hidden_act=getattr(lm, "hidden_act", "silu"),
        rms_norm_eps=getattr(lm, "rms_norm_eps", 1e-6),
        max_position_embeddings=getattr(lm, "max_position_embeddings", 131072),
        rope_parameters={"rope_type": "default", "rope_theta": getattr(lm, "rope_theta", 1000000.0)},
        attention_bias=False,
        qkv_bias=True,
    )
    model = LlamaModel(
        vllm_config=vllm_config.with_hf_config(config, architectures=["LlamaForCausalLM"]), prefix=prefix
    )
    if residual:
        model.embed_tokens = nn.Identity()
    root = "residual_lm._model." if residual else "base_lm._model."
    # A fused parameter may be reported loaded after only one of its shards.
    for i in range(count):
        layer = f"{root}layers.{i}."
        for projection in ("q", "k", "v"):
            for suffix in ("weight", "bias"):
                key = f"{layer}self_attn.{projection}_proj.{suffix}"
                if key not in tensors:
                    raise ValueError(f"Missing {key}")
        for projection in ("gate", "up"):
            key = f"{layer}mlp.{projection}_proj.weight"
            if key not in tensors:
                raise ValueError(f"Missing {key}")
    keys = [name for name in tensors if name.startswith(root)]
    loaded = model.load_weights((name.removeprefix(root), tensors.pop(name)) for name in keys)
    missing = set(dict(model.named_parameters())) - loaded
    if missing:
        raise ValueError(f"Missing {prefix} weights: {sorted(missing)}")
    return model


class ScalarQuantizer(nn.Module):
    def __init__(self, weights, scale):
        super().__init__()
        self.scale = scale
        self.project = weights.linear("fsq_layer.in_proj")
        self.output = weights.linear("fsq_layer.out_proj")

    def forward(self, hidden):
        codes = (self.project(hidden).tanh() * self.scale).round()
        return self.output(codes / self.scale)


class GroovaMusicForConditionalGeneration(nn.Module):
    have_multimodal_outputs = True
    omni_pooler_payload_include_hidden = False

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        if vllm_config.parallel_config.world_size != 1:
            raise ValueError("GroovaMusic requires a single GPU")
        root = Path(vllm_config.model_config.model)
        device = torch.device(vllm_config.device_config.device)
        if not (root / "groova" / "model.safetensors").is_file():
            raise ValueError("Point --model at a complete local GroovaMusic checkpoint (groova/ and msvae/)")
        producer = root / "groova"
        cfg = json.loads((producer / "config.json").read_text(), object_hook=lambda obj: SimpleNamespace(**obj))
        self.cfg = cfg
        self.config = vllm_config.model_config.hf_config
        self.base_no_rope = getattr(cfg.lm_config, "no_rope", False)
        self.residual_no_rope = getattr(cfg, "residual_lm_no_rope", False)
        tokens = json.loads((producer / "tokenizer_config.json").read_text())["groova_special_tokens"]
        self.abc_end_token = tokens["abc_end_token"]
        tensors = load_file(producer / "model.safetensors", device="cpu")
        self.base = _load_backbone(cfg, vllm_config, maybe_prefix(prefix, "base"), tensors)
        self.residual = _load_backbone(cfg, vllm_config, maybe_prefix(prefix, "residual"), tensors, residual=True)
        weights = Weights(tensors, device, vllm_config.model_config.dtype)
        self.fsq_layer = ScalarQuantizer(weights, getattr(cfg, "scalar_quantization_scale", 9))
        self.abc_head = weights.linear("abc_head", bias=False)
        self.stop_head = weights.linear("stop_head", bias=False)
        self.stop_actn = nn.SiLU()
        for name in ("enc_to_lm_proj", "lm_to_dit_proj", "res_to_dit_proj", "fusion_concat_proj", "stop_proj"):
            setattr(self, name, weights.linear(name))
        self.feat_decoder = PatchFlow(weights, cfg)
        self.feat_encoder = AudioEncoder(weights, cfg)
        if tensors:
            raise ValueError(f"Unexpected GroovaMusic weights: {sorted(tensors)}")
        self.msvae = MsVAE.from_checkpoint(root / "msvae", getattr(torch, getattr(cfg, "dtype", "bfloat16")), device)
        self.decoder = WindowDecoder(self.msvae, device, getattr(self.config, "vae_batch_size", 4))
        # ABC, Audio LM and Flow replays are serialized on the runner stream.
        self.main_graph_pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
        self.graphs = {}
        self.max_requests = vllm_config.scheduler_config.max_num_seqs
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        self.prefill_buckets = tuple(n for n in (64, 128, 256, 512, 1024, 2048) if self.max_requests < n <= limit)
        self.full_metadata = False
        self.capture_phase = None
        self.batch = None

    def load_weights(self, weights):
        # The two nested checkpoints are loaded during construction.
        return set(dict(self.named_parameters()))

    def create_omni_model_state(self, vllm_config, encoder_cache, device):
        from .model_state import GroovaMusicModelState

        return GroovaMusicModelState(vllm_config, self, encoder_cache, device)

    def embed_input_ids(self, input_ids, **kwargs):
        return self.base.embed_input_ids(input_ids)

    def _base(self, embeds, positions):
        if self.base_no_rope:
            positions = torch.zeros_like(positions)
        return self.base(None, positions, None, inputs_embeds=embeds)

    def _audio_lm(self, embeds, positions, is_decode):
        # LlamaModel reuses inputs_embeds as its in-place residual buffer.
        # The acoustic LM needs the original feedback from the previous patch.
        feedback = torch.where(is_decode, embeds, 0.0)
        hidden = self._base(embeds, positions)
        semantic = torch.where(is_decode, self.fsq_layer(hidden), hidden)
        fused = self.fusion_concat_proj(torch.cat([semantic, feedback], -1))
        if self.residual_no_rope:
            positions = torch.zeros_like(positions)
        acoustic = self.residual(None, positions, None, inputs_embeds=fused)
        return semantic, acoustic

    def _flow(self, h, acoustic, history, valid, noise, jitter):
        mu = torch.cat([self.lm_to_dit_proj(h), self.res_to_dit_proj(acoustic)], -1)
        patch = self.feat_decoder(noise, mu, history, valid, jitter)
        embedding = self.enc_to_lm_proj(self.feat_encoder(patch))
        scores = self.stop_head(self.stop_actn(self.stop_proj(h)))
        return patch, embedding, scores

    def forward(self, input_ids, positions, **kwargs):
        batch = kwargs.get("groova_batch")
        self.batch = batch
        if self.capture_phase:
            return self._capture(self.embed_input_ids(input_ids), positions)
        if batch is None:
            return self._base(self.embed_input_ids(input_ids), positions)
        # Runner padding belongs to attention metadata, never to a request.
        tokens = len(batch.row_indices)
        capacity = len(input_ids)
        embeds = self.embed_input_ids(input_ids[:tokens])
        positions = positions[:tokens]
        if batch.abc:
            return self._run("abc", self._base, (embeds, positions), capacity)[:tokens]
        state = batch.state
        slots = batch.slots
        previous = state.feedback.index_select(0, slots)
        mask = batch.decode_mask
        embeds = torch.where(mask, previous.index_select(0, batch.row_indices), embeds)
        hidden, acoustic = self._run("audio", self._audio_lm, (embeds, positions, mask), capacity)
        # Flow can reuse LM scratch. Keep the runner's token output outside
        # the shared pool and gather the acoustic rows before replaying Flow.
        hidden = hidden[:tokens]
        if self.full_metadata:
            hidden = hidden.clone()
        inputs = (
            hidden.index_select(0, batch.last),
            acoustic.index_select(0, batch.last),
            state.history.index_select(0, slots),
            state.history_valid.index_select(0, slots),
            *state.flow_noise(batch),
        )
        patch, feedback, scores = self._run("flow", self._flow, inputs, len(slots))
        state.commit(batch, patch, feedback, scores)
        return hidden

    def compute_prompt_logits(self, hidden_states):
        # KV cache sizing warmup can request prompt logprobs with an active audio batch.
        # Project each prompt token here because compute_logits uses per-request stop scores.
        return self.abc_head(hidden_states)

    def compute_logits(self, hidden_states):
        batch = self.batch
        if batch is None:
            return self.compute_prompt_logits(hidden_states)
        if batch.abc:
            logits = self.abc_head(hidden_states).float()
            end = self.abc_end_token
            eos = logits[:, end].clone()
            logits[:, 151643:] = -torch.inf
            logits[:, end] = eos.masked_fill(batch.first, -torch.inf)
            return logits
        logits = hidden_states.new_full((len(hidden_states), self.cfg.lm_config.vocab_size), -torch.inf)
        logits[:, :2] = batch.scores
        return logits

    def get_runner_assisted_full_attention_metadata_request(
        self, *, num_reqs, num_scheduled_tokens, num_computed_tokens, num_prompt_tokens=None, **kwargs
    ):
        if num_prompt_tokens is None or not num_reqs:
            return None
        prefill = any(done < total for done, total in zip(num_computed_tokens, num_prompt_tokens, strict=True))
        tokens = int(sum(num_scheduled_tokens))
        if not prefill and tokens == num_reqs:
            capacity = num_reqs
            request = RunnerAssistedFullAttentionMetadataRequest(num_reqs, False)
        else:
            capacity = next((n for n in self.prefill_buckets if n >= tokens), None)
            if capacity is None:
                return None
            request = RunnerAssistedFullAttentionMetadataRequest(self.max_requests, False, capacity)
        if ("abc", capacity) in self.graphs and ("audio", capacity) in self.graphs:
            return request
        return None

    def set_runner_assisted_full_attention_metadata_context(self, *, enabled, num_reqs=0):
        self.full_metadata = enabled

    def _run(self, phase, fn, args, capacity):
        entry = self.graphs.get((phase, capacity)) if phase == "flow" or self.full_metadata else None
        if entry is None:
            return fn(*args)
        graph, static, out = entry
        for dst, src in zip(static, args, strict=True):
            dst[: len(src)].copy_(src)
            if len(src) < len(dst):
                dst[len(src) :].zero_()
        graph.replay()
        return out

    def _capture(self, embeds, positions):
        from copy import copy

        from vllm.forward_context import get_forward_context, override_forward_context

        # Only MRV2 persistent metadata (slot mapping, lengths and block tables)
        # may be referenced during replay. FA3's per-step scheduler plan is volatile.
        ctx = copy(get_forward_context())
        meta = {}
        for name, layer in ctx.attn_metadata.items():
            layer = copy(layer)
            if getattr(layer, "scheduler_metadata", None) is not None:
                layer.scheduler_metadata = None
            meta[name] = layer
        ctx.attn_metadata = meta
        n = len(embeds)
        args = (torch.zeros_like(embeds), torch.zeros_like(positions))
        fn = self._base
        if self.capture_phase == "audio":
            args += (torch.ones(n, 1, device=embeds.device, dtype=torch.bool),)
            fn = self._audio_lm
        with override_forward_context(ctx):
            out = self._record(self.capture_phase, fn, args)
        return out if self.capture_phase == "abc" else out[0]

    def capture_flow(self, n):
        weight = self.abc_head.weight
        length = self.cfg.patch_size * self.cfg.dit_config.cond_history_patches
        hidden = self.cfg.lm_config.hidden_size
        args = (
            weight.new_zeros(n, hidden),
            weight.new_zeros(n, hidden),
            weight.new_zeros(n, length, self.cfg.feat_dim),
            torch.zeros(n, length, device=weight.device, dtype=torch.bool),
            weight.new_zeros(n, self.cfg.feat_dim, self.cfg.patch_size),
            weight.new_zeros(n, self.cfg.feat_dim, length if self.feat_decoder.noisy else 0),
        )
        self._record("flow", self._flow, args)

    def _record(self, phase, fn, args):
        graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            fn(*args)
        with torch.cuda.graph(graph, pool=self.main_graph_pool):
            out = fn(*args)
        self.graphs[phase, len(args[0])] = graph, args, out
        return out
