# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Breeze's within-frame transformer, with frame-local KV state.

Attention follows the reference BF16 matmul / FP32 softmax ordering. Each
frame overwrites its causal cache before reading it. Captured workspaces
belong to their graphs; generated frames and RNG state belong to requests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.platforms import current_platform

from vllm_omni.model_executor.models.breeze_tts_2.compile_utils import compile_breeze
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner


def _depth_layer_compile_options() -> dict[str, bool]:
    """Keep ROCm and XPU away from the unstable Triton GEMM autotune path."""
    return {
        "epilogue_fusion": False,
        "max_autotune": not (current_platform.is_rocm() or current_platform.is_xpu()),
    }


def sample_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample using scalar parameters, optionally with pre-drawn noise.

    Keep the filtering contract aligned with ``sample_graph_logits``: scale
    in FP32, retain top-k ties, and remove nucleus candidates only when the
    cumulative mass before them is >= top_p. Temperature zero selects argmax
    without drawing RNG. The parity tests cover ties and exact boundaries.
    """
    if temperature == 0:
        return logits.argmax(-1)
    scores = logits.float() / temperature
    if top_k > 0:
        threshold = scores.topk(min(top_k, scores.shape[-1]), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < threshold, -torch.inf)
    if top_p < 1:
        values, indices = scores.sort(dim=-1, descending=True)
        probabilities = values.softmax(-1)
        cumulative = probabilities.cumsum(-1)
        # Keep the first candidate crossing the nucleus boundary as in HF.
        remove = cumulative - probabilities >= top_p
        scores = scores.scatter(-1, indices, values.masked_fill(remove, -torch.inf))
    probabilities = scores.softmax(-1)
    if noise is not None:
        return (probabilities / noise).argmax(-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def sample_graph_logits(logits: torch.Tensor, parameters: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Sample with mutable GPU parameters and a request-owned RNG draw.

    Sorting once supplies both the top-k threshold and the nucleus order.
    Filtering keeps ties at the top-k threshold, and keeps the first token
    crossing the nucleus boundary. The three reserved codec IDs remain in
    the RNG workspace, with zero probability, as in the reference sampler.

    Replay can change parameters, so selection uses tensor operations rather
    than ``sample_logits``' Python branches on scalar parameters. Keep their
    FP32 scaling and top-k/top-p boundaries aligned without sharing that
    control flow. This path consumes supplied noise; its caller owns RNG
    advancement and must avoid advancing request RNG for greedy decoding.
    """
    temperature, top_k, top_p = parameters.unbind()
    scaled = logits.float() / torch.where(temperature > 0, temperature, 1.0)
    values, indices = scaled.sort(dim=-1, descending=True)
    cutoff = torch.where(top_k > 0, top_k, logits.shape[-1]).long().clamp(1, logits.shape[-1]) - 1
    threshold = values.gather(-1, cutoff.expand(values.shape[0], 1))
    values = values.masked_fill(values < threshold, -torch.inf)
    probabilities = values.softmax(-1)
    cumulative = probabilities.cumsum(-1)
    # Use the same boundary and arithmetic as the eager sampler, including
    # an exactly representable cumulative probability equal to top_p.
    remove = (cumulative - probabilities >= top_p) & (top_p < 1)
    values = values.masked_fill(remove, -torch.inf)
    # Argmax of p / Exp(1) is the single-sample multinomial algorithm.
    selected = (values.softmax(-1) / noise.gather(-1, indices)).argmax(-1, keepdim=True)
    sampled = indices.gather(-1, selected).squeeze(-1)
    return torch.where(temperature > 0, sampled, logits.argmax(-1))


class BreezeRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class BreezeDepthLayer(nn.Module):
    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.dim = config.head_dim
        self.q_size = self.heads * self.dim
        self.kv_size = self.kv_heads * self.dim
        self.qkv = nn.Linear(config.hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, config.hidden_size, bias=False)
        self.gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.input_layernorm = BreezeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = BreezeRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        residual = x
        q, k, v = self.qkv(self.input_layernorm(x)).split([self.q_size, self.kv_size, self.kv_size], -1)
        q = q.view(batch, length, self.heads, self.dim).transpose(1, 2)
        k = k.view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        v = v.view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        q1, q2 = q.chunk(2, -1)
        k1, k2 = k.chunk(2, -1)
        q = q * cos + torch.cat((-q2, q1), -1) * sin
        k = k * cos + torch.cat((-k2, k1), -1) * sin
        cache[0].index_copy_(2, positions, k)
        cache[1].index_copy_(2, positions, v)
        # Fold query heads sharing one KV head into its query dimension.
        # This avoids materializing repeated keys/values for grouped-query
        # attention while preserving BF16 matmul and FP32 softmax ordering.
        grouped_q = q.reshape(batch, self.kv_heads, self.heads // self.kv_heads * length, self.dim)
        scores = (
            torch.matmul(grouped_q, cache[0].transpose(-1, -2)).reshape(batch, self.heads, length, cache[0].shape[2])
            * self.dim**-0.5
        )
        scores = scores.masked_fill(~mask, torch.finfo(q.dtype).min)
        probabilities = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        grouped_probabilities = probabilities.reshape(batch, self.kv_heads, -1, cache[0].shape[2])
        y = torch.matmul(grouped_probabilities, cache[1]).reshape(batch, self.heads, length, self.dim)
        y = y.transpose(1, 2).reshape(batch, length, self.q_size)
        x = residual + self.o_proj(y)
        gate, up = self.gate_up(self.post_attention_layernorm(x)).chunk(2, -1)
        return x + self.down_proj(F.silu(gate) * up)


class BreezeDepthDecoder(nn.Module):
    def __init__(self, config: PretrainedConfig, *, enable_npu_greedy_graph: bool = False) -> None:
        super().__init__()
        self._enable_npu_greedy_graph = enable_npu_greedy_graph
        self._npu_depth_runner: NPUExactGraphRunner | None = None
        self._npu_depth_failed = False
        self._npu_depth_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._npu_depth_signature: tuple[torch.Size, torch.device] | None = None
        self.config = config
        self.num_codebooks = config.num_codebooks
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.num_codebooks * self.vocab_size, config.audio_embed_size)
        self.inputs_embeds_projector = nn.Linear(config.audio_embed_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList([BreezeDepthLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = BreezeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.codebooks_head = nn.Parameter(
            torch.empty(self.num_codebooks - 1, config.hidden_size, self.vocab_size, dtype=torch.float32)
        )
        rope = config.rope_parameters
        inv = 1.0 / (rope["rope_theta"] ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim))
        wavelength = 2 * torch.pi / inv
        low = rope["original_max_position_embeddings"] / rope["low_freq_factor"]
        high = rope["original_max_position_embeddings"] / rope["high_freq_factor"]
        smooth = (rope["original_max_position_embeddings"] / wavelength - rope["low_freq_factor"]) / (
            rope["high_freq_factor"] - rope["low_freq_factor"]
        )
        scaled = (1 - smooth) * inv / rope["factor"] + smooth * inv
        inv = torch.where(wavelength > low, inv / rope["factor"], torch.where(wavelength < high, inv, scaled))
        angles = torch.outer(torch.arange(self.num_codebooks).float(), inv)
        angles = torch.cat((angles, angles), -1)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.register_buffer("positions", torch.arange(self.num_codebooks), persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.arange(self.num_codebooks)[None, :] <= torch.arange(self.num_codebooks)[:, None],
            persistent=False,
        )
        self._graphs: dict[tuple[int, int, bool], BreezeDepthGraph] = {}
        self._compiled_layer = None
        self._compiled_sampler = None

    def _allocate_cache(self, hidden: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        shape = (hidden.shape[0], self.config.num_key_value_heads, self.num_codebooks, self.config.head_dim)
        # Masked future positions still participate in the value matmul.
        # Initialize them to finite values so zero probabilities cannot meet NaN.
        return [(hidden.new_zeros(shape), hidden.new_zeros(shape)) for _ in self.layers]

    def _ensure_capture_is_healthy(self) -> None:
        if self._npu_depth_failed:
            raise RuntimeError(
                "Breeze cannot continue after NPUGraph execution failure; restart the stage "
                "with VLLM_OMNI_BREEZE_NPU_GREEDY_GRAPH unset."
            )

    def _can_use_npu_greedy_graph(
        self, hidden: torch.Tensor, first: torch.Tensor, temperature: float, guidance_scale: float
    ) -> bool:
        return (
            self._enable_npu_greedy_graph
            and temperature == 0
            and guidance_scale == 1.0
            and hidden.shape[0] == 1
            and hidden.dtype == torch.bfloat16
            and hidden.device.type == "npu"
            and first.device == hidden.device
            and first.dtype == torch.long
            and self._npu_depth_signature in (None, (hidden.shape, hidden.device))
        )

    def _generate_npu_greedy_frame(
        self, hidden: torch.Tensor, first: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        if self._npu_depth_runner is None:
            from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

            self._npu_depth_runner = NPUExactGraphRunner(
                max_graphs=1,
                component_name="Breeze Ascend greedy depth",
                disable_config_hint="unset VLLM_OMNI_BREEZE_NPU_GREEDY_GRAPH",
                use_shared_pool=False,
            )
            self._npu_depth_cache = self._allocate_cache(hidden)
            self._npu_depth_signature = (hidden.shape, hidden.device)

        def compute(static_hidden: torch.Tensor, static_first: torch.Tensor) -> tuple[torch.Tensor]:
            assert self._npu_depth_cache is not None
            return (
                self._generate_frame(
                    static_hidden, static_first, self._npu_depth_cache, 0.0, 0, 1.0, generator, greedy=True
                ),
            )

        try:
            return self._npu_depth_runner.run("greedy_frame", (hidden, first), (), compute)[0]
        except RuntimeError:
            self._npu_depth_failed = True
            raise

    def generate_frame(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        self._ensure_capture_is_healthy()
        return self._generate_frame(hidden, first, self._allocate_cache(hidden), temperature, top_k, top_p, generator)

    def _generate_frame(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor]],
        temperature: float,
        top_k: int,
        top_p: float,
        generator: torch.Generator,
        noise: torch.Tensor | None = None,
        guidance_scale: float | torch.Tensor | None = None,
        sampling_parameters: torch.Tensor | None = None,
        greedy: bool = False,
    ) -> torch.Tensor:
        batch = hidden.shape[0]
        branches = 2 if guidance_scale is not None else 1
        branch_first = first.repeat(branches)
        x = torch.cat((hidden.unsqueeze(1), self.embed_tokens(branch_first.reshape(batch, 1))), 1)
        frames = [first]
        start = 0
        for codebook in range(self.num_codebooks - 1):
            x = self.inputs_embeds_projector(x)
            end = start + x.shape[1]
            cos = self.rope_cos[start:end].to(x.dtype)[None, None]
            sin = self.rope_sin[start:end].to(x.dtype)[None, None]
            for layer, cache in zip(self.layers, caches, strict=True):
                args = (x, self.positions[start:end], cache, self.causal_mask[start:end][None, None], cos, sin)
                if self._compiled_layer is None or (noise is None and not greedy):
                    x = layer(*args)
                else:
                    x = self._compiled_layer(layer, *args)
            logits = F.linear(self.norm(x[:, -1]).float(), self.codebooks_head[codebook].T.float())
            if guidance_scale is not None:
                cond, uncond = logits.chunk(2, dim=0)
                logits = uncond + guidance_scale * (cond - uncond)
            logits[:, self.vocab_size - 3 :] = -torch.inf
            if greedy:
                token = logits.argmax(-1)
            elif noise is None:
                token = sample_logits(logits, temperature, top_k, top_p, generator)
            else:
                token = self._compiled_sampler(logits, sampling_parameters, noise[:, codebook])
            frames.append(token)
            x = self.embed_tokens((token.repeat(branches) + (codebook + 1) * self.vocab_size).reshape(batch, 1))
            start = end
        return torch.stack(frames, -1)

    def generate_frames(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        generators: list[torch.Generator],
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        self._ensure_capture_is_healthy()
        batch = hidden.shape[0]
        branches = 2 if guidance_scale != 1.0 else 1
        requests = first.shape[0]
        if batch != requests * branches or len(generators) != requests:
            raise ValueError("Depth generation requires one token and generator per request and aligned CFG branches")
        if requests == 0:
            return first.new_empty((0, self.num_codebooks))
        if self._can_use_npu_greedy_graph(hidden, first, temperature, guidance_scale):
            return self._generate_npu_greedy_frame(hidden, first, generators[0])
        # Buckets bound captured workspace shapes as live requests arrive and
        # finish. Compiled layers share code across those batch dimensions.
        request_bucket = 1 << (requests - 1).bit_length()
        batch_bucket = request_bucket * branches
        # Greedy decoding needs no sorting, probability filtering, or RNG
        # workspace. Capture it separately from the mutable sampled path.
        key = (batch_bucket, branches, temperature == 0)
        parameters = (temperature, top_k, top_p)
        entry = self._graphs.get(key)
        if entry is None:
            if self._compiled_layer is None:
                self._compiled_layer = compile_breeze(
                    BreezeDepthLayer.forward,
                    fullgraph=True,
                    dynamic=True,
                    options=_depth_layer_compile_options(),
                )
                self._compiled_sampler = compile_breeze(sample_graph_logits, fullgraph=True, dynamic=False)
            entry = BreezeDepthGraph(
                self,
                hidden.new_empty((batch_bucket, hidden.shape[-1])),
                first.new_empty((request_bucket,)),
                parameters,
                guidance_scale,
            )
            self._graphs[key] = entry
        if entry.parameter_values != parameters:
            entry.parameters.copy_(entry.parameters.new_tensor(parameters))
            entry.parameter_values = parameters
        if batch == batch_bucket:
            entry.hidden.copy_(hidden)
        else:
            # CFG graphs keep all conditioned rows before all unconditional
            # rows. Pad each branch separately so matching rows stay paired.
            for branch in range(branches):
                entry.hidden[branch * request_bucket : branch * request_bucket + requests].copy_(
                    hidden[branch * requests : (branch + 1) * requests]
                )
        entry.first[:requests].copy_(first)
        if entry.guidance_scale is not None and entry.guidance_value != guidance_scale:
            entry.guidance_scale.fill_(guidance_scale)
            entry.guidance_value = guidance_scale
        if entry.noise_generators is not None:
            # Graphs retain placeholder generator states. Copy each live
            # request's seed and post-codebook-0 offset into its current row;
            # replacing a generator state would invalidate the captured RNG.
            for placeholder, generator in zip(entry.noise_generators, generators):
                placeholder.manual_seed(generator.initial_seed())
                placeholder.set_offset(generator.get_offset())
        elif temperature > 0:
            assert entry.noise is not None
            for row, generator in enumerate(generators):
                # Match the 15 independent exponential draws used by
                # torch.multinomial(..., num_samples=1), preserving each
                # request's RNG stream even when requests are batched.
                for codebook in range(self.num_codebooks - 1):
                    entry.noise[row, codebook].exponential_(generator=generator)
        entry.replay()
        if entry.noise_generators is not None:
            # Replay advances host offsets without synchronizing the device.
            # Padded rows have no request state to update.
            for placeholder, generator in zip(entry.noise_generators, generators):
                generator.set_offset(placeholder.get_offset())
        # The tiny RVQ result outlives this replay in request state and the
        # transfer queue. The graph owns and overwrites its output workspace.
        return entry.output[:requests].clone()


class BreezeDepthGraph:
    def __init__(
        self,
        model: BreezeDepthDecoder,
        hidden: torch.Tensor,
        first: torch.Tensor,
        parameters: tuple[float, int, float],
        guidance_scale: float = 1.0,
    ) -> None:
        self.parameter_values = parameters
        self.greedy = parameters[0] == 0
        self.parameters = hidden.new_tensor(parameters, dtype=torch.float32)
        self.guidance_value = guidance_scale
        self.guidance_scale = hidden.new_tensor(guidance_scale, dtype=torch.float32) if guidance_scale != 1.0 else None
        self.hidden = torch.zeros_like(hidden)
        self.first = torch.zeros_like(first)
        self.noise = (
            None
            if self.greedy
            else hidden.new_ones((first.shape[0], model.num_codebooks - 1, model.vocab_size), dtype=torch.float32)
        )
        self.noise_generators: list[torch.Generator] | None = None
        if not self.greedy and current_platform.is_cuda() and hasattr(torch.cuda.CUDAGraph, "register_generator_state"):
            self.noise_generators = [torch.Generator(device=hidden.device) for _ in range(first.shape[0])]
            # Materialize the distribution kernel before graph capture.
            self._fill_noise()
        # Captured kernels retain addresses, not the Python tensors allocated
        # before capture. Keep every KV allocation alive with its graph.
        self.caches = model._allocate_cache(hidden)
        self._model = model
        generator = torch.Generator(device=hidden.device)
        self._generator = generator
        for _ in range(3):
            model._generate_frame(
                self.hidden,
                self.first,
                self.caches,
                *parameters,
                generator,
                self.noise,
                self.guidance_scale,
                self.parameters,
                greedy=self.greedy,
            )
        current_omni_platform.synchronize()
        self.output: torch.Tensor | None = None
        self.graph = current_omni_platform.capture_graph(self._capture, self.noise_generators or ())

    def _capture(self) -> None:
        if self.noise_generators is not None:
            self._fill_noise()
        self._run()

    def _run(self) -> None:
        self.output = self._model._generate_frame(
            self.hidden,
            self.first,
            self.caches,
            *self.parameter_values,
            self._generator,
            self.noise,
            self.guidance_scale,
            self.parameters,
            greedy=self.greedy,
        )

    def replay(self) -> None:
        current_omni_platform.replay_graph(self.graph, self._run)

    def _fill_noise(self) -> None:
        assert self.noise is not None and self.noise_generators is not None
        for row, generator in enumerate(self.noise_generators):
            # Preserve the shape and ordering of independent multinomial
            # draws; one larger draw would consume a different RNG stream.
            for codebook in range(self.noise.shape[1]):
                self.noise[row, codebook].exponential_(generator=generator)
