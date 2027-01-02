# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real and small random Fast AR models, and fixed-code runs of both paths (helper, not a test)."""

from __future__ import annotations

import glob
import json
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager

import torch

DEV = "cuda"
RESIDUAL = 1024


def fast_weights(model_dir: str, fcfg):
    """Yield (name, tensor) for the Fast AR, renamed the same way as the Slow AR loader does."""
    from safetensors import safe_open

    q_size = fcfg.num_attention_heads * fcfg.head_dim
    kv_size = fcfg.num_key_value_heads * fcfg.head_dim
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt", device=DEV) as f:
            for name in f.keys():
                if not name.startswith("audio_decoder."):
                    continue
                s = name[len("audio_decoder.") :]
                t = f.get_tensor(name)
                if s == "embeddings.weight":
                    yield "fast_embeddings.weight", t
                    continue
                if s == "output.weight":
                    yield "fast_output.weight", t
                    continue
                if s == "norm.weight":
                    yield "fast_norm.weight", t
                    continue
                if not s.startswith("layers."):
                    continue
                if ".attention.wqkv.weight" in s:
                    p = "model." + s.split(".attention.wqkv.weight")[0]
                    yield p + ".self_attn.q_proj.weight", t[:q_size]
                    yield p + ".self_attn.k_proj.weight", t[q_size : q_size + kv_size]
                    yield p + ".self_attn.v_proj.weight", t[q_size + kv_size :]
                    continue
                n = (
                    s.replace(".attention.wo.", ".self_attn.o_proj.")
                    .replace(".attention_norm.", ".input_layernorm.")
                    .replace(".feed_forward.w1.", ".mlp.gate_proj.")
                    .replace(".feed_forward.w3.", ".mlp.up_proj.")
                    .replace(".feed_forward.w2.", ".mlp.down_proj.")
                    .replace(".ffn_norm.", ".post_attention_layernorm.")
                )
                yield "model." + n, t


def _ensure_single_gpu_group() -> None:
    """vLLM's linear layers need a tensor-parallel group; make a one-GPU group outside a server."""
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import get_tp_group

    try:
        get_tp_group()
        return
    except AssertionError:
        pass
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, "tcp://127.0.0.1:29533", 0, "nccl")
        initialize_model_parallel(1, 1)


def build_fast_ar(model_dir: str):
    """The real Fast AR in BF16 on the GPU, with its own RoPE tables, rounded to BF16 as the Slow AR does."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import rotary_embedding

    from vllm_omni.model_executor.models.fish_speech.configuration_fish_speech import FishSpeechConfig
    from vllm_omni.model_executor.models.fish_speech.fish_speech_fast_ar import FishSpeechFastAR

    with open(os.path.join(model_dir, "config.json")) as f:
        full = FishSpeechConfig(**json.load(f))
    _ensure_single_gpu_group()
    rotary_embedding._ROPE_DICT.clear()
    vcfg = VllmConfig()
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vcfg), torch.device(DEV):
            fa = FishSpeechFastAR(
                vllm_config=vcfg,
                config=full.audio_decoder_config,
                slow_ar_config=full.text_config,
                prefix="fast_ar",
            )
    finally:
        torch.set_default_dtype(old)
    fa.load_weights(fast_weights(model_dir, full.audio_decoder_config))
    for m in fa.modules():
        c = getattr(m, "cos_sin_cache", None)
        if isinstance(c, torch.Tensor):
            m.cos_sin_cache = c.to(torch.bfloat16).to(c.dtype)
    fa._compile_attempted = True
    fa._disable_compile_for_graph = True
    fa.eval().requires_grad_(False)
    return fa, full.text_config.semantic_begin_id


def make_inputs(batch: int, seed: int, hidden: int = 2560, device: str = DEV):
    """Fixed random inputs: Slow AR hidden state, semantic code index, and forced codes 0..9."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    hid = torch.randn(batch, hidden, device=device, dtype=torch.bfloat16, generator=g)
    sem = torch.randint(0, 4096, (batch,), device=device, generator=g)
    forced = torch.randint(0, 1024, (batch, 10), device=device, generator=g)
    return hid, sem, forced


@contextmanager
def single_rank() -> Iterator[None]:
    """vLLM's process groups for one rank, which its linear layers read when built."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    if parallel_state.model_parallel_is_initialized():
        yield
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    parallel_state.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    with set_current_vllm_config(VllmConfig()):
        parallel_state.ensure_model_parallel_initialized(1, 1)
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


@torch.no_grad()
def randomize(fast_ar, seed: int) -> None:
    """Overwrite every weight in place with seeded random values."""
    device = fast_ar.fast_embeddings.weight.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    for name, param in fast_ar.named_parameters():
        if param.dim() == 1:
            values = 0.5 + torch.rand(param.shape, device=device, generator=gen)
        else:
            gain = 9.0 if name.startswith(("fast_embeddings", "fast_output")) else 1.0
            values = gain * param.shape[-1] ** -0.5 * torch.randn(param.shape, device=device, generator=gen)
        param.copy_(values)


def random_fast_ar(
    device: str, max_batch: int = 4, dtype: torch.dtype = torch.bfloat16, slow_dim: int = 96, options=None
):
    """A two-layer random Fast AR, 96 wide so the width is not a power of two. ``options`` are the stage's YAML options."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import rotary_embedding
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    from vllm_omni.model_executor.models.fish_speech.configuration_fish_speech import (
        FishSpeechFastARConfig,
        FishSpeechSlowARConfig,
    )
    from vllm_omni.model_executor.models.fish_speech.fish_speech_fast_ar import FishSpeechFastAR

    shape = dict(n_head=4, n_local_heads=2, head_dim=16, intermediate_size=1500, num_codebooks=10)
    config = FishSpeechFastARConfig(vocab_size=4096, dim=96, n_layer=2, max_seq_len=11, **shape)
    slow = FishSpeechSlowARConfig(
        vocab_size=8192,
        dim=slow_dim,
        n_layer=1,
        codebook_size=4096,
        semantic_begin_id=1000,
        semantic_end_id=5095,
        **shape,
    )
    rotary_embedding._ROPE_DICT.clear()
    vllm_config = VllmConfig()
    vllm_config.scheduler_config.max_num_seqs = max_batch
    vllm_config.additional_config = dict(options or {})
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(vllm_config), torch.device(device):
            fast_ar = FishSpeechFastAR(vllm_config=vllm_config, config=config, slow_ar_config=slow)
    finally:
        torch.set_default_dtype(default)
    if device == "cpu":
        for module in fast_ar.modules():
            if hasattr(module, "quant_method"):
                module.quant_method._gemm_impl = default_unquantized_gemm
    fast_ar._compile_attempted = True
    fast_ar._disable_compile_for_graph = True
    randomize(fast_ar, seed=0)
    return fast_ar.eval().requires_grad_(False)


@torch.inference_mode()
def original_logits(fa, hid, sem, forced):
    """The original one-token path (``forward_one`` and its KV cache) with fixed codes.

    Returns the logits of steps 1..9 as [9, B, V], and the key and value caches.
    """
    cfg, B = fa.config, hid.shape[0]
    dt = fa.fast_embeddings.weight.dtype
    shape = (cfg.num_hidden_layers, B, cfg.num_key_value_heads, cfg.num_codebooks + 1, cfg.head_dim)
    k, v = (torch.zeros(shape, device=hid.device, dtype=dt) for _ in range(2))
    logits = []
    x = hid.to(dt)
    for pos in range(cfg.num_codebooks):
        h = fa.model.forward_one(x, torch.full((B,), pos, device=hid.device), k, v, pos)
        if pos > 0:
            logits.append(fa.fast_output(fa.fast_norm(h))[:, :RESIDUAL])
        if pos < cfg.num_codebooks - 1:
            x = fa.fast_embeddings(sem if pos == 0 else forced[:, pos])
    return torch.stack(logits), k, v


@torch.inference_mode()
def fused_logits(fused, hid, sem, forced):
    """Logits of steps 1..9 as [9, B, V]. The sampler gets logits that allow only the fixed code of each step."""
    B = hid.shape[0]
    codes = torch.empty(B, fused.groups, device=hid.device, dtype=torch.long)
    uniforms = torch.full((B, RESIDUAL), 0.5, device=hid.device)
    x = fused._first_rows(hid, sem)
    h = fused._pass(x, B, 2, 0).reshape(B, 2, -1)[:, 1]
    logits = []
    for step in range(1, fused.groups):
        if step > 1:
            h = fused._pass(x, B, 1, step)
        logits.append(fused._head(h))
        only = torch.full((B, RESIDUAL), float("-inf"), device=hid.device, dtype=torch.bfloat16)
        only.scatter_(1, forced[:, step : step + 1], 0.0)
        x = fused._sample(only, uniforms, codes, step, temperature=0.8, top_k=30, top_p=0.9)
    return torch.stack(logits)
