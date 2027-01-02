# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""C2 clock_off for the final eight Qwen3-VL Intent layers (Duo 1.2 Intent v2.1.3)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIRST_LAYER, HEAD_DIM, EXTRA_DIM = 56, 128, 16
CACHE_DIM, SCALE = HEAD_DIM + EXTRA_DIM, HEAD_DIM**-0.5
_NUM_C2_LAYERS, _NUM_Q_HEADS, _NUM_KV_HEADS, _VALID_TP_SIZES = 8, 64, 8, (1, 2, 4, 8)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _nonneg(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and int(v) >= 0


def load_clock(path: Path | str) -> dict[str, torch.Tensor]:
    """Load and strictly validate the eight-layer C2 clock_off checkpoint on CPU."""
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    _req(isinstance(raw, Mapping) and isinstance(raw.get("clock"), Mapping), "C2 clock must contain 'clock'")
    state = dict(raw["clock"])
    shapes = {"q.weight": (EXTRA_DIM, HEAD_DIM), "k.weight": (EXTRA_DIM, HEAD_DIM), "gate": (_NUM_Q_HEADS,)}
    expected = {f"{i}.{n}": s for i in range(_NUM_C2_LAYERS) for n, s in shapes.items()}
    _req(set(state) - {f"{i}.freq" for i in range(_NUM_C2_LAYERS)} == set(expected), "C2 clock key mismatch")
    for k, shape in expected.items():
        v = state[k]
        ok = isinstance(v, torch.Tensor) and v.shape == shape and v.dtype == torch.float32
        _req(ok and bool(torch.isfinite(v).all()), f"Invalid C2 parameter {k}")
    return state


class C2Mask(nn.Module):
    """One fixed-address bool buffer shared by all layers and graph sizes on this worker."""

    def __init__(self, capacity: int, device: torch.device | str) -> None:
        super().__init__()
        _req(type(capacity) is int and capacity > 0, "C2 mask capacity must be positive int")
        self.register_buffer("enabled", torch.zeros(capacity, device=device, dtype=torch.bool), persistent=False)

    def prepare(
        self,
        computed: Sequence[int] | np.ndarray,
        scheduled: Sequence[int] | np.ndarray,
        extra_args: Sequence[Mapping[str, Any]],
    ) -> None:
        self.enabled.zero_()
        _req(len(computed) == len(scheduled) == len(extra_args), "C2 mask inputs must have equal lengths")
        cap, spans, off = self.enabled.numel(), [], 0
        for done, size, args in zip(computed, scheduled, extra_args, strict=True):
            _req(_nonneg(done) and _nonneg(size) and isinstance(args, Mapping), "Invalid C2 batch entry")
            start = args.get("intent_first_user")
            _req(type(start) is int and start >= 0, "C2 requires nonnegative int intent_first_user")
            assert type(start) is int
            d, s = int(done), int(size)
            end = off + s
            _req(end <= cap, "C2 schedule exceeds mask capacity")
            if (first := off + min(s, max(0, start - d))) < end:
                spans.append((first, end))
            off = end
        for first, end in spans:
            self.enabled[first:end].fill_(True)


class ClockOff(nn.Module):
    """Unrotated extra Q/K projections with contiguous TP-sharded FP32 gates."""

    def __init__(
        self, state: Mapping[str, torch.Tensor], layer: int, tp: int, rank: int, device: Any, dtype: torch.dtype
    ) -> None:
        super().__init__()
        ok_ly = type(layer) is int and FIRST_LAYER <= layer < FIRST_LAYER + _NUM_C2_LAYERS
        _req(ok_ly and type(tp) is int and tp in _VALID_TP_SIZES and type(rank) is int and 0 <= rank < tp, "Bad C2 TP")
        key = f"{layer - FIRST_LAYER}."
        for n in ("q", "k"):
            w = state[f"{key}{n}.weight"].to(device=device, dtype=dtype).contiguous()
            self.register_buffer(n, w, persistent=False)
        gate = state[f"{key}gate"].chunk(tp)[rank].to(device=device, dtype=torch.float32).contiguous()
        self.register_buffer("gate", gate, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, enabled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        off = ~enabled[:, None, None]
        dq = F.linear(q, self.q).float() * self.gate[None, :, None] * math.sqrt(HEAD_DIM / EXTRA_DIM)
        return dq.masked_fill(off, 0).to(q.dtype), F.linear(k, self.k).masked_fill(off, 0)


class C2Attention(nn.Module):
    """Keep base projection names so native weight loading and fixed LoRA still apply."""

    def __init__(self, original: Any, attention: nn.Module, branch: ClockOff, mask: C2Mask) -> None:
        super().__init__()
        for attr in ("qkv_proj", "o_proj", "q_norm", "k_norm", "rotary_emb", "q_size", "kv_size"):
            setattr(self, attr, getattr(original, attr))
        self.attn, self.branch, self.mask = attention, branch, mask

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        n = q.shape[0]
        q, k = self.q_norm(q.view(n, -1, HEAD_DIM)), self.k_norm(k.view(n, -1, HEAD_DIM))
        dq, dk = self.branch(q, k, self.mask.enabled[:n])  # Project before in-place rotary.
        qr, kr = self.rotary_emb(positions, q.flatten(1), k.flatten(1))
        q, k = torch.cat((qr.view_as(q), dq), dim=-1), torch.cat((kr.view_as(k), dk), dim=-1)
        v = F.pad(v.view(n, -1, HEAD_DIM), (0, EXTRA_DIM))
        heads = self.attn(q.flatten(1), k.flatten(1), v.flatten(1)).view(n, -1, CACHE_DIM)[..., :HEAD_DIM]
        return self.o_proj(heads.flatten(1))[0]


def install_c2(decoder: Any, config: Any, path: Path | str) -> C2Mask:
    """Validate the 64-layer decoder and transactionally install C2 clock_off on layers 56..63."""
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.attention import Attention

    tp, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    ok = len(decoder.layers) == FIRST_LAYER + _NUM_C2_LAYERS and tp in _VALID_TP_SIZES and 0 <= rank < tp
    _req(ok, "C2 requires 64-layer decoder with contiguous TP heads")
    state, dev = load_clock(Path(path)), decoder.embed_tokens.weight.device
    reg, targets = config.compilation_config.static_forward_context, []
    for i in range(FIRST_LAYER, FIRST_LAYER + _NUM_C2_LAYERS):
        ly = decoder.layers[i]
        orig, old = ly.self_attn, ly.self_attn.attn
        geom = (old.head_size, old.num_heads * tp, old.num_kv_heads * tp)
        _req(geom == (HEAD_DIM, _NUM_Q_HEADS, _NUM_KV_HEADS), "C2 requires 64 Q and 8 KV heads of width 128")
        if reg.get(old.layer_name) is not old:
            raise RuntimeError("Unexpected Intent attention registration")
        targets.append((i, ly, orig, old))
    mask, touched = C2Mask(config.scheduler_config.max_num_batched_tokens, dev), []
    try:
        for i, ly, orig, old in targets:
            branch = ClockOff(state, i, tp, rank, dev, config.model_config.dtype)
            touched.append((ly, orig, old))
            del reg[old.layer_name]
            attn = Attention(
                old.num_heads,
                CACHE_DIM,
                SCALE,
                num_kv_heads=old.num_kv_heads,
                cache_config=config.cache_config,
                prefix=old.layer_name,
                attn_type=old.attn_type,
            )
            if reg.get(old.layer_name) is not attn:
                raise RuntimeError("Rebuilt C2 attention failed to register")
            ly.self_attn = C2Attention(orig, attn, branch, mask)
    except BaseException:
        for ly, orig, old in reversed(touched):
            ly.self_attn, reg[old.layer_name] = orig, old
        raise
    return mask
