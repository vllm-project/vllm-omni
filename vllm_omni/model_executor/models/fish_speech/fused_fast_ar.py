# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - Triton constexpr parameters use kernel-style capitals.
"""Fused Fast AR for Fish Speech S2 Pro (CUDA, BF16).

The design comes from the fused residual-codebook predictor for Qwen3-TTS
(``qwen3_tts/fused_code_predictor.py``): few GPU kernels per residual step,
with the attention kernel doing the RoPE, the cache write and the attention in
one launch. Differences from Qwen: Fish has no q/k norm, uses interleaved
(even/odd pair) RoPE, and predicts 9 residual codes after the semantic code.

The switch is the deploy YAML setting ``fish_speech_fused_fast_ar``. Off (the
default) means the original code runs unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F
from vllm import envs
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.triton_utils import tl, triton


@triton.jit
def _rope_interleaved(x_e, x_o, c, s):
    """Interleaved RoPE on one (even, odd) pair set, in fp32."""
    return x_e * c - x_o * s, x_o * c + x_e * s


@triton.jit
def _row_rsqrt(x_ptr, row, x_stride, eps, HID: tl.constexpr, HBLK: tl.constexpr):
    """rsqrt(mean(x[row]^2) + eps): the RMSNorm scale of one residual-stream row."""
    offs = tl.arange(0, HBLK)
    m = offs < HID
    x = tl.load(x_ptr + row * x_stride + offs, mask=m, other=0.0).to(tl.float32)
    return tl.rsqrt(tl.sum(x * x, axis=0) / HID + eps)


@triton.jit
def _fast_attn_kernel(
    qkv_ptr,
    kc_ptr,
    vc_ptr,
    cs_ptr,
    out_ptr,
    x_ptr,
    x_stride,
    first,
    scale,
    eps,
    NQ: tl.constexpr,
    H: tl.constexpr,
    KVH: tl.constexpr,
    HD: tl.constexpr,
    MAXP: tl.constexpr,
    BK: tl.constexpr,
    HID: tl.constexpr,
    HBLK: tl.constexpr,
):
    """Causal attention, one program per (user, query head, row), for positions first..first+NQ-1.

    ``qkv_ptr`` [B * NQ, (H + 2 * KVH) * HD] holds projections of the un-normalized rows
    ``x_ptr`` [B * NQ, HID] with the RMSNorm weight folded in; each row's RMSNorm scale is
    applied here. ``kc_ptr`` and ``vc_ptr`` are [Bmax, KVH, MAXP, HD], ``cs_ptr`` is
    [MAXP, HD] with cos in the first half of the columns and sin in the second, and
    ``out_ptr`` is [B * NQ, H * HD].

    The rotary pairs are (2i, 2i+1). Only the first query head of each group of
    H // KVH heads writes the cache, and each row is written once, by its own program.
    Keys and values of rows in this call come from registers, not from the cache.
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    qi = tl.program_id(2)
    kvh = h // (H // KVH)
    W: tl.constexpr = (H + 2 * KVH) * HD
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HALF)
    j = tl.arange(0, BK)
    p = first + qi
    row = (b * NQ + qi).to(tl.int64)
    cache = ((b * KVH + kvh) * MAXP).to(tl.int64) * HD
    dt = kc_ptr.dtype.element_ty

    old = (j < first)[:, None]
    kp = kc_ptr + cache + j[:, None] * HD + 2 * d[None, :]
    vp = vc_ptr + cache + j[:, None] * HD + 2 * d[None, :]
    k_e = tl.load(kp, mask=old, other=0.0).to(tl.float32)
    k_o = tl.load(kp + 1, mask=old, other=0.0).to(tl.float32)
    v_e = tl.load(vp, mask=old, other=0.0).to(tl.float32)
    v_o = tl.load(vp + 1, mask=old, other=0.0).to(tl.float32)

    cq = tl.load(cs_ptr + p * HD + d).to(tl.float32)
    sq = tl.load(cs_ptr + p * HD + HALF + d).to(tl.float32)
    qb = qkv_ptr + row * W + h * HD
    qraw_e = tl.load(qb + 2 * d).to(tl.float32)
    qraw_o = tl.load(qb + 2 * d + 1).to(tl.float32)
    rq = _row_rsqrt(x_ptr, row, x_stride, eps, HID, HBLK)
    qraw_e = qraw_e * rq
    qraw_o = qraw_o * rq
    qe, qo = _rope_interleaved(qraw_e, qraw_o, cq, sq)
    qe = qe.to(dt).to(tl.float32)
    qo = qo.to(dt).to(tl.float32)

    for n in tl.static_range(NQ):
        on = first + n
        rb = qkv_ptr + (b * NQ + n).to(tl.int64) * W
        cn = tl.load(cs_ptr + on * HD + d).to(tl.float32)
        sn = tl.load(cs_ptr + on * HD + HALF + d).to(tl.float32)
        kraw_e = tl.load(rb + (H + kvh) * HD + 2 * d).to(tl.float32)
        kraw_o = tl.load(rb + (H + kvh) * HD + 2 * d + 1).to(tl.float32)
        vraw_e = tl.load(rb + (H + KVH + kvh) * HD + 2 * d).to(tl.float32)
        vraw_o = tl.load(rb + (H + KVH + kvh) * HD + 2 * d + 1).to(tl.float32)
        rk = _row_rsqrt(x_ptr, (b * NQ + n).to(tl.int64), x_stride, eps, HID, HBLK)
        kraw_e = kraw_e * rk
        kraw_o = kraw_o * rk
        vraw_e = vraw_e * rk
        vraw_o = vraw_o * rk
        kn_e, kn_o = _rope_interleaved(kraw_e, kraw_o, cn, sn)
        kn_e = kn_e.to(dt).to(tl.float32)
        kn_o = kn_o.to(dt).to(tl.float32)
        vne = vraw_e.to(dt).to(tl.float32)
        vno = vraw_o.to(dt).to(tl.float32)
        sel = (j == on)[:, None]
        k_e = tl.where(sel, kn_e[None, :], k_e)
        k_o = tl.where(sel, kn_o[None, :], k_o)
        v_e = tl.where(sel, vne[None, :], v_e)
        v_o = tl.where(sel, vno[None, :], v_o)
        wm = (d < HALF) & (qi == n) & (h % (H // KVH) == 0)
        tl.store(kc_ptr + cache + on * HD + 2 * d, kn_e.to(dt), mask=wm)
        tl.store(kc_ptr + cache + on * HD + 2 * d + 1, kn_o.to(dt), mask=wm)
        tl.store(vc_ptr + cache + on * HD + 2 * d, vne.to(dt), mask=wm)
        tl.store(vc_ptr + cache + on * HD + 2 * d + 1, vno.to(dt), mask=wm)

    km = j <= p
    s = (tl.sum(k_e * qe[None, :], axis=1) + tl.sum(k_o * qo[None, :], axis=1)) * scale
    s = tl.where(km, s, -float("inf"))
    e = tl.exp(s - tl.max(s, axis=0))
    e = tl.where(km, e, 0.0)
    w = e / tl.sum(e, axis=0)
    ob = out_ptr + row * (H * HD) + h * HD
    tl.store(ob + 2 * d, tl.sum(v_e * w[:, None], axis=0).to(dt))
    tl.store(ob + 2 * d + 1, tl.sum(v_o * w[:, None], axis=0).to(dt))


@triton.jit
def _silu_mul_rms_kernel(
    gu_ptr,
    x_ptr,
    x_stride,
    out_ptr,
    eps,
    N: tl.constexpr,
    BN: tl.constexpr,
    HID: tl.constexpr,
    HBLK: tl.constexpr,
):
    """SiLU(gate) * up [rows, N] from ``gu_ptr`` [rows, 2 * N], scaled by the RMSNorm of ``x_ptr`` [rows, HID]."""
    row = tl.program_id(0).to(tl.int64)
    r = _row_rsqrt(x_ptr, row, x_stride, eps, HID, HBLK)
    offs = tl.program_id(1) * BN + tl.arange(0, BN)
    m = offs < N
    g = tl.load(gu_ptr + row * 2 * N + offs, mask=m, other=0.0).to(tl.float32) * r
    u = tl.load(gu_ptr + row * 2 * N + N + offs, mask=m, other=0.0).to(tl.float32) * r
    dt = out_ptr.dtype.element_ty
    sg = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
    tl.store(out_ptr + row * N + offs, (sg * u).to(dt), mask=m)


@triton.jit
def _fish_sample_kernel(
    logits_ptr,
    u_ptr,
    u_stride,
    codes_ptr,
    step,
    G: tl.constexpr,
    table_ptr,
    next_ptr,
    inv_temperature,
    top_p,
    V: tl.constexpr,
    TOPK: tl.constexpr,
    TOPP_ON: tl.constexpr,
    HID: tl.constexpr,
    HBLK: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    """Temperature, top-k, top-p and the draw for one row, then the next input row.

    ``logits_ptr`` [B, V] is BF16 and stays BF16 after the temperature, as in the original
    sampler. ``u_ptr`` [B, V] holds uniforms, clamped away from 0 and 1 to keep the scores
    finite. The code goes to column ``step`` of ``codes_ptr`` [B, G] and, with HAS_NEXT,
    its row of ``table_ptr`` [vocab, HID] goes to ``next_ptr`` [B, HID].

    Top-k keeps every value equal to the k-th largest (ties kept), found by bisection
    over the BF16 order keys. Top-p keeps a code while the probability mass ranked
    above it is below top_p, found by bisection over the float bits of the probabilities
    (after top-k), with no sort. Codes that tie exactly at the top-p cutoff are kept
    together, and the best code is always kept. The draw is the Gumbel-max trick: argmax of scaled logit - log(-log u).
    """
    row = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, V)
    u = tl.load(u_ptr + row * u_stride + idx)
    value = tl.load(logits_ptr + row * V + idx)
    scaled = (value.to(tl.float32) * inv_temperature).to(value.dtype)
    sf = scaled.to(tl.float32)
    keep = idx >= 0
    if TOPK > 0:
        bits = scaled.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        bits = tl.where((bits & 0x7FFF) == 0, 0, bits)
        key = tl.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)
        the = 0
        for bit in tl.static_range(15, -1, -1):
            cand = the | (1 << bit)
            cnt = tl.sum((key >= cand).to(tl.int32), axis=0)
            the = tl.where(cnt >= TOPK, cand, the)
        keep = key >= the
    sf = tl.where(keep, sf, -float("inf"))
    mx = tl.max(sf, axis=0)
    pf = tl.where(keep, tl.exp(sf - mx), 0.0)
    if TOPP_ON:
        total = tl.sum(pf, axis=0)
        thr = top_p * total
        pk = pf.to(tl.int32, bitcast=True)
        lo = 0
        for bit in tl.static_range(30, -1, -1):
            cand = lo | (1 << bit)
            mass = tl.sum(tl.where(pk >= cand, pf, 0.0), axis=0)
            lo = tl.where(mass >= thr, cand, lo)
        keep = keep & (((pk >= lo) & (pf > 0.0)) | (pf == 1.0))
    uc = tl.minimum(tl.maximum(u, 1e-30), 1.0 - 1e-7)
    score = tl.where(keep, sf - tl.log(-tl.log(uc)), -float("inf"))
    max_score = tl.max(score, axis=0)
    code = tl.min(tl.where(score == max_score, idx, V - 1), axis=0)
    tl.store(codes_ptr + row * G + step, code.to(tl.int64))
    if HAS_NEXT:
        c = tl.arange(0, HBLK)
        m = c < HID
        e = tl.load(table_ptr + code.to(tl.int64) * HID + c, mask=m, other=0.0)
        tl.store(next_ptr + row * HID + c, e, mask=m)


@triton.jit
def _rms_rows_kernel(x_ptr, x_stride, w_ptr, out_ptr, eps, HID: tl.constexpr, HBLK: tl.constexpr):
    """RMSNorm of whole rows, for any width HID up to the power of two HBLK."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, HBLK)
    m = offs < HID
    x = tl.load(x_ptr + row * x_stride + offs, mask=m, other=0.0).to(tl.float32)
    dt = out_ptr.dtype.element_ty
    y = (x * tl.rsqrt(tl.sum(x * x, axis=0) / HID + eps)).to(dt).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * HID + offs, (w * y).to(dt), mask=m)


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _check_logits(logits: torch.Tensor, temperature: float) -> None:
    """Fail on the logits that make ``torch.multinomial`` fail, without waiting for the GPU."""
    peak = logits.amax(-1) * (1.0 / max(temperature, 1e-6))
    torch._assert_async(torch.isfinite(peak).all(), "probability tensor contains either `inf`, `nan` or element < 0")


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return linear_batch_invariant(x, weight) if envs.VLLM_BATCH_INVARIANT else F.linear(x, weight)


def _add_linear_(x: torch.Tensor, update: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Add the projected ``update`` to ``x`` in place. vLLM's batch invariant mode does not cover ``addmm_``."""
    if envs.VLLM_BATCH_INVARIANT:
        return x.add_(linear_batch_invariant(update, weight))
    return x.addmm_(update, weight.t())


class FusedFastAR:
    """Execution object built from a loaded ``FishSpeechFastAR``.

    Built once per model, with cache and buffers sized for ``max_batch``.
    Captured CUDA graphs keep the addresses of its weight tensors, so a reload
    must go through ``refresh_weights`` instead of building a new object.
    """

    RESIDUAL_CODEBOOK_SIZE = 1024

    def __init__(self, fast_ar, max_batch: int) -> None:
        cfg = fast_ar.config
        self.hidden = int(cfg.hidden_size)
        self.heads = int(cfg.num_attention_heads)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.groups = int(cfg.num_codebooks)
        self.max_pos = self.groups + 1
        self.n_layers = int(cfg.num_hidden_layers)
        self.eps = float(cfg.rms_norm_eps)
        self.scale = self.head_dim**-0.5
        self.max_batch = int(max_batch)
        self.attn_keys = _next_power_of_2(self.max_pos)

        layer0 = fast_ar.model.layers[0].self_attn
        dev = layer0.qkv_proj.weight.device
        dt = torch.bfloat16
        self.device = dev
        self.dtype = dt
        self.hid_blk = _next_power_of_2(self.hidden)
        self._weights = dict(self._prepared_weights(fast_ar))
        self.layers = [
            {name: self._weights[f"layers.{i}.{name}"] for name in ("qkv", "o", "gu", "down")}
            for i in range(self.n_layers)
        ]
        self.cs = self._weights["cos_sin"]
        self.embed = self._weights["embed"]
        self.norm_w = self._weights["norm"]
        self.head_w = self._weights["head"]
        self.k_cache = torch.zeros(
            self.n_layers, self.max_batch, self.kv_heads, self.max_pos, self.head_dim, device=dev, dtype=dt
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self._dummy = torch.zeros(1, device=dev, dtype=dt)

    def _prepared_weights(self, fast_ar) -> Iterator[tuple[str, torch.Tensor]]:
        """The tensors the kernels read, with each RMSNorm weight folded into the projection after it."""
        dt = self.dtype
        rope = fast_ar.model.layers[0].self_attn.rotary_emb.cos_sin_cache
        yield "cos_sin", rope[: self.max_pos].to(device=self.device, dtype=dt).contiguous()
        for i, layer in enumerate(fast_ar.model.layers):
            ln1 = layer.input_layernorm.weight.detach().float()
            ln2 = layer.post_attention_layernorm.weight.detach().float()
            qkv = layer.self_attn.qkv_proj.weight.detach().float()
            gu = layer.mlp.gate_up_proj.weight.detach().float()
            yield f"layers.{i}.qkv", (qkv * ln1[None, :]).to(dt).contiguous()
            yield f"layers.{i}.o", layer.self_attn.o_proj.weight.detach().to(dt).contiguous()
            yield f"layers.{i}.gu", (gu * ln2[None, :]).to(dt).contiguous()
            yield f"layers.{i}.down", layer.mlp.down_proj.weight.detach().to(dt).contiguous()
        yield "embed", fast_ar.fast_embeddings.weight.detach().to(dt)
        yield "norm", fast_ar.fast_norm.weight.detach().to(dt)
        yield "head", fast_ar.fast_output.weight.detach()[: self.RESIDUAL_CODEBOOK_SIZE].to(dt)

    @torch.no_grad()
    def refresh_weights(self, fast_ar) -> None:
        """Copy reloaded weights into the existing tensors, which captured CUDA graphs still read."""
        for name, tensor in self._prepared_weights(fast_ar):
            self._weights[name].copy_(tensor)

    def _attend(self, x: torch.Tensor, li: int, B: int, nq: int, first: int) -> torch.Tensor:
        """One attention block, updating the residual stream ``x`` in place."""
        L = self.layers[li]
        qkv = _linear(x, L["qkv"])
        att = torch.empty(x.shape[0], self.heads * self.head_dim, device=x.device, dtype=x.dtype)
        _fast_attn_kernel[(B, self.heads, nq)](
            qkv,
            self.k_cache[li],
            self.v_cache[li],
            self.cs,
            att,
            x,
            x.stride(0),
            first,
            self.scale,
            self.eps,
            NQ=nq,
            H=self.heads,
            KVH=self.kv_heads,
            HD=self.head_dim,
            MAXP=self.max_pos,
            BK=self.attn_keys,
            HID=self.hidden,
            HBLK=self.hid_blk,
            num_warps=1,
        )
        return _add_linear_(x, att, L["o"])

    def _mlp(self, x: torch.Tensor, li: int) -> torch.Tensor:
        """SiLU-gated MLP, updating the residual stream ``x`` in place."""
        L = self.layers[li]
        gu = _linear(x, L["gu"])
        rows = x.shape[0]
        inter = gu.shape[1] // 2
        act = torch.empty(rows, inter, device=x.device, dtype=x.dtype)
        _silu_mul_rms_kernel[(rows, triton.cdiv(inter, 1024))](
            gu, x, x.stride(0), act, self.eps, N=inter, BN=1024, HID=self.hidden, HBLK=self.hid_blk
        )
        return _add_linear_(x, act, L["down"])

    def _pass(self, x: torch.Tensor, B: int, nq: int, first: int) -> torch.Tensor:
        """Run every layer on ``nq`` rows per user (user-major), writing cache slots from ``first`` on."""
        for li in range(self.n_layers):
            x = self._attend(x, li, B, nq, first)
            x = self._mlp(x, li)
        return x

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        hf = torch.empty(h.shape[0], self.hidden, device=h.device, dtype=h.dtype)
        _rms_rows_kernel[(h.shape[0],)](
            h, h.stride(0), self.norm_w, hf, self.eps, HID=self.hidden, HBLK=self.hid_blk, num_warps=4
        )
        return _linear(hf, self.head_w)

    def _first_rows(self, slow_ar_hidden: torch.Tensor, semantic_code: torch.Tensor) -> torch.Tensor:
        """The two input rows of each user: the Slow AR hidden state, then the semantic code."""
        batch = int(slow_ar_hidden.shape[0])
        hidden = slow_ar_hidden.reshape(batch, self.hidden).to(self.dtype)
        embedded = self.embed[semantic_code.reshape(batch)]
        return torch.stack((hidden, embedded), dim=1).reshape(2 * batch, self.hidden)

    def _sample(
        self,
        logits: torch.Tensor,
        uniforms: torch.Tensor,
        codes: torch.Tensor,
        step: int,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """Draw code ``step`` into ``codes`` and return the next input rows (unused after the last step)."""
        batch = int(logits.shape[0])
        last = step == self.groups - 1
        next_rows = self._dummy if last else torch.empty(batch, self.hidden, device=self.device, dtype=self.dtype)
        _fish_sample_kernel[(batch,)](
            logits,
            uniforms,
            uniforms.stride(0),
            codes,
            step,
            self.groups,
            self.embed,
            next_rows,
            1.0 / max(temperature, 1e-6),
            top_p,
            V=self.RESIDUAL_CODEBOOK_SIZE,
            TOPK=min(top_k, self.RESIDUAL_CODEBOOK_SIZE) if top_k > 0 else 0,
            TOPP_ON=top_p < 1.0,
            HID=self.hidden,
            HBLK=self.hid_blk,
            HAS_NEXT=not last,
            num_warps=4,
        )
        return next_rows

    @torch.inference_mode()
    def run(
        self,
        slow_ar_hidden: torch.Tensor,
        semantic_code: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        generator: torch.Generator | Sequence[torch.Generator | None] | None,
    ) -> torch.Tensor:
        """Predict the codes [B, groups] of one frame; ``semantic_code`` (a codebook index) is code 0.

        ``generator`` draws the noise of the whole batch. A list has one per row, so that the noise of a request
        does not depend on its batch.
        """
        batch = int(slow_ar_hidden.shape[0])
        codes = torch.empty(batch, self.groups, device=self.device, dtype=torch.long)
        codes[:, 0] = semantic_code
        uniforms = torch.empty(
            batch, self.groups - 1, self.RESIDUAL_CODEBOOK_SIZE, device=self.device, dtype=torch.float32
        )
        if isinstance(generator, Sequence):
            for row, gen in zip(uniforms, generator, strict=True):
                row.uniform_(generator=gen)
        else:
            uniforms.uniform_(generator=generator)
        step_logits = []
        x = self._first_rows(slow_ar_hidden, semantic_code)
        h = self._pass(x, batch, 2, 0).reshape(batch, 2, self.hidden)[:, 1]
        for step in range(1, self.groups):
            if step > 1:
                h = self._pass(x, batch, 1, step)
            step_logits.append(self._head(h))
            x = self._sample(
                step_logits[-1], uniforms[:, step - 1], codes, step, temperature=temperature, top_k=top_k, top_p=top_p
            )
        _check_logits(torch.stack(step_logits), temperature)
        return codes

    @torch.inference_mode()
    def warmup(self, batch_sizes: tuple[int, ...]) -> None:
        """Run every kernel variant once, so none is compiled during serving or graph capture.

        Uses its own generator, so the default random state is not changed.
        """
        gen = torch.Generator(device=self.device)
        gen.manual_seed(0)
        for batch in sorted({int(b) for b in batch_sizes if 1 <= int(b) <= self.max_batch}):
            hid = torch.zeros(batch, self.hidden, device=self.device, dtype=self.dtype)
            sem = torch.zeros(batch, device=self.device, dtype=torch.long)
            self.run(hid, sem, temperature=0.8, top_k=30, top_p=0.9, generator=gen)
        torch.accelerator.synchronize(self.device)
