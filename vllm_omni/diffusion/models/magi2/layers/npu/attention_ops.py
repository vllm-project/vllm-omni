# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Ascend fused packed attention for MAGI-2."""

from __future__ import annotations

import torch
import torch_npu

from ..native.attention_ops import varlen_attention_with_sink as native_varlen_attention_with_sink

_FP8_E4M3_MAX = 448.0
_INT8_MAX = 127.0


def _quantize_fp8(
    tensor: torch.Tensor,
    *,
    per_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize TND activations for the fused op's pseudo-quant modes.

    ``per_head=True`` matches ``query_quant_mode=3`` (per-token + per-head):
    the scale is ``amax`` over the head dim, shaped ``(1, H, S, 1)``.
    ``per_head=False`` matches ``key/value_quant_mode=1`` (per-token): the
    scale is ``amax`` over (heads, head_dim), shaped ``(1, S, 1, 1)``.

    Casts to the public ``torch.float8_e4m3fn``: tensor conversion to the
    ``torch_npu.float8_e4m3fn`` alias fails on the target runtime
    (torch_npu 2.10.0.post4 raises a spurious setDevice 107001 through the
    aclnnCast path) while every fused MX op accepts the public dtype.
    """
    value = tensor.float()
    if per_head:
        amax = value.abs().amax(dim=-1, keepdim=True)
        scale = amax.clamp_min(1e-12) / _FP8_E4M3_MAX
        scale_4d = scale.permute(1, 0, 2).unsqueeze(0).unsqueeze(-1)
    else:
        amax = value.abs().amax(dim=(1, 2), keepdim=True)
        scale = amax.clamp_min(1e-12) / _FP8_E4M3_MAX
        scale_4d = scale.unsqueeze(0).unsqueeze(-1)
    quantized = (value / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale_4d.contiguous().to(torch.float32)


def _quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize TND keys/values to symmetric INT8 with per-token scales.

    Matches ``key/value_quant_mode=1`` (per-token): the scale is ``amax``
    over (heads, head_dim), shaped ``(1, S, 1, 1)`` — the same convention
    as the FP8 per-token variant.
    """
    value = tensor.float()
    amax = value.abs().amax(dim=(1, 2), keepdim=True)
    scale = amax.clamp_min(1e-12) / _INT8_MAX
    scale_4d = scale.unsqueeze(0).unsqueeze(-1)
    quantized = torch.round(value / scale).clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)
    return quantized.contiguous(), scale_4d.contiguous().to(torch.float32)


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    fp8: bool = False,
    kv_int8: bool = False,
    kv_dtype: str | None = None,
) -> torch.Tensor:
    """Run Ascend fused-infer-attention-v2 with MAGI-2 sink semantics.

    ``kv_dtype`` carries the ``diffusion_kv_cache_dtype`` selection injected
    by the framework Attention layer (``extra["kv_cache_dtype"]``): ``None``
    keeps the validated BF16 fused path, ``"mxfp8"`` the fused MX recipe,
    ``"fp8"``/``"int8"`` the decomposed quantized-GEMM fallback. ``"mxfp8"``
    routes through the fused operator's MX quant modes (6/6/8 + paired E8M0
    scales; ~4% rel error vs fp32 at diffusion sequence lengths — pinned by
    tests/platforms/npu/quant/test_magi2_kv_quant_attention.py).
    """

    if fp8 and kv_int8:
        raise ValueError("fp8 and kv_int8 attention quantization are mutually exclusive")
    if kv_dtype is not None and (fp8 or kv_int8):
        raise ValueError("kv_dtype and the fp8/kv_int8 quant-config flags are mutually exclusive")
    # The fused NPU operator has no positive-softcap contract.
    if q.device.type != "npu" or softcap > 0:
        return native_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softcap=softcap,
            sink=sink,
            fp8=fp8,
            kv_int8=kv_int8,
            kv_dtype=kv_dtype,
        )
    del max_seqlen_q, max_seqlen_k
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("packed attention expects q/k/v shaped [tokens,heads,dim]")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("query and key cumulative-length arrays must contain the same batch count")

    actual_q = cu_seqlens_q.tolist()[1:]
    actual_kv = cu_seqlens_k.tolist()[1:]
    learnable_sink = None
    if sink is not None and sink.numel() > 0:
        if sink.ndim != 2 or sink.shape[-1] != q.shape[1]:
            raise ValueError(
                f"attention sink must be [num_sink,query_heads], got {tuple(sink.shape)} for {q.shape[1]} heads"
            )
        # The Ascend op accepts one zero-value sink logit per query head.
        # logsumexp exactly folds multiple MAGI sink logits into that one logit.
        learnable_sink = torch.logsumexp(sink.float(), dim=0)
        learnable_sink = learnable_sink.to(device=q.device, dtype=torch.bfloat16).contiguous()

    if fp8:
        quant_kwargs = _fp8_attention_kwargs(q, k, v)
    elif kv_int8:
        quant_kwargs = _int8_attention_kwargs(q, k, v)
    else:
        quant_kwargs = {}
    if quant_kwargs:
        q = quant_kwargs.pop("query", q)
        k = quant_kwargs.pop("key", k)
        v = quant_kwargs.pop("value", v)
    if kv_dtype == "mxfp8":
        return _varlen_attention_mxfp8_native(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            sink=sink,
            softmax_scale=q.shape[-1] ** -0.5,
        )
    if kv_dtype:
        return _varlen_attention_quant_compute(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            softcap=softcap,
            sink=sink,
            method=kv_dtype,
        )
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    output, _ = torch_npu.npu_fused_infer_attention_score_v2(
        q,
        k,
        v,
        actual_seq_qlen=actual_q,
        actual_seq_kvlen=actual_kv,
        learnable_sink=learnable_sink,
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=q.shape[-1] ** -0.5,
        input_layout="TND",
        sparse_mode=0,
        return_softmax_lse=False,
        **quant_kwargs,
    )
    return output


def _fp8_attention_kwargs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """FP8 q/k/v with per-token(+per-head for Q) dequant scales for the fused op.

    Experimental: the CANN operator documents query_quant_mode=3 (per-token +
    per-head) as the only supported query mode and key/value_quant_mode=1
    (per-token) for the prefill (Q_S>=2) case.

    Hardware status (validated 2026-12-03 on 950PR / CANN 9.2.1 /
    torch_npu 2.10.0.post4): the fused op **rejects every FP8 pseudo-quant
    variant for MAGI-2's shapes** — aclnn 56100 under ``input_layout="TND"``
    at any S, and 561002 under BSND, with S as small as 8 — so this path is
    dead on the current runtime and ``attention_fp8`` must stay False for
    serving. Re-probe before re-enabling on a newer CANN.
    """
    q_fp8, q_scale = _quantize_fp8(q, per_head=True)
    k_fp8, k_scale = _quantize_fp8(k, per_head=False)
    v_fp8, v_scale = _quantize_fp8(v, per_head=False)
    return {
        "query": q_fp8,
        "key": k_fp8,
        "value": v_fp8,
        "dequant_scale_query": q_scale,
        "dequant_scale_key": k_scale,
        "dequant_scale_value": v_scale,
        "query_quant_mode": 3,
        "key_quant_mode": 1,
        "value_quant_mode": 1,
    }


def _int8_attention_kwargs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """INT8 k/v with per-token dequant scales; the query stays BF16.

    The C8 route for MAGI-2 (``attention_kv_int8``): the model has no
    persistent KV cache — attention is recomputed each denoising step — so
    the quantization happens at the attention boundary, feeding the fused
    op's native INT8 pseudo-quant inputs. ``key/value_quant_mode=1``
    (per-token) is the documented prefill (Q_S>=2) mode; the query is left
    in BF16 as the minimal variant.

    Hardware status (validated 2026-12-03 on 950PR / CANN 9.2.1): the fused
    op enforces EZ0009 — *when key/value are INT8 and the antiquant mode is
    per-token or per-channel, the query's S axis must not exceed 16* — for
    every layout. MAGI-2's packed diffusion sequences (thousands of tokens)
    can never satisfy it, so this route is architecturally unavailable on
    this hardware regardless of CANN version bumps; it is retained only as
    the documented C8 semantics for runtimes that lift the S bound.
    """
    k_int8, k_scale = _quantize_int8(k)
    v_int8, v_scale = _quantize_int8(v)
    return {
        "key": k_int8,
        "value": v_int8,
        "dequant_scale_key": k_scale,
        "dequant_scale_value": v_scale,
        "key_quant_mode": 1,
        "value_quant_mode": 1,
    }


__all__ = ["varlen_attention_with_sink"]


def _varlen_attention_quant_compute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softcap: float,
    sink: torch.Tensor | None,
    method: str,
    query_chunk_size: int = 512,
) -> torch.Tensor:
    """Packed varlen attention whose two matmuls run on 8-bit GEMM kernels.

    ``method='fp8'`` quantizes operands to MX FP8 (per-32 E8M0) and calls
    ``npu_mx_quant_matmul``; ``method='int8'`` uses ``npu_dynamic_quant``
    per-token/per-channel operands with ``npu_int8_quant_matmul``. Softmax
    and the sink folding stay in fp32/bf16, mirroring
    ``native.torch_varlen_attention_with_sink`` exactly (per-segment scores,
    sink logits appended as extra score columns, query chunking to bound the
    materialized score matrix). The fused operator is bypassed because its
    own 8-bit modes are unavailable at diffusion sequence lengths on this
    runtime — see the ``kv_dtype`` parameter of ``varlen_attention_with_sink``.
    """
    if method not in ("fp8", "int8"):
        raise ValueError(f"unknown kv quant compute method {method!r}")
    from vllm_omni.quantization.int8_ops import npu_int8_quant_matmul, npu_int8_quantize
    from vllm_omni.quantization.mx_ops import npu_mx_quant_matmul, npu_mx_quantize

    def gemm(a_nk: torch.Tensor, w_nk: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """(M,K) @ (N,K)^T with BOTH operands quantized to 8-bit."""
        if method == "fp8":
            a_q, a_s = npu_mx_quantize(a_nk)
            w_q, w_s = npu_mx_quantize(w_nk)
            return npu_mx_quant_matmul(a_q, a_s, w_q, w_s, output_dtype=out_dtype)
        a_q, a_s = npu_int8_quantize(a_nk)
        w_q, w_s = npu_int8_quantize(w_nk)
        return npu_int8_quant_matmul(a_q, a_s, w_q.t().contiguous(), w_s, output_dtype=out_dtype)

    if k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if sink is not None and sink.numel() > 0:
        sink = sink.to(device=q.device, non_blocking=False)

    output = torch.empty_like(q)
    scale = q.shape[-1] ** -0.5
    for batch_idx in range(cu_seqlens_q.numel() - 1):
        q_start, q_end = (int(x) for x in cu_seqlens_q[batch_idx : batch_idx + 2].tolist())
        k_start, k_end = (int(x) for x in cu_seqlens_k[batch_idx : batch_idx + 2].tolist())
        k_seg = k[k_start:k_end]
        v_seg = v[k_start:k_end]
        for offset in range(0, max(1, q_end - q_start), query_chunk_size):
            chunk_end = min(offset + query_chunk_size, q_end - q_start)
            q_chunk = q[q_start + offset : q_start + chunk_end]
            for head in range(q.shape[1]):
                scores = gemm(q_chunk[:, head, :].contiguous(), k_seg[:, head, :].contiguous(), torch.bfloat16)
                scores = scores.float() * scale
                if softcap > 0:
                    scores = softcap * torch.tanh(scores / softcap)
                if sink is not None and sink.numel() > 0:
                    sink_scores = sink[:, head].float().unsqueeze(0).expand(scores.shape[0], -1)
                    probabilities = torch.softmax(torch.cat((scores, sink_scores), dim=1), dim=1)[..., : k_seg.shape[0]]
                else:
                    probabilities = torch.softmax(scores, dim=1)
                output[q_start + offset : q_start + chunk_end, head, :] = gemm(
                    probabilities.to(torch.bfloat16),
                    v_seg[:, head, :].t().contiguous(),
                    torch.bfloat16,
                )
    return output


def _varlen_attention_mxfp8_native(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sink: torch.Tensor | None,
    softmax_scale: float,
) -> torch.Tensor:
    """Packed varlen attention with MXFP8 Q/K/V on the fused operator.

    Mirrors MindIE-SD's ``_mxfp8_attention_forward`` recipe (probe17-validated
    on 950PR): a seeded orthogonal Q/K rotation (softmax-invariant) spreads
    outliers, then Q/K are quantized per-token and V per-head-dim to
    ``float8_e4m3fn`` with E8M0 block scales and enter the fused attention
    kernel through its MX quant modes (6/6/8) — genuine 8-bit compute, no
    score-matrix materialization.

    Two runtime constraints shape the plumbing: the MX modes reject
    ``learnable_sink``, and segment boundaries must be 64-aligned — the
    fused op validates the axis-0 value MX scale as ``[T/64, N, D, 2]``
    (EZ0009), so a 64-row scale block may never straddle two segments.
    Segments are therefore padded to 64-row storage with ALL-ZERO key and
    value rows. A zero pad key has logit exactly 0, so
    ``exp(lse_true) = exp(lse_padded) - n_pad`` recovers the uncontaminated
    softmax denominator in closed form, and a zero pad value contributes
    exactly ``exp(0) * 0 = 0`` to the numerator — no post-hoc output
    correction is needed beyond the LSE rescale (a nonzero V filler would
    inject ``n_pad * v_filler / Z`` into every output row; measured ~15%
    rel error at diffusion magnitudes, vs ~4% with zero pads). The
    zero-value-sink LSE correction (``correct_out_lse_with_sink``) then
    folds MAGI's sink logits.
    """
    import torch_npu

    from vllm_omni.platforms.npu.quant.kv_quant_npu import get_quant_attention_rotation

    from ..native.attention_ops import correct_out_lse_with_sink

    if not torch.equal(cu_seqlens_q, cu_seqlens_k):
        raise ValueError("the MXFP8 fused route requires identical query and key segment bounds")
    align = 64
    lens = [int(b - a) for a, b in zip(cu_seqlens_q.tolist(), cu_seqlens_q.tolist()[1:])]
    pads = [(-length) % align for length in lens]
    if any(pads):
        q_chunks, k_chunks, v_chunks, gather, padded_cu = [], [], [], [], [0]
        original_start = 0
        padded_start = 0
        for length, pad in zip(lens, pads):
            q_chunks.append(torch.nn.functional.pad(q[original_start : original_start + length], (0, 0, 0, 0, 0, pad)))
            k_chunks.append(torch.nn.functional.pad(k[original_start : original_start + length], (0, 0, 0, 0, 0, pad)))
            v_chunks.append(torch.nn.functional.pad(v[original_start : original_start + length], (0, 0, 0, 0, 0, pad)))
            gather.append(torch.arange(padded_start, padded_start + length, device=q.device))
            original_start += length
            padded_start += length + pad
            padded_cu.append(padded_start)
        q_padded = torch.cat(q_chunks).contiguous()
        k_padded = torch.cat(k_chunks).contiguous()
        v_padded = torch.cat(v_chunks).contiguous()
        gather_rows = torch.cat(gather)
        actual_cu = padded_cu
        pad_counts = torch.tensor(pads, device=q.device, dtype=torch.float32)
        pad_count_per_row = pad_counts.repeat_interleave(torch.tensor(lens, device=q.device))
    else:
        q_padded, k_padded, v_padded = q, k, v
        gather_rows = None
        actual_cu = [int(x) for x in cu_seqlens_q.tolist()]
        pad_count_per_row = None

    out_dtype = q.dtype
    rotation = get_quant_attention_rotation(q.device, q.dtype, q.shape[-1])
    q_rot = torch.matmul(q_padded, rotation)
    k_rot = torch.matmul(k_padded, rotation)
    q8, q_scale = torch_npu.npu_dynamic_mx_quant(q_rot, dst_type=torch.float8_e4m3fn, axis=-1)
    k8, k_scale = torch_npu.npu_dynamic_mx_quant(k_rot, dst_type=torch.float8_e4m3fn, axis=-1)
    v8, v_scale = torch_npu.npu_dynamic_mx_quant(v_padded, dst_type=torch.float8_e4m3fn, axis=0)

    output, lse = torch_npu.npu_fused_infer_attention_score_v2(
        q8,
        k8,
        v8,
        actual_seq_qlen=actual_cu,
        actual_seq_kvlen=actual_cu,
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=softmax_scale,
        input_layout="TND",
        sparse_mode=0,
        query_quant_mode=6,
        key_quant_mode=6,
        value_quant_mode=8,
        dequant_scale_query=q_scale,
        dequant_scale_key=k_scale,
        dequant_scale_value=v_scale,
        query_dtype=torch.float8_e4m3fn,
        key_dtype=torch.float8_e4m3fn,
        value_dtype=torch.float8_e4m3fn,
        dequant_scale_query_dtype=torch_npu.float8_e8m0fnu,
        dequant_scale_key_dtype=torch_npu.float8_e8m0fnu,
        dequant_scale_value_dtype=torch_npu.float8_e8m0fnu,
        out_dtype=out_dtype,
        return_softmax_lse=True,
    )

    lse_th = lse.squeeze(-1).float()
    if gather_rows is not None:
        output = output.index_select(0, gather_rows)
        lse_th = lse_th.index_select(0, gather_rows)
    if pad_count_per_row is not None:
        padded_exp = torch.exp(lse_th)
        true_exp = (padded_exp - pad_count_per_row.unsqueeze(-1)).clamp_min(torch.finfo(torch.float32).tiny)
        lse_th = torch.log(true_exp)
        ratio = torch.log(padded_exp.clamp_min(torch.finfo(torch.float32).tiny)) - lse_th
        output = output * torch.exp(ratio).unsqueeze(-1).to(output.dtype)

    if sink is not None and sink.numel() > 0:
        output, _ = correct_out_lse_with_sink(output, lse_th.transpose(0, 1).contiguous(), sink.to(output.device))
    return output
