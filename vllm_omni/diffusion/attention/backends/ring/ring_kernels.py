# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2024, Jiarui Fang.
# Adapted from https://github.com/feifeibear/long-context-attention

import functools
import math

import torch

from vllm_omni.diffusion.attention.backends.utils.fa import vllm_flash_attn_dense_with_lse
from vllm_omni.platforms.xpu.sycl_pure_owner import require_deepklox_pure_owner

from .ring_globals import (
    HAS_AITER,
    HAS_DEEPSYMM_RING_ATTN,
    HAS_FA3,
    HAS_FA4,
    HAS_FLASH_ATTN,
    HAS_FLASHINFER,
    HAS_KLOX_SAGE_V3,
    HAS_KLOX_SAGE_V3_PREQUANT,
    HAS_KLOX_SAGE_V3_PURE,
    HAS_KLOX_SAGE_V3_PURE_PREQUANT,
    bundled_flash_attn_version,
    fa3_fwd_func,
    fa4_attn_func,
)

if HAS_DEEPSYMM_RING_ATTN:
    from deep_symm.ring_attn import ring_attn_ipc_forward

_scaled_dot_product_flash_attention = torch.ops.aten._scaled_dot_product_flash_attention
_scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention

try:
    import torch_musa  # noqa: F401

    _scaled_dot_product_flash_attention = torch.ops.aten._scaled_dot_product_attention_flash_musa
    _scaled_dot_product_efficient_attention = None
except ModuleNotFoundError:
    pass

if HAS_AITER:
    from aiter import flash_attn_func as flash_attn_func_aiter

if HAS_FLASH_ATTN:
    import flash_attn
    from flash_attn.flash_attn_interface import _flash_attn_forward

if HAS_FLASHINFER:
    from flashinfer.prefill import single_prefill_with_kv_cache

_LOG2_E = math.log2(math.e)


def _describe_ring_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str:
    """One line per tensor: enough to tell *why* the DeepSymm ring kernel refused its inputs.

    With precision="fp8" the kernel derives a per-tensor E4M3 scale from
    ``amax(|t|)`` itself and rejects a non-finite amax with ``pure FP8 ring
    attention requires finite Q/K/V values``, which names neither the tensor nor
    the cause. A NaN or Inf anywhere in the tensor means the blame is upstream
    numerics (a quantized GEMM, a norm, a rope) and the attention call is just
    the messenger. An all-zero tensor is accepted (scale 1.0) but still points
    at weight loading, so it is worth reporting alongside.

    Reporting ``amax`` and the zero/NaN/Inf counts separates those in one run instead of
    one bisect. This forces a device sync, so it is only ever called on the failure path.
    """
    parts = []
    for name, t in (("q", q), ("k", k), ("v", v)):
        flat = t.detach().float().reshape(-1)
        finite = torch.isfinite(flat)
        n_nan = int(torch.isnan(flat).sum())
        n_inf = int((~finite & ~torch.isnan(flat)).sum())
        n_zero = int((flat == 0).sum())
        # amax over the finite subset only, so one NaN does not hide the real range.
        amax_finite = float(flat[finite].abs().amax()) if bool(finite.any()) else float("nan")
        parts.append(
            f"{name}: dtype={t.dtype} shape={tuple(t.shape)} numel={flat.numel()} "
            f"nan={n_nan} inf={n_inf} zero={n_zero} amax_finite={amax_finite:.6g}"
        )
    return "\n  ".join(parts)


# vLLM-Omni precision names -> DeepSymm ring_attn_ipc_forward precision names.
# "fp8_pertensor" is the alias used by the fp8_sycl_tla KV cache dtype;
# DeepSymm calls it "fp8".
_DEEPSYMM_RING_PRECISION = {
    "bf16": "bf16",
    "fp8_pertensor": "fp8",
    "fp8": "fp8",
    "fp8_mixed": "fp8_mixed",
    "mxfp4": "mxfp4",
    # SageAttention V2 MXFP8 (E4M3 Q/K/P/V, UE8M0 block scales).
    "mxfp8": "mxfp8",
}

# The single-card SAGE_ATTN_FALLBACK=mxfp8 call's options (sage_attn3.py forward_xpu:
# smooth_v, rh128 Q/K rotation, seed 42), passed explicitly so the ring computes the same
# thing even if DeepSymm's defaults move. Only for "mxfp8"; older rings take no such kwargs.
_DEEPSYMM_MXFP8_KWARGS = {"smooth_v": True, "qk_rotation": "rh128", "rotation_seed": 42}


def deepsymm_ring_attn_forward(
    process_group,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy="front",
    valid_kv_lens=None,
    precision="bf16",
    scale_q=None,
    scale_k=None,
    scale_v=None,
):
    """Run the DeepSymm XE3 IPC ring kernel on Intel XPU."""
    if not HAS_DEEPSYMM_RING_ATTN:
        raise RuntimeError(
            "DeepSymm IPC ring attention is not available; install deep_symm built with DEEPSYMM_ENABLE_RING_ATTN=1"
        )
    deepsymm_precision = _DEEPSYMM_RING_PRECISION.get(precision.lower())
    if deepsymm_precision is None:
        raise ValueError(
            f"DeepSymm ring attention does not support precision={precision!r}; "
            f"use one of {sorted(_DEEPSYMM_RING_PRECISION)}"
        )
    # DeepSymm quantizes BF16 inputs itself and takes no prequantized E4M3
    # inputs, so a caller-supplied scale would be silently dropped.
    if any(scale is not None for scale in (scale_q, scale_k, scale_v)):
        raise ValueError("DeepSymm ring attention takes no scale_q/scale_k/scale_v; pass BF16 Q/K/V")

    try:
        return ring_attn_ipc_forward(
            process_group=process_group,
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            joint_tensor_key=joint_tensor_key,
            joint_tensor_value=joint_tensor_value,
            joint_strategy=joint_strategy,
            return_softmax_lse=True,
            valid_kv_lens=valid_kv_lens,
            precision=deepsymm_precision,
            **(_DEEPSYMM_MXFP8_KWARGS if deepsymm_precision == "mxfp8" else {}),
        )
    except Exception as exc:
        # The kernel's own rejection of bad inputs is indistinguishable between
        # "upstream handed us NaN" and "upstream handed us zeros". Describing the
        # inputs here is free on the happy path and turns the next occurrence into a
        # diagnosis rather than a bisect; see _describe_ring_qkv.
        try:
            detail = _describe_ring_qkv(q, k, v)
        except Exception as probe_exc:  # never let the probe replace the real error
            detail = f"<input probe failed: {probe_exc!r}>"
        message = (
            f"{exc}\nDeepSymm ring attention inputs (precision={precision!r} -> {deepsymm_precision!r}):\n  {detail}"
        )
        try:
            # Keep the original type so existing handlers still match; fall back to
            # RuntimeError for exceptions whose __init__ takes more than a message.
            enriched = type(exc)(message)
        except Exception:
            enriched = RuntimeError(message)
        raise enriched from exc


def _check_klox_sage_v3_args(q, k, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes):
    """Reject what sageattn_v3_hybrid cannot see; shared by the fused and the prequant ring path."""
    if causal:
        raise ValueError("sageattn_v3_hybrid is non-causal; ring attention with causal=True cannot use it")
    if dropout_p:
        raise ValueError("sageattn_v3_hybrid does not support dropout")
    if window_size not in ((-1, -1), None):
        raise ValueError(f"sageattn_v3_hybrid does not support a sliding window, got {window_size}")
    if softcap:
        raise ValueError("sageattn_v3_hybrid does not support softcap")
    if alibi_slopes is not None:
        raise ValueError("sageattn_v3_hybrid does not support alibi slopes")
    if q.dim() != 4:
        raise ValueError(f"sageattn_v3_hybrid needs rank-4 (bs, seqlen, nhead, headdim) inputs, got {tuple(q.shape)}")

    _bs, s_q, _h_q, d = q.shape
    # K/V longer than Q is a joint K/V prefix, prepended to the first ring block (Qwen-Image-2.1's text
    # prefix); the deepklox kernels take Skv > Sq. Shorter K/V is a trimmed padded shard, which they cannot.
    if k.shape[1] < s_q:
        raise ValueError(
            f"sageattn_v3_hybrid requires Skv >= Sq, got Sq={s_q} Skv={k.shape[1]}. Under ring this means "
            "unequal shards (sequence-parallel padding), which is not supported."
        )
    # The scale is hard-wired inside the kernel, so a caller-supplied one that
    # differs would be silently dropped.
    if softmax_scale is not None and abs(softmax_scale - d**-0.5) > 1e-6:
        raise ValueError(f"sageattn_v3_hybrid hard-wires scale=1/sqrt({d}); got softmax_scale={softmax_scale}")


def klox_sage_v3_hybrid_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    """deepklox SageAttention V3 Hybrid (MXFP4 E2M1 QK^T + MXFP8 E4M3 P/V) as a
    Ring Attention block kernel, on Intel XPU (Xe3P).

    q/k/v are (bs, seqlen, nhead, headdim), i.e. the kernel's NHD layout, which
    it reads without a staging transpose.

    Checked here: the arguments this signature accepts but the kernel cannot see
    (it takes no dropout/window/softcap/alibi/scale), plus Skv >= Sq, which has a
    ring-specific cause worth naming. Everything the kernel does see -- device,
    dtype, head_dim, MHA, B=1 -- it validates itself with a clear message. Under
    pure ring on Wan2.2 all of them hold (D=128, MHA, non-causal, equal shards,
    no joint K/V: cross-attention opts out of sequence parallelism).
    """
    del return_softmax  # the kernel returns (out, lse) only, never the probabilities
    if not HAS_KLOX_SAGE_V3:
        raise ImportError(
            "deepklox SageAttention V3 Hybrid is not available. It needs a deepklox built for "
            "Xe3P with DEEPKLOX_ENABLED_KERNELS=sageattn, XPU_BUILD_WITH_XE3P=1 and "
            "DEEPKLOX_SAGEATTN_V3_HYBRID=1."
        )
    from deepklox.sageattn_interface import sageattn_v3_hybrid

    _check_klox_sage_v3_args(q, k, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes)

    # B=1 only. Batched CFG (bs=2) is a loop rather than an error: the kernel is
    # per-sequence anyway, so this costs nothing but a second launch.
    outs, lses = [], []
    for i in range(q.shape[0]):
        out_i, lse_i = sageattn_v3_hybrid(
            q[i : i + 1].contiguous(),
            k[i : i + 1].contiguous(),
            v[i : i + 1].contiguous(),
            tensor_layout="NHD",
            return_lse=True,
        )
        outs.append(out_i)
        lses.append(lse_i)
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
    lse = lses[0] if len(lses) == 1 else torch.cat(lses, dim=0)

    # The kernel documents its LSE in the log2 domain; update_out_and_lse merges
    # with sigmoid/logsigmoid of LSE differences, i.e. natural log. Getting this
    # conversion wrong does not crash, it just yields wrong weights for every ring step.
    return out, lse.float() / _LOG2_E


def klox_sage_v3_pure_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    """deepklox SageAttention V3 pure-MXFP4 (E2M1 QK^T + E2M1 P/V) as a Ring
    Attention block kernel; same contract as klox_sage_v3_hybrid_forward, D=128 only."""
    del return_softmax
    if not HAS_KLOX_SAGE_V3_PURE:
        raise ImportError(
            "deepklox SageAttention V3 (pure MXFP4) is not available. It needs a deepklox built for "
            "Xe3P with DEEPKLOX_ENABLED_KERNELS=sageattn and XPU_BUILD_WITH_XE3P=1."
        )
    from deepklox.sageattn_interface import sageattn_v3

    require_deepklox_pure_owner("deepklox Sage V3 pure ring")
    _check_klox_sage_v3_args(q, k, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes)
    outs, lses = [], []
    for i in range(q.shape[0]):
        out_i, lse_i = sageattn_v3(
            q[i : i + 1].contiguous(),
            k[i : i + 1].contiguous(),
            v[i : i + 1].contiguous(),
            tensor_layout="NHD",
            return_lse=True,
        )
        outs.append(out_i)
        lses.append(lse_i)
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
    lse = lses[0] if len(lses) == 1 else torch.cat(lses, dim=0)
    # log2-domain LSE, like the hybrid kernel.
    return out, lse.float() / _LOG2_E


def _unit_last_stride(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


# deepklox pads every quantized sequence to this many tokens, and the packed K/V buffer sizes
# are exactly proportional to the padded length (sageattn_v3_{,hybrid_}quantize).
_SAGE_V3_SEQ_ALIGN = 64


def _sage_v3_padded(n: int) -> int:
    return -(-n // _SAGE_V3_SEQ_ALIGN) * _SAGE_V3_SEQ_ALIGN


def _sage_v3_kv_prefix_numel(full_numel: int, block_len: int, valid_len: int) -> int:
    """Bytes of one packed K/V tensor quantized at ``valid_len`` tokens, given its size at
    ``block_len`` tokens."""
    return full_numel * _sage_v3_padded(valid_len) // _sage_v3_padded(block_len)


def klox_sage_v3_hybrid_quantize(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    pure=False,
    kv_valid_len=None,
):
    """MX-quantize a ring rank's local Q/K/V once, for KloxSageV3RingAccumulator.

    Returns ``(q_packs, kv_payload)``: per batch item the local ``(q_quant, q_scale)``
    pair, which stays on this rank, and a flat list of uint8 tensors -- per batch
    item ``k_quant, k_scale, v_quant, v_scale`` -- which is what the ring rotates.
    Every rank's payload has identical shapes because the shards are equal.

    ``pure=True`` quantizes for the pure-MXFP4 kernel instead (V to MXFP4 too);
    the payload has the same four-tensors-per-item structure.

    ``kv_valid_len`` is this rank's valid K/V prefix when the sequence was padded. If it
    rounds to fewer 64-token panels than the block, only the prefix is quantized and its
    bytes are placed at the front of full-size payload tensors, so every rank still rotates
    identically shaped buffers; ``KloxSageV3RingAccumulator.add(kv_len=)`` reads them back.
    Otherwise the full block is quantized and the kernel's remainder mask does the rest.
    """
    if not (HAS_KLOX_SAGE_V3_PURE_PREQUANT if pure else HAS_KLOX_SAGE_V3_PREQUANT):
        raise ImportError(
            f"deepklox {'sageattn_v3' if pure else 'sageattn_v3_hybrid'}_quantize/_prequant_accumulate are "
            "not available; rebuild deepklox with the split V3 entry points."
        )
    if pure:
        from deepklox.sageattn_interface import sageattn_v3_quantize as sageattn_v3_hybrid_quantize

        require_deepklox_pure_owner("deepklox Sage V3 pure ring")
    else:
        from deepklox.sageattn_interface import sageattn_v3_hybrid_quantize

    _check_klox_sage_v3_args(q, k, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes)
    block_len = k.shape[1]
    trim = kv_valid_len is not None and _sage_v3_padded(kv_valid_len) < _sage_v3_padded(block_len)
    q_packs, kv_payload = [], []
    for i in range(q.shape[0]):
        # The quantizer takes any view with a unit head_dim stride (e.g. the V
        # slice of a fused QKV projection), so only copy when that fails.
        kv_end = kv_valid_len if trim else block_len
        q_quant, q_scale, *kv = sageattn_v3_hybrid_quantize(
            _unit_last_stride(q[i : i + 1]),
            *(_unit_last_stride(t[i : i + 1, :kv_end]) for t in (k, v)),
            tensor_layout="NHD",
        )
        if trim:
            full = []
            for t in kv:
                buf = torch.empty(
                    t.numel() * _sage_v3_padded(block_len) // _sage_v3_padded(kv_end), dtype=t.dtype, device=t.device
                )
                buf[: t.numel()].copy_(t)
                full.append(buf)
            kv = full
        q_packs.append((q_quant, q_scale))
        kv_payload.extend(kv)
    return q_packs, kv_payload


class KloxSageV3RingAccumulator:
    """Running result of a sage v3 ring, merged by the kernel epilogue.

    Holds the FP32 output (Q's NHD layout) and the log2-domain LSE [B, H, S]
    that sageattn_v3_hybrid_prequant_accumulate folds each block into, so the
    ring never materialises a BF16 block output or runs update_out_and_lse.
    The last ``add`` writes the merged result straight to BF16 ``out``.
    """

    def __init__(self, q: torch.Tensor, pure: bool = False):
        if not (HAS_KLOX_SAGE_V3_PURE_PREQUANT if pure else HAS_KLOX_SAGE_V3_PREQUANT):
            raise ImportError(
                f"deepklox {'sageattn_v3' if pure else 'sageattn_v3_hybrid'}_prequant_accumulate is not "
                "available; rebuild deepklox with the V3 accumulate entry point."
            )
        self.pure = pure
        bs, s, h, _d = q.shape
        self.q_shape = q.shape
        self.acc = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        self.lse = torch.empty((bs, h, s), dtype=torch.float32, device=q.device)
        self.out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        self.blocks = 0

    def add(self, q_packs, kv_payload, last: bool, kv_len: int | None = None, block_len: int | None = None) -> None:
        """Fold one ring block in. ``kv_len < block_len`` marks a padded block: only its first
        ``kv_len`` keys take part (the kernel masks the rest of the last 64-token panel), and
        if the owner quantized just that prefix (``klox_sage_v3_hybrid_quantize(kv_valid_len=)``)
        the compact bytes at the front of each payload tensor are what is read."""
        kv_seq_len = None
        if kv_len is not None and block_len is not None and kv_len < block_len:
            kv_seq_len = kv_len
            if _sage_v3_padded(kv_len) < _sage_v3_padded(block_len):
                kv_payload = [t[: _sage_v3_kv_prefix_numel(t.numel(), block_len, kv_len)] for t in kv_payload]
        if self.pure:
            from deepklox.sageattn_interface import (
                sageattn_v3_prequant_accumulate as sageattn_v3_hybrid_prequant_accumulate,
            )
        else:
            from deepklox.sageattn_interface import sageattn_v3_hybrid_prequant_accumulate

        for i, (q_quant, q_scale) in enumerate(q_packs):
            sageattn_v3_hybrid_prequant_accumulate(
                q_quant,
                q_scale,
                *kv_payload[4 * i : 4 * i + 4],
                self.acc[i : i + 1],
                self.lse[i : i + 1],
                first=self.blocks == 0,
                tensor_layout="NHD",
                out=self.out[i : i + 1] if last else None,
                kv_seq_len=kv_seq_len,
            )
        self.blocks += 1

    def result(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(out, lse) with lse [B, H, S] in the natural-log domain."""
        return self.out, self.lse / _LOG2_E


# Device of the flash probe below; a module constant so CPU tests can run the probe.
_FLASH_PROBE_DEVICE = "xpu"


@functools.cache
def _probe_xpu_aten_flash() -> bool:
    q = torch.zeros(1, 1, 16, 64, device=_FLASH_PROBE_DEVICE, dtype=torch.bfloat16)
    try:
        _scaled_dot_product_flash_attention(q, q, q)
    except RuntimeError:
        return False
    return True


@torch.compiler.assume_constant_result
def _xpu_has_aten_flash() -> bool:
    """Whether this torch build has the XPU aten flash SDPA op (it needs SYCL-TLA; some builds lack it).

    The ring loop calls this inside the DiT's regional torch.compile. Traced, the probe runs on fake
    tensors that never raise, so a torch build without SYCL-TLA compiled the flash op in and failed at
    run time. Dynamo evaluates this function eagerly as a constant instead; the marker must sit on a
    plain function, because Dynamo ignores it on a ``functools.cache`` wrapper and traces through.
    """
    return _probe_xpu_aten_flash()


def _xpu_sdpa_op_type(
    op_type: str, dtype: torch.dtype, causal: bool, q_len: int, kv_len: int, has_flash: bool = True
) -> str:
    """Pick the aten SDPA op that returns a usable LSE on XPU.

    XPU's ``_scaled_dot_product_efficient_attention`` returns a correct output but an all-zero
    log-sum-exp, which silently breaks the ring merge. Its flash op returns the right fp32 LSE, but
    only for fp16/bf16, aligns a causal mask to the bottom-right when ``q_len != kv_len`` (the
    efficient op aligns it to the top-left), and is missing from torch builds without SYCL-TLA.
    Those cases use the fp32 ``"math"`` path instead.
    """
    if op_type != "efficient":
        return op_type
    if has_flash and dtype in (torch.float16, torch.bfloat16) and (not causal or q_len == kv_len):
        return "flash"
    return "math"


def _math_attn_with_lse(q, k, v, softmax_scale, causal, q_chunk: int = 1024):
    """Reference attention in fp32 on (B, H, S, D) tensors: returns (out, lse) like the aten SDPA ops.

    Query rows are processed ``q_chunk`` at a time, so the fp32 score block stays at
    ``B * H * q_chunk * kv_len`` instead of the full ``q_len * kv_len``.
    """
    q_len, kv_len = q.shape[-2], k.shape[-2]
    kf, vf = k.float(), v.float()
    outs, lses = [], []
    for start in range(0, q_len, q_chunk):
        scores = torch.matmul(q[..., start : start + q_chunk, :].float(), kf.transpose(-2, -1)) * softmax_scale
        if causal:
            rows = torch.arange(start, start + scores.shape[-2], device=scores.device).view(-1, 1)
            keep = rows >= torch.arange(kv_len, device=scores.device).view(1, -1)  # top-left, like the efficient op
            scores = scores.masked_fill(~keep, float("-inf"))
        lses.append(torch.logsumexp(scores, dim=-1))
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), vf).to(q.dtype))
    return torch.cat(outs, dim=-2), torch.cat(lses, dim=-1)


def pytorch_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p=0.0,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
    op_type="efficient",
):
    assert op_type in ["flash", "efficient"], f"Invalid op_type: {op_type}"
    """
    q shape (bs, seqlen, nhead, hs)
    k shape (bs, seqlen, nhead, hs)
    v shape (bs, seqlen, nhead, hs)
    """
    if op_type == "flash" and q.dtype == torch.float32:
        raise ValueError("The explicitly requested Flash ring kernel does not support float32.")

    # Volta (V100, sm70) does not have native bf16 support for the efficient
    # SDPA kernel. When running Ring attention in bf16 on such GPUs, the
    # efficient kernel can fail with "cutlassF: no kernel found to launch".
    #
    # We keep the overall model in bf16 for numerical stability, but cast
    # the attention inputs to fp16 for the SDPA call. The output is cast
    # back to bf16 to match the caller's expected dtype.
    orig_dtype = q.dtype
    if q.is_cuda and q.dtype == torch.bfloat16 and op_type == "efficient":
        major_cc, _minor_cc = torch.cuda.get_device_capability(q.device)
        if major_cc < 8:
            q = q.to(torch.float16)
            k = k.to(torch.float16)
            v = v.to(torch.float16)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # GQA/MQA support. Ring attention only ever *communicates* K/V with H_kv
    # heads -- that is precisely the benefit of GQA -- so expanding here does
    # not change communication volume. The expansion is needed because the aten
    # SDPA ops below are required for the LSE output that ring accumulation
    # consumes, and they do not accept `enable_gqa`.
    if k.shape[1] != q.shape[1]:
        num_heads, num_kv_heads = q.shape[1], k.shape[1]
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads}) for GQA/MQA.")
        n_rep = num_heads // num_kv_heads
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

    if q.device.type == "xpu":
        op_type = _xpu_sdpa_op_type(op_type, q.dtype, causal, q.shape[2], k.shape[2], _xpu_has_aten_flash())

    if op_type == "math":
        if dropout_p:
            raise ValueError("The math ring kernel does not support dropout.")
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        out, lse = _math_attn_with_lse(q, k, v, softmax_scale, causal)
    elif op_type == "flash":
        out, lse = _scaled_dot_product_flash_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )[:2]
    elif op_type == "efficient":
        out, lse = _scaled_dot_product_efficient_attention(
            q,
            k,
            v,
            attn_bias=None,
            compute_log_sumexp=True,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )[:2]
    else:
        raise ValueError(f"Invalid op_type: {op_type}")

    out = out.transpose(1, 2)
    # Keep LSE in fp32 for numerical stability when accumulating across ring
    # steps (update_out_and_lse uses sigmoid/logsigmoid on LSE diffs).
    # Casting LSE down to fp16/bf16 can introduce NaNs on some GPUs/shapes.
    # PyTorch SDPA returns LSE as (B, H, S).
    lse = lse.to(torch.float32)

    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)

    return out, lse


def flash_attn_forward(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    assert HAS_FLASH_ATTN, "FlashAttention is not available"
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if flash_attn.__version__ < "2.6.3":
        block_out, _, _, _, _, block_lse, _, _ = _flash_attn_forward(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax,
        )
    else:
        block_out, block_lse, _, _ = _flash_attn_forward(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax,
        )
    # FA2 softmax_lse is (B, H, S), optionally padded on S.
    return block_out, block_lse


def fa3_forward(q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax):
    """FA3 forward pass for inference.

    This optional source-built FA3 path supports Hopper and SAIL PPU.
    Dropout is ignored since FA3 is inference-only. Its low-level API
    (``_flash_attn_forward``) always returns the softmax LSE required for Ring
    Attention's correct accumulation.
    """
    assert HAS_FA3, "FA3 is not available"
    assert fa3_fwd_func is not None, "FA3 low-level API (fa3_fwd_func) not available"

    window_left, window_right = window_size or (-1, -1)
    out, softmax_lse, *_ = fa3_fwd_func(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=window_left,
        window_size_right=window_right,
        softcap=softcap or 0.0,
    )

    # FA3 softmax_lse is (B, H, S).
    return out, softmax_lse


@torch.library.custom_op("vllm_omni::bundled_fa4_ring_attention", mutates_args=())
def _bundled_fa4_ring_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None, causal: bool, softcap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return vllm_flash_attn_dense_with_lse(q, k, v, softmax_scale=scale, causal=causal, softcap=softcap, fa_version=4)


@_bundled_fa4_ring_attention.register_fake
def _bundled_fa4_ring_attention_fake(q, k, v, scale, causal, softcap):
    batch, seq, heads, _ = q.shape
    out = q.new_empty((batch, seq, heads, v.shape[-1]))
    lse = q.new_empty((heads, batch, seq), dtype=torch.float32).transpose(0, 1)
    return out, lse


def vllm_flash_attn_forward(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    """vLLM-bundled FlashAttention forward pass with ring-compatible LSE."""
    del dropout_p, window_size, alibi_slopes, return_softmax
    if torch.compiler.is_compiling() and not torch.is_grad_enabled() and bundled_flash_attn_version(q.device) == 4:
        return _bundled_fa4_ring_attention(q, k, v, softmax_scale, causal, softcap or 0.0)
    return vllm_flash_attn_dense_with_lse(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap or 0.0,
    )


# Legacy alias for backward compatibility
flash_attn3_func_forward = fa3_forward


if not hasattr(torch.ops.vllm_omni, "fa4_ring_attention"):

    @torch.library.custom_op("vllm_omni::fa4_ring_attention", mutates_args=())
    def _fa4_ring_attention_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
        window_left: int,
        window_right: int,
        softcap: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The CuTe Python launcher is opaque; its attention arithmetic is unchanged.
        if fa4_attn_func is None:
            raise RuntimeError("CuTe FlashAttention-4 is unavailable")
        out, lse = fa4_attn_func(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=(None if window_left == -1 else window_left, None if window_right == -1 else window_right),
            softcap=softcap,
            return_lse=True,
        )
        return out, lse

    @_fa4_ring_attention_op.register_fake
    def _fa4_ring_attention_op_fake(q, k, v, softmax_scale, causal, window_left, window_right, softcap):
        # Match FA4's contiguous BSHD output and contiguous FP32 BHS LSE.
        return (
            torch.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=q.dtype, device=q.device),
            torch.empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32, device=q.device),
        )


_fa4_ring_attention_op = torch.ops.vllm_omni.fa4_ring_attention


def flash_attn4_func_forward(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    """FA4 forward pass returning the LSE required by Ring Attention."""
    del dropout_p, alibi_slopes, return_softmax
    assert HAS_FA4, "FA4 is not available"
    assert fa4_attn_func is not None, "FA4 high-level API is not available"

    left, right = window_size if window_size else (-1, -1)
    if torch.compiler.is_compiling() and not torch.is_grad_enabled():
        return _fa4_ring_attention_op(q, k, v, softmax_scale, causal, left, right, softcap or 0.0)
    out, softmax_lse = fa4_attn_func(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=(
            None if left == -1 else left,
            None if right == -1 else right,
        ),
        softcap=softcap or 0.0,
        return_lse=True,
    )
    # FA4 CuTe softmax_lse is (B, H, S).
    return out, softmax_lse


def flash_attn_forward_aiter(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=None,
    alibi_slopes=None,
    return_softmax=False,
):
    assert HAS_AITER, "Aiter is not available"
    block_out, block_lse = flash_attn_func_aiter(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        return_lse=True,
    )

    # Aiter softmax_lse is (B, H, S), matching FA2.
    return block_out, block_lse


def flashinfer_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float | None = None,
    alibi_slopes: torch.Tensor | None = None,
    return_softmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert HAS_FLASHINFER, "FlashInfer is not available"
    if q.ndim == 4:
        if q.shape[0] > 1:
            raise ValueError("batch size > 1 is not supported")
        out, lse = single_prefill_with_kv_cache(
            q[0],
            k[0],
            v[0],
            sm_scale=softmax_scale,
            causal=causal,
            logits_soft_cap=softcap,
            window_left=window_size[0],
            return_lse=True,
        )
        # FlashInfer unbatched LSE is (H, S). Canonical ring layout is (B, H, S).
        out, lse = out.unsqueeze(0), lse.unsqueeze(0)
    elif q.ndim == 3:
        out, lse = single_prefill_with_kv_cache(
            q,
            k,
            v,
            sm_scale=softmax_scale,
            causal=causal,
            logits_soft_cap=softcap,
            window_left=window_size[0],
            return_lse=True,
        )
        # Unbatched (H, S) matches canonical heads-major layout without a batch dim.
    else:
        raise ValueError(f"Invalid input shape: {q.shape}")
    lse = lse / _LOG2_E
    return out, lse
