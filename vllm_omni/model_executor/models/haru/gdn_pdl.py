# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Programmatic Dependent Launch (PDL) chain optimizations for Haru / Qwen3.5 on SM90+/SM120.

Applies aggressive PDL chain tuning across the 36 Gated DeltaNet layers and 97 GemmaRMSNorm
sites per decode step:
  1. ``causal_conv1d_update_pdl``: pre-loads ``conv_state_indices``, conv history taps
     (``col0..col2``), weights (``w0..w3``), and bias — and shifts history slots — *before*
     ``gdc_wait()``. At small batches (``B <= 4``), signals ``gdc_launch_dependents()`` before
     ``gdc_wait()`` so 3 kernels remain resident simultaneously.
  2. ``fused_recurrent_gdn_packed_decode_pdl``: pre-loads ``ssm_state_indices``, the entire
     ``[BV, K]`` recurrent state tile ``h0``, ``a``, ``b``, ``A_log``, ``dt_bias``, and applies
     the exponential decay ``b_h *= exp(g)`` *before* ``gdc_wait()``. At ``B <= 4`` signals
     ``gdc_launch_dependents()`` before ``gdc_wait()``; at larger batches signals right after
     storing ``o`` and before writing back the large ``ht`` state tile.
  3. ``fused_gdn_gated_rms_norm_pdl``: pre-loads ``w`` and strided ``z`` and computes
     ``act(z)`` *before* ``gdc_wait()``, waiting only for ``x`` from the recurrent kernel.
  4. FlashInfer ``gemma_rmsnorm`` / ``gemma_fused_add_rmsnorm`` with ``enable_pdl=True``.
"""

from __future__ import annotations

from functools import lru_cache
from types import MethodType
from typing import Any

import torch
from torch import nn

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

# Empirically tuned on RTX PRO 6000 Blackwell (SM120):
# - B <= 4: low CTA count leaves plenty of free SMs for 3-kernel residency (signal before wait).
# - 5 <= B <= 96: standard PDL overlap (signal after output stores) avoids SM contention.
_EARLY_SIGNAL_MAX_BATCH = 4


@lru_cache(maxsize=1)
def is_pdl_supported() -> bool:
    """Return True iff the active CUDA device and Triton build support SM90+ PDL intrinsics."""
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    try:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda() or not current_platform.is_arch_support_pdl():
            return False
        cuda_extra = getattr(getattr(tl, "extra", None), "cuda", None)
        return hasattr(cuda_extra, "gdc_wait") and hasattr(cuda_extra, "gdc_launch_dependents")
    except Exception:
        return False


if _HAS_TRITON:

    @triton.jit
    def _causal_conv1d_update_pdl_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        conv_state_ptr,
        state_idx_ptr,
        o_ptr,
        batch,
        dim: tl.constexpr,
        stride_x_b: tl.constexpr,
        stride_o_b: tl.constexpr,
        stride_cs_seq: tl.constexpr,
        stride_cs_dim: tl.constexpr,
        stride_cs_tok: tl.constexpr,
        stride_w_dim: tl.constexpr,
        stride_w_w: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_PDL: tl.constexpr,
        EARLY_SIGNAL: tl.constexpr,
    ):
        """Single-token width-4 SiLU causal conv1d update with weight/state prefetch before gdc_wait."""
        idx_seq = tl.program_id(0)
        if idx_seq >= batch:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return

        idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = idx_feats < dim

        cs_idx = tl.load(state_idx_ptr + idx_seq).to(tl.int64)
        if cs_idx <= 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return

        cs_base = conv_state_ptr + cs_idx * stride_cs_seq + idx_feats * stride_cs_dim
        col0 = tl.load(cs_base, mask=mask, other=0.0).to(tl.float32)
        col1 = tl.load(cs_base + stride_cs_tok, mask=mask, other=0.0).to(tl.float32)
        col2 = tl.load(cs_base + 2 * stride_cs_tok, mask=mask, other=0.0).to(tl.float32)

        w_base = w_ptr + idx_feats * stride_w_dim
        w0 = tl.load(w_base, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + stride_w_w, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_w_w, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_w_w, mask=mask, other=0.0).to(tl.float32)

        acc = col0 * w0 + col1 * w1 + col2 * w2
        if HAS_BIAS:
            acc += tl.load(bias_ptr + idx_feats, mask=mask, other=0.0).to(tl.float32)

        # History shift is independent of current input x; write early before waiting.
        tl.store(cs_base, col1.to(conv_state_ptr.dtype.element_ty), mask=mask)
        tl.store(cs_base + stride_cs_tok, col2.to(conv_state_ptr.dtype.element_ty), mask=mask)

        if USE_PDL and EARLY_SIGNAL:
            tl.extra.cuda.gdc_launch_dependents()
        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        x_raw = tl.load(x_ptr + idx_seq * stride_x_b + idx_feats, mask=mask, other=0.0)
        tl.store(cs_base + 2 * stride_cs_tok, x_raw, mask=mask)
        acc += x_raw.to(tl.float32) * w3
        out = acc * tl.sigmoid(acc)
        tl.store(o_ptr + idx_seq * stride_o_b + idx_feats, out.to(o_ptr.dtype.element_ty), mask=mask)

        if USE_PDL and not EARLY_SIGNAL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _fused_recurrent_gdn_pdl_kernel(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        o,
        h0,
        ht,
        ssm_state_indices,
        scale,
        stride_mixed_qkv_tok: tl.constexpr,
        stride_a_tok: tl.constexpr,
        stride_b_tok: tl.constexpr,
        stride_init_state_token: tl.constexpr,
        stride_final_state_token: tl.constexpr,
        stride_indices_seq: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        SOFTPLUS_THRESHOLD: tl.constexpr,
        USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
        PDL_MODE: tl.constexpr,
    ):
        """Packed single-token GDN decode with state/gate prefetch before gdc_wait."""
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
        i_h = i_hv // (HV // H)

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_v[:, None] & mask_k[None, :]

        # All loads below are independent of causal_conv1d_update's mixed_qkv output.
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        p_o = o + (i_n * HV + i_hv) * V + o_v
        if state_idx <= 0:
            if PDL_MODE >= 1:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
            tl.store(p_o, zero, mask=mask_v)
            return

        p_h0 = h0 + state_idx * stride_init_state_token + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

        a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
        b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
        A_log_val = tl.load(A_log + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
        x = a_val + dt_bias_val
        softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
        g_val = -tl.exp(A_log_val) * softplus_x
        beta_val = tl.sigmoid(b_val)
        b_h *= tl.exp(g_val)

        # Mode 2 (small B): signal dependent gated_rms_norm before waiting on conv1d (3 kernels resident).
        if PDL_MODE == 2:
            tl.extra.cuda.gdc_launch_dependents()
        if PDL_MODE >= 1:
            tl.extra.cuda.gdc_wait()

        p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_mixed + (2 * H * K) + i_hv * V + o_v, mask=mask_v, other=0).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= beta_val
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # Mode 1 (medium/large B): signal dependent gated_rms_norm before writing back ht.
        if PDL_MODE == 1:
            tl.extra.cuda.gdc_launch_dependents()

        p_ht = ht + state_idx * stride_final_state_token + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

    @triton.jit(do_not_specialize=["M"])
    def _fused_gdn_gated_rms_norm_pdl_kernel(
        x_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        stride_x_tok,
        stride_z_tok,
        stride_out_tok,
        M,
        eps,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        NORM_BEFORE_GATE: tl.constexpr,
        ACTIVATION: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Per-head gated RMS norm that prefetches w, z and computes act(z) before gdc_wait."""
        row_start = tl.program_id(0) * ROWS_PER_BLOCK
        head = tl.program_id(1)
        rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
        cols = tl.arange(0, BLOCK_N)
        mask = (rows[:, None] < M) & (cols[None, :] < N)

        w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
        z_ptrs = z_ptr + rows[:, None] * stride_z_tok + head * N + cols[None, :]
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            gate = z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            gate = tl.sigmoid(z)
        else:
            gate = z

        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        x_ptrs = x_ptr + rows[:, None] * stride_x_tok + head * N + cols[None, :]
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            x = x * gate
        xbar = tl.where(mask, x, 0.0)
        rstd = tl.rsqrt(tl.sum(xbar * xbar, axis=1) / N + eps)
        y = x * rstd[:, None] * w[None, :]
        if NORM_BEFORE_GATE:
            y = y * gate

        out_ptrs = out_ptr + rows[:, None] * stride_out_tok + head * N + cols[None, :]
        tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def fused_gdn_gated_rms_norm_pdl(
    *,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_proj: nn.Module | None = None,
    eps: float = 1e-6,
    num_v_heads: int = 0,
    head_v_dim: int = 0,
    norm_before_gate: bool = True,
    activation: str = "silu",
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in PDL replacement for ``_fused_gdn_gated_rms_norm_quant`` on unquantized out_proj."""
    if not _HAS_TRITON or not x.is_cuda or kwargs.get("scale") is not None:
        from vllm.models.qwen3_5.nvidia.model import _fused_gdn_gated_rms_norm_quant

        return _fused_gdn_gated_rms_norm_quant(
            x=x,
            z=z,
            weight=weight,
            out=out,
            out_proj=out_proj,
            eps=eps,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            norm_before_gate=norm_before_gate,
            activation=activation,
            **kwargs,
        )
    # Delegate to vLLM's FP8 quantized path if out_proj expects static FP8 activations.
    if out_proj is not None:
        try:
            from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
            from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym

            if get_input_quant_key(out_proj) == kFp8StaticTensorSym:
                from vllm.models.qwen3_5.nvidia.model import _fused_gdn_gated_rms_norm_quant

                return _fused_gdn_gated_rms_norm_quant(
                    x=x,
                    z=z,
                    weight=weight,
                    out=out,
                    out_proj=out_proj,
                    eps=eps,
                    num_v_heads=num_v_heads,
                    head_v_dim=head_v_dim,
                    norm_before_gate=norm_before_gate,
                    activation=activation,
                    **kwargs,
                )
        except Exception:
            pass

    num_tokens = int(x.shape[0])
    if num_tokens == 0:
        return out
    use_pdl = is_pdl_supported()
    block_n = triton.next_power_of_2(head_v_dim)
    rows_per_block = 1 if num_tokens <= 16 else (2 if num_tokens <= 128 else 4)
    grid = (triton.cdiv(num_tokens, rows_per_block), num_v_heads)
    _fused_gdn_gated_rms_norm_pdl_kernel[grid](
        x,
        z,
        weight,
        out,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        num_tokens,
        eps,
        N=head_v_dim,
        BLOCK_N=block_n,
        ROWS_PER_BLOCK=rows_per_block,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=activation,
        USE_PDL=use_pdl,
        num_warps=min(max(block_n // 256, 1), 8),
        launch_pdl=use_pdl,
    )
    return out


def _make_pdl_decode_non_spec(orig_fn: Any):
    """Wrap ``QwenGatedDeltaNetAttention._forward_core_decode_non_spec`` with tuned SM90+/SM120 PDL."""

    def _forward_core_decode_non_spec_pdl(
        self: Any,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: Any,
    ) -> None:
        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        conv_w_raw = self.conv1d.weight
        if (
            num_actual_tokens <= 0
            or conv_w_raw.size(2) != 4
            or self.activation != "silu"
            or mixed_qkv.stride(-1) != 1
            or a.stride(-1) != 1
            or b.stride(-1) != 1
        ):
            orig_fn(mixed_qkv, b, a, core_attn_out, attn_metadata)
            return

        state_indices = attn_metadata.non_spec_state_indices_tensor[:num_actual_tokens]
        self_kv_cache = self.kv_cache
        dim = int(mixed_qkv.shape[1])
        raw_cs = self_kv_cache[0]
        # Support both DS ([slots, dim, width-1]) and SD ([slots, width-1, dim]) conv state layouts.
        conv_state = raw_cs if raw_cs.shape[-2] == dim else raw_cs.transpose(-1, -2)
        ssm_state = self_kv_cache[1]
        if ssm_state.ndim != 4 or ssm_state.stride(-1) != 1 or conv_state.size(-1) < 3:
            orig_fn(mixed_qkv, b, a, core_attn_out, attn_metadata)
            return

        x_in = mixed_qkv[:num_actual_tokens]
        a_in = a[:num_actual_tokens]
        b_in = b[:num_actual_tokens]
        conv_weights = conv_w_raw.view(conv_w_raw.size(0), 4)
        conv_bias = self.conv1d.bias
        has_bias = conv_bias is not None
        qkv_out = torch.empty_like(x_in)

        early_signal = num_actual_tokens <= _EARLY_SIGNAL_MAX_BATCH
        _causal_conv1d_update_pdl_kernel[(num_actual_tokens, triton.cdiv(dim, 256))](
            x_in,
            conv_weights,
            conv_bias if has_bias else conv_weights,
            conv_state,
            state_indices,
            qkv_out,
            num_actual_tokens,
            dim=dim,
            stride_x_b=x_in.stride(0),
            stride_o_b=qkv_out.stride(0),
            stride_cs_seq=conv_state.stride(0),
            stride_cs_dim=conv_state.stride(1),
            stride_cs_tok=conv_state.stride(2),
            stride_w_dim=conv_weights.stride(0),
            stride_w_w=conv_weights.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_N=256,
            USE_PDL=True,
            EARLY_SIGNAL=early_signal,
            num_warps=4,
            launch_pdl=True,
        )

        HV, V, K = int(ssm_state.shape[-3]), int(ssm_state.shape[-2]), int(ssm_state.shape[-1])
        H = (dim - HV * V) // (2 * K)
        bv = 32 if V >= 32 else triton.next_power_of_2(V)
        bk = triton.next_power_of_2(K)
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        pdl_mode = 2 if early_signal else 1

        _fused_recurrent_gdn_pdl_kernel[(triton.cdiv(V, bv), num_actual_tokens * HV)](
            qkv_out,
            a_in,
            b_in,
            self.A_log,
            self.dt_bias,
            out_buf,
            ssm_state,
            ssm_state,
            state_indices,
            self.head_k_dim**-0.5,
            stride_mixed_qkv_tok=qkv_out.stride(0),
            stride_a_tok=a_in.stride(0),
            stride_b_tok=b_in.stride(0),
            stride_init_state_token=ssm_state.stride(0),
            stride_final_state_token=ssm_state.stride(0),
            stride_indices_seq=state_indices.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=bk,
            BV=bv,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=True,
            PDL_MODE=pdl_mode,
            num_warps=4,
            launch_pdl=True,
        )

    return _forward_core_decode_non_spec_pdl


def _enable_flashinfer_norm_pdl(norm_mod: nn.Module | None) -> None:
    """Enable ``enable_pdl=True`` on NVIDIA's FlashInfer-backed ``Qwen3_5RMSNorm``."""
    if norm_mod is None or type(norm_mod).__name__ != "Qwen3_5RMSNorm":
        return
    try:
        from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm
    except Exception:
        return

    def _forward_pdl(
        self: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return gemma_rmsnorm(x, self.weight, self.variance_epsilon, enable_pdl=True)
        gemma_fused_add_rmsnorm(x, residual, self.weight, self.variance_epsilon, enable_pdl=True)
        return x, residual

    norm_mod.forward = MethodType(_forward_pdl, norm_mod)


def enable_haru_pdl_chains(lm_model: nn.Module) -> None:
    """Attach SM90+/SM120 PDL chain optimizations to Haru's Qwen3.5 backbone layers."""
    if not is_pdl_supported():
        return

    _enable_flashinfer_norm_pdl(getattr(lm_model, "norm", None))
    for layer in getattr(lm_model, "layers", ()):
        _enable_flashinfer_norm_pdl(getattr(layer, "input_layernorm", None))
        _enable_flashinfer_norm_pdl(getattr(layer, "post_attention_layernorm", None))
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is not None:
            if hasattr(linear_attn, "_forward_core_decode_non_spec"):
                linear_attn._forward_core_decode_non_spec = MethodType(
                    _make_pdl_decode_non_spec(linear_attn._forward_core_decode_non_spec),
                    linear_attn,
                )
            if getattr(linear_attn, "_fused_gdn_gated_rms_norm", None) is not None:
                linear_attn._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm_pdl
