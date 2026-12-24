# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright 2025 The Qwen team.
"""Shared Snake/SnakeBeta activations for speech decoders.

Used by: Qwen3-TTS, Qwen3-Omni Code2Wav, Qwen2.5-Omni, CoVo-Audio, CosyVoice3.
"""

import torch
from torch import nn
from torch.nn import Parameter
from vllm.logger import init_logger

logger = init_logger(__name__)


class SnakeBeta(nn.Module):
    """
    A modified Snake function which uses separate parameters for the magnitude of the periodic components
    Shape:
        - Input: (B, C, T)
        - Output: (B, C, T), same shape as the input
    Parameters:
        - alpha - trainable parameter that controls frequency
        - beta - trainable parameter that controls magnitude
    References:
        - This activation function is a modified version based on this paper
          by Liu Ziyin, Tilman Hartwig, Masahito Ueda:
          https://huggingface.co/papers/2006.08195
    """

    _triton_kernel = None  # None = untried, False = unavailable, callable = ready
    _TRITON_MAX_BLOCK_T = 4096  # upper bound for time-axis tile size

    @staticmethod
    def _init_triton():
        """Load and JIT-compile the fused Triton kernel (once)."""
        if SnakeBeta._triton_kernel is not None:
            return SnakeBeta._triton_kernel is not False
        try:
            import triton
            import triton.language as tl
        except ImportError:
            SnakeBeta._triton_kernel = False
            return False

        @triton.jit
        def _kernel(  # noqa: N803
            x_ptr,
            exp_alpha_ptr,
            inv_beta_ptr,
            out_ptr,
            stride_b,
            stride_c,
            out_stride_b,
            out_stride_c,
            t_len,
            block_t: tl.constexpr,
            packed_channels: tl.constexpr = 0,
        ):
            """Fused SnakeBeta using precomputed exp(α) and 1/(exp(β)+ε)."""
            if packed_channels:
                offset = tl.program_id(0) * block_t + tl.arange(0, block_t)
                out_offset = offset
                mask = offset < t_len
                cid = offset % packed_channels
            else:
                bid = tl.program_id(0)
                cid = tl.program_id(1)
                t_off = tl.program_id(2) * block_t + tl.arange(0, block_t)
                mask = t_off < t_len
                offset = bid * stride_b + cid * stride_c + t_off
                out_offset = bid * out_stride_b + cid * out_stride_c + t_off
            x = tl.load(x_ptr + offset, mask=mask, other=0.0)
            ea = tl.load(exp_alpha_ptr + cid)
            ib = tl.load(inv_beta_ptr + cid)
            x_float = x.to(tl.float32)
            sin_val = tl.sin(x_float * ea)
            result = x + (ib * sin_val * sin_val).to(x.dtype)

            tl.store(out_ptr + out_offset, result, mask=mask)

        SnakeBeta._triton_kernel = _kernel
        return True

    def __init__(self, in_features, alpha=1.0, alpha_logscale=True):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        self.preserve_channels_last = False

        if alpha_logscale:
            self.alpha = Parameter(torch.zeros(in_features) * alpha)
            self.beta = Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = Parameter(torch.ones(in_features) * alpha)
            self.beta = Parameter(torch.ones(in_features) * alpha)

        self.no_div_by_zero = 0.000000001

        # Precomputed buffers (populated by precompute_exp_cache)
        self.register_buffer("_exp_alpha", None, persistent=False)
        self.register_buffer("_inv_beta", None, persistent=False)

    def precompute_exp_cache(self):
        """Materialize exp(alpha) and 1/(exp(beta)+eps) as frozen buffers."""
        with torch.no_grad():
            if self.alpha_logscale:
                self._exp_alpha = torch.exp(self.alpha).contiguous()
                self._inv_beta = (1.0 / (torch.exp(self.beta) + self.no_div_by_zero)).contiguous()
            else:
                self._exp_alpha = self.alpha.contiguous()
                self._inv_beta = (1.0 / (self.beta + self.no_div_by_zero)).contiguous()

    @property
    def _cached(self):
        return self._exp_alpha is not None

    def forward(self, hidden_states):
        """SnakeBeta := x + 1/b * sin^2(x*a)"""
        if hidden_states.is_cuda and not torch.is_grad_enabled() and self._init_triton():
            try:
                return self._triton_forward(hidden_states)
            except Exception:
                logger.warning("Triton SnakeBeta failed, falling back to eager", exc_info=True)
                SnakeBeta._triton_kernel = False
        return self._eager_forward(hidden_states)

    def _eager_forward(self, hidden_states):
        if not self._cached:
            self.precompute_exp_cache()
        exp_alpha = self._exp_alpha.unsqueeze(0).unsqueeze(-1)
        inv_beta = self._inv_beta.unsqueeze(0).unsqueeze(-1)
        hidden_states = hidden_states + inv_beta * torch.pow(torch.sin(hidden_states * exp_alpha), 2)
        return hidden_states

    def _triton_forward(self, x):
        import triton

        if not self._cached:
            self.precompute_exp_cache()

        B, C, T = x.shape
        if self.preserve_channels_last and not x.is_contiguous() and x.transpose(1, 2).is_contiguous():
            out = torch.empty_like(x)
            self._triton_kernel[(triton.cdiv(x.numel(), 256),)](
                x,
                self._exp_alpha,
                self._inv_beta,
                out,
                x.stride(0),
                1,
                out.stride(0),
                1,
                x.numel(),
                256,
                packed_channels=C,
            )
            return out
        # UpSample1d crops its output along T. Read that view directly while
        # keeping the output contiguous; input and output channel strides differ.
        if x.stride(-1) != 1:
            x = x.contiguous()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        block_t = min(triton.next_power_of_2(T), self._TRITON_MAX_BLOCK_T)
        self._triton_kernel[(B, C, triton.cdiv(T, block_t))](
            x,
            self._exp_alpha,
            self._inv_beta,
            out,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            t_len=T,
            block_t=block_t,
        )
        return out


class Snake(SnakeBeta):
    """Original Snake activation with a single parameter: x + 1/α * sin²(αx).

    Unlike SnakeBeta which has separate alpha (frequency) and beta (magnitude)
    parameters, Snake uses alpha for both.  Only ``alpha`` appears in the
    state_dict — ``beta`` is absent, keeping checkpoint compatibility with
    CosyVoice3's HiFi-GAN.

    The Triton kernel and precomputed-cache path from SnakeBeta are reused;
    ``precompute_exp_cache`` derives ``_inv_beta`` from ``alpha`` so the
    forward path is identical.
    """

    def __init__(self, in_features, alpha=1.0, alpha_logscale=False):
        # Initialise SnakeBeta — creates both alpha and beta Parameters.
        super().__init__(in_features, alpha=alpha, alpha_logscale=alpha_logscale)
        # Drop beta as a Parameter so it won't appear in state_dict.
        del self.beta

    def precompute_exp_cache(self):
        """Derive both exp_alpha and inv_beta from the single alpha parameter."""
        with torch.no_grad():
            if self.alpha_logscale:
                self._exp_alpha = torch.exp(self.alpha).contiguous()
                self._inv_beta = (1.0 / (torch.exp(self.alpha) + self.no_div_by_zero)).contiguous()
            else:
                self._exp_alpha = self.alpha.contiguous()
                self._inv_beta = (1.0 / (self.alpha + self.no_div_by_zero)).contiguous()
