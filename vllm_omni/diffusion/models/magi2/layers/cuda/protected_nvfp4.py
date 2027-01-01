# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 text/audio experts with NVFP4 weights and BF16 activations on Blackwell."""

from __future__ import annotations

import os
import threading
from functools import cache

import torch
from torch import nn

_PACK_LOCK = threading.Lock()
_EXACT_MATH = "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"


def _pack(weight: torch.Tensor, gate: torch.Tensor | None = None):
    from flashinfer import scaled_fp4_grouped_quantize
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    experts, rows, width = weight.shape
    if gate is not None:
        rows *= 2
    codes = weight.new_empty((experts, rows, width // 2), dtype=torch.uint8)
    scales = weight.new_empty((experts, rows // 128, width // 64, 32, 4, 4), dtype=torch.uint8)
    alpha = weight.new_empty(experts, dtype=torch.float32)
    recipe = NVFP44Over6Config(e4m3_max=448, err_mode="MSE", err_use_fast_math=False)
    mask = weight.new_full((64,), rows, dtype=torch.int32)
    for start in range(0, experts, len(mask)):
        group = slice(start, start + len(mask))
        w = weight[group]
        if gate is not None:
            u = w.unflatten(1, (-1, 64))
            g = gate[group].unflatten(1, (-1, 64))
            w = torch.cat((u, g), dim=2).flatten(1, 2)
        peak = torch.linalg.vector_norm(w, ord=float("inf"), dim=(1, 2)).float()
        alpha[group] = peak.clamp_min_(1e-12) / (448 * 6)
        q, sf = scaled_fp4_grouped_quantize(w.contiguous(), mask, 1.0 / alpha[group], nvfp4_4over6=recipe)
        codes[group].copy_(q.movedim(-1, 0).view(torch.uint8))
        scales[group].copy_(sf.permute(5, 2, 4, 0, 1, 3).view(torch.uint8))
    return codes, scales, alpha


@cache
def _runner(device: torch.device):
    from flashinfer import CuteDslMoEWrapper
    from flashinfer.fused_moe import ActivationType

    with torch.inference_mode(False):
        return CuteDslMoEWrapper(
            num_experts=512,
            top_k=8,
            hidden_size=512,
            intermediate_size=2048,
            device=str(device),
            quant_mode="w4a16",
            activation_type=ActivationType.Swiglu.value,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            use_fused_finalize=False,
        )


class ProtectedExperts(nn.Module):
    """Two local heads with 256 experts each. Routing is supplied by the caller."""

    @torch.no_grad()
    def __init__(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        super().__init__()
        if not (
            gate.shape == up.shape == (512, 2048, 512)
            and down.shape == (512, 512, 2048)
            and gate.is_cuda
            and gate.device == up.device == down.device
            and gate.dtype == up.dtype == down.dtype == torch.bfloat16
        ):
            raise ValueError("Expected two complete MAGI-2 BF16 expert heads on one CUDA device")
        with _PACK_LOCK:
            previous = os.environ.get(_EXACT_MATH)
            os.environ[_EXACT_MATH] = "1"
            try:
                for name, args in (("fc1", (up, gate)), ("fc2", (down,))):
                    codes, scales, alpha = _pack(*args)
                    self.register_buffer(name, codes, persistent=False)
                    self.register_buffer(name + "_scales", scales, persistent=False)
                    self.register_buffer(name + "_alpha", alpha.view(torch.uint8), persistent=False)
            finally:
                if previous is None:
                    os.environ.pop(_EXACT_MATH, None)
                else:
                    os.environ[_EXACT_MATH] = previous

    def forward(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if x.shape != (len(x), 2, 512) or probs.shape != ids.shape or ids.shape != (2, len(x), 8):
            raise ValueError("Expected [N,2,512] tokens and [2,N,8] head-local routes")
        if x.device != self.fc1.device or x.dtype != torch.bfloat16 or not x.is_cuda:
            raise ValueError("BF16 activations and protected weights must share a CUDA device")
        if not len(x):
            return torch.empty_like(x)

        indices = torch.stack((ids[0], ids[1] + 256), dim=1).int().view(-1, 8)
        scores = probs.transpose(0, 1).contiguous().float().view(-1, 8)
        out = _runner(x.device).run(
            x.reshape(-1, 512).contiguous(),
            None,
            indices,
            scores,
            self.fc1,
            self.fc1_scales.permute(3, 4, 1, 5, 2, 0),
            self.fc1_alpha.view(torch.float32),
            None,
            self.fc2,
            self.fc2_scales.permute(3, 4, 1, 5, 2, 0),
            self.fc2_alpha.view(torch.float32),
        )
        return out.view_as(x)
