# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in CATLASS decode blocks for Qwen-Image-2.1 on Ascend 910B."""

import ctypes
from pathlib import Path

import torch

from vllm_omni.platforms.npu.monokernel import MonoKernelPlan

from ..weights import BlockWeights

HEADS = 32
HEAD_DIM = 128
HIDDEN = HEADS * HEAD_DIM
INTERMEDIATE = 3 * HIDDEN


class DecodePlan(MonoKernelPlan):
    """Own the FA metadata and scratch for one shape on one NPU stream.

    Instantiate once per decode geometry, then reuse for all blocks and timesteps.
    Only BSND, BF16, unquantized TP1/SP1 inference without padding is supported.
    """

    def __init__(self, library: str | Path, freqs: torch.Tensor, prefix_len: int, *, _sp: bool = False):
        if freqs.ndim != 2 or freqs.shape[1] != HEAD_DIM // 2 or not freqs.is_complex():
            raise ValueError("expected complex target RoPE frequencies [M, 64]")
        super().__init__(library, freqs.device)
        self.m = freqs.shape[0]
        self.p = prefix_len
        if not isinstance(prefix_len, int) or self.m <= 0 or prefix_len < 0 or self.m + self.p > 131072:
            raise ValueError("expected M > 0, P >= 0 and M + P <= 131072")
        ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
        self.lib.q21_plan.argtypes = (u32, u32, ptr)
        self.lib.q21_plan.restype = ctypes.c_uint64
        host = bytearray(self.lib.q21_plan(self.m, self.p, None))
        size = self.lib.q21_plan(self.m, self.p, (ctypes.c_char * len(host)).from_buffer(host))
        self.meta = torch.frombuffer(host, dtype=torch.uint8).to(self.device)
        if _sp:
            size = 7 * self.m * HIDDEN * 2
        self.reserve(size)
        if not _sp:
            self._pre = self._bind("q21_launch_pre", 2)
            self._fa = self._bind("q21_launch_fa", 0)
            self._post = self._bind("q21_launch_post", 1)
            self._bind_buffers()
        c, s = freqs.real.float(), freqs.imag.float()
        self.rope = torch.stack((torch.stack((c, c), -1), torch.stack((-s, s), -1)), 1).contiguous()

    def _bind_buffers(self) -> None:
        # Layout in BF16 rows: normalized input, packed QKV, Q, padded K/V,
        # then FA scratch. Post reuses the first seven M-row panels.
        m, total = self.m, self.m + self.p
        padded = (total + 127) // 128 * 128
        view = self.workspace.view(torch.bfloat16)

        def rows(start: int, length: int) -> torch.Tensor:
            return view[start * HIDDEN : (start + length) * HIDDEN].view(1, length, HEADS, HEAD_DIM)

        self.q = rows(4 * m, m)
        self.k = rows(5 * m, total)
        self.v = rows(5 * m + padded, total)
        self.attn = rows(0, m)
        self.fa_tmp = self.workspace[(5 * m + 2 * padded) * HIDDEN * 2 :]

    def _validate(self, x, weights, modulation, prefix_k, prefix_v) -> None:
        self._check_stream()
        self._check(x, (1, self.m, HIDDEN))
        if weights.qkv.ndim != 3:
            raise ValueError("call BlockWeights.pack() once before decoding")
        self._check(weights.qkv, (3 * HIDDEN // 16, HIDDEN, 16))
        self._check(weights.out, (HIDDEN // 16, HIDDEN, 16))
        self._check(weights.gate, (INTERMEDIATE // 16, HIDDEN, 16))
        self._check(weights.up, (INTERMEDIATE // 16, HIDDEN, 16))
        self._check(weights.down, (HIDDEN // 16, INTERMEDIATE, 16))
        self._check(weights.norm_q, (HEAD_DIM,))
        self._check(weights.norm_k, (HEAD_DIM,))
        scale1, gate1, scale2, gate2 = modulation
        for tensor in (scale1, gate1, scale2, gate2):
            self._check(tensor, (1, 1, HIDDEN))
        for tensor in (prefix_k, prefix_v):
            self._check(tensor, (1, self.p, HEADS, HEAD_DIM))

    def __call__(
        self,
        x: torch.Tensor,
        weights: BlockWeights,
        modulation: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> torch.Tensor:
        self._validate(x, weights, modulation, prefix_k, prefix_v)
        scale1, gate1, scale2, gate2 = modulation
        y = torch.empty_like(x)
        # Flush framework submissions once. All three raw launches are ordered
        # on this stream. There are no intervening torch operations or copies.
        self.stream.synchronize()
        stream = self.stream.npu_stream
        self._launch(
            stream,
            self._pre,
            (self.m, self.p),
            (
                x,
                weights.qkv,
                weights.norm_q,
                weights.norm_k,
                scale1,
                self.rope,
                prefix_k,
                prefix_v,
                self.meta,
                self.workspace,
                self.q,
                self.k,
                self.v,
            ),
        )
        self._launch(stream, self._fa, (), (self.q, self.k, self.v, self.attn, self.meta, self.fa_tmp))
        self._launch(
            stream,
            self._post,
            (self.m,),
            (
                x,
                self.attn,
                weights.out,
                weights.gate,
                weights.up,
                weights.down,
                gate1,
                scale2,
                gate2,
                self.workspace,
                y,
            ),
        )
        return y
