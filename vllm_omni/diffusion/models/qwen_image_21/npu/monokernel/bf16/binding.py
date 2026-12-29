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
ROW_BYTES = HIDDEN * 2  # BF16
MAX_TOKENS = 131072


def supports_length(rows: int, prefix: int) -> bool:
    return isinstance(prefix, int) and rows > 0 and prefix >= 0 and rows + prefix <= MAX_TOKENS


class DecodePlan(MonoKernelPlan):
    """Own the FA metadata and scratch for one shape on one NPU stream.

    Instantiate once per decode geometry, then reuse for all blocks and timesteps.
    Only BSND, BF16, unquantized TP1/SP1 inference without padding is supported.
    """

    def __init__(self, library: str | Path, freqs: torch.Tensor, prefix_len: int, *, _sp: bool = False):
        if freqs.ndim != 2 or freqs.shape[1] != HEAD_DIM // 2 or not freqs.is_complex():
            raise ValueError("expected complex target RoPE frequencies [M, 64]")
        self.m = freqs.shape[0]
        self.p = prefix_len
        if not supports_length(self.m, self.p):
            raise ValueError(f"expected M > 0, P >= 0 and M + P <= {MAX_TOKENS}")
        super().__init__(library, freqs.device)
        ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
        plan = self.lib.q21_plan_v2
        plan.argtypes = (u32, u32, ptr, ctypes.POINTER(u32))
        plan.restype = ctypes.c_uint64
        window = u32()
        host = bytearray(plan(self.m, self.p, None, ctypes.byref(window)))
        fa_bytes = plan(self.m, self.p, (ctypes.c_char * len(host)).from_buffer(host), ctypes.byref(window))
        self.meta = torch.frombuffer(host, dtype=torch.uint8).to(self.device)
        self._bind_buffers(window.value, fa_bytes, sp=_sp)
        if not _sp:
            self._pre = self._bind("q21_launch_pre", 2)
            self._fa = self._bind("q21_launch_fa", 0)
            self._post = self._bind("q21_launch_post", 1)
        c, s = freqs.real.float(), freqs.imag.float()
        self.rope = torch.stack((torch.stack((c, c), -1), torch.stack((-s, s), -1)), 1).contiguous()

    def _bind_buffers(self, window: int, fa_bytes: int, *, sp: bool = False) -> None:
        m, total = self.m, self.m + self.p
        if not 0 < window <= m:
            raise ValueError(f"invalid projection window {window} for {m} tokens")
        # Post uses M attention rows plus two 3H FFN panels. SP owns separate QKV.
        post_rows = m + 6 * window
        if sp:
            self.reserve(post_rows * ROW_BYTES)
            return
        # FA reuses the dead packed QKV projection. Keep Q and paged KV live
        # outside both scratch regions until the entire attention launch finishes.
        padded = (total + 127) // 128 * 128
        q_start = m + max(3 * window, (fa_bytes + ROW_BYTES - 1) // ROW_BYTES)
        self.reserve(max(post_rows, q_start + m + 2 * padded) * ROW_BYTES)
        view = self.workspace.view(torch.bfloat16)

        def rows(start: int, length: int) -> torch.Tensor:
            return view[start * HIDDEN : (start + length) * HIDDEN].view(1, length, HEADS, HEAD_DIM)

        self.q = rows(q_start, m)
        self.k = rows(q_start + m, total)
        self.v = rows(q_start + m + padded, total)
        self.attn = rows(0, m)
        self.fa_tmp = self.workspace[m * ROW_BYTES : m * ROW_BYTES + fa_bytes]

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
