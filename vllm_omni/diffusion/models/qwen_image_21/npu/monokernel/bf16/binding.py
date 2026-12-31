# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in CATLASS blocks for Qwen-Image-2.1 on Ascend 910B."""

import ctypes
from pathlib import Path

import torch

from vllm_omni.platforms.npu.monokernel import MonoKernelPlan

from ..weights import BlockWeights

HEADS = 32
HEAD_DIM = 128
HIDDEN = HEADS * HEAD_DIM
INTERMEDIATE = 3 * HIDDEN
ROW_BYTES = HIDDEN * torch.bfloat16.itemsize
MAX_TOKENS = 131072


def supports_length(rows: int, prefix: int) -> bool:
    return isinstance(prefix, int) and rows > 0 and prefix >= 0 and rows + prefix <= MAX_TOKENS


class DecodePlan(MonoKernelPlan):
    """Own the FA metadata and scratch for one shape on one NPU stream.

    Instantiate once per decode geometry, then reuse for all blocks and timesteps.
    Only BSND, BF16, unquantized TP1/SP1 inference without padding is supported.
    """

    def __init__(self, library: str | Path, freqs: torch.Tensor, prefix_len: int, *, _external: bool = False):
        if freqs.ndim != 2 or freqs.shape[1] != HEAD_DIM // 2 or not freqs.is_complex():
            raise ValueError("expected complex RoPE frequencies [M, 64]")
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
        self._bind_buffers(window.value, fa_bytes, external=_external)
        if not _external:
            self._pre = self._bind("q21_launch_pre", 2)
            self._fa = self._bind("q21_launch_fa", 0)
            self._post = self._bind("q21_launch_post", 1)
        c, s = freqs.real.float(), freqs.imag.float()
        self.rope = torch.stack((torch.stack((c, c), -1), torch.stack((-s, s), -1)), 1).contiguous()

    def _bind_buffers(self, window: int, fa_bytes: int, *, external: bool = False) -> None:
        m, total = self.m, self.m + self.p
        if not 0 < window <= m:
            raise ValueError(f"invalid projection window {window} for {m} tokens")
        post_rows = m + 6 * window
        if external:
            self.reserve(post_rows * ROW_BYTES)
            return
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

    def _validate_block(self, x, weights, modulation, *, modulation_rows=1) -> None:
        self._check_stream()
        self._check(x, (1, self.m, HIDDEN))
        if weights.qkv.ndim != 3:
            raise ValueError("call BlockWeights.pack() once before running the plan")
        self._check(weights.qkv, (3 * HIDDEN // 16, HIDDEN, 16))
        self._check(weights.out, (HIDDEN // 16, HIDDEN, 16))
        self._check(weights.gate, (INTERMEDIATE // 16, HIDDEN, 16))
        self._check(weights.up, (INTERMEDIATE // 16, HIDDEN, 16))
        self._check(weights.down, (HIDDEN // 16, INTERMEDIATE, 16))
        self._check(weights.norm_q, (HEAD_DIM,))
        self._check(weights.norm_k, (HEAD_DIM,))
        scale1, gate1, scale2, gate2 = modulation
        for tensor in (scale1, gate1, scale2, gate2):
            self._check(tensor, (modulation_rows, 1, HIDDEN))

    def _validate(self, x, weights, modulation, prefix_k, prefix_v) -> None:
        self._validate_block(x, weights, modulation)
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


_PRE, _POST, _BRIDGE = range(3)
_NCDHW = 30


class ExternalAttentionPlan(DecodePlan):
    """Share Pre → attention → Bridge → ... → Post between prefill and SP decode."""

    def __init__(self, library, freqs, prefix_len):
        super().__init__(library, freqs, prefix_len, _external=True)
        self.qkv = torch.empty((3, 1, self.m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=self.device)

    def _run(self, phase, x, current, next_weights, mod, attn=None, *, cache=()):
        y = x if phase == _PRE else torch.empty_like(x)
        tensors = (
            x,
            next_weights.qkv,
            *current[1:5],
            *next_weights[5:],
            *mod,
            self.rope,
            attn,
            self.qkv,
            self.meta,
            self.workspace,
            y,
            *cache,
        )
        self._submit(self._phase, (self.m, phase, *self._dimensions), tensors)
        return y

    def _attention_output(self, out):
        if self.get_format(out) == _NCDHW:
            out = out.view(1, self.m, HEADS, HEAD_DIM).clone()
        self._check(out, (1, self.m, HEADS, HEAD_DIM))
        return out
