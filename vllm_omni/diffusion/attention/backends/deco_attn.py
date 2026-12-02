# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""DeCo-Attention emulation backend.

Emulates the numerics of DeCo-Attention (NVFP4 Q/K with low-rank compensation
channels, FP8 V) with fake quantization in plain PyTorch, then calls SDPA.
It does not make attention faster.
"""

import math
import os
from functools import lru_cache

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.attention.capabilities import ExecutionContext, ExecutionPathResult

logger = init_logger(__name__)

_HEAD_DIM = 128
_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MODES = ("bf16", "fp8", "nvfp4", "deco", "kernel")
_V_FORMATS = ("fp8", "bf16")


@lru_cache(maxsize=None)
def _hadamard_128_cpu() -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < _HEAD_DIM:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    signs = torch.randint(0, 2, (_HEAD_DIM,), generator=torch.Generator("cpu").manual_seed(0)) * 2 - 1
    return (signs.to(torch.float32)[:, None] * h) / math.sqrt(_HEAD_DIM)


def hadamard_128(device) -> torch.Tensor:
    """Orthonormal 128x128 Sylvester Hadamard matrix with random row signs (seed 0)."""
    return _hadamard_128_cpu().to(device)


def fake_quant_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def fake_quant_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E2M1 value, keep the sign, saturate at 6."""
    grid = torch.tensor(_E2M1_GRID, dtype=torch.float32, device=x.device)
    mids = (grid[:-1] + grid[1:]) / 2
    mag = x.abs().clamp(max=_E2M1_MAX)
    q = grid[torch.bucketize(mag, mids)]
    return torch.copysign(q, x)


def _pow2_scale(amax: torch.Tensor, qmax: float) -> torch.Tensor:
    """2**ceil(log2(amax / qmax)); 1 where amax is 0."""
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    return torch.where(amax > 0, torch.exp2(torch.ceil(torch.log2(safe / qmax))), torch.ones_like(amax))


def nvfp4_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 fake quantization of float32 ``[B, H, S, C]`` (C multiple of 16)."""
    b, h, s, c = x.shape
    if c % 16:
        raise ValueError(f"C must be a multiple of 16, got {c}")
    sg = _pow2_scale(x.abs().amax(dim=(2, 3), keepdim=True), _E2M1_MAX * _E4M3_MAX)  # [B,H,1,1]
    xb = x.reshape(b, h, s, c // 16, 16)
    sg = sg.unsqueeze(-1)  # [B,H,1,1,1]
    blockmax = xb.abs().amax(dim=-1, keepdim=True)
    sig = fake_quant_e4m3(blockmax / (_E2M1_MAX * sg))
    scale = sg * sig
    safe = torch.where(sig > 0, scale, torch.ones_like(scale))
    out = torch.where(sig > 0, scale * fake_quant_e2m1(xb / safe), torch.zeros_like(xb))
    return out.reshape(b, h, s, c)


def _fp8_pow2_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """E4M3 fake quantization of ``[B, H, S, D]`` with one power-of-two scale per (B, H)."""
    s = _pow2_scale(x.abs().amax(dim=(2, 3), keepdim=True), _E4M3_MAX)
    return fake_quant_e4m3(x / s) * s


def _quant_v_fp8(v: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Block-mean-centered FP8 fake quantization of V ``[B, H, S, D]``."""
    b, h, s, d = v.shape
    full = (s // block) * block
    centered_parts, mean_parts = [], []
    if full:
        vb = v[:, :, :full].reshape(b, h, full // block, block, d)
        m = vb.mean(dim=3, keepdim=True)
        centered_parts.append((vb - m).reshape(b, h, full, d))
        mean_parts.append(m.expand_as(vb).reshape(b, h, full, d))
    if full < s:
        tail = v[:, :, full:]
        m = tail.mean(dim=2, keepdim=True)
        centered_parts.append(tail - m)
        mean_parts.append(m.expand_as(tail))
    centered = torch.cat(centered_parts, dim=2)
    mean = torch.cat(mean_parts, dim=2)
    return _fp8_pow2_fake_quant(centered) + mean


def _sdpa(q, k, v, scale=None):
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=True
    )


def _basis(q_r: torch.Tensor, k_r: torch.Tensor, rank: int) -> torch.Tensor:
    """Per K/V head compensation basis ``[B, Hkv, 128, rank]`` from rotated, unquantized Q/K."""
    b, hq, sq, d = q_r.shape
    hkv, skv = k_r.shape[1], k_r.shape[2]
    nq = min(max(sq // 256, 2 * rank), sq)
    nk = min(max(skv // 256, 2 * rank), skv)
    iq = torch.randperm(sq, generator=torch.Generator(device="cpu").manual_seed(0))[:nq].to(q_r.device)
    ik = torch.randperm(skv, generator=torch.Generator(device="cpu").manual_seed(0))[:nk].to(k_r.device)
    k_s = k_r[:, :, ik].to(torch.float64)  # [B,Hkv,nk,d]
    q_s = q_r[:, :, iq].to(torch.float64).reshape(b, hkv, hq // hkv, nq, d)
    gk = k_s.transpose(-1, -2) @ k_s  # [B,Hkv,d,d]
    gq = q_s.transpose(-1, -2) @ q_s  # [B,Hkv,rep,d,d]
    gk = gk / gk.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-30)
    gq = gq / gq.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-30)
    g = gk + gq.mean(dim=2)
    _, vecs = torch.linalg.eigh(g)
    return vecs[..., -rank:].to(torch.float32)  # eigenvalues ascending; keep the largest


def deco_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: str = "deco",
    rank: int = 32,
    v_format: str = "fp8",
) -> torch.Tensor:
    """Emulated DeCo-Attention. q ``[B,Sq,Hq,128]``, k and v ``[B,Skv,Hkv,128]``."""
    if mode not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; valid: {_MODES}")
    if v_format not in _V_FORMATS:
        raise ValueError(f"Unknown v_format {v_format!r}; valid: {_V_FORMATS}")
    if q.shape[-1] != _HEAD_DIM or k.shape[-1] != _HEAD_DIM or v.shape[-1] != _HEAD_DIM:
        raise ValueError(f"Head size must be {_HEAD_DIM}")
    hq, hkv = q.shape[2], k.shape[2]
    if hkv == 0 or hq % hkv:
        raise ValueError(f"GQA requires Hq % Hkv == 0, got {hq} and {hkv}")
    out_dtype = q.dtype
    qt, kt, vt = (x.permute(0, 2, 1, 3) for x in (q, k, v))  # [B,H,S,D]

    if mode == "bf16":
        return _sdpa(qt, kt, vt).permute(0, 2, 1, 3)

    qf, kf, vf = (x.to(torch.float32) for x in (qt, kt, vt))

    if mode == "fp8":
        o = _sdpa(*(_fp8_pow2_fake_quant(x).to(out_dtype) for x in (qf, kf, vf)))
        return o.permute(0, 2, 1, 3)

    vq = _quant_v_fp8(vf) if v_format == "fp8" else vf
    h = hadamard_128(qf.device)
    q_r = qf @ h.T
    k_r = kf @ h.T
    q_hat = nvfp4_fake_quant(q_r)
    k_hat = nvfp4_fake_quant(k_r)

    if mode == "nvfp4":
        o = _sdpa(q_hat.to(out_dtype), k_hat.to(out_dtype), vq.to(out_dtype))
        return o.permute(0, 2, 1, 3)

    rep = hq // hkv
    basis_k = _basis(q_r, k_r, rank)  # [B,Hkv,128,r]
    basis_q = basis_k.repeat_interleave(rep, dim=1)  # [B,Hq,128,r]
    dq = q_r - q_hat
    dk = k_r - k_hat
    q_prime = torch.cat(
        [q_hat, nvfp4_fake_quant(dq @ basis_q), nvfp4_fake_quant(q_hat @ basis_q)], dim=-1
    )
    k_prime = torch.cat(
        [k_hat, nvfp4_fake_quant(k_hat @ basis_k), nvfp4_fake_quant(dk @ basis_k)], dim=-1
    )
    del q_r, k_r, q_hat, k_hat, dq, dk
    v_pad = torch.nn.functional.pad(vq, (0, k_prime.shape[-1] - _HEAD_DIM))
    o = _sdpa(q_prime.to(out_dtype), k_prime.to(out_dtype), v_pad.to(out_dtype), scale=1.0 / math.sqrt(_HEAD_DIM))
    return o[..., :_HEAD_DIM].permute(0, 2, 1, 3)


@torch.compiler.disable
def deco_kernel_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Real DeCo-Attention kernels (rank 32, FP8 PV). q ``[B,Sq,Hq,128]``, k and v ``[B,Skv,Hkv,128]``, BF16, CUDA.

    Native GQA: K'/V stay at ``Hkv`` heads; the basis is estimated per K/V group (K/V head and its Q heads).
    ``Sq < Skv``: Q is zero-padded at the front to ``Skv`` rows and the last ``Sq`` rows of the output are returned.
    """
    try:
        from vllm_omni.diffusion.attention.backends import deco_kernels as dk
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"DeCo kernels are not available: {e!r}") from e
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    if sq > skv:
        raise ValueError(f"Sq ({sq}) must not exceed Skv ({skv})")
    if hq % hkv:
        raise ValueError(f"Hq ({hq}) must be a multiple of Hkv ({hkv})")
    if sq < skv:
        qp = torch.zeros(b, skv, hq, d, dtype=q.dtype, device=q.device)
        qp[:, skv - sq :] = q
        q = qp
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    workspace = torch.empty(
        dk.workspace_size(b, skv, hq, q.device, pv="fp8", kv_heads=hkv), dtype=torch.uint8, device=q.device
    )
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        dk.attention(dk.prepare(q, k, v, workspace, pv="fp8"), out)
    return out[:, skv - sq :]


class DeCoAttentionBackend(SDPABackend):
    """Emulation of DeCo-Attention numerics on top of SDPA (no speedup)."""

    @staticmethod
    def get_name() -> str:
        return "DECO_ATTN"

    @staticmethod
    def get_impl_cls() -> type["DeCoAttentionImpl"]:
        return DeCoAttentionImpl


class DeCoAttentionImpl(SDPAImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            backend_kwargs=backend_kwargs,
            **extra_impl_args,
        )
        self.head_size = head_size
        self.mode = os.environ.get("VLLM_OMNI_DECO_MODE", "deco")
        self.rank = int(os.environ.get("VLLM_OMNI_DECO_RANK", "32"))
        self.v_format = os.environ.get("VLLM_OMNI_DECO_V", "fp8")
        self.min_len = int(os.environ.get("VLLM_OMNI_DECO_MIN_LEN", "1024"))
        if self.mode not in _MODES:
            raise ValueError(f"VLLM_OMNI_DECO_MODE must be one of {_MODES}, got {self.mode!r}")
        if self.v_format not in _V_FORMATS:
            raise ValueError(f"VLLM_OMNI_DECO_V must be one of {_V_FORMATS}, got {self.v_format!r}")
        self._warned: set[str] = set()

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        return ExecutionPathResult.unmigrated("DECO_ATTN", context, path="deco_emulation")

    def _fallback_reason(self, query, key, attn_metadata) -> str | None:
        if self.head_size != _HEAD_DIM or query.shape[-1] != _HEAD_DIM:
            return f"head size is not {_HEAD_DIM}"
        if self.causal:
            return "causal attention"
        if attn_metadata is not None:
            if attn_metadata.attn_mask is not None:
                return "attn_mask is set"
            if any(t is not None for t in (attn_metadata.joint_query, attn_metadata.joint_key, attn_metadata.joint_value)):
                return "joint tensors are set"
        if key.shape[2] == 0 or query.shape[2] % key.shape[2]:
            return "query heads are not a multiple of K/V heads"
        if key.shape[1] < self.min_len:
            return f"K/V length is below VLLM_OMNI_DECO_MIN_LEN ({self.min_len})"
        return None

    def _forward(self, query, key, value, attn_metadata, **fallback_kwargs) -> torch.Tensor:
        reason = self._fallback_reason(query, key, attn_metadata)
        if reason is None:
            if self.mode == "kernel":
                if query.shape[1] <= key.shape[1] and query.dtype == torch.bfloat16:
                    return deco_kernel_attention(query, key, value)
                reason = "kernel mode needs Sq <= Skv and BF16"
            else:
                return deco_attention(query, key, value, mode=self.mode, rank=self.rank, v_format=self.v_format)
        if reason not in self._warned:
            self._warned.add(reason)
            logger.warning("DECO_ATTN falls back to SDPA: %s", reason)
        return self._forward_impl(query, key, value, attn_metadata, **fallback_kwargs)

    def forward_cuda(self, query, key, value, attn_metadata=None):
        return self._forward(query, key, value, attn_metadata, mask_mode="broadcast_k", use_gqa_custom_op=True)

    def forward_native(self, query, key, value, attn_metadata=None):
        return self._forward(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_xpu(self, query, key, value, attn_metadata=None):
        return self.forward_native(query, key, value, attn_metadata)

    def forward_hip(self, query, key, value, attn_metadata=None):
        return self.forward_native(query, key, value, attn_metadata)

    def forward_oot(self, query, key, value, attn_metadata=None):
        return self.forward_native(query, key, value, attn_metadata)
