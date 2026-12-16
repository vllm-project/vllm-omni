# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Index-width and value-parity regression for the SM120 Sage quantization kernels."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "RTX5090"}, num_cards=1),
]


def _require_sm120():
    if not HAS_TRITON:
        pytest.skip("triton not available")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")


def _ttirs(jit_fn):
    return [ck.asm["ttir"] for cache in jit_fn.device_caches.values() for ck in cache[0].values()]


def _assert_no_32bit_offset_mul(ir, allow=()):
    bad = [
        line.strip()
        for line in ir.splitlines()
        if "arith.muli" in line and "i32" in line and not any(a in line for a in allow)
    ]
    assert not bad, "32-bit pointer-offset multiply:\n" + "\n".join(bad[:5])


def test_sage_q_index_width_and_parity():
    _require_sm120()
    from vllm_omni.diffusion.attention.ops import sage_quantization as sq

    B, H, S, D = 1, 2, 1000, 128
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    q8, q_scale = sq.quantize_sage_q_sm120(q)
    torch.accelerator.synchronize()

    qf = q.float()
    ng = ((S + 127) // 128) * 4
    qp = torch.cat([qf, torch.zeros(B, H, ng * 32 - S, D, device="cuda")], 2).reshape(B, H, ng, 32, D)
    ref_scale = qp.abs().amax(dim=(3, 4)).clamp_min(1e-7) / 127.0
    ref8 = torch.clamp(torch.round(qp / ref_scale[..., None, None]), -127, 127).to(torch.int8)
    ref8 = ref8.reshape(B, H, ng * 32, D)[:, :, :S, :]
    assert int((q8.int() - ref8.int()).abs().max()) <= 1
    assert float((q8 != ref8).float().mean()) < 1e-3
    assert torch.equal(q_scale, ref_scale)

    for ir in _ttirs(sq._quantize_sage_q_kernel):
        _assert_no_32bit_offset_mul(ir)


def test_sage_kv_index_width_and_values():
    _require_sm120()
    from vllm_omni.diffusion.attention.ops import sage_quantization as sq

    B, H, S, D = 1, 4, 1000, 128
    torch.manual_seed(0)
    k = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda").transpose(1, 2).contiguous()
    v = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda").transpose(1, 2).contiguous()
    k8, v8, k_scale, v_scale = sq.quantize_sage_kv_sm120(k, v)
    torch.accelerator.synchronize()

    kf = k.float()
    kmean = kf.mean(2).to(torch.bfloat16).float()
    centered = kf - kmean[:, :, None, :]
    nblk = (S + 63) // 64
    pad = nblk * 64 - S
    cp = torch.cat([centered, torch.zeros(B, H, pad, D, device="cuda")], 2).reshape(B, H, nblk, 64, D)
    ks = cp.abs().amax(dim=(3, 4)).clamp_min(1e-7) / 127.0
    ks_full = ks.repeat_interleave(64, dim=-1)[:, :, :S]
    k8_ref = torch.clamp(torch.round(centered / ks_full[..., None]), -127, 127).to(torch.int8)
    assert int((k8.int() - k8_ref.int()).abs().max()) <= 1
    assert float((k8 != k8_ref).float().mean()) < 1e-3
    assert torch.equal(k_scale, ks)

    vs = v.float().abs().amax(2).clamp_min(1e-7) / 2.25
    vq = (v.float() / vs[:, :, None, :]).to(torch.float8_e4m3fn)
    vp = torch.zeros(B, H, D, nblk * 64, dtype=torch.float8_e4m3fn, device="cuda")
    lrow = torch.arange(64, device="cuda")
    rm = lrow % 16
    perm = (lrow // 16) * 16 + (rm // 8) * 2 + ((rm // 2) % 4) * 4 + rm % 2
    for b in range(nblk):
        n = min(64, S - b * 64)
        vp[:, :, :, b * 64 + perm[:n]] = vq[:, :, b * 64 : b * 64 + n, :].permute(0, 1, 3, 2)
    d = (v8.view(torch.uint8).int() - vp.view(torch.uint8).int()).abs()
    assert int(d.max()) <= 1
    assert float((d == 0).float().mean()) > 0.99
    assert torch.equal(v_scale, vs)

    for fn in (
        sq._sage_kv_stats_partial_kernel,
        sq._sage_kv_stats_finalize_kernel,
        sq._quantize_sage_kv_kernel,
    ):
        for ir in _ttirs(fn):
            _assert_no_32bit_offset_mul(ir, allow=("physical_row",))
