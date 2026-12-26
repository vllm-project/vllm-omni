# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Index-width and parity checks for the MOSS-Image fused Triton ops."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
]


def _require_cuda():
    if not HAS_TRITON:
        pytest.skip("triton not available")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")


def _ttirs(jit_fn):
    ttirs = [ck.asm["ttir"] for cache in jit_fn.device_caches.values() for ck in cache[0].values()]
    assert ttirs, f"no compiled Triton kernel found for {jit_fn}"
    return ttirs


def _assert_no_32bit_offset_mul(ir, allow=()):
    bad = [
        line.strip()
        for line in ir.splitlines()
        if "arith.muli" in line and "i32" in line and not any(a in line for a in allow)
    ]
    assert not bad, "32-bit pointer-offset multiply:\n" + "\n".join(bad[:5])


def test_gated_residual_parity_and_width():
    _require_cuda()
    from vllm_omni.diffusion.models.mossimage import ops

    B, S, D = 2, 64, 1024
    torch.manual_seed(0)
    x = torch.randn(B, S, D, dtype=torch.bfloat16, device="cuda")
    y = torch.randn_like(x)
    g = torch.randn(B, D, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        out = ops.gated_residual(x, y, g)
        ref = x + y * g[:, None]
    assert torch.equal(out, ref)
    for ir in _ttirs(ops._gated_residual_kernel):
        _assert_no_32bit_offset_mul(ir)


def test_situ_and_rotate_parity_and_width():
    _require_cuda()
    from vllm_omni.diffusion.models.mossimage import ops

    B, S, H, D = 2, 16, 4, 128
    torch.manual_seed(0)
    h = torch.randn(B, S, 1024, dtype=torch.bfloat16, device="cuda")
    g = torch.randn_like(h)
    with torch.no_grad():
        out = ops.try_situ(h, g)
        ref = (4.0 * torch.tanh(g.float() / 4.0) * torch.sigmoid(g.float())) * (
            25.0 * torch.tanh(h.float() / 25.0)
        )
    assert out is not None
    torch.testing.assert_close(out.float(), ref, atol=0.05, rtol=0.02)
    for ir in _ttirs(ops._situ_kernel):
        _assert_no_32bit_offset_mul(ir)

    q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    rope = torch.randn(1, S, D, dtype=torch.bfloat16, device="cuda")

    def eager_rotate(x, rp):
        sin, cos = rp.chunk(2, -1)
        sin = torch.cat((sin, sin), -1).unsqueeze(-2)
        cos = torch.cat((cos, cos), -1).unsqueeze(-2)
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat((-b, a), -1) * sin

    with torch.no_grad():
        rq, rk = ops.try_rotate_qk(q, k, rope)
        torch.testing.assert_close(rq.float(), eager_rotate(q.clone(), rope).float(), atol=0.05, rtol=0.02)
        torch.testing.assert_close(rk.float(), eager_rotate(k.clone(), rope).float(), atol=0.05, rtol=0.02)
    for ir in _ttirs(ops._rotate_qk_kernel):
        _assert_no_32bit_offset_mul(ir)


@pytest.mark.parametrize(
    "dim,kernel_name,allow",
    [
        # _rms_full_kernel computes `offset = base + chunk * 128 + lane * 4`;
        # `lane * 4` is a lane-local constant product (lane < 32, so <= 124)
        # independent of program_id, while the pointer base is int64.
        (128, "_rms_full_kernel", ("tensor<1x32xi32>",)),
        (1024, "_rms_tail_kernel", ()),
    ],
)
def test_rms_norm_parity_and_width(monkeypatch, dim, kernel_name, allow):
    _require_cuda()
    from vllm_omni.diffusion.models.mossimage import ops

    monkeypatch.setattr(ops, "_MATCHED_REDUCTION", True)
    B, S = 2, 16
    torch.manual_seed(0)
    x = torch.randn(B, S, dim, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(dim, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        out = ops.try_rms_norm(x, w)
    assert out is not None
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * w
    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.02)
    # _ttirs asserts the expected kernel actually compiled (no empty-pass), so
    # D=128 inspects _rms_full_kernel and D=1024 inspects _rms_tail_kernel.
    for ir in _ttirs(getattr(ops, kernel_name)):
        _assert_no_32bit_offset_mul(ir, allow=allow)


def test_qk_norm_rope_parity_and_width(monkeypatch):
    _require_cuda()
    from vllm_omni.diffusion.models.mossimage import ops

    monkeypatch.setattr(ops, "_MATCHED_REDUCTION", True)
    B, S, H, D = 2, 16, 4, 128
    torch.manual_seed(0)

    q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    qw = torch.randn(D, dtype=torch.bfloat16, device="cuda")
    kw = torch.randn(D, dtype=torch.bfloat16, device="cuda")
    rope = torch.randn(1, S, D, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        res = ops.try_qk_norm_rope(q, k, qw, kw, rope)
    assert res is not None

    def eager_norm_rope(x, w):
        xf = x.float()
        n = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * w
        sin, cos = rope.chunk(2, -1)
        sin = torch.cat((sin, sin), -1).unsqueeze(-2)
        cos = torch.cat((cos, cos), -1).unsqueeze(-2)
        a, b = n.chunk(2, -1)
        return n * cos + torch.cat((-b, a), -1) * sin

    qn, kn = res
    torch.testing.assert_close(qn.float(), eager_norm_rope(q, qw).float(), atol=0.1, rtol=0.05)
    torch.testing.assert_close(kn.float(), eager_norm_rope(k, kw).float(), atol=0.1, rtol=0.05)
    for ir in _ttirs(ops._qk_norm_rope_kernel):
        _assert_no_32bit_offset_mul(ir, allow=("rows", "offset_32"))
