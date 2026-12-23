# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan2.2 fused Q/K RMSNorm + RoPE feed for the Intel XPU DeepSymm MXFP4 ring.

The deepklox kernel runs only on Xe3P, so these CPU tests cover the route decision (which layers
take the feed), the wrapper's operand packing against a reference implementation of the kernel
contract, and the Wan / Wan S2V self-attention wiring: with the reference kernel, the fused feed
gives the same output as the unfused norm -> RoPE -> attention path.
"""

import socket
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.diffusion.layers.fused_qk_norm_rope_deepsymm as fqk
from vllm_omni.diffusion.models.wan2_2 import wan2_2_s2v_transformer as s2v_mod
from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan_mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_HEAD_DIM = 128


def _reference_kernel(qkv, q_weight, k_weight, cos_sin, eps):
    """deepklox ``fused_norm_rope_quant(..., ring_precision="bf16")``: full-row RMSNorm, interleaved RoPE."""
    tokens, _, heads, dim = qkv.shape
    half = dim // 2
    cos = cos_sin[:, :half].view(tokens, 1, half)
    sin = cos_sin[:, half:].view(tokens, 1, half)

    def norm_rope(x, weight):
        xf = x.float().reshape(tokens, heads * dim)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        x1, x2 = xf.view(tokens, heads, half, 2).unbind(-1)
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2).to(qkv.dtype)

    return norm_rope(qkv[:, 0], q_weight), norm_rope(qkv[:, 1], k_weight), qkv[:, 2].clone()


@pytest.fixture
def reference_op(monkeypatch):
    calls = []

    def op(qkv, q_weight, k_weight, cos_sin, eps):
        calls.append((qkv.shape, cos_sin.shape, cos_sin.dtype, eps))
        return _reference_kernel(qkv, q_weight, k_weight, cos_sin, eps)

    monkeypatch.setattr(fqk.torch.ops, "vllm_omni", SimpleNamespace(wan_fused_qk_norm_rope_bf16=op))
    return calls


@pytest.fixture
def tp1_group(monkeypatch):
    """Single-process TP group so the parallel linears construct on CPU, with torch SDPA attention."""
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    from vllm_omni.diffusion.attention import layer
    from vllm_omni.diffusion.layers.custom_op import CustomOp

    monkeypatch.setattr(layer, "get_attn_backend_for_role", lambda **kwargs: (layer.SDPABackend, None))
    monkeypatch.setattr(CustomOp, "dispatch_forward", lambda self: self.forward_native)
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", str(port))
    init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    initialize_model_parallel()
    yield
    cleanup_dist_env_and_memory()


def _layer(use_ring=True, layer_idx=3):
    return SimpleNamespace(use_ring=use_ring, layer_idx=layer_idx)


@pytest.fixture
def kernel_present(monkeypatch):
    monkeypatch.setattr(fqk, "_KERNEL", object())


def test_route_needs_the_kernel(monkeypatch):
    monkeypatch.setattr(fqk, "_KERNEL", None)
    monkeypatch.setattr(fqk, "_ring_reaches_deepsymm_mxfp4", lambda idx: True)
    assert fqk.fused_qk_norm_rope_route(_layer()) is None


@pytest.mark.parametrize(
    ("layer", "enabled", "reaches", "expected"),
    [
        (_layer(), True, True, fqk.RING_BF16),
        (_layer(), False, True, None),  # --no-fused-qk-norm-rope
        (_layer(), True, False, None),  # not the DeepSymm MXFP4 ring
        (_layer(use_ring=False), True, True, None),  # no ring SP
        (_layer(layer_idx=None), True, True, None),  # no block index: forced blocks cannot be checked
    ],
)
def test_route(kernel_present, monkeypatch, layer, enabled, reaches, expected):
    monkeypatch.setattr(fqk, "_ring_reaches_deepsymm_mxfp4", lambda idx: reaches)
    assert fqk.fused_qk_norm_rope_route(layer, enabled) == expected


@pytest.fixture
def xpu_ring(monkeypatch):
    """The platform ring selector's inputs: Xe3P, DeepSymm ring present, ring-only SP, SAGE_ATTN_PRECISION=mxfp4."""
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.platforms.xpu import utils as xpu_utils
    from vllm_omni.platforms.xpu.attention.ring import select

    state = SimpleNamespace(ulysses=1)
    monkeypatch.setattr(xpu_utils, "is_xe3p", lambda: True)
    monkeypatch.setattr(select, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: SimpleNamespace(ulysses_world_size=state.ulysses))
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp4")
    monkeypatch.delenv("SAGE_ATTN_FORCE_SDPA_BLOCKS", raising=False)
    return state


def test_ring_reaches_deepsymm_mxfp4(xpu_ring):
    assert fqk._ring_reaches_deepsymm_mxfp4(3)


def test_ring_route_skips_forced_blocks(xpu_ring, monkeypatch):
    monkeypatch.setenv("SAGE_ATTN_FORCE_SDPA_BLOCKS", "0,3")
    assert not fqk._ring_reaches_deepsymm_mxfp4(3)
    assert fqk._ring_reaches_deepsymm_mxfp4(4)


def test_ring_route_needs_pure_ring(xpu_ring):
    xpu_ring.ulysses = 2
    assert not fqk._ring_reaches_deepsymm_mxfp4(3)


def test_ring_route_needs_mxfp4_ring_precision(xpu_ring, monkeypatch):
    from vllm_omni.platforms.xpu.attention.precision import VALUES, sage_attn_precision

    for value in VALUES:
        monkeypatch.setenv("SAGE_ATTN_PRECISION", value)
        assert fqk._ring_reaches_deepsymm_mxfp4(3) == (sage_attn_precision().deepsymm_ring_precision == "mxfp4")


def test_ring_route_needs_xe3p(xpu_ring, monkeypatch):
    from vllm_omni.platforms.xpu import utils as xpu_utils

    monkeypatch.setattr(xpu_utils, "is_xe3p", lambda: False)
    assert not fqk._ring_reaches_deepsymm_mxfp4(3)


def test_wrapper_packs_operands(reference_op):
    torch.manual_seed(0)
    tokens, heads = 6, 2
    hidden = heads * _HEAD_DIM
    qkv = torch.randn(1, tokens, 3 * hidden, dtype=torch.bfloat16)
    q_w = torch.rand(hidden, dtype=torch.bfloat16) + 0.5
    k_w = torch.rand(hidden, dtype=torch.bfloat16) + 0.5
    theta = torch.rand(1, tokens, 1, _HEAD_DIM // 2) * 6
    cos, sin = theta.cos().to(torch.bfloat16), theta.sin().to(torch.bfloat16)

    q, k, v = fqk.fused_qk_norm_rope_bf16(qkv, heads, q_w, k_w, 1e-6, cos, sin)

    assert reference_op == [((tokens, 3, heads, _HEAD_DIM), (tokens, _HEAD_DIM), torch.float32, 1e-6)]
    assert q.shape == k.shape == v.shape == (1, tokens, heads, _HEAD_DIM)
    ref_q, ref_k, _ = qkv.view(tokens, 3, heads, _HEAD_DIM).unbind(1)
    torch.testing.assert_close(v[0], qkv.view(tokens, 3, heads, _HEAD_DIM)[:, 2])
    assert not torch.equal(q[0], ref_q) and not torch.equal(k[0], ref_k)


def _sdpa(query, key, value, attn_metadata=None):
    """[B, S, H, D] attention; stands in for the layer's backend, which these tests do not exercise."""
    out = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2).float(), key.transpose(1, 2).float(), value.transpose(1, 2).float()
    )
    return out.transpose(1, 2).to(query.dtype)


def _init(module):
    """The parallel linears allocate uninitialized weights."""
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(0.0, 0.05)
        module.norm_q.weight.uniform_(0.5, 1.5)
        module.norm_k.weight.uniform_(0.5, 1.5)


def _wan_rope(tokens):
    theta = torch.rand(1, tokens, 1, _HEAD_DIM // 2) * 6
    return theta.cos().to(torch.bfloat16), theta.sin().to(torch.bfloat16)


def test_wan_self_attention_fused_matches_unfused(tp1_group, reference_op):
    torch.manual_seed(0)
    attn = wan_mod.WanSelfAttention(dim=256, num_heads=2, head_dim=_HEAD_DIM, eps=1e-6).to(torch.bfloat16).eval()
    attn.attn.forward = _sdpa
    _init(attn)
    x = torch.randn(1, 10, 256, dtype=torch.bfloat16)
    rope = _wan_rope(10)

    with torch.no_grad():
        unfused = attn(x, rope)
        attn.fused_qk_norm_rope_route = fqk.RING_BF16
        fused = attn(x, rope)

    assert len(reference_op) == 1
    torch.testing.assert_close(fused, unfused, atol=2e-2, rtol=2e-2)


def test_wan_self_attention_unpinned_route_keeps_unfused_path(tp1_group, reference_op):
    attn = wan_mod.WanSelfAttention(dim=256, num_heads=2, head_dim=_HEAD_DIM).to(torch.bfloat16).eval()
    attn.attn.forward = _sdpa
    _init(attn)
    with torch.no_grad():
        attn(torch.randn(1, 4, 256, dtype=torch.bfloat16), _wan_rope(4))
    assert reference_op == []


def test_wan_s2v_self_attention_fused_matches_unfused(tp1_group, reference_op):
    torch.manual_seed(0)
    attn = s2v_mod.WanS2VSelfAttention(dim=256, num_heads=2, eps=1e-6).to(torch.bfloat16).eval()
    attn.attn.forward = _sdpa
    _init(attn)
    x = torch.randn(1, 10, 256, dtype=torch.bfloat16)
    freqs = torch.polar(torch.ones(1, 12, 1, _HEAD_DIM // 2), torch.rand(1, 12, 1, _HEAD_DIM // 2) * 6)

    with torch.no_grad():
        unfused = attn(x, None, None, freqs)
        attn.fused_qk_norm_rope_route = fqk.RING_BF16
        fused = attn(x, None, None, freqs)

    assert len(reference_op) == 1
    torch.testing.assert_close(fused, unfused, atol=2e-2, rtol=2e-2)


def test_resolve_routes_reads_config(monkeypatch):
    """``OmniDiffusionConfig.xpu_deepsymm_fused_qk_norm_rope=False`` reaches every route decision."""
    seen = []
    monkeypatch.setattr(wan_mod, "fused_qk_norm_rope_route", lambda attn, enabled: seen.append(enabled))
    monkeypatch.setattr(wan_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        wan_mod,
        "get_forward_context",
        lambda: SimpleNamespace(omni_diffusion_config=SimpleNamespace(xpu_deepsymm_fused_qk_norm_rope=False)),
    )
    attn1 = wan_mod.WanSelfAttention.__new__(wan_mod.WanSelfAttention)
    torch.nn.Module.__init__(attn1)
    attn1.attn = torch.nn.Identity()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn1=attn1)], start_layer=0, end_layer=1)

    wan_mod.WanTransformer3DModel.resolve_fused_qk_norm_rope_routes(model)
    wan_mod.WanTransformer3DModel.resolve_fused_qk_norm_rope_routes(model)  # once only

    assert seen == [False]


def test_s2v_resolve_routes_reads_config(monkeypatch):
    """The S2V resolver reads the same switch and pins every self-attention once."""
    seen = []
    monkeypatch.setattr(s2v_mod, "fused_qk_norm_rope_route", lambda attn, enabled: seen.append(enabled))
    monkeypatch.setattr(s2v_mod, "fused_qk_norm_rope_enabled", lambda: False)
    self_attn = s2v_mod.WanS2VSelfAttention.__new__(s2v_mod.WanS2VSelfAttention)
    torch.nn.Module.__init__(self_attn)
    self_attn.attn = torch.nn.Identity()
    model = SimpleNamespace(blocks=[SimpleNamespace(self_attn=self_attn), SimpleNamespace(self_attn=None)])

    s2v_mod.WanS2VTransformer3DModel.resolve_fused_qk_norm_rope_routes(model)
    s2v_mod.WanS2VTransformer3DModel.resolve_fused_qk_norm_rope_routes(model)

    assert seen == [False]
