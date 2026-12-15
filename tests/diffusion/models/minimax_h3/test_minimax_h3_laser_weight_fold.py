# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Ascend LaserAttention 2^8 input scale weight folding."""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.layer import StrategyAttention
from vllm_omni.diffusion.models.minimax_h3.dit_offload import MiniMaxH3DiTOffloader
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MINIMAX_H3_LASER_INPUT_SCALE,
    MiniMaxH3Attention,
)


class _DummyBackend:
    def __init__(
        self,
        name: str = "FLASH_ATTN",
        *,
        supports_prefix: bool = True,
        supports_mask_free: bool = True,
        supports_multi_doc: bool = False,
    ):
        self._name = name
        self.supports_prefix_kv_slicing = supports_prefix
        self._supports_mask_free = supports_mask_free
        self._supports_multi_doc = supports_multi_doc

    def get_name(self) -> str:
        return self._name

    def supports_packed_mask_free(self) -> bool:
        return self._supports_mask_free

    def supports_multi_doc_packed_varlen(self) -> bool:
        return self._supports_multi_doc


class _DummyAttentionLayer(nn.Module):
    def __init__(
        self,
        backend_name: str = "FLASH_ATTN",
        *,
        use_ring: bool = False,
        causal: bool = False,
        schedule_configured: bool = False,
        sp_enabled: bool = False,
        sp_name: str = "none",
        explicit_cross_contract: bool = False,
    ):
        super().__init__()
        self.attn_backend = _DummyBackend(backend_name)
        self.use_ring = use_ring
        self.causal = causal
        self._schedule_configured = schedule_configured
        self._has_custom_attention = False
        self._scheduler_paged_kv = False
        self._has_spec_quantization = False
        self._explicit_cross_contract = explicit_cross_contract
        # Mirror Attention.__init__: sdpa_fallback is always instantiated for
        # non-custom attention layers and must not block eligible FLASH_ATTN folding.
        self.sdpa_fallback = object()
        self.parallel_strategy = SimpleNamespace(enabled=sp_enabled, name=sp_name)

    def effective_attention(self):
        return self, self.attn_backend, None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, metadata: AttentionMetadata):
        # Reference SDPA matching standard uncompensated softmax_scale = 1/sqrt(head_dim).
        scale = 1.0 / math.sqrt(q.shape[-1])
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            scale=scale,
        )
        return out.transpose(1, 2).to(q.dtype)


class _DummyLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, *, bias: bool = False, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype)) if bias else None
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight, self.bias), None


class _DummyNorm(nn.Module):
    def __init__(self, dim: int, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype) + 0.1 * torch.randn(dim, dtype=dtype))
        self.variance_epsilon = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x.float() * rms * self.weight.float()).to(x.dtype)


def _make_stub_attn(
    *,
    bias: bool = False,
    vdn: object = None,
    gate: object = None,
    sla: object = None,
    dtype: torch.dtype = torch.bfloat16,
    q_norm_dtype: torch.dtype | None = None,
    backend_name: str = "FLASH_ATTN",
    allow_laser_weight_fold: bool = True,
    use_ring: bool = False,
    causal: bool = False,
    schedule_configured: bool = False,
    sp_enabled: bool = False,
    sp_name: str = "none",
    explicit_cross_contract: bool = False,
    use_strategy_attention: bool = False,
) -> MiniMaxH3Attention:
    attn = object.__new__(MiniMaxH3Attention)
    nn.Module.__init__(attn)
    attn._prefix = "transformer.blocks.0.attn"
    attn.num_heads = 4
    attn.num_kv_heads = 4
    attn.head_dim = 16
    attn.softmax_scale = 16**-0.5
    attn.vdn = vdn
    attn.to_gate_compress = gate
    attn.sla_module = sla
    attn.vsa_sparsity = None
    attn.vsa_tile_size = None
    attn.vsa_ref_policy = None
    attn.vsa_ref_keep_rate = None
    attn.q_norm = _DummyNorm(16, dtype=q_norm_dtype or dtype)
    attn.k_norm = _DummyNorm(16, dtype=dtype)
    attn.qkv_proj = _DummyLinear(3 * 4 * 16, 64, bias=bias, dtype=dtype)
    attn.out_proj = _DummyLinear(64, 4 * 16, bias=bias, dtype=dtype)
    if use_strategy_attention:
        attn.attention = object.__new__(StrategyAttention)
    else:
        attn.attention = _DummyAttentionLayer(
            backend_name=backend_name,
            use_ring=use_ring,
            causal=causal,
            schedule_configured=schedule_configured,
            sp_enabled=sp_enabled,
            sp_name=sp_name,
            explicit_cross_contract=explicit_cross_contract,
        )
    attn._allow_laser_weight_fold = allow_laser_weight_fold
    attn._laser_input_scale_folded = False
    attn._laser_fold_checked = False
    attn._laser_folded_weight_ptrs = None
    return attn


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fold_laser_input_scale_256_exponent_shift_and_idempotency(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    attn = _make_stub_attn(dtype=dtype)
    q_w0 = attn.q_norm.weight.detach().clone()
    k_w0 = attn.k_norm.weight.detach().clone()
    qkv_w0 = attn.qkv_proj.weight.detach().clone()
    out_w0 = attn.out_proj.weight.detach().clone()

    assert attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True
    assert attn._laser_input_scale_folded is True
    # Idempotent repeat call must not double-scale weights.
    assert attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True

    inv = 1.0 / MINIMAX_H3_LASER_INPUT_SCALE
    v_start = (attn.num_heads + attn.num_kv_heads) * attn.head_dim
    assert torch.equal(attn.q_norm.weight, q_w0 * inv)
    assert torch.equal(attn.k_norm.weight, k_w0 * inv)
    assert torch.equal(attn.qkv_proj.weight[:v_start], qkv_w0[:v_start])
    assert torch.equal(attn.qkv_proj.weight[v_start:], qkv_w0[v_start:] * inv)
    assert torch.equal(attn.out_proj.weight, out_w0 * MINIMAX_H3_LASER_INPUT_SCALE)


@pytest.mark.parametrize(
    ("kwargs", "scale"),
    [
        # Non-256 scales (including other powers of two like 128) must be rejected.
        ({}, 128.0),
        ({}, 512.0),
        ({}, 100.0),
        ({}, 1.0),
        # FP16 weights must be rejected to avoid subnormal underflow on V weights.
        ({"dtype": torch.float16}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"dtype": torch.bfloat16, "q_norm_dtype": torch.float16}, MINIMAX_H3_LASER_INPUT_SCALE),
        # Non-FLASH_ATTN, ring, SP, schedule, StrategyAttention, causal, offload, bias/VDN/VSA/SLA must be rejected.
        ({"backend_name": "TORCH_SDPA"}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"backend_name": "RAINFUSION_ATTN"}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"use_ring": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"causal": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"schedule_configured": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"sp_enabled": True, "sp_name": "ulysses"}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"explicit_cross_contract": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"use_strategy_attention": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"allow_laser_weight_fold": False}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"bias": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"vdn": object()}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"gate": object()}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"sla": object()}, MINIMAX_H3_LASER_INPUT_SCALE),
    ],
)
def test_fold_laser_input_scale_declines_ineligible_configs(kwargs: dict, scale: float) -> None:
    torch.manual_seed(1)
    attn = _make_stub_attn(**kwargs)
    qkv_before = attn.qkv_proj.weight.detach().clone()
    out_before = attn.out_proj.weight.detach().clone()

    assert attn._fold_laser_input_scale(scale) is False
    assert attn._laser_input_scale_folded is False
    assert torch.equal(attn.qkv_proj.weight, qkv_before)
    assert torch.equal(attn.out_proj.weight, out_before)


def test_sdpa_forced_on_npu_does_not_fold_or_alter_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test (Dong1017): forcing TORCH_SDPA with both fold+laser env flags set
    must leave weights untouched and produce outputs identical to folding disabled on
    two tokens with distinct attention logits and distinct values.
    """
    torch.manual_seed(7)
    attn_off = _make_stub_attn(backend_name="TORCH_SDPA", dtype=torch.float32)
    attn_on = _make_stub_attn(backend_name="TORCH_SDPA", dtype=torch.float32)
    attn_on.load_state_dict(attn_off.state_dict())

    # Two distinct tokens that yield distinct Q/K dot-product logits and distinct V rows.
    x = torch.randn((2, 64), dtype=torch.float32) * 3.0
    x[1] = -x[0] + torch.randn((64,), dtype=torch.float32) * 2.0
    cu = torch.tensor([0, 2], dtype=torch.int32)

    class _NpuDeviceProxy:
        type = "npu"

    class _NpuTensorProxy:
        def __init__(self, tensor: torch.Tensor):
            self._t = tensor
            self.device = _NpuDeviceProxy()
            self.dtype = tensor.dtype

    # 1. Folding disabled
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_LASER_WEIGHT_FOLD", "0")
    attn_off._maybe_fold_laser_input_scale(_NpuTensorProxy(x))  # type: ignore[arg-type]
    out_off = attn_off.forward(x, rope_table=None, cu_seqlens=cu, max_seqlen=2)

    # 2. Both flags enabled on NPU, but backend is TORCH_SDPA -> must NOT fold!
    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_LASER_WEIGHT_FOLD", "1")
    attn_on._maybe_fold_laser_input_scale(_NpuTensorProxy(x))  # type: ignore[arg-type]
    assert attn_on._laser_input_scale_folded is False
    out_on = attn_on.forward(x, rope_table=None, cu_seqlens=cu, max_seqlen=2)

    assert torch.equal(attn_on.q_norm.weight, attn_off.q_norm.weight)
    assert torch.equal(attn_on.qkv_proj.weight, attn_off.qkv_proj.weight)
    assert torch.equal(attn_on.out_proj.weight, attn_off.out_proj.weight)
    assert torch.equal(out_on, out_off)


def test_dit_offloader_hooks_disable_weight_folding() -> None:
    block = nn.Module()
    block.attn = _make_stub_attn(backend_name="FLASH_ATTN", allow_laser_weight_fold=True)
    model = nn.Module()
    model.blocks = nn.ModuleList([block])

    offloader = object.__new__(MiniMaxH3DiTOffloader)
    offloader.model = model
    offloader._start_run = lambda m, a: None
    offloader._finish_run = lambda m, a, o: None
    offloader._start_layer = lambda idx: None
    offloader._finish_layer = lambda idx, o: None

    offloader.install_hooks()
    assert block.attn._allow_laser_weight_fold is False
    assert block.attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is False
    assert block.attn._laser_input_scale_folded is False


def test_disable_after_fold_raises() -> None:
    attn = _make_stub_attn(backend_name="FLASH_ATTN")
    assert attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True
    with pytest.raises(RuntimeError, match="already folded"):
        attn.disable_laser_weight_fold()


def test_prefix_kv_slice_skips_runtime_scaling_when_folded(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_attention_forward(q, k, v, **kwargs):
        captured["q"] = q
        captured["k"] = k
        captured["v"] = v
        captured["scale"] = kwargs["scale"]
        return q.clone()

    fake_mindiesd = types.ModuleType("mindiesd")
    fake_mindiesd.attention_forward = _fake_attention_forward
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)

    impl = object.__new__(FlashAttentionImpl)
    impl.softmax_scale = 0.125
    impl.causal = False

    q = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 2.0
    k = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 3.0
    v = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 4.0
    cu = torch.tensor([0, 6, 8], dtype=torch.int32)
    extra = {
        "cu_seqlens_q": cu,
        "cu_seqlens_k": cu,
        "max_seqlen_q": 6,
        "max_seqlen_k": 6,
        "laser_input_scale": 256.0,
        "laser_input_scale_folded": True,
    }

    out = impl._forward_prefix_kv_slice_npu(q, k, v, extra)
    assert out is not None
    assert torch.equal(captured["q"], q)
    assert torch.equal(captured["k"], k[:, :6])
    assert torch.equal(captured["v"], v[:, :6])
    assert torch.equal(out, q)
    assert captured["scale"] == pytest.approx(0.125 * 256.0 * 256.0)


def test_forward_fa_npu_fails_loud_when_folded_cannot_use_prefix_kv_slice(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mindiesd = types.ModuleType("mindiesd")
    fake_mindiesd.attention_forward = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("Should never silently fall back to uncompensated attention_forward")
    )
    fake_mindiesd.attention_forward_varlen = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("Should never silently fall back to uncompensated attention_forward_varlen")
    )
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)

    impl = object.__new__(FlashAttentionImpl)
    impl.softmax_scale = 0.125
    impl.causal = False
    impl.qkv_layout = "BNSD"

    q = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16)
    k = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16)
    v = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16)

    # Case 1: Packed contract rejected (3 documents -> cu_seqlens.shape[0] == 4 > 3)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    bad_cu = torch.tensor([0, 2, 5, 8], dtype=torch.int32)
    meta_rejected = AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": bad_cu,
            "cu_seqlens_k": bad_cu,
            "max_seqlen_q": 3,
            "max_seqlen_k": 3,
            "valid_kv_length": 8,
            "laser_input_scale": 256.0,
            "laser_input_scale_folded": True,
        }
    )
    with pytest.raises(RuntimeError, match="refusing silent fallback"):
        impl.forward_fa_npu(q, k, v, meta_rejected)

    # Case 2: MINDIE_SD_FA_TYPE changed away from ascend_laser_attention after folding
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "fused_attn_score")
    good_cu = torch.tensor([0, 6, 8], dtype=torch.int32)
    meta_wrong_fa = AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": good_cu,
            "cu_seqlens_k": good_cu,
            "max_seqlen_q": 6,
            "max_seqlen_k": 6,
            "valid_kv_length": 6,
            "laser_input_scale": 256.0,
            "laser_input_scale_folded": True,
        }
    )
    with pytest.raises(RuntimeError, match="MINDIE_SD_FA_TYPE=ascend_laser_attention"):
        impl.forward_fa_npu(q, k, v, meta_wrong_fa)

    # Case 3: Causal NPU path must fail loud when folded
    impl.causal = True
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    with pytest.raises(RuntimeError, match="causal NPU attention"):
        impl.forward_fa_npu(q, k, v, meta_wrong_fa)


def test_folded_layer_fails_loud_if_weights_reloaded_or_contract_violated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    attn = _make_stub_attn(backend_name="FLASH_ATTN", dtype=torch.bfloat16)
    assert attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True

    q = torch.ones((4, 4, 16), dtype=torch.bfloat16)
    k = torch.ones((4, 4, 16), dtype=torch.bfloat16)
    v = torch.ones((4, 4, 16), dtype=torch.bfloat16)
    cu = torch.tensor([0, 4], dtype=torch.int32)

    # Multi-request violation
    with pytest.raises(RuntimeError, match="violates the fixed FLASH_ATTN"):
        attn._run_packed_attention(q, k, v, cu_seqlens=cu, max_seqlen=4, packed_total=4, num_requests=2)

    # Weight tensor reloaded/replaced after folding (e.g., external weight swap)
    attn.qkv_proj.weight = nn.Parameter(attn.qkv_proj.weight.detach().clone())
    with pytest.raises(RuntimeError, match="replaced/reloaded"):
        attn._run_packed_attention(q, k, v, cu_seqlens=cu, max_seqlen=4, packed_total=4, num_requests=1)


def test_fold_accepts_unquantized_linear_method_subclass_and_rejects_quantized() -> None:
    class _AscendUnquantizedSubclass(UnquantizedLinearMethod):
        pass

    class _CustomQuantMethod:
        pass

    attn_ok = _make_stub_attn(backend_name="FLASH_ATTN", dtype=torch.bfloat16)
    attn_ok.qkv_proj.quant_method = _AscendUnquantizedSubclass()
    attn_ok.out_proj.quant_method = _AscendUnquantizedSubclass()
    assert attn_ok._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True
    assert attn_ok._laser_input_scale_folded is True

    attn_quant = _make_stub_attn(backend_name="FLASH_ATTN", dtype=torch.bfloat16)
    attn_quant.qkv_proj.quant_method = _CustomQuantMethod()
    assert attn_quant._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is False
    assert attn_quant._laser_input_scale_folded is False


@pytest.mark.parametrize("proj", ["qkv_proj", "out_proj"])
def test_fold_rejects_mxfp4_fake_linear_method(proj: str) -> None:
    from vllm_omni.quantization.mxfp4_fake_config import MXFP4FakeLinearMethod

    attn = _make_stub_attn(backend_name="FLASH_ATTN", dtype=torch.bfloat16)
    setattr(getattr(attn, proj), "quant_method", MXFP4FakeLinearMethod())
    before = {name: tensor.clone() for name, tensor in attn.state_dict().items()}
    assert attn._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is False
    assert attn._laser_input_scale_folded is False
    for name, tensor in attn.state_dict().items():
        assert torch.equal(tensor, before[name])
