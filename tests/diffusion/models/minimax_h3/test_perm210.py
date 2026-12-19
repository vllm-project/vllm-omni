# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import ctypes
import hashlib
from importlib import resources
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm_omni.diffusion.models.minimax_h3.attention import perm210

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _impl():
    impl = perm210.MiniMaxH3TileFirstFlashImpl.__new__(perm210.MiniMaxH3TileFirstFlashImpl)
    impl._kernel_variant, impl.softmax_scale = "aiter", 128**-0.5
    impl.causal = impl.is_cross_attn = impl.fa_deterministic = False
    return impl


@pytest.mark.cpu
def test_code_object_and_kernarg_abi():
    assert perm210._with_tile_first_grid(b"another AITER revision") is None
    args = perm210._layout_args()
    assert ctypes.sizeof(args) == 656
    assert args.heads.u32 == 7 and args.tile_stride.u32 == 256 * 7 * 128 * 2
    assert args.seq_stride.u32 == args.o_seq_stride.u32 == 7 * 128 * 2


@pytest.mark.cpu
@pytest.mark.parametrize(
    "mode",
    [
        "eligible",
        "different_bounds",
        "different_lengths",
        "cross",
        "causal",
        "scale",
        "deterministic",
        "other_backend",
        "unavailable",
    ],
)
def test_packed_dispatch_and_fallback(monkeypatch, mode):
    impl = _impl()
    q = torch.empty(0)
    bounds = torch.tensor([0, 37750, 37760], dtype=torch.int32)
    lengths = dict(cu_seqlens_q=bounds, cu_seqlens_k=bounds, max_seqlen_q=37750, max_seqlen_k=37750)
    if mode == "different_bounds":
        lengths["cu_seqlens_k"] = bounds.clone()
    if mode == "different_lengths":
        lengths["max_seqlen_k"] -= 1
    if mode == "cross":
        impl.is_cross_attn = True
    if mode == "causal":
        impl.causal = True
    if mode == "scale":
        impl.softmax_scale = 1.0
    if mode == "deterministic":
        impl.fa_deterministic = True
    if mode == "other_backend":
        impl._kernel_variant = None
    calls = []

    def candidate(x, k, v, cu, cut):
        assert x is k is v is q and cu is bounds and cut == 37750
        calls.append("kernel")
        return None if mode == "unavailable" else q

    def fallback(self, x, k, v, **kwargs):
        assert (
            x is k is v is q
            and kwargs["cu_seqlens_q"] is lengths["cu_seqlens_q"]
            and kwargs["cu_seqlens_k"] is lengths["cu_seqlens_k"]
        )
        assert kwargs["max_seqlen_q"] == lengths["max_seqlen_q"] and kwargs["max_seqlen_k"] == lengths["max_seqlen_k"]
        calls.append("stock")
        return q

    monkeypatch.setattr(perm210, "try_grouped_attention", candidate)
    monkeypatch.setattr(FlashAttentionImpl, "_forward_varlen_packed", fallback)
    assert impl._forward_varlen_packed(q, q, q, **lengths) is q
    if mode == "eligible":
        assert calls == ["kernel"]
    elif mode == "unavailable":
        assert calls == ["kernel", "stock"]
    else:
        assert calls == ["stock"]


_OPT_IN = {"minimax_h3_rocm_perm210": True}


def _build_attention(monkeypatch, *, degree=8, ring=1, skip=False, rocm=True, extra=None, strategy=None):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

    config = object.__new__(OmniDiffusionConfig)
    config.parallel_config = DiffusionParallelConfig(ulysses_degree=degree, ring_degree=ring)
    config.additional_config = {} if extra is None else extra
    config.diffusion_attention_config = SimpleNamespace(strategy=strategy)
    monkeypatch.setattr(blocks, "get_current_diffusion_config_or_none", lambda: config)
    monkeypatch.setattr(blocks.current_omni_platform, "is_rocm", lambda: rocm)
    qkv = torch.nn.Identity()
    qkv.num_heads = qkv.num_kv_heads = 56
    monkeypatch.setattr(blocks, "QKVParallelLinear", lambda **kwargs: qkv)
    monkeypatch.setattr(blocks, "RowParallelLinear", lambda *args, **kwargs: torch.nn.Identity())
    overrides = {}

    def attention(**kwargs):
        overrides.update(kwargs["impl_overrides"])
        layer = torch.nn.Identity()
        layer.attn_backend = FlashAttentionBackend
        layer.add_schedule_candidate_check = lambda check: None
        return layer

    monkeypatch.setattr(blocks, "build_attention", attention)
    blocks.MiniMaxH3Attention(
        blocks.MiniMaxH3DiTArchConfig(attention_head_dim=128), None, prefix="blocks.0.attn", skip_sequence_parallel=skip
    )
    return overrides


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("degree", "ring", "skip", "rocm", "extra", "enabled"),
    [
        (8, 1, False, True, _OPT_IN, True),
        (8, 1, False, True, {}, False),
        (8, 1, False, True, {"minimax_h3_rocm_perm210": False}, False),
        (4, 1, False, True, _OPT_IN, False),
        (8, 2, False, True, _OPT_IN, False),
        (8, 1, True, True, _OPT_IN, False),
        (8, 1, False, False, _OPT_IN, False),
    ],
)
def test_model_registers_only_the_qualified_ulysses_override(monkeypatch, degree, ring, skip, rocm, extra, enabled):
    overrides = _build_attention(monkeypatch, degree=degree, ring=ring, skip=skip, rocm=rocm, extra=extra)
    assert (overrides.get("FLASH_ATTN") is perm210.MiniMaxH3TileFirstFlashImpl) is enabled
    assert "FASTVIDEO_VSA" in overrides


@pytest.mark.cpu
def test_attention_strategy_keeps_stock_flash_attention(monkeypatch):
    overrides = _build_attention(monkeypatch, extra=_OPT_IN, strategy=object())
    assert "FLASH_ATTN" not in overrides
    assert "FASTVIDEO_VSA" in overrides


@pytest.mark.cpu
def test_model_rejects_non_boolean_perm210_switch(monkeypatch):
    with pytest.raises(ValueError, match="minimax_h3_rocm_perm210 must be a boolean"):
        _build_attention(monkeypatch, extra={"minimax_h3_rocm_perm210": "true"})


@hardware_test(res={"rocm": "MI350"}, num_cards=1)
@torch.inference_mode()
def test_perm210_matches_stock_packed_attention(monkeypatch):
    if not torch.version.hip or not torch.accelerator.is_available():
        pytest.skip("Requires an AMD GPU")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    device_module = torch.get_device_module(device)
    if device_module.get_device_properties(device).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("Requires gfx950")
    pytest.importorskip("aiter_meta")
    co = resources.files("aiter_meta").joinpath("hsa/gfx950/fmha_v3_fwd/fwd_hd128_bf16_group.co")
    if not co.is_file() or hashlib.sha256(co.read_bytes()).hexdigest() != perm210._STOCK_SHA:
        pytest.skip("Requires the qualified AITER gfx950 code object")
    generator = torch.Generator(device=device).manual_seed(1124)
    q, k, v = [torch.randn(perm210.SHAPE, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    stock = FlashAttentionImpl(7, 128, 128**-0.5, num_kv_heads=7, qkv_layout="BSND")
    if stock._kernel_variant != "aiter":
        pytest.skip("Requires the ROCm AITER attention backend")
    fast = perm210.MiniMaxH3TileFirstFlashImpl(7, 128, 128**-0.5, num_kv_heads=7, qkv_layout="BSND")

    def forbid_fallback(*args, **kwargs):
        pytest.fail("the supported layout unexpectedly fell back")

    for cut in perm210.CUTS:
        for first in (cut, 37760 - cut):
            bounds = torch.tensor([0, first, 37760], dtype=torch.int32, device=device)
            mask = (torch.arange(37760, device=device) < cut).unsqueeze(0)
            lengths = dict(cu_seqlens_q=bounds, cu_seqlens_k=bounds, max_seqlen_q=cut, max_seqlen_k=cut)
            meta = AttentionMetadata(attn_mask=mask, extra=dict(valid_kv_length=cut, **lengths))
            expected = stock.forward_hip(q, k, v, meta)
            with monkeypatch.context() as patch:
                patch.setattr(FlashAttentionImpl, "_forward_varlen_packed", forbid_fallback)
                actual = fast.forward_hip(q, k, v, meta)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    graph = device_module.CUDAGraph()
    with device_module.graph(graph):
        captured = perm210.try_grouped_attention(q, k, v, bounds, cut)
    assert captured is not None
    bounds.copy_(torch.tensor([0, cut, 37760], dtype=torch.int32, device=device))
    q.neg_()
    graph.replay()
    expected = stock.forward_hip(q, k, v, meta)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))
