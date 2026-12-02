# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the MiniMax-H3 Video VAE AscendC QKV fusion gate."""

import ast
import importlib
from pathlib import Path
from types import MethodType
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.models.minimax_h3 import vae_npu_qkv as qkv_module
from vllm_omni.diffusion.models.minimax_h3.ops.vae import _optimized_attention
from vllm_omni.diffusion.models.minimax_h3.ops.vae import qkv_norm_rope_npu as op_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_CONFIG_KEY = "video_vae_qkv_fusion"
_FIA_KEY = "video_vae_fused_infer_attention"


def _vit_norm_input(norm, x):
    """Remote decoder helper probed by the installer; FP32 norm is supported."""

    return x.float()


class _FakeAttention(nn.Module):
    def __init__(self, *, heads=32, dim_head=64, weighted_norm=False, spatial_parallel=False):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.spatial_parallel = spatial_parallel
        self.norm_q = nn.RMSNorm(dim_head, eps=1e-5, elementwise_affine=weighted_norm)
        self.norm_k = nn.RMSNorm(dim_head, eps=1e-5, elementwise_affine=weighted_norm)
        self.to_qkv = nn.Linear(64, heads * 3 * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, 64, bias=False)
        self.attention_calls = []
        self.forward_calls = []

    def perform_attention(self, query, key, value, pack_info):
        self.attention_calls.append((query, key, value, pack_info))
        return query

    def forward(self, hidden_states, rotary_pos_emb=None, pack_info=None):
        self.forward_calls.append((hidden_states, rotary_pos_emb, pack_info))
        return hidden_states


class _FakeBlock(nn.Module):
    def __init__(self, attention=None):
        super().__init__()
        self.attn = _FakeAttention() if attention is None else attention


class _BareBlock:
    pass


class _FakeDecoder(nn.Module):
    def __init__(self, num_blocks=2):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([_FakeBlock() for _ in range(num_blocks)])


@pytest.fixture
def npu_device():
    return Mock(spec=torch.device, type="npu")


def _install(decoder, device, *, enabled=True, logger=None):
    qkv_module.install_vae_npu_qkv(decoder, device, logger or Mock(), enabled=enabled)


def test_config_default_off():
    assert qkv_module.resolve_video_vae_qkv_fusion(None) is False
    assert qkv_module.resolve_video_vae_qkv_fusion({}) is False
    assert qkv_module.resolve_video_vae_qkv_fusion({_CONFIG_KEY: False}) is False


def test_config_requires_fused_infer_attention():
    assert qkv_module.resolve_video_vae_qkv_fusion({_CONFIG_KEY: True, _FIA_KEY: True}) is True
    with pytest.raises(ValueError, match=_FIA_KEY):
        qkv_module.resolve_video_vae_qkv_fusion({_CONFIG_KEY: True})


@pytest.mark.parametrize("value", ["true", "false", 0, 1, None])
def test_config_rejects_non_boolean(value):
    with pytest.raises(ValueError, match=_CONFIG_KEY):
        qkv_module.resolve_video_vae_qkv_fusion({_CONFIG_KEY: value, _FIA_KEY: True})


def test_structural_gate_accepts_decoder_attention():
    assert qkv_module._unsupported_reason([_FakeBlock(_FakeAttention())]) is None


@pytest.mark.parametrize(
    "attention,reason",
    [
        (_FakeAttention(heads=16), "not 32 heads of 64"),
        (_FakeAttention(spatial_parallel=True), "spatial parallelism"),
        (_FakeAttention(weighted_norm=True), "Q/K normalization"),
    ],
    ids=["heads", "spatial", "weighted-norm"],
)
def test_structural_gate_rejects_mismatch(attention, reason):
    assert reason in qkv_module._unsupported_reason([_FakeBlock(attention)])


def test_structural_gate_rejects_missing_attention_and_patched_forward():
    assert "no attention module" in qkv_module._unsupported_reason([_BareBlock()])

    attention = _FakeAttention()
    attention.forward = MethodType(_optimized_attention, attention)
    assert "already patched" in qkv_module._unsupported_reason([_FakeBlock(attention)])


def test_install_is_silent_outside_npu(monkeypatch):
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: False)
    decoder = _FakeDecoder()
    _install(decoder, torch.device("cuda"))
    assert not getattr(decoder, "_h3_npu_qkv_installed", False)
    assert all(block.attn.forward.__func__ is _FakeAttention.forward for block in decoder.transformer_blocks)


def test_install_binds_operator_and_forward(npu_device, monkeypatch):
    decoder = _FakeDecoder()
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: True)
    _install(decoder, npu_device)
    _install(decoder, npu_device)
    assert decoder._h3_npu_qkv_installed is True
    for block in decoder.transformer_blocks:
        assert block.attn._omni_qkv_norm_rope is qkv_module.try_fused_qkv_norm_rope_npu
        assert block.attn.forward.__func__ is _optimized_attention


def test_install_leaves_unsupported_decoder_unchanged(npu_device, monkeypatch):
    decoder = _FakeDecoder(num_blocks=1)
    decoder.transformer_blocks[0].attn = _FakeAttention(heads=16)
    logger = Mock()
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: True)
    _install(decoder, npu_device, logger=logger)
    assert not getattr(decoder, "_h3_npu_qkv_installed", False)
    assert logger.info.called


def test_optimized_attention_uses_deep_fusion_result():
    attention = _FakeAttention()
    batch, sequence = 1, 4
    hidden = torch.randn(batch, sequence, 64)
    rotary = (torch.randn(1, sequence, 1, 48), torch.randn(1, sequence, 1, 48))
    query = torch.randn(batch, 32, sequence, 64)
    key = torch.randn(batch, 32, sequence, 64)
    value = torch.randn(batch, 32, sequence, 64)
    calls = []

    def fused(qkv, rope, eps):
        calls.append((qkv, rope, eps))
        return query, key, value

    attention._omni_qkv_norm_rope = fused
    out = _optimized_attention(attention, hidden, rotary, None)
    assert out.shape == (batch, sequence, 64)
    assert calls[0][0].shape == (batch, sequence, 32, 192)
    assert calls[0][2] == pytest.approx(1e-5)
    assert attention.attention_calls[-1][0] is query
    assert attention.attention_calls[-1][1] is key
    assert attention.attention_calls[-1][2] is value
    assert not attention.forward_calls


def test_optimized_attention_qk_only_keeps_projected_value():
    attention = _FakeAttention()
    batch, sequence = 1, 3
    hidden = torch.randn(batch, sequence, 64)
    rotary = (torch.randn(1, sequence, 1, 48), torch.randn(1, sequence, 1, 48))
    query = torch.randn(batch, 32, sequence, 64)
    key = torch.randn(batch, 32, sequence, 64)
    seen = []

    def fused(qkv, rope, eps):
        seen.append(qkv)
        return query, key

    attention._omni_qkv_norm_rope = fused
    _optimized_attention(attention, hidden, rotary, None)
    value = attention.attention_calls[-1][2]
    assert value.shape == (batch, sequence, 32, 64)
    assert torch.equal(value, seen[0][..., 128:])


def test_optimized_attention_falls_back_to_native():
    attention = _FakeAttention()
    attention._omni_qkv_norm_rope = lambda qkv, rope, eps: None
    hidden = torch.randn(1, 2, 64)
    rotary = (torch.randn(1, 2, 1, 48), torch.randn(1, 2, 1, 48))
    assert _optimized_attention(attention, hidden, rotary, None) is hidden
    assert attention.forward_calls

    attention.forward_calls.clear()
    assert _optimized_attention(attention, hidden, None, None) is hidden
    assert attention.forward_calls


def test_fused_entry_prefers_deep_then_qk_only(monkeypatch):
    calls = []
    monkeypatch.setattr(op_module, "try_qkv_norm_rope_npu", lambda *args: calls.append("deep") or None)
    monkeypatch.setattr(op_module, "try_qk_norm_rope_npu", lambda *args: calls.append("qk") or ("q", "k"))
    assert op_module.try_fused_qkv_norm_rope_npu(None, None, 1e-5) == ("q", "k")
    assert calls == ["deep", "qk"]


def test_operator_wrapper_returns_bnsd_backed_views(monkeypatch):
    output = torch.arange(3 * 2 * 32 * 5 * 64, dtype=torch.float16).reshape(3, 2, 32, 5, 64)
    operator = Mock(side_effect=[output, output[:2]])
    monkeypatch.setattr(op_module, "_operator", operator)
    monkeypatch.setattr(op_module, "_load_attempted", True)
    monkeypatch.setattr(op_module, "_supported_inputs", lambda *args: True)
    with torch.no_grad():
        result = op_module.try_qkv_norm_rope_npu(torch.empty(0), (torch.empty(0), torch.empty(0)), 1e-5)
        qk = op_module.try_qk_norm_rope_npu(torch.empty(0), (torch.empty(0), torch.empty(0)), 1e-5)
    assert len(result) == 3 and len(qk) == 2
    for branch, logical in enumerate(result):
        assert logical.shape == (2, 5, 32, 64)
        assert torch.equal(logical, output[branch].transpose(1, 2))
    assert operator.call_args_list[0].args[-1] is True
    assert operator.call_args_list[1].args[-1] is False


def test_operator_dispatch_requires_npu_and_operator(monkeypatch):
    npu_device = Mock(spec=torch.device, type="npu")
    monkeypatch.setattr(op_module, "_operator", None)
    monkeypatch.setattr(op_module, "_load_attempted", True)
    assert op_module.supports_h3_vae_npu_qkv(npu_device) is False
    assert op_module.supports_h3_vae_npu_qkv(torch.device("cuda:0")) is False
    monkeypatch.setattr(op_module, "_operator", object())
    assert op_module.supports_h3_vae_npu_qkv(npu_device) is True
    assert op_module.supports_h3_vae_npu_qkv(torch.device("cuda:0")) is False


@pytest.mark.parametrize("module_name", ["pipeline_minimax_h3", "pipeline_minimax_h3_decoder"])
def test_pipeline_passes_qkv_config_to_video_vae(module_name):
    module = importlib.import_module(f"vllm_omni.diffusion.models.minimax_h3.{module_name}")
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            ast.unparse(node.func) == "MiniMaxH3VideoVAE"
            or (ast.unparse(node.func) == "partial" and node.args and ast.unparse(node.args[0]) == "MiniMaxH3VideoVAE")
        )
    ]
    assert len(calls) == 1
    keywords = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
    assert keywords["use_qkv_fusion"] == "resolve_video_vae_qkv_fusion(od_config.additional_config)"


def test_qkv_install_precedes_a5_fused_ops_install():
    module = importlib.import_module("vllm_omni.diffusion.models.minimax_h3.vae")
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    calls = {
        ast.unparse(node.func).rsplit(".", 1)[-1]: node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert calls["install_vae_npu_qkv"] < calls["install_h3_vae_optimizations"]


def test_a5_fused_ops_keeps_installed_qkv_forward(npu_device, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    decoder = _FakeDecoder()
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: True)
    _install(decoder, npu_device)
    monkeypatch.setattr(vae_ops, "is_a5", lambda device: True)
    monkeypatch.setattr(
        vae_ops,
        "get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(additional_config={"video_vae_fused_ops": True}),
    )
    assert vae_ops.install_h3_vae_optimizations(decoder, device=npu_device) is True
    for block in decoder.transformer_blocks:
        assert block.attn.forward.__func__ is _optimized_attention
        assert block.attn._omni_qkv_norm_rope is qkv_module.try_fused_qkv_norm_rope_npu
