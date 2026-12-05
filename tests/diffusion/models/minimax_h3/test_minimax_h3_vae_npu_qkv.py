# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the MiniMax-H3 Video VAE AscendC QKV fusion gate."""

import ast
import importlib
from pathlib import Path
from types import MethodType
from typing import cast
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
    setattr(attention, "forward", MethodType(_optimized_attention, attention))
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


def test_fused_entry_propagates_operator_failure(monkeypatch):
    operator = Mock(side_effect=RuntimeError("operator failure"))
    monkeypatch.setattr(op_module, "_operator", operator)
    monkeypatch.setattr(op_module, "_load_attempted", True)
    with torch.no_grad(), pytest.raises(RuntimeError, match="operator failure"):
        op_module.try_fused_qkv_norm_rope_npu(_make_qkv(), (_make_rope(), _make_rope()), 1e-5)
    operator.assert_called_once()
    assert operator.call_args.args[-1] is True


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
    tree = ast.parse(Path(cast(str, module.__file__)).read_text(encoding="utf-8"))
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
    tree = ast.parse(Path(cast(str, module.__file__)).read_text(encoding="utf-8"))
    calls = {
        ast.unparse(node.func).rsplit(".", 1)[-1]: node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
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


class _NpuTensor(torch.Tensor):
    @property
    def device(self):
        return torch.device("npu:0")


def _make_qkv(*, batch=1, seq=4, heads=32, width=192, dtype=torch.float16, noncontiguous=False):
    shape = (batch, seq, heads, width)
    if noncontiguous:
        strides = tuple(stride * 2 for stride in (seq * heads * width, heads * width, width, 1))
        return torch.empty_strided(shape, strides, dtype=dtype).as_subclass(_NpuTensor)
    return torch.empty(shape, dtype=dtype).as_subclass(_NpuTensor)


def _make_rope(*, batch=1, seq=4, head_axis=1, rotary_dim=48, dtype=torch.float16, noncontiguous=False):
    shape = (batch, seq, head_axis, rotary_dim)
    if noncontiguous:
        strides = tuple(stride * 2 for stride in (seq * head_axis * rotary_dim, head_axis * rotary_dim, rotary_dim, 1))
        return torch.empty_strided(shape, strides, dtype=dtype).as_subclass(_NpuTensor)
    return torch.empty(shape, dtype=dtype).as_subclass(_NpuTensor)


def _contract_inputs():
    return _make_qkv(), (_make_rope(), _make_rope()), 1e-5


_REJECTIONS = [
    ("rotary-list", lambda: (_make_qkv(), [_make_rope(), _make_rope()], 1e-5)),
    ("rotary-arity", lambda: (_make_qkv(), (_make_rope(),), 1e-5)),
    ("qkv-type", lambda: (object(), (_make_rope(), _make_rope()), 1e-5)),
    ("cos-type", lambda: (_make_qkv(), (object(), _make_rope()), 1e-5)),
    ("sin-type", lambda: (_make_qkv(), (_make_rope(), object()), 1e-5)),
    ("qkv-device", lambda: (torch.empty(1, 4, 32, 192, dtype=torch.float16), (_make_rope(), _make_rope()), 1e-5)),
    ("cos-device", lambda: (_make_qkv(), (torch.empty(1, 4, 1, 48, dtype=torch.float16), _make_rope()), 1e-5)),
    ("qkv-dtype", lambda: (_make_qkv(dtype=torch.bfloat16), (_make_rope(), _make_rope()), 1e-5)),
    ("cos-dtype", lambda: (_make_qkv(), (_make_rope(dtype=torch.bfloat16), _make_rope()), 1e-5)),
    ("qkv-ndim", lambda: (_make_qkv()[0], (_make_rope(), _make_rope()), 1e-5)),
    ("qkv-heads", lambda: (_make_qkv(heads=16), (_make_rope(), _make_rope()), 1e-5)),
    ("qkv-width", lambda: (_make_qkv(width=128), (_make_rope(), _make_rope()), 1e-5)),
    ("qkv-empty", lambda: (_make_qkv(seq=0), (_make_rope(seq=0), _make_rope(seq=0)), 1e-5)),
    ("qkv-noncontiguous", lambda: (_make_qkv(noncontiguous=True), (_make_rope(), _make_rope()), 1e-5)),
    ("cos-shape", lambda: (_make_qkv(), (_make_rope(seq=3), _make_rope()), 1e-5)),
    ("cos-ndim", lambda: (_make_qkv(), (_make_rope()[0], _make_rope()[0]), 1e-5)),
    ("cos-batch", lambda: (_make_qkv(), (_make_rope(batch=2), _make_rope(batch=2)), 1e-5)),
    ("cos-seq", lambda: (_make_qkv(), (_make_rope(seq=3), _make_rope(seq=3)), 1e-5)),
    ("cos-head-axis", lambda: (_make_qkv(), (_make_rope(head_axis=2), _make_rope(head_axis=2)), 1e-5)),
    ("cos-rotary-dim", lambda: (_make_qkv(), (_make_rope(rotary_dim=32), _make_rope(rotary_dim=32)), 1e-5)),
    ("cos-noncontiguous", lambda: (_make_qkv(), (_make_rope(noncontiguous=True), _make_rope()), 1e-5)),
    ("eps-bool", lambda: (_make_qkv(), (_make_rope(), _make_rope()), True)),
    ("eps-zero", lambda: (_make_qkv(), (_make_rope(), _make_rope()), 0.0)),
    ("eps-negative", lambda: (_make_qkv(), (_make_rope(), _make_rope()), -1e-5)),
    ("eps-inf", lambda: (_make_qkv(), (_make_rope(), _make_rope()), float("inf"))),
    ("eps-nan", lambda: (_make_qkv(), (_make_rope(), _make_rope()), float("nan"))),
    ("eps-string", lambda: (_make_qkv(), (_make_rope(), _make_rope()), "1e-5")),
]


def test_supported_inputs_accepts_operator_contract():
    qkv, rotary, eps = _contract_inputs()
    with torch.no_grad():
        assert op_module._supported_inputs(qkv, rotary, eps) is True


@pytest.mark.parametrize("make_args", [case[1] for case in _REJECTIONS], ids=[case[0] for case in _REJECTIONS])
def test_supported_inputs_rejects_outside_contract(make_args):
    qkv, rotary, eps = make_args()
    with torch.no_grad():
        assert op_module._supported_inputs(qkv, rotary, eps) is False


def test_supported_inputs_rejects_gradient_tracking():
    qkv, rotary, eps = _contract_inputs()
    assert torch.is_grad_enabled()
    assert op_module._supported_inputs(qkv, rotary, eps) is False


def test_supported_inputs_rejects_compiling(monkeypatch):
    qkv, rotary, eps = _contract_inputs()
    monkeypatch.setattr(op_module.torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        assert op_module._supported_inputs(qkv, rotary, eps) is False


def test_unavailable_reason_reports_import_error(monkeypatch):
    monkeypatch.setattr(op_module, "_operator", None)
    monkeypatch.setattr(op_module, "_load_attempted", True)
    monkeypatch.setattr(op_module, "_load_error", "ImportError: boom")
    reason = op_module.h3_vae_npu_qkv_unavailable_reason(Mock(spec=torch.device, type="npu"))
    assert "ImportError: boom" in reason


def test_install_logs_unavailable_operator(npu_device, monkeypatch):
    decoder = _FakeDecoder()
    logger = Mock()
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: False)
    monkeypatch.setattr(
        qkv_module,
        "h3_vae_npu_qkv_unavailable_reason",
        lambda device: "MindIE-SD operator is not installed",
    )
    _install(decoder, npu_device, logger=logger)
    assert logger.info.call_args.args[1] == "MindIE-SD operator is not installed"


def test_install_logs_decoder_without_blocks(npu_device, monkeypatch):
    decoder = _FakeDecoder(num_blocks=0)
    logger = Mock()
    monkeypatch.setattr(qkv_module, "supports_h3_vae_npu_qkv", lambda device: True)
    _install(decoder, npu_device, logger=logger)
    assert "no transformer blocks" in logger.info.call_args.args[0]


def test_qkv_install_disabled_for_lightvae():
    module = importlib.import_module("vllm_omni.diffusion.models.minimax_h3.vae")
    tree = ast.parse(Path(cast(str, module.__file__)).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("install_vae_npu_qkv")
    ]
    assert len(calls) == 1
    enabled = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}["enabled"]
    assert "lightvae_decoder_path is None" in enabled
