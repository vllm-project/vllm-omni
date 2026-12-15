# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 VDN delegated to MindIE-SD's ``VDNAttention`` layer."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as transformer
from vllm_omni.diffusion.models.minimax_h3 import vdnh3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HEADS, DIM, HIDDEN, ROWS = 2, 4, 8, 20
ADAPTER = "vllm_omni.diffusion.models.minimax_h3.vdn_mindiesd"
BRANCH = "vdn.linear_attention."


class Linear(nn.Module):
    """One rank of a vLLM linear: built with a prefix and returning ``(output, bias)``."""

    built: dict = {}

    def __init__(self, in_features, out_features, *, bias=False, prefix="", **options):
        super().__init__()
        self.prefix = prefix
        self.options = options
        self.weight = nn.Parameter(torch.zeros(out_features, in_features, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16)) if bias else None
        Linear.built[prefix] = self

    def forward(self, x):
        return F.linear(x, self.weight, self.bias), None


class SDKLayer(nn.Module):
    """Stand-in for ``mindiesd.layers.flash_attn.VDNAttention``."""

    def __init__(
        self,
        config,
        window_backend,
        linear_backend,
        parallel,
        layer_factory,
        q_norm,
        k_norm,
        out_proj,
    ):
        super().__init__()
        heads, dim, hidden = (config[key] for key in ("num_heads", "head_dim", "hidden_size"))
        self.options = dict(
            config=config,
            window_backend=window_backend,
            linear_backend=linear_backend,
            parallel=parallel,
        )
        self.calls = []
        self.q_norm, self.k_norm, self.out_proj = q_norm, k_norm, out_proj
        self.softmax_gate = nn.Module()
        self.softmax_gate.up = layer_factory("column", hidden, heads, bias=True, name="vdn.softmax_gate.up")
        self.vdn = nn.Module()
        self.vdn.linear_attention = linear = nn.Module()
        linear.alpha = alpha = nn.Module()
        alpha.down = layer_factory("replicated", hidden, dim, bias=False, name=BRANCH + "alpha.down")
        alpha.up = layer_factory("column", dim, heads * dim, bias=False, name=BRANCH + "alpha.up")
        alpha.A_log = nn.Parameter(torch.zeros(heads, dtype=torch.bfloat16))
        layer_factory.shard(alpha.A_log, 0)
        linear.norm = nn.Module()
        linear.norm.weight = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))
        self.vdn.to_out_linear = layer_factory("row", heads * dim, hidden, bias=False, name="vdn.to_out_linear")

    def forward(self, hidden_states, q, k, v, *, rope, layout):
        self.calls.append((hidden_states, q, k, v, rope, layout))
        self.sentinel = torch.ones(len(hidden_states), self.options["config"]["hidden_size"], dtype=torch.bfloat16)
        return self.sentinel


def backend(name):
    return SimpleNamespace(
        get_name=lambda: name,
        supports_packed_mask_free=lambda: True,
        supports_prefix_kv_slicing=lambda: True,
        supports_attention_mask=lambda spec: True,
    )


VDN, FLASH, VSA = (backend(name) for name in ("VDNH3_ATTN", "FLASH_ATTN", "FASTVIDEO_VSA"))


@pytest.fixture
def sdk(monkeypatch):
    """A fake MindIE-SD, TP1 without sequence parallelism and plain torch vLLM layers."""
    flash_attn = ModuleType("mindiesd.layers.flash_attn")
    monkeypatch.setattr(flash_attn, "VDNAttention", SDKLayer, raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd", ModuleType("mindiesd"))
    monkeypatch.setitem(sys.modules, "mindiesd.layers", ModuleType("mindiesd.layers"))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", flash_attn)
    monkeypatch.setitem(sys.modules, ADAPTER, sys.modules.get(ADAPTER))
    sys.modules.pop(ADAPTER, None)
    parent = sys.modules[transformer.__package__]
    monkeypatch.setattr(parent, "vdn_mindiesd", getattr(parent, "vdn_mindiesd", None), raising=False)
    if "vdn_mindiesd" not in vars(parent) or vars(parent)["vdn_mindiesd"] is None:
        del parent.vdn_mindiesd
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(vdnh3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vdnh3, "_column", Linear)
    monkeypatch.setattr(vdnh3, "_replicated", lambda i, o, *, prefix: Linear(i, o, prefix=prefix))
    monkeypatch.setattr(vdnh3, "RowParallelLinear", Linear)
    Linear.built.clear()
    module = importlib.import_module(ADAPTER)
    for name in ("_column", "_replicated", "RowParallelLinear"):
        monkeypatch.setattr(module, name, getattr(vdnh3, name))
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_tp_group", lambda: pytest.fail("TP1 passes no TP group"))
    return module


def resolve(linear, checkpoint=True):
    od_config = SimpleNamespace(additional_config={"minimax_h3_vdn_mindiesd": linear} if linear is not None else {})
    arch = SimpleNamespace(
        hidden_size=HIDDEN, num_attention_heads=HEADS, attention_head_dim=DIM, qk_norm_eps=1e-5, rope_inv_freq_len=1
    )
    return vdnh3.resolve_vdn_mindiesd(
        od_config,
        SimpleNamespace(config=vdnh3.VDNConfig(0, 1, "none", True, False, "alpha", ())) if checkpoint else None,
        SimpleNamespace(arch=arch),
    )


def old_layer():
    """The ``MiniMaxH3Attention`` state the SDK layer reads, without building the in-tree hybrid."""
    old = SimpleNamespace(
        num_heads=HEADS,
        head_dim=DIM,
        _prefix="blocks.0.attn",
        _gate_quant_config=None,
        to_gate_compress=None,
        _vsa_candidate_needs_gate=None,
        qkv_proj=Linear(HIDDEN, 3 * HEADS * DIM, prefix="blocks.0.attn.qkv_proj"),
        q_norm=nn.RMSNorm(DIM, eps=1e-5),
        k_norm=nn.RMSNorm(DIM, eps=1e-5),
        out_proj=Linear(HEADS * DIM, HIDDEN, prefix="blocks.0.attn.out_proj"),
    )
    old.attention = SimpleNamespace(
        attn_backend=VDN,
        _schedule_candidate_checks=[blocks._candidate_excludes_packed_padding],
        effective_attention=lambda: (None, VDN, None),
        skip_sequence_parallel=False,
    )
    old.attention.add_schedule_candidate_check = old.attention._schedule_candidate_checks.append
    old.attention.remove_schedule_candidate_check = old.attention._schedule_candidate_checks.remove
    old._sla_candidate_check = blocks.MiniMaxH3Attention._sla_candidate_check.__get__(old)
    old.attention._schedule_candidate_checks.insert(0, old._sla_candidate_check)
    old._vsa_candidate_needs_gate = blocks.MiniMaxH3Attention._vsa_candidate_needs_gate.__get__(old)
    old.attention._schedule_candidate_checks.append(old._vsa_candidate_needs_gate)
    return old


def install(runtime, old=None):
    old = old or old_layer()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=old)])
    model.named_parameters = lambda: model.blocks[0].attn.named_parameters()
    model._mark_missing_params_required = transformer.MiniMaxH3DiTModel._mark_missing_params_required.__get__(model)
    transformer.MiniMaxH3DiTModel.enable_vdn(model, None, sdk=runtime)
    return model.blocks[0].attn


def packed(window, **overrides):
    return (
        dict(
            rope_table=torch.zeros(ROWS, 6, dtype=torch.bfloat16),
            cu_seqlens=torch.tensor([0, ROWS]),
            max_seqlen=window.used,
            packed_total=ROWS,
            vdn_window=window,
        )
        | overrides
    )


@pytest.fixture
def window():
    return VDNLayout(ROWS, 3, 4, 2, 2, 4, 2, 1, "both")


def test_unset_switch_keeps_the_in_tree_path(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setitem(sys.modules, ADAPTER, None)
    assert resolve(None) is None


@pytest.mark.parametrize("value", ["cuda", True, 1])
def test_switch_rejects_unknown_values(value):
    with pytest.raises(ValueError, match="minimax_h3_vdn_mindiesd must be one of"):
        resolve(value)


def test_requires_vdn_checkpoint():
    with pytest.raises(ValueError, match="requires a VDN-H3 checkpoint"):
        resolve("torch", checkpoint=False)


@pytest.mark.parametrize("linear", ["torch", "fla_npu"])
def test_rejects_non_ascend(monkeypatch, linear):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    with pytest.raises(ValueError, match="requires an Ascend NPU"):
        resolve(linear)


def test_missing_sdk_is_reported(monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setitem(sys.modules, ADAPTER, None)
    with pytest.raises(ImportError, match="minimax_h3_vdn_mindiesd='torch'.*MindIE-SD"):
        resolve("torch")


def test_tp_group_and_fla_backend_are_forwarded(sdk, monkeypatch):
    group = object()
    monkeypatch.setattr(sdk, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sdk, "get_tp_group", lambda: SimpleNamespace(device_group=group))
    layer = install(resolve("fla_npu"))
    assert layer.options["parallel"] == {"tp_group": group, "ulysses_group": None}
    assert layer.options["linear_backend"] == "fla_npu"


def test_runtime_maps_the_checkpoint(sdk):
    runtime = resolve("torch")
    assert runtime.linear_backend == "torch" and runtime.parallel is None
    assert runtime.config == dict(
        hidden_size=HIDDEN,
        num_heads=HEADS,
        head_dim=DIM,
        qk_norm_eps=1e-5,
        rotary_dim=6,
        scale=DIM**-0.5,
        chunk=0,
        radius=1,
        anchor_frames="none",
        bridge="alpha",
        enable_text_state=False,
        short_conv=(),
        enable_softmax_gate=True,
    )


def test_installation_requires_the_vdnh3_backend(sdk):
    old = old_layer()
    old.attention.attn_backend = FLASH
    with pytest.raises(ValueError, match="VDNH3_ATTN"):
        install(resolve("torch"), old)
    assert old.attention._schedule_candidate_checks[-1].__self__ is old


def test_install_keeps_names_factories_and_schedule_checks(sdk):
    layer = install(resolve("torch"))
    legacy = vdnh3.VDNH3HybridAttention(
        HIDDEN, HEADS, DIM, vdnh3.VDNConfig(0, 1, "both", True, False, "alpha", ()), prefix="x"
    )
    names = dict(layer.named_parameters())
    assert {name for name in names if name.startswith("vdn.")} <= {
        "vdn." + name for name, _ in legacy.named_parameters()
    }
    built = dict(Linear.built)
    assert built["blocks.0.attn.vdn.to_out_linear"].bias is None
    assert built["blocks.0.attn.vdn.to_out_linear"].options["input_is_parallel"] is True
    assert built["blocks.0.attn.vdn.to_out_linear"].options["quant_config"] is None
    assert built["blocks.0.attn.vdn.linear_attention.alpha.up"].bias is None
    assert built["blocks.0.attn.vdn.softmax_gate.up"].bias is not None
    assert "quant_config" not in built["blocks.0.attn.vdn.linear_attention.alpha.down"].options
    assert (layer.qkv_proj.prefix, layer.out_proj.prefix) == (
        "blocks.0.attn.qkv_proj",
        "blocks.0.attn.out_proj",
    )
    assert layer.vdn.linear_attention.alpha.A_log.weight_loader is not None
    assert not hasattr(layer.vdn.linear_attention.norm.weight, "weight_loader")
    assert blocks._is_attention_layer(layer) and not hasattr(layer, "_run_packed_attention")

    checks = layer.attention._schedule_candidate_checks
    assert checks == [blocks._candidate_excludes_packed_padding, blocks._vdn_requires_vdnh3_candidate]
    assert all(check(SimpleNamespace(backend_cls=VDN, spec=None)) is None for check in checks)
    for candidate in (VSA, FLASH, backend("SLA_ATTN")):
        assert "VDNH3_ATTN" in checks[1](SimpleNamespace(backend_cls=candidate))
    assert all(param.missing_param_init == "error" for param in layer.vdn.linear_attention.alpha.parameters())


def test_forward_projects_once_and_returns_the_sdk_tensor(sdk, window):
    layer = install(resolve("torch"))
    with torch.no_grad():
        layer.qkv_proj.weight.normal_()
    x = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    inputs = []
    outputs = []

    def project(value):
        inputs.append(value)
        outputs.append(F.linear(value, layer.qkv_proj.weight))
        return outputs[0]

    layer.qkv_proj.forward = project

    out = layer(x, **packed(window))

    assert out is layer.sentinel and inputs == [x] and len(layer.calls) == 1
    [(hidden, q, k, v, rope, layout)] = layer.calls
    qkv = outputs[0]
    assert hidden is x and rope.shape == (ROWS, 6)
    for raw, index in zip((q, k, v), range(3), strict=True):
        want = qkv[:, index * HEADS * DIM : (index + 1) * HEADS * DIM].view(ROWS, HEADS, DIM)
        assert raw.data_ptr() == want.data_ptr() and raw.shape == want.shape
    assert layout == {"used": ROWS, "text_len": 3, "video_start": 4, "grid": (2, 2, 4)}
    assert layer.options["window_backend"] == "flash_attn"


def test_forward_reads_the_replaced_projections(sdk, window):
    layer = install(resolve("torch"))

    class Plain(nn.Module):
        """A projection replaced after construction that returns a plain tensor."""

        def forward(self, value):
            return torch.zeros(len(value), 3 * HEADS * DIM, dtype=value.dtype)

    layer.qkv_proj = Plain()
    layer.out_proj = Plain()
    x = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    assert layer(x, **packed(window)) is layer.sentinel
    assert [tuple(tensor.shape) for tensor in layer.calls[0][1:4]] == [(ROWS, HEADS, DIM)] * 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_requests": 2},
        {"vdn_window": None},
        {"max_seqlen": ROWS - 1},
        {"packed_total": ROWS + 8},
        {"packed_total": ROWS - 8},
        {"reference_kv_compact": True},
        {"reference_kv_state": object()},
        {"reference_isolation": object()},
    ],
)
def test_forward_rejects_unsupported_requests(sdk, window, overrides):
    layer = install(resolve("torch"))
    with pytest.raises(ValueError, match="one complete VDN window"):
        layer(torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16), **packed(window, **overrides))
    assert layer.calls == []


def test_forward_rejects_another_scheduled_backend(sdk, window):
    layer = install(resolve("torch"))
    layer.attention.effective_attention = lambda: (None, FLASH, None)
    with pytest.raises(ValueError, match="VDNH3_ATTN"):
        layer(torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16), **packed(window))
    assert layer.calls == []
