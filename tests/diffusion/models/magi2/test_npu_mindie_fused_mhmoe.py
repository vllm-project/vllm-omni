# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for the MAGI-2 NPU MindIE fused_mhmoe adapter (T1/T2/T4)."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
ADAPTER_PATH = (
    REPO_ROOT
    / "vllm_omni"
    / "diffusion"
    / "models"
    / "magi2"
    / "layers"
    / "npu"
    / "mindie_fused_mhmoe.py"
)


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location("magi2_mindie_fused_mhmoe_under_test", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


adapter_mod = _load_adapter_module()


def _install_fake_mindiesd(monkeypatch, *, entry=None, prepare=None):
    """Patch ``_load_fused_mhmoe_entry`` with a two-phase fake backend."""
    state = {"prepare_calls": [], "forward_calls": [], "mindiesd": SimpleNamespace()}

    def fake_prepare(**kwargs):
        state["prepare_calls"].append(kwargs)
        if prepare is not None:
            return prepare(**kwargs)
        return SimpleNamespace(prepare_kwargs=kwargs)

    def fake_entry(hidden_states, weights, **kwargs):
        state["forward_calls"].append((hidden_states, weights, kwargs))
        if entry is not None:
            return entry(hidden_states, weights, **kwargs)
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(
        adapter_mod,
        "_load_fused_mhmoe_entry",
        lambda: (state["mindiesd"], fake_entry, fake_prepare),
    )
    return state


def _attach_full_layer(layer, hidden, intermediate):
    """Attach a full-layer stub matching the layer's hidden/intermediate sizes."""
    bf16 = torch.bfloat16

    def _linear():
        return SimpleNamespace(
            weight=torch.empty(hidden, hidden, dtype=bf16),
            bias=None,
            tp_group=SimpleNamespace(world_size=1),
        )

    def _shared(experts):
        return SimpleNamespace(
            weight=torch.empty(experts * 2 * intermediate, hidden, dtype=bf16),
            bias=None,
            num_experts=experts,
        )

    def _shared_down(experts):
        return SimpleNamespace(
            weight=torch.empty(experts * hidden, intermediate, dtype=bf16),
            bias=None,
            num_experts=experts,
        )

    layer.full_layer = SimpleNamespace(
        split_linear=_linear(),
        merge_linear=_linear(),
        shared_expert_fc1=_shared(1),
        shared_expert_fc2=_shared_down(1),
        modality_specific_shared_expert_fc1=_shared(3),
        modality_specific_shared_expert_fc2=_shared_down(3),
    )
    return layer


def _make_layer(
    *,
    num_heads=2,
    head_dim=4,
    num_experts=3,
    top_k=2,
    intermediate=5,
    score_func="softmax",
    route_norm=False,
    route_scale=2.5,
    params_dtype=torch.bfloat16,
    head_parallel_size=1,
):
    total = num_heads * num_experts
    gen = torch.Generator().manual_seed(20261220)
    layer = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=num_heads * head_dim,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            expert_intermediate_size=intermediate,
            params_dtype=params_dtype,
            score_func=score_func,
            route_norm=route_norm,
            route_scale=route_scale,
            head_parallel_size=head_parallel_size,
        ),
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=top_k,
        d_head=head_dim,
        d_expert=intermediate,
        W_gate=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_up=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_down=torch.randn(total, intermediate, head_dim, generator=gen).to(torch.bfloat16),
        gate=torch.randn(total, head_dim, generator=gen),
        router=SimpleNamespace(
            expert_bias=torch.full((total,), 1.25, dtype=torch.float32),
            expert_bias_ema=torch.full((total,), -2.5, dtype=torch.float32),
        ),
    )
    return _attach_full_layer(layer, num_heads * head_dim, intermediate)


def _hidden(layer, tokens=6):
    return torch.randn(
        tokens, layer.num_heads, layer.d_head, generator=torch.Generator().manual_seed(7)
    ).to(torch.bfloat16)


def _patch_dist(monkeypatch, *, world_size=8, rank=5, initialized=True):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(adapter_mod.FUSED_MHMOE_ENV, raising=False)
    monkeypatch.delenv("MAGI2_ROUTER_BIAS_SOURCE", raising=False)


# T1-UT-03: BF16 parameter mapping from the layer to prepare_mhmoe_weights.
def test_t1_ut_03_maps_asymmetric_layer_parameters_without_swaps(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    layer = _make_layer()
    layer.W_gate.fill_(1.0)
    layer.W_up.fill_(2.0)
    layer.W_down.fill_(3.0)
    layer.full_layer.split_linear.weight.fill_(4.0)
    layer.full_layer.merge_linear.weight.fill_(5.0)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    cfg = adapter.mh_config
    assert (cfg.num_heads, cfg.head_dim, cfg.num_experts, cfg.top_k) == (2, 4, 3, 2)
    assert cfg.intermediate_size == 5
    assert cfg.hidden_size == 8
    assert cfg.score_func == "softmax"
    assert cfg.route_norm is False
    assert cfg.route_scale == pytest.approx(2.5)
    assert adapter.local_heads == 2
    assert adapter.head_parallel_size == 1
    assert adapter.expert_bias_source == "ema"
    # from_layer stays lazy: no weights bundle until the first forward.
    assert state["prepare_calls"] == []

    weights = adapter.weights
    assert len(state["prepare_calls"]) == 1
    assert adapter.weights is weights
    assert len(state["prepare_calls"]) == 1

    kwargs = state["prepare_calls"][0]
    assert set(kwargs) == {
        "split_weight",
        "split_bias",
        "merge_weight",
        "merge_bias",
        "router_weight",
        "expert_bias",
        "top_k",
        "score_func",
        "route_norm",
        "route_scale",
        "head_parallel_size",
        "gate_weight",
        "up_weight",
        "down_weight",
        "shared_expert",
        "modality_expert",
    }
    layer.full_layer.split_linear.weight.fill_(4.0)
    layer.full_layer.merge_linear.weight.fill_(5.0)
    # The bundle holds detached views of the live tensors (no copy).
    assert kwargs["split_weight"].data_ptr() == layer.full_layer.split_linear.weight.data_ptr()
    assert kwargs["merge_weight"].data_ptr() == layer.full_layer.merge_linear.weight.data_ptr()
    assert kwargs["split_weight"].float().unique().tolist() == [4.0]
    assert kwargs["merge_weight"].float().unique().tolist() == [5.0]
    assert kwargs["gate_weight"].data_ptr() == layer.W_gate.data_ptr()
    assert kwargs["up_weight"].data_ptr() == layer.W_up.data_ptr()
    assert kwargs["down_weight"].data_ptr() == layer.W_down.data_ptr()
    assert kwargs["gate_weight"].float().unique().tolist() == [1.0]
    assert kwargs["up_weight"].float().unique().tolist() == [2.0]
    assert kwargs["down_weight"].float().unique().tolist() == [3.0]
    assert tuple(kwargs["gate_weight"].shape) == (6, 4, 5)
    assert tuple(kwargs["down_weight"].shape) == (6, 5, 4)
    for name in ("gate_weight", "up_weight", "down_weight"):
        assert kwargs[name].dtype == torch.bfloat16
    assert kwargs["router_weight"].data_ptr() == layer.gate.data_ptr()
    assert tuple(kwargs["router_weight"].shape) == (6, 4)
    assert kwargs["top_k"] == 2
    assert kwargs["score_func"] == "softmax"
    assert kwargs["route_norm"] is False
    assert kwargs["route_scale"] == pytest.approx(2.5)
    assert kwargs["head_parallel_size"] == 1

    shared_fc1, shared_fc2 = kwargs["shared_expert"]
    assert shared_fc1.data_ptr() == layer.full_layer.shared_expert_fc1.weight.data_ptr()
    assert shared_fc2.data_ptr() == layer.full_layer.shared_expert_fc2.weight.data_ptr()
    assert tuple(shared_fc1.shape) == (10, 8)
    assert tuple(shared_fc2.shape) == (8, 5)
    mod_fc1, mod_fc2 = kwargs["modality_expert"]
    assert mod_fc1.data_ptr() == layer.full_layer.modality_specific_shared_expert_fc1.weight.data_ptr()
    assert mod_fc2.data_ptr() == layer.full_layer.modality_specific_shared_expert_fc2.weight.data_ptr()
    assert tuple(mod_fc1.shape) == (3, 10, 8)
    assert tuple(mod_fc2.shape) == (3, 8, 5)

    # Default bias source follows native behavior: EMA.
    assert kwargs["expert_bias"].data_ptr() == layer.router.expert_bias_ema.data_ptr()
    monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", "main")
    adapter_main = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    assert adapter_main.expert_bias_source == "main"
    adapter_main.weights
    assert state["prepare_calls"][-1]["expert_bias"].data_ptr() == layer.router.expert_bias.data_ptr()
    monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", "EMA")
    adapter_ema = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    assert adapter_ema.expert_bias_source == "ema"
    adapter_ema.weights
    assert state["prepare_calls"][-1]["expert_bias"].data_ptr() == layer.router.expert_bias_ema.data_ptr()


def test_t1_adapter_release_device_state_rebinds_live_layer_tensors(monkeypatch):
    """ISSUE-S05-002: adapter must not pin old tensors across module moves."""
    state = _install_fake_mindiesd(monkeypatch)
    layer = _make_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    old_gate = layer.W_gate
    adapter.weights
    assert state["prepare_calls"][0]["gate_weight"].data_ptr() == old_gate.data_ptr()
    assert state["prepare_calls"][0]["router_weight"].data_ptr() == layer.gate.data_ptr()

    adapter.release_device_state()
    assert adapter._weights is None
    assert adapter._weights_signature is None

    # Simulate nn.Module.to("cpu") rebinding parameters to fresh storage.
    new_gate = old_gate.clone()
    new_up = layer.W_up.clone()
    new_down = layer.W_down.clone()
    new_router = layer.gate.clone()
    layer.W_gate, layer.W_up, layer.W_down, layer.gate = new_gate, new_up, new_down, new_router

    adapter.weights
    assert len(state["prepare_calls"]) == 2
    latest = state["prepare_calls"][1]
    assert latest["gate_weight"].data_ptr() == new_gate.data_ptr()
    assert latest["up_weight"].data_ptr() == new_up.data_ptr()
    assert latest["down_weight"].data_ptr() == new_down.data_ptr()
    assert latest["router_weight"].data_ptr() == new_router.data_ptr()


def test_t1_ut_03_forward_passes_bundle_and_group_sizes(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    layer = _make_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    x = _hidden(layer).reshape(6, -1)
    expected = torch.zeros_like(x)
    adapter._fused_entry = lambda hidden_states, weights, **kwargs: (
        state["forward_calls"].append((hidden_states, weights, kwargs)),
        expected,
    )[1]

    out = adapter.forward_full(x, (6, 0, 0))
    assert out is expected
    hidden_states, weights, kwargs = state["forward_calls"][0]
    assert hidden_states is x
    assert weights is adapter.weights
    assert kwargs == {"modality_group_sizes": (6, 0, 0)}
    assert state["forward_calls"][0][2].get("token_state") is None

    token_state = {"split_sizes": [6, 0, 0, 0]}
    adapter.forward_full(x, [3, 1, 2], token_state=token_state)
    assert state["forward_calls"][1][2] == {
        "modality_group_sizes": (3, 1, 2),
        "token_state": token_state,
    }


def test_t1_ut_03_rejects_non_bf16_or_sharded_layout(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_layer(params_dtype=torch.float16)
    with pytest.raises(ValueError, match="bfloat16"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_layer()
    layer.W_gate = layer.W_gate[:3]
    layer.W_up = layer.W_up[:3]
    layer.W_down = layer.W_down[:3]
    with pytest.raises(ValueError, match="local_num_heads\\*num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_layer()
    layer.W_gate = torch.zeros(6, 4, 5, dtype=torch.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_layer()
    layer.gate = torch.zeros(5, 4)
    with pytest.raises(ValueError, match="gate shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_layer()
    del layer.full_layer
    with pytest.raises(ValueError, match="full_layer"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


# T1-UT-04: switch semantics, delayed import, missing dependency errors.
def test_t1_ut_04_switch_defaults_off_and_parses_explicit_values(monkeypatch):
    assert adapter_mod.fused_mhmoe_enabled() is False
    monkeypatch.setenv(adapter_mod.FUSED_MHMOE_ENV, "")
    assert adapter_mod.fused_mhmoe_enabled() is False
    for value in ("0", "false", "OFF", "no"):
        monkeypatch.setenv(adapter_mod.FUSED_MHMOE_ENV, value)
        assert adapter_mod.fused_mhmoe_enabled() is False
    for value in ("1", "true", "ON", " yes "):
        monkeypatch.setenv(adapter_mod.FUSED_MHMOE_ENV, value)
        assert adapter_mod.fused_mhmoe_enabled() is True
    monkeypatch.setenv(adapter_mod.FUSED_MHMOE_ENV, "maybe")
    with pytest.raises(ValueError, match=adapter_mod.FUSED_MHMOE_ENV):
        adapter_mod.fused_mhmoe_enabled()


def test_t1_ut_04_import_does_not_load_mindiesd():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('adapter_iso', r'{ADAPTER_PATH}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['adapter_iso'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'mindiesd' not in sys.modules, 'adapter import must stay lazy'\n"
        "assert mod.fused_mhmoe_enabled() is False\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_t1_ut_04_missing_mindiesd_raises_instead_of_silent_fallback(monkeypatch):
    layer = _make_layer()
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    with pytest.raises(ImportError, match="MindIE-SD"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t1_ut_04_old_mindiesd_without_entry_raises(monkeypatch):
    layer = _make_layer()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace())
    with pytest.raises(ImportError, match="does not export fused_mhmoe"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t1_ut_04_mindiesd_without_prepare_entry_raises(monkeypatch):
    layer = _make_layer()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_mhmoe=lambda *a, **k: None))
    with pytest.raises(ImportError, match="does not export prepare_mhmoe_weights"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t1_ut_04_unimplemented_backend_warns_once_and_returns_none(monkeypatch, caplog):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    def unavailable(*args, **kwargs):
        raise NotImplementedError("backend is not implemented in T1")

    adapter._fused_entry = unavailable
    x = _hidden(layer).reshape(6, -1)
    with caplog.at_level(logging.WARNING, logger=adapter_mod.__name__):
        assert adapter.forward_full(x, (6, 0, 0)) is None
        assert adapter.forward_full(x, (6, 0, 0)) is None
    warnings = [rec for rec in caplog.records if "fused_mhmoe backend unavailable" in rec.getMessage()]
    assert len(warnings) == 1


def test_t1_ut_04_invalid_config_error_propagates(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_layer()
    captured = {}

    def failing_entry(hidden_states, weights, **kwargs):
        captured["called"] = True
        raise ValueError("invalid router shape")

    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    adapter._fused_entry = failing_entry
    x = _hidden(layer).reshape(6, -1)
    with pytest.raises(ValueError, match="invalid router shape"):
        adapter.forward_full(x, (6, 0, 0))
    assert captured["called"]


# T2: adapter uses the EP-local head slice of a sharded real NPU layer.
def _make_sharded_layer(*, local_heads=2):
    full_heads = 4
    num_experts = 3
    head_dim = 4
    intermediate = 5
    total = local_heads * num_experts
    gen = torch.Generator().manual_seed(20261221)
    layer = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=full_heads * head_dim,
            num_heads=full_heads,
            num_experts=num_experts,
            top_k=2,
            expert_intermediate_size=intermediate,
            params_dtype=torch.bfloat16,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
            head_parallel_size=1,
        ),
        num_heads=full_heads,
        num_experts=num_experts,
        top_k=2,
        d_head=head_dim,
        d_expert=intermediate,
        local_num_heads=local_heads,
        local_flatten_num_experts=total,
        layer_id=7,
        W_gate=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_up=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_down=torch.randn(total, intermediate, head_dim, generator=gen).to(torch.bfloat16),
        gate=torch.randn(total, head_dim, generator=gen),
        router=SimpleNamespace(
            expert_bias=torch.full((total,), 1.0, dtype=torch.float32),
            expert_bias_ema=torch.full((total,), -1.0, dtype=torch.float32),
        ),
    )
    return _attach_full_layer(layer, full_heads * head_dim, intermediate)


def test_t2_adapter_local_head_slice_contract(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    layer = _make_sharded_layer(local_heads=2)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    cfg = adapter.mh_config
    assert cfg.num_heads == 2
    assert cfg.hidden_size == 8
    assert cfg.num_experts == 3 and cfg.head_dim == 4 and cfg.top_k == 2
    assert adapter.local_heads == 2
    adapter.weights
    kwargs = state["prepare_calls"][0]
    for name in ("gate_weight", "up_weight", "down_weight"):
        assert tuple(kwargs[name].shape)[0] == 6
    assert kwargs["gate_weight"].data_ptr() == layer.W_gate.data_ptr()
    assert tuple(kwargs["router_weight"].shape) == (6, 4)
    assert kwargs["expert_bias"].data_ptr() == layer.router.expert_bias_ema.data_ptr()


def test_t2_adapter_rejects_bad_local_head_declarations(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_sharded_layer(local_heads=2)
    layer.local_num_heads = 0
    with pytest.raises(ValueError, match="local_num_heads"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_sharded_layer(local_heads=2)
    layer.local_num_heads = 5
    with pytest.raises(ValueError, match="local_num_heads"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_sharded_layer(local_heads=2)
    layer.local_flatten_num_experts = 5
    with pytest.raises(ValueError, match="local_flatten_num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    layer = _make_sharded_layer(local_heads=2)
    layer.W_gate = layer.W_gate[:5]
    layer.W_up = layer.W_up[:5]
    layer.W_down = layer.W_down[:5]
    with pytest.raises(ValueError, match="local_num_heads\\*num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t2_adapter_success_logs_once_and_returns_result(monkeypatch, caplog):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_sharded_layer(local_heads=2)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    x = torch.randn(6, 8, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    sentinel = torch.zeros_like(x)

    def ok_entry(hidden_states, weights, **kwargs):
        assert kwargs["modality_group_sizes"] == (6, 0, 0)
        assert weights is adapter.weights
        return sentinel

    adapter._fused_entry = ok_entry
    with caplog.at_level(logging.INFO, logger=adapter_mod.__name__):
        out1 = adapter.forward_full(x, (6, 0, 0))
        out2 = adapter.forward_full(x, (6, 0, 0))
    assert out1 is sentinel and out2 is sentinel
    infos = [
        rec for rec in caplog.records if "fused_mhmoe full backend executed" in rec.getMessage()
    ]
    assert len(infos) == 1
    assert "local_heads=2 experts=3 top_k=2" in infos[0].getMessage()


# T4: HEAD-parallel adapter maps the local head segment; fused_mhmoe exchanges.
def _make_head_parallel_layer(
    *,
    num_heads=8,
    num_experts=3,
    head_dim=4,
    intermediate=5,
    head_groups=4,
    world_size=8,
    rank=5,
):
    local_heads = num_heads // head_groups
    total = local_heads * num_experts
    gen = torch.Generator().manual_seed(20261222)
    layer = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=num_heads * head_dim,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=2,
            expert_intermediate_size=intermediate,
            params_dtype=torch.bfloat16,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
            head_parallel_size=head_groups,
        ),
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=2,
        d_head=head_dim,
        d_expert=intermediate,
        local_num_heads=local_heads,
        local_flatten_num_experts=total,
        layer_id=3,
        ep_group=SimpleNamespace(world_size=world_size, rank=rank),
        W_gate=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_up=torch.randn(total, head_dim, intermediate, generator=gen).to(torch.bfloat16),
        W_down=torch.randn(total, intermediate, head_dim, generator=gen).to(torch.bfloat16),
        gate=torch.randn(total, head_dim, generator=gen),
        router=SimpleNamespace(
            expert_bias=torch.full((total,), 1.0, dtype=torch.float32),
            expert_bias_ema=torch.full((total,), -1.0, dtype=torch.float32),
        ),
    )
    _attach_full_layer(layer, num_heads * head_dim, intermediate)
    return layer


def test_t4_adapter_head_parallel_maps_replicated_group_weights(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    _patch_dist(monkeypatch, world_size=8, rank=5)
    layer = _make_head_parallel_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    cfg = adapter.mh_config
    # Full MHMoE config is passed to prepare_mhmoe_weights; head_parallel_size
    # derives the local 2-head segment inside the backend.
    assert cfg.num_heads == 8
    assert cfg.head_dim == 4
    assert cfg.num_experts == 3
    assert cfg.hidden_size == 32
    assert adapter.local_heads == 2
    assert adapter.head_parallel_size == 4
    assert adapter.expert_bias_source == "ema"

    adapter.weights
    kwargs = state["prepare_calls"][0]
    assert kwargs["head_parallel_size"] == 4
    for name, expected_shape in (
        ("gate_weight", (6, 4, 5)),
        ("up_weight", (6, 4, 5)),
        ("down_weight", (6, 5, 4)),
    ):
        assert tuple(kwargs[name].shape) == expected_shape
        assert kwargs[name].data_ptr() == getattr(layer, "W_" + name.split("_")[0]).data_ptr()
    assert tuple(kwargs["router_weight"].shape) == (6, 4)
    assert kwargs["router_weight"].data_ptr() == layer.gate.data_ptr()
    assert kwargs["expert_bias"].data_ptr() == layer.router.expert_bias_ema.data_ptr()


def test_t4_adapter_head_parallel_forward_passes_weights(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    _patch_dist(monkeypatch, world_size=8, rank=5)
    layer = _make_head_parallel_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    x = torch.randn(6, 32, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    expected = torch.zeros_like(x)
    calls = []

    def fake_entry(hidden_states, weights, **kwargs):
        calls.append((hidden_states, weights, kwargs))
        return expected

    adapter._fused_entry = fake_entry
    out = adapter.forward_full(x, (6, 0, 0))
    assert out is expected
    hidden_states, weights, kwargs = calls[0]
    assert hidden_states is x
    assert weights is adapter.weights
    assert kwargs == {"modality_group_sizes": (6, 0, 0)}


def test_t4_adapter_head_parallel_rejects_layout_mismatches(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    _patch_dist(monkeypatch, world_size=8, rank=5)

    layer = _make_head_parallel_layer()
    layer.local_num_heads = 3
    with pytest.raises(ValueError, match="HEAD parallel"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer()
    layer.local_flatten_num_experts = 5
    with pytest.raises(ValueError, match="local_flatten_num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer()
    layer.W_gate = layer.W_gate[:5]
    with pytest.raises(ValueError, match="local_num_heads\\*num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer()
    layer.W_down = torch.zeros(6, 4, 5, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="W_down shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer()
    layer.gate = torch.zeros(5, 4)
    with pytest.raises(ValueError, match="gate shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer(num_heads=7, head_groups=4)
    with pytest.raises(ValueError, match="must be divisible by head_parallel_size"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t4_adapter_head_parallel_requires_distributed(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_head_parallel_layer()
    _patch_dist(monkeypatch, world_size=8, rank=5, initialized=False)
    with pytest.raises(RuntimeError, match="torch.distributed"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t4_adapter_head_parallel_requires_rank_match(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_head_parallel_layer(world_size=8, rank=5)
    _patch_dist(monkeypatch, world_size=8, rank=4)
    with pytest.raises(ValueError, match="rank mapping must match"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    layer = _make_head_parallel_layer(world_size=8, rank=5)
    del layer.ep_group
    _patch_dist(monkeypatch, world_size=8, rank=5)
    with pytest.raises(ValueError, match="ep_group.world_size/rank"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
