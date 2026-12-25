# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for the MAGI-2 NPU MindIE fused_mhmoe adapter (T1/T2)."""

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
ADAPTER_PATH = REPO_ROOT / "vllm_omni" / "diffusion" / "models" / "magi2" / "layers" / "npu" / "mindie_fused_mhmoe.py"


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location("magi2_mindie_fused_mhmoe_under_test", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter_mod = _load_adapter_module()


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
    return _attach_full_layer(layer, layer.config.hidden_size)


def _attach_full_layer(layer, hidden):
    """Attach a meta-device full-layer stub so adapter validation stays O(1)."""
    meta = {"dtype": torch.bfloat16, "device": "meta"}

    def _linear():
        return SimpleNamespace(
            weight=torch.empty(hidden, hidden, **meta),
            bias=None,
            tp_group=SimpleNamespace(world_size=1),
        )

    def _shared(rows, cols, experts):
        return SimpleNamespace(
            weight=torch.empty(experts * rows, cols, **meta),
            bias=None,
            num_experts=experts,
        )

    layer.full_layer = SimpleNamespace(
        split_linear=_linear(),
        merge_linear=_linear(),
        shared_expert_fc1=_shared(2560, 3072, 1),
        shared_expert_fc2=_shared(3072, 1280, 1),
        modality_specific_shared_expert_fc1=_shared(2560, 3072, 3),
        modality_specific_shared_expert_fc2=_shared(3072, 1280, 3),
    )
    return layer


def _hidden(layer, tokens=6):
    return torch.randn(tokens, layer.num_heads, layer.d_head, generator=torch.Generator().manual_seed(7)).to(
        torch.bfloat16
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(adapter_mod.FUSED_MHMOE_ENV, raising=False)
    monkeypatch.delenv("MAGI2_ROUTER_BIAS_SOURCE", raising=False)


# T1-UT-03: BF16 parameter mapping from the layer to fused_mhmoe.
def test_t1_ut_03_maps_asymmetric_layer_parameters_without_swaps(monkeypatch):
    layer = _make_layer()
    layer.W_gate.fill_(1.0)
    layer.W_up.fill_(2.0)
    layer.W_down.fill_(3.0)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    cfg = adapter.mh_config
    assert (cfg.num_heads, cfg.head_dim, cfg.num_experts, cfg.top_k) == (2, 4, 3, 2)
    assert cfg.intermediate_size == 5
    assert cfg.hidden_size == 8
    assert cfg.score_func == "softmax"
    assert cfg.route_norm is False
    assert cfg.route_scale == pytest.approx(2.5)

    refs = adapter.weight_refs
    assert set(refs) == {"gate_weight", "up_weight", "down_weight"}
    # Read-only views share storage with the original parameters (no copy).
    assert refs["gate_weight"].tensor.data_ptr() == layer.W_gate.data_ptr()
    assert refs["up_weight"].tensor.data_ptr() == layer.W_up.data_ptr()
    assert refs["down_weight"].tensor.data_ptr() == layer.W_down.data_ptr()
    assert refs["gate_weight"].tensor.float().unique().tolist() == [1.0]
    assert refs["up_weight"].tensor.float().unique().tolist() == [2.0]
    assert refs["down_weight"].tensor.float().unique().tolist() == [3.0]
    assert tuple(refs["gate_weight"].tensor.shape) == (6, 4, 5)
    assert tuple(refs["down_weight"].tensor.shape) == (6, 5, 4)
    for ref in refs.values():
        assert ref.expert_range == (0, 6)
        assert ref.head_range == (0, 2)
        assert ref.tensor.dtype == torch.bfloat16
    assert adapter.router_weight.data_ptr() == layer.gate.data_ptr()
    assert tuple(adapter.router_weight.shape) == (6, 4)

    # Default bias source follows native behavior: EMA.
    assert adapter.expert_bias_source == "ema"
    assert adapter.expert_bias.data_ptr() == layer.router.expert_bias_ema.data_ptr()
    monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", "main")
    adapter_main = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    assert adapter_main.expert_bias_source == "main"
    assert adapter_main.expert_bias.data_ptr() == layer.router.expert_bias.data_ptr()
    monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", "EMA")
    adapter_ema = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    assert adapter_ema.expert_bias_source == "ema"
    assert adapter_ema.expert_bias.data_ptr() == layer.router.expert_bias_ema.data_ptr()


def test_t1_adapter_release_device_state_rebinds_live_layer_tensors():
    """ISSUE-S05-002: adapter must not pin old tensors across module moves."""
    layer = _make_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    old_gate = layer.W_gate
    assert adapter.weight_refs["gate_weight"].tensor.data_ptr() == old_gate.data_ptr()
    assert adapter.router_weight.data_ptr() == layer.gate.data_ptr()

    adapter.release_device_state()
    assert adapter._view is None

    # Simulate nn.Module.to("cpu") rebinding parameters to fresh storage.
    new_gate = old_gate.clone()
    new_up = layer.W_up.clone()
    new_down = layer.W_down.clone()
    new_router = layer.gate.clone()
    layer.W_gate, layer.W_up, layer.W_down, layer.gate = new_gate, new_up, new_down, new_router

    refs = adapter.weight_refs
    assert refs["gate_weight"].tensor.data_ptr() == new_gate.data_ptr()
    assert refs["up_weight"].tensor.data_ptr() == new_up.data_ptr()
    assert refs["down_weight"].tensor.data_ptr() == new_down.data_ptr()
    assert adapter.router_weight.data_ptr() == new_router.data_ptr()
    assert refs["gate_weight"].expert_range == (0, 6)
    assert refs["gate_weight"].head_range == (0, 2)


def test_t1_ut_03_forward_passes_exact_mapped_kwargs():
    layer = _make_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    x = _hidden(layer).reshape(6, -1)
    expected = torch.zeros_like(x)
    captured = {}

    def fake_entry(hidden_states, **kwargs):
        captured["hidden_states"] = hidden_states
        captured.update(kwargs)
        return expected

    adapter._fused_entry = fake_entry
    out = adapter.forward_full(x, (6, 0, 0))
    assert out is expected
    assert captured["hidden_states"] is x
    assert captured["mh_config"] is adapter.mh_config
    assert captured["gate_weight"] is adapter.weight_refs["gate_weight"]
    assert captured["up_weight"] is adapter.weight_refs["up_weight"]
    assert captured["down_weight"] is adapter.weight_refs["down_weight"]
    assert captured["router_weight"] is adapter.router_weight
    assert captured["expert_bias"] is adapter.expert_bias
    assert adapter.expert_bias_source == "ema"
    assert "pipeline" not in captured
    assert "return_aux" not in captured
    assert "weight_store" not in captured
    assert captured["parallel_config"] is None
    assert captured["split_weight"] is adapter.split_weight
    assert captured["merge_weight"] is adapter.merge_weight
    assert captured["shared_expert"].w_fc1.shape == (4, 2560, 3072)


def test_t1_ut_03_rejects_non_bf16_or_sharded_layout():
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
    with pytest.raises(TypeError, match="MHMoEParallelConfig"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=object())
    layer.W_gate = torch.zeros(6, 4, 5, dtype=torch.float32)
    with pytest.raises(ValueError, match="bfloat16"):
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


def test_t1_ut_04_unimplemented_backend_warns_once_and_returns_none(caplog):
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


def test_t1_ut_04_invalid_config_error_propagates():
    layer = _make_layer()
    captured = {}

    def failing_entry(hidden_states, **kwargs):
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
    total = local_heads * num_experts if local_heads is not None else full_heads * num_experts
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
    return _attach_full_layer(layer, layer.config.hidden_size)


def test_t2_adapter_local_head_slice_contract():
    layer = _make_sharded_layer(local_heads=2)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    cfg = adapter.mh_config
    assert cfg.num_heads == 2
    assert cfg.hidden_size == 8
    assert cfg.num_flat_experts == 6
    assert cfg.num_experts == 3 and cfg.head_dim == 4 and cfg.top_k == 2
    for name in ("gate_weight", "up_weight", "down_weight"):
        ref = adapter.weight_refs[name]
        assert ref.expert_range == (0, 6)
        assert ref.head_range == (0, 2)
        assert ref.layer_id == 7
    assert adapter.weight_refs["gate_weight"].tensor.data_ptr() == layer.W_gate.data_ptr()
    assert adapter.router_weight.shape == (6, 4)
    assert adapter.expert_bias_source == "ema"


def test_t2_adapter_rejects_bad_local_head_declarations():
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


def test_t2_adapter_success_logs_once_and_returns_result(caplog):
    layer = _make_sharded_layer(local_heads=2)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    x = torch.randn(6, 8, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    sentinel = torch.zeros_like(x)

    def ok_entry(hidden_states, **kwargs):
        assert "pipeline" not in kwargs
        assert kwargs["mh_config"] is adapter.mh_config
        return sentinel

    adapter._fused_entry = ok_entry
    with caplog.at_level(logging.INFO, logger=adapter_mod.__name__):
        out1 = adapter.forward_full(x, (6, 0, 0))
        out2 = adapter.forward_full(x, (6, 0, 0))
    assert out1 is sentinel and out2 is sentinel
    infos = [rec for rec in caplog.records if "fused_mhmoe full backend executed" in rec.getMessage()]
    assert len(infos) == 1
    assert "local_heads=2 experts=3 top_k=2" in infos[0].getMessage()


# T4: HEAD-parallel adapter maps replicated head-group weights and exchanges
# through the MindIE-SD parallel config.
def _make_head_parallel_layer(
    *,
    num_heads=8,
    num_experts=3,
    head_dim=4,
    intermediate=5,
    head_groups=4,
    world_size=8,
    rank=5,
    declared_head_groups=None,
):
    mindiesd = pytest.importorskip("mindiesd")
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
            head_parallel_size=(head_groups if declared_head_groups is None else declared_head_groups),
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
    _attach_full_layer(layer, layer.config.hidden_size)
    parallel_config = mindiesd.MHMoEParallelConfig(
        world_size=world_size,
        head_group=head_groups,
        rank=rank,
    )
    return layer, parallel_config, mindiesd


def test_t4_adapter_head_parallel_maps_replicated_group_weights():
    layer, parallel_config, mindiesd = _make_head_parallel_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)
    cfg = adapter.mh_config
    # Full MHMoE config is passed to fused_mhmoe; the backend derives local 2 heads.
    assert cfg.num_heads == 8
    assert cfg.head_dim == 4
    assert cfg.num_experts == 3
    assert cfg.num_flat_experts == 24
    assert cfg.hidden_size == 32
    assert isinstance(parallel_config, mindiesd.MHMoEParallelConfig)
    assert adapter.parallel_config is parallel_config
    assert adapter.local_heads == 2
    # rank=5 in the default 8-rank G=4 grid -> head group 2 (heads 4..5).
    assert parallel_config.group_id == 2
    assert adapter.weight_refs["gate_weight"].head_range == (4, 6)
    assert adapter.weight_refs["gate_weight"].expert_range == (0, 6)
    for name, expected_shape in (
        ("gate_weight", (6, 4, 5)),
        ("up_weight", (6, 4, 5)),
        ("down_weight", (6, 5, 4)),
    ):
        ref = adapter.weight_refs[name]
        assert tuple(ref.tensor.shape) == expected_shape
        assert ref.expert_range == (0, 6)
        assert ref.head_range == (4, 6)
        assert ref.layer_id == 3
    assert adapter.router_weight.shape == (6, 4)
    assert adapter.expert_bias_source == "ema"


def test_t4_adapter_head_parallel_forward_passes_parallel_config():
    layer, parallel_config, _ = _make_head_parallel_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)
    x = torch.randn(6, 32, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    expected = torch.zeros_like(x)
    captured = {}

    def fake_entry(hidden_states, **kwargs):
        captured["hidden_states"] = hidden_states
        captured.update(kwargs)
        return expected

    adapter._fused_entry = fake_entry
    out = adapter.forward_full(x, (6, 0, 0))
    assert out is expected
    assert captured["hidden_states"] is x
    assert captured["mh_config"] is adapter.mh_config
    assert captured["parallel_config"] is parallel_config
    assert "pipeline" not in captured


def test_t4_adapter_head_parallel_rejects_layout_mismatches():
    layer, parallel_config, _ = _make_head_parallel_layer()
    layer.local_num_heads = 3
    with pytest.raises(ValueError, match="HEAD parallel"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)

    layer, parallel_config, _ = _make_head_parallel_layer()
    layer.local_flatten_num_experts = 5
    with pytest.raises(ValueError, match="local_flatten_num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)

    layer, parallel_config, _ = _make_head_parallel_layer()
    layer.W_gate = layer.W_gate[:5]
    with pytest.raises(ValueError, match="local_num_heads\\*num_experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)

    layer, parallel_config, _ = _make_head_parallel_layer()
    layer.W_down = torch.zeros(6, 4, 5, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="W_down shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)

    layer, parallel_config, _ = _make_head_parallel_layer()
    layer.gate = torch.zeros(5, 4)
    with pytest.raises(ValueError, match="gate shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)

    layer, parallel_config, _ = _make_head_parallel_layer(declared_head_groups=2)
    with pytest.raises(ValueError, match="does not match"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)


def test_t4_adapter_head_parallel_auto_build_requires_distributed(monkeypatch):
    import torch.distributed as dist

    layer, _, _ = _make_head_parallel_layer()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="torch.distributed"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t4_adapter_head_parallel_requires_initialized_dist_rank_match(monkeypatch):
    import torch.distributed as dist

    layer, parallel_config, _ = _make_head_parallel_layer(world_size=8, rank=5)
    # Explicit parallel_config skips process-group construction entirely.
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=parallel_config)
    assert adapter.parallel_config is parallel_config
    assert adapter.mh_config.num_heads == 8
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 4)
    with pytest.raises(ValueError, match="rank mapping must match"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
