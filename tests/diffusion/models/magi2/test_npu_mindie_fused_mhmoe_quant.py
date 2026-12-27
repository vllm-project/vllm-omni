# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for T6 (S06/S07) vLLM-Omni MHMoE mixed-quant adaptation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
MAGI2_DIR = REPO_ROOT / "vllm_omni" / "diffusion" / "models" / "magi2"
ADAPTER_PATH = MAGI2_DIR / "layers" / "npu" / "mindie_fused_mhmoe.py"
QUANT_PATH = MAGI2_DIR / "mhmoe_quant.py"


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location(
        "magi2_mindie_fused_mhmoe_quant_under_test", ADAPTER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_quant_module():
    spec = importlib.util.spec_from_file_location("mhmoe_quant_under_test", QUANT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter_mod = _load_adapter_module()
quant_mod = _load_quant_module()
_ORIGINAL_LOAD_ENTRY = adapter_mod._load_fused_mhmoe_entry


def _install_fake_mindiesd(monkeypatch):
    state = {"prepare_calls": [], "forward_calls": []}

    def fake_prepare(**kwargs):
        state["prepare_calls"].append(kwargs)
        return SimpleNamespace(prepare_kwargs=kwargs)

    def fake_entry(hidden_states, weights, **kwargs):
        state["forward_calls"].append((hidden_states, weights, kwargs))
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(
        adapter_mod,
        "_load_fused_mhmoe_entry",
        lambda: (SimpleNamespace(), fake_entry, fake_prepare),
    )
    return state


def _quant_spec_dict():
    return {
        "routed": {
            "algo": "w4a4_mxfp4",
            "weight_dtype": "e2m1",
            "scale_dtype": "e8m0",
            "group_size": 32,
            "clip": 7.25,
        },
        "shared": {
            "algo": "w8a8_mxfp8",
            "weight_dtype": "e4m3fn",
            "scale_dtype": "e8m0",
            "group_size": 32,
            "clip": None,
        },
        "modality": {
            "algo": "w8a8_mxfp8",
            "weight_dtype": "e4m3fn",
            "scale_dtype": "e8m0",
            "group_size": 32,
            "clip": None,
        },
    }


def _meta(shape, dtype=torch.uint8):
    return torch.empty(shape, dtype=dtype, device="meta")


def _meta_quant_buffers(rows=24):
    return {
        "w_gate_q": _meta((rows, 1280, 128)),
        "w_gate_scale": _meta((rows, 1280, 8)),
        "w_up_q": _meta((rows, 1280, 128)),
        "w_up_scale": _meta((rows, 1280, 8)),
        "w_down_q": _meta((rows, 256, 640)),
        "w_down_scale": _meta((rows, 256, 40)),
        "w_shared_fc1_q": _meta((4, 2560, 3072)),
        "w_shared_fc1_scale": _meta((4, 2560, 96)),
        "w_shared_fc2_q": _meta((4, 3072, 1280)),
        "w_shared_fc2_scale": _meta((4, 3072, 40)),
    }


def _meta_full_layer_quant():
    meta_bf16 = {"dtype": torch.bfloat16, "device": "meta"}

    def _linear():
        return SimpleNamespace(
            weight=torch.empty(3072, 3072, **meta_bf16),
            bias=None,
            tp_group=SimpleNamespace(world_size=1),
        )

    def _shared(rows, cols, experts):
        return SimpleNamespace(
            weight=torch.empty(experts * rows, cols, **meta_bf16),
            bias=None,
            num_experts=experts,
        )

    return SimpleNamespace(
        split_linear=_linear(),
        merge_linear=_linear(),
        shared_expert_fc1=_shared(2560, 3072, 1),
        shared_expert_fc2=_shared(3072, 1280, 1),
        modality_specific_shared_expert_fc1=_shared(2560, 3072, 3),
        modality_specific_shared_expert_fc2=_shared(3072, 1280, 3),
    )


def _make_quant_layer(*, mode="offline", rows=24, with_buffers=True, with_bf16=False):
    """Minimal layer stub for the quantized adapter (meta tensors only)."""

    if with_bf16:
        w_gate = _meta((rows, 256, 1280), torch.bfloat16)
        w_up = _meta((rows, 256, 1280), torch.bfloat16)
        w_down = _meta((rows, 1280, 256), torch.bfloat16)
    else:
        w_gate = w_up = w_down = None
    layer = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=3072,
            num_heads=12,
            num_experts=rows // 12,
            top_k=1,
            expert_intermediate_size=1280,
            params_dtype=torch.bfloat16,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
            head_parallel_size=1,
        ),
        num_heads=12,
        num_experts=rows // 12,
        top_k=1,
        d_head=256,
        d_expert=1280,
        layer_id=5,
        weight_shard_enabled=False,
        W_gate=w_gate,
        W_up=w_up,
        W_down=w_down,
        gate=_meta((rows, 256), torch.float32),
        router=SimpleNamespace(
            expert_bias=_meta((rows,), torch.float32),
            expert_bias_ema=_meta((rows,), torch.float32),
        ),
        full_layer=_meta_full_layer_quant(),
        mhmoe_quant_mode=mode,
    )
    if with_buffers:
        for key, tensor in _meta_quant_buffers(rows).items():
            setattr(layer, adapter_mod.quant_buffer_name(key), tensor)
    layer.mhmoe_quant_config = _quant_spec_dict()
    layer.register_buffer = lambda name, tensor, persistent=False: setattr(layer, name, tensor)
    return layer


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(adapter_mod.FUSED_MHMOE_ENV, raising=False)
    monkeypatch.delenv("MAGI2_ROUTER_BIAS_SOURCE", raising=False)


# T6-UT-04: import stays free of mindiesd (lazy dependency).
def test_t6_ut_04_import_does_not_load_mindiesd():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('adapter_iso', r'{ADAPTER_PATH}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['adapter_iso'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'mindiesd' not in sys.modules, 'adapter import must stay lazy'\n"
        f"spec2 = importlib.util.spec_from_file_location('quant_iso', r'{QUANT_PATH}')\n"
        "mod2 = importlib.util.module_from_spec(spec2)\n"
        "sys.modules['quant_iso'] = mod2\n"
        "spec2.loader.exec_module(mod2)\n"
        "assert 'mindiesd' not in sys.modules, 'mhmoe_quant import must stay lazy'\n"
        "assert mod2.QUANT_FORMAT == 'magi2-pr1021-mixed-v1'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


# T6-UT-04: offline adapter maps quant buffers into prepare_mhmoe_weights kwargs.
def test_t6_ut_04_adapter_offline_quant_mapping_and_forward(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)
    layer = _make_quant_layer(mode="offline")
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    assert adapter.quant_config == layer.mhmoe_quant_config
    assert state["prepare_calls"] == []

    weights = adapter.weights
    assert len(state["prepare_calls"]) == 1
    prepared = state["prepare_calls"][0]
    assert prepared["head_parallel_size"] == 1

    # Routed weights are (weight, scale) uint8 pairs sharing the layer buffers.
    for name, weight_shape, scale_shape in (
        ("gate_weight", (24, 1280, 128), (24, 1280, 8)),
        ("up_weight", (24, 1280, 128), (24, 1280, 8)),
        ("down_weight", (24, 256, 640), (24, 256, 40)),
    ):
        part = prepared[name]
        assert isinstance(part, tuple) and len(part) == 2
        q, scale = part
        assert q.dtype == torch.uint8 and scale.dtype == torch.uint8
        assert tuple(q.shape) == weight_shape
        assert tuple(scale.shape) == scale_shape
    assert prepared["gate_weight"][0].untyped_storage()._cdata == (
        getattr(layer, adapter_mod.quant_buffer_name("w_gate_q")).untyped_storage()._cdata
    )

    shared = prepared["shared_expert"]
    assert isinstance(shared, tuple) and len(shared) == 4
    assert [tuple(t.shape) for t in shared] == [
        (1, 2560, 3072),
        (1, 3072, 1280),
        (1, 2560, 96),
        (1, 3072, 40),
    ]
    for part, key in zip(
        shared,
        ("w_shared_fc1_q", "w_shared_fc2_q", "w_shared_fc1_scale", "w_shared_fc2_scale"),
    ):
        assert part.dtype == torch.uint8
        assert part.storage_offset() == 0
        assert part.untyped_storage()._cdata == (
            getattr(layer, adapter_mod.quant_buffer_name(key)).untyped_storage()._cdata
        )

    modality = prepared["modality_expert"]
    assert isinstance(modality, tuple) and len(modality) == 4
    assert [tuple(t.shape) for t in modality] == [
        (3, 2560, 3072),
        (3, 3072, 1280),
        (3, 2560, 96),
        (3, 3072, 40),
    ]
    for part, key in zip(
        modality,
        ("w_shared_fc1_q", "w_shared_fc2_q", "w_shared_fc1_scale", "w_shared_fc2_scale"),
    ):
        assert part.storage_offset() > 0
        assert part.untyped_storage()._cdata == (
            getattr(layer, adapter_mod.quant_buffer_name(key)).untyped_storage()._cdata
        )

    x = torch.zeros(3, 3072, dtype=torch.bfloat16)
    out = adapter.forward_full(x, (3, 0, 0))
    assert out is not None and tuple(out.shape) == (3, 3072)
    hidden_states, passed_weights, kwargs = state["forward_calls"][0]
    assert hidden_states is x
    assert passed_weights is weights
    assert kwargs == {"modality_group_sizes": (3, 0, 0)}
    assert "quant_config" not in kwargs


def test_t6_ut_04_adapter_quant_errors_are_not_swallowed(monkeypatch):
    state = _install_fake_mindiesd(monkeypatch)

    # Missing requirement on shared/modality branch reaches config validation.
    layer = _make_quant_layer(mode="offline")
    bad = _quant_spec_dict()
    del bad["modality"]
    layer.mhmoe_quant_config = bad
    with pytest.raises(ValueError, match="missing branch"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    # Missing scale buffer fails instead of silently falling back to BF16.
    layer = _make_quant_layer(mode="offline", with_bf16=True)
    delattr(layer, adapter_mod.quant_buffer_name("w_down_scale"))
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    with pytest.raises(RuntimeError, match="missing"):
        adapter.weights

    # Bad buffer shape is rejected during mapping.
    layer = _make_quant_layer(mode="offline")
    setattr(
        layer,
        adapter_mod.quant_buffer_name("w_gate_scale"),
        _meta((24, 1280, 4)),
    )
    with pytest.raises(ValueError, match="shape must be"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    # Backend NotImplementedError with quant weights must not fall back to BF16.
    layer = _make_quant_layer(mode="offline")
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)

    def unavailable(*args, **kwargs):
        raise NotImplementedError("quantized backend missing")

    adapter._fused_entry = unavailable
    with pytest.raises(RuntimeError, match="refusing to fall back to BF16"):
        adapter.forward_full(torch.zeros(2, 3072, dtype=torch.bfloat16), (2, 0, 0))
    assert adapter._weights is not None
    assert len(state["prepare_calls"]) >= 1

    # Missing mindiesd raises ImportError, not a silent BF16 fallback.
    layer = _make_quant_layer(mode="offline")
    monkeypatch.setattr(adapter_mod, "_load_fused_mhmoe_entry", _ORIGINAL_LOAD_ENTRY)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    with pytest.raises(ImportError, match="MindIE-SD"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)


def test_t6_ut_04_adapter_online_quantizes_local_shard_lazily(monkeypatch):
    _install_fake_mindiesd(monkeypatch)
    layer = _make_quant_layer(mode="online", with_buffers=False, with_bf16=True)
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer)
    captured = {}

    def fake_quantize(
        w_gate,
        w_up,
        w_down,
        *,
        w_shared_fc1=None,
        w_shared_fc2=None,
        modality_group_sizes=None,
        shared_fc1_interleaved=True,
    ):
        captured.update(
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            w_shared_fc1=w_shared_fc1,
            w_shared_fc2=w_shared_fc2,
            modality_group_sizes=modality_group_sizes,
            shared_fc1_interleaved=shared_fc1_interleaved,
        )
        return _meta_quant_buffers(rows=24)

    monkeypatch.setattr(adapter_mod, "quantize_mhmoe_layer_weights", fake_quantize)
    adapter._ensure_online_quant_buffers(layer)
    assert captured["w_gate"] is layer.W_gate
    assert captured["w_up"] is layer.W_up
    assert captured["w_down"] is layer.W_down
    assert captured["shared_fc1_interleaved"] is True
    assert captured["modality_group_sizes"] == (0, 0, 0)
    assert tuple(captured["w_shared_fc1"].shape) == (4, 2560, 3072)
    assert tuple(captured["w_shared_fc2"].shape) == (4, 3072, 1280)
    for key in _meta_quant_buffers().keys():
        assert getattr(layer, adapter_mod.quant_buffer_name(key), None) is not None


# mhmoe_quant helper module: metadata, local quantizers, config validation.
def test_t6_mhmoe_quant_metadata_and_dropped_suffixes(tmp_path):
    module = quant_mod

    for suffix in (
        "block.layers.2.mlp.moe_mlp.W_gate",
        "block.layers.2.mlp.moe_mlp.W_up",
        "block.layers.2.mlp.moe_mlp.W_down",
        "block.layers.2.mlp.shared_expert_fc1.weight",
        "block.layers.2.mlp.shared_expert_fc2.weight",
        "block.layers.2.mlp.modality_specific_shared_expert_fc1.weight",
        "block.layers.2.mlp.modality_specific_shared_expert_fc2.weight",
    ):
        assert module.is_dropped_bf16_moe_weight(suffix)
    for kept in (
        "block.layers.0.mlp.gate_proj.weight",
        "block.layers.2.mlp.moe_mlp.gate",
        "block.layers.2.mlp.moe_mlp.router.expert_bias",
        "block.layers.2.mlp.split_linear.weight",
        "block.layers.2.mlp.moe_mlp.W_gate_extra",
    ):
        assert not module.is_dropped_bf16_moe_weight(kept)
    assert module.quant_buffer_name("w_gate_q") == "_mhmoe_quant_w_gate_q"
    with pytest.raises(KeyError):
        module.quant_buffer_name("bogus")
    assert module.layer_quant_path("/x", 2).as_posix() == "/x/pr1021_mixed/layer-02.safetensors"

    bad = tmp_path / "bad_meta"
    bad.mkdir()
    with pytest.raises(ValueError, match="missing"):
        module.load_conversion_meta(str(bad))
    (bad / "conversion.json").write_text(json.dumps({"format": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        module.load_conversion_meta(str(bad))
    (bad / "conversion.json").write_text(
        json.dumps({"format": module.QUANT_FORMAT, "experts": 3072, "layers": [2, 3]}),
        encoding="utf-8",
    )
    loaded = module.load_conversion_meta(str(bad))
    assert loaded["layers"] == [2, 3]
    with pytest.raises(ValueError, match="invalid routed row slice"):
        module.load_layer_quant_state(str(bad), 2, row_start=3000, row_count=384)
    with pytest.raises(ValueError, match="missing layer file"):
        module.load_layer_quant_state(str(bad), 2, row_start=0, row_count=384)


def test_t6_mhmoe_quant_config_validation():
    module = quant_mod
    cfg = _quant_spec_dict()
    validated = module.validate_mhmoe_quant_config(cfg)
    assert validated == cfg
    with pytest.raises(TypeError, match="mapping"):
        module.validate_mhmoe_quant_config(["bad"])
    missing = _quant_spec_dict()
    del missing["shared"]
    with pytest.raises(ValueError, match="missing branch"):
        module.validate_mhmoe_quant_config(missing)
    wrong_algo = _quant_spec_dict()
    wrong_algo["routed"]["algo"] = "w8a8_mxfp8"
    with pytest.raises(ValueError, match="algo"):
        module.validate_mhmoe_quant_config(wrong_algo)
    wrong_clip = _quant_spec_dict()
    wrong_clip["routed"]["clip"] = 6.0
    with pytest.raises(ValueError, match="clip"):
        module.validate_mhmoe_quant_config(wrong_clip)


def test_t6_mhmoe_quant_local_mxfp4_mxfp8():
    module = quant_mod
    torch.manual_seed(0)
    w4 = torch.randn(2, 64, dtype=torch.bfloat16)
    q4, s4 = module.quantize_mxfp4_tensor(w4)
    assert q4.shape == (2, 32) and q4.dtype == torch.uint8 and q4.is_contiguous()
    assert s4.shape == (2, 2) and s4.dtype == torch.uint8 and s4.is_contiguous()
    assert int(s4.min()) >= 1 and int(s4.max()) <= 253

    w8 = torch.randn(2, 64, dtype=torch.bfloat16)
    q8, s8 = module.quantize_mxfp8_tensor(w8)
    assert q8.shape == (2, 64) and q8.dtype == torch.uint8 and q8.is_contiguous()
    assert s8.shape == (2, 2) and s8.dtype == torch.uint8 and s8.is_contiguous()

    # Constant input must round-trip through the MX scales within one step.
    const = torch.ones(1, 32, dtype=torch.bfloat16)
    qc4, sc4 = module.quantize_mxfp4_tensor(const)
    fp4_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    scale = module._e8m0_to_f32(sc4.to(torch.int32))
    lo = (qc4.to(torch.int32) & 0x0F).to(torch.int64)
    hi = ((qc4.to(torch.int32) >> 4) & 0x0F).to(torch.int64)
    vals = torch.stack((fp4_lut[lo], fp4_lut[hi]), dim=-1).reshape(1, 32) * scale.repeat_interleave(32, dim=-1)
    assert torch.allclose(vals, torch.ones(1, 32), atol=0.5)
    qc8, sc8 = module.quantize_mxfp8_tensor(const)
    assert qc8.dtype == torch.uint8 and sc8.dtype == torch.uint8
    assert int(sc8.min()) >= 1 and int(sc8.max()) <= 253


def test_t6_mhmoe_quantize_layer_weights_shapes():
    module = quant_mod
    torch.manual_seed(1)
    gate = torch.randn(2, 32, 32, dtype=torch.bfloat16)
    up = torch.randn(2, 32, 32, dtype=torch.bfloat16)
    down = torch.randn(2, 32, 32, dtype=torch.bfloat16)
    fc1 = torch.randn(4, 64, 32, dtype=torch.bfloat16)
    fc2 = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    state = module.quantize_mhmoe_layer_weights(
        gate,
        up,
        down,
        w_shared_fc1=fc1,
        w_shared_fc2=fc2,
        modality_group_sizes=(0, 0, 0),
        shared_fc1_interleaved=True,
    )
    assert set(state) == set(module.STATE_KEYS)
    assert tuple(state["w_gate_q"].shape) == (2, 32, 16)
    assert tuple(state["w_gate_scale"].shape) == (2, 32, 1)
    assert tuple(state["w_down_q"].shape) == (2, 32, 16)
    assert tuple(state["w_shared_fc1_q"].shape) == (4, 64, 32)
    assert tuple(state["w_shared_fc1_scale"].shape) == (4, 64, 1)
    assert tuple(state["w_shared_fc2_q"].shape) == (4, 32, 32)
    assert tuple(state["w_shared_fc2_scale"].shape) == (4, 32, 1)
    flat = module.quantize_mhmoe_layer_weights(
        gate,
        up,
        down,
        w_shared_fc1=fc1,
        w_shared_fc2=fc2,
        modality_group_sizes=(0, 0, 0),
        shared_fc1_interleaved=False,
    )
    assert not torch.equal(flat["w_shared_fc1_q"], state["w_shared_fc1_q"])
    with pytest.raises(ValueError, match="modality_group_sizes"):
        module.quantize_mhmoe_layer_weights(
            gate,
            up,
            down,
            w_shared_fc1=fc1,
            w_shared_fc2=fc2,
            modality_group_sizes=None,
        )


# Pipeline config parsing / platform isolation / hard failures.
def test_t6_pipeline_quant_config_resolution(monkeypatch):
    import vllm_omni.diffusion.models.magi2.pipeline_magi2 as pipeline

    monkeypatch.setenv("VLLM_OMNI_MAGI2_MINDIE_FUSED_MHMOE", "1")
    for env_key in (
        "VLLM_OMNI_MAGI2_MHMOE_QUANT_MODE",
        "VLLM_OMNI_MAGI2_MHMOE_QUANT_ROOT",
    ):
        monkeypatch.delenv(env_key, raising=False)

    def _cfg(**kwargs):
        data = dict(
            mhmoe_quant_mode=None,
            mhmoe_quant_root=None,
            custom_pipeline_args={},
            additional_config={},
        )
        data.update(kwargs)
        return SimpleNamespace(**data)

    # Non-NPU platforms ignore the switches entirely (even illegal values).
    monkeypatch.setattr(
        pipeline, "current_omni_platform", SimpleNamespace(device_type="cuda", is_available=lambda: True)
    )
    assert pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="offline"), 4) == (None, None, None)
    assert pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="bogus"), 1) == (None, None, None)

    monkeypatch.setattr(
        pipeline, "current_omni_platform", SimpleNamespace(device_type="npu", is_available=lambda: True)
    )
    assert pipeline._resolve_mhmoe_quant_config(_cfg(), 4) == (None, None, None)
    assert pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode=" OFF "), 4) == (None, None, None)
    config, root, mode = pipeline._resolve_mhmoe_quant_config(
        _cfg(mhmoe_quant_mode="offline", mhmoe_quant_root="/mnt/realquant"), 4
    )
    assert root == "/mnt/realquant"
    assert mode == "offline"
    assert config == _quant_spec_dict()
    online, default_root, online_mode = pipeline._resolve_mhmoe_quant_config(
        _cfg(mhmoe_quant_mode="online"), 4
    )
    assert default_root is None
    assert online_mode == "online"
    assert online == config

    # Illegal combinations fail startup instead of downgrading to BF16.
    with pytest.raises(ValueError, match="mhmoe_quant_mode must be"):
        pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="fast"), 4)
    with pytest.raises(ValueError, match="mhmoe_quant_mode requires mhmoe_head_parallel_size > 1"):
        pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="online"), 1)
    with pytest.raises(ValueError, match="must be a string"):
        pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode=123), 4)
    with pytest.raises(ValueError, match="mhmoe_quant_root"):
        pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="online", mhmoe_quant_root=123), 4)
    monkeypatch.setenv("VLLM_OMNI_MAGI2_MINDIE_FUSED_MHMOE", "0")
    with pytest.raises(ValueError, match="fused MHMoE path"):
        pipeline._resolve_mhmoe_quant_config(_cfg(mhmoe_quant_mode="offline"), 4)


def test_t6_transformer_quant_config_and_drop_helpers():
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import (
        Magi2MultiHeadMoELayer,
        Magi2PreviewTransformer,
    )

    # Build the minimal block/moe structure used by the T6 helpers without
    # allocating the full 40-layer Preview transformer.
    model = Magi2PreviewTransformer.__new__(Magi2PreviewTransformer)
    torch.nn.Module.__init__(model)
    with torch.device("meta"):
        moe = torch.nn.Module()
        moe.register_parameter(
            "W_gate", torch.nn.Parameter(torch.empty(2, 256, 1280, dtype=torch.bfloat16))
        )
        moe.register_parameter(
            "W_up", torch.nn.Parameter(torch.empty(2, 256, 1280, dtype=torch.bfloat16))
        )
        moe.register_parameter(
            "W_down", torch.nn.Parameter(torch.empty(2, 1280, 256, dtype=torch.bfloat16))
        )
        shared = torch.nn.Module()
        shared.register_parameter(
            "weight", torch.nn.Parameter(torch.empty(2560, 3072, dtype=torch.bfloat16))
        )
        full = Magi2MultiHeadMoELayer.__new__(Magi2MultiHeadMoELayer)
        torch.nn.Module.__init__(full)
        full.moe_mlp = moe
        full.shared_expert_fc1 = shared
        full.shared_expert_fc2 = None
        full.modality_specific_shared_expert_fc1 = None
        full.modality_specific_shared_expert_fc2 = None
        block = torch.nn.Module()
        block.layers = torch.nn.ModuleList([torch.nn.Module()])
        block.layers[0].mlp = full
        model.block = block
        model._mhmoe_quant_config = None

    with pytest.raises(TypeError):
        model.set_mhmoe_quant_config(["bad"])
    cfg = _quant_spec_dict()
    model.set_mhmoe_quant_config(cfg)
    assert model._mhmoe_quant_config == cfg
    assert moe.mhmoe_quant_config == cfg
    model.set_mhmoe_quant_config(None)
    assert getattr(moe, "mhmoe_quant_config", "missing") is None

    model.set_mhmoe_quant_config(cfg)
    model.drop_bf16_moe_weights_for_quant()
    names = {name for name, _ in model.named_parameters()}
    assert not any(name.endswith(("W_gate", "W_up", "W_down")) for name in names)
    assert "block.layers.0.mlp.shared_expert_fc1.weight" not in names
    assert moe.W_gate is None and moe.W_up is None and moe.W_down is None

    # Offline loader helpers require the config/mode to be set explicitly.
    model._mhmoe_quant_config = None
    with pytest.raises(RuntimeError, match="set_mhmoe_quant_config"):
        model.load_mhmoe_quant_weights("/tmp/does-not-exist")
    with pytest.raises(RuntimeError, match="set_mhmoe_quant_config"):
        model.prepare_mhmoe_online_quant()
    model._mhmoe_quant_config = cfg
    model._mhmoe_quant_mode = "online"
    with pytest.raises(ValueError, match="requires offline quant mode"):
        model.load_mhmoe_quant_weights("/tmp/does-not-exist")
    model._mhmoe_quant_mode = "offline"
    with pytest.raises(ValueError, match="requires online quant mode"):
        model.prepare_mhmoe_online_quant()
