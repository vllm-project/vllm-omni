# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for transformer quant-config auto-detection.

The loader path at pipeline_wan2_2.py carries two quantization contracts:

  create_transformer_from_config (~L137)
    - Reads quantization_config from config.json (injected by the merge scripts)
    - Auto-detects the quant method when no CLI quant_config is provided
    - Rejects method mismatches (CLI vs disk)
    - Upgrades online → offline when disk marks is_checkpoint_*_serialized=True
    - Rebuilds when the active ignored_layers differs from the disk value

  Wan22Pipeline._create_transformer (~L456)
    - Passes od_config.quantization_config (set by CLI or externally) to
      create_transformer_from_config for each transformer independently.
    - When od_config.quantization_config is None, each transformer auto-detects
      from its own config.json; od_config is NOT modified by this call.

All tests are pure-CPU and do not load model weights.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 as wan22_module
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import create_transformer_from_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

# Minimum config that create_transformer_from_config accepts without raising.
_MIN_CFG: dict = {"patch_size": [1, 2, 2]}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fake_transformer():
    """Return (FakeTransformer class, captured list).

    Each _FakeTransformer.__init__ call appends its **kwargs to captured,
    letting tests inspect what quant_config was passed per transformer.
    """
    captured: list[dict] = []

    class _FakeTransformer:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    return _FakeTransformer, captured


class _FakePipeline:
    """Minimal stand-in exposing only what _create_transformer needs from self."""

    def __init__(self, od_config: SimpleNamespace) -> None:
        self.od_config = od_config

    # Bind the real unbound method so the tests exercise production code.
    _create_transformer = wan22_module.Wan22Pipeline._create_transformer


# ---------------------------------------------------------------------------
# create_transformer_from_config — auto-detection
# ---------------------------------------------------------------------------


def test_create_transformer_detects_mxfp8_serialized_from_config_json(monkeypatch):
    """When config.json carries MXFP8 quant and no CLI quant_config is provided,
    the transformer must receive a DiffusionMXFP8Config with serialized=True."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp8",
            "is_checkpoint_mxfp8_serialized": True,
        },
    }
    create_transformer_from_config(config)

    qc = captured[0].get("quant_config")
    assert isinstance(qc, DiffusionMXFP8Config)
    assert qc.is_checkpoint_mxfp8_serialized is True


def test_create_transformer_detects_mxfp4_dualscale_from_config_json(monkeypatch):
    """config.json with mxfp4_dualscale + ignored_layers must produce
    a DiffusionMXFP4DualScaleMixedConfig with the correct ignored_layers and
    serialized flag."""
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4DualScaleMixedConfig

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp4_dualscale",
            "ignored_layers": ["blocks.0.attn1.to_q", "blocks.0.attn1.to_k"],
            "is_checkpoint_serialized": True,
        },
    }
    create_transformer_from_config(config)

    qc = captured[0].get("quant_config")
    assert isinstance(qc, DiffusionMXFP4DualScaleMixedConfig)
    assert set(qc.ignored_layers) == {"blocks.0.attn1.to_q", "blocks.0.attn1.to_k"}
    assert qc.is_checkpoint_serialized is True


def test_create_transformer_without_quantization_config_passes_no_quant(monkeypatch):
    """A plain BF16 config.json (no quantization_config key) must result in no
    quant_config being passed to WanTransformer3DModel."""
    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    create_transformer_from_config(_MIN_CFG)

    assert "quant_config" not in captured[0]


# ---------------------------------------------------------------------------
# create_transformer_from_config — method-mismatch guard
# ---------------------------------------------------------------------------


def test_create_transformer_rejects_method_mismatch(monkeypatch):
    """Passing a CLI quant_config whose get_name() differs from the config.json
    quant_method must raise ValueError immediately (prevents silent weight corruption).

    fp8 (vLLM built-in, get_name()=='fp8') vs disk 'mxfp8' triggers the guard.
    These are distinct methods; using the same method for both would not trigger it.
    """
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    FakeTransformer, _ = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    fp8_cli = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic")
    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp8",
            "is_checkpoint_mxfp8_serialized": True,
        },
    }
    with pytest.raises(ValueError, match="quant_method"):
        create_transformer_from_config(config, quant_config=fp8_cli)


# ---------------------------------------------------------------------------
# create_transformer_from_config — online → offline upgrade
# ---------------------------------------------------------------------------


def test_create_transformer_upgrades_to_serialized_when_disk_marks_it(monkeypatch):
    """CLI passes online (is_checkpoint_mxfp8_serialized=False) but config.json
    marks is_checkpoint_mxfp8_serialized=True → must switch to offline (serialized)
    so that pre-quantized FP8 tensors are loaded correctly."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    online_cli = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False)
    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp8",
            "is_checkpoint_mxfp8_serialized": True,
        },
    }
    create_transformer_from_config(config, quant_config=online_cli)

    qc = captured[0].get("quant_config")
    assert isinstance(qc, DiffusionMXFP8Config)
    assert qc.is_checkpoint_mxfp8_serialized is True


# ---------------------------------------------------------------------------
# create_transformer_from_config — ignored_layers rebuild
# ---------------------------------------------------------------------------


def test_create_transformer_rebuilds_when_ignored_layers_differ(monkeypatch):
    """When the active quant_config has different ignored_layers than config.json,
    the config must be rebuilt from disk so per-layer BF16 routing is authoritative
    for this specific transformer."""
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4DualScaleMixedConfig

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    stale = DiffusionMXFP4DualScaleMixedConfig(
        is_checkpoint_serialized=True,
        ignored_layers=["blocks.0.attn1.to_q"],
    )
    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp4_dualscale",
            "ignored_layers": ["blocks.0.attn1.to_q", "blocks.1.attn1.to_q"],
            "is_checkpoint_serialized": True,
        },
    }
    create_transformer_from_config(config, quant_config=stale)

    qc = captured[0].get("quant_config")
    assert isinstance(qc, DiffusionMXFP4DualScaleMixedConfig)
    assert set(qc.ignored_layers) == {"blocks.0.attn1.to_q", "blocks.1.attn1.to_q"}


def test_create_transformer_does_not_rebuild_when_ignored_layers_match(monkeypatch):
    """When the active quant_config already has the same ignored_layers,
    the same instance must be passed through unchanged (no unnecessary rebuild)."""
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4DualScaleMixedConfig

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    matching = DiffusionMXFP4DualScaleMixedConfig(
        is_checkpoint_serialized=True,
        ignored_layers=["blocks.0.attn1.to_q"],
    )
    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp4_dualscale",
            "ignored_layers": ["blocks.0.attn1.to_q"],
            "is_checkpoint_serialized": True,
        },
    }
    create_transformer_from_config(config, quant_config=matching)

    assert captured[0].get("quant_config") is matching


# ---------------------------------------------------------------------------
# Wan22Pipeline._create_transformer — od_config passthrough
# ---------------------------------------------------------------------------


def test_pipeline_create_transformer_auto_detects_from_config_json(monkeypatch):
    """When od_config.quantization_config is None, _create_transformer must
    auto-detect the quant method from config.json and pass it to the transformer.
    od_config itself must remain unchanged (None)."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    od_config = SimpleNamespace(quantization_config=None)
    pipeline = _FakePipeline(od_config)

    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp8",
            "is_checkpoint_mxfp8_serialized": True,
        },
    }
    pipeline._create_transformer(config)

    qc = captured[0].get("quant_config")
    assert isinstance(qc, DiffusionMXFP8Config)
    assert qc.is_checkpoint_mxfp8_serialized is True
    # od_config must NOT be modified — each transformer auto-detects independently.
    assert od_config.quantization_config is None


def test_pipeline_create_transformer_does_not_overwrite_existing_od_config(monkeypatch):
    """If od_config.quantization_config is already set (e.g. via CLI), _create_transformer
    must pass it through to the transformer unchanged and leave od_config unmodified."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    FakeTransformer, _ = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    existing = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True)
    od_config = SimpleNamespace(quantization_config=existing)
    pipeline = _FakePipeline(od_config)

    config = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp8",
            "is_checkpoint_mxfp8_serialized": True,
        },
    }
    pipeline._create_transformer(config)

    assert od_config.quantization_config is existing


# ---------------------------------------------------------------------------
# Wan22Pipeline._create_transformer — cascade contracts
# ---------------------------------------------------------------------------


def test_pipeline_cascade_both_transformers_get_mxfp8_serialized_config(monkeypatch):
    """Cascade model (transformer + transformer_2) with MXFP8 checkpoint:
    - Each transformer auto-detects from its own config.json independently.
    Both must receive is_checkpoint_mxfp8_serialized=True."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    od_config = SimpleNamespace(quantization_config=None)
    pipeline = _FakePipeline(od_config)

    mxfp8_qc = {"quant_method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}
    pipeline._create_transformer({**_MIN_CFG, "quantization_config": mxfp8_qc})
    pipeline._create_transformer({**_MIN_CFG, "quantization_config": mxfp8_qc})

    assert len(captured) == 2
    for i, kwargs in enumerate(captured):
        qc = kwargs.get("quant_config")
        assert isinstance(qc, DiffusionMXFP8Config), f"transformer[{i}]: expected DiffusionMXFP8Config, got {type(qc)}"
        assert qc.is_checkpoint_mxfp8_serialized is True, f"transformer[{i}]: expected serialized=True"


def test_pipeline_cascade_mxfp4_dualscale_each_transformer_gets_correct_ignored_layers(monkeypatch):
    """Cascade with mxfp4_dualscale where transformer and transformer_2 have
    different ignored_layers in their config.json.

    Expected outcome:
      transformer   → ignored_layers=["blocks.0.attn1.to_q"]  (auto-detected from its config.json)
      transformer_2 → ignored_layers=["blocks.0.attn1.to_q", "blocks.1.attn1.to_q"]
                      (auto-detected from its own config.json independently)
      od_config     → quantization_config remains None (not modified by _create_transformer)
    """
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4DualScaleMixedConfig

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)

    od_config = SimpleNamespace(quantization_config=None)
    pipeline = _FakePipeline(od_config)

    cfg1 = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp4_dualscale",
            "ignored_layers": ["blocks.0.attn1.to_q"],
            "is_checkpoint_serialized": True,
        },
    }
    cfg2 = {
        **_MIN_CFG,
        "quantization_config": {
            "quant_method": "mxfp4_dualscale",
            "ignored_layers": ["blocks.0.attn1.to_q", "blocks.1.attn1.to_q"],
            "is_checkpoint_serialized": True,
        },
    }

    pipeline._create_transformer(cfg1)
    pipeline._create_transformer(cfg2)

    assert len(captured) == 2
    qc1 = captured[0].get("quant_config")
    qc2 = captured[1].get("quant_config")

    assert isinstance(qc1, DiffusionMXFP4DualScaleMixedConfig)
    assert isinstance(qc2, DiffusionMXFP4DualScaleMixedConfig)
    assert set(qc1.ignored_layers) == {"blocks.0.attn1.to_q"}, f"transformer expected 1 layer, got {qc1.ignored_layers}"
    assert set(qc2.ignored_layers) == {
        "blocks.0.attn1.to_q",
        "blocks.1.attn1.to_q",
    }, f"transformer_2 expected 2 layers, got {qc2.ignored_layers}"

    # od_config must remain unchanged — _create_transformer does not modify it.
    assert od_config.quantization_config is None


def _construct_quantized_pipeline(pipeline_kind, active, disk_quant_config, tmp_path, monkeypatch):
    import json

    import torch

    import vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v as i2v_module
    import vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_vace as vace_module

    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_npu", lambda: True)
    for component in ("transformer", "transformer_2"):
        directory = tmp_path / component
        directory.mkdir()
        config = dict(_MIN_CFG)
        expert_quant_config = (
            disk_quant_config[0 if component == "transformer" else 1]
            if isinstance(disk_quant_config, tuple)
            else disk_quant_config
        )
        if expert_quant_config is not None:
            config["quantization_config"] = expert_quant_config
        (directory / "config.json").write_text(json.dumps(config))
    (tmp_path / "model_index.json").write_text(json.dumps({"transformer_2": ["diffusers", "WanTransformer3DModel"]}))

    class FakeComponent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=8)

    class FakeTransformer(FakeComponent):
        def __init__(self, quant_config=None, **kwargs):
            super().__init__()
            self.received_quant_config = quant_config

    for module in (wan22_module, i2v_module):
        monkeypatch.setattr(module, "get_local_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(module, "prefetch_subfolders", lambda *args, **kwargs: None)
        monkeypatch.setattr(module, "from_pretrained_with_prefetch", lambda *args, **kwargs: FakeComponent())
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)
    monkeypatch.setattr(wan22_module, "load_wan_vae_scale_factors", lambda *args: (4, 8))
    monkeypatch.setattr(vace_module, "WanVACETransformer3DModel", FakeTransformer)
    pipeline_cls = {
        "t2v": wan22_module.Wan22Pipeline,
        "i2v": i2v_module.Wan22I2VPipeline,
        "vace": vace_module.Wan22VACEPipeline,
    }[pipeline_kind]
    monkeypatch.setattr(pipeline_cls, "setup_diffusion_pipeline_profiler", lambda *args, **kwargs: None)
    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name=pipeline_cls.__name__,
        dtype=torch.bfloat16,
        quantization_config=active,
        boundary_ratio=0.875,
        flow_shift=12.0,
        enable_diffusion_pipeline_profiler=False,
    )
    od_config.enrich_config()
    pipeline = pipeline_cls(od_config=od_config)
    return pipeline


@pytest.mark.parametrize("pipeline_kind", ["t2v", "i2v", "vace"])
@pytest.mark.parametrize("method, flag", [("mxfp4", "is_checkpoint_mxfp4_serialized")])
@pytest.mark.parametrize("offline", [False, True])
def test_pipeline_constructor_routes_each_expert_quantization(
    pipeline_kind, method, flag, offline, tmp_path, monkeypatch, mocker
):
    """Run the actual pipeline constructors, expert factories and quant-method dispatch."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    from vllm_omni.quantization import build_quant_config

    active = build_quant_config(
        {
            "transformer": {
                "method": method,
                "w4a8_fallback_layers": ["blocks.10.attn1.to_qkv"],
                "w4a8_fallback_steps": [0, 1],
            },
            "transformer_2": {
                "method": method,
                "w4a8_fallback_layers": ["blocks.11.attn1.to_qkv"],
                "w4a8_fallback_steps": [],
            },
        }
    )
    disk_quant_config = None
    if offline:
        disk_quant_config = {
            "quant_method": method,
            flag: True,
            "ignored_layers": ["blocks.12.ffn.net_2"],
            "w4a8_fallback_layers": ["blocks.9.attn1.to_qkv"],
            "w4a8_fallback_steps": [9],
        }
    pipeline = _construct_quantized_pipeline(pipeline_kind, active, disk_quant_config, tmp_path, monkeypatch)
    for index, transformer in enumerate((pipeline.transformer, pipeline.transformer_2)):
        received = transformer.received_quant_config
        assert received.get_name() == method
        assert getattr(received, flag) == offline
        assert received.w4a8_fallback_steps == ([0, 1] if index == 0 else [])
        selected = f"blocks.{10 + index}.attn1.to_qkv"
        other = f"blocks.{11 - index}.attn1.to_qkv"
        assert received.w4a8_fallback_layers == [selected]
        assert received.get_quant_method(mocker.Mock(spec=LinearBase), selected).is_w4a8_fallback_layer
        assert not received.get_quant_method(mocker.Mock(spec=LinearBase), other).is_w4a8_fallback_layer
        if offline:
            assert isinstance(
                received.get_quant_method(mocker.Mock(spec=LinearBase), "blocks.12.ffn.net_2"), UnquantizedLinearMethod
            )
    assert pipeline.od_config.quantization_config is active


@pytest.mark.parametrize("explicit_none", [False, True])
def test_pipeline_disabled_component_requires_unquantized_checkpoint(explicit_none, monkeypatch):
    from vllm_omni.quantization import build_quant_config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)
    components = {"transformer": {"method": "mxfp4"}, "transformer_2": None} if explicit_none else {"vae": None}
    active = build_quant_config(components)
    pipeline = _FakePipeline(OmniDiffusionConfig(model="", quantization_config=active))
    pipeline._create_transformer(_MIN_CFG, component="transformer_2")
    assert captured[-1].get("quant_config") is None
    with pytest.raises(ValueError, match="disabled for component 'transformer_2'"):
        pipeline._create_transformer(
            {**_MIN_CFG, "quantization_config": {"quant_method": "mxfp4", "is_checkpoint_mxfp4_serialized": True}},
            component="transformer_2",
        )


def test_pipeline_component_default_reaches_expert_factory(monkeypatch):
    from vllm_omni.quantization import build_quant_config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)
    active = build_quant_config({"default": {"method": "mxfp4", "w4a8_fallback_layers": ["blocks.10.attn1.to_qkv"]}})
    pipeline = _FakePipeline(OmniDiffusionConfig(model="", quantization_config=active))
    pipeline._create_transformer(_MIN_CFG, component="transformer_2")
    assert captured[-1]["quant_config"] is active.default_config


@pytest.mark.parametrize("pipeline_kind", ["t2v", "i2v", "vace"])
@pytest.mark.parametrize(
    "configured_expert, with_default",
    [
        ("transformer", False),
        ("transformer", True),
        ("transformer_2", False),
        ("transformer_2", True),
    ],
)
def test_pipeline_partial_expert_config_does_not_match_sibling(
    pipeline_kind, configured_expert, with_default, tmp_path, monkeypatch
):
    from vllm_omni.quantization import build_quant_config

    component_spec = {
        configured_expert: {"method": "mxfp4", "w4a8_fallback_layers": ["blocks.10.attn1.to_qkv"]},
    }
    if with_default:
        component_spec["default"] = {"method": "mxfp4", "w4a8_fallback_layers": ["blocks.11.attn1.to_qkv"]}
    active = build_quant_config(component_spec)
    pipeline = _construct_quantized_pipeline(pipeline_kind, active, None, tmp_path, monkeypatch)
    sibling = "transformer_2" if configured_expert == "transformer" else "transformer"
    selected = getattr(pipeline, configured_expert).received_quant_config
    other = getattr(pipeline, sibling).received_quant_config
    assert selected is active.component_configs[configured_expert]
    assert other is active.default_config
    if with_default:
        assert other.w4a8_fallback_layers == ["blocks.11.attn1.to_qkv"]
    else:
        assert other is None


@pytest.mark.parametrize("pipeline_kind", ["t2v", "i2v", "vace"])
@pytest.mark.parametrize("different_ignored_layers", [False, True])
def test_enriched_auto_quantization_preserves_each_expert_policy(
    pipeline_kind, different_ignored_layers, tmp_path, monkeypatch
):
    """Startup auto-detection must not turn the first expert into a user override."""
    high = {
        "quant_method": "mxfp4",
        "is_checkpoint_mxfp4_serialized": True,
        "ignored_layers": ["blocks.0.ffn.net_2"],
        "w4a8_fallback_steps": [],
        "w4a8_fallback_layers": [],
        "mxfp4_scale_alg": 0,
        "require_smooth_scale": False,
    }
    low = {
        **high,
        "ignored_layers": ["blocks.1.ffn.net_2"] if different_ignored_layers else high["ignored_layers"],
        "w4a8_fallback_steps": [37],
        "w4a8_fallback_layers": ["blocks.11.attn1.to_qkv"],
        "mxfp4_scale_alg": 2,
        "require_smooth_scale": True,
    }
    pipeline = _construct_quantized_pipeline(pipeline_kind, None, (high, low), tmp_path, monkeypatch)
    assert pipeline.od_config.quantization_config is not None  # enrich_config really detected the first expert.
    for transformer, expected in [(pipeline.transformer, high), (pipeline.transformer_2, low)]:
        config = transformer.received_quant_config
        for policy in (
            "ignored_layers",
            "w4a8_fallback_steps",
            "w4a8_fallback_layers",
            "mxfp4_scale_alg",
            "require_smooth_scale",
        ):
            assert getattr(config, policy) == expected[policy], policy


@pytest.mark.parametrize("component", ["transformer", "transformer_2"])
@pytest.mark.parametrize("serialized", [False, True])
def test_wan_preserves_c7_recipe_and_rejects_serialized_conflicts(monkeypatch, component, serialized):
    from vllm_omni.quantization import build_quant_config

    FakeTransformer, captured = _make_fake_transformer()
    monkeypatch.setattr(wan22_module, "WanTransformer3DModel", FakeTransformer)
    active = build_quant_config({component: {"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}, "default": None})
    disk: dict[str, object] = {"quant_method": "mxfp4", "ignored_layers": ["proj_out"]}
    if serialized:
        disk["is_checkpoint_mxfp4_serialized"] = True
        with pytest.raises(ValueError, match="native C7 requires floating weights"):
            create_transformer_from_config({**_MIN_CFG, "quantization_config": disk}, active, component=component)
        assert not captured
    else:
        create_transformer_from_config({**_MIN_CFG, "quantization_config": disk}, active, component=component)
        resolved = captured[0]["quant_config"]
        assert resolved.mxfp4_recipe == "mxfp4_c7"
        assert resolved.ignored_layers == ["proj_out"]
    assert active.component_configs[component].mxfp4_recipe == "mxfp4_c7"
    assert active.component_configs[component].ignored_layers == []
