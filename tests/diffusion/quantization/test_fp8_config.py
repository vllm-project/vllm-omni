# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the unified quantization framework."""

import pytest
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_serialized_per_channel_fp8_reuses_upstream_kernel_and_limits_scope():
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config, resolve
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym, kFp8StaticChannelSym

    from vllm_omni.quantization import build_quant_config

    metadata = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_scheme": "per_channel",
        "activation_scheme": "dynamic_per_token",
        "quantized_modules": r"blocks\.\d+\.proj\.weight",
    }
    config = build_quant_config(metadata)
    assert isinstance(config, ModelOptFp8Config)
    spec, _, _ = resolve(config.quant_method, config, "blocks.0.proj")
    assert spec.weight == kFp8StaticChannelSym
    assert spec.activation == kFp8DynamicTokenSym
    assert config.is_checkpoint_fp8_serialized
    assert config.get_name() == "fp8"
    assert not config.is_layer_excluded("blocks.0.proj")
    assert config.is_layer_excluded("blocks.0.norm")
    assert config.is_layer_excluded("text_encoder.proj")
    with pytest.raises(ValueError, match="activation_scheme"):
        build_quant_config(metadata | {"activation_scheme": "static"})


def test_build_quant_config_fp8():
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8")
    assert config is not None
    assert config.get_name() == "fp8"
    assert config.activation_scheme == "dynamic"
    assert not config.is_checkpoint_fp8_serialized


def test_build_quant_config_fp8_uses_native_online_quantization():
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym

    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8", ignored_layers=["proj_out"])
    assert isinstance(config, OnlineQuantizationConfig)
    assert config.args.linear.weight == kFp8StaticTensorSym
    assert config.args.moe.weight == kFp8StaticTensorSym
    assert config.ignored_layers == ["proj_out"]


def _online_linear_cls():
    """A linear class the online configs resolve a method for, with no weights to allocate.

    Instances come from ``cls.__new__(cls)``: constructing a method needs an active
    vLLM config, and a skipped layer must return before resolution reaches one.
    """
    from vllm.model_executor.layers.linear import LinearBase

    class _Linear(LinearBase):
        pass

    return _Linear


def test_online_fp8_ignored_layers_default_match_mode_is_exact():
    """`ignored_layers` entries name a full layer prefix, so a short module name covers no block."""
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8", ignored_layers=["img_mlp"])
    assert config.ignored_layers_match_mode == "exact"
    resolved = config.resolve_quant_method_cls(_online_linear_cls(), "transformer_blocks.0.img_mlp.net.0.proj")
    assert resolved is not None


def test_online_fp8_substring_match_mode_covers_short_names():
    """A pipeline that documents short names as patterns raises the mode to cover every block."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8", ignored_layers=["img_mlp"])
    config.ignored_layers_match_mode = "substring"
    linear_cls = _online_linear_cls()

    method = config.get_quant_method(linear_cls.__new__(linear_cls), "transformer_blocks.0.img_mlp.net.0.proj")
    assert isinstance(method, UnquantizedLinearMethod)
    assert config.resolve_quant_method_cls(linear_cls, "transformer_blocks.0.attn.to_qkv") is not None


def test_online_fp8_substring_match_mode_covers_text_encoder_subtrees():
    """Qwen-Image-2.1 keeps the Qwen3-VL vision tower and the unused LM head out of FP8 this way."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8", ignored_layers=["model.visual", "lm_head"])
    config.ignored_layers_match_mode = "substring"
    linear_cls = _online_linear_cls()
    layer = linear_cls.__new__(linear_cls)

    assert isinstance(config.get_quant_method(layer, "model.visual.blocks.0.mlp.linear_fc1"), UnquantizedLinearMethod)
    assert isinstance(config.get_quant_method(layer, "lm_head"), UnquantizedLinearMethod)


def test_online_fp8_rocm_keeps_non_aligned_local_linear_dimensions_unquantized(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    import vllm_omni.quantization.fp8_config as fp8_config_module
    from vllm_omni.quantization import build_quant_config

    class _RocmPlatform:
        @staticmethod
        def is_rocm() -> bool:
            return True

    monkeypatch.setattr(fp8_config_module, "current_platform", _RocmPlatform())
    config = build_quant_config("fp8")
    linear_cls = _online_linear_cls()
    layer = linear_cls.__new__(linear_cls)
    layer.input_size = 2520
    layer.input_size_per_partition = 2520
    layer.output_size = 10240
    layer.output_size_per_partition = 10240

    method = config.get_quant_method(layer, "gen_transformer.context_refiner.0.attn.to_q")

    assert isinstance(method, UnquantizedLinearMethod)
    assert config._reported_rocm_alignment_fallback

    layer.input_size = 2528
    layer.input_size_per_partition = 2528
    layer.output_size = 2520
    layer.output_size_per_partition = 2520
    assert config._requires_rocm_alignment_fallback(layer)

    layer.output_size = 2528
    layer.output_size_per_partition = 2528
    assert not config._requires_rocm_alignment_fallback(layer)


def test_build_quant_config_upstream_online_fp8_shorthand():
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym

    from vllm_omni.quantization import build_quant_config

    config = build_quant_config("fp8_per_tensor", ignore=["proj_out"])
    assert isinstance(config, OnlineQuantizationConfig)
    assert config.args.linear.weight == kFp8StaticTensorSym
    assert config.ignored_layers == ["proj_out"]


def test_online_fp8_rejects_static_activation():
    from vllm_omni.quantization import build_quant_config

    with pytest.raises(ValueError, match="activation_scheme='dynamic'"):
        build_quant_config("fp8", activation_scheme="static")


def test_build_online_quant_config_preserves_explicit_native_args():
    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    from vllm_omni.quantization import build_quant_config

    args = QuantizationConfigArgs(linear=QuantSpec(weight="fp8_per_tensor_static"), ignore=["proj_out"])
    config = build_quant_config("online", args=args)
    assert isinstance(config, OnlineQuantizationConfig)
    assert config.args is args
    assert config.ignored_layers == ["proj_out"]


def test_build_online_quant_config_requires_args():
    from vllm_omni.quantization import build_quant_config

    with pytest.raises(ValueError, match="requires quantization config arguments"):
        build_quant_config("online")


def test_serialized_checkpoint_replaces_online_fp8_config():
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_omni.quantization import build_quant_config
    from vllm_omni.quantization.factory import resolve_quant_config_from_disk

    config = resolve_quant_config_from_disk(
        build_quant_config("fp8"),
        {"quant_method": "fp8", "is_checkpoint_fp8_serialized": True, "activation_scheme": "static"},
    )
    assert isinstance(config, Fp8Config)
    assert config.is_checkpoint_fp8_serialized
    assert config.activation_scheme == "static"


def test_build_quant_config_none():
    from vllm_omni.quantization import build_quant_config

    assert build_quant_config(None) is None


def test_build_quant_config_none_string():
    from vllm_omni.quantization import build_quant_config

    assert build_quant_config("none") is None


def test_build_quant_config_invalid():
    from vllm_omni.quantization import build_quant_config

    with pytest.raises(ValueError, match="Unknown quantization method"):
        build_quant_config("invalid_method")


def test_build_quant_config_dict():
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"method": "fp8", "is_checkpoint_fp8_serialized": True, "activation_scheme": "static"})
    assert config is not None
    assert config.get_name() == "fp8"
    assert config.activation_scheme == "static"


def test_build_quant_config_dict_not_mutated():
    from vllm_omni.quantization import build_quant_config

    original = {"method": "fp8", "is_checkpoint_fp8_serialized": True, "activation_scheme": "static"}
    copy = original.copy()
    build_quant_config(original)
    assert original == copy


def test_build_quant_config_modelopt_fp8_config_json():
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    from vllm_omni.quantization import build_quant_config

    config = build_quant_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "ignore": ["proj_out"],
            "producer": {"name": "modelopt"},
        }
    )

    assert isinstance(config, ModelOptFp8Config)
    assert config.get_name() == "modelopt"
    assert config.is_checkpoint_fp8_serialized


def test_build_quant_config_per_component():
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    config = build_quant_config(
        {
            "transformer": {"method": "fp8"},
            "vae": None,
        }
    )
    assert isinstance(config, ComponentQuantizationConfig)
    assert config.component_configs["transformer"].get_name() == "fp8"
    assert config.component_configs["vae"] is None


def test_build_quant_config_per_component_string():
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    config = build_quant_config({"transformer": "fp8", "vae": None})
    assert isinstance(config, ComponentQuantizationConfig)
    assert config.component_configs["transformer"].get_name() == "fp8"


@pytest.mark.parametrize("none_value", ["none", "None", "NONE"])
def test_build_quant_config_per_component_none_string(none_value):
    """A "none" string component means unquantized, like build_quant_config("none")."""
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    config = build_quant_config({"transformer": {"method": "fp8"}, "vae": none_value})
    assert isinstance(config, ComponentQuantizationConfig)
    assert config.component_configs["transformer"].get_name() == "fp8"
    assert config.component_configs["vae"] is None


def test_build_quant_config_per_component_inner_dict_not_mutated():
    """Inner component dicts should not be mutated by build_quant_config."""
    from vllm_omni.quantization import build_quant_config

    inner = {"method": "fp8", "is_checkpoint_fp8_serialized": True, "activation_scheme": "static"}
    original = inner.copy()
    build_quant_config({"transformer": inner, "vae": None})
    assert inner == original


def test_flat_dict_not_misdetected_as_per_component():
    """A flat config like {"activation_scheme": "static"} must NOT be treated
    as a per-component dict — it should raise ValueError for missing 'method'."""
    from vllm_omni.quantization import build_quant_config

    with pytest.raises(ValueError, match="must have a 'method' or 'quant_method' key"):
        build_quant_config({"activation_scheme": "static"})


def test_build_quant_config_passthrough():
    from vllm_omni.quantization import build_quant_config
    from vllm_omni.quantization.fp8_config import DiffusionFp8Config

    fp8 = DiffusionFp8Config()
    assert build_quant_config(fp8) is fp8


@pytest.mark.parametrize("prefix", ["transformer", "transformer."])
def test_component_config_routing(prefix):
    from vllm_omni.quantization import ComponentQuantizationConfig
    from vllm_omni.quantization.fp8_config import DiffusionFp8Config

    fp8 = DiffusionFp8Config()
    config = ComponentQuantizationConfig(
        component_configs={prefix: fp8, "vae": None},
    )

    assert config.get_name() == "component"
    assert config.resolve("transformer.blocks.0.attn") is fp8
    assert config.resolve("vae.encoder.conv_in") is None
    assert config.resolve("unknown.layer") is None
    assert config.resolve("transformer_2.blocks.0") is None


def test_component_config_with_default():
    from vllm_omni.quantization import ComponentQuantizationConfig
    from vllm_omni.quantization.fp8_config import DiffusionFp8Config

    fp8 = DiffusionFp8Config()
    config = ComponentQuantizationConfig(
        component_configs={"vae": None},
        default_config=fp8,
    )

    assert config.resolve("transformer.blocks.0") is fp8
    assert config.resolve("vae.encoder") is None


def test_integration_string(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(model=str(tmp_path), quantization_config="fp8")
    assert config.quantization_config is not None
    assert config.quantization_config.get_name() == "fp8"


def test_integration_dict(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        quantization_config={"method": "fp8", "is_checkpoint_fp8_serialized": True, "activation_scheme": "static"},
    )
    assert config.quantization_config is not None
    assert config.quantization_config.get_name() == "fp8"
    assert config.quantization_config.activation_scheme == "static"


def test_integration_no_quant(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(model=str(tmp_path))
    assert config.quantization_config is None


def test_integration_per_component(tmp_path):
    """OmniDiffusionConfig with per-component quantization dict."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.quantization import ComponentQuantizationConfig

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        quantization_config={
            "transformer": {"method": "fp8"},
            "vae": None,
        },
    )
    assert isinstance(config.quantization_config, ComponentQuantizationConfig)
    assert config.quantization_config.component_configs["transformer"].get_name() == "fp8"
    assert config.quantization_config.component_configs["vae"] is None


def test_transformer_config_auto_detects_modelopt_fp8():
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    from vllm_omni.diffusion.data import TransformerConfig

    config = TransformerConfig.from_dict(
        {
            "_class_name": "FluxTransformer2DModel",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "FP8",
                "ignore": ["proj_out"],
            },
        }
    )

    assert isinstance(config.quant_config, ModelOptFp8Config)
    assert config.quant_method == "modelopt"


def test_supported_methods_includes_vllm():
    from vllm_omni.quantization import SUPPORTED_QUANTIZATION_METHODS

    for method in ["fp8", "awq", "gptq", "bitsandbytes", "modelopt"]:
        assert method in SUPPORTED_QUANTIZATION_METHODS, f"{method} missing"


def test_supported_methods_count():
    from vllm_omni.quantization import SUPPORTED_QUANTIZATION_METHODS

    assert len(SUPPORTED_QUANTIZATION_METHODS) >= 20


def test_per_component_routing_with_resolve():
    """Verify resolve() routes correctly by prefix."""
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    config = build_quant_config(
        {
            "transformer": {"method": "fp8"},
            "vae": None,
        }
    )
    assert isinstance(config, ComponentQuantizationConfig)

    assert config.resolve("transformer.blocks.0.attn.to_q") is not None
    assert config.resolve("transformer.blocks.0.attn.to_q").get_name() == "fp8"
    assert config.resolve("vae.encoder.conv_in") is None
    assert config.resolve("unknown.layer.0.weight") is None


def test_per_component_routing_with_default():
    """Verify default config applies to unmatched prefixes."""
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    config = build_quant_config(
        {
            "vae": None,
            "default": "fp8",
        }
    )
    assert isinstance(config, ComponentQuantizationConfig)

    assert config.resolve("vae.decoder.conv") is None
    resolved = config.resolve("transformer.blocks.0.attn")
    assert resolved is not None
    assert resolved.get_name() == "fp8"


@pytest.mark.parametrize("quant_algo", ["FP8"], ids=["modelopt_fp8"])
def test_omni_convertor_thinker_finds_text_config_quant(quant_algo):
    """Thinker stage should discover quantization_config from
    thinker_config.text_config for verified modelopt FP8 checkpoints."""
    from types import SimpleNamespace

    from vllm_omni.config.model import OmniModelArchConfigConvertor

    text_config = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": quant_algo,
            "ignore": ["lm_head", "model.layers.0.mlp.gate"],
        },
        model_type="qwen3_moe",
    )
    thinker_config = SimpleNamespace(text_config=text_config)
    hf_config = SimpleNamespace(
        thinker_config=thinker_config,
        talker_config=SimpleNamespace(text_config=SimpleNamespace()),
        model_type="qwen3_omni_moe",
    )

    convertor = OmniModelArchConfigConvertor(hf_config, text_config, stage_config_name="thinker_config")
    quant_cfg = convertor.get_quantization_config()

    assert quant_cfg is not None
    assert quant_cfg["quant_method"] == "modelopt"
    assert "lm_head" in quant_cfg["ignore"]


def test_omni_convertor_talker_returns_none():
    """Talker stage should get no quantization config when its text_config
    has no quantization_config (talker weights are BF16)."""
    from types import SimpleNamespace

    from vllm_omni.config.model import OmniModelArchConfigConvertor

    talker_text_config = SimpleNamespace(model_type="qwen3_omni_moe_talker")
    talker_config = SimpleNamespace(text_config=talker_text_config)
    hf_config = SimpleNamespace(
        talker_config=talker_config,
        model_type="qwen3_omni_moe",
    )

    convertor = OmniModelArchConfigConvertor(hf_config, talker_text_config, stage_config_name="talker_config")
    quant_cfg = convertor.get_quantization_config()

    assert quant_cfg is None


def test_omni_convertor_no_stage_name_falls_back():
    """Without stage_config_name, should fall back to base behavior."""
    from types import SimpleNamespace

    from vllm_omni.config.model import OmniModelArchConfigConvertor

    hf_config = SimpleNamespace(model_type="qwen3_omni_moe")
    text_config = SimpleNamespace()

    convertor = OmniModelArchConfigConvertor(hf_config, text_config)
    quant_cfg = convertor.get_quantization_config()

    assert quant_cfg is None


def test_multi_component_model_routing():
    """Integration test: walk a multi-component model and verify per-component
    quantization routes resolve() correctly for every linear layer."""
    from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

    # Build a mock multi-stage model mimicking Bagel/Qwen3-Omni layout
    class MockTransformerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_q = nn.Linear(64, 64)
            self.attn_k = nn.Linear(64, 64)
            self.mlp = nn.Linear(64, 256)

    class MockVAEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Linear(64, 64)

    class MockMultiStageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.ModuleDict(
                {
                    "block_0": MockTransformerBlock(),
                    "block_1": MockTransformerBlock(),
                }
            )
            self.vae = nn.ModuleDict(
                {
                    "encoder": MockVAEBlock(),
                    "decoder": MockVAEBlock(),
                }
            )

    model = MockMultiStageModel()
    config = build_quant_config(
        {
            "transformer": {"method": "fp8", "activation_scheme": "dynamic"},
            "vae": None,
        }
    )
    assert isinstance(config, ComponentQuantizationConfig)

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            resolved = config.resolve(name)
            if name.startswith("transformer"):
                assert resolved is not None, f"{name} should be quantized"
                assert resolved.get_name() == "fp8"
            elif name.startswith("vae"):
                assert resolved is None, f"{name} should NOT be quantized"
