# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 quantization wiring tests (pure CPU, no kernels).

Covers the plumbing added for W8A8 MXFP8 / INT8, W4 (int4-pack preset) and
the MX W4A8 preset (``w4a8_mxfp4``: MXFP4 weights + FP8 activations, plus
the INT8 k/v attention flag) support:

  pipeline_magi2.py
    - _resolve_magi2_quant_config: component selection, checkpoint
      config.json reconciliation, method/online-mode constraints
    - _resolve_kv_quant_dtype: diffusion_kv_cache_dtype off-values
      normalize to None; unknown values fail in the packed kernel
    - _validate_native_topology no longer rejects quantization

  quantization factory
    - w4a8_mxfp4 preset build + checkpoint reconciliation passthrough

  modeling_magi2.py / common_layers.py / layers/*/mh_moe.py
    - quant_config + prefix threading into every grouped linear and MoE
    - router stays fp32 when experts are quantized
    - ignored_layers routing (grouped linear, MoE module, invalid path)
    - forward before process_quant_weights() fails closed
    - attention_fp8 / attention_kv_int8 flags reach the packed kernel

Numerics of the NPU quantized kernels are covered separately under
tests/platforms/npu/quant/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.models.magi2.attention import Magi2PackedAttentionKernel
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear
from vllm_omni.diffusion.models.magi2.configuration_magi2 import (
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2PreviewConfig,
)
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization.int8_config import (
    DiffusionInt8Config,
    NPUInt8OnlineLinearMethod,
)
from vllm_omni.quantization.mxfp4_config import (
    DiffusionMXFP4Config,
    NPUMxfp4W4A8OnlineLinearMethod,
)
from vllm_omni.quantization.mxfp8_config import (
    DiffusionMXFP8Config,
    NPUMxfp8OnlineLinearMethod,
)
from vllm_omni.quantization.w4a8_config import (
    DiffusionW4A8Config,
    NPUW4A8OnlineLinearMethod,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class _ParallelStub:
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    sequence_parallel_size: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    allgather_degree: int = 1
    cfg_parallel_size: int = 1
    vae_patch_parallel_size: int = 1
    text_encoder_tp_size: int = 1
    enable_expert_parallel: bool = False
    use_hsdp: bool = False


@dataclass
class _TopologyStub:
    parallel_config: _ParallelStub = field(default_factory=_ParallelStub)
    diffusion_offload_config: object = None
    enable_cpu_offload: bool = False
    enable_layerwise_offload: bool = False
    enable_distributed_layerwise_offload: bool = False
    dlo_use_allgather: bool = True
    dlo_resident_layers: int = 0
    dlo_host_registration_limit_gib: float = 0.0
    host_weight_runtime_mode: str = "disabled"
    pin_cpu_memory: bool = True
    quantization_config: object = None
    cache_backend: str = "none"
    custom_pipeline_args: dict[str, object] = field(default_factory=dict)
    additional_config: dict[str, object] = field(default_factory=lambda: {"magi2_allow_unsupported_topology": True})


def _tiny_config(num_layers: int = 1) -> Magi2PreviewConfig:
    # Widths are chosen so every grouped linear satisfies W4 alignment
    # (K % 64 == 0, N % 8 == 0) as well: hidden 128 / in_channels 64 /
    # d_head 64 / d_expert 64 keep the w4a8 wiring tests on the quantized
    # path instead of the shape-fallback BF16 path.
    layer_indices = tuple(range(num_layers))
    return Magi2PreviewConfig(
        num_layers=num_layers,
        hidden_size=128,
        head_dim=8,
        num_query_groups=2,
        video_in_channels=64,
        audio_in_channels=64,
        text_in_channels=64,
        intermediate_factor=2,
        multimodal_layers=layer_indices,
        params_dtype=torch.bfloat16,
        mhc=Magi2MHCConfig(num_streams=2),
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=64,
            shared_expert_intermediate_size=64,
            modality_shared_expert_intermediate_size=64,
            layers=layer_indices,
        ),
    )


@pytest.fixture()
def fake_npu(monkeypatch):
    """Resolve quant methods as if running on Ascend NPU without touching devices."""
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True, raising=False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False, raising=False)


def _od_config(quant_config: object | None, *, auto_detected: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        quantization_config=quant_config,
        quantization_config_is_auto_detected=auto_detected,
    )


def _write_preview_config(root, quantization_config) -> str:
    import json

    preview = root / "preview"
    preview.mkdir(parents=True)
    (preview / "config.json").write_text(json.dumps({"quantization_config": quantization_config}))
    return str(root)


_ONLINE_METHODS = {
    "mxfp8": NPUMxfp8OnlineLinearMethod,
    "int8": NPUInt8OnlineLinearMethod,
    "w4a8": NPUW4A8OnlineLinearMethod,
    "mxfp4": NPUMxfp4W4A8OnlineLinearMethod,
}


def _online_quant_configs() -> list[tuple[str, object]]:
    return [
        ("mxfp8", DiffusionMXFP8Config()),
        ("int8", DiffusionInt8Config()),
        ("w4a8", DiffusionW4A8Config()),
        ("mxfp4", DiffusionMXFP4Config(act_quant="fp8")),
    ]


def _with_ignored_layers(quant_config: QuantizationConfig, layers: list[str]) -> QuantizationConfig:
    """Clone an online config with different ignored_layers.

    Preserves the fields a clone must carry to stay on the quantized path
    (e.g. the mxfp4 W4A8 preset's act_quant).
    """
    keep: dict[str, object] = {}
    if isinstance(quant_config, DiffusionMXFP4Config):
        keep["act_quant"] = quant_config.act_quant
    return quant_config.__class__(ignored_layers=list(layers), **keep)


# ---------------------------------------------------------------------------
# pipeline: _resolve_magi2_quant_config
# ---------------------------------------------------------------------------


def test_resolve_auto_detects_mxfp8_from_preview_config_json(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(
        tmp_path, {"quant_method": "mxfp8", "ignored_layers": ["transformer.block.layers.0.attention.linear_g"]}
    )
    resolved = _resolve_magi2_quant_config(_od_config(None), root)

    assert isinstance(resolved, DiffusionMXFP8Config)
    assert resolved.ignored_layers == ["transformer.block.layers.0.attention.linear_g"]


def test_resolve_passes_cli_config_through_without_disk_config(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    resolved = _resolve_magi2_quant_config(_od_config(DiffusionMXFP8Config()), str(tmp_path))
    assert isinstance(resolved, DiffusionMXFP8Config)


def test_resolve_ignores_auto_detected_startup_metadata(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(tmp_path, {"quant_method": "mxfp8"})
    # Auto-detected od_config metadata is not a user policy; the disk config still applies.
    resolved = _resolve_magi2_quant_config(_od_config(None, auto_detected=True), root)
    assert isinstance(resolved, DiffusionMXFP8Config)


def test_resolve_selects_transformer_component(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    component = ComponentQuantizationConfig({"transformer": DiffusionMXFP8Config()})
    resolved = _resolve_magi2_quant_config(_od_config(component), str(tmp_path))
    assert isinstance(resolved, DiffusionMXFP8Config)


def test_resolve_rejects_non_w8a8_method(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config, DiffusionMXFP4DualScaleMixedConfig

    # Plain W4A4 MXFP4 (act_quant='fp4') is rejected for MAGI-2.
    with pytest.raises(ValueError, match="W4A8 preset"):
        _resolve_magi2_quant_config(_od_config(DiffusionMXFP4Config()), str(tmp_path))
    with pytest.raises(ValueError, match="mxfp8"):
        _resolve_magi2_quant_config(_od_config(DiffusionMXFP4DualScaleMixedConfig()), str(tmp_path))


def test_resolve_auto_detects_w4a8_mxfp4_preset_from_preview_config_json(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(tmp_path, {"quant_method": "w4a8_mxfp4", "attention_kv_int8": True})
    resolved = _resolve_magi2_quant_config(_od_config(None), root)

    assert isinstance(resolved, DiffusionMXFP4Config)
    assert resolved.act_quant == "fp8"
    assert resolved.attention_kv_int8 is True
    assert resolved.is_checkpoint_mxfp4_serialized is False


def test_w4a8_mxfp4_preset_builds_through_the_factory():
    from vllm_omni.quantization.factory import build_quant_config

    preset = build_quant_config("w4a8_mxfp4")
    assert isinstance(preset, DiffusionMXFP4Config)
    assert preset.act_quant == "fp8"

    from_dict = build_quant_config({"quant_method": "w4a8_mxfp4", "attention_kv_int8": True})
    assert isinstance(from_dict, DiffusionMXFP4Config)
    assert from_dict.act_quant == "fp8"
    assert from_dict.attention_kv_int8 is True


def test_w4a8_mxfp4_preset_passes_checkpoint_reconciliation():
    from vllm_omni.quantization.factory import resolve_quant_config_from_disk

    active = DiffusionMXFP4Config(act_quant="fp8")
    # A checkpoint config.json declaring the preset name must reconcile with
    # the active config even though get_name() reports the base family name.
    resolved = resolve_quant_config_from_disk(active, {"quant_method": "w4a8_mxfp4"})
    assert resolved is active


def test_mxfp4_act_quant_config_validation():
    with pytest.raises(ValueError, match="act_quant"):
        DiffusionMXFP4Config(act_quant="int8")
    with pytest.raises(ValueError, match="w4a8_fallback"):
        DiffusionMXFP4Config(act_quant="fp8", w4a8_fallback_steps=[3])
    with pytest.raises(ValueError, match="w4a8_fallback"):
        DiffusionMXFP4Config(act_quant="fp8", w4a8_fallback_layers=["transformer.block.layers.0.mlp.up_gate_proj"])
    with pytest.raises(ValueError, match="attention_kv_int8"):
        DiffusionMXFP4Config(attention_kv_int8="yes")

    parsed = DiffusionMXFP4Config.from_config({"act_quant": "fp8", "attention_kv_int8": True, "ignored_layers": []})
    assert parsed.act_quant == "fp8"
    assert parsed.attention_kv_int8 is True


def test_resolve_auto_detects_int8_from_preview_config_json(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(tmp_path, {"quant_method": "int8"})
    resolved = _resolve_magi2_quant_config(_od_config(None), root)

    assert isinstance(resolved, DiffusionInt8Config)
    assert resolved.is_checkpoint_int8_serialized is False


def test_resolve_auto_detects_w4a8_from_preview_config_json(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(tmp_path, {"quant_method": "w4a8"})
    resolved = _resolve_magi2_quant_config(_od_config(None), root)

    assert isinstance(resolved, DiffusionW4A8Config)
    assert resolved.is_checkpoint_w4a8_serialized is False


@pytest.mark.parametrize(
    "method,serialized_flag",
    [
        ("mxfp8", "is_checkpoint_mxfp8_serialized"),
        ("int8", "is_checkpoint_int8_serialized"),
        ("w4a8", "is_checkpoint_w4a8_serialized"),
    ],
)
def test_resolve_rejects_serialized_checkpoints(tmp_path, method, serialized_flag):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    root = _write_preview_config(tmp_path, {"quant_method": method, serialized_flag: True})
    with pytest.raises(NotImplementedError, match="online-mode"):
        _resolve_magi2_quant_config(_od_config(None), root)


def test_resolve_accepts_serialized_w4a8_mxfp4_checkpoint(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_magi2_quant_config

    # Offline tree: preview/config.json carries the serialized flag and
    # serving auto-detects it without any CLI quant config.
    root = _write_preview_config(
        tmp_path,
        {"quant_method": "w4a8_mxfp4", "is_checkpoint_mxfp4_serialized": True},
    )
    resolved = _resolve_magi2_quant_config(_od_config(None), root)
    assert isinstance(resolved, DiffusionMXFP4Config)
    assert resolved.act_quant == "fp8"
    assert resolved.is_checkpoint_mxfp4_serialized is True


def test_topology_validation_no_longer_rejects_quantization():
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _validate_native_topology

    od_config = _TopologyStub(quantization_config=object())
    _validate_native_topology(od_config)  # must not raise


# ---------------------------------------------------------------------------
# transformer wiring (platform monkeypatched to NPU; no kernels run)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("format,quant_config", _online_quant_configs(), ids=["mxfp8", "int8", "w4a8", "mxfp4"])
def test_transformer_threads_quant_into_every_grouped_linear_and_moe(fake_npu, format, quant_config):
    model = Magi2PreviewTransformer(_tiny_config(), quant_config=quant_config)

    grouped = {name: module for name, module in model.named_modules() if isinstance(module, Magi2GroupedLinear)}
    assert grouped
    for name, module in grouped.items():
        assert isinstance(module.quant_method, _ONLINE_METHODS[format]), name
        assert module.prefix == f"transformer.{name}"

    moe_modules = [module for module in model.modules() if isinstance(module, Magi2MultiHeadMoE)]
    assert moe_modules
    for module in moe_modules:
        assert module.quant_experts is True
        assert module.quant_format == format
        # The router must stay full precision.
        assert module.gate.dtype == torch.float32
        assert module.router.expert_bias.dtype == torch.float32


@pytest.mark.parametrize("format,quant_config", _online_quant_configs(), ids=["mxfp8", "int8", "w4a8", "mxfp4"])
def test_transformer_ignored_layers_routes_single_linear_to_bf16(fake_npu, format, quant_config):
    skipped = "transformer.block.layers.0.attention.linear_qkv"
    model = Magi2PreviewTransformer(
        _tiny_config(),
        quant_config=_with_ignored_layers(quant_config, [skipped]),
    )

    module = dict(model.named_modules())["block.layers.0.attention.linear_qkv"]
    assert isinstance(module.quant_method, UnquantizedLinearMethod)
    assert not module.is_quantized()
    sibling = dict(model.named_modules())["block.layers.0.attention.linear_proj"]
    assert isinstance(sibling.quant_method, _ONLINE_METHODS[format])


@pytest.mark.parametrize("format,quant_config", _online_quant_configs(), ids=["mxfp8", "int8", "w4a8", "mxfp4"])
def test_transformer_ignored_layers_routes_whole_moe_module_to_bf16(fake_npu, format, quant_config):
    skipped = "transformer.block.layers.0.mlp.moe_mlp"
    model = Magi2PreviewTransformer(
        _tiny_config(),
        quant_config=_with_ignored_layers(quant_config, [skipped]),
    )

    moe = dict(model.named_modules())["block.layers.0.mlp.moe_mlp"]
    assert moe.quant_experts is False
    assert moe.quant_format is None
    # Grouped linears of the same layer stay quantized.
    split = dict(model.named_modules())["block.layers.0.mlp.split_linear"]
    assert isinstance(split.quant_method, _ONLINE_METHODS[format])


def test_transformer_rejects_unknown_ignored_layer(fake_npu):
    with pytest.raises(ValueError, match="ignored_layers"):
        Magi2PreviewTransformer(
            _tiny_config(),
            quant_config=DiffusionMXFP8Config(ignored_layers=["transformer.block.layers.0.typo.path"]),
        )


def test_grouped_linear_requires_prefix_and_rejects_bias(fake_npu):
    with pytest.raises(ValueError, match="prefix"):
        Magi2GroupedLinear(16, 8, quant_config=DiffusionMXFP8Config(), prefix=None)
    with pytest.raises(ValueError, match="bias"):
        Magi2GroupedLinear(16, 8, bias=True, quant_config=DiffusionMXFP8Config(), prefix="p.linear")


def test_quantized_forward_fails_closed_before_processing(fake_npu):
    layer = Magi2GroupedLinear(16, 8, num_experts=3, quant_config=DiffusionMXFP8Config(), prefix="p.linear")
    with pytest.raises(RuntimeError, match="process_quant_weights"):
        layer(torch.zeros(6, 16, dtype=torch.bfloat16))


def test_quantization_unavailable_off_npu(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False, raising=False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False, raising=False)
    with pytest.raises(NotImplementedError):
        Magi2GroupedLinear(16, 8, quant_config=DiffusionMXFP8Config(), prefix="p.linear")
    with pytest.raises(NotImplementedError):
        Magi2GroupedLinear(16, 8, quant_config=DiffusionInt8Config(), prefix="p.linear")


def test_int8_rejects_over_wide_output(fake_npu):
    from vllm_omni.quantization.int8_config import NPU_QUANT_MATMUL_MAX_OUT_FEATURES

    with pytest.raises(ValueError, match="int8 npu_quant_matmul"):
        Magi2GroupedLinear(
            16,
            NPU_QUANT_MATMUL_MAX_OUT_FEATURES + 1,
            quant_config=DiffusionInt8Config(),
            prefix="p.linear",
        )


# ---------------------------------------------------------------------------
# MX W4A8 preset (w4a8_mxfp4): dispatch + attention flags
# ---------------------------------------------------------------------------


def test_grouped_linear_rejects_plain_w4a4_mxfp4(fake_npu):
    # The duck-typed grouped-linear entry is W4A8-only; W4A4 stays wired
    # for vLLM LinearBase layers.
    with pytest.raises(NotImplementedError, match="act_quant='fp8'"):
        Magi2GroupedLinear(64, 64, quant_config=DiffusionMXFP4Config(), prefix="p.linear")


def test_grouped_linear_serialized_w4a8_mxfp4_builds_packed_params(fake_npu):
    from vllm_omni.quantization.mxfp4_config import NPUMxfp4W4A8GroupedOfflineLinearMethod

    layer = Magi2GroupedLinear(
        64,
        128,
        num_experts=2,
        quant_config=DiffusionMXFP4Config(act_quant="fp8", is_checkpoint_mxfp4_serialized=True),
        prefix="p.linear",
    )
    assert isinstance(layer.quant_method, NPUMxfp4W4A8GroupedOfflineLinearMethod)
    assert layer.mxfp4_serialized is True
    # Packed checkpoint parameters: (E*N, K/2) FP4 pairs + (E*N, K/32) scales.
    assert layer.weight.dtype is torch.uint8 and tuple(layer.weight.shape) == (256, 32)
    assert layer.weight_scale.dtype is torch.uint8 and tuple(layer.weight_scale.shape) == (256, 2)

    # The load-time pass is a CPU-safe pure relayout into per-expert chunks.
    layer.weight.data.copy_(torch.arange(layer.weight.numel(), dtype=torch.uint8).view_as(layer.weight))
    layer.weight_scale.data.copy_(
        torch.arange(layer.weight_scale.numel(), dtype=torch.uint8).view_as(layer.weight_scale)
    )
    layer.process_quant_weights()
    assert tuple(layer.weight.shape) == (2, 128, 32)
    assert tuple(layer.weight_scale.shape) == (2, 128, 1, 2)
    assert layer._already_called_process_weights_after_loading is True


def test_grouped_linear_serialized_single_expert_relayouts_scales(fake_npu):
    layer = Magi2GroupedLinear(
        64,
        128,
        quant_config=DiffusionMXFP4Config(act_quant="fp8", is_checkpoint_mxfp4_serialized=True),
        prefix="p.linear",
    )
    assert layer.mxfp4_serialized is True
    assert tuple(layer.weight.shape) == (128, 32)
    layer.weight_scale.data.copy_(torch.arange(128 * 2, dtype=torch.uint8).view(128, 2))
    layer.process_quant_weights()
    assert tuple(layer.weight.shape) == (128, 32)
    assert tuple(layer.weight_scale.shape) == (128, 1, 2)
    assert layer._already_called_process_weights_after_loading is True


def test_moe_serialized_w4a8_mxfp4_experts(fake_npu):
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
        Magi2MultiHeadMoE,
        Magi2MultiHeadMoEConfig,
    )

    moe = Magi2MultiHeadMoE(
        Magi2MultiHeadMoEConfig(
            hidden_size=128,  # d_head = 64
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=128,
            params_dtype=torch.bfloat16,
        ),
        quant_config=DiffusionMXFP4Config(act_quant="fp8", is_checkpoint_mxfp4_serialized=True),
        prefix="transformer.block.layers.0.mlp.moe_mlp",
    )
    assert moe.quant_experts is True and moe._mxfp4_serialized is True
    # 2 heads x 4 experts flattened; packed (E, N, K/2) + (E, N, K/32) scales.
    assert moe.W_gate.dtype is torch.uint8 and tuple(moe.W_gate.shape) == (8, 128, 32)
    assert moe.W_gate_scale.dtype is torch.uint8 and tuple(moe.W_gate_scale.shape) == (8, 128, 2)
    assert moe.W_down.dtype is torch.uint8 and tuple(moe.W_down.shape) == (8, 64, 64)

    moe.process_quant_weights()
    assert tuple(moe.W_gate.shape) == (8, 128, 32)
    assert tuple(moe.W_gate_scale.shape) == (8, 128, 1, 2)
    assert tuple(moe.W_down_scale.shape) == (8, 64, 2, 2)
    assert moe._quant_weights_processed is True


def test_transformer_loads_serialized_checkpoint_end_to_end(fake_npu):
    model = Magi2PreviewTransformer(
        _tiny_config(),
        quant_config=DiffusionMXFP4Config(act_quant="fp8", is_checkpoint_mxfp4_serialized=True),
    )
    state = model.state_dict(keep_vars=True)
    # Synthetic serialized checkpoint: exact param shapes, deterministic bytes.
    weights = [
        (
            name,
            torch.arange(param.numel(), dtype=param.dtype).view_as(param)
            if param.dtype is torch.uint8
            else torch.ones_like(param),
        )
        for name, param in state.items()
    ]
    loaded = model.load_weights(iter(weights))
    assert loaded == set(state)
    # Every quantized module completed its (reshape-only) load-time pass.
    for module in model.modules():
        if isinstance(module, Magi2MultiHeadMoE):
            assert module._quant_weights_processed is True
            assert module.W_gate_scale.dim() == 4
        elif isinstance(module, Magi2GroupedLinear) and module.is_quantized():
            assert module._already_called_process_weights_after_loading is True
            if module.num_experts > 1:
                assert module.weight_scale.dim() == 4


def test_moe_rejects_w4a4_mxfp4_experts(fake_npu):
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig

    with pytest.raises(ValueError, match="W4A8 preset"):
        Magi2MultiHeadMoE(
            Magi2MultiHeadMoEConfig(
                hidden_size=128,
                num_heads=2,
                num_experts=4,
                top_k=2,
                expert_intermediate_size=64,
                params_dtype=torch.bfloat16,
            ),
            quant_config=DiffusionMXFP4Config(),
            prefix="transformer.block.layers.0.mlp.moe_mlp",
        )


def test_attention_kv_int8_flag_reaches_packed_kernel(fake_npu):
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2Attention

    model = Magi2PreviewTransformer(
        _tiny_config(),
        quant_config=DiffusionMXFP4Config(act_quant="fp8", attention_kv_int8=True),
    )
    attention_modules = [m for m in model.modules() if isinstance(m, Magi2Attention)]
    assert attention_modules
    for module in attention_modules:
        kernel = module.packed_attention.attention
        assert isinstance(kernel, Magi2PackedAttentionKernel)
        assert kernel.kv_int8_attention is True
        assert kernel.fp8_attention is False


def test_packed_kernel_rejects_fp8_and_kv_int8_together():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Magi2PackedAttentionKernel(-1.0, fp8_attention=True, kv_int8_attention=True)


# ---------------------------------------------------------------------------
# pipeline: _resolve_kv_quant_dtype (diffusion_kv_cache_dtype routing)
# ---------------------------------------------------------------------------


def test_kv_storage_dtype_off_values_resolve_to_none():
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_kv_quant_dtype

    for off in (None, "auto", "float", ""):
        assert _resolve_kv_quant_dtype(_od_config_kv(off)) is None


@pytest.mark.parametrize("kv_dtype", ["mxfp8", "fp8", "int8"])
def test_kv_storage_dtype_routes_onto_the_packed_kernel(kv_dtype):
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_kv_quant_dtype

    kernel = Magi2PackedAttentionKernel(-1.0, kv_quant_dtype=_resolve_kv_quant_dtype(_od_config_kv(kv_dtype)))
    assert kernel.kv_quant_dtype == kv_dtype


def test_kv_storage_dtype_rejects_unknown_values():
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_kv_quant_dtype

    kv_dtype = _resolve_kv_quant_dtype(_od_config_kv("fp16"))
    with pytest.raises(NotImplementedError, match="mxfp8"):
        Magi2PackedAttentionKernel(-1.0, kv_quant_dtype=kv_dtype)


def _od_config_kv(kv_dtype: str | None) -> SimpleNamespace:
    return SimpleNamespace(diffusion_kv_cache_dtype=kv_dtype)
