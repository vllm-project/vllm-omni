# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for ModelSlim offline MiniMax-H3 MX checkpoints."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.offline_quantization import (
    OfflineComponentCheckpoint,
    load_offline_vae_weights,
    npu_quant_family,
    reconstruct_mx_weight,
    require_native_family,
    resolve_offline_components,
    unpack_fp4,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _checkpoint(path, tensors, description, *, shard_scales=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "quant_model_description.json").write_text(json.dumps(description))
    if shard_scales:
        first = {name: tensor for name, tensor in tensors.items() if name.endswith(".weight")}
        second = {name: tensor for name, tensor in tensors.items() if name not in first}
        save_file(first, str(path / "weights.safetensors"))
        save_file(second, str(path / "scales.safetensors"))
        index = {name: "weights.safetensors" if name in first else "scales.safetensors" for name in tensors}
        (path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    else:
        save_file(tensors, str(path / "weights.safetensors"))
    return path


def _mx8(path, *, shard_scales=False):
    tensors = {
        "proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor([[126], [128]], dtype=torch.uint8),
        "proj.bias": torch.tensor([1.0, 2.0]),
    }
    desc: dict[str, object] = {name: "W8A8_MXFP8" if name != "proj.bias" else "FLOAT" for name in tensors}
    desc.update(version="1.0.0", metadata={}, optional={})
    return _checkpoint(path, tensors, desc, shard_scales=shard_scales)


def test_fp4_all_codes_and_low_nibble_first():
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    expected = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]])
    torch.testing.assert_close(unpack_fp4(packed), expected)
    assert torch.signbit(unpack_fp4(packed)[0, 8])


@pytest.mark.parametrize("dual_groups", [1, 16])
def test_fp4_retains_dual_scales_at_512_and_32_granularity(dual_groups):
    # E2M1 1.0 in both nibbles, E8M0 exponent -1, and nonuniform FP32 dual scales.
    weight = torch.full((2, 256), 0x22, dtype=torch.uint8)
    scale = torch.full((2, 16), 126, dtype=torch.uint8)
    dual = torch.arange(1, 2 * dual_groups + 1, dtype=torch.float32).reshape(2, dual_groups, 1)
    actual = reconstruct_mx_weight(weight, scale, dual)
    expected = dual.squeeze(-1).repeat_interleave(512 // dual_groups, dim=1) * 0.5
    torch.testing.assert_close(actual, expected)


def test_mxfp8_exponent_scale_is_not_uint8_numeric_value():
    weight = torch.ones(2, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[127, 128], [126, 125]], dtype=torch.uint8)
    actual = reconstruct_mx_weight(weight, scale)
    expected = torch.tensor([[1.0, 2.0], [0.5, 0.25]]).repeat_interleave(32, dim=1)
    torch.testing.assert_close(actual, expected)


def test_device_family_accepts_a5_and_rejects_unknown():
    assert npu_quant_family("Ascend950PR_958b") == "mx"
    with pytest.raises(ValueError, match="unsupported"):
        npu_quant_family("Ascend910B2")


def test_native_auto_selects_mx_for_a5(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.offline_quantization.resolve_npu_quant_family", lambda *_: "mx"
    )
    path = _mx8(tmp_path / "mx", shard_scales=True)
    native = resolve_offline_components({"path": str(path)})
    assert native["transformer"].execution_mode == "native_mx"
    checkpoints = resolve_offline_components({"path": str(path), "execution_mode": "dequantize"})
    assert checkpoints["transformer"].schemes == {"W8A8_MXFP8"}
    with pytest.raises(ValueError, match="offline execution_mode must be native_auto, native_mx, or dequantize"):
        resolve_offline_components({"path": str(path), "execution_mode": "native"})


def test_missing_dual_scale_falls_back_to_single_scale(tmp_path):
    tensors = {
        "proj.weight": torch.full((1, 16), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.full((1, 1), 126, dtype=torch.uint8),
    }
    path = _checkpoint(tmp_path / "mx4", tensors, {name: "W4A4_MXFP4_DUALSCALE" for name in tensors})
    checkpoint = OfflineComponentCheckpoint(path)
    actual = dict(checkpoint.iter_weights())
    torch.testing.assert_close(actual["proj.weight"], torch.full((1, 32), 0.5))


def test_declared_missing_dual_scale_is_rejected(tmp_path):
    tensors = {
        "proj.weight": torch.full((1, 16), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.full((1, 1), 126, dtype=torch.uint8),
    }
    description = {name: "W4A4_MXFP4_DUALSCALE" for name in tensors}
    description["proj.weight_dual_scale"] = "W4A4_MXFP4_DUALSCALE"
    path = _checkpoint(tmp_path / "mx4", tensors, description)
    with pytest.raises(ValueError, match="weight_dual_scale"):
        OfflineComponentCheckpoint(path)


def test_single_scale_mxfp4_is_accepted_and_reconstructed(tmp_path):
    tensors = {
        "proj.weight": torch.full((1, 16), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.full((1, 1), 126, dtype=torch.uint8),
    }
    path = _checkpoint(tmp_path / "mx4-single", tensors, {name: "W4A4_MXFP4" for name in tensors})
    checkpoint = OfflineComponentCheckpoint(path)
    actual = dict(checkpoint.iter_weights())
    torch.testing.assert_close(actual["proj.weight"], torch.full((1, 32), 0.5))


def test_single_scale_mxfp4_rejects_unexpected_dual_scale(tmp_path):
    tensors = {
        "proj.weight": torch.full((1, 16), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.full((1, 1), 126, dtype=torch.uint8),
        "proj.weight_dual_scale": torch.ones(1, 1, 1),
    }
    path = _checkpoint(tmp_path / "mx4-single", tensors, {name: "W4A4_MXFP4" for name in tensors})
    with pytest.raises(ValueError, match="weight_dual_scale"):
        OfflineComponentCheckpoint(path)


def test_native_mx_loading_applies_all_delivery_scales_before_conversion(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.offline_quantization.resolve_npu_quant_family", lambda *_: "mx"
    )
    mode = "native_mx"
    tensors = {
        "proj.weight": torch.full((2, 32), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.tensor([[126, 127], [128, 125]], dtype=torch.uint8),
        "proj.weight_dual_scale": torch.tensor([[[0.3], [0.7]], [[1.1], [1.9]]]),
    }
    path = _checkpoint(tmp_path / "mx4", tensors, {name: "W4A4_MXFP4_DUALSCALE" for name in tensors})
    checkpoints = resolve_offline_components({"path": str(path), "execution_mode": mode})
    checkpoint = checkpoints["transformer"]
    assert checkpoint.execution_mode == mode
    actual = dict(checkpoint.iter_weights())
    assert set(actual) == {"proj.weight"}
    expected = torch.tensor([[0.15, 0.7], [2.2, 0.475]]).repeat_interleave(32, dim=1)
    torch.testing.assert_close(actual["proj.weight"], expected)


@pytest.mark.parametrize("scheme", ["W8A8", "W8A8_DYNAMIC", "W4A4_DYNAMIC", "W8A8_UNKNOWN"])
def test_unsupported_scheme_is_rejected(tmp_path, scheme):
    path = _checkpoint(tmp_path / "bad", {"proj.weight": torch.ones(2, 2)}, {"proj.weight": scheme})
    with pytest.raises(ValueError, match="unsupported offline MX scheme"):
        OfflineComponentCheckpoint(path)


def test_index_cannot_escape_checkpoint_directory(tmp_path):
    path = _mx8(tmp_path / "mx8")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj.weight": "../other.safetensors"}})
    )
    with pytest.raises(ValueError, match="invalid or missing"):
        OfflineComponentCheckpoint(path)


def test_vae_overlay_is_strict_and_uses_reconstructed_weights(tmp_path):
    checkpoint = OfflineComponentCheckpoint(_mx8(tmp_path / "mx8"))
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(32, 2)
    load_offline_vae_weights(model, checkpoint)
    torch.testing.assert_close(model.proj.weight, torch.tensor([[0.5], [2.0]]).expand(2, 32))
    model.register_buffer("required", torch.ones(1))
    with pytest.raises(ValueError, match="incomplete"):
        load_offline_vae_weights(model, checkpoint)


@pytest.mark.parametrize("shard_scales", [False, True])
def test_vae_overlay_accepts_only_exact_duplicate_quantizer_bias(tmp_path, shard_scales):
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(32, 2)
    tensors = {
        "proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor([[126], [128]], dtype=torch.uint8),
        "proj.bias": torch.tensor([1.0, 2.0]),
        "proj.weight_quantizer.bias": torch.tensor([1.0, 2.0]),
    }
    desc = {name: "W8A8_MXFP8" if name in {"proj.weight", "proj.weight_scale"} else "FLOAT" for name in tensors}
    checkpoint = OfflineComponentCheckpoint(_checkpoint(tmp_path / "vae", tensors, desc, shard_scales=shard_scales))
    load_offline_vae_weights(model, checkpoint)
    torch.testing.assert_close(model.proj.bias, tensors["proj.bias"], rtol=0, atol=0)
    torch.testing.assert_close(model.proj.weight, torch.tensor([[0.5], [2.0]]).expand(2, 32))


@pytest.mark.parametrize("invalid", ["value", "dtype", "shape", "missing_canonical", "unknown_target"])
def test_vae_overlay_rejects_conflicting_or_orphan_quantizer_bias(tmp_path, invalid):
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(32, 2)
    tensors = {
        "proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        "proj.bias": torch.tensor([1.0, 2.0]),
        "proj.weight_quantizer.bias": torch.tensor([1.0, 2.0]),
    }
    if invalid == "value":
        tensors["proj.weight_quantizer.bias"][0] += 1
    elif invalid == "dtype":
        tensors["proj.weight_quantizer.bias"] = tensors["proj.weight_quantizer.bias"].to(torch.bfloat16)
    elif invalid == "shape":
        tensors["proj.weight_quantizer.bias"] = tensors["proj.weight_quantizer.bias"].reshape(1, 2)
    elif invalid == "missing_canonical":
        tensors.pop("proj.bias")
    else:
        tensors["unknown.bias"] = tensors["proj.bias"].clone()
        tensors["unknown.weight_quantizer.bias"] = tensors.pop("proj.weight_quantizer.bias")
    desc = {name: "W8A8_MXFP8" if name in {"proj.weight", "proj.weight_scale"} else "FLOAT" for name in tensors}
    checkpoint = OfflineComponentCheckpoint(_checkpoint(tmp_path / "vae", tensors, desc))
    with pytest.raises(ValueError, match="bias alias|does not match original architecture"):
        load_offline_vae_weights(model, checkpoint)


def test_vae_overlay_maps_legacy_weight_norm_names(tmp_path):
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(32, 2)
    model.conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(2, 2, 3))
    tensors = {
        "proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        "proj.bias": torch.zeros(2),
        "conv.weight_g": torch.full((2, 1, 1), 2.0),
        "conv.weight_v": torch.arange(12, dtype=torch.float32).reshape(2, 2, 3),
        "conv.bias": torch.zeros(2),
    }
    description = {name: "W8A8_MXFP8" if name.startswith("proj.weight") else "FLOAT" for name in tensors}
    checkpoint = OfflineComponentCheckpoint(_checkpoint(tmp_path / "vae", tensors, description))
    load_offline_vae_weights(model, checkpoint)
    torch.testing.assert_close(model.conv.parametrizations.weight.original0, tensors["conv.weight_g"])
    torch.testing.assert_close(model.conv.parametrizations.weight.original1, tensors["conv.weight_v"])
    reference = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(2, 2, 3))
    reference.load_state_dict(
        {name.removeprefix("conv."): value for name, value in tensors.items() if name.startswith("conv.")}
    )
    torch.testing.assert_close(model.conv.weight, reference.weight)


@pytest.mark.parametrize("scale", [255])
def test_nonfinite_e8m0_is_rejected(scale):
    with pytest.raises(ValueError, match="finite E8M0"):
        reconstruct_mx_weight(torch.ones(1, 32), torch.full((1, 1), scale, dtype=torch.uint8))


def test_mxfp8_partial_last_group_matches_delivered_vae(tmp_path):
    tensors = {
        "proj.weight": torch.ones(2, 24, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor([[126], [128]], dtype=torch.uint8),
        "proj.bias": torch.ones(2),
    }
    # ModelSlim also tags floating biases with the projection's scheme.
    path = _checkpoint(tmp_path / "vae", tensors, {name: "W8A8_MXFP8" for name in tensors})
    weights = dict(OfflineComponentCheckpoint(path).iter_weights())
    torch.testing.assert_close(weights["proj.weight"], torch.tensor([[0.5], [2.0]]).expand(2, 24))
    torch.testing.assert_close(weights["proj.bias"], tensors["proj.bias"])


@pytest.mark.parametrize("invalid", ["missing_weight", "unknown", "duplicate"])
def test_strict_transformer_rejects_incomplete_or_incompatible_weights(invalid):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

    model = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model._strict_offline_loading = True
    model.proj = torch.nn.Module()
    model.proj.weight = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    model.proj.bias = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    weights = [("proj.weight", torch.ones(2, 2)), ("proj.bias", torch.ones(2))]
    if invalid == "missing_weight":
        weights.pop()
        error = "incomplete"
    elif invalid == "unknown":
        weights.append(("unknown.weight", torch.ones(2, 2)))
        error = "no model parameter"
    else:
        weights.append(weights[0])
        error = "duplicate"
    with pytest.raises(ValueError, match=error):
        model.load_weights(weights)


def test_strict_transformer_accepts_complete_offline_weights():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

    model = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model._strict_offline_loading = True
    model.proj = torch.nn.Module()
    model.proj.weight = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    model.proj.bias = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    expected_weight = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    expected_bias = torch.tensor([1.0, 2.0])

    loaded = model.load_weights([("proj.weight", expected_weight), ("proj.bias", expected_bias)])

    assert loaded == {"proj.weight", "proj.bias"}
    torch.testing.assert_close(model.proj.weight, expected_weight)
    torch.testing.assert_close(model.proj.bias, expected_bias)


def test_resolve_npu_quant_family_without_torch_npu_raises_config_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    path = _mx8(tmp_path / "mx")
    with pytest.raises(ValueError, match=r"torch_npu.*dequantize"):
        resolve_offline_components({"path": str(path)})


def test_multiple_safetensors_index_files_are_rejected(tmp_path):
    path = _mx8(tmp_path / "mx-multi-index", shard_scales=True)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj.weight": "weights.safetensors"}})
    )
    with pytest.raises(ValueError, match="multiple safetensors index files"):
        OfflineComponentCheckpoint(path)


def test_offline_video_and_audio_vae_skeleton_loaders_and_native_mx_install(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import native_mx
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    checkpoint = OfflineComponentCheckpoint(_mx8(tmp_path / "vae"))
    checkpoint.execution_mode = "native_mx"

    class FakeWrapper(torch.nn.Module):
        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model

    def _build_skeleton() -> tuple[type[torch.nn.Module], torch.nn.Module]:
        model = torch.nn.Module()
        model.proj = torch.nn.Linear(32, 2)
        return FakeWrapper, model

    def _forbid_remote(*_args, **_kwargs):
        raise AssertionError("must not load original VAE weights")

    native_calls: list[tuple[torch.nn.Module, OfflineComponentCheckpoint, torch.device]] = []

    monkeypatch.setattr(
        vae_module,
        "_load_component_config",
        lambda _path: {
            "latent_channels": 1,
            "latents_mean": [0.0],
            "latents_std": [1.0],
            "sample_rate": 44100,
        },
    )
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *_args: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", _forbid_remote)
    monkeypatch.setattr(vae_module, "_build_video_vae_model", lambda *_args: _build_skeleton())
    monkeypatch.setattr(vae_module, "_build_audio_vae_model", lambda *_args: _build_skeleton())
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda *_args, **_kwargs: False)

    def _record_native_install(
        model: torch.nn.Module,
        cp: OfflineComponentCheckpoint,
        device: torch.device,
    ) -> int:
        native_calls.append((model, cp, device))
        return 1

    monkeypatch.setattr(native_mx, "install_native_mx_vae", _record_native_install)

    video_vae = vae_module.MiniMaxH3VideoVAE(
        "unused_video_vae",
        device=torch.device("cpu"),
        offline_checkpoint=checkpoint,
    )
    audio_vae = vae_module.MiniMaxH3AudioVAE(
        "unused_audio_vae",
        device=torch.device("cpu"),
        offline_checkpoint=checkpoint,
    )

    expected_weight = torch.tensor([[0.5], [2.0]]).expand(2, 32)
    torch.testing.assert_close(video_vae.model.proj.weight, expected_weight)
    torch.testing.assert_close(audio_vae.model.proj.weight, expected_weight)
    assert native_calls == [
        (video_vae.model, checkpoint, torch.device("cpu")),
        (audio_vae.model, checkpoint, torch.device("cpu")),
    ]

    monkeypatch.setattr(vae_module, "resolve_h3_vae_mxfp8", lambda *_args: object())
    with pytest.raises(ValueError, match="cannot be combined with online video_vae MXFP8"):
        vae_module.MiniMaxH3VideoVAE(
            "unused_video_vae",
            device=torch.device("cpu"),
            quantization_config=object(),
            offline_checkpoint=checkpoint,
        )


def test_pipeline_wires_offline_quantization_and_allows_vae_only_with_transformer_quant(tmp_path, monkeypatch):
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import native_mx, pipeline_minimax_h3

    model_root = tmp_path / "model"
    fl2va_dir = model_root / "FL2VA"
    (fl2va_dir / "video_vae").mkdir(parents=True)
    (fl2va_dir / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"partition": "fl2va", "tasks": ["t2va", "fl2va"]}})
    )
    (fl2va_dir / "video_vae" / "config.json").write_text(json.dumps({"latents_mean": [0.0], "latents_std": [1.0]}))

    def _transformer_mx8(path):
        tensors = {
            "blocks.0.attn.qkv_proj.weight": torch.ones(2, 32, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.qkv_proj.weight_scale": torch.tensor([[126], [128]], dtype=torch.uint8),
            "blocks.0.attn.qkv_proj.bias": torch.tensor([1.0, 2.0]),
        }
        desc = {name: "FLOAT" if name.endswith(".bias") else "W8A8_MXFP8" for name in tensors}
        return _checkpoint(path, tensors, desc)

    transformer_dir = _transformer_mx8(tmp_path / "mx" / "transformer")
    video_vae_dir = _mx8(tmp_path / "mx" / "video_vae")
    audio_vae_dir = _mx8(tmp_path / "mx" / "audio_vae")

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.offline_quantization.resolve_npu_quant_family",
        lambda *_: "mx",
    )
    monkeypatch.setattr(pipeline_minimax_h3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_minimax_h3, "_resolve_minimax_h3_model_root", lambda *_args, **_kwargs: model_root)

    class FakeDiT(torch.nn.Module):
        def __init__(self, od_config, quant_config=None, diffusers_weights=False):
            super().__init__()
            self.od_config = od_config
            self.quant_config = quant_config
            self.diffusers_weights = diffusers_weights
            self.blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.blocks[0].attn = torch.nn.Module()
            self.blocks[0].attn.qkv_proj = torch.nn.Module()
            if isinstance(quant_config, native_mx.H3NativeMXConfig):
                self.blocks[0].attn.qkv_proj.quant_method = native_mx.NativeMXLinearMethod(8)

    vae_calls: dict[str, OfflineComponentCheckpoint | None] = {}

    def _fake_video_vae(_path, **kwargs):
        vae_calls["video_vae"] = kwargs.get("offline_checkpoint")
        return SimpleNamespace(latents_mean=[0.0], latents_std=[1.0])

    def _fake_audio_vae(_path, **kwargs):
        vae_calls["audio_vae"] = kwargs.get("offline_checkpoint")
        return SimpleNamespace(sample_rate=44100)

    monkeypatch.setattr(pipeline_minimax_h3, "MiniMaxH3DiTModel", FakeDiT)
    monkeypatch.setattr(pipeline_minimax_h3, "MiniMaxH3VideoVAE", _fake_video_vae)
    monkeypatch.setattr(pipeline_minimax_h3, "MiniMaxH3AudioVAE", _fake_audio_vae)

    # Case 1: Full component override installs H3NativeMXConfig, iterator factory, and strict loading.
    od_config_full = OmniDiffusionConfig(
        model=str(model_root),
        task_type="t2va",
        model_loaded={"text_encoder": False, "vae_encoder": True, "vae_decoder": True},
        additional_config={
            "offline_quantization": {
                "components": {
                    "transformer": str(transformer_dir),
                    "video_vae": str(video_vae_dir),
                    "audio_vae": str(audio_vae_dir),
                },
                "execution_mode": "native_mx",
            }
        },
    )
    pipeline_full = pipeline_minimax_h3.MiniMaxH3Pipeline(od_config=od_config_full)
    assert isinstance(pipeline_full.transformer.quant_config, native_mx.H3NativeMXConfig)
    assert pipeline_full.transformer.quant_config.targets == {"blocks.0.attn.qkv_proj": 8}
    assert pipeline_full.transformer._strict_offline_loading is True
    assert callable(pipeline_full.weights_sources[0].weight_iterator_factory)
    streamed = dict(pipeline_full.weights_sources[0].weight_iterator_factory())
    assert set(streamed) == {"blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.bias"}
    assert vae_calls["video_vae"] is pipeline_full._offline_checkpoints["video_vae"]
    assert vae_calls["audio_vae"] is pipeline_full._offline_checkpoints["audio_vae"]

    # Case 2: VAE-only override retains the user-supplied transformer quantization_config.
    class DummyTransformerQuant(QuantizationConfig):
        def get_name(self) -> str:
            return "dummy"

        def get_supported_act_dtypes(self) -> list[torch.dtype]:
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        @staticmethod
        def get_config_filenames() -> list[str]:
            return []

        @classmethod
        def from_config(cls, config: dict):
            return cls()

        def get_quant_method(self, layer, prefix: str):
            return None

    vae_calls.clear()
    user_quant = DummyTransformerQuant()
    od_config_vae_only = OmniDiffusionConfig(
        model=str(model_root),
        task_type="t2va",
        model_loaded={"text_encoder": False, "vae_encoder": True, "vae_decoder": True},
        additional_config={
            "offline_quantization": {
                "components": {"video_vae": str(video_vae_dir)},
                "execution_mode": "native_mx",
            }
        },
    )
    od_config_vae_only.quantization_config = user_quant
    pipeline_vae_only = pipeline_minimax_h3.MiniMaxH3Pipeline(od_config=od_config_vae_only)
    assert pipeline_vae_only.transformer.quant_config is user_quant
    assert pipeline_vae_only.weights_sources[0].weight_iterator_factory is None
    assert vae_calls["video_vae"] is pipeline_vae_only._offline_checkpoints["video_vae"]
    assert vae_calls["audio_vae"] is None


def test_require_native_family_rejects_non_npu_and_mismatched_family(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import offline_quantization as offline_module

    with pytest.raises(ValueError, match="incompatible with the selected NPU"):
        require_native_family("mx", torch.device("cpu"))

    monkeypatch.setattr(offline_module, "resolve_npu_quant_family", lambda _device=None: "int")
    with pytest.raises(ValueError, match="incompatible with the selected NPU"):
        require_native_family("mx", torch.device("npu:0"))

    monkeypatch.setattr(offline_module, "resolve_npu_quant_family", lambda _device=None: "mx")
    require_native_family("mx", torch.device("npu:0"))
