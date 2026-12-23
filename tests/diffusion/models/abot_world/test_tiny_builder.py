# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the tiny ABot-World Iris checkpoint and its loader overrides."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable

import pytest
import torch
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from tests.diffusion.models.abot_world.tiny_builder import (
    DIM,
    TEXT_ENCODER_CONFIG,
    TRANSFORMER_CONFIG,
    VAE_CONFIG,
    tiny_abot_iris_builder,
    wan22_vae_original_name,
)
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    DistributedAutoencoderKLWan,
    OmniAutoencoderKLWan,
    _fix_wan22_residual_vae_keys,
)
from vllm_omni.diffusion.models.abot_world import pipeline_abot_world
from vllm_omni.diffusion.models.abot_world.abot_world_transformer import ABotWorldCausalTransformer3DModel
from vllm_omni.diffusion.models.abot_world.pipeline_abot_world import (
    _TEXT_ENCODER_CONFIG_FILE,
    _TEXT_ENCODER_OVERRIDABLE,
    _VAE_CONFIG_FILE,
    _VAE_OVERRIDABLE,
    ABotWorldCausalPipeline,
    _read_config_overrides,
    _umt5_encoder_config,
    _validate_local_model_files,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_WEIGHT_FILES = ("diffusion_pytorch_model.safetensors", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth")


@pytest.fixture(scope="module")
def tiny_iris(tmp_path_factory: pytest.TempPathFactory) -> str:
    return tiny_abot_iris_builder(model_dir=tmp_path_factory.mktemp("tiny-abot-iris"))


@pytest.fixture
def build_pipeline(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], ABotWorldCausalPipeline]:
    monkeypatch.setattr(pipeline_abot_world, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(DistributedAutoencoderKLWan, "init_distributed", lambda self: None)

    def build(model_dir: str) -> ABotWorldCausalPipeline:
        return ABotWorldCausalPipeline(od_config=OmniDiffusionConfig(model=model_dir, dtype=torch.float32))

    return build


def _weights(model_dir: str, name: str) -> dict[str, torch.Tensor]:
    path = f"{model_dir}/{name}"
    if name.endswith(".safetensors"):
        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def test_builder_writes_a_loadable_iris_checkpoint(tiny_iris: str) -> None:
    _validate_local_model_files(tiny_iris)
    with open(f"{tiny_iris}/config.json") as f:
        config = json.load(f)
    assert config["model_type"] == "ci2v"
    assert config["use_relative_rope"] is True


def test_builder_is_deterministic_per_seed(tiny_iris: str, tmp_path) -> None:
    same = tiny_abot_iris_builder(model_dir=tmp_path / "same")
    other = tiny_abot_iris_builder(seed=1, model_dir=tmp_path / "other")
    for name in _WEIGHT_FILES:
        expected, rebuilt, reseeded = (_weights(path, name) for path in (tiny_iris, same, other))
        assert rebuilt.keys() == expected.keys()
        assert all(torch.equal(rebuilt[key], tensor) for key, tensor in expected.items())
        assert not all(torch.equal(reseeded[key], tensor) for key, tensor in expected.items())


def test_transformer_weights_cover_every_parameter(tiny_iris: str) -> None:
    model = ABotWorldCausalTransformer3DModel.from_config(TRANSFORMER_CONFIG)
    loaded = model.load_weights(load_file(f"{tiny_iris}/diffusion_pytorch_model.safetensors").items())

    assert {name for name, _ in model.named_parameters()} <= loaded
    assert model.config.use_relative_rope
    assert model.config.text_dim == TEXT_ENCODER_CONFIG["d_model"]


def test_text_encoder_and_tokenizer_load_from_the_checkpoint(tiny_iris: str) -> None:
    pipeline = object.__new__(ABotWorldCausalPipeline)
    encoder = ABotWorldCausalPipeline._load_text_encoder(pipeline, tiny_iris, torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(f"{tiny_iris}/google/umt5-xxl", local_files_only=True)

    def encode(prompt: str) -> torch.Tensor:
        tokens = tokenizer(
            [prompt],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        assert int(tokens.input_ids.max()) < TEXT_ENCODER_CONFIG["vocab_size"]
        return encoder(tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state

    with torch.no_grad():
        first, second = encode("a red car"), encode("a blue boat")
    assert first.shape == (1, 512, TEXT_ENCODER_CONFIG["d_model"])
    assert torch.isfinite(first).all()
    assert not torch.equal(first, second)


def test_vae_loads_with_the_released_latent_contract(tiny_iris: str, monkeypatch) -> None:
    monkeypatch.setattr(DistributedAutoencoderKLWan, "init_distributed", lambda self: None)
    vae = ABotWorldCausalPipeline._load_vae(object.__new__(ABotWorldCausalPipeline), tiny_iris, torch.float32)
    assert {key: vae.config[key] for key in VAE_CONFIG} == VAE_CONFIG
    assert vae.config.z_dim == 48
    assert vae.config.scale_factor_spatial == 16

    video = torch.randn(1, 3, 1, 32, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        latents = vae.encode(video).latent_dist.mode()
        decoded = vae.decode(latents).sample
    assert latents.shape == (1, 48, 1, 2, 2)
    assert decoded.shape == video.shape
    assert torch.isfinite(decoded).all()


def test_pipeline_initializes_from_the_checkpoint(tiny_iris: str, build_pipeline) -> None:
    pipeline = build_pipeline(tiny_iris)
    assert pipeline.text_encoder.config.d_model == pipeline.transformer.config.text_dim


def test_text_width_mismatch_between_loadable_components_is_rejected(tiny_iris: str, tmp_path, build_pipeline) -> None:
    model_dir = shutil.copytree(tiny_iris, tmp_path / "mismatch")
    text_dim = 2 * TEXT_ENCODER_CONFIG["d_model"]
    (model_dir / "config.json").write_text(json.dumps({**TRANSFORMER_CONFIG, "text_dim": text_dim}))
    weights = load_file(model_dir / "diffusion_pytorch_model.safetensors")
    weights["text_embedding.0.weight"] = torch.zeros(DIM, text_dim, dtype=torch.bfloat16)
    save_file(weights, model_dir / "diffusion_pytorch_model.safetensors")

    pipeline = object.__new__(ABotWorldCausalPipeline)
    encoder = ABotWorldCausalPipeline._load_text_encoder(pipeline, str(model_dir), torch.float32)
    transformer = ABotWorldCausalPipeline._create_transformer(pipeline, str(model_dir))
    loaded = transformer.load_weights(load_file(model_dir / "diffusion_pytorch_model.safetensors").items())
    assert {name for name, _ in transformer.named_parameters()} <= loaded

    d_model = encoder.config.d_model
    with pytest.raises(ValueError, match=rf"d_model={d_model}, transformer text_dim={text_dim}"):
        build_pipeline(str(model_dir))


def test_released_checkpoints_keep_the_original_geometry(tmp_path) -> None:
    config = _umt5_encoder_config(str(tmp_path))
    assert (config.d_model, config.num_layers, config.num_heads, config.vocab_size) == (4096, 24, 64, 256384)
    assert _read_config_overrides(str(tmp_path), _VAE_CONFIG_FILE, _VAE_OVERRIDABLE) == {}
    assert OmniAutoencoderKLWan.wan22_config()["base_dim"] == 160
    assert OmniAutoencoderKLWan.wan22_config()["decoder_base_dim"] == 256


def test_sidecars_override_only_the_widths(tmp_path) -> None:
    (tmp_path / _TEXT_ENCODER_CONFIG_FILE).write_text(json.dumps(TEXT_ENCODER_CONFIG))
    config = _umt5_encoder_config(str(tmp_path))
    assert (config.d_model, config.num_layers) == (TEXT_ENCODER_CONFIG["d_model"], TEXT_ENCODER_CONFIG["num_layers"])
    assert config.feed_forward_proj == "gated-gelu"


@pytest.mark.parametrize(
    ("filename", "allowed", "payload"),
    [
        (_VAE_CONFIG_FILE, _VAE_OVERRIDABLE, {"z_dim": 16}),
        (_VAE_CONFIG_FILE, _VAE_OVERRIDABLE, {"num_res_blocks": 1}),
        (_TEXT_ENCODER_CONFIG_FILE, _TEXT_ENCODER_OVERRIDABLE, {"feed_forward_proj": "relu"}),
        (_TEXT_ENCODER_CONFIG_FILE, _TEXT_ENCODER_OVERRIDABLE, [1, 2]),
        (_TEXT_ENCODER_CONFIG_FILE, _TEXT_ENCODER_OVERRIDABLE, {"num_layers": "2"}),
        (_VAE_CONFIG_FILE, _VAE_OVERRIDABLE, {"base_dim": True}),
        (_VAE_CONFIG_FILE, _VAE_OVERRIDABLE, {"base_dim": 0}),
    ],
)
def test_sidecars_reject_invalid_overrides(tmp_path, filename, allowed, payload) -> None:
    (tmp_path / filename).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=filename):
        _read_config_overrides(str(tmp_path), filename, allowed)


def test_vae_names_invert_the_released_checkpoint_conversion() -> None:
    with torch.device("meta"):
        vae = OmniAutoencoderKLWan.from_config(OmniAutoencoderKLWan.wan22_config())
    names = list(vae.state_dict())
    source = {wan22_vae_original_name(name): torch.tensor(index) for index, name in enumerate(names)}

    converted = _fix_wan22_residual_vae_keys(source, convert_wan_vae_to_diffusers(source))

    assert {name: int(tensor) for name, tensor in converted.items()} == {name: i for i, name in enumerate(names)}
