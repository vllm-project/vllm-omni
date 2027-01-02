# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _VideoModel(nn.Module):
    @classmethod
    def load_config(cls, path):
        return {}

    @classmethod
    def from_config(cls, config, **kwargs):
        model = cls()
        model.encoder = nn.Linear(2, 2, bias=False)
        model.quant_conv = nn.Linear(2, 2, bias=False)
        model.post_quant_conv = nn.Linear(2, 2, bias=False)
        model.decoder = nn.Linear(2, 2, bias=False)
        model.decoder.register_buffer("inv_freq", torch.arange(2, dtype=torch.float32), persistent=False)
        model.decoder.register_buffer("scale", torch.tensor(1 / 3), persistent=False)
        model.decoder.register_buffer("mask_token", torch.zeros(2))
        assert all(p.is_meta for p in model.parameters())
        return model, {}


class _VideoComponent(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


@pytest.fixture
def video_weights(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import vae

    monkeypatch.setattr(sys.modules[__name__], "_SOURCE_CLASSES", {"VideoModel": _VideoModel}, raising=False)
    monkeypatch.setattr(vae, "get_class_from_dynamic_module", lambda *args: _VideoComponent)
    config = {
        "auto_map": {"AutoModel": "modeling_vae.VideoComponent"},
        "source_class_name": "VideoModel",
        "source_path": ".",
        "source_safetensors_path": "model.safetensors",
        "latent_channels": 1,
        "latents_mean": [0.0],
        "latents_std": [1.0],
        "vae_clip_length": 17,
        "vae_token_drop": 0,
        "vae_encoder_tiling": 1,
        "vae_decoder_tiling": 1,
        "vae_parallel_tiling": 0,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 32,
        "vae_encoder_parallel": 0,
        "vae_decoder_parallel": 0,
        "vae_chunk_dim": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return {
        "encoder.weight": torch.ones(2, 2),
        "quant_conv.weight": torch.ones(2, 2),
        "post_quant_conv.weight": torch.eye(2),
        "decoder.weight": torch.full((2, 2), 1 / 3),
        "decoder.mask_token": torch.full((2,), 1 / 3),
    }


@pytest.mark.parametrize("build_fp32", [False, True])
def test_file_backed_decoder_preserves_build_precision(tmp_path, video_weights, build_fp32):
    from vllm_omni.diffusion.models.minimax_h3 import vae

    save_file(video_weights, tmp_path / "model.safetensors")
    with set_default_torch_dtype(torch.bfloat16):
        video = vae.MiniMaxH3VideoVAE(
            str(tmp_path),
            device=torch.device("cpu"),
            trust_remote_code=True,
            decode_only=True,
            file_backed=True,
            build_fp32=build_fp32,
        )
        assert torch.get_default_dtype() == torch.bfloat16

    expected = torch.tensor(1 / 3, dtype=torch.float32 if build_fp32 else torch.bfloat16).float()
    decoder = video.model.decoder
    for value in (decoder.weight, decoder.mask_token, decoder.scale):
        torch.testing.assert_close(value, expected.expand_as(value), rtol=0, atol=0)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("encode_only", [False, True], ids=["decoder", "encoder"])
def test_file_backed_video_vae_binds_only_requested_weights(tmp_path, monkeypatch, video_weights, missing, encode_only):
    from vllm_omni.diffusion.models.minimax_h3 import vae

    required = "quant_conv.weight" if encode_only else "post_quant_conv.weight"
    if missing:
        del video_weights[required]
    save_file(video_weights, tmp_path / "model.safetensors")
    mapped = {}

    @contextmanager
    def track_mappings(*args, **kwargs):
        with safe_open(*args, **kwargs) as checkpoint:

            def get_tensor(name):
                mapped[name] = checkpoint.get_tensor(name)
                return mapped[name]

            yield SimpleNamespace(keys=checkpoint.keys, get_tensor=get_tensor)

    monkeypatch.setattr(vae, "safe_open", track_mappings)
    kwargs = dict(
        device=torch.device("cpu"),
        encode_only=encode_only,
        decode_only=not encode_only,
        file_backed=True,
        pin_memory=False,
    )
    with pytest.raises(ValueError, match="trust-remote-code"):
        vae.MiniMaxH3VideoVAE(str(tmp_path), **kwargs)
    if missing:
        with pytest.raises(RuntimeError, match=required):
            vae.MiniMaxH3VideoVAE(str(tmp_path), trust_remote_code=True, **kwargs)
        return

    video = vae.MiniMaxH3VideoVAE(str(tmp_path), trust_remote_code=True, **kwargs)
    if encode_only:
        assert not hasattr(video.model, "decoder") and not hasattr(video.model, "post_quant_conv")
        assert set(mapped) == {"encoder.weight", "quant_conv.weight"}
    else:
        assert not hasattr(video.model, "encoder") and not hasattr(video.model, "quant_conv")
        assert set(mapped) == {"decoder.weight", "post_quant_conv.weight", "decoder.mask_token"}
        torch.testing.assert_close(video.model.decoder.inv_freq, torch.tensor([0.0, 1.0]))
    for name, tensor in video.model.state_dict().items():
        assert tensor.data_ptr() == mapped[name].data_ptr()
        torch.testing.assert_close(tensor, video_weights[name])
