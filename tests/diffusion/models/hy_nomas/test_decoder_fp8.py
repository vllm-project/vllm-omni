# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
import torch
from safetensors.torch import save_file
from vllm.platforms import current_platform

from vllm_omni.diffusion.models.hy_nomas.decoder import PixelUMMArchitecture, PixelUMMDecoder
from vllm_omni.diffusion.models.hy_nomas.decoder_fp8 import validate_fp8_checkpoint

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_fp8_requires_native_compute(tmp_path, monkeypatch):
    monkeypatch.setattr(current_platform, "supports_fp8", lambda: False)
    with pytest.raises(ValueError, match="native FP8 hardware"):
        PixelUMMDecoder(fp8_checkpoint=tmp_path / "checkpoint.safetensors")


@pytest.fixture
def checkpoint():
    arch = PixelUMMArchitecture(hidden_size=256, intermediate_size=512, num_layers=1, num_heads=2, num_kv_heads=1)
    projections = {
        "attn.q_proj": (256, 256),
        "attn.o_proj": (256, 256),
        "mlp.gate_proj": (512, 256),
        "mlp.up_proj": (512, 256),
        "mlp.down_proj": (256, 512),
    }
    state = {
        f"decoder.layers.0.attn.{kv}_proj.weight": torch.zeros(128, 256, dtype=torch.bfloat16) for kv in ("k", "v")
    }
    manifest = []
    for name, (n, k) in projections.items():
        prefix = f"decoder.layers.0.{name}"
        manifest.append(prefix + ".weight")
        state[prefix + ".fp8_weight"] = torch.zeros(n, k, dtype=torch.float8_e4m3fn)
        state[prefix + ".fp8_scale"] = torch.ones(n // 128, k // 128, dtype=torch.float32)
    metadata = {
        "format": "pixelumm_fp8_bf16_single_v1",
        "quantized_layers": "5",
        "block_size": "128",
        "scale_dtype": "float32",
        "weight_dtype": "float8_e4m3fn",
        "quantized_source_keys": json.dumps(manifest),
    }
    return arch, state, metadata


@pytest.mark.parametrize("error", [None, "block_size", "manifest", "shape", "dtype", "missing", "bf16_duplicate", "kv"])
def test_serialized_decoder_format(tmp_path, checkpoint, error):
    arch, state, metadata = checkpoint
    prefix = "decoder.layers.0.attn.q_proj."
    if error == "block_size":
        metadata["block_size"] = "64"
    elif error == "manifest":
        names = json.loads(metadata["quantized_source_keys"])
        metadata["quantized_source_keys"] = json.dumps(names + names[:1])
    elif error == "shape":
        state[prefix + "fp8_scale"] = torch.ones(4)
    elif error == "dtype":
        state[prefix + "fp8_scale"] = state[prefix + "fp8_scale"].bfloat16()
    elif error == "missing":
        del state[prefix + "fp8_weight"]
    elif error == "bf16_duplicate":
        state[prefix + "weight"] = torch.ones(256, 256, dtype=torch.bfloat16)
    elif error == "kv":
        state["decoder.layers.0.attn.k_proj.weight"] = torch.ones(128, 256)
    path = tmp_path / "weights.safetensors"
    save_file(state, str(path), metadata=metadata)
    if error:
        with pytest.raises(ValueError, match="PixelUMM FP8"):
            validate_fp8_checkpoint(path, arch)
    else:
        validate_fp8_checkpoint(path, arch)
