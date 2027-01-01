# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.magi2 import text_encoder

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("error", [None, "missing", "dtype"])
def test_text_encoder_preserves_mxfp8_shards_and_float_layers(tmp_path, monkeypatch, error):
    with torch.device("meta"):
        model = nn.Module()
        model.language_model = nn.Sequential(nn.Linear(64, 8, bias=False, dtype=torch.bfloat16))
        model.visual = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    key = "model.language_model.0.weight"
    scale_key = key + "_scale"
    description = {key: "W8A8_MXFP8", scale_key: "W8A8_MXFP8", "model.visual.weight": "FLOAT"}
    weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scales = torch.arange(120, 136, dtype=torch.uint8).reshape(8, 2)
    visual = torch.randn(4, 8, dtype=torch.bfloat16)
    save_file({key: weight, "model.visual.weight": visual}, tmp_path / "1.safetensors")
    save_file({scale_key: scales.float() if error == "dtype" else scales}, tmp_path / "2.safetensors")
    index = {key: "1.safetensors", "model.visual.weight": "1.safetensors", "lm_head.weight": "unused.safetensors"}
    if error != "missing":
        index[scale_key] = "2.safetensors"
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    if error:
        with pytest.raises(ValueError, match="weight_scale"):
            text_encoder._load_mxfp8_projections(model, tmp_path, description)
        return

    text_encoder._load_mxfp8_projections(model, tmp_path, description)
    assert isinstance(model.visual, nn.Linear)
    torch.testing.assert_close(model.visual.weight, visual)

    def linear(x, w, scale, bias):
        torch.testing.assert_close(w.view(torch.uint8), weight.view(torch.uint8))
        torch.testing.assert_close(scale, scales)
        assert bias is None
        return x[..., :8]

    monkeypatch.setattr(text_encoder, "mxfp8_linear", linear)
    x = torch.randn(1, 3, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(model.language_model(x), x[..., :8])
