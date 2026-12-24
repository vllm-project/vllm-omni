# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from vllm.config import LoadConfig

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.sensenova_u1.pipeline_sensenova_u1 import SenseNovaU1Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

LOAD_PATH_TENSORS = {
    "plain": ("language_model.model.layers.0.mlp.down_proj.weight", (4, 4)),
    "stacked": ("language_model.model.layers.0.self_attn.q_proj.weight", (4, 4)),
    "expert": ("language_model.model.layers.0.mlp.experts.0.gate_proj.weight", (8, 4)),
}


class _Stub(SenseNovaU1Pipeline):
    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        nn.Module.__init__(self)
        layer = nn.Module()
        layer.mlp, layer.self_attn = nn.Module(), nn.Module()
        layer.mlp.down_proj, layer.mlp.experts, layer.self_attn.qkv_proj = nn.Module(), nn.Module(), nn.Module()
        layer.mlp.down_proj.weight = nn.Parameter(torch.zeros(4, 4, dtype=dtype), requires_grad=False)
        layer.self_attn.qkv_proj.weight = nn.Parameter(torch.zeros(12, 4, dtype=dtype), requires_grad=False)
        layer.self_attn.qkv_proj.weight.weight_loader = lambda param, weight, shard_id: None
        layer.mlp.experts.w13_weight = nn.Parameter(torch.zeros(1, 8, 4, dtype=dtype), requires_grad=False)
        layer.mlp.experts.w13_weight.weight_loader = lambda param, weight, name, **kwargs: True
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.layers = nn.ModuleList([layer])

    def get_expert_mapping(self):
        return [("experts.w13_weight", "experts.0.gate_proj.weight", 0, "w1")]


@pytest.mark.parametrize("path", LOAD_PATH_TENSORS)
@pytest.mark.parametrize(
    ("checkpoint_dtype", "param_dtype"),
    [(torch.int8, torch.bfloat16), (torch.float8_e4m3fn, torch.bfloat16), (torch.int8, torch.float8_e4m3fn)],
    ids=["int8-to-bf16", "fp8-to-bf16", "int8-to-fp8"],
)
def test_rejects_8bit_weight_for_param_of_other_dtype(path, checkpoint_dtype, param_dtype):
    name, shape = LOAD_PATH_TENSORS[path]
    with pytest.raises(ValueError, match="pre-quantized weights"):
        _Stub(dtype=param_dtype).load_weights([(name, torch.ones(shape).to(checkpoint_dtype))])


def test_guard_passes_bf16_and_same_dtype_8bit_tensors():
    assert len(_Stub().load_weights([(n, torch.ones(s).bfloat16()) for n, s in LOAD_PATH_TENSORS.values()])) == 3
    fp8, fp8_params = torch.ones(4, 4).to(torch.float8_e4m3fn), _Stub(dtype=torch.float8_e4m3fn)
    fp8_params.load_weights([(LOAD_PATH_TENSORS["plain"][0], fp8)])
    assert torch.equal(fp8_params.language_model.model.layers[0].mlp.down_proj.weight.float(), fp8.float())


def _write_checkpoint(path, kind):
    torch.manual_seed(0)
    tensors = {}
    for name, shape in LOAD_PATH_TENSORS.values():
        w = torch.randn(shape) * 0.02
        if kind == "bf16":
            tensors[name] = w.bfloat16()
            continue
        scale = w.abs().amax(dim=1, keepdim=True) / (127 if kind == "int8" else 448)
        q = torch.round(w / scale).to(torch.int8) if kind == "int8" else (w / scale).to(torch.float8_e4m3fn)
        tensors |= {name: q, name + "_scale": scale}
    save_file(tensors, str(path))
    return tensors


def _load_folder(folder):
    model = _Stub()
    model.weights_sources = [DiffusersPipelineLoader.ComponentSource(str(folder), None, None, fall_back_to_pt=False)]
    config = OmniDiffusionConfig(model=str(folder), dtype=torch.bfloat16)
    DiffusersPipelineLoader(LoadConfig(load_format="auto"), config).load_weights(model)
    return model


def test_loader_loads_bf16_only_folder(tmp_path):
    expected = _write_checkpoint(tmp_path / "SenseNova-U1.6-BF16.safetensors", "bf16")
    model = _load_folder(tmp_path)
    plain = LOAD_PATH_TENSORS["plain"][0]
    assert torch.equal(model.language_model.model.layers[0].mlp.down_proj.weight, expected[plain])


@pytest.mark.parametrize(
    "files",
    [
        {"SenseNova-U1.6-BF16": "bf16", "SenseNova-U1.6-INT8-ConvRot-W8A8": "int8"},
        {"SenseNova-U1.6-BF16": "bf16", "SenseNova-U1.6-FP8-E4M3FN-W8A8": "fp8"},
        {"SenseNova-U1.6-FP8-E4M3FN-W8A8": "fp8"},
        {"a-int8": "int8", "b-bf16": "bf16"},
    ],
    ids=["native-bf16-int8", "native-bf16-fp8", "native-fp8-only", "int8-read-before-bf16"],
)
def test_loader_rejects_folder_with_8bit_checkpoint(tmp_path, files):
    for stem, kind in files.items():
        _write_checkpoint(tmp_path / f"{stem}.safetensors", kind)
    with pytest.raises(ValueError, match="SenseNova-U1.6-8B-MoT-Native"):
        _load_folder(tmp_path)
