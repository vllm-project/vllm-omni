# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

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


def test_bf16_and_matching_8bit_weights_still_load():
    assert len(_Stub().load_weights([(n, torch.ones(s).bfloat16()) for n, s in LOAD_PATH_TENSORS.values()])) == 3
    fp8, serialized_fp8 = torch.ones(4, 4).to(torch.float8_e4m3fn), _Stub(dtype=torch.float8_e4m3fn)
    serialized_fp8.load_weights([(LOAD_PATH_TENSORS["plain"][0], fp8)])
    assert torch.equal(serialized_fp8.language_model.model.layers[0].mlp.down_proj.weight.float(), fp8.float())


def test_native_folder_with_bf16_and_int8_copies(tmp_path):
    name, w = LOAD_PATH_TENSORS["plain"][0], torch.randn(4, 4) * 0.02
    scale = w.abs().amax(dim=1, keepdim=True) / 127
    save_file({name: w.bfloat16()}, str(tmp_path / "SenseNova-U1.6-BF16.safetensors"))
    int8 = {name: torch.round(w / scale).to(torch.int8), name + "_scale": scale}
    save_file(int8, str(tmp_path / "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"))
    weights = [item for path in sorted(tmp_path.glob("*.safetensors")) for item in load_file(path).items()]
    with pytest.raises(ValueError, match="SenseNova-U1.6-8B-MoT-Native"):
        _Stub().load_weights(weights)
