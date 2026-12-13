# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_weight_loader_receives_complete_local_matrix(tmp_path):
    with torch.device("meta"):
        model = nn.Module()
        model.fc = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        model.fc.checkpoint_slices = {"weight": (0, 2, 5, 3)}
        model.register_buffer("plain", torch.empty(2))
    loaded = []

    def load_local_weight(param, value):
        assert param is model.fc.weight
        loaded.append(value)
        model.fc.weight = nn.Parameter(value.T.contiguous(), requires_grad=False)
        model.fc.register_buffer("scale", torch.ones(1))

    model.fc.weight.weight_loader = load_local_weight
    path = tmp_path / "model.safetensors"
    full = torch.arange(40, dtype=torch.bfloat16).view(10, 4)
    save_file({"fc.weight": full, "plain": torch.ones(2), "unused": torch.zeros(1)}, path)
    load_weights(model, path, unused_checkpoint_keys={"unused"})
    assert len(loaded) == 1
    local = torch.cat((full[3:5], full[8:10]))
    torch.testing.assert_close(loaded[0], local)
    torch.testing.assert_close(model.fc.weight, local.T)
    torch.testing.assert_close(model.fc.scale, torch.ones(1))
    torch.testing.assert_close(model.plain, torch.ones(2))


@pytest.mark.parametrize(
    ("weights", "error"),
    [
        ({}, "Missing checkpoint weights"),
        ({"other": torch.zeros(2, 2)}, "Unexpected weight"),
        ({"weight": torch.zeros(2, 3)}, "expected stored shape"),
        ({"weight": torch.zeros(2, 2, dtype=torch.int8)}, "expected torch.float32"),
    ],
)
def test_weight_loader_rejects_invalid_checkpoint(tmp_path, weights, error):
    with torch.device("meta"):
        model = nn.Linear(2, 2, bias=False)
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    with pytest.raises(ValueError, match=error):
        load_weights(model, path)


def test_online_loaders_receive_merged_ulysses_and_ep_weights(tmp_path):
    model = nn.Module()
    with torch.device("meta"):
        model.qkv = nn.Linear(4, 12, bias=False, dtype=torch.bfloat16)
        model.qkv.tp_partition = "column"
        model.qkv.checkpoint_merge_tp = True
        for name, axis in (("fc1", 2), ("fc2", 1)):
            layer = nn.Module()
            layer.checkpoint_expert_merge = (2, 8, axis)
            shape = (2, 4, 8) if axis == 2 else (2, 8, 4)
            layer.register_buffer("weight", torch.empty(shape, dtype=torch.bfloat16))
            setattr(model, name, layer)

    loaded = {}

    for name, layer in model.named_children():
        layer.weight.weight_loader = lambda param, value, key=name: loaded.update({key: value})

    qkv = torch.arange(48).reshape(4, 3, 4).bfloat16()
    fc1 = torch.arange(256).reshape(4, 8, 4, 2).bfloat16()
    fc2 = -torch.arange(256).reshape(4, 8, 2, 4).bfloat16()
    path = tmp_path / "model.safetensors"
    save_file({"qkv.weight": qkv, "fc1.weight": fc1, "fc2.weight": fc2}, path)
    load_weights(model, path, tp_rank=1, tp_size=4)

    torch.testing.assert_close(loaded["qkv"], qkv.flatten(0, 1))
    torch.testing.assert_close(loaded["fc1"], fc1[:, 2:4].permute(1, 2, 0, 3).reshape(2, 4, 8))
    torch.testing.assert_close(loaded["fc2"], fc2[:, 2:4].transpose(0, 1).reshape(2, 8, 4))
