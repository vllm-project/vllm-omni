# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("group_size", [64, 128])
def test_refiner_dequantize_preserves_int8_groups(group_size):
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear

    layer = Int8Linear(3 * group_size, 4, group_size=group_size)
    generator = torch.Generator().manual_seed(42)
    weights = torch.randint(-128, 128, layer.weight.shape, dtype=torch.int8, generator=generator)
    scales = torch.rand(layer.weight_scale.shape, generator=generator)
    layer.weight.copy_(weights)
    layer.weight_scale.copy_(scales)
    expected = weights.float() * scales.repeat_interleave(group_size, dim=1)
    actual = layer.dequantize_weight(torch.device("cpu"))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight, weights)
    torch.testing.assert_close(layer.weight_scale, scales)


@pytest.mark.parametrize("rank", [0, 1])
def test_refiner_tp_slices_preserve_group_scales(tmp_path, monkeypatch, rank):
    from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: rank)
    full = GatedMLP(128, 320, quantized=True)
    local = GatedMLP(128, 320, quantized=True, tp_group=object())
    rng = torch.Generator().manual_seed(42)
    for layer in (full.linear_fc1, full.linear_fc2):
        layer.weight.random_(-127, 128, generator=rng)
        layer.weight_scale.uniform_(0.001, 0.02, generator=rng)
    path = tmp_path / "model.safetensors"
    save_file(full.state_dict(), path)
    load_weights(local, path, tp_rank=rank, tp_size=2)
    part = slice(0, 192) if rank == 0 else slice(192, 320)
    fc1 = full.linear_fc1.dequantize_weight(torch.device("cpu")).view(2, 320, 128)
    fc2 = full.linear_fc2.dequantize_weight(torch.device("cpu"))
    torch.testing.assert_close(
        local.linear_fc1.dequantize_weight(torch.device("cpu")), fc1[:, part].flatten(0, 1), rtol=0, atol=0
    )
    torch.testing.assert_close(local.linear_fc2.dequantize_weight(torch.device("cpu")), fc2[:, part], rtol=0, atol=0)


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


@pytest.mark.parametrize("rank", range(4))
def test_ep_reassembles_bf16_before_online_loading(tmp_path, rank):
    model = nn.Module()
    source = {}
    for name, shape in (("linear_fc1", (8, 3, 8)), ("linear_fc2", (8, 8, 3))):
        projection = nn.Module()
        projection.ep_merge_axis = 2 if name == "linear_fc1" else 1
        projection.register_buffer("weight", torch.empty(2, *shape[1:], dtype=torch.bfloat16, device="meta"))
        setattr(model, name, projection)
        values = torch.arange(192, dtype=torch.bfloat16).view(shape)
        source[f"{name}.weight"] = torch.stack(values.chunk(4, dim=2 if name == "linear_fc1" else 1))

    def online_loader(target, value):
        assert target is model.linear_fc1.weight
        model.linear_fc1.weight = value
        model.linear_fc1.register_buffer("scale", torch.ones(2))

    model.linear_fc1.weight.weight_loader = online_loader
    path = tmp_path / "model.safetensors"
    save_file(source, path)
    load_weights(model, path, tp_rank=rank, tp_size=4)
    expected = torch.arange(192, dtype=torch.bfloat16).view(4, 2, 24)[rank]
    torch.testing.assert_close(model.linear_fc1.weight, expected.view(2, 3, 8))
    torch.testing.assert_close(model.linear_fc2.weight, expected.view(2, 8, 3))
    torch.testing.assert_close(model.linear_fc1.scale, torch.ones(2))
