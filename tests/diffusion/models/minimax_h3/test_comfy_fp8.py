# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm_omni.diffusion.models.minimax_h3.comfy_fp8 import (
    ComfyAdaLN,
    ComfyFP8Checkpoint,
    ComfyTimeTable,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    save_file({"rope.inv_freq": torch.tensor([1.0, 0.5])}, tmp_path / "base.safetensors")
    index = {"weight_map": {"rope.inv_freq": "base.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    path = tmp_path / "comfy.safetensors"
    weight = torch.tensor([[1.0, -2.0]]).to(torch.float8_e4m3fn)
    save_file(
        {
            "adaln_t_table": torch.arange(1025).float().unsqueeze(1).repeat(1, 8),
            "blocks.0.attn.qkv_proj.weight": weight,
            "blocks.0.attn.qkv_proj.weight_scale": torch.tensor(0.25),
            "blocks.0.attn.qkv_proj.input_scale": torch.tensor(0.5),
            "blocks.0.attn.qkv_proj.comfy_quant": torch.zeros(1, dtype=torch.uint8),
            "blocks.0.mlp.fc2.weight": weight.clone(),
            "blocks.0.mlp.fc2.weight_scale": torch.tensor(3.0),
            "token_refiner.blocks.0.mlp.fc2.weight": weight.bfloat16(),
        },
        path,
    )
    return path


def test_comfy_weight_stream(checkpoint: Path) -> None:
    original = load_file(checkpoint)
    converted = dict(ComfyFP8Checkpoint(checkpoint, checkpoint.parent).adapt(original.items()))
    torch.testing.assert_close(converted["rope.inv_freq"], torch.tensor([1.0, 0.5]))
    qkv = "blocks.0.attn.qkv_proj."
    torch.testing.assert_close(converted[qkv + "weight"], original[qkv + "weight"].view(torch.uint8))
    torch.testing.assert_close(converted[qkv + "comfy_weight_scale"], torch.tensor([0.25]))
    torch.testing.assert_close(converted[qkv + "comfy_input_scale"], torch.tensor([0.5]))
    assert qkv + "comfy_quant" not in converted
    assert "blocks.0.mlp.fc2.weight_scale" not in converted
    torch.testing.assert_close(converted["blocks.0.mlp.fc2.weight"], torch.tensor([[3.0, -6.0]], dtype=torch.bfloat16))
    refiner = "token_refiner.blocks.0.mlp.fc2.weight"
    torch.testing.assert_close(converted[refiner], original[refiner])


def test_comfy_time_projection(checkpoint: Path) -> None:
    converted = dict(ComfyFP8Checkpoint(checkpoint, checkpoint.parent).adapt(load_file(checkpoint).items()))
    table = ComfyTimeTable()
    table.load_state_dict({"table": converted["time_embedder.table"]})
    projection = ComfyAdaLN(1)
    projection.load_state_dict({"weight": torch.ones(1, 8), "bias": torch.ones(1)})
    time = torch.tensor([0.0, 0.5 / 1024, 1.0])
    torch.testing.assert_close(projection(table(time)), torch.tensor([[1.0], [5.0], [8193.0]], dtype=torch.bfloat16))


def test_reject_unpruned_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "unpruned.safetensors"
    save_file({"time_embedder.proj_in.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="adaln_t_table"):
        ComfyFP8Checkpoint(path, tmp_path)


def test_reject_wrong_projection_dtype(checkpoint: Path) -> None:
    source = ComfyFP8Checkpoint(checkpoint, checkpoint.parent)
    with pytest.raises(ValueError, match="E4M3"):
        dict(source.adapt([("blocks.0.mlp.fc1.weight", torch.ones(1))]))


@pytest.mark.parametrize(
    "parallel",
    [
        pytest.param({}, id="single"),
        pytest.param({"ulysses_degree": 4, "text_encoder_tp_size": 4}, id="sp4"),
        pytest.param({"ulysses_degree": 8, "text_encoder_tp_size": 8}, id="sp8"),
        pytest.param({"tensor_parallel_size": 2}, id="tp"),
        pytest.param({"data_parallel_size": 2}, id="dp"),
        pytest.param({"pipeline_parallel_size": 2}, id="pp"),
        pytest.param({"ring_degree": 2}, id="ring"),
        pytest.param({"allgather_degree": 2}, id="allgather"),
        pytest.param({"use_hsdp": True, "hsdp_shard_size": 2}, id="hsdp"),
        pytest.param({"tensor_parallel_size": 2, "ulysses_degree": 2}, id="tp-sp"),
    ],
)
def test_comfy_parallel_config_reaches_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel) -> None:
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline

    model = tmp_path / "FL2VA"
    model.mkdir()
    (model / "model_index.json").write_text('{"_minimax_h3": {"partition": "fl2va"}}')
    monkeypatch.setattr(pipeline, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline, "is_a5", lambda device: True)
    config = OmniDiffusionConfig(
        model=str(model),
        task_type="fl2va",
        parallel_config=DiffusionParallelConfig(**parallel),
        additional_config={"minimax_h3_comfy_fp8_path": str(tmp_path / "missing.safetensors")},
    )
    with pytest.raises(ValueError, match="must point to a local"):
        pipeline.MiniMaxH3Pipeline(od_config=config)
