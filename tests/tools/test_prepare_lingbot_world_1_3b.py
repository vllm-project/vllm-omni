# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import errno
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.prepare_lingbot_world_1_3b import prepare_checkpoint
from vllm_omni.diffusion.data import resolve_model_class_name
from vllm_omni.diffusion.utils.hf_utils import is_diffusion_model

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_INDEX = "diffusion_pytorch_model.safetensors.index.json"


@pytest.fixture
def checkpoints(tmp_path: Path):
    dit = tmp_path / "native"
    shared = tmp_path / "shared"
    dit.mkdir()
    for component in ("scheduler", "text_encoder", "tokenizer", "vae", "transformer"):
        (shared / component).mkdir(parents=True)
    model_index = {"_class_name": "LingBotWorldCausalDMDPipeline", "_diffusers_version": "0.35.0.dev0"}
    (shared / "model_index.json").write_text(json.dumps(model_index))
    config = {"num_layers": 40, "num_attention_heads": 40, "ffn_dim": 13824, "attention_head_dim": 128}
    (shared / "transformer/config.json").write_text(json.dumps(config))

    patch = "patch_embedding.weight"
    last = "blocks.29.self_attn.v.weight"
    weights = {patch: "model-1.safetensors", last: "model-2.safetensors"}
    reference = {**weights, "blocks.30.self_attn.v.weight": "unused.safetensors"}
    (shared / "transformer" / _INDEX).write_text(json.dumps({"weight_map": reference}))
    (dit / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    save_file({patch: torch.zeros(1536, 36, 1, 2, 2)}, dit / weights[patch])
    save_file({last: torch.ones(1)}, dit / weights[last])
    return dit, shared, tmp_path / "model"


def test_prepare_1_3b_reuses_components_and_native_shards(checkpoints):
    dit, shared, output = checkpoints
    prepare_checkpoint(dit, shared, output)
    assert is_diffusion_model(str(output))
    assert resolve_model_class_name(str(output)) == "LingBotWorldCausalDMDPipeline"
    for component in ("scheduler", "text_encoder", "tokenizer", "vae"):
        assert (output / component).samefile(shared / component)
    transformer = output / "transformer"
    assert json.loads((transformer / "config.json").read_text()) == {
        "num_layers": 30,
        "num_attention_heads": 12,
        "ffn_dim": 8960,
        "attention_head_dim": 128,
    }
    assert json.loads((shared / "transformer/config.json").read_text())["num_layers"] == 40
    index = json.loads((transformer / _INDEX).read_text())
    for name in index["weight_map"].values():
        assert (transformer / name).samefile(dit / name)
    with pytest.raises(FileExistsError):
        prepare_checkpoint(dit, shared, output)
    assert (transformer / "model-2.safetensors").samefile(dit / "model-2.safetensors")


def test_prepare_1_3b_preserves_existing_empty_directory(checkpoints):
    dit, shared, output = checkpoints
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_checkpoint(dit, shared, output)
    assert list(output.iterdir()) == []


def test_prepare_1_3b_cleans_up_failed_assembly_and_allows_retry(checkpoints, monkeypatch):
    dit, shared, output = checkpoints
    before = set(output.parent.iterdir())
    symlink_to = Path.symlink_to
    error = OSError(errno.ENOSPC, "No space left on device")

    def fail_last_shard(path, target, target_is_directory=False):
        if path.name == "model-2.safetensors":
            raise error
        symlink_to(path, target, target_is_directory=target_is_directory)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", fail_last_shard)
        with pytest.raises(OSError) as raised:
            prepare_checkpoint(dit, shared, output)

    assert raised.value is error
    assert set(output.parent.iterdir()) == before
    prepare_checkpoint(dit, shared, output)
    assert (output / "transformer/model-2.safetensors").samefile(dit / "model-2.safetensors")


def test_prepare_1_3b_rejects_missing_projection_before_creating_output(checkpoints):
    dit, shared, output = checkpoints
    save_file({"blocks.29.self_attn.k.weight": torch.ones(1)}, dit / "model-2.safetensors")
    with pytest.raises(ValueError, match="model-2.safetensors"):
        prepare_checkpoint(dit, shared, output)
    assert not output.exists()


def test_prepare_1_3b_rejects_incomplete_index(checkpoints):
    dit, shared, output = checkpoints
    index = dit / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"patch_embedding.weight": "model-1.safetensors"}}))
    with pytest.raises(ValueError, match="blocks.29.self_attn.v.weight"):
        prepare_checkpoint(dit, shared, output)
    assert not output.exists()
