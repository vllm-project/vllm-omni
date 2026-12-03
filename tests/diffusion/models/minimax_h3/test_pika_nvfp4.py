# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native routing and the fixed, already-merged Pika NVFP4 checkpoint."""

import json

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_model_class_name
from vllm_omni.diffusion.models.minimax_h3 import pika_checkpoint, pipeline_pika_h3
from vllm_omni.diffusion.models.minimax_h3.pika_checkpoint import PikaNVFP4Checkpoint
from vllm_omni.model_executor.models.minimax_h3.checkpoint import is_minimax_h3_modular
from vllm_omni.model_extras.pika_h3 import PIKA_NVFP4_MODEL_ID, PIKA_NVFP4_REVISION

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _packed_release(root, task):
    component = "transformer_ref" if task == "ref2va" else "transformer"
    (root / component).mkdir(parents=True)
    (root / component / "config.json").write_text(json.dumps({"hidden_size": 5376, "num_layers": 50}))
    (root / component / "nvfp4_weights.safetensors").touch()
    (root / "modular_model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}))
    marker = {
        "format_version": 1,
        "merged": {
            task: {
                "trunk": component,
                "release_id": f"pika-flex-{task}-v1",
                "adapter_sha256": pika_checkpoint._ADAPTER_DIGESTS[task],
            }
        },
    }
    (root / pika_checkpoint.PIKA_MERGED_MARKER).write_text(json.dumps(marker))
    return marker


@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
def test_packed_release_discovery_and_partition(tmp_path, task):
    _packed_release(tmp_path, task)
    checkpoint = PikaNVFP4Checkpoint.resolve(str(tmp_path), task_type=task, revision=None)
    assert checkpoint.partition == task
    assert checkpoint.spec.denoise_steps == 6
    assert checkpoint.release_metadata()["base_schedule"] == [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0]
    assert resolve_model_class_name(str(tmp_path)) == "PikaH3Pipeline"
    assert resolve_model_class_name(PIKA_NVFP4_MODEL_ID) == "PikaH3Pipeline"
    assert is_minimax_h3_modular(str(tmp_path))


def test_nvfp4_resolver_pins_weights_and_downloads_only_selected_trunk(tmp_path, monkeypatch):
    _packed_release(tmp_path, "ref2va")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(pika_checkpoint, "download_weights_from_hf_specific", download)
    PikaNVFP4Checkpoint.resolve(PIKA_NVFP4_MODEL_ID, task_type="ref2va", revision=None)
    assert calls[0]["revision"] == PIKA_NVFP4_REVISION
    assert calls[0]["require_all"] is True
    assert "transformer_ref/**" in calls[0]["allow_patterns"]
    assert "transformer/**" not in calls[0]["allow_patterns"]
    assert "fl2va/*" not in calls[0]["allow_patterns"]


@pytest.mark.parametrize("field,value", [("adapter_sha256", "0" * 64), ("trunk", "transformer_ref")])
def test_nvfp4_rejects_unmatched_merged_adapters(tmp_path, field, value):
    marker = _packed_release(tmp_path, "fl2va")
    marker["merged"]["fl2va"][field] = value
    (tmp_path / pika_checkpoint.PIKA_MERGED_MARKER).write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="original merged adapter"):
        PikaNVFP4Checkpoint.resolve(str(tmp_path), task_type="fl2va", revision=None)


def test_nvfp4_pipeline_does_not_load_the_pika_adapter_twice(tmp_path, monkeypatch):
    _packed_release(tmp_path, "ref2va")
    config = OmniDiffusionConfig(model=str(tmp_path), task_type="ref2va")
    config.enrich_config()
    captured = []
    monkeypatch.setattr(
        pipeline_pika_h3.MiniMaxH3Pipeline, "__init__", lambda self, **kwargs: captured.append(kwargs["od_config"])
    )
    pipeline = pipeline_pika_h3.PikaH3Pipeline(od_config=config)
    assert captured == [config]
    assert config.model_class_name == "PikaH3Pipeline"
    assert config.model == str(tmp_path)
    assert config.lora_path is None
    assert config.tf_model_config.hidden_size == 5376
    assert pipeline._pika_checkpoint.transformer_component == "transformer_ref"
    assert pipeline._fixed_pika_spec.task == "ref2va"
