# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for MiniCPM-o 5.5 duplex encoder placement."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime as Runtime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("name", ["minicpmo_5_5_duplex_epd_l20x.yaml", "minicpmo_5_5_duplex_epd.yaml"])
def test_aligned_config(monkeypatch, name):
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", raising=False)
    deploy = load_deploy_config(get_deploy_config_path(name))
    pipeline = resolve_pipeline_config("minicpmo_5_5", SimpleNamespace(text_model_type="qwen3_5_moe_text"))
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert [stage.yaml_runtime.get("devices") for stage in stages] == [None, "1", "1"]
    assert deploy.duplex_session.max_sessions == 64
    thinker = stages[0].yaml_engine_args
    assert thinker["additional_config"]["minicpmo_duplex_split_encoders"] is True
    assert thinker["tensor_parallel_size"] == 1
    assert thinker["max_num_batched_tokens"] == 2048
    assert thinker["max_model_len"] == 32768
    assert thinker["additional_config"]["minicpmo_duplex_max_prefill_admissions"] == 2
    hf = thinker["hf_overrides"]
    assert hf["duplex_audio_encoder_cuda_graph_batch_sizes"] == [1, 2]
    assert hf["duplex_audio_encoder_cuda_graph_cache_buckets"] == [250, 500, 750, 900, *range(950, 1401, 50)]


def test_ordinary_duplex_keeps_encoders_on_thinker(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", raising=False)
    deploy = load_deploy_config(get_deploy_config_path("minicpmo_5_5.yaml"))
    pipeline = resolve_pipeline_config("minicpmo_5_5", SimpleNamespace(text_model_type="qwen3_5_moe_text"))
    thinker = merge_pipeline_deploy(pipeline, deploy)[0]
    assert thinker.yaml_runtime["devices"] == "0"
    assert not thinker.yaml_engine_args["additional_config"].get("minicpmo_duplex_split_encoders")


def test_split_keeps_language_inputs_on_first_device(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    helper = Runtime.__new__(Runtime)
    helper.configure_split(torch.device("cuda:0"), 1)
    assert helper._model_device() == torch.device("cuda:0")
    assert torch.device(helper.device) == helper.encoder_device == torch.device("cuda:1")


@pytest.mark.parametrize(
    ("device", "world_size", "visible"),
    [("cpu", 1, 2), ("cuda:1", 1, 2), ("cuda:0", 2, 2), ("cuda:0", 1, 1), ("cuda:0", 1, 3)],
)
def test_split_rejects_unsupported_layout(monkeypatch, device, world_size, visible):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: visible)
    helper = Runtime.__new__(Runtime)
    with pytest.raises(ValueError, match="TP=1 Thinker"):
        helper.configure_split(torch.device(device), world_size)
    assert helper.encoder_device is None


def test_encoder_outputs_and_placement():
    helper = Runtime.__new__(Runtime)
    helper.encoder_device = helper.decoder_device = torch.device("cpu")
    t = torch.tensor([1], dtype=torch.bfloat16)
    assert helper.transfer_embeddings([[t], None])[0][0] is t
    assert helper.transfer_embeddings([None]) == [None]
    helper.encoder_device = torch.device("meta")
    with pytest.raises(RuntimeError, match="Unexpected encoder output device"):
        helper.transfer_embeddings([[t]])
