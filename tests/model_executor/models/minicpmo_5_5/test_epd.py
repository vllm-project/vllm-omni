# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for MiniCPM-o 5.5 duplex E/PD switch and encoder placement."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.resolver import _flatten_stage_overrides
from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.epd import move_encoders_to_device
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _resolve_stages(
    monkeypatch, stage_overrides=None, *, session_mode=None, local_full_pipeline=True, deploy_name=None
):
    if session_mode is None:
        monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", session_mode)
    cfg = SimpleNamespace(text_model_type="qwen3_5_moe_text", architectures=["MiniCPMO"])
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: cfg)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: "minicpmo")
    cli_overrides: dict[str, object] = {}
    _flatten_stage_overrides(cli_overrides, stage_overrides)
    structured = StageConfigFactory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides=cli_overrides,
        deploy_config_path=get_deploy_config_path(deploy_name) if deploy_name else None,
    )
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    plugin.configure_pipeline(structured.pipeline_config)
    plugin.configure_resolved_stages(structured.stage_configs, local_full_pipeline=local_full_pipeline)
    return structured


def test_split_encoders_switch_configures_default_epd_layout(monkeypatch):
    structured = _resolve_stages(
        monkeypatch,
        {"0": {"additional_config": {"minicpmo_duplex_split_encoders": True}}},
    )
    stages = structured.stage_configs
    assert [stage.runtime_config.devices for stage in stages] == [None, "1", "1"]
    assert [stage.cache_config.gpu_memory_utilization for stage in stages] == [0.94, 0.15, 0.40]

    projected = [_project_omni_stage_engine_args(stage) for stage in stages]
    thinker = projected[0]
    assert thinker["tensor_parallel_size"] == 1
    assert thinker["max_num_batched_tokens"] == 2048
    assert thinker["max_model_len"] == 32768
    assert thinker["gpu_memory_utilization"] == 0.94
    assert projected[1]["gpu_memory_utilization"] == 0.15
    assert projected[2]["gpu_memory_utilization"] == 0.40

    extra = thinker["additional_config"]
    assert extra["minicpmo_duplex_split_encoders"] is True
    assert extra["minicpmo_duplex_encoder_lookahead"] is True
    assert extra["minicpmo_duplex_max_prefill_admissions"] == 2
    assert extra["minicpmo_duplex_early_cpu_preprocessing"] is True

    hf = thinker["hf_overrides"]
    assert hf["duplex_audio_encoder_cuda_graph_batch_sizes"] == [1, 2]
    assert hf["duplex_audio_encoder_cuda_graph_cache_buckets"] == [250, 500, 750, 900, *range(950, 1401, 50)]


def test_split_prefill_limit_is_independent_of_audio_graph_batches_and_session_capacity(monkeypatch):
    extra = {"minicpmo_duplex_split_encoders": True, "minicpmo_duplex_max_prefill_admissions": 4}
    stages = _resolve_stages(monkeypatch, {"0": {"additional_config": extra}}).stage_configs
    thinker = _project_omni_stage_engine_args(stages[0])
    assert thinker["additional_config"]["minicpmo_duplex_max_prefill_admissions"] == 4
    assert thinker["additional_config"]["minicpmo_duplex_encoder_lookahead"] is True
    assert thinker["hf_overrides"]["duplex_audio_encoder_cuda_graph_batch_sizes"] == [1, 2]
    assert thinker["max_num_seqs"] == 16


def test_split_encoders_switch_preserves_explicit_overrides(monkeypatch):
    structured = _resolve_stages(
        monkeypatch,
        {
            "0": {
                "gpu_memory_utilization": 0.531,
                "max_model_len": 16384,
                "max_num_batched_tokens": 4096,
                "additional_config": {
                    "minicpmo_duplex_split_encoders": True,
                    "minicpmo_duplex_encoder_lookahead": False,
                    "minicpmo_duplex_max_prefill_admissions": 1,
                },
            },
            "1": {"gpu_memory_utilization": 0.085},
            "2": {"gpu_memory_utilization": 0.226},
        },
    )
    stages = structured.stage_configs
    assert [stage.runtime_config.devices for stage in stages] == [None, "1", "1"]
    assert [stage.cache_config.gpu_memory_utilization for stage in stages] == [0.531, 0.085, 0.226]
    assert stages[0].scheduler_config.max_model_len == 16384
    assert stages[0].scheduler_config.max_num_batched_tokens == 4096
    extra = stages[0].runtime_config.additional_config
    assert extra["minicpmo_duplex_split_encoders"] is True
    assert extra["minicpmo_duplex_encoder_lookahead"] is False
    assert extra["minicpmo_duplex_max_prefill_admissions"] == 1


def test_split_preserves_explicit_speech_memory_even_when_equal_to_defaults(monkeypatch):
    stages = _resolve_stages(
        monkeypatch,
        {
            "0": {"additional_config": {"minicpmo_duplex_split_encoders": True}},
            "1": {"gpu_memory_utilization": 0.25},
            "2": {"gpu_memory_utilization": 0.58},
        },
    ).stage_configs
    assert [_project_omni_stage_engine_args(s)["gpu_memory_utilization"] for s in stages[1:]] == [0.25, 0.58]


def test_split_encoders_preserves_h200_thinker_budget(monkeypatch):
    stages = _resolve_stages(
        monkeypatch,
        {"0": {"additional_config": {"minicpmo_duplex_split_encoders": True}}},
        deploy_name="minicpmo_5_5_h200.yaml",
    ).stage_configs
    thinker = _project_omni_stage_engine_args(stages[0])
    assert stages[0].runtime_config.devices is None
    assert thinker["max_model_len"] == 98304
    assert thinker["max_num_batched_tokens"] == 8192
    assert thinker["gpu_memory_utilization"] == 0.91
    assert [stage.cache_config.gpu_memory_utilization for stage in stages[1:]] == [0.15, 0.40]


def test_ordinary_duplex_keeps_encoders_on_thinker(monkeypatch):
    structured = _resolve_stages(monkeypatch)
    stages = structured.stage_configs
    assert [stage.runtime_config.devices for stage in stages] == ["0", "1", "1"]
    assert [stage.cache_config.gpu_memory_utilization for stage in stages] == [0.94, 0.25, 0.58]
    assert stages[0].scheduler_config.max_model_len == 32768
    assert stages[0].scheduler_config.max_num_batched_tokens == 2048
    extra = stages[0].runtime_config.additional_config
    assert not extra.get("minicpmo_duplex_split_encoders")
    assert "minicpmo_duplex_encoder_lookahead" not in extra
    assert extra["minicpmo_duplex_max_prefill_admissions"] == 1


@pytest.mark.parametrize(("early_cpu", "async_scheduling"), [(False, False), (True, True)])
def test_split_keeps_placement_when_lookahead_is_unavailable(monkeypatch, early_cpu, async_scheduling):
    extra = {"minicpmo_duplex_split_encoders": True, "minicpmo_duplex_early_cpu_preprocessing": early_cpu}
    stages = _resolve_stages(
        monkeypatch, {"0": {"additional_config": extra, "async_scheduling": async_scheduling}}
    ).stage_configs
    assert [stage.runtime_config.devices for stage in stages] == [None, "1", "1"]
    resolved = _project_omni_stage_engine_args(stages[0])["additional_config"]
    assert resolved["minicpmo_duplex_split_encoders"] is True
    assert resolved["minicpmo_duplex_encoder_lookahead"] is False


def test_split_encoders_switch_rejects_invalid_configs(monkeypatch):
    with pytest.raises(ValueError, match="minicpmo_duplex_split_encoders must be a boolean"):
        _resolve_stages(monkeypatch, {"0": {"additional_config": {"minicpmo_duplex_split_encoders": "true"}}})
    with pytest.raises(ValueError, match="minicpmo_duplex_encoder_lookahead must be a boolean"):
        _resolve_stages(
            monkeypatch,
            {
                "0": {
                    "additional_config": {
                        "minicpmo_duplex_split_encoders": True,
                        "minicpmo_duplex_encoder_lookahead": 1,
                    }
                }
            },
        )
    with pytest.raises(ValueError, match="single-replica TP=1 Thinker"):
        _resolve_stages(
            monkeypatch,
            {"0": {"additional_config": {"minicpmo_duplex_split_encoders": True}}},
            session_mode="thinker",
        )
    with pytest.raises(ValueError, match="synchronous scheduling"):
        _resolve_stages(
            monkeypatch,
            {
                "0": {
                    "async_scheduling": True,
                    "additional_config": {
                        "minicpmo_duplex_split_encoders": True,
                        "minicpmo_duplex_encoder_lookahead": True,
                    },
                }
            },
        )
    with pytest.raises(ValueError, match="minicpmo_duplex_early_cpu_preprocessing"):
        _resolve_stages(
            monkeypatch,
            {
                "0": {
                    "additional_config": {
                        "minicpmo_duplex_split_encoders": True,
                        "minicpmo_duplex_encoder_lookahead": True,
                        "minicpmo_duplex_early_cpu_preprocessing": False,
                    }
                }
            },
        )


@pytest.mark.parametrize("runtime_cls", [MiniCPMO45Stage0DuplexRuntime, MiniCPMO55Stage0DuplexRuntime])
def test_split_keeps_language_inputs_on_first_device(monkeypatch, runtime_cls):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    helper = runtime_cls.__new__(runtime_cls)
    helper.configure_split(torch.device("cuda:0"), 1)
    assert helper._model_device() == torch.device("cuda:0")
    assert torch.device(helper.device) == helper.encoder_device == torch.device("cuda:1")


def test_split_placement_with_lookahead_explicitly_disabled(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    helper = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
    helper.configure_split(torch.device("cuda:0"), 1)
    assert (
        helper.configure_lookahead(
            lookahead=False,
            early_cpu_preprocessing=True,
            async_scheduling=False,
            limit=2,
        )
        is None
    )
    assert helper.lookahead is None
    assert helper.encoder_device == torch.device("cuda:1")
    assert helper.decoder_device == torch.device("cuda:0")


@pytest.mark.parametrize(
    ("device", "world_size", "visible"),
    [("cpu", 1, 2), ("cuda:1", 1, 2), ("cuda:0", 2, 2), ("cuda:0", 1, 1), ("cuda:0", 1, 3)],
)
def test_split_rejects_unsupported_layout(monkeypatch, device, world_size, visible):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: visible)
    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    with pytest.raises(ValueError, match="TP=1 Thinker"):
        helper.configure_split(torch.device(device), world_size)
    assert helper.encoder_device is None


def test_encoder_outputs_and_placement():
    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    helper.encoder_device = helper.decoder_device = torch.device("cpu")
    t = torch.tensor([1], dtype=torch.bfloat16)
    assert helper.transfer_embeddings([[t], None])[0][0] is t
    assert helper.transfer_embeddings([None]) == [None]
    helper.encoder_device = torch.device("meta")
    with pytest.raises(RuntimeError, match="Unexpected encoder output device"):
        helper.transfer_embeddings([[t]])


def test_reentrant_on_encoder_transfers_once_and_caches_ref_on_decoder(monkeypatch):
    import contextlib

    helper = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
    helper.encoder_device = torch.device("cpu")
    helper.decoder_device = torch.device("cpu")
    helper.device = "cpu"
    helper._pinned_camera_bytes = False
    helper._cache_ref_audio = True
    helper._last_ref = None
    helper.processor = SimpleNamespace(process_audio=lambda x: x)
    helper.thinker = SimpleNamespace(get_audio_embedding=lambda x: x)

    transfers = 0
    orig_transfer = helper.transfer_embeddings

    def counted_transfer(result):
        nonlocal transfers
        transfers += 1
        return orig_transfer(result)

    monkeypatch.setattr(helper, "transfer_embeddings", counted_transfer)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.epd import on_encoder

    out = torch.ones(2, 4)

    @on_encoder
    def fake_parent_vision(self, items):
        return [[out]]

    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_encode_processed_vision_batch", fake_parent_vision)
    assert helper._encode_processed_vision_batch(["frame"]) == [[out]]
    assert transfers == 1

    ref = np.zeros(1600, dtype=np.float32)

    @on_encoder
    def fake_parent_ref(self, audio, *, state=None):
        return out

    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_stage_ref_audio_embeddings", fake_parent_ref)
    first = helper._stage_ref_audio_embeddings(ref)
    second = helper._stage_ref_audio_embeddings(ref.copy())
    assert torch.equal(first, out) and torch.equal(second, out)
    assert transfers == 2
    assert helper._last_ref is not None and helper._last_ref[1].device == helper.decoder_device


def test_move_encoders_to_device_checks_unexpected_parameter():
    class _ToyThinker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Linear(2, 2)
            self.vpm = torch.nn.Linear(2, 2)
            self.stray = torch.nn.Parameter(torch.zeros(1))

    thinker = _ToyThinker()
    move_encoders_to_device(
        thinker,
        ("vpm",),
        decoder_prefix="language_model.",
        decoder_device=torch.device("cpu"),
        encoder_device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="Unexpected parameter placement"):
        move_encoders_to_device(
            thinker,
            ("vpm",),
            decoder_prefix="language_model.",
            decoder_device=torch.device("cpu"),
            encoder_device=torch.device("meta"),
        )
