# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import pytest
import torch
from vllm.config import ModelConfig, VllmConfig

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_combined_prefetch_prepares_and_reuses_frames_on_a_cpu_thread(monkeypatch, mocker):
    monkeypatch.setattr(stage0, "_vision_cpu_budget", lambda: 8)
    model = torch.nn.Module()
    model.thinker = torch.nn.Linear(1, 1)
    runtime = MiniCPMO45Stage0DuplexRuntime(model, device="cpu", early_cpu_preprocessing=True)
    caller_thread = get_ident()
    prepared = object()
    threads = []

    def prepare(frames):
        threads.append(get_ident())
        assert frames == ("frame",)
        return [prepared]

    runtime._prepare_vision_payload = mocker.Mock(side_effect=prepare)
    with ThreadPoolExecutor(max_workers=4) as pool:
        monkeypatch.setattr(stage0, "_frame_preprocess_pool", lambda *args, **kwargs: pool)
        append = {
            "duplex": {
                "data_plane": True,
                "session_id": "s",
                "epoch": 0,
                "seq": 1,
                "payload": {"video_frames": ["frame"]},
            }
        }
        runtime.prefetch_vision_cpu(append)
        runtime.prefetch_vision_cpu(append)
        future = runtime._early_vision_frames[("s", 0, 1)][1]
        assert future.result(timeout=5) == [prepared]
        assert runtime._take_early_vision_frames(("s", 0, 1), ("frame",)) is future
        assert runtime._take_early_vision_frames(("s", 0, 1), ("frame",)) is None
    runtime._prepare_vision_payload.assert_called_once()
    assert len(threads) == 1 and threads[0] != caller_thread
    assert not getattr(runtime.thinker, "uses_encoder_worker", False)


@pytest.mark.parametrize("cpu_budget", [1, 2, 3])
def test_combined_prefetch_with_small_cpu_budget_keeps_scheduled_preparation(monkeypatch, mocker, cpu_budget):
    monkeypatch.setattr(stage0, "_vision_cpu_budget", lambda: cpu_budget)
    runtime = MiniCPMO45Stage0DuplexRuntime(torch.nn.Module(), device="cpu", early_cpu_preprocessing=True)
    runtime._prepare_vision_payload = mocker.Mock()
    runtime.prefetch_vision_cpu(
        {"duplex": {"data_plane": True, "session_id": "s", "seq": 0, "payload": {"video_frames": ["frame"]}}}
    )
    assert not runtime._early_vision_frames
    assert runtime._vision_cpu_workers == cpu_budget
    runtime._prepare_vision_payload.assert_not_called()


def test_combined_default_does_not_start_early_frame_work(mocker):
    runtime = MiniCPMO45Stage0DuplexRuntime(torch.nn.Module(), device="cpu")
    runtime._prepare_vision_payload = mocker.Mock()
    runtime.prefetch_vision_cpu(
        {"duplex": {"data_plane": True, "session_id": "s", "seq": 0, "payload": {"video_frames": ["frame"]}}}
    )
    assert not runtime._early_vision_frames
    runtime._prepare_vision_payload.assert_not_called()


def test_combined_model_helper_forwards_independent_prefetch_option(monkeypatch, mocker):
    monkeypatch.setattr(stage0, "_vision_cpu_budget", lambda: 8)
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.thinker = torch.nn.Linear(1, 1)
    model.vllm_config = mocker.Mock(spec=VllmConfig)
    model.vllm_config.model_config = mocker.Mock(spec=ModelConfig, model=None)
    model._duplex_early_cpu_preprocessing = True
    helper = model._duplex_data_plane_helper()
    assert helper._vision_prefetch_workers == 4
    assert helper._vision_cpu_workers == 4
    assert model._duplex_data_plane_helper() is helper
    assert not getattr(model.thinker, "uses_encoder_worker", False)
