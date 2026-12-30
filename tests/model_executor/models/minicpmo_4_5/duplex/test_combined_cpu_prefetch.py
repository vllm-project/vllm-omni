# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import pytest
import torch
from vllm.config import ModelConfig, VllmConfig

from tests.model_executor.models.minicpmo_4_5.duplex.test_stage0_runtime_load import _StageModel
from vllm_omni.model_executor.models.minicpmo_4_5 import config as model_config
from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni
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

    prepare_mock = mocker.patch.object(runtime, "_prepare_vision_payload", side_effect=prepare)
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
    prepare_mock.assert_called_once()
    assert len(threads) == 1 and threads[0] != caller_thread
    assert not getattr(runtime.thinker, "uses_encoder_worker", False)


def _build_stage0_model(monkeypatch, mocker, *, backend="uni", budget=4, session_mode="duplex", enabled=True):
    monkeypatch.setattr(stage0, "_vision_cpu_budget", lambda: budget)
    monkeypatch.setattr(minicpmo_4_5_omni, "init_vllm_registered_model", lambda **kwargs: _StageModel())
    monkeypatch.setattr(model_config, "patch_minicpmo_remote_config", lambda config: None)
    config = VllmConfig()
    config.parallel_config.distributed_executor_backend = backend
    config.additional_config = {} if enabled is None else {"minicpmo_duplex_early_cpu_preprocessing": enabled}
    config.cache_config.enable_prefix_caching = False
    config.model_config = mocker.Mock(
        spec=ModelConfig,
        model=None,
        model_stage="llm",
        session_mode=session_mode,
        max_model_len=8192,
        hf_config=None,
        multimodal_config=None,
    )
    return MiniCPMO45OmniForConditionalGeneration(vllm_config=config)


@pytest.mark.parametrize(
    "enabled,backend,budget,expected_bound,expected_workers",
    [
        pytest.param(True, "uni", 4, True, (2, 2), id="uni-budget-4"),
        pytest.param(True, "uni", 3, False, (0, 3), id="uni-budget-3"),
        pytest.param(True, "mp", 4, False, (0, None), id="mp-budget-4"),
        pytest.param(False, "uni", 8, False, (0, None), id="disabled"),
    ],
)
def test_combined_prefetch_requires_in_process_executor(
    monkeypatch, mocker, enabled, backend, budget, expected_bound, expected_workers
):
    model = _build_stage0_model(monkeypatch, mocker, backend=backend, budget=budget, enabled=enabled)
    helper = model._duplex_data_plane_helper()
    assert model._duplex_data_plane_helper() is helper
    assert not getattr(model.thinker, "uses_encoder_worker", False)
    if expected_bound:
        assert model.early_input_prefetch == helper.prefetch_vision_cpu
    else:
        assert not hasattr(model, "early_input_prefetch")
        prepare_mock = mocker.patch.object(helper, "_prepare_vision_payload")
        helper.prefetch_vision_cpu(
            {"duplex": {"data_plane": True, "session_id": "s", "seq": 0, "payload": {"video_frames": ["frame"]}}}
        )
        assert not helper._early_vision_frames
        prepare_mock.assert_not_called()
    assert (helper._vision_prefetch_workers, helper._vision_cpu_workers) == expected_workers


def test_combined_prefetch_rejects_non_boolean_and_skips_turn_mode(monkeypatch, mocker):
    with pytest.raises(ValueError, match="minicpmo_duplex_early_cpu_preprocessing must be a boolean"):
        _build_stage0_model(monkeypatch, mocker, enabled="false")
    warn = mocker.patch.object(minicpmo_4_5_omni.logger, "warning_once")
    turn_model = _build_stage0_model(monkeypatch, mocker, session_mode="turn", enabled=True)
    assert not hasattr(turn_model, "early_input_prefetch")
    warn.assert_called_once()


@pytest.mark.parametrize("valid", [True, False])
def test_overlap_audio_while_frame_is_still_decoding(monkeypatch, valid):
    from concurrent.futures import Future

    import numpy as np

    from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState

    runtime = stage0_vision_runtime()
    state = _MiniCPMO45Stage0SessionState(session_id="camera")
    runtime._overlap_camera_decode = True
    ready: Future[list[object] | None] = Future()
    assert ready.set_running_or_notify_cancel()
    monkeypatch.setattr(runtime, "take_prefetched_vision", lambda duplex: None)
    monkeypatch.setattr(runtime, "_take_early_vision_frames", lambda key, frames: ready)
    monkeypatch.setattr(runtime, "_encode_processed_vision_batch", runtime._stage_vision_embeddings)
    kwargs = runtime.frame_kwargs({"session_id": "camera", "seq": 1}, {"video_frames": ["frame"]})
    assert kwargs == {"pending_frames": (1, ready)}
    steps = runtime._stage_prefill_steps(state, np.zeros(4, dtype=np.float32), seq=1, **kwargs)
    assert next(steps).state is state
    ready.set_result([object()] if valid else None)
    with pytest.raises(StopIteration) as stopped:
        steps.send(torch.full((1, 2), 0.5))
    result = stopped.value.value
    assert result["success"] is valid
    if valid:
        assert state.audio_encoder_chunk_idx == state.audio_chunk_idx == 1
        assert not state.audio_buffer.size
        assert result["input_token_ids"].count(runtime.image_start_token_id) == 1
    else:
        assert result["request_error"] == "invalid omni duplex video frame payload"
