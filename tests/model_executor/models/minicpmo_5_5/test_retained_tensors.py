# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref

import pytest
import torch

from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    _MiniCPMO45CarriedWindow,
    _MiniCPMO45Stage0SessionState,
    _MiniCPMO45WindowUnit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioKVCache
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import SpokenHistory
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def runtime():
    helper = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    helper.sessions = {"s": _MiniCPMO45Stage0SessionState(session_id="s")}
    helper._marker_embeddings = {}
    helper._shared_context_cache = {}
    helper._carried_window_units = {}
    helper._handed_window_units = {}
    helper._replay_windows = {}
    helper._replay_sources = {}
    return helper


def test_retained_tensors_deduplicate_views_and_exclude_model_storage(runtime):
    state = runtime.sessions["s"]
    base = torch.empty(16, dtype=torch.float32)
    marker = torch.empty(5)
    cached = torch.empty(7)
    runtime._marker_embeddings[0] = marker
    runtime._shared_context_cache[()] = ([cached], [], [], [], [], [], False)
    state.context_embeds = [base[:2], marker[:2], cached]
    state.prepared_inputs_embeds = base[1:4]
    state.prepared_result = {"again": state.prepared_inputs_embeds}
    state.staged_prefill = ((0, 1), {"inputs_embeds": base[-1:]})
    state.pending_window_unit = _MiniCPMO45WindowUnit(embeds=state.context_embeds)
    state.replay_inputs[0] = ([state.pending_window_unit], 0, [], state.prepared_inputs_embeds, (), [])
    result = runtime.retained_tensors("s")
    assert result == {
        "state_present": True,
        "opaque_audio_cache": False,
        "devices": {"cpu": {"logical_bytes": 24, "storage_bytes": 64}},
    }
    assert runtime.retained_tensors("other")["devices"] == {}
    ref = weakref.ref(base)
    runtime.sessions.clear()
    del state, base
    assert ref() is None
    assert runtime.retained_tensors("s")["devices"] == {}


def test_private_audio_and_sampling_buffers_and_opaque_cache(runtime):
    state = runtime.sessions["s"]
    cache = StreamingAudioKVCache(1, 4, 1, 8, page_positions=4)
    cache.reserve(1, dtype=torch.float32, device=torch.device("cpu"))
    state.audio_past_key_values = cache
    state.spoken_history = SpokenHistory([], 3, torch.empty(10))
    assert runtime.retained_tensors("s")["devices"]["cpu"] == {"logical_bytes": 152, "storage_bytes": 152}
    state.audio_past_key_values = object()
    assert runtime.retained_tensors("s")["opaque_audio_cache"] is True


@pytest.mark.parametrize("packed", [True, False])
def test_retained_windows_outlive_request_until_session_release(runtime, packed):
    runtime.sessions.clear()
    unit = _MiniCPMO45WindowUnit(embeds=[torch.empty((2, 4), dtype=torch.float32)])
    window = (
        _MiniCPMO45CarriedWindow.pack([unit])
        if packed
        else _MiniCPMO45CarriedWindow(None, [], [], [], None, units=[unit])
    )
    rid = duplex_resource_request_id(DuplexFence("s"), "stage0")
    runtime._replay_windows[rid] = window
    runtime._handed_window_units["s"] = (rid, window)
    snapshot = runtime.retained_tensors("s")
    assert snapshot["state_present"] is False
    assert snapshot["devices"]["cpu"] == {"logical_bytes": 32, "storage_bytes": 32}
    assert runtime.retained_tensors("other")["devices"] == {}
    runtime.release_session_window("s")
    assert runtime.retained_tensors("s")["devices"] == {}
