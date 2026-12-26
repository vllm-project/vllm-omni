# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for MOSS-TTS owner-level reference cycles."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.models.moss_tts.test_local_model_state import _state
from vllm_omni.model_executor.models.moss_tts.first_audio_state import MossEarlyFirstAudioState
from vllm_omni.model_executor.models.moss_tts.local_model_state import MossLocalModelState
from vllm_omni.model_executor.models.moss_tts.reference_encoder import MossReferenceEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _StandinGraph:
    pass


def test_local_model_state_releases_first_audio_decoder_without_gc():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        graph = _StandinGraph()
        graph_ref = weakref.ref(graph)
        decoder = SimpleNamespace(graph=graph)
        state = _state(MossLocalModelState, torch.device("cpu"))
        state._early_first_audio = MossEarlyFirstAudioState(state, decoder)
        early_ref = weakref.ref(state._early_first_audio)

        del decoder, graph, state
        assert early_ref() is None
        assert graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_reference_encoder_releases_graphs_without_gc():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        graph = _StandinGraph()
        graph_ref = weakref.ref(graph)
        encoder = MossReferenceEncoder(
            processor=SimpleNamespace(),
            variant="local",
            n_vq=8,
            sr_target=24000,
            speaker_cache=SimpleNamespace(),
        )
        encoder._graphs = SimpleNamespace(graph=graph)  # type: ignore[assignment]
        encoder_ref = weakref.ref(encoder)

        del graph, encoder
        assert encoder_ref() is None
        assert graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()
