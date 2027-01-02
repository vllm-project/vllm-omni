# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MiniCPM-o text and audio streaming output modes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.sampling_params import RequestOutputKind, SamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MINICPMO45_ARCH = "MiniCPMO45OmniForConditionalGeneration"


@pytest.fixture
def serving_chat():
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    return object.__new__(OmniOpenAIServingChat)


def _stage(model_arch: str, model_stage: str) -> SimpleNamespace:
    # SimpleNamespace, not MagicMock: _stage_get prefers .get() when present,
    # and a MagicMock satisfies hasattr(obj, "get") and returns a mock.
    return SimpleNamespace(engine_args=SimpleNamespace(model_arch=model_arch, model_stage=model_stage))


def _typed_stage(model_arch: str, model_stage: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(model_arch=model_arch),
        model_stage=model_stage,
    )


def _minicpmo45_stages():
    return [_stage(MINICPMO45_ARCH, "llm"), _stage(MINICPMO45_ARCH, "tts")]


def _delta_params(n: int = 2):
    return [SamplingParams(output_kind=RequestOutputKind.DELTA) for _ in range(n)]


def test_thinker_forced_final_only_talker_stays_delta(serving_chat):
    serving_chat.engine_client = SimpleNamespace(stage_configs=_minicpmo45_stages())

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), ["text", "audio"])

    assert out[0].output_kind is RequestOutputKind.FINAL_ONLY
    assert out[1].output_kind is RequestOutputKind.DELTA


@pytest.mark.parametrize("arch", [MINICPMO45_ARCH, "MiniCPMO55OmniForConditionalGeneration"])
def test_typed_stages_force_thinker_final_only(serving_chat, arch):
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=[
            _typed_stage(arch, "llm"),
            _typed_stage(MINICPMO45_ARCH, "tts"),
        ]
    )

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), ["text", "audio"])

    assert out[0].output_kind is RequestOutputKind.FINAL_ONLY
    assert out[1].output_kind is RequestOutputKind.DELTA


@pytest.mark.parametrize(
    ("mode", "platform", "modalities", "expected"),
    [
        ("turn", "npu", ["text", "audio"], RequestOutputKind.DELTA),
        ("turn", "cuda", ["text", "audio"], RequestOutputKind.DELTA),
        ("turn", "npu", ["audio"], RequestOutputKind.FINAL_ONLY),
        ("turn", "cuda", ["audio"], RequestOutputKind.FINAL_ONLY),
        ("duplex", "npu", ["text", "audio"], RequestOutputKind.FINAL_ONLY),
        ("duplex", "cuda", ["text", "audio"], RequestOutputKind.FINAL_ONLY),
        ("turn", "other", ["text", "audio"], RequestOutputKind.FINAL_ONLY),
    ],
)
def test_turn_streams_text_with_audio(serving_chat, monkeypatch, mode, platform, modalities, expected):
    from vllm_omni.entrypoints.openai import serving_chat as chat_module

    monkeypatch.setattr(chat_module.current_omni_platform, "is_npu", lambda: platform == "npu")
    monkeypatch.setattr(chat_module.current_omni_platform, "is_cuda", lambda: platform == "cuda")
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=_minicpmo45_stages(),
        model_config=SimpleNamespace(session_mode=mode),
    )

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), modalities)

    assert out[0].output_kind is expected
    assert out[1].output_kind is RequestOutputKind.DELTA


@pytest.mark.parametrize("modalities", [None, [], ["text"]])
def test_non_audio_request_is_untouched(serving_chat, modalities):
    serving_chat.engine_client = SimpleNamespace(stage_configs=_minicpmo45_stages())

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), modalities)

    assert [p.output_kind for p in out] == [RequestOutputKind.DELTA] * 2


def test_resolved_pipeline_overrides_architecture_defaults(serving_chat):
    from dataclasses import replace

    from vllm_omni.config.stage_config import PipelineCapabilities
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE

    pipeline = replace(MINICPMO_4_5_PIPELINE, capabilities=PipelineCapabilities(chat_reference_audio_key="custom_ref"))
    serving_chat.engine_client = SimpleNamespace(
        engine=SimpleNamespace(pipeline_config=pipeline), stage_configs=_minicpmo45_stages()
    )
    assert serving_chat._chat_reference_audio_key() == "custom_ref"
    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), ["text", "audio"])
    assert out[0].output_kind is RequestOutputKind.DELTA


def test_other_architectures_are_untouched(serving_chat):
    stages = [_stage("SomeOtherOmniForConditionalGeneration", "llm")]
    serving_chat.engine_client = SimpleNamespace(stage_configs=stages)

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(1), ["text", "audio"])

    assert out[0].output_kind is RequestOutputKind.DELTA


def test_shorter_sampling_params_list_does_not_raise(serving_chat):
    serving_chat.engine_client = SimpleNamespace(stage_configs=_minicpmo45_stages())

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(1), ["text", "audio"])

    assert len(out) == 1
    assert out[0].output_kind is RequestOutputKind.FINAL_ONLY


@pytest.mark.parametrize("async_chunk", [False, True])
def test_ming3_sync_audio_waits_for_complete_thinker_text(serving_chat, async_chunk):
    thinker = _typed_stage("BailingMoeV3AudioForConditionalGeneration", "thinker")
    thinker.connector_config = SimpleNamespace(async_chunk=async_chunk)
    serving_chat.engine_client = SimpleNamespace(stage_configs=[thinker, _stage("BailingTalker2", "ming3_tts")])

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), ["text", "audio"])

    expected = RequestOutputKind.DELTA if async_chunk else RequestOutputKind.FINAL_ONLY
    assert out[0].output_kind is expected
    assert out[1].output_kind is RequestOutputKind.DELTA


@pytest.mark.parametrize("modalities", [["text", "audio"], ["audio"]])
def test_chunked_talker_bridge_streams_the_thinker(serving_chat, modalities):
    """The turn-chunked profile's Talker bridge consumes the running Thinker stream."""
    prefix = "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni"
    stages = _minicpmo45_stages()
    stages[1].custom_process_input_func = f"{prefix}.llm2tts_chunked"
    serving_chat.engine_client = SimpleNamespace(stage_configs=stages)

    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), modalities)

    assert out[0].output_kind is RequestOutputKind.DELTA
    assert out[1].output_kind is RequestOutputKind.DELTA

    stages[1].custom_process_input_func = f"{prefix}.llm2tts"
    out = serving_chat._fix_audio_stream_output_kinds(_delta_params(), modalities)
    assert out[0].output_kind is RequestOutputKind.FINAL_ONLY
