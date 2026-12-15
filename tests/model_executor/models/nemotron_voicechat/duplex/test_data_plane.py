# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.data_plane import (
    NemotronVoiceChatDataPlaneContext,
    NemotronVoiceChatDataPlaneSession,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


_RUNTIME = {
    "nvc_text_bos_id": 0,
    "nvc_text_eos_id": 1,
    "nvc_text_pad_id": 12,
    "nvc_function_sotc_id": 20,
    "nvc_function_eotc_id": 21,
    "nvc_function_eotr_id": 22,
    "nvc_tokenizer_ref": "test-tokenizer",
}


def _projector(encode_audio=lambda *_: None) -> NemotronVoiceChatDataPlaneSession:
    projector = NemotronVoiceChatDataPlaneSession(encode_audio)
    projector.configure_runtime(_RUNTIME, tokenizer=SimpleNamespace(decode=lambda *_args, **_kwargs: "text"))
    return projector


def _stage0_output(
    request_id: str = "req-0",
    *,
    text_token: int = 12,
    function_token: int | None = None,
    fast_path: int | None = None,
) -> SimpleNamespace:
    metadata: dict[str, object] = {"nvc_text_token_ids": [text_token]}
    if function_token is not None:
        metadata["nvc_function_token"] = [function_token]
    if fast_path is not None:
        metadata["nvc_function_fast_path"] = int(fast_path)
    completion = SimpleNamespace(multimodal_output=metadata)
    return SimpleNamespace(
        stage_id=0,
        request_output=SimpleNamespace(request_id=request_id, outputs=[completion]),
    )


def test_function_channel_projects_completed_call_without_ending_speech() -> None:
    projector = _projector()
    projector._decode = lambda token_ids: (
        '[{"name":"weather","arguments":{"city":"Shanghai"}}]' if token_ids == [99] else ""
    )
    context = NemotronVoiceChatDataPlaneContext(epoch=0)

    events = []
    for function_token in (20, 99, 21):
        events.extend(projector.project_output(_stage0_output(function_token=function_token), context=context))

    listen = [event for event in events if event.get("is_listen") is True]
    function = [event for event in events if event.get("function_call") is True]
    assert len(listen) == 3
    assert len(function) == 1
    assert function[0]["name"] == "weather"
    assert function[0]["arguments"] == '{"city":"Shanghai"}'

    projector._decode = lambda _token_ids: "not-json"
    bad_events = []
    for function_token in (20, 98, 21):
        bad_events.extend(projector.project_output(_stage0_output(function_token=function_token)))
    assert any(event.get("error_code") == "nemotron_function_call_parse_error" for event in bad_events)


def test_new_epoch_request_does_not_inherit_partial_function_or_frame_state() -> None:
    projector = _projector(lambda *_: "audio")
    old_request = duplex_resource_request_id(DuplexFence("sid", epoch=1), "stage0")
    new_request = duplex_resource_request_id(DuplexFence("sid", epoch=2), "stage0")

    projector.begin_request(old_request)
    list(projector.project_output(_stage0_output(old_request, text_token=42, function_token=20)))
    projector.begin_request(new_request)

    # EOTC in the new epoch must not close the old epoch's partial function.
    new_events = list(projector.project_output(_stage0_output(new_request, text_token=1, function_token=21)))
    assert not [event for event in new_events if event.get("function_call") is True]
    assert not [event for event in new_events if event.get("end_of_turn") is True]

    audio = SimpleNamespace(
        stage_id=2,
        request_output=SimpleNamespace(
            request_id=new_request,
            outputs=[
                SimpleNamespace(multimodal_output={"model_outputs": [np.ones(1764, dtype=np.float32)], "sr": [22050]})
            ],
        ),
    )
    audio_events = list(projector.project_output(audio))
    assert sum(event.get("end_of_turn") is True for event in audio_events) == 1


def test_tool_response_injection_frames_are_suppressed():
    encoded = []

    def encode(audio, *_):
        encoded.append(np.asarray(audio).copy())
        return "audio"

    projector = _projector(encode)
    projector._decode = lambda ids: "text"
    for token, fast in ((42, None), (12, 2), (12, 2), (1, None)):
        list(projector.project_output(_stage0_output(text_token=token, fast_path=fast)))
    output = SimpleNamespace(
        stage_id=2,
        request_id="req-0",
        outputs=[
            SimpleNamespace(
                multimodal_output={"audio": np.repeat(np.asarray([6, 7, 8, 9], dtype=np.float32), 1764), "sr": 22050}
            )
        ],
    )
    events = list(projector.project_output(output))
    assert events[-1]["end_of_turn"] is True
    assert encoded[-1].tolist() == [6] * 1764 + [9] * 1764


def test_native_eos_after_listening_pads_subtracts_only_codec_warmup():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _token_ids: "Hi."

    for token in (12, 12, 42, 1):
        list(projector.project_output(_stage0_output(text_token=token)))

    quiet = list(projector.project_output(_audio_output([0.000025] * 3)))
    assert not any(event.get("end_of_turn") for event in quiet)
    state = projector._requests["req-0"]
    assert state.pending_speech_end_frames == [4]
    assert state.first_speech_text_frame == 3
    assert state.speech_started_frame is None

    speech = list(projector.project_output(_audio_output([0.1] * 2)))
    assert any(event.get("end_of_turn") for event in speech)
    state = projector._requests["req-0"]
    assert state.pending_speech_end_frames == []
    assert state.speech_started_frame == 4


def test_native_eos_waits_for_rendered_speech_after_codec_warmup_silence():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _token_ids: "Hi."

    for token in (42, 43, 1):
        list(projector.project_output(_stage0_output(text_token=token)))

    quiet = list(projector.project_output(_audio_output([0.000025] * 3)))
    assert not any(event.get("end_of_turn") for event in quiet)
    state = projector._requests["req-0"]
    assert state.pending_speech_end_frames == [3]
    assert state.speech_started_frame is None

    speech = list(projector.project_output(_audio_output([0.1] * 3)))
    assert any(event.get("end_of_turn") for event in speech)
    state = projector._requests["req-0"]
    assert state.pending_speech_end_frames == []
    assert state.speech_started_frame == 4


def test_delayed_tool_audio_counts_coverage_without_swallowing_speech_across_responses():
    encoded = []

    def encode(audio, *_):
        encoded.append(np.asarray(audio).copy())
        return "audio"

    projector = _projector(encode)
    projector._decode = lambda ids: '{"name":"lookup","arguments":{}}' if ids == [99] else "text"

    def text(token, fast=False, function=None):
        output = _stage0_output(text_token=token, function_token=function, fast_path=fast)
        return list(projector.project_output(output))

    def audio(values):
        output = SimpleNamespace(
            stage_id=2,
            request_id="req-0",
            outputs=[
                SimpleNamespace(
                    multimodal_output={
                        "audio": np.repeat(np.asarray(values, dtype=np.float32), 1764),
                        "sr": 22050,
                    }
                )
            ],
        )
        return list(projector.project_output(output))

    for _ in range(3):
        text(42)
        text(12, fast=True, function=20)
        # Speech from before SOTC arrives while the call is active.
        assert audio([1])[0]["audio_data"] == "audio"
        text(12, fast=True, function=99)
        calls = text(12, function=21)  # EOTC: the current fast flag is already clear.
        assert sum(event.get("function_call") is True for event in calls) == 1
        # Delayed tool audio is still filtered and accounts for both frames.
        assert audio([2, 3]) == []
        text(1)
        events = audio([4, 5])
        assert events[-1]["end_of_turn"] is True
        assert encoded[-1].tolist() == [4] * 1764 + [5] * 1764
        state = projector._requests["req-0"]
        assert state.audio_frames == state.text_frames
        assert state.pending_speech_end_frames == []
        assert state.suppressed_audio_frames == set()
    # A coalesced chunk spanning speech, a call and EOS filters only the call.
    text(42)
    text(12, fast=True)
    text(1)
    assert audio([6, 7, 8])[-1]["end_of_turn"] is True
    assert encoded[-1].tolist() == [6] * 1764 + [8] * 1764


def _audio_output(values, request_id="req-0"):
    return SimpleNamespace(
        stage_id=2,
        request_id=request_id,
        outputs=[
            SimpleNamespace(
                multimodal_output={"audio": np.repeat(np.asarray(values, dtype=np.float32), 1764), "sr": 22050}
            )
        ],
    )


def test_finished_sentence_completes_after_rendered_silence_without_text_eos():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: "Your random number is twenty."
    list(projector.project_output(_stage0_output(text_token=42)))
    assert not any(e.get("end_of_turn") for e in projector.project_output(_audio_output([0.05])))
    for _ in range(19):
        list(projector.project_output(_stage0_output()))
        assert not any(e.get("end_of_turn") for e in projector.project_output(_audio_output([0.000025])))
    list(projector.project_output(_stage0_output()))
    events = list(projector.project_output(_audio_output([0.000025])))
    assert sum(e.get("end_of_turn") is True for e in events) == 1
    assert list(projector.project_output(_stage0_output(text_token=1))) == []
    assert list(projector.project_output(_audio_output([0.000025]))) == []
    # The resident request stays alive; its silent PAD tail must not reopen a reply.
    for _ in range(30):
        list(projector.project_output(_stage0_output()))
        assert list(projector.project_output(_audio_output([0.000025]))) == []
    # New native content resumes speech on that same request.
    list(projector.project_output(_stage0_output(text_token=43)))
    assert list(projector.project_output(_audio_output([0.06])))[0]["audio_data"] == "audio"


@pytest.mark.parametrize(
    "text,voice,tail",
    [("not finished", 0.05, 0.0), ("Finished.", 0.0, 0.0), ("Finished.", 0.05, 0.05)],
)
def test_silence_completion_requires_sentence_speech_and_quiet_audio(text, voice, tail):
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: text
    list(projector.project_output(_stage0_output(text_token=42)))
    list(projector.project_output(_audio_output([voice])))
    events = []
    for _ in range(40):
        events.extend(projector.project_output(_stage0_output()))
        events.extend(projector.project_output(_audio_output([tail])))
    assert not any(e.get("end_of_turn") for e in events)


def test_silence_completion_also_works_when_the_client_does_not_request_text():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: "Finished."
    context = NemotronVoiceChatDataPlaneContext(modalities=("audio",))
    assert list(projector.project_output(_stage0_output(text_token=42), context=context)) == []
    list(projector.project_output(_audio_output([0.05]), context=context))
    for _ in range(20):
        list(projector.project_output(_stage0_output(), context=context))
    events = list(projector.project_output(_audio_output([0.0] * 20), context=context))
    assert sum(e.get("end_of_turn") is True for e in events) == 1


def test_silence_completion_waits_for_text_audio_coverage_and_is_request_local():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: "Finished."
    for _ in range(30):
        list(projector.project_output(_stage0_output()))
    list(projector.project_output(_stage0_output(text_token=42)))
    for _ in range(20):
        list(projector.project_output(_stage0_output()))
    # Quiet codec frames cannot end a sentence whose acoustic timeline is still ahead.
    events = list(projector.project_output(_audio_output([0.0] * 21)))
    assert not any(e.get("end_of_turn") for e in events)
    assert not any(e.get("end_of_turn") for e in projector.project_output(_audio_output([0.0] * 40, "other")))
    events = list(projector.project_output(_audio_output([0.0] * 9 + [0.05] + [0.0] * 20)))
    assert sum(e.get("end_of_turn") is True for e in events) == 1


def test_silence_completion_does_not_finish_an_active_function_call():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: "Finished."
    list(projector.project_output(_stage0_output(text_token=42)))
    list(projector.project_output(_audio_output([0.05])))
    list(projector.project_output(_stage0_output(function_token=20)))
    for _ in range(20):
        list(projector.project_output(_stage0_output()))
    events = list(projector.project_output(_audio_output([0.0] * 21)))
    assert not any(e.get("end_of_turn") for e in events)


def test_coalesced_tensor_audio_can_finish_once_and_new_text_still_needs_speech():
    projector = _projector(lambda *_: "audio")
    projector._decode = lambda _: "Finished."
    list(projector.project_output(_stage0_output(text_token=42)))
    list(projector.project_output(_audio_output([0.05])))
    # Further content must be rendered, rather than borrowing the first word's audio.
    list(projector.project_output(_stage0_output(text_token=43)))
    for _ in range(20):
        list(projector.project_output(_stage0_output()))
    assert not any(e.get("end_of_turn") for e in projector.project_output(_audio_output([0.0] * 21)))
    output = _audio_output([0.05] + [0.000025] * 20)
    output.outputs[0].multimodal_output["audio"] = torch.from_numpy(output.outputs[0].multimodal_output["audio"])
    events = list(projector.project_output(output))
    assert sum(e.get("end_of_turn") is True for e in events) == 1


def test_tool_barrier_ignores_an_older_ack_boundary_and_waits_for_the_result_reply():
    plane = _projector(lambda *_: "audio")
    plane._decode = lambda ids: '[{"name":"lookup","arguments":{}}]' if ids == [99] else "answer."
    for token in (42, 1):
        list(plane.project_output(_stage0_output(text_token=token)))
    for token in (20, 99, 21):
        list(plane.project_output(_stage0_output(function_token=token)))
    assert plane.tool_input_mode("req-0", {}, pending_calls=True) == "wait"
    runtime = {"nvc_function_response_generation": 1}
    assert plane.tool_input_mode("req-0", runtime, pending_calls=True) == "reply"
    assert plane.tool_input_mode("req-0", runtime, pending_calls=False) == "reply"
    list(plane.project_output(_stage0_output(function_token=22)))
    list(plane.project_output(_audio_output([0.2] * 2)))
    assert plane.tool_input_mode("req-0", runtime, pending_calls=False) == "reply"
    for token in (42, 1):
        list(plane.project_output(_stage0_output(text_token=token)))
    list(plane.project_output(_audio_output([0.2] * 6)))
    assert plane.tool_input_mode("req-0", runtime, pending_calls=False) == "input"


def test_parallel_results_drain_without_releasing_input_before_all_calls_settle():
    plane = _projector(lambda *_: "audio")
    plane._decode = lambda ids: '[{"name":"lookup","arguments":{}}]' if ids == [99] else "answer."
    for token in (20, 99, 21):
        list(plane.project_output(_stage0_output(function_token=token)))
    runtime = {"nvc_function_response_generation": 1}
    assert plane.tool_input_mode("req-0", runtime, pending_calls=True) == "reply"
    eotr = _stage0_output(function_token=22)
    eotr.request_output.outputs[0].multimodal_output["nvc_function_response_consumed_generation"] = [1]
    list(plane.project_output(eotr))
    assert plane.tool_input_mode("req-0", runtime, pending_calls=True) == "wait"
    assert plane.tool_input_mode("req-0", runtime, pending_calls=False) == "reply"
    for token in (42, 1):
        list(plane.project_output(_stage0_output(text_token=token)))
    list(plane.project_output(_audio_output([0.2] * 6)))
    assert plane.tool_input_mode("req-0", runtime, pending_calls=False) == "input"


def test_refused_or_abandoned_call_without_replacement_result_releases_input():
    plane = _projector(lambda *_: "audio")
    plane._decode = lambda ids: '[{"name":"lookup","arguments":{}}]'
    for token in (20, 99, 21):
        list(plane.project_output(_stage0_output(function_token=token)))
    assert plane.tool_input_mode("req-0", {}, pending_calls=True) == "wait"
    assert plane.tool_input_mode("req-0", {}, pending_calls=False) == "input"
