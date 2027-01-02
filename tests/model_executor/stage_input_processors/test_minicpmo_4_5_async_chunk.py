# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.request import RequestStatus

from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor
from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import (
    _extract_codec_delta,
    tts2code2wav_async_chunk,
    tts2code2wav_full_payload,
    tts2code2wav_token_only,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _manager():
    return SimpleNamespace(
        connector=SimpleNamespace(config={"extra": {"codec_chunk_frames": 25, "codec_left_context_frames": 3}}),
        code_prompt_token_ids=defaultdict(list),
        request_payload={},
        put_req_chunk=defaultdict(int),
    )


def _request(external_id: str, internal_id: str | None = None):
    request = SimpleNamespace(
        external_req_id=external_id,
        request_id=internal_id or external_id,
        status=RequestStatus.RUNNING,
    )
    request.is_finished = lambda: RequestStatus.is_finished(request.status)
    return request


def _delta(*codes: int):
    return {
        "codes": {"audio": torch.tensor(codes, dtype=torch.long).reshape(-1, 1)},
        "meta": {"finished": torch.tensor(False)},
    }


def _duplex_delta(
    *codes: int,
    epoch: int = 3,
    turn_id: int = 7,
    text: str = "segment",
    turn_end: bool = False,
):
    text_utf8 = torch.tensor(list(text.encode("utf-8")), dtype=torch.uint8)
    return {
        "codes": {"audio": torch.tensor(codes, dtype=torch.long).reshape(-1, 1)},
        "meta": {
            "finished": torch.tensor(False),
            "native_duplex": torch.tensor(True),
            "duplex_epoch": torch.tensor(epoch),
            "duplex_turn_id": torch.tensor(turn_id),
            "llm_output_text_utf8": text_utf8,
            "turn_end": torch.tensor(turn_end),
        },
    }


def _live_delta(*codes: int, turn_end: bool = False):
    return {
        "codes": {"audio": torch.tensor(codes, dtype=torch.long).reshape(-1, 1)},
        "meta": {
            "finished": torch.tensor(False),
            "minicpmo_live": torch.tensor(True),
            "live_turn_end": torch.tensor(turn_end),
        },
    }


def _codes(payload) -> list[int]:
    assert payload.codes is not None
    assert isinstance(payload.codes.audio, torch.Tensor)
    assert payload.codes.audio.dtype == torch.long
    assert payload.codes.audio.ndim == 1
    return payload.codes.audio.tolist()


def test_venus_delegate_flush_drains_pending_codes_without_closing_dialogue():
    manager = _manager()
    request = _request("delegate")
    request.sampling_params = SimpleNamespace(stop_token_ids=[1])
    request.sampled_token_ids = [1]
    # A short previous unit is still held for the vocoder's minimum body size.
    first = tts2code2wav_async_chunk(manager, _duplex_delta(11, 12), request)
    assert first.meta.codec_chunk_frames == 0
    tail = _duplex_delta(13, 14)
    tail["meta"]["speech_flush"] = torch.tensor(True)
    flushed = tts2code2wav_async_chunk(manager, tail, request)
    assert _codes(flushed) == [4218, 4218, 4218, 11, 12, 13, 14]
    assert flushed.meta.last_chunk is True
    assert flushed.meta.turn_end is False
    assert flushed.meta.finished.item() is False
    # A real turn EOS still propagates after the speech-only flush.
    terminal = tts2code2wav_async_chunk(manager, _duplex_delta(turn_end=True), request)
    assert terminal.meta.turn_end is True
    assert terminal.meta.cache_epoch == 1
    assert terminal.meta.code_flat_numel == 0


def test_venus_zero_frame_speech_flush_reaches_generation_receiver():
    from vllm.sampling_params import SamplingParams

    from tests.worker.test_omni_connector_mixin import MixinHost, MockConnector, _make_model_config, _make_request
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    manager = _manager()
    state = _NativeRequestState(
        request_id="delegate",
        external_req_id="delegate",
        prompt_token_ids=[0],
        resumable=True,
        sampling_params=SamplingParams(stop_token_ids=[6561]),
    )
    state.accept_tokens([6561])
    request = state.snapshot(include_token_history=True, sampled_token_ids=[6561])
    # Both the audible unit and its speech-only flush may stop at codec EOS
    # without emitting a frame. The resumable request is still alive.
    first = tts2code2wav_async_chunk(manager, _duplex_delta(text="Let me check."), request)
    assert first.meta.code_flat_numel == 0
    muted = _duplex_delta(text="<delegate>lookup</delegate>")
    muted["meta"].update(speech_flush=torch.tensor(True), text_without_audio=torch.tensor(True))
    payload = tts2code2wav_async_chunk(manager, muted, request)
    assert payload.meta.last_chunk is True
    assert payload.meta.finished.item() is False
    assert payload.meta.code_flat_numel == 0
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=True, worker_type="generation"))
    host._stage_id = 2
    connector = MockConnector()
    host._omni_connector = connector
    host.register_chunk_recv(_make_request("delegate"))
    try:
        connector.put("1", "2", "delegate_1_0", to_dict(payload))
        assert host._poll_single_request("delegate")
        received = host._local_stage_payload_cache.get("delegate")
        assert received["codes"]["audio"].tolist() == [0]
        assert received["meta"]["code_flat_numel"] == 0
        assert received["meta"]["codec_chunk_frames"] == 0
        assert b"<delegate>lookup</delegate>" in bytes(received["meta"]["llm_output_text_utf8"].tolist())
        assert "delegate" in host._finished_load_reqs
        assert "delegate" not in host._chunk_stream_completed
    finally:
        host.shutdown_omni_connectors()


def test_venus_muted_text_is_delivered_without_waiting_for_or_replaying_in_speech():
    manager = _manager()
    request = _request("delegate")
    muted = _duplex_delta(text="secret")
    muted["meta"]["text_without_audio"] = torch.tensor(True)
    first = tts2code2wav_async_chunk(manager, muted, request, True)
    assert first.meta.code_flat_numel == 0
    assert first.meta.text_without_audio is True
    assert bytes(first.meta.llm_output_text_utf8.tolist()) == b"secret"
    spoken = tts2code2wav_async_chunk(manager, _duplex_delta(*range(25), text="spoken"), request)
    assert bytes(spoken.meta.llm_output_text_utf8.tolist()) == b"spoken"
    assert spoken.meta.text_without_audio is False


def test_empty_full_payload_releases_consumer_wait_gate() -> None:
    payload = tts2code2wav_full_payload(_manager(), None, _request("req"))

    assert _codes(payload) == []
    assert payload.meta.code_flat_numel == 0
    assert payload.meta.left_context_size == 0
    assert payload.meta.last_chunk is True
    assert payload.meta.finished.item() is True


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("audio_shape", [(0,), (0, 1)])
def test_empty_device_codec_prefill_preserves_next_chunk(flat: bool, audio_shape: tuple[int, ...]) -> None:
    audio = torch.empty(audio_shape, dtype=torch.long)
    valid = torch.empty(0, dtype=torch.bool)
    empty_output = (
        {"codes.audio": audio, "meta.codec_frame_valid": valid}
        if flat
        else {"codes": {"audio": audio}, "meta": {"codec_frame_valid": valid}}
    )
    assert _extract_codec_delta(empty_output, "req") == []
    manager = _manager()
    request = _request("req")
    assert tts2code2wav_async_chunk(manager, empty_output, request, False) is None
    payload = tts2code2wav_async_chunk(manager, _delta(*range(25)), request, False)
    assert payload is not None
    assert _codes(payload) == [4218, 4218, 4218, *range(25)]
    assert payload.meta.chunk_seq == 0


def test_device_codec_validity_filters_terminal_token() -> None:
    output = {
        "codes": {"audio": torch.tensor([[2], [6561], [3]])},
        "meta": {"codec_frame_valid": torch.tensor([True, False, True])},
    }
    assert _extract_codec_delta(output, "req") == [2, 3]


@pytest.mark.parametrize(("count", "emitted"), [(24, False), (25, True), (26, True)])
def test_first_chunk_threshold_is_25_generated_codes(count: int, emitted: bool) -> None:
    manager = _manager()
    payload = tts2code2wav_async_chunk(
        transfer_manager=manager,
        multimodal_output=_delta(*range(count)),
        request=_request("req"),
        is_finished=False,
    )

    assert (payload is not None) is emitted
    if payload is not None:
        assert _codes(payload) == [4218, 4218, 4218, *range(25)]
        assert payload.meta.chunk_seq == 0
        assert payload.meta.code_flat_numel == 28


def test_steady_chunk_has_three_code_overlap_and_25_new_codes() -> None:
    manager = _manager()
    request = _request("req")

    first = tts2code2wav_async_chunk(manager, _delta(*range(25)), request, False)
    manager.put_req_chunk["req"] += 1
    steady = tts2code2wav_async_chunk(manager, _delta(*range(25, 50)), request, False)

    assert first is not None
    assert steady is not None
    assert _codes(steady) == [22, 23, 24, *range(25, 50)]
    assert steady.meta.chunk_seq == 1


def test_exact_boundary_final_flushes_held_lookahead() -> None:
    manager = _manager()
    request = _request("req")

    assert tts2code2wav_async_chunk(manager, _delta(*range(25)), request, False) is not None
    manager.put_req_chunk["req"] += 1
    final = tts2code2wav_async_chunk(manager, None, request, True)

    assert final is not None
    assert _codes(final) == [22, 23, 24]
    assert final.meta.chunk_seq == 1
    assert final.meta.code_flat_numel == 3
    assert final.meta.last_chunk is True
    assert final.meta.finished.item() is True


def test_short_final_flushes_silence_prefix_and_tail() -> None:
    manager = _manager()
    final = tts2code2wav_async_chunk(manager, _delta(*range(7)), _request("req"), True)

    assert final is not None
    assert _codes(final) == [4218, 4218, 4218, *range(7)]
    assert final.meta.last_chunk is True
    assert final.meta.finished.item() is True


def test_turn_mode_honors_codec_first_chunk_frames() -> None:
    manager = _manager()
    manager.connector.config["extra"]["codec_first_chunk_frames"] = 16
    request = _request("turn-first-chunk")

    assert tts2code2wav_async_chunk(manager, _delta(*range(15)), request, False) is None
    first = tts2code2wav_async_chunk(manager, _delta(15), request, False)
    assert first is not None
    assert _codes(first) == [4218, 4218, 4218, *range(16)]
    assert first.meta.chunk_seq == 0
    assert first.meta.code_flat_numel == 19

    assert tts2code2wav_async_chunk(manager, _delta(*range(16, 40)), request, False) is None
    second = tts2code2wav_async_chunk(manager, _delta(40), request, False)
    assert second is not None
    assert _codes(second) == [13, 14, 15, *range(16, 41)]
    assert second.meta.chunk_seq == 1
    assert second.meta.code_flat_numel == 28


def test_turn_mode_none_codec_first_chunk_frames_falls_back_to_chunk_frames() -> None:
    manager = _manager()
    manager.connector.config["extra"]["codec_first_chunk_frames"] = None
    request = _request("turn-null-first-chunk")

    assert tts2code2wav_async_chunk(manager, _delta(*range(24)), request, False) is None
    first = tts2code2wav_async_chunk(manager, _delta(24), request, False)
    assert first is not None
    assert _codes(first) == [4218, 4218, 4218, *range(25)]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"codec_chunk_frames": 25, "codec_first_chunk_frames": 13}, 13),
        ({"codec_chunk_frames": 25, "codec_first_chunk_frames": 13, "initial_codec_chunk_frames": 16}, 16),
        ({"codec_chunk_frames": 25, "codec_first_chunk_frames": 13, "initial_codec_chunk_frames": 0}, 0),
        ({"codec_chunk_frames": 25, "codec_first_chunk_frames": None}, 0),
        ({"codec_chunk_frames": 50, "codec_first_chunk_frames": 50}, 50),
    ],
)
def test_code2wav_initial_chunk_precedence_and_hift_buckets(extra: dict[str, int | None], expected: int) -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import HiFTGraphWrapper
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="dummy",
            revision=None,
            stage_connector_config={"extra": extra},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        additional_config={},
    )
    model = MiniCPMO45Code2Wav(vllm_config=vllm_config)
    try:
        cfg = dict(model._connector_config)
    finally:
        model._runtime_prompt_dir.cleanup()

    assert cfg["initial_codec_chunk_frames"] == expected

    fake_token2wav = SimpleNamespace(
        hift=SimpleNamespace(
            inference=lambda *a, **k: None,
            _inference_pre_istft=lambda *a, **k: None,
            _finalize_decode=lambda *a, **k: None,
            conv_pre=SimpleNamespace(in_channels=80),
            parameters=lambda: iter([torch.zeros(1)]),
        ),
        flow=SimpleNamespace(encoder=SimpleNamespace(pre_lookahead_layer=SimpleNamespace(pre_lookahead_len=3))),
        mel_cache_len=8,
        source_cache_len=2400,
    )
    mgr = HiFTGraphWrapper(fake_token2wav, cfg, capture_batch_sizes=[1])
    assert ((26, 0) in mgr._legit_shapes) is (expected == 13)


@pytest.mark.parametrize(
    "extra",
    [
        {"codec_chunk_frames": 25, "initial_codec_chunk_frames": -1},
        {"codec_chunk_frames": 25, "codec_first_chunk_frames": -4},
    ],
)
def test_code2wav_rejects_negative_initial_chunk_frames(extra: dict[str, int]) -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="dummy",
            revision=None,
            stage_connector_config={"extra": extra},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        additional_config={},
    )
    with pytest.raises(ValueError, match="Invalid MiniCPM-o connector chunk configuration"):
        MiniCPMO45Code2Wav(vllm_config=vllm_config)


def test_encoder_graphs_keep_steady_and_initial_token_widths() -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    encoder = SimpleNamespace(embed=SimpleNamespace(pos_enc=SimpleNamespace(pe=torch.zeros(1))), up_layer=object())
    backend = SimpleNamespace(
        _chunk_encoder_graph=None,
        _encode_chunk_eager=lambda *args, **kwargs: args,
        _flow_supports_graphs=lambda: True,
        _pre_lookahead_len=lambda: 3,
        _upsample_stride=lambda: 2,
        flow=SimpleNamespace(encoder=encoder),
    )
    connector = {"codec_left_context_frames": 3, "codec_chunk_frames": 25, "initial_codec_chunk_frames": 16}
    graphs = BatchedToken2Wav._build_encoder_graphs(backend, {"enabled": True, "rows": [1]}, connector)
    assert graphs is not None
    assert graphs.token_widths == (19, 28)


def test_duplex_turn_end_waits_for_terminal_codec_flush() -> None:
    manager = _manager()
    request = _request("req-duplex")

    body = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(*range(25), turn_end=True),
        request,
        False,
    )
    final = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(turn_end=True),
        request,
        True,
    )

    assert body is not None
    assert body.meta.last_chunk is False
    assert body.meta.turn_end is False
    assert final is not None
    assert _codes(final) == [22, 23, 24]
    assert final.meta.last_chunk is True
    assert final.meta.turn_end is True


@pytest.mark.parametrize(
    "frame_count,delta_frames,body_chunks",
    [
        # Single-frame deltas across the 25-frame chunk boundary.
        (1, 1, 0),
        (24, 1, 0),
        (25, 1, 1),
        (26, 1, 1),
        (60, 1, 2),
        # Batched deltas: two full chunks, then a short tail held for the final flush.
        (52, 25, 2),
    ],
)
def test_duplex_final_segment_preserves_every_code_and_closes_once(
    frame_count: int, delta_frames: int, body_chunks: int
) -> None:
    manager = _manager()
    request = _request("final-segment")
    emitted = []
    bodies = 0
    for start in range(0, frame_count, delta_frames):
        codes = range(start, min(start + delta_frames, frame_count))
        payload = tts2code2wav_async_chunk(manager, _duplex_delta(*codes, turn_end=True), request, False)
        if payload is not None:
            assert payload.meta.last_chunk is False
            assert payload.meta.turn_end is False
            bodies += 1
            emitted.extend(_codes(payload)[payload.meta.codec_left_context_frames :])
    assert bodies == body_chunks

    final = tts2code2wav_async_chunk(manager, _duplex_delta(turn_end=True), request, True)
    assert final is not None
    assert final.meta.last_chunk is True
    assert final.meta.turn_end is True
    emitted.extend(_codes(final)[final.meta.codec_left_context_frames :])
    assert emitted == list(range(frame_count))

    duplicate = tts2code2wav_async_chunk(manager, _duplex_delta(turn_end=True), request, True)
    assert duplicate is not None
    assert duplicate.codes is None
    assert not duplicate.meta.last_chunk


@pytest.mark.parametrize("packed", [False, True])
def test_first_chunk_forwards_reference_voice_and_duplex_identity(packed) -> None:
    manager = _manager()
    request = _request("req")
    request.model_intermediate_buffer = {
        "codes": {"ref": pack_handoff_tensor(torch.tensor([0.1, -0.1])) if packed else [0.1, -0.1]},
        "meta": {"ref_audio_sr": 16000},
    }
    request.additional_information = {
        "codes": {"ref": [0.9]},
        "meta": {"ref_audio_sr": 8000},
    }

    payload = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(*range(7), text="hello", turn_end=True),
        request,
        True,
    )

    assert payload is not None
    assert payload.codes.ref.tolist() == pytest.approx([0.1, -0.1])
    assert payload.meta.ref_audio_sr == 16000
    torch.testing.assert_close(
        payload.meta.llm_output_text_utf8,
        torch.tensor(list(b"hello"), dtype=torch.uint8),
    )
    assert payload.meta.duplex_epoch == 3
    assert payload.meta.duplex_turn_id == 7
    assert payload.meta.tts_is_last_chunk is True
    assert payload.meta.turn_end is True


def test_first_chunk_falls_back_to_legacy_reference_fields() -> None:
    manager = _manager()
    request = _request("req")
    request.model_intermediate_buffer = {
        "meta": {"ref_audio_sr": 16000},
    }
    request.additional_information = {
        "codes": {"ref": [0.9]},
        "meta": {"ref_audio_sr": 8000},
    }

    payload = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(*range(7), turn_end=True),
        request,
        True,
    )

    assert payload is not None
    assert payload.codes.ref.tolist() == pytest.approx([0.9])
    assert payload.meta.ref_audio_sr == 16000


@pytest.mark.parametrize("packed", [False, True])
def test_full_payload_forwards_all_codes_and_request_metadata(packed) -> None:
    manager = _manager()
    request = _request("req")
    request.model_intermediate_buffer = {
        "codes": {"ref": pack_handoff_tensor(torch.tensor([0.1, -0.1])) if packed else [0.1, -0.1]},
        "meta": {
            "ref_audio_sr": 16000,
            "native_duplex_segment_text": "hello",
            "segment_end": True,
            "turn_end": True,
        },
        "duplex": {"epoch": 3, "model_turn_id": 7},
    }

    payload = tts2code2wav_full_payload(
        transfer_manager=manager,
        pooling_output={
            "codes.audio": torch.arange(7, dtype=torch.long).reshape(-1, 1),
            "meta.finished": torch.tensor(True),
        },
        request=request,
    )

    assert _codes(payload) == [4218, 4218, 4218, *range(7)]
    assert payload.codes.ref.tolist() == pytest.approx([0.1, -0.1])
    assert payload.meta.request_id == "req"
    assert payload.meta.chunk_seq == 0
    assert payload.meta.code_flat_numel == 10
    assert payload.meta.codec_chunk_frames == 7
    assert payload.meta.codec_left_context_frames == 3
    assert payload.meta.left_context_size == 3
    assert payload.meta.last_chunk is True
    assert payload.meta.finished.item() is True
    assert payload.meta.ref_audio_sr == 16000
    assert payload.meta.native_duplex_segment_text == "hello"
    assert payload.meta.duplex_epoch == 3
    assert payload.meta.duplex_turn_id == 7
    assert payload.meta.segment_end is True
    assert payload.meta.turn_end is True


def test_sync_token_only_reserves_codec_and_silence_slots() -> None:
    output = SimpleNamespace(
        finished=True,
        outputs=[
            SimpleNamespace(
                multimodal_output={
                    "codes.audio": torch.arange(7, dtype=torch.long).reshape(-1, 1),
                    "meta.finished": torch.tensor(True),
                }
            )
        ],
    )

    prompts = tts2code2wav_token_only([output])

    assert len(prompts) == 1
    assert prompts[0]["prompt_token_ids"] == [0] * 10
    assert prompts[0]["additional_information"] is None


@pytest.mark.parametrize("with_validity", [False, True])
def test_empty_final_releases_wait_gate_once(with_validity: bool) -> None:
    manager = _manager()
    request = _request("req")

    output = _delta() if with_validity else None
    if output is not None:
        output["meta"]["codec_frame_valid"] = torch.empty(0, dtype=torch.bool)
    final = tts2code2wav_async_chunk(manager, output, request, True)
    duplicate = tts2code2wav_async_chunk(manager, output, request, True)

    assert final is not None
    assert _codes(final) == []
    assert final.meta.chunk_seq == 0
    assert final.meta.request_id == "req"
    assert final.meta.cache_epoch == 0
    assert final.meta.last_chunk is True
    assert duplicate is None


def test_empty_duplex_boundary_uses_zero_length_transport_placeholder() -> None:
    manager = _manager()

    boundary = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(text="boundary"),
        _request("req-duplex"),
        True,
    )

    assert boundary is not None
    assert _codes(boundary) == [0]
    assert boundary.meta.code_flat_numel == 0
    assert boundary.meta.last_chunk is False
    assert boundary.meta.is_segment_finished.item() is False
    torch.testing.assert_close(
        boundary.meta.llm_output_text_utf8,
        torch.tensor(list(b"boundary"), dtype=torch.uint8),
    )


def test_duplex_segments_preserve_stream_state_without_closing_turn() -> None:
    manager = _manager()
    request = _request("req-duplex")
    request.additional_information = {
        "codes": {"ref": [0.1, 0.2, 0.3]},
        "meta": {"ref_audio_sr": 16000},
    }

    first = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(10, 11, text="first"),
        request,
        True,
    )
    second = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(12, 13, text="second"),
        request,
        True,
    )

    assert first is not None
    assert second is not None
    assert first.meta.last_chunk is False
    assert second.meta.last_chunk is False
    assert first.codes is not None
    assert torch.allclose(first.codes.ref, torch.tensor([0.1, 0.2, 0.3]))
    assert first.meta.ref_audio_sr == 16000
    assert second.codes is not None
    assert second.codes.ref is None
    assert second.meta.cache_epoch == first.meta.cache_epoch
    assert second.meta.chunk_seq == first.meta.chunk_seq + 1
    assert second.meta.duplex_epoch == 3
    assert second.meta.duplex_turn_id == 7
    torch.testing.assert_close(
        second.meta.llm_output_text_utf8,
        torch.tensor(list(b"second"), dtype=torch.uint8),
    )
    assert second.meta.tts_is_last_chunk is True
    assert second.meta.turn_end is False
    assert first.meta.is_segment_finished.item() is False
    assert second.meta.is_segment_finished.item() is False


def test_duplex_short_units_wait_for_minimum_stream_body() -> None:
    manager = _manager()
    request = _request("req-duplex")

    first = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(10, 11, 12, text="first"),
        request,
        True,
    )
    second = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(13, 14, text="first"),
        request,
        True,
    )

    assert first is not None
    assert _codes(first) == [0]
    assert first.meta.code_flat_numel == 0
    assert first.meta.last_chunk is False
    assert first.meta.tts_is_last_chunk is True
    assert second is not None
    assert _codes(second) == [4218, 4218, 4218, 10, 11, 12, 13, 14]
    assert second.meta.code_flat_numel == 8
    torch.testing.assert_close(
        second.meta.llm_output_text_utf8,
        torch.tensor(list(b"firstfirst"), dtype=torch.uint8),
    )


@pytest.mark.parametrize("emitted_audio", [False, True])
@pytest.mark.parametrize("old_segment_finished", [False, True])
def test_interrupted_turn_cannot_supply_next_turn_codes_or_text(emitted_audio, old_segment_finished) -> None:
    from vllm.sampling_params import SamplingParams

    manager = _manager()
    request = _request("resident")
    request.sampling_params = SamplingParams(stop_token_ids=[6561])
    request.additional_information = {"codes": {"ref": [0.1, 0.2]}, "meta": {"ref_audio_sr": 16000}}

    def output(codes, turn_id, text, *, eos=False):
        request.sampled_token_ids = [6561] if eos else []
        return tts2code2wav_async_chunk(manager, _duplex_delta(*codes, turn_id=turn_id, text=text), request)

    if emitted_audio:
        first = output(range(25), 7, "One.", eos=True)
        assert first is not None and first.meta.codec_chunk_frames == 25
    # The ordered interruption control never enters the Talker. Its old turn
    # can therefore leave a partial codec window without a turn-end payload.
    held = output([10, 11, 12], 7, "Five.", eos=old_segment_finished)
    assert held is None or held.meta.code_flat_numel == 0
    resumed = output(range(100, 125), 8, "Robin.")
    assert resumed is not None
    assert bytes(resumed.meta.llm_output_text_utf8.tolist()) == b"Robin."
    assert _codes(resumed) == [4218] * 3 + list(range(100, 125))
    assert resumed.meta.chunk_seq == 0
    assert resumed.meta.cache_epoch == int(emitted_audio or held is not None)
    if not emitted_audio and held is None:
        # Nothing reached Code2Wav before this interruption; keep the first
        # payload's custom reference audio instead of advancing its epoch.
        torch.testing.assert_close(resumed.codes.ref, torch.tensor([0.1, 0.2]))

    # A late old-turn callback cannot reopen the buffer or poison the new tail.
    assert output([999], 7, "stale", eos=True) is None
    tail = output(range(125, 130), 8, "Robin.", eos=True)
    assert tail is not None
    assert _codes(tail) == [122, 123, 124, *range(125, 130)]
    assert tail.meta.llm_output_text_utf8.numel() == 0
    assert tail.meta.cache_epoch == resumed.meta.cache_epoch
    assert tail.meta.chunk_seq == 1


@pytest.mark.parametrize("unit_frames", [1, 4, 5, 24, 25, 26, 29, 30, 50, 54])
def test_duplex_unit_flag_leaves_at_most_a_short_tail_and_the_turn_end_flushes_it(unit_frames: int) -> None:
    """The bound input-clocked sessions document for MiniCPM-o (realtime_duplex_api.md, model note).

    When a non-final speaking unit's chunk flagged ``tts_is_last_chunk`` goes
    out, fewer than 5 of the unit's codec frames may still be held (they go
    out with the next unit's first chunk, as in real time); the chunk that
    ends the turn sends every frame left.
    """
    manager = _manager()
    request = _request("req-duplex")
    sent = 0
    for start in range(0, unit_frames, 25):
        payload = tts2code2wav_async_chunk(
            manager, _duplex_delta(*range(start, min(start + 25, unit_frames))), request, False
        )
        if payload is not None:
            assert payload.meta.tts_is_last_chunk is False
            sent += payload.meta.codec_chunk_frames
    flagged = tts2code2wav_async_chunk(manager, _duplex_delta(), request, True)
    assert flagged is not None and flagged.meta.tts_is_last_chunk is True and flagged.meta.last_chunk is False
    sent += flagged.meta.codec_chunk_frames
    assert 0 <= unit_frames - sent < 5

    turn_end = tts2code2wav_async_chunk(manager, _duplex_delta(turn_end=True), request, True)
    assert turn_end is not None and turn_end.meta.last_chunk is True
    assert sent + turn_end.meta.codec_chunk_frames == unit_frames


def test_duplex_empty_finish_callback_does_not_replay_previous_text() -> None:
    manager = _manager()
    request = _request("req-duplex")

    first = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(*range(25), text="first"),
        request,
        False,
    )
    boundary = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(text="first"),
        request,
        True,
    )
    second = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(*range(25, 50), text="second"),
        request,
        False,
    )

    assert first is not None
    assert boundary is not None
    assert boundary.meta.code_flat_numel == 0
    assert second is not None
    torch.testing.assert_close(
        second.meta.llm_output_text_utf8,
        torch.tensor(list(b"second"), dtype=torch.uint8),
    )


def test_duplex_short_tail_does_not_replay_previous_segment_text() -> None:
    manager = _manager()
    request = _request("req-duplex")

    def chunk(codes, text: str, finished: bool):
        return tts2code2wav_async_chunk(
            manager,
            _duplex_delta(*codes, text=text),
            request,
            finished,
        )

    first = chunk(range(25), "和上海之间", False)
    first_tail = chunk([25, 26], "和上海之间", True)
    assert first is not None
    assert first.meta.llm_output_text_utf8.tolist() == list("和上海之间".encode())
    assert first_tail is not None
    assert first_tail.meta.code_flat_numel == 0
    assert chunk([27, 28, 29], "的距离大约是", False) is None
    next_flush = chunk([], "的距离大约是", True)
    assert next_flush is not None
    assert next_flush.meta.llm_output_text_utf8.tolist() == list("的距离大约是".encode())


def test_duplex_turn_end_closes_epoch_and_next_turn_restarts_sequence() -> None:
    manager = _manager()
    request = _request("req-duplex")

    turn_end = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(14, turn_id=7, turn_end=True),
        request,
        True,
    )
    duplicate_boundary = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(turn_id=7, turn_end=True),
        request,
        True,
    )
    next_turn = tts2code2wav_async_chunk(
        manager,
        _duplex_delta(20, turn_id=8),
        request,
        True,
    )

    assert turn_end is not None
    assert next_turn is not None
    assert turn_end.meta.last_chunk is True
    assert turn_end.meta.turn_end is True
    assert turn_end.meta.is_segment_finished.item() is True
    assert turn_end.meta.replace_runtime_additional_information is True
    assert duplicate_boundary is not None
    assert duplicate_boundary.meta.is_segment_finished.item() is True
    assert duplicate_boundary.meta.replace_runtime_additional_information is True
    assert next_turn.meta.cache_epoch == turn_end.meta.cache_epoch + 1
    assert next_turn.meta.chunk_seq == 0
    assert next_turn.meta.last_chunk is False


def test_staggered_requests_keep_accumulators_isolated() -> None:
    manager = _manager()
    req_a = _request("a")
    req_b = _request("b")

    assert tts2code2wav_async_chunk(manager, _delta(*range(24)), req_a, False) is None
    out_b = tts2code2wav_async_chunk(manager, _delta(*range(100, 125)), req_b, False)
    out_a = tts2code2wav_async_chunk(manager, _delta(24), req_a, False)

    assert out_b is not None
    assert out_a is not None
    assert _codes(out_b) == [4218, 4218, 4218, *range(100, 125)]
    assert _codes(out_a) == [4218, 4218, 4218, *range(25)]
    assert out_a.meta.request_id == "a"
    assert out_b.meta.request_id == "b"


def test_cancel_drops_epoch_state_and_stale_request_cannot_publish() -> None:
    manager = _manager()
    stale = _request("req", "internal-0")

    assert tts2code2wav_async_chunk(manager, _duplex_delta(*range(10), turn_id=7), stale, False) is None
    stale.status = RequestStatus.FINISHED_ABORTED
    assert tts2code2wav_async_chunk(manager, None, stale, True) is None
    replacement = _request("req", "internal-1")
    payload = tts2code2wav_async_chunk(manager, _duplex_delta(*range(25), turn_id=0), replacement, False)

    assert payload is not None
    assert payload.meta.cache_epoch == 1
    assert _codes(payload) == [4218, 4218, 4218, *range(25)]
    assert tts2code2wav_async_chunk(manager, _duplex_delta(*range(25), turn_id=7), stale, False) is None


@pytest.mark.parametrize("aborted", [False, True])
def test_mrv2_abort_terminal_drops_pending_codec_frames(aborted: bool) -> None:
    """The MRv2 snapshot has no scheduler status; its abort mark must behave like V1's FINISHED_ABORTED."""
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    manager = _manager()
    state = _NativeRequestState(request_id="native", external_req_id="native", prompt_token_ids=[0] * 3)
    pending = state.snapshot(include_token_history=True, sampled_token_ids=[])
    assert tts2code2wav_async_chunk(manager, _duplex_delta(*range(10)), pending) is None
    state.finished = True
    state.aborted = aborted
    terminal = tts2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=True))
    if aborted:
        assert terminal is None
        assert "native" not in manager.code_prompt_token_ids
    else:
        assert terminal is not None
        assert _codes(terminal)[3:] == list(range(10))


@pytest.mark.parametrize("turn_end", [False, True])
def test_mrv2_sampled_codec_eos_flushes_resumable_segment(turn_end: bool) -> None:
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    state = _NativeRequestState(
        request_id="native",
        external_req_id="native",
        prompt_token_ids=[0] * 3,
        resumable=True,
        sampling_params=SimpleNamespace(stop_token_ids=[6561]),
    )
    state.accept_tokens([6561])
    request = state.snapshot(include_token_history=True, sampled_token_ids=[6561])
    assert not request.is_finished()  # The session remains available for another unit.
    payload = tts2code2wav_async_chunk(_manager(), _duplex_delta(*range(7), turn_end=turn_end), request)
    assert payload is not None
    assert _codes(payload) == [4218] * 3 + list(range(7))
    assert payload.meta.tts_is_last_chunk is True
    assert payload.meta.last_chunk is turn_end


def test_old_sampled_eos_cannot_close_the_next_turn():
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    manager = _manager()
    state = _NativeRequestState(
        request_id="native",
        external_req_id="native",
        prompt_token_ids=[0, 0],
        resumable=True,
        sampling_params=SimpleNamespace(stop_token_ids=[6561]),
    )
    state.accept_tokens([6561])
    # The next payload has no newly accepted token, even though the ledger
    # still ends in the previous segment's EOS.
    stale = state.snapshot(include_token_history=True)
    first = tts2code2wav_async_chunk(manager, _duplex_delta(turn_id=8, turn_end=True), stale)
    assert first is None
    state.accept_tokens([1])
    body = tts2code2wav_async_chunk(
        manager, _duplex_delta(*range(30), turn_id=8, turn_end=True), state.snapshot(include_token_history=True)
    )
    assert body is not None and body.meta.last_chunk is False
    tail = tts2code2wav_async_chunk(
        manager, _duplex_delta(turn_id=8, turn_end=True), state.snapshot(include_token_history=True), True
    )
    assert tail is not None and tail.meta.last_chunk is True
    assert _codes(body)[3:] + _codes(tail)[3:] == list(range(30))


@pytest.mark.parametrize("lookahead", [1, 2, 4])
def test_mrv2_async_lookahead_cannot_reopen_a_completed_condition(lookahead):
    manager = _manager()
    requests = [_request("a"), _request("b")]
    for request in requests:
        request.sampling_params = SimpleNamespace(stop_token_ids=[6561])

    def output(request, seq, codes, *, eos=False, turn_end=False):
        payload = _duplex_delta(*codes, text=f"condition-{seq}", turn_end=turn_end)
        payload["meta"]["streaming_condition_seq"] = torch.tensor(seq)
        request.sampled_token_ids = [6561] if eos else []
        return tts2code2wav_async_chunk(manager, payload, request, False)

    for request in requests:
        first = output(request, 0, range(25), eos=True)
        assert first is not None and first.meta.tts_is_last_chunk
        assert _codes(first)[3:] == list(range(25))
    for request in reversed(requests):
        for _ in range(lookahead):
            assert output(request, 0, [999], eos=True) is None
        assert output(request, 1, range(25, 35)) is None
        # Even after a new condition starts, an old snapshot must not close it
        # or contaminate its queued codes/text.
        assert output(request, 0, [999], eos=True) is None
        last = output(request, 1, range(35, 50), eos=True, turn_end=True)
        assert last is not None and last.meta.last_chunk
        assert _codes(last)[3:] == list(range(25, 50))
        assert last.meta.chunk_seq == 1
        assert output(request, 1, [999], eos=True, turn_end=True) is None


@pytest.mark.parametrize("request_terminal", [False, True])
def test_duplex_turn_end_keeps_live_code2wav_stream_open(request_terminal: bool) -> None:
    # A turn end must not close the Code2Wav stream of a live resumable request,
    # or the next turn's chunks are never received.
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin as OmniConnectorPayloadTransport,
    )
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    state = _NativeRequestState(
        request_id="native",
        external_req_id="native",
        prompt_token_ids=[0] * 3,
        resumable=True,
        sampling_params=SimpleNamespace(stop_token_ids=[6561]),
    )
    state.accept_tokens([6561])
    state.finished = request_terminal
    request = state.snapshot(include_token_history=True, sampled_token_ids=None if request_terminal else [6561])
    payload = tts2code2wav_async_chunk(
        _manager(), _duplex_delta(*range(7), turn_end=True), request, request.is_finished()
    )

    assert payload is not None
    assert payload.meta.last_chunk is True
    assert payload.meta.turn_end is True
    assert payload.meta.is_segment_finished.item() is True
    assert payload.meta.finished.item() is request_terminal
    transport = OmniConnectorPayloadTransport.__new__(OmniConnectorPayloadTransport)
    transport._async_chunk = True
    transport._model_mode = "generation"
    update = transport._extract_scheduling_metadata_update({"meta": {"finished": payload.meta.finished}})
    assert (update.input_terminal if update is not None else False) is request_terminal


def test_live_segment_end_flushes_short_tail_and_turn_end_resets_stream():
    manager = _manager()
    request = _request("live")

    # A unit's codec EOS is a segment flush, not the request end: a tail below
    # the vocoder's minimum body size must still reach Code2Wav now, not wait
    # for the next unit (or be dropped by an abort).
    segment = tts2code2wav_async_chunk(manager, _live_delta(11, 12), request, is_finished=True)
    assert segment is not None
    assert _codes(segment) == [4218, 4218, 4218, 11, 12]
    assert segment.meta.codec_chunk_frames == 2
    assert segment.meta.last_chunk is False
    assert segment.meta.finished.item() is False

    # The turn end closes the codec stream and retires the segment state.
    turn = tts2code2wav_async_chunk(manager, _live_delta(turn_end=True), request, is_finished=True)
    assert turn is not None
    assert turn.meta.last_chunk is True
    assert turn.meta.turn_end is True

    # The next turn starts from an empty stream instead of inheriting the
    # previous turn's pending codes and left context.
    next_turn = tts2code2wav_async_chunk(manager, _live_delta(21, 22), request, is_finished=True)
    assert _codes(next_turn) == [4218, 4218, 4218, 21, 22]
    assert next_turn.meta.last_chunk is False


@pytest.mark.parametrize("last_valid", [False, True])
def test_full_payload_accumulates_codec_validity_per_frame(last_valid):
    """A final invalid/EOS row must not invalidate the whole utterance."""
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )

    transport = _OmniConnectorPayloadTransportMixin()
    transport._pending_full_payload_send = {}
    transport._full_payload_replace_keys_cached = frozenset()
    request = _request("req")
    for code, valid in [(10, True), (0, False), (11, True), (12, last_valid)]:
        transport.accumulate_full_payload_output(
            "req",
            {"codes.audio": torch.tensor([[code]]), "meta.codec_frame_valid": torch.tensor([valid])},
            request,
        )
    full, _ = transport._materialize_full_payload_entry(transport._pending_full_payload_send["req"])
    payload = tts2code2wav_full_payload(_manager(), full, request)
    assert _codes(payload) == [4218, 4218, 4218, 10, 11] + ([12] if last_valid else [])
