# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pybase64
import pytest
import torch
from PIL import Image

from tests.engine.duplex.test_session_runner import (
    LISTEN_TOKEN_ID,
    _fake_encode_audio,
    append_audio,
    close_harness,
    listen_output,
    open_harness,
    tts_output,
    types,
)
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import APPEND_TEXT_TOKEN_IDS_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.canvas import Canvas
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import OPTIONS_KEY, DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.geometry import frame_grid, merged_grid, vision_embedding_count
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import DuplexSlotTokenIds, MiniCPMO55Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tool_sampling import SlotDecoder
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import EVENTS, TOOLS
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import prepare_frame
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import (
    MINICPMO_5_5_AUDIO_PIPELINE,
    MINICPMO_5_5_THINKER_ONLY_PIPELINE,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def worker(request):
    runtime = object.__new__(getattr(request, "param", MiniCPMO55Stage0DuplexRuntime))
    runtime.stage_model = runtime.thinker = runtime.tokenizer = None
    runtime.processor = object()
    runtime.unit_token_id, runtime.unit_end_token_id = 1, 2
    runtime.image_start_token_id, runtime.image_end_token_id = 3, 4
    runtime.audio_placeholder_token_id = 7
    runtime.slot_ids = DuplexSlotTokenIds(11, 12, 13, 14, 15, 16)
    runtime._embed_token = lambda token: torch.tensor([[token]])
    runtime._configure_streaming_processor = lambda state: runtime.processor
    runtime._streaming_audio_feature = lambda *args: None
    runtime._require_special_token_ids = lambda: None
    runtime._special_token_ids = lambda: {}
    return runtime


def test_stage0_disables_window_with_boundary_ids(worker):
    state = _MiniCPMO45Stage0SessionState(session_id="s")
    runtime = {OPTIONS_KEY: DuplexOptions().model_dump(), "duplex_boundary_token_ids": [1, 2]}
    worker._prepare_session_context(state, {}, runtime_config=runtime)
    assert not state.window_enabled


def test_stage0_fails_recompute_preemption():
    for pipeline in (MINICPMO_5_5_THINKER_ONLY_PIPELINE, MINICPMO_5_5_AUDIO_PIPELINE):
        assert pipeline.stages[0].recompute_preemption == "fail"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["flush", "deferred", "refused"])
async def test_tool_commit_submits_one_decode_per_unit(monkeypatch, mode):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [1], convert_tokens_to_ids=lambda name: 1)
    monkeypatch.setattr(plugin, "_tokenizer_for", AsyncMock(return_value=tokenizer))
    plugin.protocol = SimpleNamespace(
        context=lambda *args: ([1], [2]),
        stop=17,
        events=lambda events: [21, 22],
        codec=SimpleNamespace(parse_and_validate_tools=lambda tools: []),
    )
    h = await open_harness(
        plugin=plugin,
        auto_response=False,
        extra_body={"unit_receipts": True, "realtime_tools": [{"type": "function", "name": "lookup"}]},
    )
    try:
        h.session.replace_runtime_config({**h.session.runtime_config, EVENTS: [{"call_id": "a", "output": "ok"}]})
        await h.run(append_audio(16000, value=0.25))
        if mode == "deferred":
            await h.run(commands.Commit(create_response=False))
        await h.run(append_audio(24000, value=0.5))
        assert not h.port.submissions
        if mode == "refused":
            submit = h.port.submit
            attempts = []

            async def reject_second(submission):
                attempts.append(submission)
                if len(attempts) == 2:
                    raise RuntimeError("refuse second unit")
                return await submit(submission)

            monkeypatch.setattr(h.port, "submit", reject_second)
        await h.run(commands.Commit(create_response=True))
        if mode == "refused":
            assert len(attempts) == 2
            assert len(h.port.submissions) == 1
            assert not h.session.pending_input_bytes
            return
        units = [s.prompt["model_intermediate_buffer"]["duplex"] for s in h.port.submissions]
        assert [u["seq"] for u in units] == [1, 2, 3]
        assert [u["final"] for u in units] == [False, False, True]
        assert ["realtime_item_id" in u["payload"] for u in units] == [False, False, True]
        assert not any(u["payload"].get("force_listen") for u in units)
        assert [s.already_submitted for s in h.port.submissions] == [False, True, True]
        assert [u["runtime_config"].get(APPEND_TEXT_TOKEN_IDS_KEY) for u in units] == [[21, 22], None, None]
        assert not h.session.runtime_config[EVENTS]
        assert [unit.input_us for unit in h.runner._unit_tracker._units] == [1000000, 1000000, 500000]
        assert not h.session.pending_input_bytes
        audio = [np.frombuffer(pybase64.b64decode(u["payload"]["audio"]), "<f4") for u in units]
        assert [len(a) for a in audio] == [16000] * 3
        np.testing.assert_array_equal(np.concatenate(audio), np.repeat([0.25, 0.5, 0], [16000, 24000, 8000]))
    finally:
        await close_harness(h)


def test_tool_split_keeps_media_on_first_and_ack_on_last():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    payload = {
        "audio": pybase64.b64encode(bytes(32000 * 4)).decode(),
        "format": "pcm_f32le",
        "video_frames": ["frame"],
        "first_audio_window": True,
        "realtime_item_id": "item",
        "final": True,
    }
    (first,), last = plugin.split_committed_audio(payload, {TOOLS: []})
    assert first["video_frames"] == ["frame"] and first["first_audio_window"]
    assert "video_frames" not in last and "first_audio_window" not in last
    assert "realtime_item_id" not in first and "final" not in first
    assert last["realtime_item_id"] == "item" and last["final"]
    assert plugin.split_committed_audio(payload, {}) == ((), payload)


@pytest.mark.parametrize("tools_enabled", [False, True])
@pytest.mark.parametrize("seq", [1, 2])
def test_multi_unit_audio_matches_plan(worker, tools_enabled, seq, monkeypatch):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    runtime = {OPTIONS_KEY: DuplexOptions().model_dump(), "duplex_first_append_context_tokens": 0}
    if tools_enabled:
        runtime[TOOLS] = []
        monkeypatch.setattr(plugin.data_plane, "start_tool_stream", lambda *args: None)
    n = 48000 if seq == 1 else 32000
    payload = {"audio": pybase64.b64encode(bytes(n * 4)).decode(), "format": "pcm_f32le", "final": True}
    prefixes, terminal = plugin.split_committed_audio(payload, runtime)
    assert len(prefixes) == (n // 16000 - 1 if tools_enabled else 0)
    state = _MiniCPMO45Stage0SessionState(session_id="s", audio_chunk_idx=seq - 1, audio_encoder_chunk_idx=seq - 1)
    state.options = DuplexOptions()
    state.tools_enabled = tools_enabled
    worker._streaming_chunk_size = lambda processor: 16560 if state.audio_encoder_chunk_idx == 0 else 16000
    if seq > 1:
        state.pending_terminator_token = 17 if tools_enabled else 5
    unit = [1, 13, *([7] * 10), 14]
    for index, part in enumerate([*prefixes, terminal], start=seq):
        plan = plugin.plan_append(
            request_id="r",
            fence=DuplexFence("s", turn_id=1),
            session_config={},
            runtime_config=runtime,
            seq=index,
            turn_seq=index,
            payload=part,
            final=part is terminal,
            sampling_params=None,
        )
        steps = worker._stage_prefill_steps(state, worker._decode_audio_payload(part), seq=index)
        next(steps)
        audio = torch.full((10, 1), 7)
        if not tools_enabled:
            steps.send(audio)
        with pytest.raises(StopIteration) as done:
            steps.send(audio)
        result = done.value.value
        expected = (unit if tools_enabled else unit + [2] + unit) + [15]
        if index > 1:
            expected = ([17, 2] if tools_enabled else [5, 16, 2]) + expected
        assert result["input_token_ids"] == expected
        assert result["inputs_embeds"].flatten().tolist() == expected
        assert len(plan.prompt["prompt_token_ids"]) == len(expected)
        if tools_enabled:
            decoder = SlotDecoder(16, 18, 17, 19, frozenset({20}), abort=21)
            sampler = SimpleNamespace(listen=8, chunk_eos=9, turn_eos=10)
            scores = torch.full((22,), -torch.inf)
            scores[20] = 1
            generated = [8]
            for _ in range(4):
                generated.append(decoder.sample(scores, generated, sampler, state.options, None))
            assert generated == [8, 16, 18, 20, 17]
            state.pending_terminator_token = generated[-1]


@pytest.mark.parametrize("prefetch", [False, True])
def test_truncated_jpeg_is_a_request_error(worker, prefetch):
    from io import BytesIO

    worker._scaled_jpeg = True
    worker._streaming_chunk_size = lambda processor: 16000
    worker._encode_processed_vision_batch = lambda items: [[torch.ones(1, 1)] for _ in items]
    worker._prefetched_vision = {}
    worker.sessions = {}
    buf = BytesIO()
    Image.new("RGB", (1920, 1080), "red").save(buf, format="JPEG")
    valid = pybase64.b64encode(buf.getvalue()).decode("ascii")
    truncated = pybase64.b64encode(buf.getvalue()[:-128]).decode("ascii")

    appends = [
        {"session_id": sid, "seq": 1, "payload": {"video_frames": [frame]}}
        for sid, frame in (("bad", truncated), ("good", valid))
    ]
    if prefetch:
        worker.processor = Mock(spec=["process_image"])
        worker._vision_cpu_workers = 1
        worker.prefetch_vision(appends)
        assert set(worker._prefetched_vision) == {("good", None, 1)}

    batch = []
    for append in appends:
        state = _MiniCPMO45Stage0SessionState(session_id=append["session_id"])
        state.options = DuplexOptions()
        frames = worker.frame_kwargs(append, append["payload"])
        batch.append((state, None, {"seq": 1, **frames}))
    worker.stage_prefill_batch(batch)
    result = worker.take_staged_prefill(batch[0][0], None, 1)
    assert result["request_error"] == "invalid omni duplex video frame payload"
    assert not result["success"] and not result["is_buffering"]
    assert worker.take_staged_prefill(batch[1][0], None, 1)["success"]


@pytest.mark.parametrize("size,shape", [((448, 448), (8, 8)), ((1280, 720), (6, 11))])
def test_frame_embedding_geometry(worker, size, shape):
    grid = frame_grid(*size)
    packed = prepare_frame(Image.new("RGB", size))["tgt_sizes"][0][0]
    assert tuple(packed.tolist()) == grid
    assert merged_grid(grid) == shape
    count = worker._vision_block_length(packed)
    assert count == vision_embedding_count(grid) == shape[0] * shape[1]
    canvas = Canvas.build(0, 0, [3, *([0] * count), 4], [grid], 3, 4)
    assert canvas.positions[1:, -1].tolist() == list(shape)


@pytest.mark.parametrize("ended", [False, True])
@pytest.mark.parametrize("worker", [MiniCPMO45Stage0DuplexRuntime, MiniCPMO55Stage0DuplexRuntime], indirect=True)
def test_backend_text_turn_policy(worker, ended):
    state = _MiniCPMO45Stage0SessionState(session_id="s")
    state.options = DuplexOptions()
    state.tools_enabled = True
    state.current_turn_ended = ended
    worker._model_device = lambda: "cpu"
    worker._token_embedder = lambda: lambda ids: ids[:, None]
    worker._streaming_chunk_size = lambda processor: 16560 if state.audio_encoder_chunk_idx == 0 else 16000
    for seq, events in enumerate(([20, 21], [], [20, 22]), 1):
        payload = {"audio": pybase64.b64encode(bytes(16000 * 4)).decode(), "format": "pcm_f32le"}
        steps = worker._stage_prefill_steps(
            state, worker._decode_audio_payload(payload), seq=seq, text_token_ids=events
        )
        next(steps)
        with pytest.raises(StopIteration) as done:
            steps.send(torch.full((10, 1), 7))
        if isinstance(worker, MiniCPMO55Stage0DuplexRuntime):
            assert done.value.value["input_token_ids"][-len(events) - 1 :] == [*events, 15]
            assert state.current_turn_ended is ended
        else:
            assert not state.current_turn_ended


@pytest.fixture
def bundled_voice(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.resolve_default_ref_audio",
        AsyncMock(return_value=(np.zeros(1600), 16000)),
    )


async def _manual_tool_harness(monkeypatch, tools=True):
    plugin = MiniCPMO55DuplexPlugin(_fake_encode_audio)
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [1], convert_tokens_to_ids=lambda name: 1)
    monkeypatch.setattr(plugin, "_tokenizer_for", AsyncMock(return_value=tokenizer))
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin._grid_from_frame", lambda frame: (24, 44)
    )
    plugin.protocol = SimpleNamespace(
        context=lambda *args: ([1], [2]),
        stop=17,
        abort=18,
        start=19,
        parse_unit=lambda ids: SimpleNamespace(model_listen=ids[-2] == 1, empty_spoken=False, non_spoken=slice(0, 0)),
        codec=SimpleNamespace(parse_and_validate_tools=lambda tools: []),
    )
    return await open_harness(
        plugin=plugin,
        auto_response=False,
        modalities=("audio", "text"),
        stage_count=3,
        extra_body={"unit_receipts": True, "realtime_tools": [{"type": "function", "name": "lookup"}] if tools else []},
    )


async def _deliver_decisions(h, tokens):
    ids = []
    rid = h.stage0_request_id()
    for index, token in enumerate(tokens):
        ids.extend([token, 17])
        out = SimpleNamespace(
            request_id=rid,
            stage_id=0,
            finished=False,
            outputs=[SimpleNamespace(token_ids=[token, 17], cumulative_token_ids=ids.copy(), text="")],
        )
        events = await h.deliver_and_settle(out, stage_id=0, segment_finished=True, segment_token_ids=(token, 17))
        if index + 1 < len(tokens):
            assert "response.listen" not in types(events)
            assert h.session.active_request_id == rid
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [1, 2])
async def test_manual_tool_listen_then_speak(monkeypatch, bundled_voice, last):
    h = await _manual_tool_harness(monkeypatch)
    try:
        await h.run(append_audio(48000))
        await h.run(commands.Commit(create_response=True))
        assert len(h.port.submissions) == 3
        rid = h.stage0_request_id()
        rid_before = h.session.active_response_id
        assert rid_before
        events = await _deliver_decisions(h, (1, 1, last))
        if last == 1:
            assert types(events).count("response.listen") == 1
            assert h.session.active_request_id is None
            assert [e.response_id for e in events if e.type == "response.done"] == [rid_before]
            assert h.session.active_response_id is None
            await h.run(append_audio())
            await h.run(commands.Commit(create_response=True))
            assert h.session.active_response_id not in (None, rid_before)
            return
        assert h.session.active_request_id == rid
        events = await h.deliver_and_settle(tts_output(rid, tts_is_last_chunk=True, turn_end=True), stage_id=2)
        assert types(events).count("response.done") == 1, types(events)
    finally:
        await close_harness(h)


async def _deliver_prefix_listen(h, rid):
    out = listen_output(rid)
    out.finished = False
    events = await h.deliver_and_settle(
        out,
        stage_id=0,
        segment_finished=True,
        segment_token_ids=(LISTEN_TOKEN_ID,),
        segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
    )
    assert "response.listen" not in types(events)
    assert h.session.active_request_id == rid


async def _finish_manual_speech(h, rid):
    response_id = h.session.active_response_id
    assert response_id
    await h.deliver_and_settle(tts_output(rid), stage_id=2)
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    events = await h.deliver_and_settle(
        tts_output(rid, samples=0, text="", turn_end=True, tts_is_last_chunk=True, finished=True), stage_id=2
    )
    assert types(events).count("response.done") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [True, False])
@pytest.mark.parametrize(("first", "second"), [("YQ==", "Yg=="), (None, "Yg=="), ("YQ==", None)])
@pytest.mark.parametrize("mode", ["single", "deferred", "explicit"])
async def test_manual_tool_video_groups(monkeypatch, bundled_voice, first, second, tools, mode):
    h = await _manual_tool_harness(monkeypatch, tools)
    try:
        for i, frame in enumerate((first, second)):
            await h.run(
                commands.AppendAudio(
                    audio=append_audio().audio,
                    format="pcm_f32le",
                    sample_rate_hz=16000,
                    is_speech=True,
                    video_frames=(frame,) if frame else (),
                )
            )
            if i == 0 and mode != "single":
                await h.run(commands.Commit(create_response=False))
                assert not h.port.submissions
        await h.run(commands.Commit(create_response=mode != "explicit"))
        if mode == "explicit":
            assert len(h.port.submissions) == 1
            assert h.session.active_response_id is None
            await h.run(commands.CreateResponse())
        payloads = [s.prompt["model_intermediate_buffer"]["duplex"]["payload"] for s in h.port.submissions]
        assert [p.get("video_frames") or [] for p in payloads] == [[f] if f else [] for f in (first, second)]
        assert [u.input_us for u in h.runner._unit_tracker._units] == [1_000_000, 1_000_000]
        assert not h.session.pending_input_bytes
        assert not h.runner.model_state.audio_buffer.pending_byte_count
        rid = h.stage0_request_id()
        if tools:
            await _deliver_decisions(h, (1, 2))
        else:
            await _deliver_prefix_listen(h, rid)
        await _finish_manual_speech(h, rid)
        await h.run(append_audio())
        events = await h.run(commands.Commit(create_response=False))
        assert "input_audio_buffer.committed" in types(events)
        retained = h.runner.model_state.committed_audio_payload
        assert retained and retained["audio"] and not retained.get("video_frames")
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_samples", [16000, 8000])
async def test_deferred_audio_before_video_prefix(monkeypatch, bundled_voice, first_samples):
    h = await _manual_tool_harness(monkeypatch, tools=False)
    try:
        await h.run(append_audio(first_samples))
        await h.run(commands.Commit(create_response=False))
        await h.run(
            commands.AppendAudio(
                audio=append_audio().audio,
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=True,
                video_frames=("Yg==",),
            )
        )
        await h.run(append_audio(8000))
        await h.run(commands.Commit(create_response=True))
        payloads = [s.prompt["model_intermediate_buffer"]["duplex"]["payload"] for s in h.port.submissions]
        assert [p.get("video_frames") or [] for p in payloads] == [[], ["Yg=="], []]
        assert [u.input_us for u in h.runner._unit_tracker._units] == [
            first_samples * 1_000_000 // 16000,
            1_000_000,
            500_000,
        ]
        rid = h.stage0_request_id()
        response_id = h.session.active_response_id
        for _ in range(2):
            await _deliver_prefix_listen(h, rid)
            assert h.session.active_response_id == response_id
        receipts = [e.audio_end_us for e in h.events if e.type == "input_audio_buffer.unit_done"]
        first_us = first_samples * 1_000_000 // 16000
        assert receipts == [first_us, first_us + 1_000_000]
        await _finish_manual_speech(h, rid)
        assert not h.session.pending_input_bytes
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_split_text_first_audio(bundled_voice):
    plugin = MiniCPMO55DuplexPlugin(_fake_encode_audio)
    h = await open_harness(plugin=plugin, auto_response=True, modalities=("audio", "text"), stage_count=3)
    try:
        await h.run(append_audio())
        rid = h.stage0_request_id()
        delivered = []
        for seq, text in enumerate(("", "龘")):
            out = tts_output(rid, samples=12000 * (seq + 1), text=text, tts_is_last_chunk=True, turn_end=bool(seq))
            out.multimodal_output.update({"meta.duplex_audio_chunk_seq": seq, "meta.duplex_audio_cache_epoch": 0})
            events = await h.deliver_and_settle(out, stage_id=2)
            delivered.extend(events)
            if not seq:
                assert "response.done" not in types(events)
        assert types(events).count("response.done") == 1, types(events)
        assert [e.delta for e in delivered if e.type == "response.output_audio.delta"] == ["wav-12000", "wav-12000"], (
            types(delivered)
        )
        assert "".join(e.delta for e in delivered if e.type == "response.output_audio_transcript.delta") == "龘"
        assert types(delivered).count("response.created") == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_empty_final_transcript_session(bundled_voice):
    h = await open_harness(
        plugin=MiniCPMO55DuplexPlugin(_fake_encode_audio),
        auto_response=True,
        modalities=("audio", "text"),
        stage_count=3,
    )
    try:
        await h.run(append_audio())
        rid = h.stage0_request_id()
        out = tts_output(rid, samples=0, text="结束", tts_is_last_chunk=True, turn_end=True)
        out.multimodal_output.update(
            {"meta.duplex_audio_chunk_seq": 0, "meta.duplex_audio_cache_epoch": 0, "meta.text_without_audio": True}
        )
        events = await h.deliver_and_settle(out, stage_id=2)
        events += await h.deliver_and_settle(out, stage_id=2)
        assert [e.delta for e in events if e.type == "response.output_audio_transcript.delta"] == ["结束"], types(
            events
        )
        assert types(events).count("response.done") == 1
        assert "response.output_audio.delta" not in types(events)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("lengths", [(8000, 8000), (24000, 8000, 16000)])
async def test_partial_commit_receipts(monkeypatch, bundled_voice, lengths):
    h = await _manual_tool_harness(monkeypatch)
    try:
        for i, samples in enumerate(lengths):
            await h.run(append_audio(samples))
            await h.run(commands.Commit(create_response=i == len(lengths) - 1))
        units = h.runner._unit_tracker._units
        expected = [min(16000, n - offset) * 1_000_000 // 16000 for n in lengths for offset in range(0, n, 16000)]
        assert [u.input_us for u in units] == expected
        assert not h.session.pending_input_bytes
        await _deliver_decisions(h, (1,) * len(expected))
        receipts = [e.audio_end_us for e in h.events if e.type == "input_audio_buffer.unit_done"]
        assert receipts == [sum(expected[: i + 1]) for i in range(len(expected))]
    finally:
        await close_harness(h)
