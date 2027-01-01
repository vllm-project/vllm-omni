# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU L1 unit tests for PR 3 (Sidecar TurnController, EagerDraftGate, 2s Lookback,
3-level Overlap Policy) and PR 4 (FishRealtimeDuplexSession, OutputRouter, ATD controller).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.core.sched.hybrid_checkpoint import (
    CHECKPOINT_PAUSE_AND_PARK_KEY,
    CHECKPOINT_RESTORE_TAG_KEY,
    CHECKPOINT_SAVE_TAG_KEY,
)
from vllm_omni.engine.duplex.config import DuplexOverlapPolicy, DuplexTurnState
from vllm_omni.engine.duplex.session import overlap_policy
from vllm_omni.engine.duplex.turn_controller import (
    EagerDraftState,
    LookbackPcmRingBuffer,
    TurnController,
    TurnControllerEvent,
    TurnControllerOutput,
)
from vllm_omni.model_executor.models.fish_realtime.audio_frontend import chunk_available_at_samples
from vllm_omni.model_executor.models.fish_realtime.decode_chain import (
    BG_SILENT,
    EV_EAGER,
    EV_TAKEN,
    TURN_TOKEN_ORDER,
)
from vllm_omni.model_executor.models.fish_realtime.duplex import (
    FishAtdTurnController,
    FishRealtimeDuplexSession,
    FishRealtimeOutputRouter,
)
from vllm_omni.model_executor.models.fish_realtime.pipeline import FISH_REALTIME_DUPLEX_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_output_router_strips_think_guards_tool_call_and_supports_both_tts_modes():
    # Streamed-text mode (Qwen3-TTS): char-by-char fragmented deltas must never leak <think> or <tool_call>.
    router = FishRealtimeOutputRouter(starts_in_think=True, tts_mode="streamed_text")
    stream = (
        "internal plan 1 + 1 < 3\n</think>\n\n"
        "Sure, 2 < 5 is true! "
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nShanghai\n</parameter>\n</function>\n</tool_call>"
    )
    spoken_acc = []
    tts_acc = []
    tools_acc = []
    saw_think_done = False
    for ch in stream:
        d = router.feed(ch)
        spoken_acc.append(d.spoken_delta)
        tts_acc.extend(d.tts_chunks)
        tools_acc.extend(d.tool_calls)
        saw_think_done |= d.thinking_finished
    fin = router.feed("", is_final=True)
    spoken_acc.append(fin.spoken_delta)
    tts_acc.extend(fin.tts_chunks)
    tools_acc.extend(fin.tool_calls)

    assert saw_think_done is True
    assert "internal plan" in router.reasoning_full
    assert "internal plan" not in "".join(tts_acc)
    assert "<tool_call>" not in "".join(tts_acc)
    assert "get_weather" not in "".join(tts_acc)
    assert "".join(spoken_acc) == "Sure, 2 < 5 is true! "
    assert len(tools_acc) == 1 and "Shanghai" in tools_acc[0]
    assert router.format_clean_assistant_history_turn("Sure, 2 < 5 is true!") == (
        "<|im_start|>assistant\nSure, 2 < 5 is true!<|im_end|>\n"
    )

    # Sentence mode (Drama 3): splits into natural clauses on punctuation.
    s_router = FishRealtimeOutputRouter(starts_in_think=True, tts_mode="sentence", min_clause_chars=5)
    d1 = s_router.feed("plan</think>\n\n你好世界，今天上海天气非常不错！你想去哪里玩？", is_final=True)
    assert len(d1.tts_chunks) >= 2
    assert "".join(d1.tts_chunks) == "你好世界，今天上海天气非常不错！你想去哪里玩？"


def test_lookback_pcm_ring_buffer_wraparound_and_exact_slice():
    ring = LookbackPcmRingBuffer(sample_rate=16000, capacity_ms=1000)  # 16,000 samples
    # Append 2.5 seconds monotonically (0..39999) so the ring wraps 2.5 times.
    all_pcm = np.arange(40000, dtype=np.float32)
    for start in range(0, 40000, 3200):
        ring.append(all_pcm[start : start + 3200])
    assert ring.total_samples == 40000

    # Last 640 ms = 10,240 samples -> [29760 .. 39999]
    lb = ring.slice_lookback(640)
    assert lb.shape == (10240,)
    assert np.array_equal(lb, all_pcm[-10240:])

    # Requesting > capacity clamps cleanly to 1.0 s (16,000 samples).
    full = ring.slice_lookback(2000)
    assert full.shape == (16000,)
    assert np.array_equal(full, all_pcm[-16000:])


def test_overlap_policy_three_level_turn_controller():
    reset_calls = [0]
    fake_session = SimpleNamespace(
        capabilities=SimpleNamespace(supports_barge_in=True),
        config=SimpleNamespace(overlap_policy=DuplexOverlapPolicy.TURN_CONTROLLER.value, overlap_short_ack_ms=300),
        overlap_speech_ms=0,
        reset_overlap_speech=lambda: reset_calls.__setitem__(0, reset_calls[0] + 1),
    )

    # 1. Backchannel -> continue_output, buffer_audio=False
    dec_bc = overlap_policy.decide(
        fake_session,
        {"turn_controller_event": "backchannel", "audio_ms": 320},
        {},
        auto_responds=False,
    )
    assert dec_bc["action"] == "continue_output"
    assert dec_bc["buffer_audio"] is False

    # 2. Third-party -> continue_output, buffer_audio=False
    dec_tp = overlap_policy.decide(
        fake_session,
        {"turn_controller_event": "third_party", "audio_ms": 320},
        {},
        auto_responds=False,
    )
    assert dec_tp["action"] == "continue_output"
    assert dec_tp["buffer_audio"] is False

    # 3. Taken -> immediate barge_in with onset lookback recovery
    dec_taken = overlap_policy.decide(
        fake_session,
        {"turn_controller_event": "taken", "onset_lookback_ms": 640, "audio_ms": 320},
        {},
        auto_responds=False,
    )
    assert dec_taken["action"] == "barge_in"
    assert dec_taken["buffer_audio"] is True
    assert dec_taken["onset_lookback_ms"] == 640


class _ScriptedTurnController(TurnController):
    def __init__(self, script: list[list[TurnControllerOutput]]) -> None:
        self._script = list(script)
        self.seen_playing: list[bool] = []

    async def step(self, pcm: np.ndarray, *, assistant_playing: bool) -> list[TurnControllerOutput]:
        del pcm
        self.seen_playing.append(assistant_playing)
        return self._script.pop(0) if self._script else []

    async def reset(self) -> None:
        self._script.clear()


@pytest.mark.asyncio
async def test_duplex_session_eager_draft_rollback_promote_and_barge_in():
    script = [
        [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=640)],
        [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=1)],
        [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=2)],
        [TurnControllerOutput(TurnControllerEvent.RESUMED, chunk_index=3)],
        [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=4)],
        [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=5)],
        [TurnControllerOutput(TurnControllerEvent.BACKCHANNEL, chunk_index=6)],
        [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=7, onset_lookback_ms=640)],
    ]
    tc = _ScriptedTurnController(script)
    sess = FishRealtimeDuplexSession(tc, tts_mode="streamed_text")

    # Step 0: User takes floor (1.0 s PCM -> 640 ms recovered = 10,240 samples).
    _, acts0 = await sess.on_client_audio(np.ones(10240, dtype=np.float32))
    assert sess.turn_state == DuplexTurnState.USER_SPEAKING
    assert acts0 == []

    # Step 1: Another 0.5 s audio completes 1.0 s Thinker block -> prefill_audio_block + SAVE C_floor.
    _, acts1 = await sess.on_client_audio(np.ones(8000, dtype=np.float32))
    assert len(acts1) == 1
    assert acts1[0].kind == "prefill_audio_block"
    assert acts1[0].advance_encoder_cache is True
    assert acts1[0].checkpoint_directives[CHECKPOINT_SAVE_TAG_KEY] == "floor"

    # Step 2: EAGER_END -> EAGER_DRAFTING, advance_encoder_cache=False (C_floor zero-copy!).
    _, acts2 = await sess.on_client_audio(np.zeros(3200, dtype=np.float32))
    assert sess.turn_state == DuplexTurnState.EAGER_DRAFTING
    assert acts2[0].kind == "start_eager_draft"
    assert acts2[0].advance_encoder_cache is False
    # Draft outputs are held behind EagerDraftGate.
    _, held = sess.on_thinker_delta("plan</think>Draft reply", token_ids=[1, 2])
    assert held is True
    assert sess.on_tts_audio_chunk(b"\x01\x02\x03") is True
    assert sess.eager_gate.state == EagerDraftState.HOLDING

    # Step 3: RESUMED -> silently discard gate & emit PAUSE_AND_PARK + RESTORE C_floor.
    _, acts3 = await sess.on_client_audio(np.ones(3200, dtype=np.float32))
    assert sess.turn_state == DuplexTurnState.USER_SPEAKING
    assert sess.eager_gate.state == EagerDraftState.IDLE
    assert acts3[0].kind == "rollback_eager_draft"
    assert acts3[0].checkpoint_directives[CHECKPOINT_PAUSE_AND_PARK_KEY] is True
    assert acts3[0].checkpoint_directives[CHECKPOINT_RESTORE_TAG_KEY] == "floor"

    # Step 4: Second EAGER_END saves C_turn in its own dual-tag slot + holds pre-synthesized audio.
    _, acts4 = await sess.on_client_audio(np.zeros(3200, dtype=np.float32))
    assert acts4[0].kind == "start_eager_draft"
    assert acts4[0].checkpoint_directives[CHECKPOINT_SAVE_TAG_KEY] == "turn"
    sess.on_thinker_delta("ok</think>Hello world!", token_ids=[10, 11])
    sess.on_tts_audio_chunk(b"AUDIO_FRAME_1")

    # Step 5: TURN_END -> instantaneous promote flushing pre-synthesized audio (C_turn already saved)!
    _, acts5 = await sess.on_client_audio(np.zeros(3200, dtype=np.float32))
    assert acts5[0].kind == "promote_eager_draft"
    assert CHECKPOINT_SAVE_TAG_KEY not in acts5[0].checkpoint_directives
    assert acts5[0].promoted_release is not None
    assert acts5[0].promoted_release.text_chunks == ("Hello world!",)
    assert acts5[0].promoted_release.audio_chunks == (b"AUDIO_FRAME_1",)

    # Step 6: Assistant is playing; BACKCHANNEL -> continue_output, NO barge-in!
    sess.set_assistant_playing(True)
    _, acts6 = await sess.on_client_audio(np.ones(3200, dtype=np.float32))
    assert tc.seen_playing[-1] is True
    assert acts6[0].kind == "continue_output"
    assert sess.assistant_playing is True

    # Step 7: TAKEN during playback -> BARGE_IN + PAUSE_AND_PARK + RESTORE C_turn + Y_played + 640 ms lookback!
    _, acts7 = await sess.on_client_audio(np.ones(5120, dtype=np.float32), played_text_on_barge_in="Hello")
    assert acts7[0].kind == "barge_in"
    assert acts7[0].checkpoint_directives[CHECKPOINT_PAUSE_AND_PARK_KEY] is True
    assert acts7[0].checkpoint_directives[CHECKPOINT_RESTORE_TAG_KEY] == "turn"
    assert acts7[0].history_text == "<|im_start|>assistant\nHello<|im_end|>\n"
    assert acts7[0].pcm is None
    assert sess._user_pcm_buf.size == 10240


@pytest.mark.asyncio
async def test_barge_in_preserves_contiguous_mel_and_resets_cache_on_first_audio():
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
    from vllm_omni.model_executor.models.fish_realtime.audio_frontend import FishAudioFeatureExtractor
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *args: "")
    state = plugin.create_session_state()
    fence = DuplexFence(session_id="onset", epoch=0, turn_id=1)
    rid = duplex_resource_request_id(fence, "stage0")
    plugin._fish_data_plane.bind_session_state(fence.session_id, state)
    sess = state.coordinator
    events = (TurnControllerEvent.TAKEN, TurnControllerEvent.SPEAK, TurnControllerEvent.TURN_END)
    sess.turn_controller = _ScriptedTurnController([[TurnControllerOutput(event)] for event in events])
    sess.set_assistant_playing(True)
    wav = np.random.default_rng(12).normal(0, 0.2, 32000).astype(np.float32)
    sess.lookback.append(wav[:5120])
    extractor = FishAudioFeatureExtractor()
    chunks = []
    for i, frame in enumerate((wav[5120:10240], wav[10240:16240], wav[16240:])):
        _, actions = await sess.on_client_audio(frame, played_text_on_barge_in="已播放")
        prompt = plugin.plan_append(
            request_id=rid,
            fence=fence,
            session_config={},
            runtime_config={},
            seq=i,
            turn_seq=i,
            payload={"control_plane_actions": actions},
            final=False,
            sampling_params=None,
        ).prompt
        if i == 0:
            assert "multi_modal_data" not in prompt
            assert prompt["model_intermediate_buffer"][CHECKPOINT_RESTORE_TAG_KEY] == "turn"
            continue
        flags = prompt["mm_processor_kwargs"]
        assert flags["audio_reset_cache"] == (i == 1)
        pcm, _ = prompt["multi_modal_data"]["audio"][0]
        chunks.append(extractor.extract(pcm, is_streaming_block=flags["audio_is_streaming_block"]))
    torch.testing.assert_close(torch.cat(chunks, dim=1), extractor.extract(wav))


@pytest.mark.asyncio
async def test_short_barge_in_eager_resume_keeps_one_user_header_and_resets_once():
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *args: "")
    state = plugin.create_session_state()
    fence = DuplexFence(session_id="short", epoch=0)
    rid = duplex_resource_request_id(fence, "stage0")
    plugin._fish_data_plane.bind_session_state(fence.session_id, state)
    events = (TurnControllerEvent.TAKEN, TurnControllerEvent.EAGER_END, TurnControllerEvent.RESUMED)
    state.coordinator.turn_controller = _ScriptedTurnController([[TurnControllerOutput(event)] for event in events])
    state.coordinator.set_assistant_playing(True)
    samples = np.arange(16500, dtype=np.float32)
    prompts: list[dict[str, Any]] = []
    for frame in (samples[:5120], samples[5120:10240], samples[10240:]):
        _, actions = await state.coordinator.on_client_audio(frame, played_text_on_barge_in="好")
        item = state.audio_buffer.prepare_append(
            {"control_plane_actions": actions}, operation_id="append", chunk_period_ms=320, allow_emit=True
        )
        while item is not None:
            plan = plugin.plan_append(
                request_id=rid,
                fence=fence,
                session_config={},
                runtime_config={},
                seq=len(prompts),
                turn_seq=0,
                payload=item.payload,
                final=False,
                sampling_params=None,
            )
            prompts.append(plan.prompt)
            item.commit()
            item = state.audio_buffer.prepare_backlog(operation_id="next", chunk_period_ms=320)
    history, floor, tail, generate, restore, block = prompts
    assert history["prompt"] == "<|im_start|>assistant\n好<|im_end|>\n"
    assert floor["model_intermediate_buffer"][CHECKPOINT_SAVE_TAG_KEY] == "floor"
    assert tail["mm_processor_kwargs"]["audio_reset_cache"] is True
    assert tail["mm_processor_kwargs"]["audio_advance_cache"] is False
    assert generate["prompt"].startswith("<|im_start|>assistant")
    assert restore["model_intermediate_buffer"][CHECKPOINT_RESTORE_TAG_KEY] == "floor"
    assert block["mm_processor_kwargs"]["audio_reset_cache"] is False
    assert floor["prompt"] + restore["prompt"] + block["prompt"] == (
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
    )
    np.testing.assert_array_equal(block["multi_modal_data"]["audio"][0][0], samples[:16240])


@pytest.mark.asyncio
async def test_atd_speech_on_last_confirmation_tick_cancels_the_draft():
    from vllm_omni.model_executor.models.fish_realtime.decode_chain import BG_SPEAK

    tokens = [EV_TAKEN, EV_EAGER, BG_SILENT, BG_SILENT, BG_SPEAK]

    async def score(window, playing, index):
        logits = torch.full((8,), -100.0)
        logits[TURN_TOKEN_ORDER.index(tokens[index])] = 100
        return logits

    session = FishRealtimeDuplexSession(FishAtdTurnController(score, preroll_chunks=0))
    samples = np.zeros(chunk_available_at_samples(4), dtype=np.float32)
    boundary = chunk_available_at_samples(3)
    await session.on_client_audio(samples[:boundary])
    assert session.eager_gate.is_holding
    assert session.on_tts_audio_chunk(b"pending", sample_rate_hz=44100)
    decisions, actions = await session.on_client_audio(samples[boundary:])
    assert decisions[-1].event == TurnControllerEvent.RESUMED
    assert actions[0].kind == "rollback_eager_draft"
    assert not session.eager_gate.is_holding
    assert session.turn_state == DuplexTurnState.USER_SPEAKING


@pytest.mark.asyncio
async def test_fish_atd_turn_controller_streaming_and_duplex_pipeline_yamls():
    # Mock ATD scorer returning sharp one-hot logits for TAKEN -> EAGER -> SILENT x 3 (TURN_END).
    seq = [EV_TAKEN, EV_EAGER, BG_SILENT, BG_SILENT, BG_SILENT, BG_SILENT]
    seen_playing: list[bool] = []

    async def fake_scorer(window: torch.Tensor, assistant_playing: bool, ctx_chunk: int) -> torch.Tensor:
        assert window.shape == (128, 300)
        seen_playing.append(assistant_playing)
        tok = seq[min(ctx_chunk, len(seq) - 1)]
        logits = torch.full((len(TURN_TOKEN_ORDER),), -10.0)
        logits[TURN_TOKEN_ORDER.index(tok)] = 10.0
        return logits

    # Exercise the deployed confirmation defaults (two confirmations plus one extra
    # chunk) without preroll so synthetic token fixtures map 1:1 to chunk indices.
    ctrl = FishAtdTurnController(fake_scorer, preroll_chunks=0)
    pcm = np.zeros(chunk_available_at_samples(4), dtype=np.float32)
    outs = await ctrl.step(pcm, assistant_playing=False)
    events = [o.event for o in outs]
    assert events[0] == TurnControllerEvent.TAKEN
    assert outs[0].onset_lookback_ms == 640
    assert events[1] == TurnControllerEvent.EAGER_END
    assert events[2:4] == [TurnControllerEvent.SILENT] * 2
    assert events[4] == TurnControllerEvent.TURN_END
    assert len(seen_playing) == 5

    # Verify duplex pipeline topologies + both production 4-stage deploy YAMLs merge cleanly.
    from types import SimpleNamespace

    from vllm_omni.engine.duplex.contracts import (
        DuplexFence,
        duplex_is_turn_controller_request,
        duplex_turn_controller_request_id,
    )
    from vllm_omni.engine.duplex.plugin import DuplexModelPlugin
    from vllm_omni.model_executor.models.fish_realtime.duplex import FishRealtimeDuplexPlugin
    from vllm_omni.model_executor.models.fish_realtime.pipeline import (
        FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE,
        FISH_REALTIME_DUPLEX_QWEN3_TTS_PIPELINE,
        FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE,
    )
    from vllm_omni.model_executor.stage_input_processors.fish_realtime import (
        set_default_qwen3_tts_model_path,
        set_default_tts_model_path,
        thinker2drama3,
        thinker2qwen3tts,
        thinker2s2pro,
    )

    assert "fish_realtime_duplex" in OMNI_PIPELINES
    assert "fish_realtime_duplex_drama3" in OMNI_PIPELINES
    assert "fish_realtime_duplex_qwen3_tts" in OMNI_PIPELINES
    assert FISH_REALTIME_DUPLEX_PIPELINE is FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[0].duplex_plane_role == "data"
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[1].duplex_plane_role == "turn_controller"
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[2].model_stage == "fish_speech_slow_ar"
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[3].model_stage == "dac_decoder"
    assert len(FISH_REALTIME_DUPLEX_PIPELINE.stages) == 4
    assert len(FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE.stages) == 4
    assert len(FISH_REALTIME_DUPLEX_QWEN3_TTS_PIPELINE.stages) == 4

    s2_deploy = load_deploy_config(get_deploy_config_path("fish_realtime_duplex_s2_pro.yaml"))
    s2_stages = merge_pipeline_deploy(FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE, s2_deploy)
    assert len(s2_stages) == 4
    assert s2_stages[0].yaml_engine_args["enable_prefix_caching"] is False
    assert s2_stages[0].yaml_engine_args["speculative_config"] == {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }
    assert s2_stages[1].yaml_engine_args["enable_prefix_caching"] is False
    assert s2_stages[1].yaml_engine_args["max_num_batched_tokens"] == 1024
    assert s2_stages[2].yaml_engine_args["enable_chunked_prefill"] is False
    assert s2_stages[2].yaml_engine_args["async_scheduling"] is False
    assert s2_stages[2].yaml_engine_args["max_num_batched_tokens"] == 16384
    assert s2_stages[3].yaml_engine_args["async_scheduling"] is True
    s2_conn_extra = s2_deploy.connectors["connector_of_shared_memory"]["extra"]
    assert s2_conn_extra["fish_speech_dac_cuda_graphs"] is True
    assert s2_conn_extra["fish_speech_dac_stateful"] is True

    qwen_deploy = load_deploy_config(get_deploy_config_path("fish_realtime_duplex_qwen3_tts.yaml"))
    qwen_stages = merge_pipeline_deploy(FISH_REALTIME_DUPLEX_QWEN3_TTS_PIPELINE, qwen_deploy)
    assert len(qwen_stages) == 4
    assert qwen_stages[0].yaml_engine_args["enable_prefix_caching"] is False
    assert qwen_stages[1].yaml_engine_args["max_num_batched_tokens"] == 1024

    drama_deploy = load_deploy_config(get_deploy_config_path("fish_realtime_duplex_drama3.yaml"))
    drama_stages = merge_pipeline_deploy(FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE, drama_deploy)
    assert len(drama_stages) == 4
    assert drama_stages[2].yaml_engine_args["enable_prefix_caching"] is False

    # Verify formal DuplexModelPlugin subclass wiring + configure_resolved_stages + stage processors.
    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "")
    assert isinstance(plugin, DuplexModelPlugin)
    plugin.configure_pipeline(FISH_REALTIME_DUPLEX_PIPELINE)
    assert plugin.thinker_stage_id == 0
    assert plugin.turn_controller_stage_id == 1
    assert plugin.tts_stage_id == 2
    assert plugin.audio_stage_id == 3
    assert plugin._tts_backend == "s2_pro"
    assert plugin._tts_mode == "sentence"
    assert plugin._fish_data_plane.default_audio_sample_rate_hz == 44100
    plugin.configure_resolved_stages(
        [
            SimpleNamespace(stage_id=0, model_config=SimpleNamespace(model="/models/thinker")),
            SimpleNamespace(stage_id=1, model_config=SimpleNamespace(model="/models/atd")),
            SimpleNamespace(stage_id=2, model_config=SimpleNamespace(model="/models/s2-pro")),
            SimpleNamespace(stage_id=3, model_config=SimpleNamespace(model="/models/s2-pro")),
        ],
        local_full_pipeline=True,
    )
    assert plugin._tts_model_path == "/models/s2-pro"
    caps = plugin.capabilities(max_sessions=16)
    assert caps.supports_barge_in is True and caps.supports_core_resumable_request is True
    assert caps.chunk_period_ms == 320

    # Control-plane request id is epoch-independent and recognized by guard.
    tc_req_id = duplex_turn_controller_request_id("sess-42")
    assert duplex_is_turn_controller_request(tc_req_id) is True

    # Stage input processors strip <think> and <tool_call> cleanly and fail fast without tokenizer.
    fake_out = SimpleNamespace(
        request_id="req-1",
        outputs=[SimpleNamespace(text='<think>\nplan\n</think>\n\nHello there!<tool_call>{"name":"t"}</tool_call>')],
    )
    set_default_tts_model_path("s2_pro", None)
    set_default_tts_model_path("drama3", None)
    set_default_qwen3_tts_model_path(None)
    with pytest.raises(RuntimeError, match="thinker2s2pro requires a real s2_pro tokenizer"):
        thinker2s2pro([fake_out])
    with pytest.raises(RuntimeError, match="thinker2drama3 requires a real drama3 tokenizer"):
        thinker2drama3([fake_out])
    with pytest.raises(RuntimeError, match="thinker2qwen3tts requires a real Qwen3-TTS tokenizer"):
        thinker2qwen3tts([fake_out])

    class _FakeFishTok:
        unk_token_id = 0
        _special = {
            "<|im_start|>": 100,
            "<|im_end|>": 101,
            "<|voice|>": 102,
            "<|audio_start|>": 103,
            "<|audio_end|>": 104,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._special.get(token, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [200 + (i % 50) for i in range(max(1, len(text)))]

        def __call__(self, text: str, padding: bool = False) -> dict[str, list[int]]:
            del padding
            return {"input_ids": list(range(len(text) + 8))}

    fake_tok = _FakeFishTok()
    s2_in = thinker2s2pro([fake_out], prompt={"additional_information": {"_tts_tokenizer": fake_tok}})
    assert len(s2_in) == 1 and s2_in[0]["additional_information"]["text"] == ["Hello there!"]
    assert s2_in[0]["prompt_token_ids"][-1] == 102  # ends with <|voice|>

    # S2-Pro voice-clone path uses exact normalized prompt length.
    s2_clone_in = thinker2s2pro(
        [fake_out],
        prompt={
            "additional_information": {
                "_tts_tokenizer": fake_tok,
                "ref_audio_wav": np.zeros(44100, dtype=np.float32),
                "ref_audio_sr": 44100,
                "ref_text": "Reference clip.",
            }
        },
    )
    assert len(s2_clone_in) == 1
    assert s2_clone_in[0]["additional_information"]["fish_structured_voice_clone"] is True
    assert len(s2_clone_in[0]["prompt_token_ids"]) > 20

    qwen_in = thinker2qwen3tts([fake_out], prompt={"additional_information": {"_tts_tokenizer": fake_tok}})
    assert len(qwen_in) == 1 and qwen_in[0]["additional_information"]["text"] == ["Hello there!"]
    assert len(qwen_in[0]["prompt_token_ids"]) > 0

    drama_in = thinker2drama3([fake_out], prompt={"additional_information": {"_tts_tokenizer": fake_tok}})
    assert len(drama_in) == 1 and drama_in[0]["additional_information"]["text"] == "Hello there!"
    assert len(drama_in[0]["prompt_token_ids"]) > 0

    # Parse <tool_call> natively in plugin.
    call = plugin.parse_function_call(
        {"text": 'ok <tool_call>{"id": "c1", "name": "get_weather", "arguments": {"city": "SH"}}</tool_call>'}
    )
    assert call is not None and call["name"] == "get_weather" and call["call_id"] == "c1"

    # Barge-in WITHOUT explicit played_text_on_barge_in must preserve spoken_full (ordering bug regression!).
    tc_barge = _ScriptedTurnController(
        [[TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=640)]]
    )
    sess_barge = FishRealtimeDuplexSession(tc_barge)
    sess_barge.turn_state = DuplexTurnState.ASSISTANT_PLAYING
    sess_barge.assistant_playing = True
    sess_barge.on_thinker_delta("secret</think>Spoken prefix before interrupt")
    _, b_acts = await sess_barge.on_client_audio(np.ones(5120, dtype=np.float32))
    assert b_acts[0].kind == "barge_in"
    assert b_acts[0].history_text == "<|im_start|>assistant\nSpoken prefix before interrupt<|im_end|>\n"
    assert (
        plugin.plan_append(
            request_id="req-b",
            fence=DuplexFence(session_id="sess-42", epoch=1, turn_id=1),
            session_config={},
            runtime_config={"voice": "Vivian"},
            seq=1,
            turn_seq=1,
            payload={"fish_realtime_actions": b_acts},
            final=False,
            sampling_params=None,
        ).prompt["additional_information"][CHECKPOINT_RESTORE_TAG_KEY]
        == "turn"
    )


def test_session_state_concrete_and_pcm_buffer_concatenation():
    """FishRealtimeSessionState is concrete with base monotonic fields; PCM buffer preserves all chunks."""
    import pybase64 as base64

    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimePcmBuffer,
        FishRealtimeSessionState,
    )

    state = FishRealtimeSessionState()
    assert state.last_native_submit_monotonic is None
    assert state.silence_deadline_monotonic is None
    state.retain_committed_audio({"audio": "AA=="}, operation_id="op-1", reserved_bytes=4)
    assert state.clear_committed_audio() == 4
    state.clear_continuation()

    buf = FishRealtimePcmBuffer()
    chunks = [b"\x01\x02", b"\x03\x04", b"\x05\x06"]
    for i, raw in enumerate(chunks):
        buf.prepare_append(
            {"audio": base64.b64encode(raw).decode("ascii"), "format": "pcm16"},
            operation_id=f"op-{i}",
            chunk_period_ms=320,
            allow_emit=False,
        )
    flushed = buf.flush(chunk_period_ms=320)
    assert flushed is not None
    assert base64.b64decode(str(flushed["audio"])) == b"\x01\x02\x03\x04\x05\x06"
    assert buf.pending_byte_count == 0


def test_plan_append_empty_actions_ndarray_and_xml_tool_call():
    """plan_append respects explicit empty actions with ndarray audio; parse_function_call handles XML."""
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin
    from vllm_omni.model_executor.stage_input_processors.fish_realtime import thinker2drama3

    plugin = FishRealtimeDuplexPlugin(lambda audio, sr, fmt, speed: "b64")
    fence = DuplexFence(session_id="sess-xml", epoch=1, turn_id=1)

    # Explicit empty fish_realtime_actions with multi-element np.ndarray must NOT leak audio or crash.
    plan = plugin.plan_append(
        request_id="req-empty",
        fence=fence,
        session_config={},
        runtime_config={"voice": "Vivian"},
        seq=0,
        turn_seq=0,
        payload={"fish_realtime_actions": [], "audio": np.ones(512, dtype=np.float32)},
        final=False,
        sampling_params=None,
    )
    assert "multi_modal_data" not in plan.prompt

    # XML tool call matching FISH_REALTIME_THINKER_CHAT_TEMPLATE.
    xml_call = (
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nShanghai\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = plugin.parse_function_call({"text": xml_call})
    assert parsed is not None
    assert parsed["name"] == "get_weather"
    assert '"city": "Shanghai"' in parsed["arguments"]
    assert '"days": 3' in parsed["arguments"]

    # JSON fallback continues to work.
    json_parsed = plugin.parse_function_call({"text": '<tool_call>{"name": "ping", "arguments": {"x": 1}}</tool_call>'})
    assert json_parsed is not None and json_parsed["name"] == "ping"

    # thinker2drama3 returns OmniTokensPrompt sized via FishOmniForConditionalGeneration.
    class _FakeDramaTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [10] * max(1, len(text))

    drama_prompts = thinker2drama3(
        [{"text": "<think>hi</think>Hello world."}],
        prompt={"additional_information": {"_tts_tokenizer": _FakeDramaTok()}},
    )
    assert len(drama_prompts) == 1
    assert drama_prompts[0]["additional_information"]["text"] == "Hello world."
    assert len(drama_prompts[0]["prompt_token_ids"]) > 10


def test_data_plane_project_unwraps_model_channel_outputs_and_stage_routing():
    """DataPlane unwraps data_plane_outputs with standard ModelChannel keys; Orchestrator skips ATD."""
    from types import SimpleNamespace

    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_ephemeral_stage_request_id
    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexPlugin,
        FishRealtimeSessionState,
    )

    plugin = FishRealtimeDuplexPlugin(lambda audio, sr, fmt, speed: "ENCODED_B64")
    state = FishRealtimeSessionState()
    plugin._fish_data_plane.bind_session_state("sess-proj", state)
    plugin._fish_data_plane.thinker_stage_id = 0
    plugin._fish_data_plane.audio_stage_id = 3

    rid = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-proj", epoch=1, turn_id=2), stage_id=0)
    thinker_out = SimpleNamespace(
        request_id=rid,
        stage_id=0,
        finished=False,
        outputs=[SimpleNamespace(text="<think>plan</think>Hello!", token_ids=[1, 2])],
        multimodal_output=None,
    )
    events = list(
        plugin.data_plane.project(
            {"data_plane_outputs": [thinker_out]},
            context={"modalities": ("text", "audio"), "response_format": "pcm16"},
        )
    )
    assert len(events) == 1
    assert events[0]["text"] == "Hello!"
    assert events[0]["data_plane_request_id"] == rid
    assert events[0]["model_turn_id"] == 2
    assert events[0]["sample_rate_hz"] == 44100
    assert events[0]["end_of_turn"] is False

    audio_out = SimpleNamespace(
        request_id=rid,
        stage_id=3,
        finished=True,
        outputs=[],
        multimodal_output={"audio": np.zeros(240, dtype=np.float32), "sr": 24000},
    )
    audio_events = list(
        plugin.data_plane.project(
            {"data_plane_outputs": [audio_out]},
            context={"modalities": ("text", "audio"), "response_format": "pcm16"},
        )
    )
    assert len(audio_events) == 1
    assert audio_events[0]["audio_data"] == "ENCODED_B64"
    assert audio_events[0]["sample_rate_hz"] == 24000
    assert audio_events[0]["audio_complete"] is True
    assert audio_events[0]["end_of_turn"] is True
    # Assistant turn completion queued C_turn <think>-stripping action.
    assert any(a.kind == "strip_think_history" for a in state._pending_post_turn_actions)

    # Orchestrator._resolve_next_stage_id skips ATD sidecar (stage 1) and routes stage 0 -> stage 2.
    orch = Orchestrator.__new__(Orchestrator)
    orch.stage_pools = [
        SimpleNamespace(stage_config=SimpleNamespace(duplex_plane_role="data"), stage_vllm_config=None),
        SimpleNamespace(stage_config=SimpleNamespace(duplex_plane_role="turn_controller"), stage_vllm_config=None),
        SimpleNamespace(stage_config=SimpleNamespace(duplex_plane_role="data"), stage_vllm_config=None),
        SimpleNamespace(stage_config=SimpleNamespace(duplex_plane_role="data"), stage_vllm_config=None),
    ]
    orch.stage_metadata = [
        SimpleNamespace(engine_input_source=[]),
        SimpleNamespace(engine_input_source=[]),
        SimpleNamespace(engine_input_source=[0]),
        SimpleNamespace(engine_input_source=[2]),
    ]
    assert Orchestrator._resolve_next_stage_id(orch, 0) == 2
    assert Orchestrator._resolve_next_stage_id(orch, 2) == 3


@pytest.mark.asyncio
async def test_atd_scorer_returns_tensor_and_context_reset_closes_sidecar():
    """ATD scorer returns torch.Tensor; 906/2000-chunk on_context_reset closes sidecar stage request."""
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeSessionState

    closed_ids: list[tuple[str, bool]] = []
    submitted_ids: list[str] = []

    class _FakeStagePort:
        def turn_controller_stage_id(self) -> int:
            return 1

        def sampling_defaults(self) -> tuple[object, ...]:
            return ()

        async def submit_turn_controller(self, ctx: object, prompt: object, *, already_submitted: bool = False) -> None:
            del prompt, already_submitted
            submitted_ids.append(str(getattr(ctx, "request_id", "")))
            state.resolve_atd_output(SimpleNamespace(outputs=[SimpleNamespace(logprobs=[{}])]))

        async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
            closed_ids.append((request_id, abort))

    state = FishRealtimeSessionState()
    state._active_stage_port = _FakeStagePort()  # type: ignore[assignment]
    state._active_session = SimpleNamespace(session_id="sess-atd")

    logits = await state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 0)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (8,)
    assert len(submitted_ids) == 1

    await state._on_atd_context_reset("hard")
    assert closed_ids == [(submitted_ids[0], True)]
    assert state.turn_controller_submitted is False
    assert state.turn_controller_request_id is None

    # Next chunk opens a fresh turn_controller request id with incremented generation.
    await state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 1)
    assert len(submitted_ids) == 2
    assert submitted_ids[1] != submitted_ids[0]


@pytest.mark.asyncio
async def test_atd_onset_and_end_are_invariant_to_client_packet_size():
    from vllm_omni.model_executor.models.fish_realtime.decode_chain import BG_SPEAK, EV_TURN_END
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    async def score(window, playing, index):
        token = [EV_TAKEN, BG_SPEAK, BG_SPEAK, BG_SPEAK, EV_TURN_END][index]
        logits = torch.full((8,), -100.0)
        logits[TURN_TOKEN_ORDER.index(token)] = 100
        return logits

    async def replay(packets):
        plugin = FishRealtimeDuplexPlugin(lambda *args: "")
        state = plugin.create_session_state()
        state.coordinator.turn_controller = FishAtdTurnController(score, preroll_chunks=0)
        session = SimpleNamespace(session_id="burst", active_request_id=None)
        actions = []
        for i, packet in enumerate(packets):
            result = await plugin.step_control_plane_audio(
                state, SimpleNamespace(), {"audio": packet}, assistant_playing=i == 0, session=session
            )
            if i == 0:
                assert result["turn_controller_event"] == "taken"
            actions.extend(result["control_plane_payload"]["control_plane_actions"])
        assert [a.kind for a in actions] == ["barge_in", "prefill_audio_block", "commit_user_turn"]
        return np.concatenate([actions[1].pcm[:16000], actions[2].pcm])

    speech = np.arange(chunk_available_at_samples(4), dtype=np.float32)
    packet = np.concatenate([speech, np.full(1000, -1, dtype=np.float32)])
    np.testing.assert_array_equal(await replay([packet]), speech)
    np.testing.assert_array_equal(await replay(np.split(packet, [5360, 10480, 15600, 20720])), speech)


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed_taken", [True, False])
async def test_same_packet_atd_transitions_never_replay_audio_or_unsubmitted_drafts(delayed_taken):
    from vllm_omni.model_executor.models.fish_realtime.decode_chain import BG_SPEAK, EV_RESUMED, EV_TURN_END

    tokens = (
        [BG_SPEAK] * 4 + [EV_TAKEN, EV_TURN_END]
        if delayed_taken
        else [EV_TAKEN, EV_EAGER, EV_RESUMED, BG_SPEAK, EV_TURN_END]
    )

    async def score(window, playing, index):
        logits = torch.full((8,), -100.0)
        logits[TURN_TOKEN_ORDER.index(tokens[index])] = 100
        return logits

    session = FishRealtimeDuplexSession(FishAtdTurnController(score, preroll_chunks=0))
    pcm = np.arange(chunk_available_at_samples(len(tokens) - 1), dtype=np.float32)
    _, actions = await session.on_client_audio(pcm)
    assert not any(a.kind in ("start_eager_draft", "rollback_eager_draft") for a in actions)
    block, tail = [a.pcm for a in actions if a.pcm is not None]
    np.testing.assert_array_equal(np.concatenate([block[:16000], tail]), pcm)


@pytest.mark.asyncio
async def test_atd_preserves_rolling_history_without_retaining_the_call():
    from vllm_omni.model_executor.models.fish_realtime.audio_frontend import StreamingLogMel

    wav = np.random.default_rng(35).standard_normal(5120 * 50 + 240).astype(np.float32)
    reference = StreamingLogMel()
    reference.append(wav)
    seen = []

    async def score(window, playing, index):
        torch.testing.assert_close(window, reference.history_window(index), atol=1e-5, rtol=1e-5)
        seen.append(index)
        return torch.zeros(8)

    controller = FishAtdTurnController(score, preroll_chunks=0)
    for batch in np.array_split(wav, 17):
        await controller.step(batch, assistant_playing=False)
        assert sum(t.size(1) for t in controller._mel._frames) <= 300
    assert seen == list(range(50))


@pytest.mark.asyncio
async def test_atd_default_preroll_warms_4_silent_chunks_before_caller_chunk_0():
    """Default preroll_chunks=4 warms ATD with 4 silent chunks before caller chunk 0."""
    scored_indices: list[tuple[int, bool]] = []

    async def score(window, playing, index):
        scored_indices.append((index, playing))
        logits = torch.full((8,), -100.0)
        tok = EV_TAKEN if index == 4 else BG_SILENT
        logits[TURN_TOKEN_ORDER.index(tok)] = 100.0
        return logits

    ctrl = FishAtdTurnController(score)
    # Caller chunk 0 still requires exactly 5360 samples (chunk_available_at_samples(0)).
    assert ctrl.samples_to_decision == chunk_available_at_samples(0)
    outs = await ctrl.step(np.zeros(chunk_available_at_samples(0), dtype=np.float32), assistant_playing=True)
    # 4 silent preroll chunks scored with playing=False, then caller chunk 0 with playing=True.
    assert scored_indices == [(0, False), (1, False), (2, False), (3, False), (4, True)]
    assert len(outs) == 1
    assert outs[0].chunk_index == 0
    assert outs[0].event == TurnControllerEvent.TAKEN
    assert ctrl.samples_to_decision == 5120


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first_close", [False, True])
async def test_atd_first_submit_timeout_closes_registered_request_and_restarts_prompt(fail_first_close):
    import asyncio

    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeSessionState

    state = FishRealtimeSessionState(atd_timeout_s=0.05)
    registered = set()
    prompts = []

    async def submit(ctx, prompt, *, already_submitted):
        registered.add(ctx.request_id)
        prompts.append(prompt["prompt"])
        if len(prompts) == 1:
            await asyncio.Future()
        state.resolve_atd_output(SimpleNamespace(outputs=[]), request_id=ctx.request_id)

    async def close(request_id, *, abort):
        nonlocal fail_first_close
        assert abort
        if fail_first_close:
            fail_first_close = False
            await asyncio.Future()
        registered.remove(request_id)

    state._active_session = SimpleNamespace(session_id="first-timeout")
    state._active_stage_port = SimpleNamespace(
        sampling_defaults=tuple,
        turn_controller_stage_id=lambda: 1,
        submit_turn_controller=submit,
        close_turn_controller=close,
    )
    mel = np.zeros((128, 300), dtype=np.float32)
    await state._score_atd_chunk_via_stage(mel, False, 0)
    assert not state._atd_inflight
    stale = registered.copy()
    await state._score_atd_chunk_via_stage(mel, False, 1)
    assert registered.isdisjoint(stale) and len(registered) == 1
    await state._score_atd_chunk_via_stage(mel, False, 2)
    assert prompts[1].startswith("<|background_user_silent|>")
    assert prompts[2].startswith("<|turn_slot|>")


def test_manual_commit_can_retry_all_checkpoint_units_in_wire_order():
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexAction,
        FishRealtimePcmBuffer,
    )

    buf = FishRealtimePcmBuffer()
    block = FishRealtimeDuplexAction("prefill_audio_block", 1, pcm=np.zeros(16240, dtype=np.float32))
    turn = FishRealtimeDuplexAction(
        "commit_user_turn",
        1,
        pcm=np.zeros(512, dtype=np.float32),
        checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "turn"},
    )
    buffered = buf.prepare_append(
        {"control_plane_actions": [block, turn]}, operation_id="0", chunk_period_ms=320, allow_emit=False
    )
    assert buffered is not None and buffered.payload is None
    buffered.commit()
    expected = (16240 + 512) * 4
    for attempt in range(2):
        assert buf.pending_byte_count == expected
        prefixes = []
        while prefix := buf.prepare_commit_prefix(operation_id="prefix", chunk_period_ms=320):
            prefixes.append(prefix)
        reservations = [*prefixes, buf.prepare_commit(operation_id="last", chunk_period_ms=320)]
        assert [item.payload["control_plane_actions"][0].kind for item in reservations] == [
            "prefill_audio_block",
            "save_turn_boundary",
            "commit_user_turn",
        ]
        assert sum(item.byte_count for item in reservations) == expected
        assert not buf.has_pending() and buf.has_reserved()
        if attempt == 0:
            prefixes[0].rollback()
        else:
            buf.clear()
            prefixes[0].rollback()
        assert not any(r.active for r in reservations)
    assert buf.pending_byte_count == 0 and not buf.has_pending()
    rejected = buf.prepare_append(
        {"control_plane_actions": [block, turn]}, operation_id="rejected", chunk_period_ms=320, allow_emit=False
    )
    assert rejected is not None
    rejected.rollback()
    assert not buf.has_pending() and buf.pending_byte_count == 0
    buffered = buf.prepare_append(
        {"control_plane_actions": [turn]}, operation_id="clear", chunk_period_ms=320, allow_emit=False
    )
    assert buffered is not None
    buf.clear()
    buffered.rollback()
    assert not buffered.active and not buf.has_pending()


@pytest.mark.asyncio
async def test_restarted_chain_drops_old_audio_and_terminal_before_output_processing(monkeypatch):
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState
    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.engine.stage_pool import StagePool

    rid = duplex_resource_request_id(DuplexFence(session_id="overlap", epoch=0), "stage0")
    state = DuplexOrchestratorRequestState(request_id=rid, final_stage_id=3)
    orch = DuplexOrchestrator.__new__(DuplexOrchestrator)
    orch.stage_pools = [StagePool(i, []) for i in range(4)]
    orch.request_states = {rid: state}
    orch.plugin = SimpleNamespace(isolate_draining_requests=True)
    orch._bind_downstream_workers(state, 2)
    old = state.downstream_worker_ids[2]
    assert state.downstream_worker_ids == {2: old, 3: old}
    await orch.abort_downstream_stages(rid, from_stage_id=2)
    orch._bind_downstream_workers(state, 2)
    new = state.downstream_worker_ids[3]
    assert new != old and new == state.downstream_worker_ids[2]

    async def dispatch(self, stage_id, replica_id, raw_outputs, terminal):
        return [(item.request_id, item.audio) for item in raw_outputs.outputs]

    monkeypatch.setattr(Orchestrator, "_process_llm_stage_outputs", dispatch)
    batch = SimpleNamespace(
        outputs=[
            SimpleNamespace(request_id=old, audio=b"old audio", finish_reason="stop"),
            SimpleNamespace(request_id=new, audio=b"new audio"),
        ]
    )
    assert await orch._process_llm_stage_outputs(3, 0, batch, set()) == [(rid, b"new audio")]


@pytest.mark.asyncio
async def test_expiry_releases_only_the_owning_sessions_sidecars(mocker):
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState

    orch = DuplexOrchestrator.__new__(DuplexOrchestrator)
    orch.request_states = {
        rid: DuplexOrchestratorRequestState(request_id=rid, session_id=sid, is_control_plane=sidecar)
        for rid, sid, sidecar in (("old", "a", True), ("thinker", "a", False), ("other", "b", True))
    }
    close = mocker.patch.object(orch, "close_turn_controller")
    await orch.release_session_window("a")
    close.assert_awaited_once_with("old", abort=True)


@pytest.mark.asyncio
async def test_downstream_abort_failure_keeps_retry_route_and_retires_other_stages(mocker):
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState
    from vllm_omni.engine.stage_pool import StagePool

    state = DuplexOrchestratorRequestState(request_id="r", final_stage_id=3, stage_submit_ts={0: 1, 2: 2, 3: 3})
    orch = DuplexOrchestrator.__new__(DuplexOrchestrator)
    orch.stage_pools = [StagePool(i, []) for i in range(4)]
    orch.request_states = {"r": state}
    orch._bind_downstream_workers(state, 2)
    worker_id = state.downstream_worker_ids[2]
    mocker.patch.object(orch.stage_pools[2], "abort_requests", side_effect=[RuntimeError("timeout"), []])
    abort_peer = mocker.patch.object(orch.stage_pools[3], "abort_requests", return_value=[])
    with pytest.raises(RuntimeError, match="timeout"):
        await orch.abort_downstream_stages("r", from_stage_id=2)
    abort_peer.assert_awaited_once_with(["r"])
    assert state.downstream_worker_ids == {2: worker_id}
    await orch.abort_downstream_stages("r", from_stage_id=2)
    assert state.stage_submit_ts == {0: 1}
    assert not state.downstream_worker_ids


@pytest.mark.asyncio
async def test_atd_timeout_drops_stale_output_without_polluting_next_chunk():
    """Timed-out ATD chunk cleans up and discards its late output instead of resolving the next chunk."""
    import asyncio
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.fish_realtime.decode_chain import DEFAULT_TURN_TOKEN_IDS
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeSessionState

    stale_tid = DEFAULT_TURN_TOKEN_IDS[2]
    fresh_tid = DEFAULT_TURN_TOKEN_IDS[5]
    submitted_reqs: list[str] = []

    class _SlowThenFastPort:
        def turn_controller_stage_id(self) -> int:
            return 1

        def sampling_defaults(self) -> tuple[object, ...]:
            return ()

        async def submit_turn_controller(self, ctx: object, prompt: object, *, already_submitted: bool = False) -> None:
            del prompt, already_submitted
            submitted_reqs.append(str(getattr(ctx, "request_id", "")))

        async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
            del request_id, abort

    state = FishRealtimeSessionState(atd_timeout_s=0.05)
    state._active_stage_port = _SlowThenFastPort()  # type: ignore[assignment]
    state._active_session = SimpleNamespace(session_id="sess-timeout")

    # Chunk 0 times out cleanly without hanging and rotates to a fresh ATD sidecar generation.
    timed_out_logits = await state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 0)
    assert torch.all(timed_out_logits == 0.0)
    req_id_0 = submitted_reqs[0]
    assert state._atd_reset_generation == 1

    # Chunk 1 starts on a new request_id; late chunk-0 output arrives first and MUST be discarded.
    task1 = asyncio.create_task(state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 1))
    await asyncio.sleep(0.01)
    req_id_1 = submitted_reqs[1]
    assert req_id_1 != req_id_0
    # Deliver stale chunk-0 result (high score on stale_tid).
    state.resolve_atd_output(
        SimpleNamespace(request_id=req_id_0, outputs=[SimpleNamespace(logprobs=[{stale_tid: -0.1}])]),
        request_id=req_id_0,
    )
    assert not task1.done()
    # Deliver fresh chunk-1 result (high score on fresh_tid).
    state.resolve_atd_output(
        SimpleNamespace(request_id=req_id_1, outputs=[SimpleNamespace(logprobs=[{fresh_tid: -0.2}])]),
        request_id=req_id_1,
    )
    fresh_logits = await task1
    assert int(torch.argmax(fresh_logits).item()) == 5


def test_data_plane_close_session_cleans_up_all_session_state():
    """close_session() purges all terminal ids, routers, and cursors for that session (no leak)."""
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_ephemeral_stage_request_id
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDataPlane,
        FishRealtimeSessionState,
    )

    dp = FishRealtimeDataPlane(lambda audio, sr, fmt, speed: "b64")
    r_a1 = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-A", epoch=1, turn_id=1), stage_id=0)
    r_a2 = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-A", epoch=1, turn_id=2), stage_id=0)
    r_b1 = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-B", epoch=1, turn_id=1), stage_id=0)

    dp.bind_session_state("sess-A", FishRealtimeSessionState())
    dp.bind_session_state("sess-B", FishRealtimeSessionState())
    for rid in (r_a1, r_a2, r_b1):
        dp.begin_request(rid)
    dp.close_stream(r_a1)
    dp.close_stream(r_b1)

    dp.close_session("sess-A", active_request_id=r_a2)
    assert r_a1 not in dp._terminal and r_a2 not in dp._terminal
    assert r_a1 not in dp._routers and r_a2 not in dp._routers
    assert r_a1 not in dp._seen_raw_len and r_a2 not in dp._seen_raw_len
    assert "sess-A" not in dp._session_states
    # Other session remains untouched.
    assert r_b1 in dp._terminal
    assert "sess-B" in dp._session_states


@pytest.mark.asyncio
async def test_eager_draft_hold_and_promote_emits_promoted_model_events():
    """EagerDraftGate holds draft text/audio during EAGER_END and promotes cleanly on TURN_END."""
    from types import SimpleNamespace

    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_ephemeral_stage_request_id
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexPlugin,
        FishRealtimeSessionState,
    )

    plugin = FishRealtimeDuplexPlugin(lambda audio, sr, fmt, speed: "PROMOTED_AUDIO_B64")
    state = FishRealtimeSessionState()
    state.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    rid = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-eager", epoch=1, turn_id=1), stage_id=0)
    fake_session = SimpleNamespace(session_id="sess-eager", active_request_id=rid, turn_id=1)

    class _NoopPort:
        def turn_controller_stage_id(self) -> int:
            return 1

    # 1. TAKEN -> USER_SPEAKING, 2. EAGER_END -> EAGER_DRAFTING (gate holding).
    await plugin.step_control_plane_audio(
        state,
        _NoopPort(),  # type: ignore[arg-type]
        {"audio": np.zeros(5120, dtype=np.float32)},
        assistant_playing=False,
        session=fake_session,
    )
    await plugin.step_control_plane_audio(
        state,
        _NoopPort(),  # type: ignore[arg-type]
        {"audio": np.zeros(5120, dtype=np.float32)},
        assistant_playing=False,
        session=fake_session,
    )
    assert state.coordinator.eager_gate.is_holding is True

    # While holding, Thinker text + TTS audio are buffered behind EagerDraftGate (zero live emission).
    thinker_out = SimpleNamespace(
        request_id=rid,
        stage_id=0,
        finished=False,
        outputs=[SimpleNamespace(text="<think>ok</think>Early reply!", token_ids=[10, 11])],
        multimodal_output=None,
    )
    tts_out = SimpleNamespace(
        request_id=rid,
        stage_id=3,
        finished=False,
        outputs=[],
        multimodal_output={"audio": np.ones(480, dtype=np.float32) * 0.1, "sr": 24000},
    )
    assert list(plugin.data_plane.project({"data_plane_outputs": [thinker_out]})) == []
    assert list(plugin.data_plane.project({"data_plane_outputs": [tts_out]})) == []

    # 3. TURN_END -> promote_eager_draft emits promoted_model_events immediately!
    cp_ev = await plugin.step_control_plane_audio(
        state,
        _NoopPort(),  # type: ignore[arg-type]
        {"audio": np.zeros(5120, dtype=np.float32)},
        assistant_playing=False,
        session=fake_session,
    )
    promoted = cp_ev.get("promoted_model_events")
    assert isinstance(promoted, list) and len(promoted) == 1
    assert promoted[0]["text"] == "Early reply!"
    assert promoted[0]["audio_data"] == "PROMOTED_AUDIO_B64"
    assert promoted[0]["data_plane_request_id"] == rid
    assert promoted[0]["sample_rate_hz"] == 24000


@pytest.mark.asyncio
async def test_duplex_session_runner_e2e_open_output_continue_and_close():
    """Real DuplexSessionRunner E2E: open, stream Thinker+TTS -> response.done, continue_output, close."""
    import asyncio
    import base64
    from types import SimpleNamespace

    from vllm.sampling_params import SamplingParams

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
    from vllm_omni.engine.duplex import commands
    from vllm_omni.engine.duplex.config import DuplexOverlapPolicy, DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import (
        DuplexOutputContext,
        DuplexRequestIdentity,
        DuplexStagePort,
        DuplexStageRequestContext,
        DuplexStageSubmission,
        DuplexStageSubmissionResult,
    )
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    from vllm_omni.engine.duplex.messages import (
        CloseDuplexSessionMessage,
        DuplexControlResultMessage,
        DuplexSessionCommandMessage,
        OpenDuplexSessionMessage,
    )
    from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    class _FakePort(DuplexStagePort):
        def __init__(self) -> None:
            self.submissions: list[DuplexStageSubmission] = []
            self.tc_submissions: list[DuplexStageRequestContext] = []
            self.aborts: list[list[str]] = []

        @property
        def stage_count(self) -> int:
            return 4

        def turn_controller_stage_id(self) -> int:
            return 1

        def sampling_defaults(self) -> tuple[object, ...]:
            return tuple(SamplingParams(max_tokens=8) for _ in range(4))

        def ensure_request(self, context: DuplexStageRequestContext) -> None:
            del context

        async def submit(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
            self.submissions.append(submission)
            return DuplexStageSubmissionResult(
                request_id=submission.context.request_id,
                stage_id=submission.context.stage_id,
                replica_id=0,
            )

        async def submit_turn_controller(
            self,
            context: DuplexStageRequestContext,
            prompt: object,
            *,
            already_submitted: bool = False,
        ) -> DuplexStageSubmissionResult:
            del prompt, already_submitted
            self.tc_submissions.append(context)
            return DuplexStageSubmissionResult(
                request_id=context.request_id,
                stage_id=context.stage_id,
                replica_id=0,
            )

        async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
            del request_id, abort

        async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
            del request_ids, abort

        async def abort_requests(self, request_ids: list[str]) -> None:
            self.aborts.append(list(request_ids))

    plugin = FishRealtimeDuplexPlugin(lambda audio, sr, fmt, speed: "PCM16_B64")
    port = _FakePort()
    output_q: asyncio.Queue[object] = asyncio.Queue()
    result_q: asyncio.Queue[object] = asyncio.Queue()
    limits = DuplexSessionRuntimeConfig()
    out_buf = DuplexOutputBuffer(
        max_bytes=limits.max_pending_output_bytes_per_session,
        max_events=limits.max_pending_output_events_per_session,
    )
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=output_q,
        result_sink=result_q,
        runtime_config=limits,
        model_config=None,
    )
    session_id = "fish-runner-e2e"
    cfg = DuplexSessionConfig(
        model="fishaudio/realtime1-mini-thinker",
        modalities=["text", "audio"],
        overlap_policy=DuplexOverlapPolicy.TURN_CONTROLLER.value,
        extra_body={"auto_response": True},
    )
    try:
        # 1. Opening a real DuplexSessionRunner with FishRealtimeDuplexPlugin succeeds cleanly.
        await manager.handle(
            OpenDuplexSessionMessage(
                control_id="open-1",
                session_id=session_id,
                session_config=cfg,
                output_buffer=out_buf,
            )
        )
        res = await asyncio.wait_for(result_q.get(), timeout=2.0)
        assert isinstance(res, DuplexControlResultMessage) and res.ok, res
        runner = manager.runners[session_id]

        # Script the session's turn controller to emit BACKCHANNEL during active playback.
        runner.model_state.coordinator.turn_controller = _ScriptedTurnController(
            [[TurnControllerOutput(TurnControllerEvent.BACKCHANNEL, chunk_index=0)]]
        )

        # 2. Deliver Thinker (stage 0) output -> response.created + text delta (strips <think>).
        req_id = f"duplex-s.{base64.urlsafe_b64encode(session_id.encode()).decode().rstrip('=')}.e.0.r.stage0-turn0"
        runner.session.bind_request(req_id)
        identity = DuplexRequestIdentity(session_id=session_id, fence=runner.session.fence)
        runner.on_stage_output(
            0,
            SimpleNamespace(
                request_id=req_id,
                stage_id=0,
                finished=False,
                outputs=[SimpleNamespace(text="<think>quiet</think>Hello!", token_ids=[1, 2])],
                multimodal_output=None,
            ),
            None,
            request_id=req_id,
            context=DuplexOutputContext(identity=identity, final_stage_id=3, segment_finished=False),
        )
        await asyncio.sleep(0.05)

        epoch_before_bc = runner.session.epoch
        active_resp_before_bc = runner.session.active_response_id
        assert active_resp_before_bc is not None

        # 3. Backchannel during active response MUST continue output (NO barge-in, NO epoch bump!).
        pcm_bytes = np.ones(1600, dtype=np.float32).tobytes()
        manager.dispatch(
            DuplexSessionCommandMessage(
                session_id=session_id,
                command=commands.AppendAudio(
                    event_id="evt-bc",
                    audio=pcm_bytes,
                    sample_rate_hz=16000,
                    format="pcm_f32le",
                ),
            )
        )
        await asyncio.sleep(0.05)
        assert runner.session.epoch == epoch_before_bc
        assert runner.session.active_response_id == active_resp_before_bc
        assert port.aborts == []

        # 4. Deliver final TTS audio stage (stage 3, finished=True) -> audio delta + response.done!
        runner.on_stage_output(
            3,
            SimpleNamespace(
                request_id=req_id,
                stage_id=3,
                finished=True,
                outputs=[],
                multimodal_output={"audio": np.ones(480, dtype=np.float32) * 0.1, "sr": 24000},
            ),
            None,
            request_id=req_id,
            context=DuplexOutputContext(identity=identity, final_stage_id=3, segment_finished=True),
        )
        await asyncio.sleep(0.08)

        emitted: list[str] = []
        while out_buf.pending_events:
            ev = await out_buf.get()
            if ev is not None:
                emitted.append(str(getattr(ev, "type", "")))
        assert "response.created" in emitted
        assert "response.done" in emitted

        # 5. Close session -> zero DataPlane leak.
        await manager.handle(CloseDuplexSessionMessage(control_id="close-1", session_id=session_id))
        await asyncio.sleep(0.05)
        assert session_id not in plugin._fish_data_plane._session_states
        assert not any(session_id in r for r in plugin._fish_data_plane._routers)
        assert not any(session_id in r for r in plugin._fish_data_plane._partial_routers)
    finally:
        await manager.shutdown()


def test_dac_44k_model_outputs_tensor_sr_and_partial_router_isolation():
    """FishSpeechDACDecoder ``model_outputs`` + tensor ``sr=44100`` work live and via EagerDraftGate."""
    from types import SimpleNamespace

    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_ephemeral_stage_request_id
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexPlugin,
        FishRealtimeSessionState,
    )

    encoded_calls: list[int] = []

    def _rec_encode(audio: object, sr: int, fmt: str, speed: float | None) -> str:
        del audio, fmt, speed
        encoded_calls.append(int(sr))
        return "B64_44K"

    plugin = FishRealtimeDuplexPlugin(_rec_encode)
    plugin.configure_pipeline(FISH_REALTIME_DUPLEX_PIPELINE)
    state = FishRealtimeSessionState(tts_mode="sentence")
    plugin._fish_data_plane.bind_session_state("sess-44k", state)

    rid = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-44k", epoch=1, turn_id=1), stage_id=0)
    # 1. Partial stage forward router is isolated from DataPlane _routers.
    partial = plugin.plan_partial_stage_output(
        orchestrator=None,
        stage_id=0,
        replica_id=0,
        output=SimpleNamespace(outputs=[SimpleNamespace(text="plan</think>Hello world.")], finished=True),
        req_state=SimpleNamespace(request_id=rid),
    )
    assert partial is not None and partial.target_stage_id == 2
    assert rid in plugin._fish_data_plane._partial_routers
    assert rid not in plugin._fish_data_plane._routers

    # 2. Live 44.1 kHz DAC output with ``model_outputs`` list + tensor ``sr``.
    dac_out = SimpleNamespace(
        request_id=rid,
        stage_id=3,
        finished=False,
        outputs=[],
        multimodal_output={
            "model_outputs": [torch.ones(4410, dtype=torch.float32) * 0.1],
            "sr": [torch.tensor(44100, dtype=torch.int32)],
        },
    )
    events = list(plugin._fish_data_plane.project({"data_plane_outputs": [dac_out]}))
    assert len(events) == 1
    assert events[0]["sample_rate_hz"] == 44100
    assert events[0]["audio_duration_ms"] == pytest.approx(100.0, abs=0.5)
    assert encoded_calls[-1] == 44100

    # 2b. Second cumulative DAC delivery ([4410, 4410] = 8820 total samples) must
    # slice ONLY the new 4410-sample delta (100 ms), never re-emitting sample 0..4410.
    dac_out_2 = SimpleNamespace(
        request_id=rid,
        stage_id=3,
        finished=True,
        outputs=[],
        multimodal_output={
            "model_outputs": [
                torch.ones(4410, dtype=torch.float32) * 0.1,
                torch.ones(4410, dtype=torch.float32) * 0.2,
            ],
            "sr": [torch.tensor(44100, dtype=torch.int32)],
        },
    )
    events_2 = list(plugin._fish_data_plane.project({"data_plane_outputs": [dac_out_2]}))
    assert len(events_2) == 1
    assert events_2[0]["audio_duration_ms"] == pytest.approx(100.0, abs=0.5)

    # 3. EagerDraftGate holding + promotion preserves 44.1 kHz sample rate.
    state.coordinator.eager_gate.start_draft(draft_id="d-44k", epoch=1)
    held_events = list(plugin._fish_data_plane.project({"data_plane_outputs": [dac_out]}))
    assert held_events == []
    release = state.coordinator.eager_gate.promote()
    assert release.sample_rate_hz == 44100
    promoted_ev = plugin._fish_data_plane.build_promoted_release_event(release, request_id=rid, model_turn_id=1)
    assert promoted_ev is not None
    assert promoted_ev["sample_rate_hz"] == 44100
    assert promoted_ev["audio_duration_ms"] == pytest.approx(100.0, abs=0.5)
    assert encoded_calls[-1] == 44100


@pytest.mark.asyncio
async def test_third_round_review_regressions_all_ten():
    """Real non-mocked regressions for all 10 third-round Toxic Review findings."""
    import asyncio
    from types import SimpleNamespace

    import pybase64 as base64

    from vllm_omni.engine.duplex.config import DuplexPlaybackView
    from vllm_omni.engine.duplex.contracts import (
        DuplexFence,
        DuplexStageRequestContext,
        DuplexStageSubmission,
        duplex_ephemeral_stage_request_id,
    )
    from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
    from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin
    from vllm_omni.entrypoints.openai.protocol.audio import CreateAudio
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexAction,
        FishRealtimeDuplexPlugin,
        FishRealtimePcmBuffer,
        FishRealtimeSessionState,
    )
    from vllm_omni.model_executor.stage_input_processors.fish_realtime import thinker2s2pro

    # --- Bug #2: Real AudioMixin encoder + DuplexDataPlaneContext -> bit-exact 44.1 kHz PCM silence ---
    mixin = AudioMixin()

    def _real_encode_audio(audio: object, sr: int, fmt: str, speed: float | None) -> str:
        resp = mixin.create_audio(
            CreateAudio(
                audio_tensor=np.asarray(audio, dtype=np.float32),
                sample_rate=int(sr),
                response_format=str(fmt),
                speed=float(speed) if speed is not None else 1.0,
                base64_encode=True,
            )
        )
        assert resp.audio_metadata is not None and resp.audio_metadata.format == "pcm"
        return str(resp.audio_data)

    plugin = FishRealtimeDuplexPlugin(_real_encode_audio)
    plugin.configure_pipeline(FISH_REALTIME_DUPLEX_PIPELINE)
    assert not hasattr(plugin, "_session_states")  # Bug #9: single source of truth in DataPlane

    rid_sil = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-sil", epoch=1, turn_id=1), stage_id=0)
    dp_ctx = DuplexDataPlaneContext(response_format="pcm", speed=1.0, modalities=("audio",))
    silence_out = SimpleNamespace(
        request_id=rid_sil,
        stage_id=3,
        finished=False,
        outputs=[],
        multimodal_output={
            "model_outputs": [torch.zeros(4410, dtype=torch.float32)],
            "sr": [torch.tensor(44100, dtype=torch.int32)],
        },
    )
    sil_events = list(plugin._fish_data_plane.project({"data_plane_outputs": [silence_out]}, context=dp_ctx))
    assert len(sil_events) == 1
    assert sil_events[0]["audio_format"] == "pcm"
    raw_pcm = base64.b64decode(str(sil_events[0]["audio_data"]))
    assert len(raw_pcm) == 8820  # exact 4410 * 2 bytes, ZERO 44-byte RIFF header!
    assert not raw_pcm.startswith(b"RIFF")
    decoded = np.frombuffer(raw_pcm, dtype=np.int16)
    assert decoded.size == 4410 and int(np.count_nonzero(decoded)) == 0

    # --- Bug #4: Eager Draft early completion before TURN_END must NOT discard reply ---
    tc_early = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=320)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    state_early = FishRealtimeSessionState(tts_mode="sentence")
    state_early.coordinator = FishRealtimeDuplexSession(tc_early, tts_mode="sentence")
    plugin._fish_data_plane.bind_session_state("sess-early", state_early)
    await state_early.coordinator.on_client_audio(np.full(5120, 0.1, dtype=np.float32))
    await state_early.coordinator.on_client_audio(np.full(5120, 0.2, dtype=np.float32))
    assert state_early.coordinator.turn_state == DuplexTurnState.EAGER_DRAFTING
    assert state_early.coordinator.eager_gate.is_holding is True

    rid_early = duplex_ephemeral_stage_request_id(DuplexFence(session_id="sess-early", epoch=1, turn_id=1), stage_id=0)
    t_out = SimpleNamespace(
        request_id=rid_early,
        stage_id=0,
        finished=True,
        outputs=[SimpleNamespace(text="plan</think>北京。", token_ids=[1, 2])],
    )
    a_out = SimpleNamespace(
        request_id=rid_early,
        stage_id=3,
        finished=True,
        outputs=[],
        multimodal_output={"model_outputs": [torch.zeros(4410, dtype=torch.float32)], "sr": [torch.tensor(44100)]},
    )
    early_ev = list(plugin._fish_data_plane.project({"data_plane_outputs": [t_out, a_out]}, context=dp_ctx))
    assert early_ev == []  # still held behind gate!
    assert state_early.coordinator.turn_state == DuplexTurnState.EAGER_DRAFTING
    assert state_early.coordinator.eager_gate.is_holding is True
    assert state_early._pending_post_turn_actions == []

    _, turn_end_acts = await state_early.coordinator.on_client_audio(np.zeros(5120, dtype=np.float32))
    kinds = [a.kind for a in turn_end_acts]
    assert kinds == ["promote_eager_draft", "strip_think_history"]
    rel = turn_end_acts[0].promoted_release
    assert rel is not None and rel.is_complete is True
    prom_ev = plugin._fish_data_plane.build_promoted_release_event(
        rel, request_id=rid_early, model_turn_id=1, response_format="pcm"
    )
    assert prom_ev is not None
    assert prom_ev["text"] == "北京。"
    assert prom_ev["end_of_turn"] is True and prom_ev["audio_complete"] is True
    assert not base64.b64decode(str(prom_ev["audio_data"])).startswith(b"RIFF")

    # --- Bug #5: RESUMED must NOT drop the 320 ms chunk (4-chunk amplitude check) ---
    tc_res = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=320)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.RESUMED, chunk_index=2)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=3)],
        ]
    )
    sess_res = FishRealtimeDuplexSession(tc_res, tts_mode="sentence")
    committed_pcms: list[tuple[str, np.ndarray]] = []
    for amp in (0.1, 0.2, 0.3, 0.4):
        _, acts = await sess_res.on_client_audio(np.full(5120, amp, dtype=np.float32))
        for a in acts:
            if a.kind in ("prefill_audio_block", "commit_user_turn") and a.pcm is not None and a.pcm.size > 0:
                committed_pcms.append((a.kind, a.pcm))
    assert [k for k, _ in committed_pcms] == ["prefill_audio_block", "commit_user_turn"]
    blk_pcm, tail_pcm = committed_pcms[0][1], committed_pcms[1][1]
    # Intermediate 1.0 s block includes 240-sample real STFT overhang from the tail block.
    assert blk_pcm.size == 16240
    assert np.array_equal(blk_pcm[-240:], tail_pcm[:240])
    all_pcm = np.concatenate([blk_pcm[:-240], tail_pcm])
    unique_amps = sorted({round(float(x), 1) for x in all_pcm})
    assert unique_amps == [0.1, 0.2, 0.3, 0.4]
    assert all_pcm.size == 4 * 5120

    # --- Bug #6: Real DuplexPlaybackView played_ms/committed_ms barge-in truncation ---
    tc_b = _ScriptedTurnController(
        [[TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=320)]]
    )
    state_b = FishRealtimeSessionState(tts_mode="sentence")
    state_b.coordinator = FishRealtimeDuplexSession(tc_b, tts_mode="sentence")
    state_b.coordinator.turn_state = DuplexTurnState.ASSISTANT_PLAYING
    state_b.coordinator.assistant_playing = True
    state_b.coordinator.on_thinker_delta("secret</think>一二三四五六七八九十。")
    fake_sess = SimpleNamespace(
        session_id="sess-pb",
        active_response_id="resp-1",
        active_request_id="req-pb",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
        playback_for_response=lambda _rid: DuplexPlaybackView(
            generated_ms=2000, sent_ms=2000, played_ms=0, committed_ms=0
        ),
    )
    cp_res = await plugin.step_control_plane_audio(
        state_b,
        SimpleNamespace(turn_controller_stage_id=lambda: None),  # type: ignore[arg-type]
        {"audio": np.ones(5120, dtype=np.float32) * 0.1, "format": "pcm_f32le"},
        assistant_playing=True,
        session=fake_sess,
    )
    b_acts = cp_res["fish_realtime_actions"]
    assert isinstance(b_acts, list) and b_acts[0].kind == "barge_in"
    assert b_acts[0].history_text == "<|im_start|>assistant\n<|im_end|>\n"  # 0 ms heard -> empty text!

    # Partial playback (50% heard) truncates proportionally.
    state_b.coordinator.output_router.reset(starts_in_think=False)
    state_b.coordinator.on_thinker_delta("一二三四五六七八九十")
    half = state_b.coordinator.truncate_spoken_for_playback(
        played_ms=1000, committed_ms=1000, generated_ms=2000, sent_ms=2000
    )
    assert half == "一二三四五"

    # --- Bug #7: Per-audio-item audio_advance_cache preserved when batching prefill + eager draft ---
    plan_multi = plugin.plan_append(
        request_id="req-m",
        fence=DuplexFence(session_id="sess-m", epoch=1, turn_id=1),
        session_config={},
        runtime_config={},
        seq=0,
        turn_seq=0,
        payload={
            "fish_realtime_actions": [
                FishRealtimeDuplexAction(
                    kind="prefill_audio_block",
                    epoch=1,
                    pcm=np.ones(16000, dtype=np.float32),
                    advance_encoder_cache=True,
                ),
                FishRealtimeDuplexAction(
                    kind="start_eager_draft",
                    epoch=1,
                    pcm=np.ones(4480, dtype=np.float32),
                    advance_encoder_cache=False,
                ),
            ]
        },
        final=False,
        sampling_params=None,
    )
    assert plan_multi.prompt["mm_processor_kwargs"]["audio_advance_cache"] == [True, False]

    # --- Bug #8: FishRealtimePcmBuffer.prepare_commit reports accurate byte_count ---
    pcm_buf = FishRealtimePcmBuffer()
    pcm_buf.prepare_append(
        {"audio": b"\x00" * 10240, "format": "pcm16"},
        operation_id="op-c1",
        chunk_period_ms=320,
        allow_emit=False,
    )
    assert pcm_buf.pending_byte_count == 10240
    res_commit = pcm_buf.prepare_commit(operation_id="op-commit", chunk_period_ms=320)
    assert res_commit.byte_count == 10240
    assert pcm_buf.pending_byte_count == 0

    # --- Bug #3: S2-Pro close_only + queue_close_after termination protocol ---
    req_st = SimpleNamespace(request_id="req-s2-close")
    p1 = plugin.plan_partial_stage_output(
        None,
        0,
        0,
        SimpleNamespace(outputs=[SimpleNamespace(text="plan</think>中国的首都是北京。")], finished=False),
        req_st,
    )
    assert p1 is not None and p1.close_only is False and p1.is_final_update is False
    p2 = plugin.plan_partial_stage_output(
        None,
        0,
        0,
        SimpleNamespace(outputs=[SimpleNamespace(text="plan</think>中国的首都是北京。")], finished=True),
        req_st,
    )
    assert p2 is not None and p2.close_only is True and p2.is_final_update is True
    assert getattr(p2.output, "finished", False) is True

    class _FakeS2Tok:
        unk_token_id = 0
        _sp = {"<|im_start|>": 10, "<|im_end|>": 11, "<|voice|>": 12}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._sp.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [20] * len(text)

    close_prompts = thinker2s2pro([p2.output], prompt={"additional_information": {"_tts_tokenizer": _FakeS2Tok()}})
    assert len(close_prompts) == 1
    assert close_prompts[0]["additional_information"]["fish_tts_close_only"] == [True]
    assert close_prompts[0]["additional_information"]["max_new_tokens"] == [1]

    # --- Bug #10: ATD timeout rotates generation so lost frame never cascades to next frame ---
    closed_atd: list[str] = []
    submitted_atd: list[str] = []

    class _TimeoutPort:
        def turn_controller_stage_id(self) -> int:
            return 1

        def sampling_defaults(self) -> tuple[object, ...]:
            return (None, None)

        async def submit_turn_controller(
            self, ctx: DuplexStageRequestContext, prompt: Any, *, already_submitted: bool
        ) -> Any:
            del prompt, already_submitted
            submitted_atd.append(ctx.request_id)
            return SimpleNamespace(request_id=ctx.request_id, stage_id=1, replica_id=0)

        async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
            del abort
            closed_atd.append(request_id)

    st_to = FishRealtimeSessionState(atd_timeout_s=0.05)
    st_to._active_stage_port = _TimeoutPort()  # type: ignore[assignment]
    st_to._active_session = SimpleNamespace(session_id="sess-to")
    # Frame 1 times out and its output is permanently lost.
    out_to = await st_to._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 0)
    assert out_to.shape == (8,)
    assert len(closed_atd) == 1 and closed_atd[0] == submitted_atd[0]
    # Frame 2 gets a brand-new generation req_id and resolves immediately.
    task2 = asyncio.create_task(st_to._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 1))
    await asyncio.sleep(0.01)
    assert len(submitted_atd) == 2 and submitted_atd[1] != submitted_atd[0]
    from vllm_omni.model_executor.models.fish_realtime.decode_chain import DEFAULT_TURN_TOKEN_IDS

    st_to.resolve_atd_output(
        SimpleNamespace(
            request_id=submitted_atd[1],
            outputs=[SimpleNamespace(logprobs=[{DEFAULT_TURN_TOKEN_IDS[0]: -0.2}])],
        ),
        request_id=submitted_atd[1],
    )
    out_ok = await task2
    assert float(out_ok[0]) == pytest.approx(-0.2, abs=1e-4)

    # --- Bug #1: DuplexOrchestrator.submit(resumable=True) preprocesses multimodal Thinker prompt ---
    built_calls: list[tuple[int, bool]] = []

    class _FakePool:
        stage_vllm_config = SimpleNamespace(model_config=SimpleNamespace())

        def bind_request_to_replica(self, *_a: Any, **_kw: Any) -> None:
            pass

        async def submit_initial(self, *_a: Any, **_kw: Any) -> int:
            return 0

    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestratorRequestState

    fake_orch = DuplexOrchestrator.__new__(DuplexOrchestrator)
    req_state_mm = DuplexOrchestratorRequestState(
        request_id="req-mm-resumable",
        prompt={},
        sampling_params_list=[None, None, None, None],
        final_stage_id=3,
        entry_stage_id=0,
        request_timestamp=0.0,
        session_owned=True,
        session_id="sess-mm",
        fence=DuplexFence(session_id="sess-mm", epoch=1, turn_id=1),
        config_generation=0,
    )
    fake_orch.request_states = {"req-mm-resumable": req_state_mm}
    fake_orch.stage_pools = [_FakePool()]  # type: ignore[assignment]
    fake_orch.session_manager = SimpleNamespace(register_request=lambda *_a: None)  # type: ignore[assignment]
    fake_orch.async_chunk = False
    fake_orch._window_replicas = {}
    fake_orch._session_route = lambda *_a: None  # type: ignore[assignment]
    fake_orch._register_running_request = lambda *_a: None  # type: ignore[assignment]
    fake_orch._prewarm_downstream_stages = lambda *_a: asyncio.sleep(0)  # type: ignore[assignment]

    async def _fake_build(req_id: str, stage_id: int, prompt: dict[str, Any], params: Any, **kw: Any) -> Any:
        del prompt, params
        built_calls.append((stage_id, bool(kw.get("resumable"))))
        return SimpleNamespace(request_id=req_id, prompt_token_ids=[1, 2, 3], mm_features=["mm0"])

    fake_orch._build_next_stage_request = _fake_build  # type: ignore[assignment]
    ctx_sub = DuplexStageRequestContext(
        request_id="req-mm-resumable",
        session_id="sess-mm",
        fence=DuplexFence(session_id="sess-mm", epoch=1, turn_id=1),
        stage_id=0,
        final_stage_id=3,
        config_generation=0,
        sampling_params=(None, None, None, None),
    )
    sub = DuplexStageSubmission(
        context=ctx_sub,
        prompt={
            "prompt": "<|audio_start|><|audio_pad|><|audio_end|>",
            "multi_modal_data": {"audio": [(np.zeros(16000, dtype=np.float32), 16000)]},
            "additional_information": {"tts_model": "/models/s2-pro"},
        },
        already_submitted=False,
        resumable=True,
    )
    await fake_orch.submit(sub)
    assert built_calls == [(0, True)]
    assert fake_orch.request_states["req-mm-resumable"].prompt == {
        "additional_information": {"tts_model": "/models/s2-pro"}
    }
    assert fake_orch.request_states["req-mm-resumable"].mm_features == ["mm0"]

    # Bug #9 cleanup verification
    plugin._fish_data_plane.close_session("sess-pb")
    assert state_b._active_session is None and state_b._active_stage_port is None


@pytest.mark.asyncio
async def test_round4_regressions_multiturn_cursor_late_draft_barge_in_dedup_and_playback_ack():
    """Regression suite covering Round-4 Toxic Review + Full-Duplex Framework alignment fixes."""
    from vllm.v1.request import RequestStatus

    from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointCoordinator
    from vllm_omni.engine.duplex.config import DuplexTurnState
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
    from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexPlugin,
        FishRealtimeDuplexSession,
        FishRealtimeSessionState,
    )
    from vllm_omni.outputs import OmniRequestOutput
    from vllm_omni.outputs.duplex import attach_duplex_output_decision

    # 1. Cumulative multi-turn cursor survives begin_request() + prefill-only + Turn 2 without Turn 1/<think> leak.
    plugin = FishRealtimeDuplexPlugin(lambda *_a: "B64")
    plugin.thinker_stage_id = 0
    plugin.tts_stage_id = 2
    plugin.audio_stage_id = 3
    plugin._fish_data_plane.thinker_stage_id = 0
    plugin._fish_data_plane.audio_stage_id = 3

    rid = duplex_resource_request_id(DuplexFence(session_id="sess-r4", epoch=1, turn_id=1), "thinker")
    state = FishRealtimeSessionState(tts_mode="sentence")
    plugin._fish_data_plane.bind_session_state("sess-r4", state)
    req_state = SimpleNamespace(
        request_id=rid,
        streaming=SimpleNamespace(segment=lambda _sid: SimpleNamespace(finished=True)),
        skip_legacy_stage_forward=False,
    )
    dp_ctx = DuplexDataPlaneContext(response_format="pcm", speed=None, modalities=("text", "audio"))

    # Prefill-only segment #1: decide_output pops FIFO queue even when ModelChannel forces output.finished=False!
    plugin._fish_data_plane._enqueue_segment_kind(rid, "prefill")
    plugin._fish_data_plane.begin_request(rid)
    raw_pre = SimpleNamespace(request_id=rid, stage_id=0, finished=False, outputs=[SimpleNamespace(text="你")])
    assert plugin.plan_partial_stage_output(None, 0, 0, raw_pre, req_state) is None
    dec_pre = plugin.decide_output(
        stage_id=0,
        final_stage_id=3,
        segment_finished=True,
        segment_token_ids=(),
        segment_output_metadata={},
        output=raw_pre,
    )
    assert dec_pre is not None and dec_pre.metadata.get("prefill_only") is True
    assert plugin._fish_data_plane._peek_segment_kind(rid) is None
    eo_pre = attach_duplex_output_decision(
        OmniRequestOutput.from_stage_output(raw_pre, request_id=rid, stage_id=0, final_output_type="text"),
        dec_pre,
    )
    eo_pre.finished = False  # Simulates ModelChannel._build_stage_output() on intermediate stage 0
    assert list(plugin._fish_data_plane.project({"data_plane_outputs": [eo_pre]}, context=dp_ctx)) == []

    # Turn 1 generation (cumulative raw_text includes prefill dummy token "你").
    state.coordinator.turn_state = DuplexTurnState.ASSISTANT_GENERATING
    state.coordinator.output_router.reset(starts_in_think=True)
    plugin._fish_data_plane.begin_request(rid)  # Must NOT reset _seen_raw_len back to 0!
    raw_t1 = SimpleNamespace(
        request_id=rid,
        stage_id=0,
        finished=False,
        outputs=[SimpleNamespace(text="你思考中</think>北京。")],
    )
    plan_t1 = plugin.plan_partial_stage_output(None, 0, 0, raw_t1, req_state)
    assert plan_t1 is not None and plan_t1.output.outputs[0].text == "北京。"
    ev_t1 = list(plugin._fish_data_plane.project({"data_plane_outputs": [raw_t1]}, context=dp_ctx))
    assert "".join(str(e.get("text", "")) for e in ev_t1) == "北京。"

    # Turn 2 generation on SAME resumable request_id after another begin_request() call.
    state.coordinator.output_router.reset(starts_in_think=True)
    plugin._fish_data_plane.begin_request(rid)
    raw_t2 = SimpleNamespace(
        request_id=rid,
        stage_id=0,
        finished=False,
        outputs=[SimpleNamespace(text="你思考中</think>北京。第二轮思考</think>故宫。")],
    )
    plan_t2 = plugin.plan_partial_stage_output(None, 0, 0, raw_t2, req_state)
    assert plan_t2 is not None and plan_t2.output.outputs[0].text == "故宫。"
    ev_t2 = list(plugin._fish_data_plane.project({"data_plane_outputs": [raw_t2]}, context=dp_ctx))
    assert "".join(str(e.get("text", "")) for e in ev_t2) == "故宫。"
    assert "</think>" not in "".join(str(e.get("text", "")) for e in ev_t2)

    # 2. Dual-tag HybridCheckpointCoordinator keeps C_floor AND C_turn simultaneously during eager draft.
    coord = HybridCheckpointCoordinator(max_slots=4)
    fake_req = SimpleNamespace(
        request_id="req-dual",
        prompt_token_ids=[1, 2, 3, 4],
        _all_token_ids=[1, 2, 3, 4],
        _output_token_ids=[],
        num_prompt_tokens=4,
        num_tokens=4,
        num_computed_tokens=4,
        num_cached_tokens=0,
        num_output_placeholders=0,
        spec_token_ids=[],
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        hybrid_checkpoint=None,
    )
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[]))
    coord.arm_save("req-dual", tag="floor")
    op_floor = coord.emit_save_op_if_segment_prefill_complete(fake_req, post_step_computed_tokens=4)
    assert op_floor is not None and op_floor.tag == "floor"
    fake_req.prompt_token_ids = [1, 2, 3, 4, 5, 6]
    fake_req.num_prompt_tokens = 6
    coord.arm_save("req-dual", tag="turn")
    op_turn = coord.emit_save_op_if_segment_prefill_complete(fake_req, post_step_computed_tokens=6)
    assert op_turn is not None and op_turn.tag == "turn" and op_turn.slot_id != op_floor.slot_id
    # Both tags coexist; restoring floor invalidates turn and frees its slot cleanly.
    assert coord.get_record("req-dual", tag="floor") is not None
    assert coord.get_record("req-dual", tag="turn") is not None
    op_rest = coord.prepare_restore(fake_req, kv_mgr, tag="floor")
    assert op_rest.tag == "floor" and coord.get_record("req-dual", tag="turn") is None

    # 3. Late DAC final arriving AFTER RESUMED must emit zero audio and keep turn_state=USER_SPEAKING.
    state.coordinator.turn_state = DuplexTurnState.USER_SPEAKING
    late_dac = SimpleNamespace(
        request_id=rid,
        stage_id=3,
        finished=True,
        outputs=[SimpleNamespace(text="")],
        multimodal_output={"audio": np.ones(4410, dtype=np.float32) * 0.1, "sr": 44100},
    )
    assert list(plugin._fish_data_plane.project({"data_plane_outputs": [late_dac]}, context=dp_ctx)) == []
    assert state.coordinator.turn_state == DuplexTurnState.USER_SPEAKING

    # 4. A barge-in must preserve the 640 ms onset exactly once on the next block's STFT clock.
    script_bi = [
        [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=640)],
        [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=1)],
        [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=2)],
        [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=3)],
        [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=4)],
    ]
    sess_bi = FishRealtimeDuplexSession(_ScriptedTurnController(script_bi))
    sess_bi.turn_state = DuplexTurnState.ASSISTANT_PLAYING
    sess_bi.assistant_playing = True
    # Fill lookback with distinct values 5.0, 6.0 before barge-in, then feed 7.0, 8.0, 9.0, 10.0.
    sess_bi.lookback.append(np.full(5120, 5.0, dtype=np.float32))
    _, acts_bi = await sess_bi.on_client_audio(np.full(5120, 6.0, dtype=np.float32), played_text_on_barge_in="前")
    assert len(acts_bi) == 1 and acts_bi[0].kind == "barge_in"
    assert acts_bi[0].pcm is None
    prefill_blocks: list[np.ndarray] = []
    for val in (7.0, 8.0, 9.0, 10.0):
        _, acts_next = await sess_bi.on_client_audio(np.full(5120, val, dtype=np.float32))
        for a in acts_next:
            if a.kind == "prefill_audio_block" and a.pcm is not None:
                prefill_blocks.append(a.pcm)
    assert len(prefill_blocks) == 1
    expected = np.repeat(np.arange(5, 11, dtype=np.float32), 5120)
    np.testing.assert_array_equal(prefill_blocks[0], expected[:16240])
    np.testing.assert_array_equal(sess_bi._user_pcm_buf, expected[16000:])

    # 5. Honest Playback ACK truncation: Thinker running ahead of TTS must NOT claim all 11 chars at 100ms.
    sess_pb = FishRealtimeDuplexSession(_ScriptedTurnController([]))
    sess_pb.on_thinker_delta("</think>一二三四五六七八九十。")
    # Two 100ms chunks arrive while audio is still streaming (not complete yet).
    sess_pb.on_tts_audio_chunk(b"\x00\x00" * 4410, sample_rate_hz=44100)
    sess_pb.on_tts_audio_chunk(b"\x00\x00" * 4410, sample_rate_hz=44100)
    trunc_streaming = sess_pb.truncate_spoken_for_playback(played_ms=100, generated_ms=200)
    assert len(trunc_streaming) < 5
    # Once audio is marked complete at 200ms total, 100ms played -> ~half of 11 chars (5 or 6), never 11.
    sess_pb.mark_audio_turn_complete()
    trunc_done = sess_pb.truncate_spoken_for_playback(played_ms=100, generated_ms=200)
    assert 4 <= len(trunc_done) <= 7

    # 6. Resident interruption_payload() preserves Thinker KV+GDN request and emits interruption_completed.
    inter = plugin.interruption_payload()
    assert inter is not None and inter.get("resident_interruption") is True
    plan_inter = plugin.plan_append(
        request_id=rid,
        fence=DuplexFence(session_id="sess-r4", epoch=1, turn_id=2),
        session_config={},
        runtime_config={},
        seq=2,
        turn_seq=2,
        payload=inter,
        final=False,
        sampling_params=None,
    )
    assert plan_inter.prompt["additional_information"]["ordered_control_barrier"] is True
    assert CHECKPOINT_PAUSE_AND_PARK_KEY not in plan_inter.prompt["additional_information"]
    raw_inter = SimpleNamespace(request_id=rid, stage_id=0, finished=False, outputs=[SimpleNamespace(text="x")])
    dec_inter = plugin.decide_output(
        stage_id=0,
        final_stage_id=3,
        segment_finished=True,
        segment_token_ids=(),
        segment_output_metadata={},
        output=raw_inter,
    )
    assert dec_inter is not None and dec_inter.metadata.get("interruption_completed") is True
    eo_inter = attach_duplex_output_decision(
        OmniRequestOutput.from_stage_output(raw_inter, request_id=rid, stage_id=0, final_output_type="text"),
        dec_inter,
    )
    eo_inter.finished = False
    state.coordinator.turn_state = DuplexTurnState.USER_SPEAKING
    ev_inter = list(
        plugin._fish_data_plane.project(
            {"data_plane_outputs": [eo_inter]},
            context=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio"), model_turn_id=2),
        )
    )
    assert len(ev_inter) == 1 and ev_inter[0]["interruption_completed"] is True and ev_inter[0]["model_turn_id"] == 2

    # 7. BG_SPEAK while IDLE opens USER_SPEAKING so turns without EV_TAKEN are never dropped.
    tc_speak = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.SPEAK, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    sess_speak = FishRealtimeDuplexSession(tc_speak, tts_mode="sentence")
    _, acts_s0 = await sess_speak.on_client_audio(np.full(5120, 0.25, dtype=np.float32))
    assert sess_speak.turn_state == DuplexTurnState.USER_SPEAKING
    _, acts_s1 = await sess_speak.on_client_audio(np.full(5120, 0.25, dtype=np.float32))
    assert any(a.kind == "start_eager_draft" for a in acts_s1)
    assert sess_speak.turn_state == DuplexTurnState.EAGER_DRAFTING

    # 8. Post-completion barge-in reads last_response_id playback cursor & cancels deferred strip_think_history.
    from vllm_omni.engine.duplex.config import DuplexPlaybackView

    tc_post = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0, onset_lookback_ms=320)],
        ]
    )
    state_post = FishRealtimeSessionState(tts_mode="sentence")
    state_post.coordinator = FishRealtimeDuplexSession(tc_post, tts_mode="sentence")
    state_post.coordinator.on_thinker_delta("</think>一二三四五六七八九十")
    state_post.coordinator.on_tts_audio_chunk(b"\x00\x00" * 44100, sample_rate_hz=44100)  # 1000ms
    state_post.coordinator.mark_audio_turn_complete()
    state_post._pending_post_turn_actions.append(state_post.coordinator.on_assistant_turn_complete())
    fake_post_sess = SimpleNamespace(
        session_id="sess-post-bi",
        active_response_id=None,
        last_response_id="resp-done",
        active_request_id="req-post-bi",
        turn_id=2,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
        playback_for_response=lambda rid_arg: (
            DuplexPlaybackView(generated_ms=1000, sent_ms=1000, played_ms=500, committed_ms=500)
            if rid_arg == "resp-done"
            else None
        ),
    )
    cp_post = await plugin.step_control_plane_audio(
        state_post,
        SimpleNamespace(turn_controller_stage_id=lambda: None),  # type: ignore[arg-type]
        {"audio": np.ones(5120, dtype=np.float32) * 0.1, "format": "pcm_f32le"},
        assistant_playing=True,
        session=fake_post_sess,
    )
    post_acts = cp_post["control_plane_payload"]["control_plane_actions"]
    assert [a.kind for a in post_acts] == ["barge_in"]
    assert state_post._pending_post_turn_actions == []
    assert post_acts[0].history_text == "<|im_start|>assistant\n一二三四五<|im_end|>\n"

    # 9. Unclosed <think> NEVER leaks even on is_final=True (no heuristic promotion).
    r_unclosed = FishRealtimeOutputRouter(starts_in_think=True, tts_mode="sentence")
    d1 = r_unclosed.feed("<think>PRIVATE_DRAFT_123", is_final=False)
    assert d1.spoken_delta == "" and d1.tts_chunks == ()
    d2 = r_unclosed.feed(" still reasoning", is_final=True)
    assert d2.spoken_delta == "" and d2.tts_chunks == ()
    assert r_unclosed.spoken_full == ""

    # 10. DuplexOrchestrator.abort_downstream_stages clears finished Stage 2/3 pools & OutputProcessor
    #     so Turn 2+ DAC waveforms never accumulate and replay prior turns' audio.
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator

    aborted_pools: list[int] = []
    cleared_ops: list[int] = []

    class _FakeOutProc:
        def __init__(self, sid: int) -> None:
            self.sid = sid
            self.request_states: dict[str, object] = {"req-mt": object()}

        def abort_requests(self, rids: list[str], internal: bool = False) -> None:
            del internal
            for r in rids:
                if self.request_states.pop(r, None) is not None:
                    cleared_ops.append(self.sid)

    class _FakePool:
        def __init__(self, sid: int) -> None:
            self.sid = sid
            self.output_processor = _FakeOutProc(sid)

        async def abort_requests(self, rids: list[str]) -> None:
            if "req-mt" in rids:
                aborted_pools.append(self.sid)

    fake_orch = DuplexOrchestrator.__new__(DuplexOrchestrator)
    fake_orch._is_auxiliary_stage = lambda sid: sid == 1  # type: ignore[method-assign]
    fake_orch.stage_pools = [_FakePool(0), _FakePool(1), _FakePool(2), _FakePool(3)]
    fake_req_state = SimpleNamespace(
        request_id="req-mt",
        final_stage_id=3,
        stage_submit_ts={0: 1.0, 2: 1.1, 3: 1.2},
        finished_stage_ids={2, 3},
        streaming=SimpleNamespace(segments={0: object(), 2: object(), 3: object()}),
    )
    fake_orch.request_states = {"req-mt": fake_req_state}
    await fake_orch.abort_downstream_stages("req-mt", from_stage_id=2)
    assert aborted_pools == [2, 3]
    assert cleared_ops == [2, 3]
    assert fake_req_state.stage_submit_ts == {0: 1.0}
    assert fake_req_state.finished_stage_ids == set()


@pytest.mark.asyncio
async def test_round5_cancel_dual_ckpt_partial_reset_defer_and_atd_timeout(mocker):
    """Regression suite for all Round 5 findings (#1-#8)."""
    import asyncio

    from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness
    from vllm_omni.core.sched.hybrid_checkpoint import (
        CHECKPOINT_RESTORE_TAG_KEY,
        CHECKPOINT_SAVE_TAG_KEY,
        ORDERED_CONTROL_BARRIER_KEY,
    )
    from vllm_omni.engine.duplex.commands import CancelResponse
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import (
        FishRealtimeDuplexAction,
        FishRealtimeDuplexPlugin,
        FishRealtimePcmBuffer,
        FishRealtimeSessionState,
    )
    from vllm_omni.outputs import OmniRequestOutput

    plugin = FishRealtimeDuplexPlugin(lambda audio, sr, fmt, speed: "B64")

    # #1: Explicit response.cancel via DuplexSessionRunner._interrupt_resident_response()
    #     aborts downstream draining stages AND suppresses late Stage 3 DAC audio.
    harness = await open_harness(
        plugin=plugin, model="fishaudio/realtime1-mini-thinker", modalities=("text", "audio"), stage_count=4
    )
    try:
        abort_downstream = mocker.patch.object(
            harness.port, "abort_downstream_stages", new_callable=mocker.AsyncMock, create=True
        )
        rid_cancel = harness.stage0_request_id()
        plugin._fish_data_plane.bind_session_state(harness.session.session_id, harness.runner.model_state)
        prefill_task = await harness.runner._start_append(append_audio().payload(), final=False)
        assert await prefill_task
        assert not harness.runner.run.submitted_unit_ledger
        harness.session.begin_response()

        await harness.run(CancelResponse())

        assert harness.session.active_response_id is None
        abort_downstream.assert_awaited_once_with(rid_cancel, from_stage_id=2)
        prefill, control = harness.port.submissions
        assert prefill.prompt["additional_information"]["fish_prefill_only"] is True
        assert prefill.context.request_id == rid_cancel
        assert control.context.stage_id == 0
        assert control.context.request_id == rid_cancel
        assert control.prompt["additional_information"][ORDERED_CONTROL_BARRIER_KEY] is True
        assert control.prompt["model_intermediate_buffer"][ORDERED_CONTROL_BARRIER_KEY] is True
        assert not harness.runner.run.submitted_unit_ledger
        late_dac = OmniRequestOutput.from_stage_output(
            SimpleNamespace(
                request_id=rid_cancel,
                stage_id=3,
                finished=True,
                outputs=[],
                multimodal_output={"audio": np.ones(4410, dtype=np.float32) * 0.2, "sr": 44100},
            ),
            request_id=rid_cancel,
            stage_id=3,
            final_output_type="audio",
        )
        late_events = list(
            plugin._fish_data_plane.project(
                {"data_plane_outputs": [late_dac]},
                context=SimpleNamespace(
                    response_format="pcm", speed=None, modalities=("text", "audio"), model_turn_id=2
                ),
            )
        )
        assert late_events == []
    finally:
        await close_harness(harness)

    # #2 + #4: Same-chunk prefill_audio_block (SAVE floor) + start_eager_draft (SAVE turn)
    #          splits cleanly into 3 ordered units: SAVE floor -> SAVE turn (<|im_end|>\n) -> generate (<|im_start|>assistant\n<think>\n).
    buf = FishRealtimePcmBuffer()
    act_floor = FishRealtimeDuplexAction(
        kind="prefill_audio_block",
        epoch=0,
        pcm=np.ones(16000, dtype=np.float32) * 0.1,
        advance_encoder_cache=True,
        checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "floor", "hybrid_checkpoint_encoder_cursor": 13},
    )
    act_eager = FishRealtimeDuplexAction(
        kind="start_eager_draft",
        epoch=0,
        pcm=np.ones(4480, dtype=np.float32) * 0.2,
        advance_encoder_cache=False,
        checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "turn"},
    )
    r0 = buf.prepare_append(
        {"control_plane_actions": [act_floor, act_eager]},
        operation_id="op-0",
        chunk_period_ms=320,
        allow_emit=True,
    )
    assert r0 is not None and r0.payload is not None
    r1 = buf.prepare_backlog(operation_id="op-1", chunk_period_ms=320)
    r2 = buf.prepare_backlog(operation_id="op-2", chunk_period_ms=320)
    r3 = buf.prepare_backlog(operation_id="op-3", chunk_period_ms=320)
    assert r1 is not None and r1.payload is not None
    assert r2 is not None and r2.payload is not None
    assert r3 is None

    state_split = FishRealtimeSessionState(tts_mode="sentence")
    plugin._fish_data_plane.bind_session_state("s-split", state_split)
    rid_split = "duplex-s-split-e0-t0"
    p0 = plugin.plan_append(
        request_id=rid_split,
        fence=DuplexFence(session_id="s-split", epoch=0, turn_id=0),
        session_config={},
        runtime_config={},
        seq=0,
        turn_seq=0,
        payload=r0.payload,
        final=False,
        sampling_params=None,
    )
    p1 = plugin.plan_append(
        request_id=rid_split,
        fence=DuplexFence(session_id="s-split", epoch=0, turn_id=0),
        session_config={},
        runtime_config={},
        seq=1,
        turn_seq=0,
        payload=r1.payload,
        final=False,
        sampling_params=None,
    )
    p2 = plugin.plan_append(
        request_id=rid_split,
        fence=DuplexFence(session_id="s-split", epoch=0, turn_id=0),
        session_config={},
        runtime_config={},
        seq=2,
        turn_seq=0,
        payload=r2.payload,
        final=False,
        sampling_params=None,
    )
    # Unit 0 saves floor; Unit 1 saves turn at exact <|im_end|>\n boundary; Unit 2 generates <|im_start|>assistant\n<think>\n.
    assert p0.prompt["model_intermediate_buffer"][CHECKPOINT_SAVE_TAG_KEY] == "floor"
    assert p0.prompt["mm_processor_kwargs"]["audio_advance_cache"] is True
    assert p1.prompt["model_intermediate_buffer"][CHECKPOINT_SAVE_TAG_KEY] == "turn"
    assert p1.prompt["mm_processor_kwargs"]["audio_advance_cache"] is False
    assert str(p1.prompt["prompt"]).endswith("<|im_end|>\n")
    assert p1.prompt["additional_information"]["fish_prefill_only"] is True
    assert CHECKPOINT_SAVE_TAG_KEY not in p2.prompt.get("model_intermediate_buffer", {})
    assert p2.prompt["prompt"] == "<|im_start|>assistant\n<think>\n"
    assert "fish_prefill_only" not in p2.prompt["additional_information"]

    # Clean history strip restores C_turn verbatim matching chat_template.jinja:103 (no </think>\n hack).
    p_strip = plugin.plan_append(
        request_id=rid_split,
        fence=DuplexFence(session_id="s-split", epoch=0, turn_id=0),
        session_config={},
        runtime_config={},
        seq=3,
        turn_seq=0,
        payload={
            "control_plane_actions": [
                FishRealtimeDuplexAction(
                    kind="strip_think_history",
                    epoch=0,
                    checkpoint_directives={CHECKPOINT_RESTORE_TAG_KEY: "turn"},
                    history_text="<|im_start|>assistant\n北京。<|im_end|>\n",
                )
            ]
        },
        final=False,
        sampling_params=None,
    )
    assert p_strip.prompt["prompt"] == "<|im_start|>assistant\n北京。<|im_end|>\n"

    # #3: RESUMED resets _partial_routers (_clause_buf, _pending, _in_think, _partial_emits)
    #     while preserving cumulative _partial_seen_raw_len so stale draft fragments never leak.
    rid_part = "duplex-s-part-e0-t0"
    req_state_part = SimpleNamespace(request_id=rid_part, streaming=None, skip_legacy_stage_forward=False)
    # First draft leaves "旧草稿" buffered in _partial_routers._clause_buf (no punctuation yet).
    out_d1 = SimpleNamespace(finished=False, outputs=[SimpleNamespace(text="R1</think>旧草稿", finish_reason=None)])
    assert plugin.plan_partial_stage_output(None, 0, 0, out_d1, req_state_part) is None
    assert plugin._fish_data_plane._partial_seen_raw_len[rid_part] == len("R1</think>旧草稿")
    # RESUMED resets parsers while keeping cumulative raw length.
    plugin._fish_data_plane.reset_turn_parsers(rid_part)
    # Next turn appends "DRAFT_B</think>新答案。" onto cumulative text: must emit ONLY "新答案。".
    out_d2 = SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(text="R1</think>旧草稿DRAFT_B</think>新答案。", finish_reason="stop")],
    )
    fwd = plugin.plan_partial_stage_output(None, 0, 0, out_d2, req_state_part)
    assert fwd is not None
    assert fwd.output.outputs[0].text == "新答案。"

    # #5: promote_eager_draft(is_complete=True) keeps strip_think_history deferred on the promote tick
    #     even when assistant_playing is still False.
    tc_defer = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    state_defer = FishRealtimeSessionState(tts_mode="sentence")
    state_defer.coordinator = FishRealtimeDuplexSession(tc_defer, tts_mode="sentence")
    fake_defer_sess = SimpleNamespace(
        session_id="s-defer",
        active_response_id=None,
        last_response_id=None,
        active_request_id="duplex-s-defer-e0-t0",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    fake_port = SimpleNamespace(turn_controller_stage_id=lambda: None)
    await plugin.step_control_plane_audio(
        state_defer,
        fake_port,  # type: ignore[arg-type]
        {"audio": np.ones(5120, dtype=np.float32) * 0.1, "format": "pcm_f32le"},
        assistant_playing=False,
        session=fake_defer_sess,
    )
    await plugin.step_control_plane_audio(
        state_defer,
        fake_port,  # type: ignore[arg-type]
        {"audio": np.ones(5120, dtype=np.float32) * 0.1, "format": "pcm_f32le"},
        assistant_playing=False,
        session=fake_defer_sess,
    )
    # Eager draft finishes BEFORE TURN_END while holding behind EagerDraftGate.
    state_defer.coordinator.on_thinker_delta("</think>你好。", is_final=True)
    state_defer.coordinator.on_tts_audio_chunk(b"\x00\x00" * 4410, sample_rate_hz=44100)
    state_defer.coordinator.eager_gate.mark_complete()
    cp_promote = await plugin.step_control_plane_audio(
        state_defer,
        fake_port,  # type: ignore[arg-type]
        {"audio": np.zeros(5120, dtype=np.float32), "format": "pcm_f32le"},
        assistant_playing=False,
        session=fake_defer_sess,
    )
    promoted_kinds = [a.kind for a in cp_promote["control_plane_payload"]["control_plane_actions"]]
    assert promoted_kinds == ["promote_eager_draft"]
    assert len(state_defer._pending_post_turn_actions) == 1
    assert state_defer._pending_post_turn_actions[0].kind == "strip_think_history"

    # #7a: Hanging submit_turn_controller() is bounded by atd_timeout_s and rotates sidecar generation.
    state_hang = FishRealtimeSessionState(tts_mode="sentence", atd_timeout_s=0.05)

    async def _hanging_submit(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        await asyncio.sleep(5.0)

    state_hang._active_session = SimpleNamespace(session_id="s-hang")
    state_hang._active_stage_port = SimpleNamespace(
        turn_controller_stage_id=lambda: 1,
        sampling_defaults=lambda: (),
        submit_turn_controller=_hanging_submit,
        close_turn_controller=lambda *_a, **_kw: asyncio.sleep(0),
    )
    logits = await state_hang._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 0)
    assert logits.shape[0] == 8
    assert state_hang._atd_reset_generation == 1
    assert state_hang.turn_controller_request_id is None

    # #8: Dead mark_clause_audio_boundary removed.
    assert not hasattr(state_defer.coordinator, "mark_clause_audio_boundary")


def test_fish_realtime_plugin_disables_text_only_turns():
    """Fish Realtime1-Mini duplex plugin rejects text-only turns until text prompt + turn boundary are wired."""
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(encode_audio=lambda *_a, **_kw: (b"", "pcm"))
    caps = plugin.capabilities(max_sessions=4)
    assert caps.supports_text_only_turn is False


@pytest.mark.asyncio
async def test_fish_realtime_duplex_tool_calling_lifecycle():
    """End-to-end CPU test for system-prompt tool rendering, unique call_ids, eager-draft tools, and tool follow-up."""
    import json

    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    cfg = DuplexSessionConfig(
        model="fishaudio/realtime1-mini-thinker",
        instructions="Respond concisely.",
        extra_body={
            "realtime_tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            ]
        },
    )
    rt = await plugin.prepare_runtime_config(cfg, model_config=None)
    assert len(rt["realtime_tools"]) == 1
    assert rt["realtime_tools"][0]["function"]["name"] == "get_weather"

    # 1. System prompt renders <tools> block matching FISH_REALTIME_THINKER_CHAT_TEMPLATE.
    state = plugin.create_session_state()
    fence = DuplexFence(session_id="tool-lifecycle", epoch=0, turn_id=0)
    plugin._fish_data_plane.bind_session_state("tool-lifecycle", state)
    plan0 = plugin.plan_append(
        request_id="req-tool-0",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=0,
        turn_seq=0,
        payload={"text": "What is the weather in Madrid?"},
        final=True,
        sampling_params=None,
    )
    assert "<tools>" in str(plan0.prompt["prompt"])
    assert "get_weather" in str(plan0.prompt["prompt"])
    assert "Respond concisely." in str(plan0.prompt["prompt"])
    # Acceptance of the first append applies its runtime patch (as the model
    # channel does once the stage accepts), which initializes the context.
    patch0 = plugin.runtime_patch_for_submitted_prompt(plan0.prompt)
    assert patch0 == {"fish_system_prompt_sent": True}
    rt = {**rt, **patch0}

    # 2. Repeated XML tool calls generate distinct call_ids (no call_0 ledger collision).
    xml_call = (
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    )
    c1 = plugin.parse_function_call({"tool_call": xml_call})
    c2 = plugin.parse_function_call({"tool_call": xml_call})
    assert c1 is not None and c2 is not None
    assert c1["name"] == "get_weather"
    assert json.loads(c1["arguments"]) == {"location": "Madrid"}
    assert c1["call_id"] != c2["call_id"]

    # 3. function_call_output queues tool response and response.create consumes it via runtime patch.
    rt_with_out = plugin.runtime_config_for_function_output(
        cfg,
        rt,
        {"call_id": c1["call_id"], "name": "get_weather", "output": "Madrid: 18C sunny"},
    )
    assert plugin.has_pending_tool_followup(rt_with_out) is True
    plan_followup = plugin.plan_append(
        request_id="req-tool-0",
        fence=fence,
        session_config={},
        runtime_config=rt_with_out,
        seq=1,
        turn_seq=1,
        payload={"type": "conversation"},
        final=True,
        sampling_params=None,
    )
    followup_prompt = str(plan_followup.prompt["prompt"])
    assert "<tool_response>\nMadrid: 18C sunny\n</tool_response>" in followup_prompt
    assert followup_prompt.endswith("<|im_start|>assistant\n<think>\n")
    # The accepted first append initialized the context, so the follow-up
    # prompt must not re-render the system block.
    assert "<|im_start|>system" not in followup_prompt
    patch = plugin.runtime_patch_for_submitted_prompt(plan_followup.prompt)
    assert patch == {"fish_tool_pending": []}

    # 4. Tool call emitted during EAGER_DRAFTING is preserved and released on TURN_END promotion.
    state_eager = plugin.create_session_state()
    state_eager.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    plugin._fish_data_plane.bind_session_state("eager-tool-sess", state_eager)
    fake_sess = SimpleNamespace(
        session_id="eager-tool-sess",
        active_request_id="req-eager-tool",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    noop_port = SimpleNamespace(turn_controller_stage_id=lambda: None)
    await plugin.step_control_plane_audio(
        state_eager, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    await plugin.step_control_plane_audio(
        state_eager, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    assert state_eager.coordinator.eager_gate.is_holding is True
    _, held = state_eager.coordinator.on_thinker_delta("plan</think>\n" + xml_call, is_final=True)
    assert held is True
    cp_promote = await plugin.step_control_plane_audio(
        state_eager, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    promoted = cp_promote.get("promoted_model_events")
    assert isinstance(promoted, list) and len(promoted) == 1
    assert promoted[0].get("tool_call") == xml_call
    assert state_eager.coordinator.turn_state == DuplexTurnState.IDLE


@pytest.mark.asyncio
async def test_fish_realtime_runner_accepts_tool_followup_response_create():
    """DuplexSessionRunner accepts response.create for pending tool outputs even when supports_text_only_turn=False."""
    from tests.engine.duplex.test_session_runner import close_harness, open_harness
    from vllm_omni.engine.duplex.commands import CreateResponse
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    harness = await open_harness(
        plugin=plugin,
        model="fishaudio/realtime1-mini-thinker",
        modalities=("text", "audio"),
        stage_count=4,
    )
    try:
        assert harness.session.capabilities.supports_text_only_turn is False
        assert harness.session.capabilities.function_call_output_continuation == "client_response_create"
        # Queue an accepted tool output directly in runtime_config (same state after function_call_output).
        updated = plugin.runtime_config_for_function_output(
            harness.session.config,
            dict(harness.session.runtime_config),
            {"call_id": "call_test_1", "name": "get_weather", "output": "Madrid: 18C"},
        )
        harness.session.replace_runtime_config(updated)
        assert plugin.has_pending_tool_followup(harness.session.runtime_config) is True

        await harness.run(CreateResponse())

        assert len(harness.port.submissions) == 1
        submitted_prompt = str(harness.port.submissions[0].prompt["prompt"])
        assert "<tool_response>\nMadrid: 18C\n</tool_response>" in submitted_prompt
        assert submitted_prompt.endswith("<|im_start|>assistant\n<think>\n")
        assert plugin.has_pending_tool_followup(harness.session.runtime_config) is False
    finally:
        await close_harness(harness)


@pytest.mark.asyncio
async def test_fish_realtime_tool_update_clear_and_post_init_rejection():
    """Tools can be updated or cleared with null before the first append, and changes after init are rejected."""
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    tool_a = {
        "type": "function",
        "name": "get_weather",
        "description": "Weather",
        "parameters": {"type": "object", "properties": {}},
    }
    tool_b = {
        "type": "function",
        "name": "calculate",
        "description": "Math",
        "parameters": {"type": "object", "properties": {}},
    }

    cfg = DuplexSessionConfig(model="fishaudio/realtime1-mini-thinker", extra_body={"realtime_tools": [tool_a]})
    rt = await plugin.prepare_runtime_config(cfg, model_config=None)
    assert [t["function"]["name"] for t in rt["realtime_tools"]] == ["get_weather"]

    # Clearing tools with null before first append clears runtime_config["realtime_tools"].
    cfg.apply_realtime_update({"tools": None}, session_id="s-tools")
    rt = plugin.runtime_config_for_update(cfg, rt)
    assert rt["realtime_tools"] == []

    # Re-adding a tool before first append succeeds and is rendered into the first prompt.
    cfg.apply_realtime_update({"tools": [tool_a]}, session_id="s-tools")
    rt = plugin.runtime_config_for_update(cfg, rt)
    assert [t["function"]["name"] for t in rt["realtime_tools"]] == ["get_weather"]

    state = plugin.create_session_state()
    fence = DuplexFence(session_id="s-tools", epoch=0, turn_id=0)
    plugin._fish_data_plane.bind_session_state("s-tools", state)
    plan = plugin.plan_append(
        request_id="req-tools-0",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=0,
        turn_seq=0,
        payload={"text": "hello"},
        final=True,
        sampling_params=None,
    )
    patch = plugin.runtime_patch_for_submitted_prompt(plan.prompt)
    assert patch == {"fish_system_prompt_sent": True}
    rt = {**rt, **patch}

    # Same tools after init is a no-op.
    rt_same = plugin.runtime_config_for_update(cfg, rt)
    assert rt_same["realtime_tools"] == rt["realtime_tools"]

    # Adding a new tool after init is explicitly rejected.
    cfg_add = DuplexSessionConfig(
        model="fishaudio/realtime1-mini-thinker",
        extra_body={"realtime_tools": [tool_a, tool_b]},
    )
    with pytest.raises(DuplexRuntimeConfigError) as exc_add:
        plugin.runtime_config_for_update(cfg_add, rt)
    assert exc_add.value.code == "tools_update_unsupported"

    # Clearing tools with null after init is also explicitly rejected.
    cfg_clear = DuplexSessionConfig(model="fishaudio/realtime1-mini-thinker")
    with pytest.raises(DuplexRuntimeConfigError) as exc_clear:
        plugin.runtime_config_for_update(cfg_clear, rt)
    assert exc_clear.value.code == "tools_update_unsupported"


@pytest.mark.asyncio
async def test_fish_realtime_eager_draft_delivers_all_buffered_tool_calls():
    """Multiple tool calls completed during EAGER_DRAFTING are all emitted in order on TURN_END."""
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    state = plugin.create_session_state()
    state.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    plugin._fish_data_plane.bind_session_state("eager-multi-tool", state)
    fake_sess = SimpleNamespace(
        session_id="eager-multi-tool",
        active_request_id="req-eager-multi",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    noop_port = SimpleNamespace(turn_controller_stage_id=lambda: None)

    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    assert state.coordinator.eager_gate.is_holding is True

    xml_1 = "<tool_call>\n<function=get_weather>\n<parameter=location>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    xml_2 = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"
    _, held = state.coordinator.on_thinker_delta(f"plan</think>\n{xml_1}\n{xml_2}", is_final=True)
    assert held is True

    cp_promote = await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    promoted = cp_promote.get("promoted_model_events")
    assert isinstance(promoted, list) and len(promoted) == 2
    assert [ev.get("tool_call") for ev in promoted] == [xml_1, xml_2]


@pytest.mark.asyncio
async def test_fish_realtime_spoken_prefix_and_deferred_promotion_preserve_tool_calls():
    """Spoken text/audio and tool calls emit as separate ModelChannel events; deferred queue and retire work."""
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_ephemeral_stage_request_id
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    state = plugin.create_session_state()
    state.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    plugin._fish_data_plane.bind_session_state("deferred-tool-sess", state)
    # active_request_id=None forces the queue_promoted_release() deferred flush path.
    fake_sess = SimpleNamespace(
        session_id="deferred-tool-sess",
        active_request_id=None,
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    noop_port = SimpleNamespace(turn_controller_stage_id=lambda: None)

    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    xml_1 = "<tool_call>\n<function=get_weather>\n<parameter=location>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    state.coordinator.on_thinker_delta(f"plan</think>\nChecking now. {xml_1}", is_final=True)
    cp = await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    assert "promoted_model_events" not in cp

    # When the first stage output arrives, deferred flush emits text event AND dedicated tool_call event separately.
    rid = duplex_ephemeral_stage_request_id(
        DuplexFence(session_id="deferred-tool-sess", epoch=0, turn_id=1), stage_id=0
    )
    out_dummy = SimpleNamespace(request_id=rid, stage_id=0, finished=False, outputs=[SimpleNamespace(text="")])
    flushed = list(plugin.data_plane.project({"data_plane_outputs": [out_dummy]}))
    assert len(flushed) == 2
    assert flushed[0]["text"] == "Checking now. " and "tool_call" not in flushed[0]
    assert flushed[1]["text"] == "" and flushed[1]["tool_call"] == xml_1

    # retire_pending_function_output clears stale queued tool outputs on epoch cancel.
    cfg = DuplexSessionConfig(model="fishaudio/realtime1-mini-thinker")
    rt = await plugin.prepare_runtime_config(cfg, model_config=None)
    rt = plugin.runtime_config_for_function_output(cfg, rt, {"call_id": "call_x", "output": "stale"})
    assert plugin.has_pending_tool_followup(rt) is True
    retired = plugin.retire_pending_function_output(cfg, rt)
    assert retired is not None and plugin.has_pending_tool_followup(retired) is False


@pytest.mark.asyncio
async def test_fish_realtime_runner_tool_updates_stay_open_until_first_append_is_accepted():
    """A refused first append does not initialize the context: a tool update is accepted,
    the retry renders the new tools, and the accepted retry locks later changes."""
    from tests.engine.duplex.test_session_runner import close_harness, open_harness, types
    from vllm_omni.engine.duplex.commands import CreateResponse, UpdateSession
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    tool_a = {
        "type": "function",
        "name": "get_weather",
        "description": "Weather",
        "parameters": {"type": "object", "properties": {}},
    }
    tool_b = {
        "type": "function",
        "name": "calculate",
        "description": "Math",
        "parameters": {"type": "object", "properties": {}},
    }

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    h = await open_harness(
        plugin=plugin,
        model="fishaudio/realtime1-mini-thinker",
        modalities=("text", "audio"),
        stage_count=4,
        extra_body={"realtime_tools": [tool_a]},
    )
    try:
        assert h.session.runtime_config["fish_system_prompt_sent"] is False
        # Queue an accepted tool result so response.create starts a model append.
        updated = plugin.runtime_config_for_function_output(
            h.session.config,
            dict(h.session.runtime_config),
            {"call_id": "call_retry_1", "name": "get_weather", "output": "Madrid: 18C"},
        )
        h.session.replace_runtime_config(updated)

        # The first append is refused by admission; the stage never sees the
        # prompt, so the system block with the tools was never sent.
        h.port.fail_submit = DuplexInputCapacityError("simulated full input buffer")
        events = await h.run(CreateResponse())
        assert "error" in types(events)
        assert any(getattr(e, "code", None) == "input_capacity_exceeded" for e in events)
        assert h.port.submissions == []
        assert h.session.runtime_config["fish_system_prompt_sent"] is False
        assert plugin.has_pending_tool_followup(h.session.runtime_config) is True

        # While the context does not exist, session.update may still change tools.
        events = await h.run(UpdateSession(patch={"tools": [tool_a, tool_b]}, event_id="evt-tools"))
        assert types(events) == ["session.updated"]
        assert [t["function"]["name"] for t in h.session.runtime_config["realtime_tools"]] == [
            "get_weather",
            "calculate",
        ]

        # The retry submits and its prompt renders the new system block with both tools.
        h.port.fail_submit = None
        events = await h.run(CreateResponse())
        assert "error" not in types(events)
        (submission,) = h.port.submissions
        prompt = str(submission.prompt["prompt"])
        assert "<tools>" in prompt
        assert "calculate" in prompt
        assert h.session.runtime_config["fish_system_prompt_sent"] is True
        assert plugin.has_pending_tool_followup(h.session.runtime_config) is False

        # Once initialized, changed tools are rejected while echoes and
        # unrelated updates are still accepted.
        events = await h.run(UpdateSession(patch={"tools": [tool_a]}, event_id="evt-reject"))
        assert types(events) == ["error"]
        assert events[0].code == "tools_update_unsupported"
        assert events[0].related_event_id == "evt-reject"
        events = await h.run(UpdateSession(patch={"tools": [tool_a, tool_b]}, event_id="evt-echo"))
        assert types(events) == ["session.updated"]
        events = await h.run(UpdateSession(patch={"temperature": 0.3}, event_id="evt-unrelated"))
        assert types(events) == ["session.updated"]
        assert [t["function"]["name"] for t in h.session.runtime_config["realtime_tools"]] == [
            "get_weather",
            "calculate",
        ]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_fish_realtime_eager_draft_delivers_cross_delta_tool_calls_in_order():
    """Tool calls completing in separate deltas before promotion are all delivered in order."""
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    state = plugin.create_session_state()
    state.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
        ]
    )
    plugin._fish_data_plane.bind_session_state("eager-cross-delta", state)
    fake_sess = SimpleNamespace(
        session_id="eager-cross-delta",
        active_request_id="req-eager-cross",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    noop_port = SimpleNamespace(turn_controller_stage_id=lambda: None)

    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    assert state.coordinator.eager_gate.is_holding is True

    xml_1 = "<tool_call>\n<function=get_weather>\n<parameter=location>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    xml_2 = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"

    # Two separate deltas: each completes one call while the draft is held.
    _, held_1 = state.coordinator.on_thinker_delta(f"plan</think>\n{xml_1}", is_final=False)
    assert held_1 is True
    _, held_2 = state.coordinator.on_thinker_delta(xml_2, is_final=True)
    assert held_2 is True

    cp_promote = await plugin.step_control_plane_audio(
        state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
    )
    promoted = cp_promote.get("promoted_model_events")
    assert isinstance(promoted, list)
    assert [ev.get("tool_call") for ev in promoted] == [xml_1, xml_2]

    # Ordered continuation: returning both results in delivery order queues
    # them together, and the next response.create prompt carries both outputs
    # in that same order before consuming the queue.
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence

    cfg = DuplexSessionConfig(model="fishaudio/realtime1-mini-thinker")
    rt = await plugin.prepare_runtime_config(cfg, model_config=None)
    rt = {**rt, "fish_system_prompt_sent": True}
    rt = plugin.runtime_config_for_function_output(cfg, rt, {"call_id": "call_a", "output": "Madrid: 18C"})
    rt = plugin.runtime_config_for_function_output(cfg, rt, {"call_id": "call_b", "output": "Paris: 12C"})
    assert plugin.has_pending_tool_followup(rt) is True
    plan_followup = plugin.plan_append(
        request_id="req-eager-cross",
        fence=DuplexFence(session_id="eager-cross-delta", epoch=0, turn_id=2),
        session_config={},
        runtime_config=rt,
        seq=0,
        turn_seq=0,
        payload={"type": "conversation"},
        final=True,
        sampling_params=None,
    )
    followup_prompt = str(plan_followup.prompt["prompt"])
    assert followup_prompt.index("Madrid: 18C") < followup_prompt.index("Paris: 12C")
    assert plugin.runtime_patch_for_submitted_prompt(plan_followup.prompt) == {"fish_tool_pending": []}


@pytest.mark.asyncio
async def test_fish_realtime_eager_draft_discard_drops_buffered_tool_calls():
    """A barge-in that discards an eager draft also drops its buffered tool calls;
    only calls completed after the discard reach the promotion."""
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    state = plugin.create_session_state()
    state.coordinator.turn_controller = _ScriptedTurnController(
        [
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
            [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=2)],
            [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=3)],
            [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=4)],
        ]
    )
    plugin._fish_data_plane.bind_session_state("eager-discard", state)
    fake_sess = SimpleNamespace(
        session_id="eager-discard",
        active_request_id="req-eager-discard",
        turn_id=1,
        config=SimpleNamespace(response_format="pcm", speed=None, modalities=("text", "audio")),
    )
    noop_port = SimpleNamespace(turn_controller_stage_id=lambda: None)

    async def step() -> dict[str, object]:
        return await plugin.step_control_plane_audio(
            state, noop_port, {"audio": np.zeros(5120, dtype=np.float32)}, assistant_playing=False, session=fake_sess
        )

    # Turn opens and the first draft starts.
    await step()
    await step()
    assert state.coordinator.eager_gate.is_holding is True
    xml_discard = (
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    )
    _, held = state.coordinator.on_thinker_delta(f"plan</think>\n{xml_discard}", is_final=True)
    assert held is True
    assert state.coordinator._eager_pending_tool_calls == [xml_discard]

    # The user takes the floor mid-draft: the barge-in discards the draft and
    # its buffered call, so the client never sees the discarded tool call.
    await step()
    assert state.coordinator._eager_pending_tool_calls == []

    # A new draft completes a different call; only that one is promoted.
    await step()
    assert state.coordinator.eager_gate.is_holding is True
    xml_keep = (
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"
    )
    _, held_keep = state.coordinator.on_thinker_delta(f"plan</think>\n{xml_keep}", is_final=True)
    assert held_keep is True
    cp_promote = await step()
    promoted = cp_promote.get("promoted_model_events")
    assert isinstance(promoted, list)
    assert [ev.get("tool_call") for ev in promoted] == [xml_keep]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_returned", ["call_tokyo", "call_paris"])
async def test_fish_realtime_parallel_tool_results_keep_call_identity(first_returned):
    """Each queued tool response must identify its own call while the other stays pending.

    Two calls of the same tool with distinct arguments and identical primitive
    outputs are published through the session ledger. The later call may
    complete first; the follow-up prompt must tie the result to the right call
    using the ledger-authoritative name/arguments, never the client's word.
    """
    from tests.engine.duplex.test_session_runner import close_harness, open_harness
    from vllm_omni.engine.duplex.commands import CancelResponse, CreateItem, CreateResponse
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin
    from vllm_omni.protocol.realtime.items import normalize_conversation_item

    tool = {
        "type": "function",
        "name": "get_weather",
        "description": "Weather",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    }
    cities = {"call_tokyo": "Tokyo", "call_paris": "Paris"}
    other = "call_paris" if first_returned == "call_tokyo" else "call_tokyo"

    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    h = await open_harness(
        plugin=plugin,
        model="fishaudio/realtime1-mini-thinker",
        modalities=("text", "audio"),
        stage_count=4,
        extra_body={"realtime_tools": [tool]},
    )
    try:
        # Publish both calls through the session's real exposure path so the
        # ledger owns the authoritative name/arguments.
        for call_id, city in cities.items():
            await h.runner.model._expose_function_call(
                {"call_id": call_id, "name": "get_weather", "arguments": '{"location": "' + city + '"}'}
            )
            await h.settle()

        def result_item(call_id: str) -> CreateItem:
            return CreateItem(
                item=normalize_conversation_item({"type": "function_call_output", "call_id": call_id, "output": "18 C"})
            )

        # Only one call completes; the other stays pending in the ledger.
        accepted = await h.run(result_item(first_returned))
        assert not [event for event in accepted if event.type == "error"], accepted
        assert h.runner.tool_calls.record(other) is not None
        assert h.runner.tool_calls.record(other).is_pending

        started = await h.run(CreateResponse())
        assert not [event for event in started if event.type == "error"], started
        assert len(h.port.submissions) == 1
        prompt = str(h.port.submissions[-1].prompt["prompt"])
        # The block names the answered call via its ledger arguments and keeps
        # the <tool_response>/</tool_response> framing around the verbatim result text.
        assert "<function=get_weather>" in prompt
        assert "<parameter=location>" in prompt
        assert cities[first_returned] in prompt
        assert "18 C" in prompt
        assert cities[other] not in prompt
        assert "<tool_response>" in prompt and "</tool_response>" in prompt
        # Cancel the active follow-up response, then complete the pending
        # call: its own identity must reach the next follow-up prompt, so
        # results stay associated across cancellation and multiple results.
        cancelled = await h.run(CancelResponse())
        assert not [event for event in cancelled if event.type == "error"], cancelled
        settled = await h.run(result_item(other))
        assert not [event for event in settled if event.type == "error"], settled
        resumed = await h.run(CreateResponse())
        assert not [event for event in resumed if event.type == "error"], resumed
        followup = str(h.port.submissions[-1].prompt["prompt"])
        assert cities[other] in followup
        assert cities[first_returned] not in followup
        assert "<parameter=location>" in followup
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_fish_realtime_parallel_no_arg_tools_keep_names_in_return_order(reverse):
    """Identical results for different no-argument tools still need their names."""
    from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness
    from vllm_omni.engine.duplex.commands import CreateItem, CreateResponse
    from vllm_omni.model_executor.models.fish_realtime.duplex.plugin import FishRealtimeDuplexPlugin
    from vllm_omni.protocol.realtime.items import normalize_conversation_item

    names = ("is_door_open", "is_light_on")
    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "B64")
    h = await open_harness(
        plugin=plugin,
        model="fishaudio/realtime1-mini-thinker",
        modalities=("text", "audio"),
        stage_count=4,
        extra_body={"realtime_tools": [{"type": "function", "name": name} for name in names]},
    )
    try:
        coordinator = h.session.model_state.coordinator
        coordinator.turn_controller = _ScriptedTurnController(
            [
                [TurnControllerOutput(TurnControllerEvent.TAKEN, chunk_index=0)],
                [TurnControllerOutput(TurnControllerEvent.EAGER_END, chunk_index=1)],
                [TurnControllerOutput(TurnControllerEvent.TURN_END, chunk_index=2)],
            ]
        )
        await h.run(append_audio(5120))
        await h.run(append_audio(5120))
        xml = "\n".join(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>" for name in names)
        _, held = coordinator.on_thinker_delta(f"plan</think>\n{xml}", is_final=True)
        assert held
        events = await h.run(append_audio(5120))
        calls = [event for event in events if event.type == "response.function_call_arguments.done"]
        assert len(calls) == 2, events
        assert calls[0].call_id != calls[1].call_id
        assert [h.runner.tool_calls.record(call.call_id).origin.name for call in calls] == list(names)

        if reverse:
            calls.reverse()
        for call in calls:
            item = normalize_conversation_item(
                {"type": "function_call_output", "call_id": call.call_id, "output": "yes"}
            )
            events = await h.run(CreateItem(item=item))
            assert not [event for event in events if event.type == "error"], events

        before = len(h.port.submissions)
        await h.run(CreateResponse())
        assert len(h.port.submissions) == before + 1
        prompt = h.port.submissions[-1].prompt["prompt"]
        blocks = [part.split("</tool_response>")[0].strip() for part in prompt.split("<tool_response>")[1:]]
        assert blocks == [f"<function={name}>\n</function>\nyes" for name in (names[::-1] if reverse else names)]
    finally:
        await close_harness(h)
