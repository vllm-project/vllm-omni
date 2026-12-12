# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU L1 unit tests for PR 3 (Sidecar TurnController, EagerDraftGate, 2s Lookback,
3-level Overlap Policy) and PR 4 (FishRealtimeDuplexSession, OutputRouter, ATD controller).
"""

from __future__ import annotations

from types import SimpleNamespace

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

    # Step 4: Second EAGER_END + pre-synthesized audio held in gate.
    _, acts4 = await sess.on_client_audio(np.zeros(3200, dtype=np.float32))
    assert acts4[0].kind == "start_eager_draft"
    sess.on_thinker_delta("ok</think>Hello world!", token_ids=[10, 11])
    sess.on_tts_audio_chunk(b"AUDIO_FRAME_1")

    # Step 5: TURN_END -> instantaneous promote flushing pre-synthesized audio + SAVE C_turn!
    _, acts5 = await sess.on_client_audio(np.zeros(3200, dtype=np.float32))
    assert acts5[0].kind == "promote_eager_draft"
    assert acts5[0].checkpoint_directives[CHECKPOINT_SAVE_TAG_KEY] == "turn"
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
    assert acts7[0].pcm is not None and acts7[0].pcm.size == 10240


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

    ctrl = FishAtdTurnController(fake_scorer, k_confirm=2, confirm_extra_chunks=1)
    pcm = np.zeros(chunk_available_at_samples(4), dtype=np.float32)
    outs = await ctrl.step(pcm, assistant_playing=False)
    events = [o.event for o in outs]
    assert events[0] == TurnControllerEvent.TAKEN
    assert outs[0].onset_lookback_ms == 640
    assert TurnControllerEvent.EAGER_END in events
    assert events[-1] == TurnControllerEvent.TURN_END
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
    from vllm_omni.model_executor.models.fish_realtime.pipeline import FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE
    from vllm_omni.model_executor.stage_input_processors.fish_realtime import (
        thinker2drama3,
        thinker2qwen3tts,
    )

    assert "fish_realtime_duplex" in OMNI_PIPELINES
    assert "fish_realtime_duplex_drama3" in OMNI_PIPELINES
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[0].duplex_plane_role == "data"
    assert FISH_REALTIME_DUPLEX_PIPELINE.stages[1].duplex_plane_role == "turn_controller"
    assert len(FISH_REALTIME_DUPLEX_PIPELINE.stages) == 4
    assert len(FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE.stages) == 4

    qwen_deploy = load_deploy_config(get_deploy_config_path("fish_realtime_duplex_qwen3_tts.yaml"))
    qwen_stages = merge_pipeline_deploy(FISH_REALTIME_DUPLEX_PIPELINE, qwen_deploy)
    assert len(qwen_stages) == 4
    assert qwen_stages[0].yaml_engine_args["enable_prefix_caching"] is False
    assert qwen_stages[1].yaml_engine_args["enable_prefix_caching"] is False
    assert qwen_stages[1].yaml_engine_args["max_num_batched_tokens"] == 1024

    drama_deploy = load_deploy_config(get_deploy_config_path("fish_realtime_duplex_drama3.yaml"))
    drama_stages = merge_pipeline_deploy(FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE, drama_deploy)
    assert len(drama_stages) == 4
    assert drama_stages[2].yaml_engine_args["enable_prefix_caching"] is False

    # Verify formal DuplexModelPlugin subclass wiring + stage processors + barge-in fallback Y_played.
    plugin = FishRealtimeDuplexPlugin(lambda *_a, **_kw: "")
    assert isinstance(plugin, DuplexModelPlugin)
    plugin.configure_pipeline(FISH_REALTIME_DUPLEX_PIPELINE)
    assert plugin.thinker_stage_id == 0
    assert plugin.turn_controller_stage_id == 1
    assert plugin.tts_stage_id == 2
    assert plugin.audio_stage_id == 3
    caps = plugin.capabilities(max_sessions=16)
    assert caps.supports_barge_in is True and caps.supports_core_resumable_request is True
    assert caps.chunk_period_ms == 320

    # Control-plane request id is epoch-independent and recognized by guard.
    tc_req_id = duplex_turn_controller_request_id("sess-42")
    assert duplex_is_turn_controller_request(tc_req_id) is True

    # Stage input processors strip <think> and <tool_call> cleanly.
    fake_out = SimpleNamespace(
        request_id="req-1",
        outputs=[SimpleNamespace(text='<think>\nplan\n</think>\n\nHello there!<tool_call>{"name":"t"}</tool_call>')],
    )
    qwen_in = thinker2qwen3tts([fake_out])
    assert len(qwen_in) == 1 and qwen_in[0]["additional_information"]["text"] == ["Hello there!"]
    drama_in = thinker2drama3([fake_out])
    assert len(drama_in) == 1 and drama_in[0]["additional_information"]["text"] == ["Hello there!"]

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
