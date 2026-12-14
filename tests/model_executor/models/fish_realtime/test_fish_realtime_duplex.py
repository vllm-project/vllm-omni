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
    assert s2_stages[1].yaml_engine_args["enable_prefix_caching"] is False
    assert s2_stages[1].yaml_engine_args["max_num_batched_tokens"] == 1024
    assert s2_stages[2].yaml_engine_args["enable_chunked_prefill"] is False
    assert s2_stages[2].yaml_engine_args["async_scheduling"] is False
    assert s2_stages[2].yaml_engine_args["max_num_batched_tokens"] == 16384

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
    assert events[0]["sample_rate_hz"] == 24000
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

    # Chunk 0 times out cleanly without hanging.
    timed_out_logits = await state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 0)
    assert torch.all(timed_out_logits == 0.0)
    req_id = submitted_reqs[0]
    assert state._atd_dropped_count.get(req_id) == 1

    # Chunk 1 starts; late chunk-0 output arrives first and MUST be discarded, then chunk-1 output resolves.
    task1 = asyncio.create_task(state._score_atd_chunk_via_stage(np.zeros((128, 300), dtype=np.float32), False, 1))
    await asyncio.sleep(0.01)
    # Deliver stale chunk-0 result (high score on stale_tid).
    state.resolve_atd_output(
        SimpleNamespace(request_id=req_id, outputs=[SimpleNamespace(logprobs=[{stale_tid: -0.1}])]),
        request_id=req_id,
    )
    assert not task1.done()
    # Deliver fresh chunk-1 result (high score on fresh_tid).
    state.resolve_atd_output(
        SimpleNamespace(request_id=req_id, outputs=[SimpleNamespace(logprobs=[{fresh_tid: -0.2}])]),
        request_id=req_id,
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
