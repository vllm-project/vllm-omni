# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU contract tests for AURA duplex plugin seams."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    duplex_ephemeral_stage_request_id,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.plugin import load_duplex_plugin
from vllm_omni.model_executor.models.aura_omni.duplex.data_plane import (
    AuraDataPlaneContext,
    AuraDataPlaneSession,
)
from vllm_omni.model_executor.models.aura_omni.duplex.history import (
    apply_stage1_video_limit,
    drop_session_history,
    get_or_create_session_history,
    video_rounds_for_limit,
)
from vllm_omni.model_executor.models.aura_omni.duplex.input import AuraPcmAppendBuffer
from vllm_omni.model_executor.models.aura_omni.duplex.plugin import (
    AURA_SILENT_TOKEN_ID,
    AuraDuplexPlugin,
)
from vllm_omni.model_executor.stage_input_processors.aura_omni import SILENT_TEXT

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _encode_audio(audio: object, sample_rate: int, fmt: str, speed: float | None) -> str | None:
    del audio, sample_rate, fmt, speed
    return "ZmFrZQ=="


def test_aura_warmup_turn_is_spoken_pcm16() -> None:
    plugin = load_duplex_plugin(
        "vllm_omni.model_executor.models.aura_omni.duplex.plugin.AuraDuplexPlugin",
        _encode_audio,
    )
    turn = plugin.startup_warmup_turn()
    assert turn is not None
    assert turn["format"] == "pcm16"
    assert turn["sample_rate_hz"] == 16000
    pcm = base64.b64decode(str(turn["audio"]))
    assert len(pcm) > 16000 and len(pcm) % 2 == 0
    assert any(pcm)


def test_load_aura_duplex_plugin_and_sampling_arity() -> None:
    plugin = load_duplex_plugin(
        "vllm_omni.model_executor.models.aura_omni.duplex.plugin.AuraDuplexPlugin",
        _encode_audio,
    )
    assert isinstance(plugin, AuraDuplexPlugin)
    assert plugin.plugin_id == "aura"
    defaults = (
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=4096),
        SamplingParams(max_tokens=16),
    )
    configured = plugin.configure_sampling_params(runtime_config={}, defaults=defaults)
    assert len(configured) == 4
    assert configured[2].stop_token_ids == [2150]
    assert configured[2].max_tokens == 4096
    stage1_stops = set(configured[1].stop_token_ids or [])
    assert {151669, 151645}.issubset(stage1_stops)
    assert 248070 not in stage1_stops
    caps = plugin.capabilities(max_sessions=1)
    assert caps.supports_turn_commit_only is True
    assert caps.supports_core_resumable_request is False
    assert caps.supports_concurrent_turn_requests is True
    assert caps.required_input_modalities == frozenset({"video"})
    assert caps.optional_input_modalities == frozenset({"audio"})
    assert caps.drops_vad_silence_with_video is True
    assert caps.allows_video_without_audio() is True
    assert caps.validate_append_modalities(has_audio=True, has_video=False) == (
        "This duplex model requires video_frames on input_audio_buffer.append"
    )
    assert caps.validate_append_modalities(has_audio=True, has_video=True) is None
    assert caps.validate_append_modalities(has_audio=False, has_video=True) is None


def test_commit_only_buffer_emits_on_commit() -> None:
    buf = AuraPcmAppendBuffer()
    samples = np.zeros(1600, dtype="<f4")
    payload = {
        "type": "audio",
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "audio": base64.b64encode(samples.tobytes()).decode("ascii"),
        "is_speech": True,
        "video_frames": ["aGVsbG8="],
    }
    reservation = buf.prepare_append(
        payload,
        operation_id="op1",
        chunk_period_ms=1000,
        allow_emit=True,
    )
    assert reservation is None
    assert buf.has_pending()
    commit = buf.prepare_commit(operation_id="c1", chunk_period_ms=1000)
    assert commit.payload is not None
    assert commit.payload.get("final") is True
    assert commit.payload.get("aura_turn_commit") is True
    assert commit.payload.get("video_frames") == ["aGVsbG8="]
    commit.commit()


def test_commit_reservation_includes_video_bytes() -> None:
    buf = AuraPcmAppendBuffer()
    pcm = np.zeros(1600, dtype="<f4").tobytes()
    frames = ["aGVsbG8=", "d29ybGQ="]
    payload = {
        "type": "audio",
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "audio": base64.b64encode(pcm).decode("ascii"),
        "is_speech": True,
        "video_frames": frames,
    }
    assert (
        buf.prepare_append(
            payload,
            operation_id="op1",
            chunk_period_ms=1000,
            allow_emit=True,
        )
        is None
    )
    pending = buf.pending_byte_count
    assert pending == len(pcm) + sum(len(frame) for frame in frames)
    commit = buf.prepare_commit(operation_id="c1", chunk_period_ms=1000)
    assert buf.pending_byte_count == 0
    assert commit.byte_count == pending
    commit.commit()
    assert buf.pending_byte_count == 0
    assert not buf.has_reserved()


def test_vision_only_commit_keeps_in_progress_speech_pcm() -> None:
    buf = AuraPcmAppendBuffer()
    pcm = np.zeros(1600, dtype="<f4").tobytes()
    speech = {
        "type": "audio",
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "audio": base64.b64encode(pcm).decode("ascii"),
        "is_speech": True,
        "video_frames": ["c3BlZWNo"],
    }
    assert (
        buf.prepare_append(
            speech,
            operation_id="s1",
            chunk_period_ms=1000,
            allow_emit=True,
        )
        is None
    )
    vision = {
        "type": "audio",
        "format": "pcm16",
        "sample_rate_hz": 16000,
        "is_speech": False,
        "video_frames": ["dmlzaW9u"],
    }
    assert (
        buf.prepare_append(
            vision,
            operation_id="v1",
            chunk_period_ms=1000,
            allow_emit=False,
        )
        is None
    )
    follow = buf.prepare_commit(operation_id="c1", chunk_period_ms=1000)
    assert follow.payload is not None
    assert follow.payload.get("is_speech") is False
    assert follow.payload.get("video_frames") == ["dmlzaW9u"]
    assert follow.payload.get("audio") == ""
    assert buf.has_pending()
    follow.commit()
    spoken = buf.prepare_commit(operation_id="c2", chunk_period_ms=1000)
    assert spoken.payload is not None
    assert spoken.payload.get("is_speech") is True
    assert base64.b64decode(str(spoken.payload["audio"])) == pcm
    spoken.commit()
    assert not buf.has_pending()


def test_plan_append_commit_builds_stage0_prompt() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    samples = np.zeros(800, dtype="<f4")
    payload = {
        "type": "audio",
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "audio": base64.b64encode(samples.tobytes()).decode("ascii"),
        "final": True,
        "aura_turn_commit": True,
        "is_speech": True,
    }
    fence = DuplexFence("sess-1", epoch=2, turn_id=5)
    plan = plugin.plan_append(
        request_id="req",
        fence=fence,
        session_config={},
        runtime_config={"aura_system_prompt": "sys"},
        seq=1,
        turn_seq=1,
        payload=payload,
        final=True,
        sampling_params=SamplingParams(max_tokens=8),
    )
    info = plan.prompt["additional_information"]
    assert info["aura_duplex"] is True
    assert info["session_id"] == "sess-1"
    assert "audio" in plan.prompt["multi_modal_data"]
    assert "prompt_token_ids" not in plan.prompt


def test_video_frames_to_mm_packs_one_video() -> None:
    """Two JPEG frames are one video clip, not two image items."""
    from io import BytesIO

    from PIL import Image

    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import _video_frames_to_mm

    frames: list[str] = []
    for color in ((255, 0, 0), (0, 255, 0)):
        buf = BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
        frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    mm = _video_frames_to_mm(frames)
    assert list(mm.keys()) == ["video"]
    assert len(mm["video"]) == 1
    video, metadata = mm["video"][0]
    assert np.asarray(video).shape == (2, 8, 8, 3)
    assert metadata["total_num_frames"] == 2
    assert metadata["do_sample_frames"] is False


def test_plan_append_vision_empty_audio_never_leaves_empty_prompt() -> None:
    """Frames + empty/near-silent audio must still get a Stage0 ASR pad."""
    from io import BytesIO

    from PIL import Image

    plugin = AuraDuplexPlugin(_encode_audio)
    img = Image.new("RGB", (32, 32), (8, 16, 24))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    frame = base64.b64encode(buf.getvalue()).decode("ascii")
    fence = DuplexFence("sess-v", epoch=0, turn_id=1)
    near = np.linspace(1e-5, -1e-5, 80, dtype="<f4")
    cases = [
        ("empty_speech_true", True, ""),
        ("empty_speech_false", False, ""),
        ("near_silent", False, base64.b64encode(near.tobytes()).decode("ascii")),
    ]
    for name, is_speech, audio in cases:
        payload = {
            "type": "audio",
            "format": "pcm_f32le",
            "sample_rate_hz": 16000,
            "audio": audio,
            "final": True,
            "aura_turn_commit": True,
            "is_speech": is_speech,
            "video_frames": [frame],
        }
        plan = plugin.plan_append(
            request_id="req",
            fence=fence,
            session_config={},
            runtime_config={},
            seq=1,
            turn_seq=1,
            payload=payload,
            final=True,
            sampling_params=SamplingParams(max_tokens=8),
        )
        assert plan.prompt.get("prompt"), f"{name}: Stage0 prompt must be non-empty"
        assert "audio" in plan.prompt["multi_modal_data"], f"{name}: padded audio required"
        assert "deferred_multi_modal_data" in plan.prompt["additional_information"]


def test_project_intermediate_output_targets_stage1_only() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    assert plugin.project_intermediate_output(stage_id=1, output=object(), context=object()) is True
    assert plugin.project_intermediate_output(stage_id=0, output=object(), context=object()) is False
    assert plugin.project_intermediate_output(stage_id=3, output=object(), context=object()) is False


def test_release_concurrent_turn_requests_on_stage1_final() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    assert plugin.release_concurrent_turn_requests(stage_id=1, segment_finished=True, output=object(), context=object())
    assert not plugin.release_concurrent_turn_requests(
        stage_id=1, segment_finished=False, output=object(), context=object()
    )
    finished = type("Out", (), {"finished": True})()
    assert plugin.release_concurrent_turn_requests(
        stage_id=1, segment_finished=False, output=finished, context=object()
    )
    assert not plugin.release_concurrent_turn_requests(
        stage_id=2, segment_finished=True, output=object(), context=object()
    )


def test_configure_sampling_keeps_silent_stop_visible() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    defaults = (
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=4096),
        SamplingParams(max_tokens=16),
    )
    configured = plugin.configure_sampling_params(runtime_config={}, defaults=defaults)
    stage1 = configured[1]
    assert isinstance(stage1, SamplingParams)
    assert stage1.include_stop_str_in_output is True
    assert stage1.skip_special_tokens is False
    assert AURA_SILENT_TOKEN_ID in (stage1.stop_token_ids or [])


def test_configure_sampling_keeps_explicit_talker_limits() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    defaults = (
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=16),
        SamplingParams(max_tokens=500, stop_token_ids=[7]),
        SamplingParams(max_tokens=16),
    )
    configured = plugin.configure_sampling_params(runtime_config={}, defaults=defaults)
    stage2 = configured[2]
    assert isinstance(stage2, SamplingParams)
    assert stage2.max_tokens == 500
    assert stage2.stop_token_ids == [7]
    unset = plugin.configure_sampling_params(
        runtime_config={},
        defaults=(
            SamplingParams(max_tokens=16),
            SamplingParams(max_tokens=16),
            SamplingParams(max_tokens=None),
            SamplingParams(max_tokens=16),
        ),
    )
    assert unset[2].max_tokens == 1024
    assert unset[2].stop_token_ids == [2150]


def test_decide_output_silent_short_circuits() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)

    class _Completion:
        text = SILENT_TEXT
        token_ids = [AURA_SILENT_TOKEN_ID]
        finished = True

    class _Output:
        outputs = [_Completion()]

    decision = plugin.decide_output(
        stage_id=1,
        final_stage_id=3,
        segment_finished=True,
        segment_token_ids=(AURA_SILENT_TOKEN_ID,),
        segment_output_metadata={},
        output=_Output(),
    )
    assert decision is not None
    assert decision.metadata.get("model_listen") is True


def test_decide_output_spoken_sentence_keeps_talker_despite_silent_id() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    spoken = "是的，我看到你了。"
    # include_stop_str_in_output appends the stop marker to a spoken finish.
    for text in (spoken, spoken + SILENT_TEXT):
        output = SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text=text,
                    cumulative_text=text,
                    token_ids=[11, 22, AURA_SILENT_TOKEN_ID],
                    finished=True,
                )
            ]
        )
        assert (
            plugin.decide_output(
                stage_id=1,
                final_stage_id=3,
                segment_finished=True,
                segment_token_ids=(11, 22, AURA_SILENT_TOKEN_ID),
                segment_output_metadata={},
                output=output,
            )
            is None
        )


def test_decide_output_chinese_silence_is_not_special_token() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)

    class _Completion:
        text = "[沉默]"
        token_ids = [58, 107107, 60]
        finished = True

    class _Output:
        outputs = [_Completion()]

    assert (
        plugin.decide_output(
            stage_id=1,
            final_stage_id=3,
            segment_finished=True,
            segment_token_ids=(58, 107107, 60),
            segment_output_metadata={},
            output=_Output(),
        )
        is None
    )


def test_ephemeral_request_id_includes_turn() -> None:
    fence = DuplexFence("s", epoch=1, turn_id=7)
    resumable = duplex_resource_request_id(fence, "stage0")
    ephemeral = duplex_ephemeral_stage_request_id(fence, stage_id=0)
    assert ephemeral.endswith("stage0-turn7")
    assert resumable != ephemeral
    fence2 = DuplexFence("s", epoch=1, turn_id=8)
    assert duplex_ephemeral_stage_request_id(fence, stage_id=0) != duplex_ephemeral_stage_request_id(fence2, stage_id=0)


def test_stage_submission_defaults_resumable_true() -> None:
    ctx = DuplexStageRequestContext(
        request_id="r",
        session_id="s",
        fence=DuplexFence("s"),
        stage_id=0,
        final_stage_id=3,
        config_generation=0,
        sampling_params=(SamplingParams(max_tokens=1),),
    )
    submission = DuplexStageSubmission(
        context=ctx,
        prompt={"prompt_token_ids": [0]},
        already_submitted=False,
    )
    assert submission.resumable is True


def test_data_plane_close_session_drops_history() -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.data_plane import AuraDataPlaneSession
    from vllm_omni.model_executor.models.aura_omni.duplex.history import get_or_create_session_history

    drop_session_history("close-hist")
    get_or_create_session_history("close-hist").begin_user_turn("hi")
    AuraDataPlaneSession(encode_audio=_encode_audio).close_session("close-hist")
    from vllm_omni.model_executor.models.aura_omni.duplex.history import _STORE

    assert "close-hist" not in _STORE


def test_session_history_strips_oldest_silent_videos() -> None:
    drop_session_history("hist-ut")
    history = get_or_create_session_history("hist-ut")
    history.max_video_rounds = 2
    history.video_rounds_to_remove = 1
    for index in range(3):
        history.begin_user_turn("", video=(f"clip-{index}",))
        history.commit_turn(SILENT_TEXT)
    kept = [message["video"] for message in history.messages if message.get("video") is not None]
    assert kept == [("clip-1",), ("clip-2",)]


def test_session_history_caps_text_rounds_without_video_overflow() -> None:
    drop_session_history("hist-text-cap")
    history = get_or_create_session_history("hist-text-cap")
    history.max_conversation_rounds = 2
    for index in range(4):
        history.begin_user_turn(f"q{index}")
        history.commit_turn(f"a{index}")
    assert [message["content"] for message in history.messages] == ["q2", "a2", "q3", "a3"]
    drop_session_history("hist-text-cap")


def test_thirty_third_clip_is_trimmed_before_it_enters_the_prompt() -> None:
    drop_session_history("hist-cap")
    history = get_or_create_session_history("hist-cap")
    assert history.max_video_rounds == 32
    assert history.video_rounds_to_remove == 16
    for index in range(32):
        history.begin_user_turn("", video=(f"clip-{index}",))
        history.commit_turn(SILENT_TEXT)
    assert len(history.retained_videos()) == 32
    history.begin_user_turn("", video=("clip-32",))
    # Oldest 16 are gone before render. The prompt is those 16 plus this clip.
    assert history.pending_video == ("clip-32",)
    assert len(history.retained_videos()) == 16
    assert history.retained_videos()[0] == ("clip-16",)
    assert len(history.retained_videos()) + 1 == 17
    history.commit_turn(SILENT_TEXT)
    kept = history.retained_videos()
    assert len(kept) == 17
    assert kept[-1] == ("clip-32",)
    drop_session_history("hist-cap")


def test_stage1_video_limit_overrides_the_qwen_default() -> None:
    assert video_rounds_for_limit(None) == (32, 16)
    assert video_rounds_for_limit(0) == (32, 16)
    assert video_rounds_for_limit(8) == (8, 4)
    assert video_rounds_for_limit(32) == (32, 16)
    assert video_rounds_for_limit(45) == (45, 22)
    # vLLM returns 999 when the modality is unspecified; that is not a cap.
    assert video_rounds_for_limit(999) == (32, 16)


def test_ninth_clip_respects_configured_stage1_video_limit() -> None:
    drop_session_history("hist-limit8")
    history = get_or_create_session_history("hist-limit8")
    apply_stage1_video_limit(history, 8)
    assert history.max_video_rounds == 8
    assert history.video_rounds_to_remove == 4
    for index in range(8):
        history.begin_user_turn("", video=(f"clip-{index}",))
        history.commit_turn(SILENT_TEXT)
    assert len(history.retained_videos()) == 8
    history.begin_user_turn("", video=("clip-8",))
    assert history.pending_video == ("clip-8",)
    assert len(history.retained_videos()) + 1 <= 8
    assert history.retained_videos()[0] == ("clip-4",)
    drop_session_history("hist-limit8")


def test_configured_forty_five_is_the_stage1_cap() -> None:
    drop_session_history("hist-limit45")
    history = get_or_create_session_history("hist-limit45")
    apply_stage1_video_limit(history, 45)
    assert history.max_video_rounds == 45
    assert history.video_rounds_to_remove == 22
    for index in range(45):
        history.begin_user_turn("", video=(f"clip-{index}",))
        history.commit_turn(SILENT_TEXT)
    assert len(history.retained_videos()) == 45
    history.begin_user_turn("", video=("clip-45",))
    assert history.pending_video == ("clip-45",)
    assert len(history.retained_videos()) + 1 <= 45
    drop_session_history("hist-limit45")


@dataclass(frozen=True)
class _VideoLimitEntry:
    count: int | None


@dataclass(frozen=True)
class _FakeMultimodalConfig:
    video_limit: int | None = None
    limit_per_prompt: dict[str, _VideoLimitEntry] | None = None

    def get_limit_per_prompt(self, modality: str) -> int | None:
        return self.video_limit if modality == "video" else None


@dataclass(frozen=True)
class _FakeModelConfig:
    multimodal_config: _FakeMultimodalConfig
    name: str = ""


@dataclass(frozen=True)
class _FakeStageMetadata:
    custom_process_input_func: object
    stage_id: int = 1
    requires_multimodal_data: bool = True


@dataclass(frozen=True)
class _FakeVllmConfig:
    model_config: object


@dataclass(frozen=True)
class _FakeAsrOutput:
    text: str = ""
    token_ids: list[int] = field(default_factory=lambda: [1])


@dataclass(frozen=True)
class _FakeAsrSource:
    request_id: str
    outputs: list[_FakeAsrOutput]


def test_apply_stage1_video_limit_reads_target_model_config() -> None:
    drop_session_history("hist-cfg8")
    history = get_or_create_session_history("hist-cfg8")
    model_config = _FakeModelConfig(_FakeMultimodalConfig(video_limit=8))
    apply_stage1_video_limit(history, target_model_config=model_config)
    assert history.max_video_rounds == 8
    assert history.video_rounds_to_remove == 4
    drop_session_history("hist-cfg8")


def test_unspecified_vllm_sentinel_keeps_qwen_default() -> None:
    drop_session_history("hist-cfg999")
    history = get_or_create_session_history("hist-cfg999")
    model_config = _FakeModelConfig(_FakeMultimodalConfig(video_limit=999))
    apply_stage1_video_limit(history, target_model_config=model_config)
    assert history.max_video_rounds == 32
    assert history.video_rounds_to_remove == 16
    drop_session_history("hist-cfg999")


def test_explicit_limit_per_prompt_count_is_the_stage1_cap() -> None:
    drop_session_history("hist-cfg-entry45")
    history = get_or_create_session_history("hist-cfg-entry45")
    model_config = _FakeModelConfig(
        _FakeMultimodalConfig(
            video_limit=999,
            limit_per_prompt={"video": _VideoLimitEntry(count=45)},
        )
    )
    apply_stage1_video_limit(history, target_model_config=model_config)
    assert history.max_video_rounds == 45
    assert history.video_rounds_to_remove == 22
    drop_session_history("hist-cfg-entry45")


def test_asr2aura_requests_keyword_only_target_model_config() -> None:
    import inspect

    from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
    from vllm_omni.model_executor.stage_input_processors.aura_omni import asr2aura

    param = inspect.signature(asr2aura).parameters["target_model_config"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    seen: dict[str, object] = {}

    def spy(source_outputs, prompt=None, requires_multimodal_data=True, *, target_model_config=None):
        seen["config"] = target_model_config
        return []

    metadata = _FakeStageMetadata(custom_process_input_func=spy)
    vllm_config = _FakeVllmConfig(model_config=_FakeModelConfig(_FakeMultimodalConfig(), name="stage1"))
    StageEngineCoreClientBase._call_custom_process_input(metadata, vllm_config, [], None, None)
    assert seen["config"] is vllm_config.model_config


def test_asr2aura_applies_video_limit_from_target_model_config() -> None:
    from vllm_omni.model_executor.stage_input_processors.aura_omni import asr2aura

    drop_session_history("hist-disp-8")
    prompt = {
        "additional_information": {
            "aura_duplex": True,
            "session_id": "hist-disp-8",
            "is_speech": False,
        },
        "multi_modal_data": {"video": [("clip-0",)]},
    }
    model_config = _FakeModelConfig(_FakeMultimodalConfig(video_limit=8))
    source = _FakeAsrSource(request_id="r0", outputs=[_FakeAsrOutput()])
    asr2aura([source], prompt=[prompt], target_model_config=model_config)
    history = get_or_create_session_history("hist-disp-8")
    assert history.max_video_rounds == 8
    assert history.video_rounds_to_remove == 4
    drop_session_history("hist-disp-8")


def test_pipeline_declares_aura_duplex_plugin() -> None:
    from vllm_omni.model_executor.models.aura_omni.pipeline import AURA_OMNI_PIPELINE

    assert AURA_OMNI_PIPELINE.duplex_plugin == (
        "vllm_omni.model_executor.models.aura_omni.duplex.plugin.AuraDuplexPlugin"
    )


def test_project_output_uses_requested_format_and_chunk_duration() -> None:
    seen: dict[str, object] = {}

    def encode(audio: object, sample_rate: int, fmt: str, speed: float | None) -> str:
        seen["fmt"] = fmt
        seen["rate"] = sample_rate
        seen["speed"] = speed
        del audio
        return "AAAA"

    plane = AuraDataPlaneSession(encode)

    class _Output:
        request_id = "aura-turn"
        finished = False
        stage_id = 3
        multimodal_output = {"audio": np.zeros(4800, dtype=np.float32), "sr": 24000}

    events = list(plane.project_output(_Output(), context=AuraDataPlaneContext(response_format="pcm16", speed=1.0)))
    assert seen["fmt"] == "pcm16"
    assert events[0]["audio_format"] == "pcm16"
    assert events[0]["audio_duration_ms"] == 200
    assert events[0]["sample_rate_hz"] == 24000

    def encode_wav(audio: object, sample_rate: int, fmt: str, speed: float | None) -> str:
        del audio, sample_rate, speed
        assert fmt == "wav"
        return "V0FW"

    plane_wav = AuraDataPlaneSession(encode_wav)
    wav_events = list(plane_wav.project_output(_Output(), context=AuraDataPlaneContext(response_format="wav")))
    assert wav_events[0]["audio_format"] == "wav"


def test_instructions_update_replaces_effective_prompt() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    current = {"aura_system_prompt": "creation default", "instructions": "creation default"}
    updated = plugin.runtime_config_for_update(
        DuplexSessionConfig(model="aurateam/AURA", instructions="be brief"),
        current,
    )
    assert updated["aura_system_prompt"] == "be brief"
    assert updated["instructions"] == "be brief"
    kept = plugin.runtime_config_for_update(
        DuplexSessionConfig(
            model="aurateam/AURA",
            extra_body={"aura_system_prompt": "explicit"},
            instructions="ignored when explicit",
        ),
        updated,
    )
    assert kept["aura_system_prompt"] == "explicit"


def test_plan_partial_stage_output_hands_a_sentence_to_talker() -> None:
    def aura2tts() -> None:
        return None

    class _Pool:
        stage_client = SimpleNamespace(custom_process_input_func=aura2tts)

    orchestrator = SimpleNamespace(
        stage_pools={2: _Pool()},
        _stage_receives_async_chunks=lambda stage_id: False,
    )
    req_state = SimpleNamespace(
        session_owned=True,
        final_stage_id=3,
        request_id="req-1",
        prompt={"additional_information": {}},
        streaming=SimpleNamespace(bridge_states={}),
    )
    sentence = "这是一段用来直接测试句子级语音交接而且长度已经超过三十个字的内容。"
    output = SimpleNamespace(
        finished=False,
        request_id="req-1",
        outputs=[SimpleNamespace(cumulative_text=sentence)],
    )
    assert AuraDuplexPlugin(_encode_audio).plan_partial_stage_output(orchestrator, 1, 0, output, req_state) is None

    output.finished = True
    plan = AuraDuplexPlugin(_encode_audio).plan_partial_stage_output(orchestrator, 1, 0, output, req_state)

    assert plan is not None
    assert plan.close_only is False
    assert plan.is_final_update is True
    assert plan.output.text == sentence.strip()
    assert req_state.prompt["additional_information"]["aura_tts_partial"] is True
    assert AuraDuplexPlugin(_encode_audio).plan_partial_stage_output(orchestrator, 0, 0, output, req_state) is None


def _sentence_plan_fixture() -> tuple[SimpleNamespace, SimpleNamespace]:
    def aura2tts() -> None:
        return None

    class _Pool:
        stage_client = SimpleNamespace(custom_process_input_func=aura2tts)

    orchestrator = SimpleNamespace(
        stage_pools={2: _Pool()},
        _stage_receives_async_chunks=lambda stage_id: False,
    )
    req_state = SimpleNamespace(
        session_owned=True,
        final_stage_id=3,
        request_id="req-1",
        prompt={"additional_information": {}},
        streaming=SimpleNamespace(bridge_states={}),
    )
    return orchestrator, req_state


def _stage1_output(text: str, *, finished: bool) -> SimpleNamespace:
    return SimpleNamespace(
        finished=finished,
        request_id="req-1",
        outputs=[SimpleNamespace(cumulative_text=text)],
    )


def test_multi_sentence_utterance_is_one_submit_when_stage1_finishes() -> None:
    """CustomVoice bakes the first prefill's text and then ends.

    Handing the first clause off early left the rest out of that prefill, so
    playback stopped at the first comma. Wait for the whole utterance and
    submit it once, the same way a single finished sentence already works.
    """
    orchestrator, req_state = _sentence_plan_fixture()
    plugin = AuraDuplexPlugin(_encode_audio)
    first = "我看到你身后是一个很明亮的办公室环境，天花板上能看到白色的管道和通风口，"
    full = first + "远处还有办公桌和绿植。"
    opened = plugin.plan_partial_stage_output(orchestrator, 1, 0, _stage1_output(first, finished=False), req_state)
    assert opened is None

    tail = plugin.plan_partial_stage_output(orchestrator, 1, 0, _stage1_output(full, finished=True), req_state)
    assert tail is not None
    assert tail.close_only is False
    assert tail.queue_close_after is False
    assert tail.is_final_update is True
    assert tail.output.text == full
    assert plugin.partial_stage_followup(tail, req_state) is None


def test_single_finished_sentence_is_one_non_resumable_submit() -> None:
    orchestrator, req_state = _sentence_plan_fixture()
    plugin = AuraDuplexPlugin(_encode_audio)
    sentence = "你好，我看到一个戴眼镜、穿黑T恤的男生正对着镜头说话呢。"
    plan = plugin.plan_partial_stage_output(orchestrator, 1, 0, _stage1_output(sentence, finished=True), req_state)
    assert plan is not None
    assert plan.queue_close_after is False
    assert plan.is_final_update is True
    assert plan.close_only is False
    assert plugin.partial_stage_followup(plan, req_state) is None


def test_one_sentence_still_submits_once_at_stage1_finish() -> None:
    orchestrator, req_state = _sentence_plan_fixture()
    plugin = AuraDuplexPlugin(_encode_audio)
    sentence = "我看到外面的天空呈现出灰蒙蒙的色调，光线比较昏暗，没有阳光直射，看起来像是阴天或者有雾霾。"
    opened = plugin.plan_partial_stage_output(orchestrator, 1, 0, _stage1_output(sentence, finished=False), req_state)
    assert opened is None

    finished = plugin.plan_partial_stage_output(orchestrator, 1, 0, _stage1_output(sentence, finished=True), req_state)
    assert finished is not None
    assert finished.close_only is False
    assert finished.queue_close_after is False
    assert finished.is_final_update is True
    assert finished.output.text == sentence
    assert plugin.partial_stage_followup(finished, req_state) is None


def test_aura_draining_stages_are_declared_by_the_plugin() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    assert plugin.draining_stage_ids(stage_count=4) == frozenset({2, 3})
    assert plugin.draining_stage_ids(stage_count=2) == frozenset()


def test_spoken_stage0_text_is_the_user_transcript() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    output = SimpleNamespace(
        finished=True,
        outputs=[
            SimpleNamespace(text="language Chinese<asr_text>你好", cumulative_text="language Chinese<asr_text>你好")
        ],
    )
    prompt = {"additional_information": {"is_speech": True}}
    assert plugin.user_transcript(stage_id=0, output=output, prompt=prompt, finished=True) == "你好"


def test_vision_follow_stage0_text_is_not_shown_as_user_speech() -> None:
    plugin = AuraDuplexPlugin(_encode_audio)
    output = SimpleNamespace(finished=True, text="嗯")
    prompt = {"additional_information": {"is_speech": False}}
    assert plugin.user_transcript(stage_id=0, output=output, prompt=prompt, finished=True) is None
    assert plugin.user_transcript(stage_id=1, output=output, prompt=prompt, finished=True) is None
    assert plugin.user_transcript(stage_id=0, output=output, prompt=prompt, finished=False) is None
