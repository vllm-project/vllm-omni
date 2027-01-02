# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 realtime duplex speech and Thinker-only tests."""

import argparse
import asyncio
import os
import wave
from pathlib import Path

import pytest

from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import (
    demo_args,
    duplex_camera_frames,
    multi_session_args,
    realtime_url,
    validated_input_wav,
    validated_soft_interrupt_wav,
)
from tests.e2e.online_serving.helpers.minicpmo_realtime_duplex_scenarios import run_demo
from tests.e2e.online_serving.run_minicpmo_5_5_cancel import probe
from tests.e2e.online_serving.run_minicpmo_realtime_duplex_multi_session import run_multi_session
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import minicpmo_5_5_deploy

pytestmark = pytest.mark.omni

_SPEAK_AFTER_5S = {"force_listen_count": 5, "ls_speak_threshold": 0.0}

_SERVER = OmniServerParams(
    model="openbmb/MiniCPM-o-5_5",
    env_dict={"VLLM_OMNI_MINICPMO_5_5_SESSION_MODE": "duplex"},
    server_args=["--trust-remote-code"],
    stage_init_timeout=1800,
    init_timeout=1800,
)

_NPU_THINKER_SERVER = _SERVER._replace(
    env_dict={"VLLM_OMNI_MINICPMO_5_5_SESSION_MODE": "thinker"},
    stage_config_path=minicpmo_5_5_deploy(
        "thinker", updates={"duplex_session.max_sessions": 2, "stages": {0: {"max_num_seqs": 2}}}
    ),
)

_NPU_SPEECH_MODEL = os.environ.get("MINICPMO_5_5_NPU_SPEECH_MODEL")
_NPU_SPEECH_SERVER = _SERVER._replace(
    model=_NPU_SPEECH_MODEL or _SERVER.model,
    stage_config_path=str(Path(__file__).resolve().parents[3] / "recipes/OpenBMB/MiniCPM-o-5_5-910C-duplex-graph.yaml"),
)


def _run_concurrent_speech(omni_server, output_dir: Path) -> None:
    args = multi_session_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=None,
        output_dir=output_dir,
        response_required=True,
    )
    args.session_extra_body = _SPEAK_AFTER_5S
    args.synchronized_start = True
    args.turn_duration_ms = [0]
    result = asyncio.run(run_multi_session(args))
    assert result["ok"], result
    for action in ("resume", "takeover"):
        outcome = result[action]
        assert isinstance(outcome, dict) and outcome["ok"]
    sessions = result["sessions"]
    assert isinstance(sessions, list) and len(sessions) == 2
    for session in sessions:
        assert session["audio_delta_count"] > 0
        assert session["done_count"] == 1
        assert session["all_audio_responses_have_transcript"]


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
def test_duplex_concurrent_speech_and_resume(omni_server, tmp_path: Path) -> None:
    _run_concurrent_speech(omni_server, tmp_path)


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
def test_duplex_video_and_speech(omni_server, tmp_path: Path) -> None:
    args = demo_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=None,
        output_dir=tmp_path,
    )
    args.session_extra_body = {"ls_speak_threshold": 0.0}
    args.turn_force_listen_ms = 5000
    args.omit_transcript_hints = True
    args.turns = 2
    args.turn_duration_ms = [0] * args.turns
    args.video_frames_b64 = duplex_camera_frames(seconds=5, cache_dir=tmp_path / "camera")
    result = asyncio.run(run_demo(args))
    assert result["ok"], result
    assert result["video_frame_count"] == len(args.video_frames_b64)
    assert result["done_count"] == 2
    audio_deltas = result["audio_delta_count"]
    assert isinstance(audio_deltas, int) and audio_deltas > 0
    assert result["all_audio_responses_have_transcript"]


def _run_cancel_probe(
    omni_server,
    tools: bool,
    *,
    modalities: tuple[str, ...] = ("text", "audio"),
) -> None:
    args = argparse.Namespace(
        url=realtime_url(omni_server),
        model=omni_server.model,
        question_wav=validated_input_wav(),
        interrupt_wav=validated_soft_interrupt_wav(),
    )
    asyncio.run(asyncio.wait_for(probe(args, tools, modalities=modalities), timeout=120))


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
@pytest.mark.parametrize("tools", [False, True])
def test_duplex_cancel_and_reply(omni_server, tools: bool) -> None:
    _run_cancel_probe(omni_server, tools)


@hardware_test(res={"npu": "A3"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_NPU_THINKER_SERVER], indirect=True)
@pytest.mark.parametrize(
    "tools",
    [
        pytest.param(False, marks=[pytest.mark.core_model, pytest.mark.advanced_model], id="no_tools"),
        pytest.param(True, marks=[pytest.mark.advanced_model], id="tools"),
    ],
)
def test_duplex_thinker_cancel_and_reply_npu(omni_server, tools: bool) -> None:
    _run_cancel_probe(omni_server, tools, modalities=("text",))


@pytest.mark.core_model
@pytest.mark.advanced_model
@hardware_test(res={"npu": "A3"}, num_cards=2)
@pytest.mark.skipif(not _NPU_SPEECH_MODEL, reason="Set MINICPMO_5_5_NPU_SPEECH_MODEL with NPU StepAudio2 installed")
@pytest.mark.parametrize("omni_server", [_NPU_SPEECH_SERVER], indirect=True)
def test_duplex_speech_npu(omni_server, tmp_path: Path) -> None:
    _run_concurrent_speech(omni_server, tmp_path)
    for index in range(2):
        with wave.open(str(tmp_path / f"session_{index:02d}" / "joined_audio_deltas.wav"), "rb") as audio:
            assert audio.getframerate() == 24_000
            assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
            assert any(audio.readframes(audio.getnframes()))
    _run_cancel_probe(omni_server, tools=False)
