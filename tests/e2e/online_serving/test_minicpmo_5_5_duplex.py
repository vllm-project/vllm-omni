# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Realtime duplex speech on CUDA and Thinker-only duplex on Ascend NPU for MiniCPM-o 5.5."""

import argparse
import asyncio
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
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = pytest.mark.omni

_SPEAK_AFTER_5S = {"force_listen_count": 5, "ls_speak_threshold": 0.0}

# CUDA Ready uses the default checkpoint-discovered minicpmo_5_5.yaml duplex
# profile (TP1 Thinker on GPU 0, Talker + vocoder on GPU 1, 16 sessions).
_SERVER = OmniServerParams(
    model="openbmb/MiniCPM-o-5_5",
    server_args=["--trust-remote-code"],
    stage_init_timeout=1800,
    init_timeout=1800,
)

# Merge covers the explicit TP2 speech profile with the same two-GPU budget.
_TP2_SERVER = _SERVER._replace(stage_config_path=get_deploy_config_path("minicpmo_5_5_audio.yaml"))

# Ascend CI does not bundle an NPU port of minicpmo-utils's causal StepAudio2
# decoder, so NPU duplex exercises the Thinker-only realtime pipeline.
_NPU_THINKER_SERVER = OmniServerParams(
    model="openbmb/MiniCPM-o-5_5",
    stage_config_path=get_deploy_config_path("ci/minicpmo_5_5_duplex_thinker_npu.yaml"),
    server_args=["--trust-remote-code"],
    stage_init_timeout=1800,
    init_timeout=1800,
)


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
def test_duplex_concurrent_speech_and_resume(omni_server, tmp_path: Path) -> None:
    args = multi_session_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=None,
        output_dir=tmp_path,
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


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_TP2_SERVER], indirect=True)
def test_duplex_video_and_speech(omni_server, tmp_path: Path) -> None:
    args = demo_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=None,
        output_dir=tmp_path,
    )
    args.session_extra_body = _SPEAK_AFTER_5S
    args.omit_transcript_hints = True
    args.turns = 2
    args.turn_duration_ms = [0, 1000]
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
@pytest.mark.parametrize("omni_server", [_TP2_SERVER], indirect=True)
@pytest.mark.parametrize("tools", [False, True])
def test_duplex_cancel_and_reply(omni_server, tools: bool) -> None:
    _run_cancel_probe(omni_server, tools)


@pytest.mark.skip(reason="Pending openbmb/MiniCPM-o-5_5 checkpoint cache on Ascend A3/A5 CI runners.")
@hardware_test(res={"npu": "A3"}, num_cards=2)
@hardware_test(res={"npu": "A5"}, num_cards=2)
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
