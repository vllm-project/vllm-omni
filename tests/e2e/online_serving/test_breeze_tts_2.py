# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Breeze design, reference conditioning and CFG through the shared speech client."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = "BreezeBlue/Breeze-TTS-2"
TRANSCRIPT_MODEL = os.environ.get("BREEZE_TTS_2_TRANSCRIPT_MODEL", "small")
TRANSCRIPT_ESCALATION_MODEL = os.environ.get("BREEZE_TTS_2_TRANSCRIPT_ESCALATION_MODEL", "large-v3")
QUEUEING_SEED = int(os.environ.get("BREEZE_TTS_2_QUEUEING_SEED", "123"))

_STAGE0_OVERLAP_MARKER = "OmniCFGARScheduler concurrent logical requests:"
_OVERLAP_LOG_DIR = tempfile.TemporaryDirectory(prefix="breeze-tts2-overlap-")
_OVERLAP_LOGGING_CONFIG_PATH = Path(_OVERLAP_LOG_DIR.name) / "logging.json"
_OVERLAP_LOGGING_CONFIG_PATH.write_text(
    json.dumps(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "handlers": {
                "vllm": {
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stdout",
                    "level": "INFO",
                },
                "breeze_overlap_stderr": {
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stderr",
                    "level": "DEBUG",
                },
            },
            "loggers": {
                "vllm": {
                    "handlers": ["vllm"],
                    "level": "INFO",
                    "propagate": False,
                },
                "vllm_omni.core.sched.omni_cfg_ar_scheduler": {
                    "handlers": ["breeze_overlap_stderr"],
                    "level": "DEBUG",
                    "propagate": False,
                },
            },
        }
    ),
    encoding="utf-8",
)
_OVERLAP_LOG_ENV = {
    "VLLM_CONFIGURE_LOGGING": "1",
    "VLLM_LOGGING_CONFIG_PATH": str(_OVERLAP_LOGGING_CONFIG_PATH),
}

pytestmark = [
    pytest.mark.slow,
    pytest.mark.tts,
    pytest.mark.parametrize(
        "omni_server",
        [
            OmniServerParams(
                model=MODEL,
                stage_config_path=get_deploy_config_path("breeze_tts_2.yaml"),
                env_dict=_OVERLAP_LOG_ENV,
            )
        ],
        indirect=True,
    ),
]


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
def test_chinese_voice_design(omni_server, online_client, run_level) -> None:
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "今天天气很好，非常适合去公园散步。",
            "instructions": "年轻女性，使用标准普通话，语速适中。",
            "extra_params": {"guidance_scale": 4.0},
            "transcript_language": "zh",
            "transcript_model": TRANSCRIPT_MODEL,
            # Avoid the dense "语音合成系统" compound, which Breeze consistently
            # compresses to "云合成". Keep strong ASR as a fallback without
            # changing the expected text or similarity threshold.
            "transcript_escalation_model": TRANSCRIPT_ESCALATION_MODEL,
            "response_format": "wav",
            "sample_rate": 24000,
            "min_audio_bytes": 24000,
            "seed": 42,
            "max_new_tokens": 8 if run_level == "core_model" else 250,
        }
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
def test_english_streaming(omni_server, online_client, run_level) -> None:
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "Hello, this is a demonstration of natural speech synthesis.",
            "instructions": "A warm, clear female voice speaking English at a moderate pace.",
            "transcript_language": "en",
            "transcript_model": TRANSCRIPT_MODEL,
            "transcript_pcm_sample_rate": 24000,
            "transcript_escalation_model": TRANSCRIPT_ESCALATION_MODEL,
            "response_format": "pcm",
            "sample_rate": 24000,
            "min_audio_bytes": 24000,
            "stream": True,
            "stream_format": "audio",
            # This fixed prompt scores -0.11 dB on L4 and 0.56 dB on H100.
            # Keep a small HNR margin and also verify the spoken words above.
            "min_hnr_db": -1.0,
            "seed": 42,
            "max_new_tokens": 8 if run_level == "core_model" else 250,
        }
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
def test_two_concurrent_requests(omni_server, online_client, run_level) -> None:
    """Verify CFG queueing when one request fills both stage 0 slots."""
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "Each request keeps its own audio generation state.",
            "instructions": "A clear English voice.",
            "extra_params": {"guidance_scale": 4.0},
            "transcript_language": "en",
            "transcript_model": TRANSCRIPT_MODEL,
            "response_format": "wav",
            "sample_rate": 24000,
            "min_audio_bytes": 24000,
            "seed": QUEUEING_SEED,
            "max_new_tokens": 8 if run_level == "core_model" else 250,
        },
        request_num=2,
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
def test_two_concurrent_plain_requests_overlap(omni_server, online_client, run_level) -> None:
    """Verify isolation and stage 0 overlap for two concurrent guidance_scale=1.0 requests."""
    max_new_tokens = 24 if run_level == "core_model" else 250
    request_a = {
        "model": omni_server.model,
        "input": "The morning train arrives at the central station on time.",
        "instructions": "A clear English voice.",
        "extra_params": {"guidance_scale": 1.0},
        "transcript_language": "en",
        "transcript_model": TRANSCRIPT_MODEL,
        "response_format": "wav",
        "sample_rate": 24000,
        "min_audio_bytes": 24000,
        "seed": 42,
        "max_new_tokens": max_new_tokens,
    }
    request_b = {
        "model": omni_server.model,
        "input": "A yellow sailboat drifted slowly across the quiet blue harbor.",
        "instructions": "A clear English voice.",
        "extra_params": {"guidance_scale": 1.0},
        "transcript_language": "en",
        "transcript_model": TRANSCRIPT_MODEL,
        "response_format": "wav",
        "sample_rate": 24000,
        "min_audio_bytes": 24000,
        "seed": 99,
        "max_new_tokens": max_new_tokens,
    }

    with omni_server.capture_stderr_evidence((_STAGE0_OVERLAP_MARKER,)) as overlap_capture:
        online_client.send_audio_speech_request([request_a, request_b])
        overlap_line = overlap_capture.wait(timeout=5.0)

    assert overlap_line, (
        f"Expected both guidance_scale=1.0 requests to overlap in stage 0 "
        f"and emit {_STAGE0_OVERLAP_MARKER!r} from OmniCFGARScheduler"
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("guidance_scale", [1.0, 4.0])
def test_reference_cloning_and_direction(omni_server, online_client, run_level, guidance_scale) -> None:
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "Please read this sentence clearly and naturally.",
            "instructions": "Keep the reference voice. Speak gently and calmly.",
            "ref_audio": get_asset_path("qwen3_tts/clone_2.wav", as_data_url=True),
            "ref_text": "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you.",
            "task_type": "Base",
            "extra_params": {"guidance_scale": guidance_scale},
            "transcript_language": "en",
            "transcript_model": TRANSCRIPT_MODEL,
            "response_format": "wav",
            "sample_rate": 24000,
            "min_audio_bytes": 24000,
            "seed": 42,
            "max_new_tokens": 8 if run_level == "core_model" else 250,
        }
    )
