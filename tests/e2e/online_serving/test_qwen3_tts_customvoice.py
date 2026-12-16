# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
E2E Online tests for Qwen3-TTS model with text input and audio output.

These tests verify the /v1/audio/speech endpoint works correctly with
actual model inference, not mocks.
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import io
import json
from collections.abc import Generator
from typing import Any

import msgspec
import pytest
import requests
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from tests.helpers.assertions import assert_audio_speech_response
from tests.helpers.client import OmniResponse
from tests.helpers.mark import hardware_test
from tests.helpers.media import concat_audio
from tests.helpers.runtime import OmniServer, OmniServerParams
from tests.helpers.stage_config import (
    get_deploy_config_path,
    get_deploy_config_stage,
    modify_stage_config,
    stage_config_path_for_run_level,
)
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_run import decode_output, decode_stage_input, encode_payload
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.tts_adapters.base import conditioning_cache_salt
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder
from vllm_omni.platforms import current_omni_platform
from vllm_omni.watermarking import AudioSealWatermarker, AudioTensor
from vllm_omni.watermarking.metrics import WatermarkStatus

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

_DEFAULT_STAGE_CONFIG = get_deploy_config_path("qwen3_tts.yaml")
_STAGE_CONFIG = modify_stage_config(
    _DEFAULT_STAGE_CONFIG,
    updates={"stages": {0: {"default_sampling_params.max_tokens": 500}}},
)


def get_prompt(prompt_type="text"):
    """Text prompt for text-to-audio tests (same as test_qwen3_omni - beijing test case)."""
    prompts = {
        "text": "Beijing, China's capital, blends ancient wonders like the Great Wall with modern marvels. This vibrant metropolis offers rich culture, delicious Peking duck, and endless exploration opportunities.",
    }
    return prompts.get(prompt_type, prompts["text"])


# ``core_model`` runs load random weights (``load_format: dummy``), which do
# not emit codec EOS reliably. Without an explicit budget those requests run to
# the server's text-derived ceiling, which rejects the incomplete audio. Give
# them a fixed caller budget; ``advanced_model`` runs keep the derived budget
# and must end on a real EOS.
_DUMMY_WEIGHTS_MAX_NEW_TOKENS = 64


def codec_budget(run_level: str) -> dict[str, int]:
    """Explicit ``max_new_tokens`` for dummy-weight runs, none for real weights."""
    return {"max_new_tokens": _DUMMY_WEIGHTS_MAX_NEW_TOKENS} if run_level == "core_model" else {}


def get_max_batch_size(size_type="few"):
    """Batch size for concurrent requests (same as test_qwen3_omni)."""
    batch_sizes = {"few": 5, "medium": 100, "large": 256}
    return batch_sizes.get(size_type, 5)


# For now, we only test watermarking on CUDA, and add it to the server args
# to avoid multiple server starts. Note that every speech request opts out
# of watermarking except the watermarking test.
WATERMARK_SERVER_ARGS = (
    ["--watermark-config", '{"modalities":{"audio":{"algorithm":"audioseal"}}}']
    if current_omni_platform.is_cuda()
    else []
)
tts_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=_STAGE_CONFIG,
            server_args=["--trust-remote-code", *WATERMARK_SERVER_ARGS],
        ),
        id="async_chunk",
    )
]


def _speech_request(request: dict[str, Any]) -> dict[str, Any]:
    """Build a speech request, which opts out of watermarking unless the request sets it."""
    return {"watermarking": False, **request}


@pytest.fixture(scope="module")
def audio_watermarker() -> Generator[AudioSealWatermarker, None, None]:
    """Reuse the AudioSeal models across streaming modes."""
    watermarker = AudioSealWatermarker()
    yield watermarker
    watermarker.close()


# /v1/run rejects async_chunk, so run requests need a server without it.
run_server_params = [
    OmniServerParams(
        model=MODEL,
        stage_config_path=_STAGE_CONFIG,
        server_args=["--trust-remote-code", "--no-async-chunk"],
        env_dict={"VLLM_OMNI_ENABLE_RUN_ENDPOINT": "1"},
    )
]


def _single_stage_server(stage_id: int, run_level: str) -> OmniServer:
    """Start a /v1/run server that runs only one stage, with no master."""
    (params,) = run_server_params
    deploy_config = stage_config_path_for_run_level(params.stage_config_path, run_level)
    base_args = params.server_args if params.server_args is not None else []
    serve_args = [*base_args, "--deploy-config", deploy_config, "--stage-id", str(stage_id)]
    return OmniServer(MODEL, serve_args, env_dict=params.env_dict)


# Exercise the throughput path in the existing L4 lane with smaller capacities.
# The production H200 profile retains its own admission and graph buckets.
_FAST_PATH_STAGE_CONFIG = modify_stage_config(
    get_deploy_config_path("qwen3_tts_high_concurrency_single_gpu.yaml"),
    updates={
        # The temporary overlay lives outside deploy/, so anchor its parent.
        "base_config": get_deploy_config_path("qwen3_tts_high_concurrency_b2.yaml"),
        "cuda_mps": False,
        "connectors.connector_of_shared_memory.extra.decode_batch_max_size": 2,
        "connectors.connector_of_shared_memory.extra.decode_cudagraph_batch_sizes": [1, 2],
        "stages": {
            0: {
                "max_num_seqs": 4,
                "max_num_batched_tokens": 128,
                "compilation_config.cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128],
                "compilation_config.max_cudagraph_capture_size": 128,
            },
            1: {"max_num_seqs": 4},
        },
    },
)


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [OmniServerParams(model=MODEL, stage_config_path=_FAST_PATH_STAGE_CONFIG, server_args=["--trust-remote-code"])],
    indirect=True,
)
def test_cached_predictor_streaming_audio(omni_server, online_client, run_level) -> None:
    """Cover the optimized predictor, first audio and codec path with real weights at L3."""
    online_client.send_audio_speech_request(
        _speech_request(
            {
                "model": omni_server.model,
                "input": "The quick brown fox jumps over the lazy dog.",
                "stream": True,
                "stream_format": "audio",
                "response_format": "wav",
                "task_type": "CustomVoice",
                "voice": "vivian",
                "transcript_escalation_model": "large-v3",
                **codec_budget(run_level),
            }
        ),
        request_num=4,
    )


# These four cases must stay adjacent and share one module-scoped OmniServer.
@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_default_cuda_graph_startup(omni_server) -> None:
    """Verify both stages start with the shipped CUDA Graph configuration.

    The fixture reaching this test is the smoke assertion: it waits for the
    server to become ready after both stages finish model initialization and
    CUDA Graph capture. The regression covered here exited during stage 1
    capture, before fixture setup could complete.
    """
    for stage_id in (0, 1):
        stage = get_deploy_config_stage("qwen3_tts.yaml", stage_id=stage_id)
        assert stage.get("enforce_eager", False) is False

    assert omni_server.proc is not None
    assert omni_server.proc.poll() is None


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_001(omni_server, online_client, run_level) -> None:
    """
    Test text input processing and audio output via OpenAI API.
    Deploy Setting: default yaml
    Input Modal: text
    Output Modal: audio
    Input Setting: stream=False
    Datasets: few requests
    """
    request_config = _speech_request(
        {
            "model": omni_server.model,
            "input": get_prompt(),
            "stream": False,
            "response_format": "wav",
            "task_type": "CustomVoice",
            "voice": "vivian",
            **codec_budget(run_level),
        }
    )

    online_client.send_audio_speech_request(request_config, request_num=get_max_batch_size())


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_002(omni_server, online_client, run_level) -> None:
    """
    Test text input processing and audio output via OpenAI API.
    Deploy Setting: default yaml
    Input Modal: text
    Output Modal: audio
    Input Setting: stream=True
    Datasets: single request
    """
    request_config = _speech_request(
        {
            "model": omni_server.model,
            "input": get_prompt(),
            "stream": True,
            "stream_format": "audio",
            "response_format": "wav",
            "task_type": "CustomVoice",
            "voice": "vivian",
            **codec_budget(run_level),
        }
    )

    online_client.send_audio_speech_request(request_config)


@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
@pytest.mark.parametrize("stream", [False, True], ids=["without stream", "with stream"])
@pytest.mark.parametrize("watermarking", [True, False], ids=["watermarked", "opted out"])
def test_tts_audio_watermarking(
    omni_server,
    online_client,
    audio_watermarker: AudioSealWatermarker,
    stream: bool,
    watermarking: bool,
) -> None:
    """Ensure TTS audio is watermarked and counted unless the request opts out, with and without streaming."""
    request_config = _speech_request(
        {
            "model": omni_server.model,
            "input": "The quick brown fox jumps over the lazy dog.",
            "response_format": "wav",
            "task_type": "CustomVoice",
            "voice": "vivian",
            "stream": stream,
            "watermarking": watermarking,
            # Skip transcript check since we only care that watermark runs and is counted here
            "transcript_expected_text": None,
        }
    )
    if stream:
        request_config["stream_format"] = "audio"
    # Watermarking metrics are created at startup time, so are available regardless of test order
    counts_before = online_client.get_watermark_request_counts("audio")
    assert counts_before.keys() == {status.value for status in WatermarkStatus}
    # Ensure that the appropriate status is incremented
    status = "watermarked" if watermarking else "not_watermarked"
    expected_counts = counts_before | {status: counts_before[status] + 1}

    (response,) = online_client.send_audio_speech_request(request_config)
    assert response.audio_bytes is not None
    audio_np, sample_rate = sf.read(io.BytesIO(response.audio_bytes), dtype="float32")

    wrapped_tensor = AudioTensor(torch.from_numpy(audio_np), sample_rate)
    assert audio_watermarker.is_watermarked(wrapped_tensor) is watermarking
    assert online_client.get_watermark_request_counts("audio") == expected_counts


### Tests for /v1/run
def _stage0_input(text: str, speaker: str) -> dict:
    """Build the talker's input as the speech endpoint does."""
    tts_params = {"text": [text], "task_type": ["CustomVoice"], "language": ["Auto"], "speaker": [speaker]}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, padding_side="left")
    with open(hf_hub_download(MODEL, "config.json")) as f:
        talker_config = json.load(f)["talker_config"]
    prompt_len = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
        additional_information=tts_params,
        task_type="CustomVoice",
        tokenize_prompt=lambda prompt: tokenizer(prompt, padding=False)["input_ids"],
        codec_language_id=talker_config.get("codec_language_id"),
        spk_is_dialect=talker_config.get("spk_is_dialect"),
    )
    cache_salt = conditioning_cache_salt(OpenAICreateSpeechRequest(input=text, voice=speaker), tts_params)
    return {"prompt_token_ids": [1] * prompt_len, "additional_information": tts_params, "cache_salt": cache_salt}


def _output_to_wav(output: str) -> bytes:
    """Decode a /v1/run final output into WAV bytes."""
    audio_output, audio_key = OmniOpenAIServingSpeech._extract_audio_output(decode_output(output))
    wav = io.BytesIO()
    sf.write(wav, concat_audio(audio_output[audio_key]), int(audio_output["sr"]), format="WAV")
    return wav.getvalue()


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", run_server_params, indirect=True)
def test_run_stage_chain_returns_speech(omni_server, run_level: str) -> None:
    """Ensure calling /v1/run once per stage, posting each response as the next request, returns the speech."""
    request_config = {"input": get_prompt(), "voice": "vivian", "response_format": "wav"}
    url = f"http://{omni_server.host}:{omni_server.port}/v1/run"

    first = requests.post(
        url, json={"stage_input": _stage0_input(request_config["input"], request_config["voice"])}, timeout=300
    )
    first.raise_for_status()
    next_request = first.json()
    assert next_request["stage_id"] == 1

    final = requests.post(url, json=next_request, timeout=300)
    final.raise_for_status()
    response = OmniResponse(success=True, audio_bytes=_output_to_wav(final.json()["output"]), audio_format="audio/wav")
    assert_audio_speech_response(response, request_config, run_level)


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_run_stage_chain_across_single_stage_servers(run_level: str) -> None:
    """Ensure servers that each run one stage chain /v1/run calls into the speech."""
    request_config = {"input": get_prompt(), "voice": "vivian", "response_format": "wav"}
    # NOTE: Start the servers one at a time to avoid waiting for the other server's GPU memory to clear.
    with _single_stage_server(0, run_level) as talker:
        first = requests.post(
            f"http://{talker.host}:{talker.port}/v1/run",
            json={"stage_input": _stage0_input(request_config["input"], request_config["voice"])},
            timeout=300,
        )
        first.raise_for_status()
    next_request = first.json()
    assert next_request["stage_id"] == 1

    with _single_stage_server(1, run_level) as code2wav:
        final = requests.post(f"http://{code2wav.host}:{code2wav.port}/v1/run", json=next_request, timeout=300)
        final.raise_for_status()
    response = OmniResponse(success=True, audio_bytes=_output_to_wav(final.json()["output"]), audio_format="audio/wav")
    assert_audio_speech_response(response, request_config, run_level)


@pytest.mark.core_model
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", run_server_params, indirect=True)
@pytest.mark.parametrize(
    "edit",
    [{"requests": []}, {"submit_kwargs": {"unknown": True}}],
)
def test_run_rejects_edited_stage_input_and_keeps_serving(omni_server, edit: dict[str, object]) -> None:
    """Ensure a client-edited stage_input fails only that request, and the server keeps serving /v1/run."""
    url = f"http://{omni_server.host}:{omni_server.port}/v1/run"
    first = requests.post(
        url,
        json={
            "stage_input": _stage0_input(get_prompt(), "vivian"),
            "sampling_params": [{"max_tokens": _DUMMY_WEIGHTS_MAX_NEW_TOKENS}],
        },
        timeout=300,
    )
    first.raise_for_status()
    next_request = first.json()
    # Both Qwen3-TTS stages (talker, code2wav) are LLM stages.
    stage_input = decode_stage_input(next_request["stage_input"], ["llm", "llm"])

    edited = requests.post(
        url,
        json={"stage_id": 1, "stage_input": encode_payload(msgspec.structs.replace(stage_input, **edit))},
        timeout=60,
    )

    assert edited.status_code == 400
    requests.post(url, json=next_request, timeout=300).raise_for_status()
