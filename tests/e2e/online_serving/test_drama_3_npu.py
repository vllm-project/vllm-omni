# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU streaming and cancellation regressions for Drama-3."""

import io
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
import requests
import soundfile as sf
from prometheus_client.parser import text_string_to_metric_families

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.platforms import current_omni_platform

MODEL = "fishaudio/drama-3"
# The DAC codec decodes at 44.1 kHz; raw PCM carries no header.
SAMPLE_RATE = 44100
MAX_CONCURRENT = 4
HOP = 2048
DAC_REQUEST_TIMEOUT_S = 900
LONG_TEXT = " ".join(
    [
        "The weather is pleasant today, and the warm sunlight makes the garden feel peaceful. "
        "We will take a walk after breakfast and talk about our plans for the coming week."
    ]
    * 24
)

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.tts,
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="Requires Ascend NPU"),
]

_PROMPTS = (
    "The weather is nice today, perfect for a walk in the park.",
    "The quarterly report is due on Thursday, so please finish it by noon.",
)

npu_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("fish_omni.yaml"),
            env_dict={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
            stage_init_timeout=900,
        ),
        id="drama_3_npu",
    )
]


def _payload(model: str, text: str, *, stream: bool) -> dict:
    return {
        "model": model,
        "input": text,
        "max_new_tokens": 320,
        "response_format": "pcm" if stream else "wav",
        "stream": stream,
        **({"stream_format": "audio"} if stream else {}),
    }


def _assert_samples(samples: np.ndarray) -> None:
    assert samples.ndim == 1 and samples.size >= HOP
    assert samples.size % HOP == 0, "DAC output ended on a partial codec frame"
    assert np.isfinite(samples).all()
    assert np.max(np.abs(samples)) > 0, "DAC returned only silence"


def _request_counts(base_url: str, model: str) -> dict[str, float]:
    names = {"vllm_omni:num_requests_running": "running", "vllm_omni:num_requests_waiting": "waiting"}
    counts = {"aborted": 0.0}
    response = requests.get(f"{base_url}/metrics", timeout=10)
    response.raise_for_status()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.labels.get("model_name") != model:
                continue
            if sample.name in names:
                key = names[sample.name]
                counts[key] = counts.get(key, 0.0) + sample.value
            elif sample.name == "vllm_omni:requests_failed_total" and sample.labels.get("reason") in {
                "client_abort",
                "client_disconnect",
            }:
                counts["aborted"] += sample.value
    assert {"running", "waiting"} <= counts.keys(), f"Missing request gauges for {model}: {counts}"
    return counts


def _wait_for_idle(base_url: str, model: str, *, min_aborted: float = 0, timeout: float = 120) -> dict[str, float]:
    counts: dict[str, float] = {}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        counts = _request_counts(base_url, model)
        if counts["running"] == 0 and counts["waiting"] == 0 and counts["aborted"] >= min_aborted:
            return counts
        time.sleep(0.1)
    raise AssertionError(f"Expected 0 running, 0 waiting and >= {min_aborted} client aborts for {model}: {counts}")


@hardware_test(res={"npu": "A3"}, num_cards=2)
@pytest.mark.parametrize("omni_server", npu_server_params, indirect=True)
def test_fish_dac_streaming_windows(omni_server):
    base_url = f"http://{omni_server.host}:{omni_server.port}"
    url = f"{base_url}/v1/audio/speech"
    # This bounded generation checks window coverage, not a full-text transcript.
    with requests.post(
        url,
        json={**_payload(omni_server.model, LONG_TEXT, stream=True), "seed": 42},
        stream=True,
        timeout=DAC_REQUEST_TIMEOUT_S,
    ) as response:
        response.raise_for_status()
        pcm = b"".join(response.iter_content(chunk_size=None))
    assert len(pcm) % 2 == 0
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    _assert_samples(samples)
    # Six ramp windows total 98 frames; cross the first steady 64-frame window.
    assert samples.size > (98 + 64) * HOP, "Long request did not exercise the steady DAC window"
    _wait_for_idle(base_url, omni_server.model)


@hardware_test(res={"npu": "A3"}, num_cards=2)
@pytest.mark.parametrize("omni_server", npu_server_params, indirect=True)
def test_fish_dac_concurrent_abort_releases_requests(omni_server, openai_client):
    base_url = f"http://{omni_server.host}:{omni_server.port}"
    url = f"{base_url}/v1/audio/speech"
    before = _wait_for_idle(base_url, omni_server.model)
    start_requests = Barrier(MAX_CONCURRENT, timeout=30)

    def synthesize(index: int) -> bytes:
        # Explicit seeds opt in to serial admission. Start unseeded streams together.
        start_requests.wait()
        with requests.post(
            url, json=_payload(omni_server.model, LONG_TEXT, stream=True), stream=True, timeout=DAC_REQUEST_TIMEOUT_S
        ) as response:
            response.raise_for_status()
            chunks = response.iter_content(chunk_size=None)
            if index >= 2:
                return b"".join(chunks)

            # Abort one stream after its first bytes and one after later audio.
            target = 1 if index == 0 else 14 * HOP * 2
            received = 0
            for chunk in chunks:
                received += len(chunk)
                if received >= target:
                    return b""  # Leaving the response context closes the stream.
            raise AssertionError("Stream ended before the requested cancellation point")

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        futures = [pool.submit(synthesize, index) for index in range(MAX_CONCURRENT)]
        outputs = [future.result() for future in futures]
    for pcm in outputs[2:]:
        assert len(pcm) % 2 == 0
        _assert_samples(np.frombuffer(pcm, dtype="<i2").astype(np.float32))
    _wait_for_idle(base_url, omni_server.model, min_aborted=before["aborted"] + 2)

    # Distinct follow-ups check content as well as WAV shape after cancellation.
    for text in _PROMPTS:
        [response] = openai_client.send_audio_speech_request(
            {
                **_payload(omni_server.model, text, stream=False),
                "timeout": DAC_REQUEST_TIMEOUT_S,
                "min_audio_bytes": HOP * 2,
            }
        )
        assert response.audio_bytes is not None
        samples, rate = sf.read(io.BytesIO(response.audio_bytes), dtype="float32")
        assert rate == SAMPLE_RATE
        _assert_samples(samples)
    _wait_for_idle(base_url, omni_server.model)
