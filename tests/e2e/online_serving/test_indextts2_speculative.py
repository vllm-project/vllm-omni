# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online serving e2e coverage for IndexTTS 2 Stage 0 speculative decoding on MRv2."""

from __future__ import annotations

import os
import time
import urllib.request

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest
from prometheus_client.parser import text_string_to_metric_families

from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [pytest.mark.full_model, pytest.mark.tts]

_MODEL = "IndexTeam/IndexTTS-2"
_SAMPLE_RATE = 22050
_REF_AUDIO_URL = get_asset_path("indextts2/ref_audio.wav", as_data_url=True)
_SPEC_COUNTER_NAMES = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def _fetch_stage0_spec_counters(host: str, port: int) -> dict[str, float]:
    with urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=5) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    totals = dict.fromkeys(_SPEC_COUNTER_NAMES, 0.0)
    by_metric = {metric: key for key, metric in _SPEC_COUNTER_NAMES.items()}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            key = by_metric.get(sample.name)
            if key is not None and sample.labels.get("stage") == "0":
                totals[key] += float(sample.value)
    return totals


def _wait_for_stage0_spec_counter_deltas(
    host: str,
    port: int,
    before: dict[str, float],
    timeout_s: float = 5.0,
) -> dict[str, float]:
    deadline = time.monotonic() + timeout_s
    while True:
        after = _fetch_stage0_spec_counters(host, port)
        deltas = {key: after[key] - before[key] for key in _SPEC_COUNTER_NAMES}
        if (deltas["drafts"] > 0.0 and deltas["draft_tokens"] > deltas["accepted_tokens"]) or (
            time.monotonic() >= deadline
        ):
            return deltas
        time.sleep(0.5)


_SERVER_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=_MODEL,
            stage_config_path=get_deploy_config_path("indextts2_ngram.yaml"),
        ),
        id="indextts2_ngram",
    ),
]

_REPEATED_PROMPT = (
    "Hello world, hello world. Please read this repeated phrase clearly and naturally: hello world, hello world."
)


@hardware_test(res={"cuda": ["L4", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", _SERVER_PARAMS, indirect=True)
def test_indextts2_ngram_speculative_speech(omni_server, online_client) -> None:
    """Verify Stage 0 n-gram speculation serves WAV and streaming PCM audio with observable draft rejections."""
    before = _fetch_stage0_spec_counters(omni_server.host, omni_server.port)

    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": _REPEATED_PROMPT,
            "seed": 42,
            "stream": False,
            "response_format": "wav",
            "ref_audio": _REF_AUDIO_URL,
            "min_audio_bytes": 1024,
            "transcript_language": "en",
            "transcript_escalation_model": "large-v3",
        }
    )

    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": _REPEATED_PROMPT,
            "seed": 42,
            "stream": True,
            "stream_format": "audio",
            "response_format": "pcm",
            "ref_audio": _REF_AUDIO_URL,
            "min_audio_bytes": 1024,
            "expected_sample_rate": _SAMPLE_RATE,
        }
    )

    deltas = _wait_for_stage0_spec_counter_deltas(omni_server.host, omni_server.port, before)
    assert deltas["drafts"] > 0.0, f"Expected Stage 0 speculative drafts delta > 0, got {deltas}"
    assert deltas["draft_tokens"] > deltas["accepted_tokens"], (
        f"Expected at least one rejected Stage 0 draft token to cover rejection handoff, got {deltas}"
    )
