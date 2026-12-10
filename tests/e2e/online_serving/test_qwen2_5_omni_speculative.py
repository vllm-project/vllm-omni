# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online serving e2e coverage for Qwen2.5-Omni Thinker speculative decoding on MRv2."""

import os
import time
import urllib.request

import pytest
from prometheus_client.parser import text_string_to_metric_families

from tests.helpers.mark import hardware_test
from tests.helpers.media import (
    generate_synthetic_audio,
    generate_synthetic_image,
    generate_synthetic_video,
)
from tests.helpers.runtime import OmniServerParams, dummy_messages_from_mix_data
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
pytestmark = [pytest.mark.advanced_model, pytest.mark.omni, pytest.mark.slow]

_MODEL = "Qwen/Qwen2.5-Omni-7B"
_SPEC_COUNTER_NAMES = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def _system_prompt() -> dict:
    return {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": (
                    "You are Qwen, a virtual human developed by the Qwen Team, "
                    "Alibaba Group, capable of perceiving auditory and visual inputs, "
                    "as well as generating text and speech."
                ),
            }
        ],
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
            stage_config_path=modify_stage_config(
                get_deploy_config_path("qwen2_5_omni_eagle3.yaml"),
                updates={
                    "stages": {
                        0: {
                            "max_model_len": 4096,
                            "max_num_batched_tokens": 8192,
                            "max_num_seqs": 4,
                            "gpu_memory_utilization": 0.65,
                            "devices": "0",
                            "default_sampling_params.max_tokens": 128,
                        },
                        1: {
                            "max_model_len": 4096,
                            "max_num_batched_tokens": 8192,
                            "max_num_seqs": 4,
                            "gpu_memory_utilization": 0.22,
                            "devices": "0",
                        },
                        2: {
                            "max_num_batched_tokens": 8192,
                            "gpu_memory_utilization": 0.10,
                            "devices": "0",
                        },
                    }
                },
            ),
            env_dict={"VLLM_BATCH_INVARIANT": "1"},
        ),
        id="qwen2_5_omni_eagle3",
    ),
]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("omni_server", _SERVER_PARAMS, indirect=True)
def test_text_and_mix_to_audio_eagle3(omni_server, online_client) -> None:
    """Verify EAGLE-3 Thinker speculation rejects at least one draft token and serves text + speech end-to-end."""
    before = _fetch_stage0_spec_counters(omni_server.host, omni_server.port)

    text_request = {
        "model": omni_server.model,
        "messages": [
            _system_prompt(),
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Explain how speculative decoding speeds up autoregressive "
                            "language models in three clear sentences."
                        ),
                    }
                ],
            },
        ],
        "stream": True,
    }
    online_client.send_omni_request(text_request)

    video_data_url = f"data:video/mp4;base64,{generate_synthetic_video(224, 224, 32)['base64']}"
    image_data_url = f"data:image/jpeg;base64,{generate_synthetic_image(224, 224)['base64']}"
    audio_data_url = f"data:audio/wav;base64,{generate_synthetic_audio(2, 1, sample_rate=16000)['base64']}"
    messages = dummy_messages_from_mix_data(
        system_prompt=_system_prompt(),
        video_data_url=video_data_url,
        image_data_url=image_data_url,
        audio_data_url=audio_data_url,
        content_text="Briefly describe what you see and hear in two sentences.",
    )
    online_client.send_omni_request(
        {
            "model": omni_server.model,
            "messages": messages,
            "stream": True,
        }
    )

    deltas = _wait_for_stage0_spec_counter_deltas(omni_server.host, omni_server.port, before)
    assert deltas["drafts"] > 0.0, f"Expected Stage 0 speculative drafts > 0, got {deltas}"
    assert deltas["draft_tokens"] > deltas["accepted_tokens"], (
        f"Expected at least one rejected Stage 0 draft token to exercise async row slicing, got {deltas}"
    )
