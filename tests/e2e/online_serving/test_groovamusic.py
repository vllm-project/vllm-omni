# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run against a local research checkpoint."""

import os
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = os.environ.get("GROOVAMUSIC_MODEL_DIR")


@pytest.mark.skipif(not MODEL, reason="Set GROOVAMUSIC_MODEL_DIR to the local Producer checkpoint")
@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL or "inclusionAI/GroovaMusic",
            stage_config_path=get_deploy_config_path("groovamusic.yaml"),
            server_args=["--disable-log-stats"],
        )
    ],
    indirect=True,
)
def test_concurrent_abc_and_audio_flush_before_slot_reuse(omni_server):
    """Interleave ABC with a full window, then check a fresh short tail for stale PCM."""

    def stream(cot, budget):
        payload = dict(
            model=omni_server.model,
            instructions="Gentle acoustic folk, steady rhythm",
            input="[verse]\nRiver stones remember rain\nClouds return along the lane\n" * 4,
            stream=True,
            stream_format="audio",
            response_format="pcm",
            seed=42,
            extra_params={"cot": cot},
            max_new_tokens=budget,
        )
        with httpx.stream(
            "POST", f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech", json=payload, timeout=900
        ) as response:
            response.raise_for_status()
            data = b"".join(response.iter_bytes())
        # Four 25 Hz frames per step, 48 kHz stereo signed 16-bit PCM.
        assert len(data) == budget * 4 * 1920 * 2 * 2
        assert any(data)

    with ThreadPoolExecutor(2) as pool:
        planning = pool.submit(stream, True, 12)
        stream(False, 76)
        planning.result()
    stream(False, 11)
