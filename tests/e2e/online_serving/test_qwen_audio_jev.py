# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E2E online serving test for Qwen-Audio-3.1-Jev-Tiny structured decisions.

The model is a single-stage pooling model served through ``POST /v1/systemone``
with audio attachments and choice / noul / score questions.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from tests.helpers.assertions import assert_decision_choice, assert_decision_noul_probability
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
CLIP = Path(__file__).resolve().parents[2] / "assets" / "minicpmo_4_5" / "response_required_16k.wav"
SERVER = OmniServerParams(
    model=MODEL,
    stage_config_path=get_deploy_config_path("qwen_audio_jev.yaml"),
    server_args=["--disable-log-stats"],
    stage_init_timeout=600,
)

pytestmark = [pytest.mark.omni]


@pytest.mark.core_model
@pytest.mark.advanced_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("omni_server", [SERVER], indirect=True)
def test_structured_audio_decisions(omni_server, online_client) -> None:
    audio_url = "data:audio/wav;base64," + base64.b64encode(CLIP.read_bytes()).decode()
    response = online_client.send_decisions_request(
        {
            "model": omni_server.model,
            "state": {},
            "audio": [audio_url],
            "timeout": 180.0,
            "questions": {
                "speech_present": {
                    "type": "noul",
                    "instructions": "Does the audio contain human speech?",
                },
                "top_sound": {
                    "type": "choice",
                    "instructions": "Is the main sound in audio_0 human speech or music?",
                    "criteria": {
                        "speech": "spoken language",
                        "music": "music",
                    },
                },
                "clarity": {
                    "type": "score",
                    "instructions": "Rate the clarity of the speech in audio_0.",
                    "criteria": ["unintelligible", "partly intelligible", "clearly intelligible"],
                },
            },
        }
    )
    if online_client.run_level == "core_model":
        return
    assert_decision_noul_probability(response, "speech_present", at_least=0.5)
    assert_decision_choice(response, "top_sound", "speech")
    answers = response["answers"]
    assert answers["speech_present"]["noul"] == pytest.approx(0.999245, abs=0.02)
    assert answers["top_sound"]["probabilities"]["speech"] == pytest.approx(0.989909, abs=0.03)
    assert answers["clarity"]["score"] == pytest.approx(1.196224, abs=0.05)
