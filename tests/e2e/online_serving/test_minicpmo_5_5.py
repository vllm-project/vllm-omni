# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online MiniCPM-o 5.5 turn inference on two H100s or two Ascend NPUs."""

import pytest

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import minicpmo_5_5_deploy

pytestmark = pytest.mark.omni

_GREEDY_TALKER = {"stages": {1: {"default_sampling_params.temperature": 0.0}}}
_CI_DEPLOY = minicpmo_5_5_deploy("turn", updates=_GREEDY_TALKER)

_SERVER = OmniServerParams(
    model="openbmb/MiniCPM-o-5_5",
    stage_config_path=_CI_DEPLOY,
    server_args=["--trust-remote-code"],
    stage_init_timeout=1800,
    init_timeout=1800,
)

_A2_SERVER = _SERVER._replace(
    stage_config_path=minicpmo_5_5_deploy("turn", updates=_GREEDY_TALKER, rel_path="minicpmo_5_5_a2.yaml"),
)

_SERVERS = [
    pytest.param(_SERVER, marks=hardware_marks(res={"cuda": "H100", "npu": "A3"}, num_cards=2)),
    pytest.param(_A2_SERVER, marks=hardware_marks(res={"npu": "A2"}, num_cards=4), id="A2"),
]


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", _SERVERS, indirect=True)
def test_text_to_text(omni_server, openai_client) -> None:
    openai_client.send_omni_request(
        {
            "model": omni_server.model,
            "messages": [{"role": "user", "content": "What is the capital of China? Reply in English."}],
            "modalities": ["text"],
            "stream": False,
            "key_words": {"text": ["Beijing"]},
            "extra_body": {"max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}},
        }
    )


@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", _SERVERS, indirect=True)
def test_streaming_speech(omni_server, openai_client) -> None:
    responses = openai_client.send_omni_request(
        {
            "model": omni_server.model,
            "messages": [{"role": "user", "content": "Say exactly: The sun is shining brightly today."}],
            "modalities": ["text", "audio"],
            "stream": True,
            "extra_body": {
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False, "use_tts_template": True},
            },
        }
    )
    assert responses[0].audio_bytes
