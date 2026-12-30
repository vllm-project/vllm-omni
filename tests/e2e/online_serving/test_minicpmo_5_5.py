# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online MiniCPM-o 5.5 turn inference on two H100s or two Ascend NPUs."""

import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config
from vllm_omni.platforms import current_omni_platform

pytestmark = pytest.mark.omni
_SKIP_ASCEND_CACHE = pytest.mark.skipif(
    current_omni_platform.is_npu(),
    reason="Pending openbmb/MiniCPM-o-5_5 checkpoint cache on Ascend A3/A5 CI runners.",
)

# Keep Talker decoding deterministic so Whisper transcript-similarity assertions
# in test_streaming_speech do not flake on random codec tails.
_CI_DEPLOY = modify_stage_config(
    get_deploy_config_path("ci/minicpmo_5_5_turn.yaml"),
    updates={"stages": {1: {"default_sampling_params.temperature": 0.0}}},
)

_SERVER = OmniServerParams(
    model="openbmb/MiniCPM-o-5_5",
    stage_config_path=_CI_DEPLOY,
    server_args=["--trust-remote-code"],
    stage_init_timeout=1800,
    init_timeout=1800,
)


@pytest.mark.core_model
@pytest.mark.advanced_model
@_SKIP_ASCEND_CACHE
@hardware_test(res={"cuda": "H100", "npu": "A3"}, num_cards=2)
@hardware_test(res={"npu": "A5"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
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
@_SKIP_ASCEND_CACHE
@hardware_test(res={"cuda": "H100", "npu": "A3"}, num_cards=2)
@hardware_test(res={"npu": "A5"}, num_cards=2)
@pytest.mark.parametrize("omni_server", [_SERVER], indirect=True)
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
