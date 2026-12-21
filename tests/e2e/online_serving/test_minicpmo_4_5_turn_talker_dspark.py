# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 online cases for the turn_talker_dspark cold start.

Deploy: ``minicpmo_4_5_turn.yaml`` with a Talker DSpark draft on stage 1.
Server args: ``--trust-remote-code`` and the native chat template. No
``--async-chunk``. Logging env captures the Talker draft-verification line.
"""

import os

import pytest

from tests.e2e.online_serving.helpers.minicpmo_4_5_online import (
    TALKER_DSPARK_PARAMS,
    TTS_EXTRA_BODY,
    get_max_batch_size,
    get_prompt,
    get_system_prompt,
    minicpmo_talker_draft,  # noqa: F401  # registers the session fixture
    read_prompt_selection_log,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import dummy_messages_from_mix_data

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


@pytest.mark.advanced_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.usefixtures("minicpmo_talker_draft")
@pytest.mark.parametrize("omni_server", TALKER_DSPARK_PARAMS, indirect=True)
def test_text_to_audio_talker_dspark(omni_server, openai_client) -> None:
    """
    Test the Talker verifying DSpark draft codes in turn sessions.
    Deploy Setting: turn profile, DSpark draft on stage 1
    Input Modal: text
    Output Modal: text + audio
    Input Setting: stream=True
    """
    request_config = {
        "model": omni_server.model,
        "messages": dummy_messages_from_mix_data(system_prompt=get_system_prompt(), content_text=get_prompt()),
        "stream": True,
        "modalities": ["text", "audio"],
        "key_words": {"audio": ["Beijing"]},
        "extra_body": TTS_EXTRA_BODY,
    }

    responses = openai_client.send_omni_request(request_config, request_num=get_max_batch_size())

    assert all(response.success and response.audio_bytes for response in responses)
    # Only stage 1 with a loaded draft verifies codes. Read from the start: the line is logged once.
    assert "MiniCPM-o 4.5 Talker is verifying draft codes" in read_prompt_selection_log(0)
