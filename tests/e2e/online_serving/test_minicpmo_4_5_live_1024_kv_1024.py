# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 Live cases for the live_1024_kv_1024 cold start.

Same ``minicpmo_4_5_live.yaml`` overlay as ``live_1024``, plus Stage 0
``block_size: 16`` and ``num_gpu_blocks_override: 65`` so two growing
sessions exhaust the KV cache. Server args: ``--trust-remote-code``.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.e2e.online_serving.helpers.live_sessions import (
    LiveSession,
    assert_ended_by_server,
    converse_until_server_ends_one,
    live_errors,
    live_url,
    load_speech,
    metrics_url,
)
from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import MODEL
from tests.e2e.online_serving.test_minicpmo_4_5_live import (
    MAX_SESSIONS,
    STAGE0,
    VOICE,
    _assert_answered,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path, write_deploy_overlay

pytestmark = pytest.mark.omni

STARVE_WINDOW_S = 120.0
# 65 blocks of 16 tokens: one full 1024-token context (vLLM keeps one block
# back, so 64 would not admit a 1024-token request). Two growing sessions
# run it out and stall (waiting Live requests keep their blocks and are not
# preempted) until the backlog limit ends them.
STARVE_DEPLOY = write_deploy_overlay(
    get_deploy_config_path("minicpmo_4_5_live.yaml"),
    {
        "live_session_config": {"session_lifetime_s": 1800, "max_sessions": MAX_SESSIONS, "max_input_backlog_s": 10},
        "stages": [{**STAGE0, "block_size": 16, "num_gpu_blocks_override": 65}],
    },
)
STARVE_SERVER_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=STARVE_DEPLOY,
            use_stage_cli=False,
            server_args=["--trust-remote-code"],
        ),
        id="live-1024-kv-1024",
    )
]


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("omni_server", STARVE_SERVER_PARAMS, indirect=True)
def test_minicpmo_live_kv_exhaustion_ends_stalled_sessions(omni_server) -> None:
    """Sessions stalled on a full Stage 0 KV cache are ended by the backlog limit; the server recovers."""
    speech = load_speech()
    url = live_url(omni_server)
    metrics = metrics_url(omni_server)
    before = live_errors(metrics, "backlog")

    async def run() -> tuple[list[LiveSession], LiveSession]:
        sessions = await converse_until_server_ends_one(url, MODEL, VOICE, speech, gap_s=6.0, window_s=STARVE_WINDOW_S)
        async with LiveSession(url, MODEL, VOICE, name="after") as after:
            await after.silence(1.0)
            await after.say(speech, gap_s=6.0)
            await after.close()
        return sessions, after

    sessions, after = asyncio.run(run())

    assert_ended_by_server(sessions, STARVE_WINDOW_S)
    assert live_errors(metrics, "backlog") > before, "the backlog limit did not end the stalled sessions"
    _assert_answered(after)
