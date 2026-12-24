# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 duplex cases for the thinker_only cold start.

Deploy: ``minicpmo_4_5_duplex_thinker_only.yaml``. Server args:
``--trust-remote-code``.
"""

import asyncio
from pathlib import Path

import pytest

from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import MODEL, realtime_url
from tests.e2e.online_serving.test_minicpmo_4_5_duplex_concurrency import (
    _recalls_own_secret,
    _run_interrupted_recall,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [pytest.mark.omni, pytest.mark.advanced_model]


@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("minicpmo_4_5_duplex_thinker_only.yaml"),
            use_stage_cli=False,
            server_args=["--trust-remote-code"],
        )
    ],
    indirect=True,
)
def test_thinker_only_recall_after_interrupted_continuation(omni_server, tmp_path: Path):
    transcript = asyncio.run(
        _run_interrupted_recall(
            url=realtime_url(omni_server),
            model=omni_server.model,
            cancel="response.cancel",
            secret="robin",
            event_path=tmp_path / "robin.json",
            text_only=True,
        )
    )
    assert _recalls_own_secret(transcript, "robin", ("robin",)), transcript
