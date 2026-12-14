# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 Turbo LoRA + DLO L3 online-serving case."""

from __future__ import annotations

import pytest

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OpenAIClientHandler

from ._common import (
    TURBO_SUPPORTED,
    assert_h3_video,
    fl2va_files,
    post_sync,
    turbo_form,
    turbo_params,
)

pytestmark = [pytest.mark.advanced_model, pytest.mark.slow, pytest.mark.diffusion]
TWO_CARD_MARKS = hardware_marks(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=2)

@pytest.fixture(scope="module")
def omni_server(request: pytest.FixtureRequest, run_level: str):
    from tests.helpers.fixtures.runtime import omni_fixture_lock
    from tests.helpers.runtime import iter_omni_server

    import tests.e2e.online_serving.minimax_h3._common as common

    path = common.download_turbo_lora()
    common.TURBO_LORA = path
    params = request.param
    server_args = list(params.server_args or [])
    server_args[server_args.index("--lora-path") + 1] = path
    request.param = params._replace(server_args=server_args)
    yield from iter_omni_server(request, run_level, omni_fixture_lock)




@pytest.mark.skipif(
    not TURBO_SUPPORTED,
    reason="requires the MiniMax-H3 Turbo loader from PR #6550",
)
@pytest.mark.parametrize(
    "omni_server",
    [
        pytest.param(
            turbo_params(None),
            id="minimax_h3_dlo_turbo_lora_tp2",
            marks=TWO_CARD_MARKS,
        )
    ],
    indirect=True,
)
def test_minimax_h3_dlo_turbo_lora_fl2va(
    omni_server: OmniServer,
    openai_client: OpenAIClientHandler,
) -> None:
    """Validate the official four-evaluation Turbo LoRA + DLO FL2VA request."""
    video = post_sync(
        openai_client,
        turbo_form(seed=2201),
        files=fl2va_files(),
    )
    assert_h3_video(video, width=1344, height=768)
