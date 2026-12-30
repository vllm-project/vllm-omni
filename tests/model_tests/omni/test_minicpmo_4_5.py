# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 Ready coverage that does not depend on generated content."""

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import realtime_url
from tests.helpers.mark import hardware_test
from tests.helpers.minicpmo_4_5 import TEXT_PROMPT, image_chat_request, mix_to_audio_request
from tests.helpers.runtime import OmniRunner, OmniRunnerHandler, OmniServer, OnlineOmniClient
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config, stage_config_path_for_run_level
from vllm_omni.clients.duplex import DuplexClient, SessionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.omni, pytest.mark.parametrize("model_name", ["MiniCPMO4_5"])]
_CHAT_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"
)


def _deploy(session_mode: str, run_level: str) -> str:
    # The production profile reserves 12 GiB of KV cache and two vocoders.
    # Keep the same pipeline and async handoff on a single L4.
    updates = {
        "session_mode": session_mode,
        "duplex_session.max_sessions": 4,
        "stages": {
            0: {"enforce_eager": True, "default_sampling_params.max_tokens": 32},
            1: {"enforce_eager": True, "default_sampling_params.max_tokens": 100},
        },
        "platforms.cuda.cuda_mps": False,
        "platforms.cuda.stages.0.max_num_seqs": 4,
        "platforms.cuda.stages.0.kv_cache_memory_bytes": 512 * 1024**2,
        "platforms.cuda.stages.1.max_num_seqs": 4,
        "platforms.cuda.stages.1.kv_cache_memory_bytes": 256 * 1024**2,
        "platforms.cuda.stages.2.num_replicas": 1,
        "platforms.cuda.stages.2.devices": "0",
        "platforms.cuda.stages.2.max_num_seqs": 4,
        "connectors.connector_of_shared_memory.extra.cfm_graph_precapture_at_init": False,
    }
    deletes: dict[str, None] = {}
    if session_mode == "turn":
        updates["platforms.cuda.stages.1.default_sampling_params.stop_token_ids"] = []
        deletes["platforms.cuda.stages.1.speculative_config"] = None
    deploy = modify_stage_config(get_deploy_config_path("minicpmo_4_5.yaml"), updates=updates, deletes=deletes)
    path = stage_config_path_for_run_level(deploy, run_level)
    assert path is not None
    return path


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_offline(model_name, tiny_model_paths, run_level, subtests):
    model = tiny_model_paths[model_name]
    with OmniRunner(model, deploy_config=_deploy("duplex", run_level), trust_remote_code=True) as runner:
        client = OmniRunnerHandler(runner)
        with subtests.test(msg="text_to_text"):
            response = client.send_omni_request({"prompts": TEXT_PROMPT, "modalities": ["text"]})
            assert response.text_content
        with subtests.test(msg="mix_to_audio"):
            response = client.send_omni_request(mix_to_audio_request())
            assert response.audio_content is not None


async def _overlap(server, sessions):
    # Force LISTEN to exercise both turns on random weights without requiring
    # the model to decide to speak or generate a particular transcript.
    async with AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(
                DuplexClient(realtime_url(server), model=server.model, config=SessionConfig(modalities=("text",)))
            )
            for _ in range(sessions)
        ]
        ids = {client.session_id for client in clients}
        assert None not in ids and len(ids) == sessions
        for turn in range(2):
            await asyncio.gather(
                *(
                    client.append_text(f"Session {i}, turn {turn}", force_listen=True)
                    for i, client in enumerate(clients)
                )
            )
            responses = await asyncio.gather(*(anext(client.responses()) for client in clients))
            assert all(response.decision == "listen" for response in responses)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("session_mode", ["duplex", "turn"])
def test_online(model_name, tiny_model_paths, run_level, session_mode, subtests):
    model = tiny_model_paths[model_name]
    server_args = [
        "--trust-remote-code",
        "--async-chunk",
        "--deploy-config",
        _deploy(session_mode, run_level),
        "--chat-template",
        str(_CHAT_TEMPLATE),
        "--chat-template-content-format",
        "openai",
    ]
    with OmniServer(model, server_args) as server:
        client = OnlineOmniClient(host=server.host, port=server.port, run_level=run_level, log_stats=server.log_stats)
        with subtests.test(msg="text_to_text"):
            responses = client.send_omni_request(
                {
                    "model": server.model,
                    "messages": [{"role": "user", "content": TEXT_PROMPT}],
                    "stream": False,
                    "modalities": ["text"],
                },
                request_num=5,
            )
            assert len(responses) == 5
            assert all(response.text_content for response in responses)
        if session_mode == "duplex":
            with subtests.test(msg="image_chat"):
                response = client.send_omni_request(image_chat_request(server.model))[0]
                assert response.text_content
            for sessions in (1, 2, 4):
                with subtests.test(sessions=sessions):
                    asyncio.run(asyncio.wait_for(_overlap(server, sessions), timeout=120))
