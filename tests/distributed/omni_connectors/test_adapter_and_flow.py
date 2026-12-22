# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec, OmniTransferConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import get_connectors_config_for_stage
from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_get_connectors_for_stage():
    """Test filtering logic for stage config."""
    # Config has edges: 0->1, 1->2
    config = OmniTransferConfig(connectors={("0", "1"): ConnectorSpec(name="C1"), ("1", "2"): ConnectorSpec(name="C2")})

    # Get config for Stage 1
    # Stage 1 receives from 0 (input) and sends to 2 (output)
    # get_connectors_config_for_stage ONLY returns INPUT connectors for the worker to initialize

    stage_config = get_connectors_config_for_stage(config, stage_id=1)

    # Should contain "from_stage_0"
    assert "from_stage_0" in stage_config
    assert stage_config["from_stage_0"]["spec"]["name"] == "C1"

    # Should NOT contain "from_stage_1" or related to output
    assert "from_stage_1" not in stage_config

    # Verify Stage 2
    stage_2_config = get_connectors_config_for_stage(config, stage_id=2)
    assert "from_stage_1" in stage_2_config
    assert stage_2_config["from_stage_1"]["spec"]["name"] == "C2"


@pytest.mark.parametrize("async_chunk", [False, True])
def test_outgoing_stage_uses_sender_connector_spec(async_chunk: bool):
    config = OmniTransferConfig(
        connectors={
            ("1", "2"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=1, async_chunk=async_chunk)

    assert spec["name"] == "SharedMemoryConnector"
    assert spec["extra"] == {"codec_chunk_frames": 25, "role": "sender"}


def test_full_payload_consumer_uses_receiver_connector_spec():
    config = OmniTransferConfig(
        connectors={
            ("1", "2"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=2, async_chunk=False)

    assert spec["name"] == "SharedMemoryConnector"
    assert spec["extra"] == {"codec_chunk_frames": 25, "role": "receiver"}


@pytest.mark.parametrize("stage_id", [0, 1])
@pytest.mark.parametrize("async_chunk", [False, True])
def test_connectorless_stage_in_partial_connector_pipeline_uses_none_role(stage_id: int, async_chunk: bool):
    from types import SimpleNamespace

    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
        _should_create_payload_connector,
        needs_omni_connector,
    )
    from vllm_omni.distributed.omni_connectors.utils.config import (
        stage_receives_chunks,
        stage_sends_async_output,
    )

    config = OmniTransferConfig(
        connectors={
            ("2", "3"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=stage_id, async_chunk=async_chunk)
    assert spec == {"extra": {"role": "none"}}

    model_config = SimpleNamespace(
        stage_id=stage_id,
        async_chunk=async_chunk,
        stage_connector_config=spec,
    )
    assert stage_receives_chunks(model_config) is False
    assert stage_sends_async_output(model_config) is False
    assert needs_omni_connector(model_config) is False
    assert _should_create_payload_connector(model_config) is False
