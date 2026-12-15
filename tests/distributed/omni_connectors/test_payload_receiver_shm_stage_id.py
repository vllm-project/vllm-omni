# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A borrowed payload receiver publishes its configured stage identity."""

import uuid

import pytest
import torch

from vllm_omni.distributed.omni_connectors import kv_transfer_manager
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_borrowed_shm_receiver_accepts_stage_payload(monkeypatch):
    monkeypatch.setattr(kv_transfer_manager, "get_local_tp_rank", lambda: 0)
    monkeypatch.setattr(kv_transfer_manager, "get_tp_world_size", lambda: 1)
    scope = uuid.uuid4().hex
    sender = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope})
    manager = kv_transfer_manager.OmniKVTransferManager(
        kv_transfer_manager.OmniKVCacheConfig(
            stage_id=1,
            engine_input_source=[0],
            connector_config={"type": "SharedMemoryConnector", "role": "receiver", "wakeup_scope": scope},
        )
    )
    receiver = manager.connector
    key = "pr6_payload_" + scope
    try:
        value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        success, _, metadata = sender.put("0", "1", key, {"encoder_output": value})
        assert success
        actual = receiver.get("0", "1", key, metadata)
        assert torch.equal(actual[0]["encoder_output"], value)
        assert receiver.stage_id == 1
    finally:
        sender.close()
        receiver.close()
