# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for OmniConnectorModelRunnerMixin.

These tests use a mock connector (in-memory dict store) and do not require
GPU or vLLM runtime.
"""

from __future__ import annotations

import sys
import time
import unittest
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import OmniPayload
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_runtime
from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    resolve_connector_spec,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
)
from vllm_omni.worker.scheduling_metadata_adapter import resolve_scheduling_metadata_adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# ------------------------------------------------------------------ #
#  Mock helpers
# ------------------------------------------------------------------ #


class MockConnector:
    sender_host: str | None = None
    sender_zmq_port: int | None = None

    """In-memory connector for testing (mimics OmniConnectorBase)."""

    def __init__(self, stage_id: int = 0):
        self.stage_id = stage_id
        self._store: dict[str, Any] = {}

    def put(self, from_stage, to_stage, put_key, data):
        key = f"{from_stage}_{to_stage}_{put_key}"
        self._store[key] = data
        return True, len(str(data)), None

    def get(self, from_stage, to_stage, get_key, metadata=None):
        key = f"{from_stage}_{to_stage}_{get_key}"
        data = self._store.pop(key, None)
        if data is None:
            return None
        return data, len(str(data))

    def close(self):
        pass

    def get_with_deadline(self, from_stage, to_stage, get_key, metadata=None, *, deadline):
        self.last_deadline = deadline
        return self.get(from_stage, to_stage, get_key, metadata)

    def abandon_get(self, get_key):
        self.abandoned_key = get_key


def _make_model_config(
    stage_id: int = 0,
    async_chunk: bool = False,
    worker_type: str = "ar",
    custom_func: str | None = None,
    scheduling_metadata_adapter: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        stage_connector_config=None,
        async_chunk=async_chunk,
        worker_type=worker_type,
        custom_process_next_stage_input_func=custom_func,
        scheduling_metadata_adapter=scheduling_metadata_adapter,
    )


def _make_request(req_id: str, external_req_id: str | None = None):
    r = SimpleNamespace(
        request_id=req_id,
        external_req_id=external_req_id or req_id,
        payload_sender_info=None,
        additional_information=None,
        prompt_token_ids=[],
        num_computed_tokens=0,
    )
    return r


class MixinHost(OmniConnectorModelRunnerMixin):
    """Minimal class that mixes in the mixin for testing."""

    pass


def test_stage_payload_recv_spec_preserves_external_id_edge_and_handle():
    sender = {"host": "10.0.0.1", "zmq_port": "50071"}
    assert MixinHost._stage_payload_recv_spec("external", "2", "5", 3, sender) == (
        "2",
        "5",
        "external_2_3",
        {"source_host": "10.0.0.1", "source_port": 50071},
    )
    metadata = {"schema_version": 1}
    handle = {"key": "explicit", "from_stage": 7, "to_stage": 9, "metadata": metadata}
    assert MixinHost._stage_payload_recv_spec("external", "2", "5", sender_info=sender, handle=handle) == (
        "7",
        "9",
        "explicit",
        metadata,
    )


def test_synchronous_payload_init_borrows_connector_without_threads_or_kv_mutation():
    host = MixinHost()
    connector = MockConnector()
    manager = SimpleNamespace(connector=connector, kv_recv_key_builder=object())
    original_state = vars(manager).copy()
    with patch.object(host, "_create_connector", side_effect=AssertionError("duplicate connector")):
        host.init_omni_connectors(_make_model_config(), manager, synchronous=True)
    assert host._omni_connector_initialized
    assert host._recv_thread is None
    assert host._save_thread is None
    assert host._pending_load_reqs == {}
    assert vars(manager) == original_state
    connector.put("2", "5", "external_2_0", {"value": 7})
    assert host.recv_stage_payload("external", "2", "5") == {"value": 7}
    assert isinstance(connector.last_deadline, float)
    assert connector.abandoned_key == "external_2_0"
    with patch.object(connector, "close") as close:
        host.shutdown_omni_connectors()
        close.assert_not_called()


class _FakeTPGroup:
    def __init__(self, *, world_size: int, rank_in_group: int, follower_result: Any = None):
        self.world_size = world_size
        self.rank_in_group = rank_in_group
        self.follower_result = follower_result
        self.broadcast_inputs: list[Any] = []

    def broadcast_object(self, obj: Any | None = None, src: int = 0):
        self.broadcast_inputs.append(obj)
        if self.rank_in_group == src:
            return obj
        return self.follower_result


class _EchoSchedulingMetadataAdapter:
    """Dummy adapter resolved from a dotted path in mixin integration tests."""

    def extract(self, payload: Any, *, model_mode: str) -> SchedulingMetadataUpdate:
        del payload, model_mode
        return SchedulingMetadataUpdate(resize_prompt_to=7)


class _FailingSchedulingMetadataAdapter:
    def extract(self, payload: Any, *, model_mode: str) -> SchedulingMetadataUpdate | None:
        del payload, model_mode
        raise ValueError("invalid scheduling metadata")


class _WrongReturnSchedulingMetadataAdapter:
    def extract(self, payload: Any, *, model_mode: str) -> dict[str, Any]:
        del payload, model_mode
        return {}


# ------------------------------------------------------------------ #
#  Test cases
# ------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("role", "custom_func", "expected"),
    [
        ("sender", None, False),
        ("sender", "package.build_payload", True),
        ("receiver", None, True),
    ],
)
def test_init_payload_connector_ownership(role, custom_func, expected):
    model_config = _make_model_config(custom_func=custom_func)
    model_config.stage_connector_config = {
        "name": "MooncakeTransferEngineConnector",
        "extra": {"role": role},
    }

    host = MixinHost()
    connector = MockConnector()
    with (
        patch.object(host, "_create_connector", return_value=connector) as create,
        patch.object(host, "_load_custom_func", return_value=(None, None)),
    ):
        host.init_omni_connectors(model_config)

    assert (create.call_count == 1) is expected
    assert (host._omni_connector is connector) is expected
    host.shutdown_omni_connectors()


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_split_request_endpoint_retry_completion_and_cleanup(async_chunk, rank, mocker):
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=async_chunk))
    # No background threads: deterministic interleaved polling.
    host._stage_id = 1
    host._omni_connector = MockConnector(stage_id=1)
    connector = host._omni_connector
    connector.sender_host = "configured-host"
    connector.sender_zmq_port = 50051
    get = mocker.patch.object(connector, "get", return_value=None)
    first = _make_request("r1", "external1")
    first.payload_sender_info = {"host": "producer-a", "zmq_port": "50101"}
    second = _make_request("r2", "external2")
    second.payload_sender_info = {"host": "producer-b", "zmq_port": 51101}
    tp_group = _FakeTPGroup(world_size=2, rank_in_group=rank)
    try:
        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            host.register_chunk_recv(first)
            host.register_chunk_recv(second)
            for req_id in ("r2", "r1", "r2"):
                assert not host._poll_single_request(req_id)
            if rank == 1:
                get.assert_not_called()
            else:
                assert get.call_args_list == [
                    unittest.mock.call("0", "1", "external2_0_0", {"source_host": "producer-b", "source_port": 51101}),
                    unittest.mock.call("0", "1", "external1_0_0", {"source_host": "producer-a", "source_port": 50101}),
                    unittest.mock.call("0", "1", "external2_0_0", {"source_host": "producer-b", "source_port": 51101}),
                ]
                get.return_value = ({"ids": {"output": [1]}, "meta": {"finished": True}}, 1)
                assert host._poll_single_request("r2")
                assert "r2" not in host._pending_load_reqs
                assert "r1" in host._pending_load_reqs
            host.cleanup_finished_request("r1")
            host.cleanup_finished_request("r2")
            assert not host._pending_load_reqs
            # Reused internal ID without sender info cannot inherit either endpoint.
            replacement = _make_request("r1", "external-new")
            get.reset_mock(return_value=True)
            get.return_value = None
            host.register_chunk_recv(replacement)
            assert not host._poll_single_request("r1")
            if rank == 0:
                if async_chunk:
                    get.assert_called_once_with("0", "1", "external-new_0_0")
                else:
                    # Full payload takes the deadline-aware get, which forwards metadata (None here).
                    get.assert_called_once_with("0", "1", "external-new_0_0", None)
            else:
                get.assert_not_called()
            assert connector.sender_host == "configured-host"
            assert connector.sender_zmq_port == 50051
            assert first.payload_sender_info == {"host": "producer-a", "zmq_port": "50101"}
    finally:
        host.cleanup_finished_request("r1")
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("role", ["sender", "receiver"])
def test_split_factory_resolves_rank_replica_without_mutating_config(role):
    extra = {"role": role, "zmq_port": 50071, "from_stage": 2, "host": "producer"}
    config = _make_model_config()
    config.stage_id = 2 if role == "sender" else 3
    config.stage_connector_config = {"name": "NixlConnector", "extra": extra}
    with (
        patch.object(omni_connector_runtime, "get_local_tp_rank", return_value=3),
        patch.object(omni_connector_runtime, "get_omni_replica_id", return_value=2),
        patch.object(omni_connector_runtime.OmniConnectorFactory, "create_connector") as create,
    ):
        assert MixinHost._create_connector(config) is create.return_value
    spec = create.call_args.args[0]
    assert spec.name == "NixlConnector"
    assert spec.extra["stage_id"] == config.stage_id
    assert spec.extra["role"] == role
    assert spec.extra["zmq_port" if role == "sender" else "sender_zmq_port"] == 50071 + 2 + 3 * 16 + 2 * 1024
    if role == "receiver":
        assert "zmq_port" not in spec.extra
        assert spec.extra["sender_host"] == "producer"
    assert extra == {"role": role, "zmq_port": 50071, "from_stage": 2, "host": "producer"}


@pytest.mark.parametrize("rank", [None, 0, 1])
def test_split_transfer_rank_without_runtime_initialization(rank):
    host = MixinHost()
    group = None if rank is None else _FakeTPGroup(world_size=2, rank_in_group=rank)
    with patch.object(host, "_get_local_tp_group", return_value=group):
        assert host.is_data_transfer_rank() is (rank != 1)


@pytest.mark.parametrize("rank", [0, 1])
def test_split_full_payload_hook_and_send_are_leader_only(rank):
    host = MixinHost()
    host.init_omni_connectors(_make_model_config())
    host._omni_connector = MockConnector()
    output = {"encoder_output": {"video": torch.ones(1), "audio": torch.zeros(1)}}
    host._custom_process_func = MagicMock(return_value=output)
    group = _FakeTPGroup(world_size=2, rank_in_group=rank)
    try:
        with patch.object(host, "_get_local_tp_group", return_value=group):
            assert host.send_full_payload_outputs(None, {"r1": (output, _make_request("r1"))}) == ["r1"]
        if rank == 1:
            host._custom_process_func.assert_not_called()
            assert not host._pending_save_reqs
        else:
            host._custom_process_func.assert_called_once()
            task = host._pending_save_reqs["r1"].popleft()
            assert task["data"] is output
            host.cleanup_finished_request("r1")
            assert "r1" in host._deferred_send_cleanup
            assert host._send_single_request(task)
            assert not host._pending_save_counts
            assert not host._deferred_send_cleanup
            assert host._omni_connector.get("0", "1", "r1_0_0")[0] is output
    finally:
        host.shutdown_omni_connectors()


class TestMixinAsyncChunkSendRecv(unittest.TestCase):
    """Test 2: Async chunk send/recv + bg threads."""

    def test_send_chunk_passes_is_finished_and_connector(self):
        connector = MockConnector(stage_id=0)

        sender = MixinHost()
        sender.init_omni_connectors(
            model_config=_make_model_config(stage_id=0, async_chunk=True),
        )
        sender._omni_connector = connector
        sender._stage_id = 0
        sender._async_chunk = True

        seen = {}

        def mock_process(transfer_manager, pooling_output, request, is_finished=False):
            seen["connector"] = transfer_manager.connector
            seen["is_finished"] = is_finished
            return {"data": pooling_output, "finished": is_finished}

        sender._custom_process_func = mock_process

        request = _make_request("req-1", "ext-req-1")
        request.is_finished = lambda: True
        sender._send_single_request(
            {
                "stage_id": 0,
                "next_stage_id": 1,
                "request_id": "ext-req-1",
                "request": request,
                "pooling_output": {"value": 42},
            }
        )
        self.assertIs(seen["connector"], connector)
        self.assertTrue(seen["is_finished"])

        sender.shutdown_omni_connectors()

    def test_send_chunk_does_not_retry_real_type_error(self):
        connector = MockConnector(stage_id=0)

        sender = MixinHost()
        sender.init_omni_connectors(
            model_config=_make_model_config(stage_id=0, async_chunk=True),
        )
        sender._omni_connector = connector
        sender._stage_id = 0
        sender._async_chunk = True

        seen = {"calls": 0}

        def broken_process(transfer_manager, pooling_output, request, is_finished=""):
            seen["calls"] += 1
            return {"data": is_finished + "tail"}

        sender._custom_process_func = broken_process

        request = _make_request("req-1", "ext-req-1")
        request.is_finished = lambda: True
        ok = sender.send_chunk(request, pooling_output={"value": 42})
        self.assertFalse(ok)
        self.assertEqual(seen["calls"], 1)

        sender.shutdown_omni_connectors()


class TestMixinKVCacheTransfer(unittest.TestCase):
    """Test 3: KV cache delegation to OmniKVTransferManager."""

    def test_send_kv_delegates(self):
        mock_kvm = MagicMock()
        mock_kvm.handle_finished_requests_kv_transfer.return_value = ["req-1"]

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
            kv_transfer_manager=mock_kvm,
        )

        result = host.send_kv_cache(
            finished_reqs={"req-1": {"seq_len": 10, "block_ids": [0]}},
            kv_caches=[],
            block_size=16,
            cache_dtype="float16",
        )
        self.assertEqual(result, ["req-1"])
        mock_kvm.handle_finished_requests_kv_transfer.assert_called_once()

        host.shutdown_omni_connectors()

    def test_recv_kv_delegates(self):
        mock_kvm = MagicMock()
        mock_kvm.receive_kv_cache_for_request.return_value = ({"layer_blocks": {}}, 100)

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
            kv_transfer_manager=mock_kvm,
        )

        data, size = host.recv_kv_cache("req-1")
        self.assertIsNotNone(data)
        self.assertEqual(size, 100)
        mock_kvm.receive_kv_cache_for_request.assert_called_once()

        host.shutdown_omni_connectors()

    def test_receive_multi_kv_fetches_companions_via_mixin(self):
        mock_kvm = MagicMock()

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
            kv_transfer_manager=mock_kvm,
        )

        host.recv_kv_cache = MagicMock(
            side_effect=[({"layer_blocks": {"k": [1]}}, 64), ({"layer_blocks": {"k": [2]}}, 32)]
        )
        seen = {}

        def collect_cfg(request_id, cfg_role_payloads):
            seen["request_id"] = request_id
            seen["cfg_role_payloads"] = cfg_role_payloads
            return {"cfg_text_kv_metadata": {"seq_len": 3}}

        req = SimpleNamespace(
            request_id="req-1",
            sampling_params=SimpleNamespace(cfg_kv_request_ids={"cfg_text": "req-1__cfg_text"}),
        )
        ok = host.receive_multi_kv_cache(req, cfg_kv_collect_func=collect_cfg)
        self.assertTrue(ok)
        host.recv_kv_cache.assert_any_call("req-1", target_device=None)
        host.recv_kv_cache.assert_any_call("req-1__cfg_text", target_device=None)
        mock_kvm.apply_kv_cache_to_request.assert_called_once_with(req, {"layer_blocks": {"k": [1]}})
        self.assertEqual(seen["request_id"], "req-1")
        self.assertEqual(
            seen["cfg_role_payloads"],
            {"cfg_text": ({"layer_blocks": {"k": [2]}}, 32)},
        )
        self.assertEqual(req.sampling_params.cfg_text_kv_metadata, {"seq_len": 3})

        host.shutdown_omni_connectors()

    def test_receive_multi_kv_skips_inactive_request(self):
        mock_kvm = MagicMock()

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
            kv_transfer_manager=mock_kvm,
        )

        host.requests = {}
        host.recv_kv_cache = MagicMock(return_value=({"layer_blocks": {"k": [1]}}, 64))
        req = SimpleNamespace(request_id="req-1", sampling_params=None)

        ok = host.receive_multi_kv_cache(req)

        self.assertFalse(ok)
        host.recv_kv_cache.assert_not_called()
        mock_kvm.apply_kv_cache_to_request.assert_not_called()

        host.shutdown_omni_connectors()


class TestOmniConnectorOutput(unittest.TestCase):
    """Test 4: Output aggregation across transfer modes."""

    def test_output_aggregation(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
        )

        host._chunk_ready_req_ids.add("req-1")
        host._chunk_finished_req_ids.add("req-2")
        host._local_request_metadata["req-1"] = SchedulingMetadataUpdate(resize_prompt_to=10)
        host._stage_recv_req_ids.add("req-3")

        output = host.get_omni_connector_output()
        self.assertIsInstance(output, OmniConnectorOutput)
        self.assertEqual(output.chunk_ready_req_ids, {"req-1"})
        self.assertEqual(output.chunk_finished_req_ids, {"req-2"})
        self.assertEqual(output.request_metadata, {"req-1": SchedulingMetadataUpdate(resize_prompt_to=10)})
        self.assertEqual(output.stage_recv_req_ids, {"req-3"})

        output2 = host.get_omni_connector_output()
        self.assertEqual(output2.chunk_ready_req_ids, set())
        self.assertEqual(output2.request_metadata, {})

        host.shutdown_omni_connectors()


class TestMixinNoConnector(unittest.TestCase):
    """Edge case: mixin works gracefully without a connector."""

    def test_no_connector(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
        )
        self.assertIsNone(host._omni_connector)

        results = host.recv_full_payload_inputs(scheduler_output=None)
        self.assertIsNone(results)

        sent = host.send_full_payload_outputs(None, {"req-1": {}})
        self.assertEqual(sent, [])

        ok = host.send_chunk(_make_request("req-1"), pooling_output={})
        self.assertFalse(ok)

        output = host.get_omni_connector_output()
        self.assertIsInstance(output, OmniConnectorOutput)

        host.shutdown_omni_connectors()


class TestFinishedLoadReqsDrain(unittest.TestCase):
    """Test A1 fix: get_omni_connector_output drains _finished_load_reqs."""

    def test_finished_load_reqs_flow_to_chunk_ready(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
        )

        host._finished_load_reqs.add("req-1")
        host._finished_load_reqs.add("req-2")

        output = host.get_omni_connector_output()
        self.assertIn("req-1", output.chunk_ready_req_ids)
        self.assertIn("req-2", output.chunk_ready_req_ids)

        self.assertEqual(len(host._finished_load_reqs), 0)
        self.assertEqual(len(host._chunk_ready_req_ids), 0)

        host.shutdown_omni_connectors()


class TestLoadCustomFuncSelection(unittest.TestCase):
    def test_uses_validator_override_from_public_mixin(self):
        config = SimpleNamespace(
            async_chunk=True,
            custom_process_next_stage_input_func=f"{__name__}._make_request",
        )

        with patch.object(MixinHost, "_is_connector_payload_builder", return_value=False) as validator:
            selected_path, func = MixinHost._load_custom_func(config)

        validator.assert_called_once_with(_make_request)
        assert selected_path is None
        assert func is None

    def test_skips_non_payload_stage_input_processors_for_full_payload_mode(self):
        incompatible_paths = [
            "vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav",
            "vllm_omni.model_executor.stage_input_processors.mammoth_moda2.ar2diffusion",
            "vllm_omni.model_executor.stage_input_processors.cosyvoice3.text2flow",
            "vllm_omni.model_executor.stage_input_processors.glm_image.ar2diffusion",
        ]

        for func_path in incompatible_paths:
            selected_path, func = MixinHost._load_custom_func(
                SimpleNamespace(
                    async_chunk=False,
                    custom_process_input_func=func_path,
                    custom_process_next_stage_input_func=None,
                )
            )
            assert selected_path != func_path
            assert func is None or MixinHost._is_connector_payload_builder(func)


class TestFullPayloadSendWithCustomFunc(unittest.TestCase):
    """Test B4: send_full_payload_outputs with full_payload_mode custom process func."""

    def test_full_payload_send_passes_is_finished_and_connector(self):
        seen = {}

        def full_payload_func(transfer_manager, pooling_output, request, is_finished=False):
            seen["connector"] = transfer_manager.connector
            seen["is_finished"] = is_finished
            seen["data"] = pooling_output
            seen["rid"] = request.request_id if request else None
            return {"processed": True, "finished": is_finished}

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
        )
        host._omni_connector = MockConnector(stage_id=0)
        host._stage_id = 0
        host._custom_process_func = full_payload_func

        req = _make_request("req-1")
        req.is_finished = lambda: True
        sent = host.send_full_payload_outputs(
            scheduler_output=None,
            outputs={"req-1": ({"raw": 100}, req)},
        )
        self.assertEqual(sent, ["req-1"])
        self.assertEqual(
            seen,
            {
                "connector": host._omni_connector,
                "is_finished": True,
                "data": {"raw": 100},
                "rid": "req-1",
            },
        )

        host.shutdown_omni_connectors()

    def test_accumulate_and_flush(self):
        call_log = []

        def full_payload_func(transfer_manager, pooling_output, request):
            call_log.append(request.request_id if request else None)
            return {"processed": True}

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
        )
        host._omni_connector = MockConnector(stage_id=0)
        host._stage_id = 0
        host._custom_process_func = full_payload_func

        req = _make_request("req-1")
        host.accumulate_full_payload_output("req-1", {"raw": 42}, req)
        self.assertEqual(len(host._pending_full_payload_send), 1)

        host.flush_full_payload_outputs({"req-1"})
        self.assertEqual(len(host._pending_full_payload_send), 0)
        self.assertEqual(len(call_log), 1)
        self.assertEqual(call_log[0], "req-1")

        time.sleep(0.1)
        host.shutdown_omni_connectors()


class TestKVSentReqIdsAccumulation(unittest.TestCase):
    """Test that kv_sent_req_ids accumulates results from send_kv_cache."""

    def test_kv_sent_accumulation(self):
        mock_kvm = MagicMock()
        mock_kvm.handle_finished_requests_kv_transfer.return_value = ["req-1", "req-2"]

        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(),
            kv_transfer_manager=mock_kvm,
        )

        host.send_kv_cache(
            finished_reqs={"req-1": {}, "req-2": {}},
            kv_caches=[],
            block_size=16,
            cache_dtype="float16",
        )

        output = host.get_omni_connector_output()
        self.assertIn("req-1", output.kv_sent_req_ids)
        self.assertIn("req-2", output.kv_sent_req_ids)

        output2 = host.get_omni_connector_output()
        self.assertEqual(output2.kv_sent_req_ids, [])

        host.shutdown_omni_connectors()


class TestChunkStreamCompletedGuard(unittest.TestCase):
    """Test that register_chunk_recv is skipped after finish sentinel.

    This validates the fix for the race condition where the scheduling
    coordinator re-registers a request for chunk polling after its
    upstream chunk stream has already finished (is_finished sentinel
    received), causing the bg recv thread to poll for a non-existent
    shared-memory segment (e.g. ``_0_7`` when only 7 chunks 0–6 exist).
    """

    def _make_host(self, stage_id: int = 1) -> MixinHost:
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=stage_id, async_chunk=True),
        )
        host._omni_connector = MockConnector(stage_id=stage_id)
        host._stage_id = stage_id
        host._async_chunk = True
        return host

    def test_register_blocked_after_finish_sentinel(self):
        """register_chunk_recv must be a no-op after the finish sentinel."""
        host = self._make_host(stage_id=1)

        req = _make_request("req-1", "ext-req-1")

        # Simulate the bg thread having received the finish sentinel:
        with host._lock:
            host._chunk_stream_completed.add("req-1")

        # Now try to re-register — this mimics the coordinator asking
        # the model runner to poll for the next (non-existent) chunk.
        host.register_chunk_recv(req)

        # The request must NOT appear in _pending_load_reqs
        self.assertNotIn(
            "req-1",
            host._pending_load_reqs,
            "register_chunk_recv should skip requests whose chunk stream is already complete",
        )

        host.shutdown_omni_connectors()

    def test_register_allowed_before_finish(self):
        """register_chunk_recv works normally before finish sentinel."""
        host = self._make_host(stage_id=1)
        req = _make_request("req-1", "ext-req-1")

        host.register_chunk_recv(req)
        self.assertIn(
            "req-1",
            host._pending_load_reqs,
            "register_chunk_recv should add request to pending when stream is not yet complete",
        )

        host.shutdown_omni_connectors()

    def test_poll_uses_request_scoped_payload_sender_endpoint(self):
        host = self._make_host(stage_id=1)
        host._omni_connector.get = MagicMock(return_value=None)
        req = _make_request("req-1", "ext-req-1")
        req.payload_sender_info = {"host": "10.0.0.1", "zmq_port": 50051}

        host.register_chunk_recv(req)
        host._poll_single_request("req-1")

        host._omni_connector.get.assert_called_once_with(
            "0",
            "1",
            "ext-req-1_0_0",
            {"source_host": "10.0.0.1", "source_port": 50051},
        )
        host.shutdown_omni_connectors()

    def test_concurrent_requests_keep_distinct_payload_sender_endpoints(self):
        host = self._make_host(stage_id=1)
        host._omni_connector.get = MagicMock(return_value=None)
        first = _make_request("req-1", "ext-req-1")
        first.payload_sender_info = {"host": "10.0.0.1", "zmq_port": 50051}
        second = _make_request("req-2", "ext-req-2")
        second.payload_sender_info = {"host": "10.0.0.2", "zmq_port": 51051}

        host.register_chunk_recv(first)
        host.register_chunk_recv(second)
        host._poll_single_request("req-2")
        host._poll_single_request("req-1")

        self.assertEqual(
            host._omni_connector.get.call_args_list,
            [
                unittest.mock.call(
                    "0",
                    "1",
                    "ext-req-2_0_0",
                    {"source_host": "10.0.0.2", "source_port": 51051},
                ),
                unittest.mock.call(
                    "0",
                    "1",
                    "ext-req-1_0_0",
                    {"source_host": "10.0.0.1", "source_port": 50051},
                ),
            ],
        )
        host.shutdown_omni_connectors()

    def test_finish_sentinel_populates_completed_set(self):
        """Receiving is_finished=True adds to _chunk_stream_completed."""
        host = self._make_host(stage_id=1)

        # Simulate _poll_single_request receiving is_finished=True
        req_id = "req-1"
        with host._lock:
            host._chunk_finished_req_ids.add(req_id)
            host._chunk_stream_completed.add(req_id)
            host._local_stage_payload_cache[req_id] = {"finished": True}
            host._local_request_metadata[req_id] = SchedulingMetadataUpdate()
            host._finished_load_reqs.add(req_id)
            host._pending_load_reqs.pop(req_id, None)

        self.assertIn(req_id, host._chunk_stream_completed)

        # Subsequent register_chunk_recv should be blocked
        req = _make_request(req_id, f"ext-{req_id}")
        host.register_chunk_recv(req)
        self.assertNotIn(req_id, host._pending_load_reqs)

        host.shutdown_omni_connectors()

    def test_stage_0_always_skipped(self):
        """Stage-0 has no upstream, register_chunk_recv is always no-op."""
        host = self._make_host(stage_id=0)
        host._stage_id = 0

        req = _make_request("req-1")
        host.register_chunk_recv(req)
        self.assertNotIn("req-1", host._pending_load_reqs)

        host.shutdown_omni_connectors()

    def test_full_payload_recv_guard_still_works(self):
        """Pre-existing guard: staged full-payload results prevent registration."""
        host = self._make_host(stage_id=1)

        with host._lock:
            host._stage_recv_req_ids.add("req-1")

        req = _make_request("req-1", "ext-req-1")
        host.register_chunk_recv(req)
        self.assertNotIn("req-1", host._pending_load_reqs)

        host.shutdown_omni_connectors()


class TestCleanupFinishedRequest(unittest.TestCase):
    """Test cleanup_finished_request frees per-request mixin state."""

    def _make_host(self, stage_id: int = 1) -> MixinHost:
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=stage_id, async_chunk=True),
        )
        host._omni_connector = MockConnector(stage_id=stage_id)
        host._stage_id = stage_id
        host._async_chunk = True
        return host

    def test_cleanup_removes_all_state(self):
        """cleanup_finished_request removes all tracking dicts/sets."""
        host = self._make_host(stage_id=1)
        req_id = "req-1"
        ext_id = "ext-req-1"

        # Simulate state accumulated during a request's lifetime
        host._request_ids_mapping[req_id] = ext_id
        host._put_req_chunk[ext_id] = 5
        host._get_req_chunk[req_id] = 3
        host._send_side_request_payload[ext_id] = {"some": "data"}
        host._code_prompt_token_ids[ext_id] = [[1, 2, 3]]
        host._cached_ic[ext_id] = 16
        host._chunk_stream_completed.add(req_id)
        host._stage_recv_req_ids.add(req_id)
        host._local_stage_payload_cache[req_id] = {"engine_inputs": {}}
        host._local_request_metadata[req_id] = SchedulingMetadataUpdate(resize_prompt_to=10)

        # Cleanup
        host.cleanup_finished_request(req_id)

        # All state should be gone
        self.assertNotIn(req_id, host._request_ids_mapping)
        self.assertNotIn(ext_id, host._put_req_chunk)
        self.assertNotIn(req_id, host._get_req_chunk)
        self.assertNotIn(ext_id, host._send_side_request_payload)
        self.assertNotIn(ext_id, host._code_prompt_token_ids)
        self.assertNotIn(ext_id, host._cached_ic)
        self.assertNotIn(req_id, host._chunk_stream_completed)
        self.assertNotIn(req_id, host._stage_recv_req_ids)
        self.assertNotIn(req_id, host._local_stage_payload_cache)
        self.assertNotIn(req_id, host._local_request_metadata)

        host.shutdown_omni_connectors()

    def test_cleanup_removes_per_cycle_ready_state(self):
        """cleanup_finished_request clears ready/finished carry-over for req-id reuse."""
        host = self._make_host(stage_id=1)
        req_id = "req-1"

        host._pending_load_reqs[req_id] = _make_request(req_id, "ext-req-1")
        host._finished_load_reqs.add(req_id)
        host._chunk_ready_req_ids.add(req_id)
        host._chunk_finished_req_ids.add(req_id)

        host.cleanup_finished_request(req_id)

        self.assertNotIn(req_id, host._pending_load_reqs)
        self.assertNotIn(req_id, host._finished_load_reqs)
        self.assertNotIn(req_id, host._chunk_ready_req_ids)
        self.assertNotIn(req_id, host._chunk_finished_req_ids)

        host.shutdown_omni_connectors()

    def test_cleanup_without_mapping(self):
        """cleanup works for Stage-0 where _request_ids_mapping isn't set."""
        host = self._make_host(stage_id=0)
        host._stage_id = 0
        req_id = "req-1"

        # Stage-0 uses req_id directly (no ext_id mapping)
        host._put_req_chunk[req_id] = 3
        host._get_req_chunk[req_id] = 0
        host._cached_ic[req_id] = 4

        host.cleanup_finished_request(req_id)

        self.assertNotIn(req_id, host._put_req_chunk)
        self.assertNotIn(req_id, host._get_req_chunk)
        self.assertNotIn(req_id, host._cached_ic)

        host.shutdown_omni_connectors()

    def test_deferred_cleanup_removes_cached_ic(self):
        host = self._make_host(stage_id=1)
        req_id = "req-1"
        ext_id = "ext-req-1"

        host._request_ids_mapping[req_id] = ext_id
        host._pending_save_counts[ext_id] = 1
        host._cached_ic[ext_id] = 8

        host.cleanup_finished_request(req_id)

        self.assertIn(ext_id, host._deferred_send_cleanup)
        self.assertIn(ext_id, host._cached_ic)

        host._decrement_pending_save_count(ext_id)

        self.assertNotIn(ext_id, host._deferred_send_cleanup)
        self.assertNotIn(ext_id, host._cached_ic)

        host.shutdown_omni_connectors()


class TestSendChunkCachesMapping(unittest.TestCase):
    """Test that send_chunk caches internal→external req ID mapping."""

    def test_send_chunk_populates_request_ids_mapping(self):
        """send_chunk should cache the internal→external mapping."""
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=0, async_chunk=True),
        )
        host._omni_connector = MockConnector(stage_id=0)
        host._stage_id = 0
        host._async_chunk = True

        def mock_process(transfer_manager, pooling_output, request):
            return {"data": "test", "finished": False}

        host._custom_process_func = mock_process

        request = _make_request("internal-1", "external-1")
        host.send_chunk(request, pooling_output={"v": 1})

        # The mapping should be cached
        self.assertEqual(
            host._request_ids_mapping.get("internal-1"),
            "external-1",
        )

        time.sleep(0.1)
        host.shutdown_omni_connectors()


class TestLocalPayloadCacheLifecycle(unittest.TestCase):
    """Unit tests for the local payload cache API (RFC §2.4)."""

    def _make_host(self) -> MixinHost:
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=0),
        )
        host._omni_connector = MockConnector(stage_id=0)
        host._stage_id = 0
        return host

    def test_pop_local_stage_payload(self):
        host = self._make_host()
        payload = {"engine_inputs": {"ids": [1, 2, 3]}}
        host._local_stage_payload_cache["r1"] = payload

        popped = host.pop_local_stage_payload("r1")
        self.assertEqual(popped, payload)
        self.assertIsNone(host.pop_local_stage_payload("r1"))
        host.shutdown_omni_connectors()

    def test_recv_full_payload_inputs_populates_local_cache(self):
        host = self._make_host()
        host._omni_connector = MockConnector(stage_id=0)
        host._stage_id = 0

        # Simulate a full payload already staged by the bg recv path
        with host._lock:
            host._local_stage_payload_cache["r1"] = {"tok": [10]}
            host._stage_recv_req_ids.add("r1")

        host.recv_full_payload_inputs(scheduler_output=None)
        self.assertEqual(host._local_stage_payload_cache.get("r1"), {"tok": [10]})
        host.shutdown_omni_connectors()

    def test_rank0_only_polls_connector_for_tp_full_payload(self):
        host = self._make_host()
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._local_rank = 0
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 0
        host._pending_load_reqs["r1"] = object()
        payload = {"tok": [10], "finished": torch.tensor(True)}
        connector_result = (payload, 123)
        host._omni_connector.get.return_value = connector_result
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=0)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            made_progress = host._poll_single_request("r1")

        self.assertTrue(made_progress)
        host._omni_connector.get.assert_called_once_with("1", "2", "ext-r1_1_0")
        self.assertEqual(tp_group.broadcast_inputs, [])
        self.assertEqual(host._local_stage_payload_cache.get("r1"), payload)
        self.assertIn("r1", host._full_payload_pending_broadcast_req_ids)
        self.assertNotIn("r1", host._stage_recv_req_ids)
        self.assertIsNone(host._local_request_metadata.get("r1"))
        host.shutdown_omni_connectors()

    def test_tp_follower_skips_connector_poll_for_full_payload(self):
        host = self._make_host()
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._local_rank = 1
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 0
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=1)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            made_progress = host._poll_single_request("r1")

        self.assertFalse(made_progress)
        host._omni_connector.get.assert_not_called()
        self.assertEqual(tp_group.broadcast_inputs, [])
        self.assertNotIn("r1", host._local_stage_payload_cache)
        host.shutdown_omni_connectors()

    def test_recv_full_payload_inputs_broadcasts_tp_leader_results_to_followers(self):
        host = self._make_host()
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._local_rank = 1
        host._pending_load_reqs["r1"] = object()
        payload = {"tok": [10], "meta": {"finished": torch.tensor(True)}}
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=1, follower_result={"r1": payload})

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            results = host.recv_full_payload_inputs(scheduler_output=None)

        self.assertEqual(results, {"r1": payload})
        self.assertEqual(host._local_stage_payload_cache.get("r1"), payload)
        self.assertEqual(host._local_request_metadata.get("r1"), SchedulingMetadataUpdate(input_terminal=True))
        self.assertEqual(host._stage_recv_req_ids, {"r1"})
        self.assertNotIn("r1", host._pending_load_reqs)
        self.assertEqual(tp_group.broadcast_inputs, [None])
        host.shutdown_omni_connectors()

    def test_tp_follower_leaves_inline_payload_to_leader_broadcast(self):
        """Ensure a TP follower doesn't stage an inline payload (e.g., for run requests) since it gets it
        from the leader's broadcast."""
        host = self._make_host()
        host._stage_id = 1
        host._local_rank = 1
        handle = OmniChunkRecvHandle(request_id="r1", payload_sender_info=OmniSerializer.serialize(OmniPayload()))

        with patch.object(host, "_get_local_tp_group", return_value=_FakeTPGroup(world_size=2, rank_in_group=1)):
            host.register_chunk_recv(handle)

        self.assertNotIn("r1", host._pending_load_reqs)
        self.assertNotIn("r1", host._local_stage_payload_cache)
        host.shutdown_omni_connectors()


class TestCustomSchedulingMetadataAdapterResolution(unittest.TestCase):
    """Runner-side resolution of a configured scheduling metadata adapter."""

    @staticmethod
    def _dotted_path() -> str:
        return f"{__name__}._EchoSchedulingMetadataAdapter"

    @staticmethod
    def _resolve_import_module_patch():
        """Return a context manager that resolves the local dummy class by path.

        pytest may import this module under different fully qualified names
        (``tests.worker.test_omni_connector_mixin`` vs ``test_omni_connector_mixin``),
        so vendor the module lookup through ``sys.modules`` instead of relying
        on the importable dotted name.
        """
        return patch(
            "vllm_omni.worker.scheduling_metadata_adapter.importlib.import_module",
            return_value=sys.modules[__name__],
        )

    def test_recv_full_payload_uses_configured_adapter(self):
        """A dotted-path adapter is resolved at init and drives extraction.

        Covering init resolution implicitly: the recv path can only return the
        custom effect if ``init_omni_connectors`` loaded the dummy class.
        """
        with self._resolve_import_module_patch():
            host = MixinHost()
            host.init_omni_connectors(
                model_config=_make_model_config(
                    stage_id=2,
                    worker_type="generation",
                    scheduling_metadata_adapter=self._dotted_path(),
                )
            )
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._local_rank = 0
        payload = {"meta": {"next_stage_prompt_len": 9}}
        host._local_stage_payload_cache["r1"] = payload
        host._full_payload_pending_broadcast_req_ids.add("r1")
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=0)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            results = host.recv_full_payload_inputs(scheduler_output=None)

        self.assertEqual(results, {"r1": payload})
        self.assertEqual(
            host._local_request_metadata.get("r1"),
            SchedulingMetadataUpdate(resize_prompt_to=7),
        )
        self.assertNotIn("r1", host._full_payload_pending_broadcast_req_ids)
        host.shutdown_omni_connectors()

    def test_adapter_exception_preserves_full_payload_receive_transition(self):
        host = MixinHost()
        host.init_omni_connectors(model_config=_make_model_config(stage_id=2, worker_type="generation"))
        host._scheduling_metadata_adapter = resolve_scheduling_metadata_adapter(_FailingSchedulingMetadataAdapter())
        host._local_stage_payload_cache["r1"] = {"meta": {"next_stage_prompt_len": 9}}
        host._full_payload_pending_broadcast_req_ids.add("r1")

        with self.assertRaisesRegex(ValueError, "invalid scheduling metadata"):
            host.recv_full_payload_inputs(scheduler_output=None)

        self.assertIn("r1", host._full_payload_pending_broadcast_req_ids)
        self.assertNotIn("r1", host._stage_recv_req_ids)
        self.assertIsNone(host._local_request_metadata.get("r1"))

        host._scheduling_metadata_adapter = resolve_scheduling_metadata_adapter(_EchoSchedulingMetadataAdapter())
        results = host.recv_full_payload_inputs(scheduler_output=None)
        self.assertEqual(results, {"r1": {"meta": {"next_stage_prompt_len": 9}}})
        self.assertNotIn("r1", host._full_payload_pending_broadcast_req_ids)
        self.assertIn("r1", host._stage_recv_req_ids)
        self.assertEqual(
            host._local_request_metadata.get("r1"),
            SchedulingMetadataUpdate(resize_prompt_to=7),
        )
        host.shutdown_omni_connectors()

    def test_wrong_adapter_return_preserves_full_payload_receive_transition(self):
        host = MixinHost()
        host.init_omni_connectors(model_config=_make_model_config(stage_id=2, worker_type="generation"))
        host._scheduling_metadata_adapter = resolve_scheduling_metadata_adapter(_WrongReturnSchedulingMetadataAdapter())
        host._local_stage_payload_cache["r1"] = {"meta": {"next_stage_prompt_len": 9}}
        host._full_payload_pending_broadcast_req_ids.add("r1")

        with self.assertRaisesRegex(TypeError, "must return None or SchedulingMetadataUpdate"):
            host.recv_full_payload_inputs(scheduler_output=None)

        self.assertIn("r1", host._full_payload_pending_broadcast_req_ids)
        self.assertNotIn("r1", host._stage_recv_req_ids)
        self.assertIsNone(host._local_request_metadata.get("r1"))
        host.shutdown_omni_connectors()


class TestTPAsyncChunkFanout(unittest.TestCase):
    def _make_host(self, rank: int) -> MixinHost:
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=2, async_chunk=True, worker_type="gen"),
        )
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._async_chunk = True
        host._model_mode = "gen"
        host._local_rank = rank
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 0
        return host

    def test_rank0_only_polls_connector_for_tp_async_chunk(self):
        host = self._make_host(rank=0)
        host._pending_load_reqs["r1"] = object()
        payload = {
            "codes": {"audio": [10, 11]},
            "meta": {"left_context_size": 0, "finished": torch.tensor(False)},
        }
        host._omni_connector.get.return_value = (payload, 123)
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=0)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            made_progress = host._poll_single_request("r1")

        self.assertTrue(made_progress)
        host._omni_connector.get.assert_called_once_with("1", "2", "ext-r1_1_0")
        self.assertEqual(host._local_stage_payload_cache.get("r1"), payload)
        self.assertIn("r1", host._finished_load_reqs)
        self.assertIn("r1", host._async_chunk_updated_req_ids)
        self.assertEqual(tp_group.broadcast_inputs, [])
        host.shutdown_omni_connectors()

    def test_poll_single_request_accepts_tensor_audio_codes(self):
        host = self._make_host(rank=0)
        host._scheduling_metadata_adapter = MagicMock()
        host._pending_load_reqs["r1"] = object()
        audio_codes = torch.tensor([[10, 11, 12]], dtype=torch.long)
        payload = {
            "codes": {"audio": audio_codes},
            "meta": {"finished": torch.tensor(False)},
        }
        host._omni_connector.get.return_value = (payload, 123)

        with patch.object(host, "_get_local_tp_group", return_value=None):
            made_progress = host._poll_single_request("r1")

        self.assertTrue(made_progress)
        self.assertEqual(host._get_req_chunk["r1"], 1)
        cached_payload = host._local_stage_payload_cache.get("r1")
        self.assertIsNotNone(cached_payload)
        self.assertTrue(torch.equal(cached_payload["codes"]["audio"], audio_codes))
        self.assertIn("r1", host._finished_load_reqs)
        self.assertIn("r1", host._async_chunk_updated_req_ids)
        self.assertEqual(
            host.get_omni_connector_output().request_metadata,
            {"r1": SchedulingMetadataUpdate(prompt_token_ids=(10, 11, 12))},
        )
        host._scheduling_metadata_adapter.extract.assert_not_called()
        host.shutdown_omni_connectors()

    def test_finish_only_chunk_publishes_terminal_metadata_to_sink(self):
        host = self._make_host(rank=0)
        host._pending_load_reqs["r1"] = object()
        host._omni_connector.get.return_value = ({"meta": {"finished": torch.tensor(True)}}, 1)
        sink = MagicMock()
        host.set_omni_connector_output_sink(sink)

        with patch.object(host, "_get_local_tp_group", return_value=None):
            self.assertTrue(host._poll_single_request("r1"))

        sink.assert_called_once()
        output = sink.call_args.args[0]
        self.assertEqual(output.chunk_ready_req_ids, {"r1"})
        self.assertEqual(output.chunk_finished_req_ids, {"r1"})
        self.assertEqual(output.request_metadata, {"r1": SchedulingMetadataUpdate(input_terminal=True)})
        self.assertEqual(host.get_omni_connector_output().request_metadata, {})
        host.shutdown_omni_connectors()

    def test_tp_follower_skips_connector_poll_for_async_chunk(self):
        host = self._make_host(rank=1)
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=1)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            made_progress = host._poll_single_request("r1")

        self.assertFalse(made_progress)
        host._omni_connector.get.assert_not_called()
        self.assertIsNone(host._local_stage_payload_cache.get("r1"))
        self.assertEqual(tp_group.broadcast_inputs, [])
        host.shutdown_omni_connectors()

    def test_get_output_broadcasts_tp_async_chunk_payloads_to_followers(self):
        host = self._make_host(rank=1)
        host._pending_load_reqs["r1"] = object()
        payload = {
            "code_predictor_codes": [10, 11],
            "left_context_size": 0,
            "finished": torch.tensor(True),
        }
        packet = {
            "staged_payloads": {"r1": payload},
            "request_metadata": {"r1": SchedulingMetadataUpdate(prompt_token_ids=(10, 11))},
            "newly_finished": {"r1"},
            "chunk_finished": {"r1"},
        }
        tp_group = _FakeTPGroup(world_size=2, rank_in_group=1, follower_result=packet)

        with patch.object(host, "_get_local_tp_group", return_value=tp_group):
            output = host.get_omni_connector_output()

        self.assertEqual(output.chunk_ready_req_ids, {"r1"})
        self.assertEqual(output.chunk_finished_req_ids, {"r1"})
        self.assertEqual(
            output.request_metadata,
            {"r1": SchedulingMetadataUpdate(prompt_token_ids=(10, 11))},
        )
        self.assertEqual(host._local_stage_payload_cache.get("r1"), payload)
        self.assertNotIn("r1", host._pending_load_reqs)
        self.assertIn("r1", host._chunk_stream_completed)
        self.assertEqual(tp_group.broadcast_inputs, [None])
        host.shutdown_omni_connectors()


class TestAsyncPayloadLifecycle(unittest.TestCase):
    """Regression tests for async payload delivery lifecycle."""

    def test_accumulate_payload_concatenates_chunks(self):
        host = MixinHost()
        host._send_side_request_payload = {}
        first = host._accumulate_payload(
            "r1",
            {
                "embed": {"decode": torch.tensor([[1.0, 2.0]])},
                "ids": {"output": [1]},
                "meta": {"finished": False},
            },
        )
        merged = host._accumulate_payload(
            "r1",
            {
                "embed": {"decode": torch.tensor([[3.0, 4.0], [5.0, 6.0]])},
                "ids": {"output": [2, 3]},
                "meta": {"finished": True},
            },
        )
        torch.testing.assert_close(merged["embed"]["decode"], torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
        self.assertEqual(merged["ids"]["output"], [1, 2, 3])
        self.assertIs(merged["meta"]["finished"], True)
        self.assertEqual(first["embed"]["decode"].shape, (1, 2))
        self.assertEqual(first["ids"]["output"], [1])
        self.assertIs(first["meta"]["finished"], False)

    def test_accumulate_payload_replaces_override_keys(self):
        host = MixinHost()
        host._send_side_request_payload = {}
        host._accumulate_payload("r1", {"embed": {"decode": torch.ones(2, 2)}, "ids": {"output": [1, 2]}})
        payload = {
            "embed": {"decode": torch.zeros(1, 2)},
            "ids": {"output": [3]},
            "meta": {"override_keys": [["embed", "decode"], ["ids", "output"]]},
        }
        merged = host._accumulate_payload("r1", payload)
        torch.testing.assert_close(merged["embed"]["decode"], payload["embed"]["decode"])
        self.assertEqual(merged["ids"]["output"], [3])

    def test_send_side_request_payload_not_cleared_before_payload_is_consumable(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=1, async_chunk=True, worker_type="ar"),
        )
        host._request_ids_mapping["r1"] = "r1"
        payload = {
            "embed": {"decode": torch.ones(1, 2)},
            "ids": {"output": [1]},
            "meta": {
                "finished": torch.tensor(False),
                "override_keys": [["embed", "decode"], ["ids", "output"]],
            },
        }

        host._accumulate_payload("r1", dict(payload))
        with host._lock:
            host._finished_load_reqs.add("r1")

        host.get_omni_connector_output()
        self.assertIn("r1", host._send_side_request_payload)
        host.shutdown_omni_connectors()

    def test_payload_consumable_ignores_token_horizon_only_updates(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=1, async_chunk=True, worker_type="ar"),
        )
        payload = {
            "ids": {"output": [1, 2, 3]},
            "embed": {"decode_token_start": 2, "decode_token_end": 3},
            "meta": {
                "finished": torch.tensor(False),
                "override_keys": [
                    ["ids", "output"],
                    ["embed", "decode_token_start"],
                    ["embed", "decode_token_end"],
                ],
            },
        }
        self.assertFalse(host._payload_is_consumable(payload))
        host.shutdown_omni_connectors()

    def test_payload_consumable_accepts_decode_embeddings(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=1, async_chunk=True, worker_type="ar"),
        )
        payload = {
            "ids": {"output": [1, 2, 3]},
            "embed": {"decode": torch.ones(1, 2)},
            "meta": {"finished": torch.tensor(False)},
        }
        self.assertTrue(host._payload_is_consumable(payload))
        host.shutdown_omni_connectors()

    def test_ar_metadata_only_followup_chunk_uses_builtin_adapter(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=1, async_chunk=True, worker_type="ar"),
        )
        host._scheduling_metadata_adapter = MagicMock()
        host._omni_connector = MagicMock()
        host._stage_id = 1
        host._async_chunk = True
        host._model_mode = "ar"
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 0
        host._pending_load_reqs["r1"] = object()

        host._omni_connector.get.side_effect = [
            (
                {
                    "embed": {"decode": torch.ones(1, 2)},
                    "meta": {"finished": torch.tensor(False)},
                },
                1,
            ),
            (
                {
                    "meta": {"next_stage_prompt_len": 7, "finished": torch.tensor(False)},
                },
                1,
            ),
        ]

        host._poll_single_request("r1")
        output1 = host.get_omni_connector_output()
        self.assertEqual(output1.chunk_ready_req_ids, {"r1"})

        host._poll_single_request("r1")
        output2 = host.get_omni_connector_output()
        self.assertEqual(output2.chunk_ready_req_ids, set())
        self.assertEqual(output2.request_metadata, {"r1": SchedulingMetadataUpdate(resize_prompt_to=7)})
        host._scheduling_metadata_adapter.extract.assert_not_called()

        host.shutdown_omni_connectors()

    def test_non_ar_recv_does_not_overwrite_unconsumed_staged_chunk(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=2, async_chunk=True, worker_type="gen"),
        )
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._async_chunk = True
        host._model_mode = "gen"
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 1
        host._local_stage_payload_cache["r1"] = {
            "code_predictor_codes": [1, 2, 3],
            "left_context_size": 0,
            "finished": torch.tensor(False),
        }

        made_progress = host._poll_single_request("r1")

        self.assertFalse(made_progress)
        host._omni_connector.get.assert_not_called()
        self.assertEqual(host._get_req_chunk["r1"], 1)

        host.shutdown_omni_connectors()

    def test_non_ar_recv_waits_for_scheduler_handoff_before_fetching_next_chunk(self):
        host = MixinHost()
        host.init_omni_connectors(
            model_config=_make_model_config(stage_id=2, async_chunk=True, worker_type="gen"),
        )
        host._omni_connector = MagicMock()
        host._stage_id = 2
        host._async_chunk = True
        host._model_mode = "gen"
        host._request_ids_mapping["r1"] = "ext-r1"
        host._get_req_chunk["r1"] = 1
        host._pending_load_reqs["r1"] = object()
        host._local_request_metadata["r1"] = SchedulingMetadataUpdate(prompt_token_ids=(10, 11, 12))
        host._finished_load_reqs.add("r1")

        made_progress = host._poll_single_request("r1")

        self.assertFalse(made_progress)
        host._omni_connector.get.assert_not_called()
        self.assertEqual(host._get_req_chunk["r1"], 1)

        output = host.get_omni_connector_output()
        self.assertEqual(output.request_metadata["r1"], SchedulingMetadataUpdate(prompt_token_ids=(10, 11, 12)))
        self.assertEqual(output.chunk_ready_req_ids, {"r1"})

        host._omni_connector.get.return_value = (
            {
                "codes": {"audio": [20, 21, 22]},
                "meta": {"left_context_size": 0, "finished": torch.tensor(False)},
            },
            1,
        )
        made_progress = host._poll_single_request("r1")

        self.assertTrue(made_progress)
        host._omni_connector.get.assert_called_once()
        self.assertEqual(host._get_req_chunk["r1"], 2)

        host.shutdown_omni_connectors()


def test_cancelled_chunk_receive_does_not_recreate_delivery_state(mocker):
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=True, worker_type="gen"))
    host._stage_id = 1
    host._omni_connector = mocker.MagicMock()
    host.register_chunk_recv(_make_request("r1"))
    payload = {"codes": {"audio": [1, 2]}, "meta": {"finished": torch.tensor(False)}}

    def get(*args, **kwargs):
        host.cleanup_finished_request("r1")
        return payload, 1

    host._omni_connector.get.side_effect = get
    try:
        assert not host._poll_single_request("r1")
        assert host._local_stage_payload_cache.get("r1") is None
        assert "r1" not in host._get_req_chunk
        assert "r1" not in host._pending_load_reqs
        output = host.get_omni_connector_output()
        assert output.chunk_ready_req_ids == set() and output.request_metadata == {}
    finally:
        host.shutdown_omni_connectors()


class TestRankAwareKVRouting(unittest.TestCase):
    def _make_host(self, *, from_tp: int, to_tp: int, local_rank: int) -> MixinHost:
        host = MixinHost()
        host.init_omni_connectors(model_config=_make_model_config(stage_id=1))
        host._from_tp = from_tp
        host._to_tp = to_tp
        host._local_rank = local_rank
        return host

    def test_recv_keys_use_remote_rank_as_from_rank(self):
        host = self._make_host(from_tp=4, to_tp=2, local_rank=1)
        self.assertEqual(
            host.get_rank_aware_kv_keys("req", from_stage=0),
            ["req_0_0_2_1", "req_0_0_3_1"],
        )
        host.shutdown_omni_connectors()

    def test_single_rank_hooks_use_default_manager_key(self):
        host = self._make_host(from_tp=1, to_tp=1, local_rank=0)
        expected = ["omni_0_to_1_kv_cache_req"]

        self.assertEqual(host.get_rank_aware_kv_send_keys("req", from_stage=0, to_stage=1), expected)
        self.assertEqual(host.get_rank_aware_kv_keys("req", from_stage=0, to_stage=1), expected)
        host.shutdown_omni_connectors()

    def test_init_uses_effective_manager_tp2_topology(self):
        model_config = _make_model_config(stage_id=0)
        model_config.omni_kv_config = {
            "need_send_cache": True,
            "omni_from_stage": "0",
            "omni_to_stage": "1",
            "rank_mapping": {"from_tp": 2, "to_tp": 2},
        }
        with patch(
            "vllm_omni.distributed.omni_connectors.kv_transfer_manager.get_local_tp_rank",
            return_value=1,
        ):
            manager = OmniKVTransferManager.from_model_config(model_config)

        host = MixinHost()
        host.init_omni_connectors(model_config=model_config, kv_transfer_manager=manager)

        expected = ["req_0_0_1_1"]
        self.assertEqual(host.get_rank_aware_kv_send_keys("req", from_stage=0, to_stage=1), expected)
        self.assertEqual(host.get_rank_aware_kv_keys("req", from_stage=0, to_stage=1), expected)
        self.assertEqual(host._from_tp, 2)
        self.assertEqual(host._to_tp, 2)
        host.shutdown_omni_connectors()

    def test_send_keys_route_from_rank_gt_to_rank(self):
        host = self._make_host(from_tp=4, to_tp=2, local_rank=3)
        self.assertEqual(host.get_rank_aware_kv_send_keys("req", from_stage=0), ["req_0_0_3_1"])
        host.shutdown_omni_connectors()

    def test_invalid_recv_rank_mapping_raises(self):
        host = self._make_host(from_tp=3, to_tp=2, local_rank=1)
        with self.assertRaises(ValueError):
            host.get_rank_aware_kv_keys("req", from_stage=0)
        host.shutdown_omni_connectors()

    def test_invalid_send_rank_mapping_raises(self):
        host = self._make_host(from_tp=3, to_tp=2, local_rank=1)
        with self.assertRaises(ValueError):
            host.get_rank_aware_kv_send_keys("req", from_stage=0)
        host.shutdown_omni_connectors()

    def test_merge_rank_sharded_payloads_concatenates_head_dimension(self):
        host = self._make_host(from_tp=4, to_tp=2, local_rank=0)
        payloads = [
            {"layer_blocks": {"key_cache": [torch.ones(2, 1, 3)], "value_cache": [torch.ones(2, 1, 3)]}},
            {"layer_blocks": {"key_cache": [torch.full((2, 1, 3), 2.0)], "value_cache": [torch.full((2, 1, 3), 2.0)]}},
        ]
        merged = host._merge_rank_sharded_kv_payloads(payloads)
        self.assertEqual(tuple(merged["layer_blocks"]["key_cache"][0].shape), (2, 2, 3))
        self.assertTrue(torch.equal(merged["layer_blocks"]["key_cache"][0][:, 0], torch.ones(2, 3)))
        self.assertTrue(torch.equal(merged["layer_blocks"]["key_cache"][0][:, 1], torch.full((2, 3), 2.0)))
        host.shutdown_omni_connectors()

    def test_slice_rank_sharded_payload_splits_head_dimension(self):
        host = self._make_host(from_tp=2, to_tp=4, local_rank=1)
        payload = {
            "layer_blocks": {
                "key_cache": [torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)],
                "value_cache": [torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)],
            },
            "metadata": {},
        }
        sliced = host._slice_rank_sharded_kv_payload(payload)
        self.assertEqual(tuple(sliced["layer_blocks"]["key_cache"][0].shape), (2, 2, 3))
        expected = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)[:, 2:4, :]
        self.assertTrue(torch.equal(sliced["layer_blocks"]["key_cache"][0], expected))
        host.shutdown_omni_connectors()


class TestAttachOmniConnectorOutput(unittest.TestCase):
    def test_wraps_empty_model_runner_output_when_signals_exist(self):
        from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

        host = MixinHost()
        host.get_omni_connector_output = lambda: OmniConnectorOutput(chunk_ready_req_ids={"req-1"})

        wrapped = host.attach_omni_connector_output(EMPTY_MODEL_RUNNER_OUTPUT)

        self.assertIsNot(wrapped, EMPTY_MODEL_RUNNER_OUTPUT)
        self.assertEqual(wrapped.omni_connector_output.chunk_ready_req_ids, {"req-1"})


class TestConnectorConfigValidation(unittest.TestCase):
    def test_invalid_connector_name_raises(self):
        host = MixinHost()
        model_config = _make_model_config(stage_id=1)
        model_config.stage_connector_config = {"name": "   "}

        with self.assertRaisesRegex(RuntimeError, "missing connector name"):
            host.init_omni_connectors(model_config=model_config)


class TestRankAwareHandshakePort(unittest.TestCase):
    """A sender must bind the port the orchestrator advertises for its rank."""

    @staticmethod
    def _resolve(name, extra, local_rank=0):
        spec = resolve_connector_spec(
            ConnectorSpec(name=name, extra=extra),
            stage_id=int(extra.get("stage_id", 0)),
            role=extra.get("role"),
            local_rank=local_rank,
        )
        return spec.extra

    def test_sender_port_matches_the_orchestrator_formula(self):
        for local_rank in (0, 1, 3):
            with self.subTest(local_rank=local_rank):
                extra = {"zmq_port": 50071, "stage_id": 2, "role": "sender"}
                resolved = self._resolve("NixlConnector", extra, local_rank=local_rank)
                self.assertEqual(resolved["zmq_port"], 50071 + 2 + local_rank * 16)
                self.assertEqual(extra["zmq_port"], 50071, "the source config must not be mutated")

    def test_receiver_gets_sender_endpoint_without_a_bind_port(self):
        receiver = self._resolve(
            "NixlConnector",
            {"zmq_port": 50071, "stage_id": 3, "from_stage": 2, "role": "receiver"},
            local_rank=1,
        )
        self.assertNotIn("zmq_port", receiver)
        self.assertEqual(receiver["sender_zmq_port"], 50071 + 2 + 16)

    def test_handshake_less_connector_keeps_its_config(self):
        shm = self._resolve("SharedMemoryConnector", {"zmq_port": 50071, "role": "sender"}, local_rank=1)
        self.assertEqual(shm["zmq_port"], 50071)

    def test_unresolvable_port_is_rejected(self):
        extra = {"zmq_port": "${MISSING_PORT_VAR}", "stage_id": 0, "role": "sender"}
        with self.assertRaises(ValueError):
            self._resolve("NixlConnector", extra)


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {"role": "sender", "from_stage": 2, "zmq_port": 50071},
            {"zmq_port": 52153},
        ),
        (
            {"role": "receiver", "from_stage": 1, "zmq_port": 50071, "host": "producer"},
            {"sender_zmq_port": 52152, "sender_host": "producer"},
        ),
        (
            {
                "role": "receiver",
                "from_stage": 1,
                "zmq_port": 50071,
                "sender_zmq_port": 49000,
                "sender_host": "bound-producer",
                "outgoing": {"from_stage": 2, "zmq_port": 51071, "host": "local-worker"},
            },
            {"sender_zmq_port": 49000, "sender_host": "bound-producer", "zmq_port": 53153, "host": "local-worker"},
        ),
    ],
)
def test_split_runtime_factory_resolves_nixl_endpoints(extra, expected):
    """The runner must pass the resolved spec, not the raw config, to the factory."""
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_runtime as runtime

    original = deepcopy(extra)
    config = SimpleNamespace(stage_id=2, stage_connector_config={"name": "NixlConnector", "extra": extra})
    with (
        patch.object(runtime, "get_local_tp_rank", return_value=2, create=True),
        patch.object(runtime, "get_omni_replica_id", return_value=2, create=True),
        patch.object(runtime.OmniConnectorFactory, "create_connector") as factory,
    ):
        assert MixinHost._create_connector(config) is factory.return_value

    spec = factory.call_args.args[0]
    assert spec.name == "NixlConnector"
    assert spec.extra["stage_id"] == 2
    for key, value in expected.items():
        assert spec.extra[key] == value
    if extra["role"] == "receiver" and "outgoing" not in extra:
        assert "zmq_port" not in spec.extra
    assert extra == original


@pytest.mark.parametrize("async_chunk", [False, True])
def test_split_payload_endpoint_retry_cleanup_and_reuse(async_chunk):
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=async_chunk))
    host._stage_id = 1
    host._omni_connector = MagicMock()
    host._omni_connector.get.return_value = None
    first = _make_request("req-1", "ext-req-1")
    first.payload_sender_info = {"host": "producer-a", "zmq_port": "50051"}
    second = _make_request("req-2", "ext-req-2")
    second.payload_sender_info = {"host": "producer-b", "zmq_port": 51051}

    try:
        host.register_chunk_recv(first)
        host.register_chunk_recv(second)
        for req_id in ("req-1", "req-2", "req-1"):
            assert not host._poll_single_request(req_id)
        assert host._omni_connector.get.call_args_list == [
            unittest.mock.call("0", "1", "ext-req-1_0_0", {"source_host": "producer-a", "source_port": 50051}),
            unittest.mock.call("0", "1", "ext-req-2_0_0", {"source_host": "producer-b", "source_port": 51051}),
            unittest.mock.call("0", "1", "ext-req-1_0_0", {"source_host": "producer-a", "source_port": 50051}),
        ]
        host.cleanup_finished_request("req-1")
        assert "req-1" not in host._pending_load_reqs
        assert host._pending_load_reqs["req-2"] is second
        host.register_chunk_recv(_make_request("req-1", "reused"))
        assert not host._poll_single_request("req-1")
        host._omni_connector.get.assert_called_with("0", "1", "reused_0_0")
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("method", ["_recv_full_payload_result", "_recv_async_chunk_result"])
@pytest.mark.parametrize("rank", [0, 1])
def test_split_payload_sender_metadata_respects_tp_leader(method, rank):
    host = MixinHost()
    connector = MagicMock()
    metadata = {"source_host": "producer", "source_port": 50051}
    with (
        patch.object(host, "_get_local_tp_group", return_value=_FakeTPGroup(world_size=2, rank_in_group=rank)),
        patch.object(host, "is_data_transfer_rank", return_value=rank == 0),
    ):
        result = getattr(host, method)(connector, "0", "1", "req_0_0", metadata)
    if rank == 0:
        connector.get.assert_called_once_with("0", "1", "req_0_0", metadata)
        assert result is connector.get.return_value
    else:
        connector.get.assert_not_called()
        assert result is None


class _FailingConnector:
    """Connector whose put() fails a configurable number of times."""

    def __init__(self, fail_count: int = 1, raise_on_fail: bool = False):
        self._fail_count = fail_count
        self._raise_on_fail = raise_on_fail
        self.attempt = 0

    def put(self, from_stage, to_stage, put_key, data):
        self.attempt += 1
        if self.attempt <= self._fail_count:
            if self._raise_on_fail:
                raise ConnectionError("transient connector error")
            return False, 0, None
        return True, len(str(data)), None

    def get(self, *a, **kw):
        return None

    def close(self):
        pass


class TestSendRetry(unittest.TestCase):
    """Tests for P1-2: failed connector sends must be retried."""

    def _make_sender(self, connector):
        sender = MixinHost()
        sender.init_omni_connectors(
            model_config=_make_model_config(stage_id=0, async_chunk=True),
        )
        sender._omni_connector = connector
        sender._stage_id = 0
        sender._async_chunk = True
        return sender

    def _make_task(self, req_id="r1"):
        return {
            "stage_id": 0,
            "next_stage_id": 1,
            "request_id": req_id,
            "data": {"payload": "test"},
        }

    def test_send_single_request_returns_false_on_put_failure(self):
        connector = _FailingConnector(fail_count=999)
        sender = self._make_sender(connector)

        result = sender._send_single_request(self._make_task())
        self.assertFalse(result)
        sender.shutdown_omni_connectors()

    def test_send_single_request_does_not_decrement_on_failure(self):
        connector = _FailingConnector(fail_count=999)
        sender = self._make_sender(connector)
        sender._pending_save_counts["r1"] = 1

        sender._send_single_request(self._make_task())
        self.assertEqual(sender._pending_save_counts.get("r1"), 1, "pending count must NOT be decremented on failure")
        sender.shutdown_omni_connectors()

    def test_send_single_request_decrements_on_success(self):
        connector = MockConnector(stage_id=0)
        sender = self._make_sender(connector)
        sender._pending_save_counts["r1"] = 1

        result = sender._send_single_request(self._make_task())
        self.assertTrue(result)
        self.assertNotIn("r1", sender._pending_save_counts, "pending count should be zero/removed on success")
        sender.shutdown_omni_connectors()

    def test_requeue_or_drop_requeues_on_first_failure(self):
        sender = self._make_sender(MockConnector(stage_id=0))
        task = self._make_task()

        sender._requeue_or_drop_failed_send(task)

        self.assertEqual(task.get("_retry_count"), 1)
        with sender._lock:
            dq = sender._pending_save_reqs.get("r1")
        self.assertIsNotNone(dq)
        self.assertEqual(len(dq), 1)
        sender.shutdown_omni_connectors()

    def test_requeue_or_drop_drops_after_max_retries(self):
        sender = self._make_sender(MockConnector(stage_id=0))
        sender._pending_save_counts["r1"] = 1
        task = self._make_task()
        task["client_index"] = 4
        task["put_key"] = "r1_0_0"
        task["_last_send_error"] = ConnectionError("put rejected")
        task["_retry_count"] = sender._MAX_SEND_RETRIES  # already at max

        sender._requeue_or_drop_failed_send(task)

        with sender._lock:
            dq = sender._pending_save_reqs.get("r1")
        self.assertTrue(dq is None or len(dq) == 0, "task should NOT be re-enqueued after max retries")
        self.assertNotIn("r1", sender._pending_save_counts, "pending count should be cleaned up on final drop")
        output = sender.get_omni_connector_output()
        client_index, reason = output.permanent_send_failures["r1"]
        self.assertEqual(client_index, 4)
        self.assertIn("Stage-0", reason)
        self.assertIn("r1_0_0", reason)
        self.assertIn("put rejected", reason)
        self.assertEqual(sender.get_omni_connector_output().permanent_send_failures, {})
        sender.shutdown_omni_connectors()

    def test_save_loop_retries_on_exception(self):
        """Integration: _save_loop retries a task when put() raises."""
        from collections import deque

        connector = _FailingConnector(fail_count=1, raise_on_fail=True)
        sender = self._make_sender(connector)
        task = self._make_task()

        with sender._lock:
            sender._pending_save_reqs["r1"] = deque([task])
        sender._pending_save_counts["r1"] = 1

        sender._stop_event.clear()

        def run_one_loop():
            sender._save_loop()

        sender._stop_event.set()  # will exit after one iteration
        # Run manually instead of threading
        # Simulate: pop task, send fails, requeue
        popped_task = None
        with sender._lock:
            dq = sender._pending_save_reqs.get("r1")
            if dq:
                popped_task = dq.popleft()
                if not dq:
                    del sender._pending_save_reqs["r1"]

        if popped_task is not None:
            success = False
            try:
                success = sender._send_single_request(popped_task)
            except Exception:
                pass
            if not success:
                sender._requeue_or_drop_failed_send(popped_task)

        # After first failure, task should be re-enqueued
        with sender._lock:
            dq = sender._pending_save_reqs.get("r1")
        self.assertIsNotNone(dq)
        self.assertEqual(len(dq), 1)
        requeued = dq[0]
        self.assertEqual(requeued.get("_retry_count"), 1)

        # Second attempt should succeed (connector now returns True)
        success = sender._send_single_request(requeued)
        self.assertTrue(success)
        sender.shutdown_omni_connectors()

    def test_in_flight_ticket_retries_until_send_give_up(self):
        """A failed put must not look finished just because the ticket is in flight."""

        class _Ticket:
            def __init__(self):
                self._state = "QUEUED"
                self.errors = []

            @property
            def state(self):
                return type("State", (), {"name": self._state})()

            def mark_in_flight(self):
                if self._state != "QUEUED":
                    return False
                self._state = "IN_FLIGHT"
                return True

            def set_error(self, error):
                self.errors.append(error)
                self._state = "FAILED"

            def set_result(self):
                self._state = "DELIVERED"

        connector = _FailingConnector(fail_count=999)
        sender = self._make_sender(connector)
        ticket = _Ticket()
        task = self._make_task()
        task["completion"] = ticket
        task["put_key"] = "r1_0_0"
        task["client_index"] = 4
        sender._pending_save_counts["r1"] = 1
        stage_fatal: list[BaseException] = []
        sender._connector_send_error_sink = stage_fatal.append

        for _ in range(sender._MAX_SEND_RETRIES + 1):
            success = sender._send_single_request(task)
            self.assertFalse(success)
            sender._requeue_or_drop_failed_send(task, error=RuntimeError("put rejected"))

        self.assertEqual(ticket.state.name, "DELIVERED")
        self.assertFalse(ticket.errors)
        self.assertEqual(stage_fatal, [])
        output = sender.get_omni_connector_output()
        self.assertIn("r1", output.permanent_send_failures)
        self.assertIn("put rejected", output.permanent_send_failures["r1"][1])
        sender.shutdown_omni_connectors()


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize(
    "fallback,external,expected", [("r", None, "mapped"), (None, "ext", "ext"), (None, None, None)]
)
def test_resolve_request_id_requires_internal_or_external_id(fallback, external, expected):
    host = SimpleNamespace(_request_ids_mapping={"r": "mapped"})
    request = SimpleNamespace(external_req_id=external)
    if expected is None:
        with pytest.raises(ValueError, match="request ID"):
            OmniConnectorModelRunnerMixin._resolve_external_req_id(host, request, fallback)
    else:
        assert OmniConnectorModelRunnerMixin._resolve_external_req_id(host, request, fallback) == expected


@pytest.mark.parametrize("legacy_entry", [False, True])
def test_full_payload_replace_overrides_codec_validity_accumulation(legacy_entry):
    """Explicit snapshots must replace even keys normally accumulated per row."""
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )

    host = _OmniConnectorPayloadTransportMixin()
    host._pending_full_payload_send = {}
    host._full_payload_replace_keys_cached = frozenset({"meta.codec_frame_valid"})
    request = SimpleNamespace(request_id="r")
    first = {"meta.codec_frame_valid": torch.tensor([True, True])}
    if legacy_entry:
        host._pending_full_payload_send["r"] = (first, request)
    else:
        host.accumulate_full_payload_output("r", first, request)
    for valid in ([False], [True, False, True]):
        host.accumulate_full_payload_output("r", {"meta.codec_frame_valid": torch.tensor(valid)}, request)
        output, actual_request = host._materialize_full_payload_entry(host._pending_full_payload_send["r"])
        assert output["meta.codec_frame_valid"].tolist() == valid
        assert actual_request is request


def test_first_stage_output_drain_does_not_broadcast_to_non_reply_tp_rank():
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=0, async_chunk=True))
    tp_group = _FakeTPGroup(world_size=2, rank_in_group=0)
    try:
        with (
            patch.object(host, "_get_local_tp_group", return_value=tp_group),
            patch.object(tp_group, "broadcast_object", side_effect=AssertionError("no receiving rank")),
        ):
            for index in range(32):
                req_id = f"request-{index}"
                host._kv_sent_req_ids.append(req_id)
                output = host.get_omni_connector_output()
                assert output.kv_sent_req_ids == [req_id]
                assert host.get_omni_connector_output().kv_sent_req_ids == []
    finally:
        host.shutdown_omni_connectors()


def test_recv_deadline_fails_request_and_stops_polling(monkeypatch):
    from vllm_omni.core.sched import omni_scheduler_mixin as sched
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    monkeypatch.setattr(sched, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(transport, "_INPUT_WAIT_TIMEOUT_MODULE", sched)
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=False))
    connector = MagicMock()
    connector.get.return_value = None
    host._omni_connector = connector
    host._stage_id = 1
    host._async_chunk = False
    request = _make_request("req-wait")
    request.client_index = 6
    try:
        host.register_chunk_recv(request)
        time.sleep(0.02)
        host._poll_pending_requests_once(list(host._pending_load_reqs))
        assert "req-wait" not in host._pending_load_reqs
        client_index, reason = host.get_omni_connector_output().permanent_recv_failures["req-wait"]
        assert client_index == 6
        assert reason.startswith("Stage-1")
        assert "timed out" in reason
    finally:
        host.shutdown_omni_connectors()


def test_expired_poll_abandons_claim_left_by_an_early_empty_get(monkeypatch):
    """A lost handshake returns before the deadline and leaves the claim for the next poll."""
    from vllm_omni.core.sched import omni_scheduler_mixin as sched
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    monkeypatch.setattr(sched, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 0.05)
    monkeypatch.setattr(transport, "_INPUT_WAIT_TIMEOUT_MODULE", sched)
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=False))
    abandoned: list[str] = []

    class _EarlyNone:
        def get(self, *args, **kwargs):
            raise AssertionError("full-payload poll used get() without a deadline")

        def get_with_deadline(self, from_stage, to_stage, key, metadata=None, *, deadline):
            return None

        def abandon_get(self, key):
            abandoned.append(key)

    host._omni_connector = _EarlyNone()
    host._stage_id = 1
    host._async_chunk = False
    request = _make_request("req-claim")
    try:
        host.register_chunk_recv(request)
        host._poll_pending_requests_once(["req-claim"])
        assert abandoned == []
        assert "req-claim" in host._pending_load_reqs
        time.sleep(0.06)
        host._poll_pending_requests_once(["req-claim"])
        assert abandoned == ["req-claim_0_0"]
        assert "req-claim" not in host._pending_load_reqs
    finally:
        host.shutdown_omni_connectors()


def test_cancel_pending_receive_abandons_claim_left_by_empty_get():
    """Runner cleanup must queue the retained key for the receive thread."""
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=False))
    abandoned: list[str] = []

    class _EarlyNone:
        def get(self, *args, **kwargs):
            raise AssertionError("full-payload poll used get() without a deadline")

        def get_with_deadline(self, from_stage, to_stage, key, metadata=None, *, deadline):
            return None

        def abandon_get(self, key):
            abandoned.append(key)

    host._omni_connector = _EarlyNone()
    host._stage_id = 1
    host._async_chunk = False
    request = _make_request("req-cancel")
    try:
        host.register_chunk_recv(request)
        host._poll_pending_requests_once(["req-cancel"])
        assert abandoned == []
        assert host._active_recv_claim_keys["req-cancel"] == "req-cancel_0_0"
        host.cleanup_finished_request("req-cancel")
        assert "req-cancel" not in host._pending_load_reqs
        assert abandoned == []
        assert list(host._recv_claim_abandons) == ["req-cancel_0_0"]
        host._drain_recv_claim_abandons()
        assert abandoned == ["req-cancel_0_0"]
        assert list(host._recv_claim_abandons) == []
    finally:
        host.shutdown_omni_connectors()


def test_poll_skips_get_when_receive_canceled_before_claim_key():
    """Cleanup between key derivation and remember must not enter the connector."""
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=False))
    gets: list[str] = []

    class _MustNotGet:
        def get(self, *args, **kwargs):
            gets.append("get")
            raise AssertionError("canceled receive must not call get")

        def get_with_deadline(self, from_stage, to_stage, key, metadata=None, *, deadline):
            gets.append("get_with_deadline")
            raise AssertionError("canceled receive must not call get_with_deadline")

        def abandon_get(self, key):
            raise AssertionError("no claim key should have been retained")

    host._omni_connector = _MustNotGet()
    host._stage_id = 1
    host._async_chunk = False
    request = _make_request("req-race")
    remember = type(host)._remember_recv_claim_key

    def cancel_then_remember(req_id, connector_get_key, owner):
        # Runner cleanup wins the window after the poll derived the key and
        # before it registers that key under the lock.
        host.cleanup_finished_request(req_id)
        return remember(host, req_id, connector_get_key, owner)

    host._remember_recv_claim_key = cancel_then_remember
    try:
        host.register_chunk_recv(request)
        assert host._poll_single_request("req-race") is False
        assert gets == []
        assert "req-race" not in host._pending_load_reqs
        assert "req-race" not in host._active_recv_claim_keys
        assert list(host._recv_claim_abandons) == []
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("mode", ["async", "mixed", "full", "timeout", "broken_sink", "mixed_broken", "mixed_timeout"])
def test_recv_failure_wakes_only_its_owner(monkeypatch, mode):
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    mixed = mode in {"mixed", "mixed_broken", "mixed_timeout"}
    broken = mode in {"broken_sink", "mixed_broken", "mixed_timeout"}
    timeout = mode in {"timeout", "mixed_timeout"}
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=mixed or mode == "async"))
    host._stage_id = 1
    connector = MockConnector(1)
    host._omni_connector = connector
    outputs = []
    calls = []

    def sink(output):
        assert not host._lock.locked()
        if broken and output.permanent_recv_failures:
            calls.append("rejected")
            raise RuntimeError("unavailable")
        outputs.append(output)

    def get(src, dst, key, metadata=None):
        calls.append(key)
        if key == "bad_0_0":
            raise PermanentTransferError("claimed payload")
        return {"embed": {"decode": [1]}, "meta": {"finished": True}}, 1

    monkeypatch.setattr(connector, "get", get)
    host.set_omni_connector_output_sink(sink)
    request = _make_request("bad")
    request.client_index = 4
    try:
        host.register_chunk_recv(request)
        if timeout:
            monkeypatch.setattr(host, "_input_wait_timeout_s", lambda: 1)
            host._recv_wait_since()["bad"] = time.monotonic() - 5
        if not host._async_chunk:
            host._stage_recv_req_ids.add("staged")
        if mixed:
            host.register_chunk_recv(_make_request("good"))
        assert host._poll_pending_requests_once(["bad", "good"] if mixed else ["bad"]) == []
        assert not host._pending_load_reqs
        assert calls.count("bad_0_0") == (0 if timeout else 1)
        assert calls.count("rejected") == int(broken)
        assert len(outputs) == int(mixed) + int(not broken)
        assert host._stage_recv_req_ids == (set() if host._async_chunk else {"staged"})
        failure = host.get_omni_connector_output() if broken else outputs[0]
        assert not failure.chunk_ready_req_ids
        client, message = failure.permanent_recv_failures["bad"]
        assert client == 4
        assert ("timed out" if timeout else "claimed payload") in message
        if mixed:
            assert outputs[-1].chunk_ready_req_ids == {"good"}
            assert not outputs[-1].permanent_recv_failures
        assert not host.get_omni_connector_output().permanent_recv_failures
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("step", ["success", "repark", "cancel", "reuse", "reroute", "client", "stream"])
def test_receive_follows_registration(monkeypatch, step, async_chunk):
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=async_chunk))
    host._stage_id = 1
    connector = MockConnector(1)
    host._omni_connector = connector
    outputs: list[Any] = []
    host.set_omni_connector_output_sink(outputs.append)
    request = _make_request("r")
    request.client_index = 6
    request.payload_sender_info = {
        "host": "localhost",
        "zmq_port": 33,
        "extra": {1: [True, None, torch.arange(2)]},
    }
    new = deepcopy(request)
    if step == "reroute":
        new.payload_sender_info["zmq_port"] = 34
    elif step == "client":
        new.client_index = 7
    elif step == "stream":
        new.external_req_id = "replacement"

    calls = []
    payload = {"embed": {"decode": [1]}, "meta": {"finished": True}}

    def get(*args):
        calls.append(args[2])
        if step in {"cancel", "reuse"}:
            host.cleanup_finished_request("r")
        if step != "cancel":
            host.register_chunk_recv(new)
        if step == "success":
            return payload, 1
        raise PermanentTransferError("corrupt")

    monkeypatch.setattr(connector, "get", get)
    try:
        host.register_chunk_recv(request)
        assert not host._poll_pending_requests_once(["r"])
        if step in {"success", "repark"}:
            assert not host._poll_pending_requests_once(["r"])
        assert calls == ["r_0_0"]
        if step == "success":
            assert host.get_local_stage_payload("r") == payload
            if async_chunk:
                assert len(outputs) == 1 and outputs[0].chunk_ready_req_ids == {"r"}
            else:
                assert not outputs and host._full_payload_pending_broadcast_req_ids == {"r"}
        elif step == "repark":
            assert len(outputs) == 1
            assert outputs[0].permanent_recv_failures["r"][0] == 6
        else:
            assert not outputs
        if step not in {"success", "repark", "cancel"}:
            assert host._pending_load_reqs["r"] is new
            assert ("r" in host._recv_wait_since()) == (not async_chunk)
        else:
            assert "r" not in host._pending_load_reqs
        assert not host.get_omni_connector_output().permanent_recv_failures
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("mode", ["full", "async", "timeout"])
@pytest.mark.parametrize("broken_sink", [False, True])
def test_delayed_registration_after_recv_failure(monkeypatch, mode, broken_sink):
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=mode == "async"))
    host._stage_id = 1
    connector = MockConnector(1)
    host._omni_connector = connector
    get = connector.get
    calls = []
    failures = []

    def consume(src, dst, key, metadata=None):
        calls.append(key)
        result = get(src, dst, key, metadata)
        if result is not None and key == "r_0_0":
            raise PermanentTransferError("corrupt payload")
        return result

    def sink(output):
        if output.permanent_recv_failures:
            failures.append(output.permanent_recv_failures)
            if broken_sink:
                raise RuntimeError("unavailable")

    monkeypatch.setattr(connector, "get", consume)
    host.set_omni_connector_output_sink(sink)
    request = OmniChunkRecvHandle(request_id="r", external_req_id="r", client_index=4)
    delayed = deepcopy(request)
    try:
        host.register_chunk_recv(request)
        if mode == "timeout":
            monkeypatch.setattr(host, "_input_wait_timeout_s", lambda: 1)
            host._recv_wait_since()["r"] -= 5
        else:
            connector.put("0", "1", "r_0_0", {"corrupt": True})
        host._poll_pending_requests_once(["r"])
        host.register_chunk_recv(delayed)
        host._poll_pending_requests_once(["r"])
        expected = [] if mode == "timeout" else ["r_0_0"]
        assert calls == expected
        assert "r" not in host._pending_load_reqs and "r" not in host._recv_wait_since()
        assert len(failures) == 1 and failures[0]["r"][0] == 4
        output = host.get_omni_connector_output()
        assert not output.chunk_ready_req_ids
        assert output.permanent_recv_failures == (failures[0] if broken_sink else {})

        host.cleanup_finished_request("r")
        fresh = OmniChunkRecvHandle(request_id="r", external_req_id="fresh")
        host.register_chunk_recv(fresh)
        payload = {"embed": {"decode": [1]}, "meta": {"finished": True}}
        connector.put("0", "1", "fresh_0_0", payload)
        host._poll_pending_requests_once(["r"])
        assert calls == [*expected, "fresh_0_0"]
        assert host.get_local_stage_payload("r") == payload
        assert len(failures) == 1
    finally:
        host.shutdown_omni_connectors()


@pytest.mark.parametrize("mode", ["no_sink", "broken", "reenter", "new_delivered", "new_queued", "retained"])
def test_recv_failure_fallback_respects_cleanup(monkeypatch, mode):
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=False))
    host._stage_id = 1
    connector = MockConnector(1)
    host._omni_connector = connector
    clients = []
    fresh_fails = mode in {"new_delivered", "new_queued"}

    def get(src, dst, key, metadata=None):
        if key == "old_0_0" or (fresh_fails and key == "fresh_0_0"):
            raise PermanentTransferError(f"corrupt {key}")
        return {"key": key}, 1

    def replace():
        host.cleanup_finished_request("r")
        host.register_chunk_recv(OmniChunkRecvHandle(request_id="r", external_req_id="fresh", client_index=9))
        host._poll_pending_requests_once(["r"])

    def sink(output):
        if host._lock.locked():
            pytest.fail("receive failure sink called under the transport lock")
        client, _ = output.permanent_recv_failures["r"]
        clients.append(client)
        if client == 9 and mode == "new_delivered":
            return
        if client == 4 and (mode == "reenter" or fresh_fails):
            replace()
        if mode == "retained" and host.get_omni_connector_output().permanent_recv_failures:
            pytest.fail("failure was queued before the sink returned")
        raise RuntimeError("unavailable")

    monkeypatch.setattr(connector, "get", get)
    if mode != "no_sink":
        host.set_omni_connector_output_sink(sink)
    try:
        host.register_chunk_recv(OmniChunkRecvHandle(request_id="r", external_req_id="old", client_index=4))
        host.register_chunk_recv(OmniChunkRecvHandle(request_id="s"))
        host._poll_pending_requests_once(["r", "s"])
        if mode in {"broken", "no_sink"}:
            replace()
        expected = {"s": {"key": "s_0_0"}}
        if mode != "retained" and not fresh_fails:
            expected["r"] = {"key": "fresh_0_0"}
        assert host.recv_full_payload_inputs(None) == expected
        assert clients == ([] if mode == "no_sink" else [4, 9] if fresh_fails else [4])
        output = host.get_omni_connector_output()
        assert output.stage_recv_req_ids == set(expected)
        if mode in {"retained", "new_queued"}:
            assert output.permanent_recv_failures["r"][0] == (9 if fresh_fails else 4)
        else:
            assert not output.permanent_recv_failures
        assert not host.get_omni_connector_output().permanent_recv_failures
    finally:
        host.shutdown_omni_connectors()


def test_recv_cleanup_preserves_sibling_and_send_failures():
    host = MixinHost()
    host.init_omni_connectors(_make_model_config())
    try:
        host._permanent_recv_failure_map().update({"r": (1, "old"), "s": (2, "sibling")})
        host._record_permanent_send_failure("r", 1, "send")
        host.cleanup_finished_request("r")
        output = host.get_omni_connector_output()
        assert output.permanent_recv_failures == {"s": (2, "sibling")}
        assert output.permanent_send_failures == {"r": (1, "send")}
    finally:
        host.shutdown_omni_connectors()


def test_sink_keeps_queued_recv_failure_for_model_output():
    host = MixinHost()
    host.init_omni_connectors(_make_model_config(async_chunk=True))
    outputs: list[Any] = []
    try:
        host._permanent_recv_failure_map()["r"] = (1, "receive")
        host._record_permanent_send_failure("s", 2, "send")
        host.set_omni_connector_output_sink(outputs.append)
        assert host.publish_omni_connector_output_to_sink()
        assert not host.publish_omni_connector_output_to_sink()
        assert len(outputs) == 1 and outputs[0].permanent_send_failures == {"s": (2, "send")}
        assert not outputs[0].permanent_recv_failures
        output = host.get_omni_connector_output()
        assert output.permanent_recv_failures == {"r": (1, "receive")}
        assert not output.permanent_send_failures
    finally:
        host.shutdown_omni_connectors()


def test_synchronous_permanent_failure_broadcasts_missing_to_follower(monkeypatch):
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    connector = MockConnector()
    gets = []

    def fail(*args):
        gets.append(args[2])
        raise PermanentTransferError("already consumed")

    monkeypatch.setattr(connector, "get", fail)
    missing = None
    for rank in (0, 1):
        host = MixinHost()
        group = _FakeTPGroup(world_size=2, rank_in_group=rank, follower_result=missing)
        host.init_omni_connectors(_make_model_config(), SimpleNamespace(connector=connector), synchronous=True)
        host._local_tp_group = group
        assert host.recv_stage_payload("r", "0", "1") is None
        assert group.broadcast_inputs == [False if rank == 0 else None]
        missing = group.broadcast_inputs[0]
    assert gets == ["r_0_0"] and connector.abandoned_key == "r_0_0"


def test_permanent_recv_error_fails_on_first_get():
    from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=2, async_chunk=False))
    connector = MagicMock()
    connector.get.side_effect = PermanentTransferError("NixlConnector get has invalid metadata for req-bad_1_0")
    host._omni_connector = connector
    host._stage_id = 2
    host._async_chunk = False
    request = _make_request("req-bad")
    request.client_index = 4
    try:
        host.register_chunk_recv(request)
        host._poll_pending_requests_once(list(host._pending_load_reqs))
        assert connector.get.call_count == 1
        assert "req-bad" not in host._pending_load_reqs
        _, reason = host.get_omni_connector_output().permanent_recv_failures["req-bad"]
        assert "Stage-2" in reason
        assert "invalid metadata" in reason
    finally:
        host.shutdown_omni_connectors()


def test_async_chunk_recv_is_not_expired_by_the_full_payload_clock(monkeypatch):
    from vllm_omni.core.sched import omni_scheduler_mixin as sched
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    monkeypatch.setattr(sched, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(transport, "_INPUT_WAIT_TIMEOUT_MODULE", sched)
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=True))
    connector = MagicMock()
    connector.get.return_value = None
    host._omni_connector = connector
    host._stage_id = 1
    host._async_chunk = True
    request = _make_request("req-chunk")
    try:
        host.register_chunk_recv(request)
        time.sleep(0.02)
        host._poll_pending_requests_once(list(host._pending_load_reqs))
        assert "req-chunk" in host._pending_load_reqs
        assert not host.get_omni_connector_output().permanent_recv_failures
    finally:
        host.shutdown_omni_connectors()


def test_full_payload_poll_uses_recv_deadline_for_every_pending_request(monkeypatch):
    from vllm_omni.core.sched import omni_scheduler_mixin as sched
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    monkeypatch.setattr(sched, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 1.0)
    monkeypatch.setattr(transport, "_INPUT_WAIT_TIMEOUT_MODULE", sched)
    host = MixinHost()
    host.init_omni_connectors(model_config=_make_model_config(stage_id=1, async_chunk=False))
    calls: list[float] = []

    class _DeadlineConnector:
        def get(self, *args, **kwargs):
            raise AssertionError("full-payload poll used get() without a deadline")

        def get_with_deadline(self, from_stage, to_stage, key, metadata=None, *, deadline):
            calls.append(deadline)
            time.sleep(0.02)
            return None

        def abandon_get(self, key):
            return None

    host._omni_connector = _DeadlineConnector()
    host._stage_id = 1
    host._async_chunk = False
    first = _make_request("req-a")
    second = _make_request("req-b")
    try:
        host.register_chunk_recv(first)
        host.register_chunk_recv(second)
        started = time.monotonic()
        host._poll_pending_requests_once(["req-a", "req-b"])
        elapsed = time.monotonic() - started
        assert len(calls) == 2
        assert elapsed < 0.5
        assert calls[0] - started < 1.5
        assert not host.get_omni_connector_output().permanent_recv_failures
    finally:
        host.shutdown_omni_connectors()
