# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.distributed.ec_transfer import client as ec_client
from vllm_omni.distributed.ec_transfer import transport as ec_transport
from vllm_omni.distributed.ec_transfer.client import (
    EncoderClient,
    EncoderEndpoint,
    client_safe_error,
    create_replica_executor,
    parse_encoder_rpc_timeout,
    validate_encoder_config,
)
from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _make_client(endpoints, *, tp_group=None):
    client = EncoderClient.__new__(EncoderClient)
    client.tp_group = tp_group
    client.endpoint_count = len(endpoints) or 1
    client.main = list(endpoints)
    client.early = []
    client.capabilities = tuple(getattr(ep, "capabilities", True) for ep in endpoints)
    client._stateless_cursor = 0
    client._prefetch_cursor = 0
    client._resources = ExitStack()
    return client


@pytest.mark.parametrize(
    "config",
    [
        "bad",
        {"unknown": 1},
        {"max_num_seqs": 0},
        {"max_num_seqs": True},
        {"max_num_batched_tokens": -1},
        {"gpu_memory_utilization": 0},
        {"gpu_memory_utilization": 1.5},
        {"gpu_memory_utilization": False},
        {"ec_transfer_config": "bad"},
    ],
)
def test_validate_encoder_config_rejects_invalid_options(config):
    with pytest.raises(ValueError, match="duplex_encoder_config"):
        validate_encoder_config(config)


@pytest.mark.parametrize("timeout_s", [0, -1, True, "10", float("nan"), float("inf")])
def test_parse_encoder_rpc_timeout_rejects_invalid_values(timeout_s):
    with pytest.raises(ValueError, match="duplex_encoder_rpc_timeout_s"):
        parse_encoder_rpc_timeout({"duplex_encoder_rpc_timeout_s": timeout_s})


def test_tp_client_contacts_encoder_on_leader_only_and_broadcasts_results_and_errors(monkeypatch):
    init_group = Mock(is_first_rank=True)
    init_group.broadcast_object.side_effect = lambda obj: obj
    monkeypatch.setattr(ec_client, "connect_encoder", Mock(side_effect=RuntimeError("unexpected init failure")))
    mc = SimpleNamespace(model="generic", revision=None, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="unexpected init failure"):
        EncoderClient(mc, ("/run/e0",), module="unused", options={}, device="cpu", tp_group=init_group)
    init_group.broadcast_object.assert_called_once_with(("unexpected init failure", ()))

    group = Mock(is_first_rank=True)
    group.broadcast_tensor_dict.side_effect = lambda packet: dict(packet)
    leader = _make_client([], tp_group=group)
    follower = _make_client([], tp_group=Mock(is_first_rank=False))
    fn = Mock(side_effect=[[[torch.ones(2, 4)], None], EncoderBatchRejectedError("failed"), KeyError("missing-key")])
    expected = leader.execute(fn)
    follower.tp_group.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
    torch.testing.assert_close(follower.execute(Mock()), expected)
    for match, error in (("failed", EncoderBatchRejectedError), ("missing-key", EncoderRequestError)):
        with pytest.raises(error, match=match):
            leader.execute(fn)
        follower.tp_group.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
        with pytest.raises(error, match=match):
            follower.execute(Mock())
    assert fn.call_count == 3


def test_reconnect_missing_socket_dir_hides_private_path_from_caller(tmp_path):
    private_dir = tmp_path / "omni-ec-secret"
    endpoint = EncoderEndpoint.__new__(EncoderEndpoint)
    endpoint.lock = RLock()
    endpoint.closed = False
    endpoint.channel = None
    endpoint.resources = ExitStack()
    endpoint.path = str(private_dir / "encoder.sock")
    endpoint.mc = SimpleNamespace(model="generic", revision=None, dtype=torch.float32)
    endpoint.timeout_s = 1.0
    endpoint.capabilities = True
    endpoint.retry_after = 0.0
    endpoint._ipc_target = None
    endpoint._ipc_reopens_remaining = 0
    client = _make_client([endpoint])

    with pytest.raises(EncoderRequestError, match="Encoder transport failed") as exc_info:
        client.call_stateless("dense", [])
    assert str(private_dir) not in str(exc_info.value)
    assert client_safe_error(TimeoutError("raw")) == "Encoder RPC timed out"


def test_stateless_failover_skips_cooled_down_replica_until_cooldown_expires(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(ec_client.time, "monotonic", lambda: now[0])
    channels = [Mock(slot=None), Mock(slot=None)]
    channels[0].call.side_effect = OSError("replica 0 down")
    channels[1].call.return_value = ["ok"]
    reconnected = Mock(slot=None)
    reconnected.call.return_value = ["recovered"]
    connect = Mock(side_effect=[(channels[0], True), (channels[1], True), (reconnected, True)])
    monkeypatch.setattr(ec_client, "connect_encoder", connect)
    mc = SimpleNamespace(model="generic", revision=None, dtype=torch.float32)
    client = EncoderClient(mc, ("a", "b"), module="unused", options={}, device="cpu")
    try:
        assert client.call_stateless("dense", []) == ["ok"]
        assert connect.call_count == 2
        assert client.call_stateless("dense", []) == ["ok"]
        assert client.call_stateless("dense", []) == ["ok"]
        assert connect.call_count == 2
        now[0] += ec_client.FAILOVER_COOLDOWN_S + 0.1
        assert client.call_stateless("dense", []) == ["ok"]
        assert client.call_stateless("dense", []) == ["recovered"]
        assert connect.call_count == 3
    finally:
        client.close()


def test_map_by_owner_fans_out_concurrently_isolates_errors_and_sets_cuda_affinity(monkeypatch):
    seen_kwargs: list[dict] = []
    real_executor = ThreadPoolExecutor

    def spy_executor(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return real_executor(*args, **kwargs)

    monkeypatch.setattr(ec_client, "ThreadPoolExecutor", spy_executor)
    with create_replica_executor("cuda:1", 2, thread_name_prefix="test-replica") as executor:
        assert seen_kwargs == [
            {
                "max_workers": 2,
                "thread_name_prefix": "test-replica",
                "initializer": torch.accelerator.set_device_index,
                "initargs": (1,),
            }
        ]
        assert executor is not None

    entered = [Event(), Event()]
    client = _make_client([Mock(), Mock()])

    def worker(group):
        owner = EncoderClient.owner_index(group[0], 2)
        entered[owner].set()
        assert entered[1 - owner].wait(timeout=5), "replicas should execute concurrently"
        if owner == 0:
            raise EncoderRequestError("replica 0 failed")
        return [item * 10 for item in group]

    failed_indices: list[tuple[list[int], str]] = []
    with create_replica_executor("cpu", 2, thread_name_prefix="test-cpu") as executor:
        out = client.map_by_owner(
            [2, 1, 3],
            lambda sid: sid,
            worker,
            executor=executor,
            on_error=lambda idxs, exc: failed_indices.append((idxs, str(exc))),
        )
    assert out == [None, 10, 30]
    assert failed_indices == [([0], "replica 0 failed")]


@pytest.mark.parametrize("failure", ["event", "stream", "eof"])
def test_late_ipc_failure_reconnects_before_first_request(monkeypatch, failure):
    events: list[object] = []
    first, second = Mock(slot=None), Mock(slot=None)
    if failure == "eof":
        first.exchange.side_effect = EOFError("closed")
    else:
        first.exchange.return_value = b"peer-event"
    channels = iter((first, second))

    def connect(path, mc, resources, timeout_s):
        channel = next(channels)
        resources.callback(events.append, channel)
        return channel, True

    @contextmanager
    def buffer(device):
        try:
            yield object(), b"export"
        finally:
            events.append("free")

    event = Mock()
    event.return_value.ipc_handle.return_value = b"owner-event"
    if failure == "event":
        event.from_ipc_handle.side_effect = RuntimeError("event import failed")
    elif failure == "stream":
        monkeypatch.setattr(torch, "Stream", Mock(side_effect=RuntimeError("stream failed")))
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=Mock(Event=event)))
    monkeypatch.setattr(ec_transport, "cuda_ipc_buffer", buffer)
    monkeypatch.setattr(ec_client, "connect_encoder", connect)
    with ExitStack() as exported:
        endpoint = EncoderEndpoint("/local", None)
        endpoint.enable_ipc(exported, torch.device("cpu"))
        first.exchange.assert_called_once_with(("open_ipc", (b"export", b"owner-event")))
        assert events == [first]
        assert endpoint.channel is second and second.slot is None
        endpoint.call("dense", [])
        first.call.assert_not_called()
        second.call.assert_called_once_with("dense", [])
        endpoint.close()
        assert events == [first, second]
    assert events == [first, second, "free"]


def test_managed_endpoint_reconnect_restores_ipc_once_then_warns_on_host_ec(monkeypatch):
    channels = [Mock(slot=None), Mock(slot=None), Mock(slot=None)]
    channels[0].call.side_effect = OSError("timeout 1")
    channels[1].call.side_effect = ["ipc-recovered", OSError("timeout 2")]
    channels[2].call.return_value = "host-ec-fallback"
    slots = [object(), object()]
    open_calls: list[object] = []

    def open_slot(resources, device, exchange):
        slot = slots[len(open_calls)]
        open_calls.append(slot)
        return slot

    monkeypatch.setattr(ec_client, "connect_encoder", Mock(side_effect=[(c, True) for c in channels]))
    monkeypatch.setattr(ec_client.IpcSlot, "open", open_slot)
    warn = Mock()
    monkeypatch.setattr(ec_client.logger, "warning", warn)
    with ExitStack() as exported:
        endpoint = EncoderEndpoint("/local", None)
        endpoint.enable_ipc(exported, torch.device("cpu"))
        assert endpoint.channel is channels[0] and channels[0].slot is slots[0]

        with pytest.raises(OSError, match="timeout 1"):
            endpoint.call("dense", [])
        assert endpoint.call("dense", []) == "ipc-recovered"
        assert endpoint.channel is channels[1] and channels[1].slot is slots[1]
        assert len(open_calls) == 2

        with pytest.raises(OSError, match="timeout 2"):
            endpoint.call("dense", [])
        assert endpoint.call("dense", []) == "host-ec-fallback"
        assert endpoint.channel is channels[2] and channels[2].slot is None
        assert len(open_calls) == 2
        warn.assert_called_once()
        endpoint.close()
        assert endpoint.channel is None
