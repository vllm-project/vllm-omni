# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from huggingface_hub import ResolvedRevision

from vllm_omni.distributed.ec_transfer import client as ec_client
from vllm_omni.distributed.ec_transfer import transport as ec_transport
from vllm_omni.distributed.ec_transfer.client import (
    EncoderClient,
    EncoderEndpoint,
    StatefulEncoderEndpoint,
    client_safe_error,
    create_replica_executor,
    launch_local_encoder,
    parse_encoder_rpc_timeout,
    parse_external_encoder_settings,
    validate_encoder_config,
    validate_encoder_endpoints,
)
from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.distributed.ec_transfer.transport import send_message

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
    with pytest.raises(ValueError, match="custom_encoder_config"):
        validate_encoder_config(config, key="custom_encoder_config")


@pytest.mark.parametrize("timeout_s", [0, -1, True, "10", float("nan"), float("inf")])
def test_parse_encoder_rpc_timeout_rejects_invalid_values(timeout_s):
    with pytest.raises(ValueError, match="duplex_encoder_rpc_timeout_s"):
        parse_encoder_rpc_timeout({"duplex_encoder_rpc_timeout_s": timeout_s})


def test_validate_encoder_endpoints_and_parse_settings():
    assert validate_encoder_endpoints(None) == ()
    assert validate_encoder_endpoints(["/run/e0.sock", "/run/e1.sock"]) == ("/run/e0.sock", "/run/e1.sock")
    for bad in ("/run/e.sock", [], ["relative.sock"], ["/run/e.sock", "/run/e.sock"]):
        with pytest.raises(ValueError, match="distinct absolute"):
            validate_encoder_endpoints(bad)

    vc_conflict = SimpleNamespace(
        additional_config={"duplex_encoder_config": {}, "duplex_encoder_endpoints": ["/run/e.sock"]},
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(ValueError, match="single-rank Thinker"):
        parse_external_encoder_settings(vc_conflict)


def test_stateful_encoder_endpoint_requires_explicit_operation_and_filters_stale_continuations():
    # Base StatefulEncoderEndpoint carries no model-specific operation default.
    base = StatefulEncoderEndpoint.__new__(StatefulEncoderEndpoint)
    base.lock = RLock()
    base.closed = False
    base.channel = Mock(slot=None)
    base._sessions = set()
    base.channel.call.return_value = ["passed-through"]
    assert base.stateful_operation is None
    assert base.call("audio", [("s2", 1, {})]) == ["passed-through"]

    class StreamEndpoint(StatefulEncoderEndpoint):
        stateful_operation = "stream"

    ep = StreamEndpoint.__new__(StreamEndpoint)
    ep.lock = RLock()
    ep.closed = False
    ep.channel = Mock(slot=None)
    ep._sessions = set()
    ep.channel.call.side_effect = lambda op, units: [torch.full((1, 2), float(idx)) for _, idx, _ in units]

    # Fresh chunk 0 establishes session "s1"; stale continuation for unknown "s2" fails locally.
    out = ep.call("stream", [("s1", 0, {}), ("s2", 1, {})])
    assert torch.is_tensor(out[0])
    assert isinstance(out[1], EncoderRequestError)
    assert ep._sessions == {"s1"}
    assert ep.channel.call.call_args.args == ("stream", [("s1", 0, {})])

    # Continuation for established "s1" reaches the channel.
    out2 = ep.call("stream", [("s1", 1, {})])
    assert torch.is_tensor(out2[0])

    # Explicit release clears session tracking so subsequent continuation fails locally.
    ep.release("s1")
    assert "s1" not in ep._sessions
    out3 = ep.call("stream", [("s1", 2, {})])
    assert len(out3) == 1 and isinstance(out3[0], EncoderRequestError)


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
    fn = Mock(
        side_effect=[
            [[torch.ones(2, 4)], None],
            EncoderBatchRejectedError("failed"),
            OSError("socket dropped"),
            KeyError("missing-key"),
        ]
    )
    expected = leader.execute(fn)
    follower.tp_group.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
    torch.testing.assert_close(follower.execute(Mock()), expected)
    for match, error in (
        ("failed", EncoderBatchRejectedError),
        ("socket dropped", EncoderRequestError),
        ("missing-key", RuntimeError),
    ):
        with pytest.raises(error, match=match) as leader_exc:
            leader.execute(fn)
        follower.tp_group.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
        with pytest.raises(error, match=match) as follower_exc:
            follower.execute(Mock())
        if error is RuntimeError:
            assert not isinstance(leader_exc.value, EncoderRequestError)
            assert not isinstance(follower_exc.value, EncoderRequestError)
    assert fn.call_count == 4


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

    # Single-group / single-replica path invokes on_error consistently instead of raising.
    single_failed: list[tuple[list[int], str]] = []
    single_client = _make_client([Mock()])
    single_out = single_client.map_by_owner(
        [10, 20],
        lambda sid: sid,
        Mock(side_effect=EncoderRequestError("single failed")),
        on_error=lambda idxs, exc: single_failed.append((idxs, str(exc))),
    )
    assert single_out == [None, None]
    assert single_failed == [([0, 1], "single failed")]

    # Raising on_error=None waits for sibling futures before returning to the caller.
    started_other, finished_other = Event(), Event()

    def failing_pair(group):
        owner = EncoderClient.owner_index(group[0], 2)
        if owner == 0:
            assert started_other.wait(timeout=5)
            raise EncoderRequestError("boom")
        started_other.set()
        finished_other.set()
        return [item for item in group]

    with create_replica_executor("cpu", 2, thread_name_prefix="test-wait") as executor:
        with pytest.raises(EncoderRequestError, match="boom"):
            client.map_by_owner([2, 1], lambda sid: sid, failing_pair, executor=executor)
    assert finished_other.is_set()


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


def test_route_stateless_early_falls_back_when_background_disabled_and_endpoint_release():
    main = Mock()
    main.call.return_value = "from-main"
    client = _make_client([main])
    assert client.call_stateless("dense", [], early=True) == "from-main"
    main.call.assert_called_once_with("dense", [])

    empty = _make_client([])
    with pytest.raises(RuntimeError, match="No encoder endpoints"):
        empty.route_stateless("dense", [])

    released: list[object] = []

    class TrackingEndpoint(EncoderEndpoint):
        def _on_release(self, session_id):
            released.append(session_id)

    ep = TrackingEndpoint.__new__(TrackingEndpoint)
    ep.lock = RLock()
    ep.channel = Mock()
    ep.release("s1")
    assert released == ["s1"]
    ep.channel.exchange.assert_called_once_with(("release", "s1"), one_way=True)


@pytest.mark.parametrize(
    "status", ["ready", "mismatch", "startup_error", "stalled_exit", "blank_visible", "out_of_range"]
)
def test_launch_local_encoder_command_serialization_gpu_check_and_cleanup(monkeypatch, status):
    mc = SimpleNamespace(
        model="generic", revision=ResolvedRevision("a" * 40), dtype=torch.bfloat16, trust_remote_code=True
    )
    config = {
        "max_num_seqs": 8,
        "gpu_memory_utilization": 0.15,
        "ec_transfer_config": {"ec_connector": "ECExampleConnector"},
        "custom_tag": "alpha",
        "enable_flag": True,
        "disabled_flag": False,
        "omitted_opt": None,
    }
    device_idx = 2 if status == "out_of_range" else 1
    visible_env = "   " if status == "blank_visible" else ("0" if status == "out_of_range" else "7,3")
    expected_visible = "1" if status == "blank_visible" else "3"
    platform = SimpleNamespace(current_device=lambda: device_idx, device_control_env_var="CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr("vllm.platforms.current_platform", platform)
    monkeypatch.setattr("vllm.utils.platform_utils.cuda_get_device_properties", lambda *a, **k: ("owner",))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_env)
    process = Mock(pid=1234)
    if status == "stalled_exit":
        process.wait.side_effect = subprocess.TimeoutExpired("encoder", 10)

    def launch(command, *, pass_fds, env):
        assert env["CUDA_VISIBLE_DEVICES"] == expected_visible
        assert command[1:3] == ["-m", "dummy.encoder"]
        assert "--max-num-seqs=8" in command
        assert "--gpu-memory-utilization=0.15" in command
        assert "--custom-tag=alpha" in command
        assert "--enable-flag" in command
        assert all("--disabled-flag" not in arg and "--omitted-opt" not in arg for arg in command)
        fd_idx = command.index("--control-fd") + 1
        assert (int(command[fd_idx]),) == pass_fds
        with socket.fromfd(int(command[fd_idx]), socket.AF_UNIX, socket.SOCK_STREAM) as child:
            if status != "startup_error":
                send_message(child, ("/run/e", "other" if status == "mismatch" else "owner"))
        result = MagicMock()
        result.__enter__.return_value = process
        return result

    monkeypatch.setattr(subprocess, "Popen", launch)
    if status in ("mismatch", "startup_error", "out_of_range"):
        with (
            pytest.raises(RuntimeError, match="share a GPU|before startup|out of range"),
            launch_local_encoder(mc, config, "dummy.encoder"),
        ):
            pytest.fail("unexpected startup")
    else:
        with launch_local_encoder(mc, config, "dummy.encoder") as path:
            assert path == "/run/e"
            process.wait.assert_not_called()
    if status == "out_of_range":
        process.wait.assert_not_called()
    else:
        process.wait.assert_called_once()
    assert process.kill.called == (status == "stalled_exit")
