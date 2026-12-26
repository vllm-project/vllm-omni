# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Startup capability, receive deadlines and WRITE ownership; no native SDK or GPU needed."""

import ctypes
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec
import pytest
import torch
import yaml
import zmq

from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as module
from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec, OmniTransferConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import get_stage_connector_config

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


class Engine:
    topology = '{"cuda:0": [["mlx5_0"], []]}'

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.unregistered = threading.Event()
        self.mode = "success"
        self.calls = []

    def initialize(self, *args):
        return 0

    def get_rpc_port(self):
        return 1

    def get_local_topology(self, device_name=None):
        return self.topology

    def unregister_memory(self, *args):
        self.unregistered.set()

    def finish_write(self):
        for sources, destinations, lengths in self.calls:
            for src, dst, size in zip(sources, destinations, lengths):
                ctypes.memmove(dst, src, size)

    def batch_transfer_sync_write(self, remote, sources, destinations, lengths):
        self.calls.append((sources, destinations, lengths))
        self.started.set()
        assert self.gate.wait(5), "test did not release native operation"
        if self.mode == "write_raise":
            raise RuntimeError("unknown completion")
        if self.mode == "write_error":
            return -1
        self.finish_write()
        return 0


def eventually(predicate):
    until = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < until, "operation did not finish"
        time.sleep(0.005)


@pytest.fixture
def connectors(monkeypatch):
    made = []
    monkeypatch.setattr(module, "TransferEngine", Engine)

    def pool(c):
        c.pool = torch.empty(65536, dtype=torch.uint8)
        c.pool_size = c.pool.numel()
        c.base_ptr = c.pool.data_ptr()
        c.allocator = module.BufferAllocator(c.pool_size, alignment=64)

    monkeypatch.setattr(module.MooncakeTransferEngineConnector, "_init_pool", pool)

    def make(role="receiver", **config):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        # The fake native engine represents an acknowledged-completion build;
        # individual tests override the peer capability for rejection cases.
        config.setdefault("native_tcp_proto_version", 2)
        c = module.MooncakeTransferEngineConnector({"host": "127.0.0.1", "role": role, "zmq_port": port, **config})
        made.append(c)
        return c

    yield make
    for c in made:
        c.engine.gate.set()
    for c in made:
        eventually(lambda: c._active_handlers == 0)
        # These are mock writers, now quiescent. Explicitly discard intentionally
        # retained unknown operations; production must retain them until exit.
        with c._state_lock:
            for buffer, sock in c._pending_receives.values():
                assert sock is None, "test left a live completion waiter"
                buffer.release()
            c._pending_receives.clear()
            c._in_flight_buffers.clear()
        c.close()
        eventually(lambda: c.pool is None)
        assert c not in module._RETAINED_CONNECTORS


def publish(sender, key="key"):
    ok, _, metadata = sender.put("0", "1", key, {"value": 42})
    assert ok
    return metadata


def receive(receiver, metadata, key="key", budget=1):
    return receiver.get_with_deadline("0", "1", key, metadata, deadline=time.monotonic() + budget)


def test_close_reclaims_idle_socket_before_receiver_thread_exits(connectors):
    """Completed transfers must not leave close() waiting on another thread's cache."""
    sender, receiver = connectors("sender", protocol="tcp"), connectors(protocol="tcp")
    metadata = publish(sender)
    endpoint = {name: metadata[name] for name in ("source_host", "source_port")}
    received = threading.Event()
    release_worker = threading.Event()
    cached_sockets = []

    def receive_and_hold():
        try:
            result, size = receiver.get("0", "1", "key", endpoint)
            assert result == {"value": 42} and size > 0
            cached_sockets.extend(receiver._req_local.cache.values())
            assert len(cached_sockets) == 1
            received.set()
            release_worker.wait()
        finally:
            cache = getattr(receiver._req_local, "cache", {})
            for sock in cache.values():
                sock.close(linger=0)
            cache.clear()

    with ThreadPoolExecutor(max_workers=2) as executor:
        worker = executor.submit(receive_and_hold)
        try:
            assert received.wait(5), "receive did not complete"
            assert not worker.done() and not cached_sockets[0].closed
            eventually(lambda: sender._active_handlers == 0)
            assert len(sender.engine.calls) == 1
            for connector in (sender, receiver):
                assert connector.allocator.free_blocks == [(0, connector.pool_size)]

            closer = executor.submit(receiver.close)
            closer.result(timeout=5)
            assert not worker.done()
            assert receiver.pool is None
            assert receiver.engine.unregistered.is_set()
            assert receiver.zmq_ctx.closed and cached_sockets[0].closed
        finally:
            release_worker.set()
            worker.result(timeout=5)


def test_late_success_retains_both_ends_and_defers_close(connectors):
    sender, receiver = connectors("sender"), connectors()
    metadata = publish(sender)
    key = sender._make_key("key", "0", "1")
    source = sender._local_buffers[key][2]
    sender.engine.gate.clear()
    start = time.monotonic()
    assert receive(receiver, metadata, budget=0.1) is None
    assert time.monotonic() - start < 0.75
    assert sender.engine.started.wait(1)
    buffer = receiver._pending_receives[key][0]
    assert not buffer._released
    assert not source._released
    assert receive(receiver, metadata) is None
    assert len(sender.engine.calls) == 1
    sender.close()
    receiver.close()
    assert not sender.engine.unregistered.is_set()
    assert not receiver.engine.unregistered.is_set()
    sender.engine.gate.set()
    eventually(lambda: sender.pool is None and receiver.pool is None)
    assert source._released and buffer._released


@pytest.mark.parametrize("mode", ["write_error", "write_raise", "legacy_error"])
@pytest.mark.parametrize("late", [False, True])
def test_ambiguous_native_result_pins_sources_destinations_and_capacity(connectors, monkeypatch, mode, late):
    sender = connectors("sender", max_inflight_sends=1, buffer_ttl_seconds=0.001)
    receiver = connectors(max_inflight_receives=1)
    metadata = publish(sender)
    key = sender._make_key("key", "0", "1")
    source = sender._local_buffers[key][2]
    # Emulate a peer returning the old wire error, which also carries no
    # remote completion proof. The receiver must treat it as ambiguous.
    if mode == "legacy_error":
        monkeypatch.setattr(module, "TRANS_UNKNOWN", module.TRANS_ERROR)
    sender.engine.mode = "write_error" if mode == "legacy_error" else mode
    if late:
        sender.engine.gate.clear()
    assert receive(receiver, metadata, budget=0.1 if late else 2) is None
    if late:
        assert sender.engine.started.wait(1)
        assert not source._released
        assert not receiver._pending_receives[key][0]._released
        sender.engine.gate.set()
        eventually(lambda: receiver._pending_receives[key][1] is None)
    buffer, sock = receiver._pending_receives[key]
    assert sock is None
    assert not buffer._released
    assert not source._released
    sender.cleanup(key)
    with sender._state_lock:
        item = sender._local_buffers[key]
        sender._local_buffers[key] = (*item[:5], time.monotonic() - 10)
    sender._cleanup_stale_buffers()
    assert sender._local_buffers[key][2] is source
    assert not sender.put("0", "1", "key", b"replacement")[0]
    assert receive(receiver, metadata, key="different") is None
    assert receiver.health()["receive_capacity_rejections"] == 1
    # Sender capacity is also exhausted: a different receiver gets a safe
    # pre-submission rejection, not another native operation.
    other = connectors()
    second = publish(sender, "second")
    assert receive(other, second, key="second") is None
    assert not other._pending_receives
    assert len(sender.engine.calls) == 1
    sender.close()
    receiver.close()
    assert not sender.engine.unregistered.is_set()
    assert not receiver.engine.unregistered.is_set()
    # A late native write after an SDK error still targets its original live
    # allocation. Nothing has unregistered or recycled either pool.
    sender.engine.finish_write()
    assert not buffer._released and not source._released


def test_expired_deadline_never_allocates_or_submits(connectors):
    receiver = connectors()
    assert receiver.get_with_deadline("0", "1", "key", deadline=time.monotonic() - 1) is None
    assert not receiver._receiving_keys
    assert not hasattr(receiver._req_local, "deadline")


@pytest.mark.parametrize("protocol", ["tcp", "rdma"])
@pytest.mark.parametrize("capability", [0, 1, 3])
def test_requires_exact_acknowledged_native_capability(connectors, monkeypatch, protocol, capability):
    def unexpected_startup(*args):
        pytest.fail("incompatible capability reached resource initialization")

    for name in ("_init_engine", "_init_pool", "_init_listener"):
        monkeypatch.setattr(module.MooncakeTransferEngineConnector, name, unexpected_startup)
    with pytest.raises(ValueError, match="native_tcp_proto_version=2"):
        connectors(protocol=protocol, native_tcp_proto_version=capability)


@pytest.fixture
def hunyuan_rdma_options(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "vllm_omni/deploy/hunyuan_image_3_moe.yaml"
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    sender_name = profile["stages"][0]["output_connectors"]["to_stage_1"]
    receiver_name = profile["stages"][1]["input_connectors"]["from_stage_0"]
    assert sender_name == receiver_name
    spec = profile["connectors"][sender_name]
    assert spec["name"] == "MooncakeTransferEngineConnector"
    for name in ("MC_TCP_PROTO", "MC_FORCE_TCP", "MC_FORCE_HCA", "RDMA_DEVICE_NAME"):
        monkeypatch.delenv(name, raising=False)
    return dict(spec["extra"])


@pytest.mark.parametrize("role", ["sender", "receiver"])
def test_hunyuan_rdma_requires_migration_before_startup(monkeypatch, hunyuan_rdma_options, role):
    # Bypass connectors(): its default capability would hide the shipped profile's omission.
    assert "native_tcp_proto_version" not in hunyuan_rdma_options
    options = {**hunyuan_rdma_options, "host": "127.0.0.1", "role": role}
    monkeypatch.setattr(module, "TransferEngine", Engine)

    def unexpected_startup(*args):
        pytest.fail("incompatible configuration reached native engine, pool or listener initialization")

    for name in ("_init_engine", "_init_pool", "_init_listener"):
        monkeypatch.setattr(module.MooncakeTransferEngineConnector, name, unexpected_startup)
    with pytest.raises(ValueError, match="native_tcp_proto_version=2"):
        module.MooncakeTransferEngineConnector(options)


@pytest.mark.parametrize("metadata_mode", ["inline", "queried"])
def test_hunyuan_rdma_explicit_capability_transfers(connectors, hunyuan_rdma_options, metadata_mode):
    # The fake engine models verified completion. This is not native RDMA validation.
    # Keep the shipped options except for local test addresses/ports; the fixture
    # substitutes a small CPU pool instead of allocating the configured 4 GiB.
    options = {**hunyuan_rdma_options, "native_tcp_proto_version": 2}
    options.pop("host")
    options.pop("zmq_port")
    sender, receiver = connectors("sender", **options), connectors(**options)
    metadata = publish(sender)
    if metadata_mode == "queried":
        metadata = {name: metadata[name] for name in ("source_host", "source_port")}
    result, size = receiver.get("0", "1", "key", metadata)
    assert result == {"value": 42}
    assert size > 0
    assert len(sender.engine.calls) == 1
    assert not receiver._pending_receives


def test_tcp_capability_mismatch_rejects_before_native_submission(connectors):
    sender = connectors("sender", protocol="tcp", native_tcp_proto_version=2)
    receiver = connectors(protocol="tcp", native_tcp_proto_version=2)
    metadata = publish(sender)
    metadata["native_tcp_proto_version"] = 1
    with pytest.raises(RuntimeError, match="acknowledged completion"):
        receive(receiver, metadata)
    assert not sender.engine.calls


@pytest.mark.parametrize("protocol", ["tcp", "rdma"])
@pytest.mark.parametrize("peer_capability", [0, 1, 2])
def test_sender_checks_completion_before_native_submission(connectors, monkeypatch, protocol, peer_capability):
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    sender = connectors("sender", protocol=protocol, native_tcp_proto_version=2)
    publish(sender)
    key = sender._make_key("key", "0", "1")
    sources, lengths = sender._local_buffers[key][:2]
    expected = [ctypes.string_at(address, size) for address, size in zip(sources, lengths)]
    # Valid, matching destinations make removing the guard reach the fake WRITE
    # safely instead of passing via a missing-source or length-mismatch rejection.
    destinations = [ctypes.create_string_buffer(size) for size in lengths]
    if protocol == "rdma":
        # A non-empty topology does not prove the effective transport: some
        # native builds select TCP for an unforced RDMA request.
        assert sender.engine.get_local_topology()
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        sock.connect(f"tcp://127.0.0.1:{sender.zmq_port}")
        request = module.MooncakeAgentMetadata(
            "127.0.0.1",
            1,
            key,
            [ctypes.addressof(buffer) for buffer in destinations],
            lengths,
            protocol_version=2,
            native_tcp_proto_version=peer_capability,
        )
        sock.send(msgspec.msgpack.encode(request))
        reply = sock.recv()
        if peer_capability == 2:
            assert reply == module.TRANS_DONE
            assert len(sender.engine.calls) == 1
            assert [buffer.raw for buffer in destinations] == expected
        else:
            assert reply == module.TRANS_NOT_SUBMITTED
            assert not sender.engine.calls
            assert key in sender._local_buffers
    finally:
        sock.close(linger=0)
        ctx.term()


@pytest.mark.parametrize("peer_capability", [0, 1, 2])
def test_rdma_force_hca_requires_acknowledged_completion_before_native_submission(
    connectors, monkeypatch, peer_capability
):
    """Treat build-dependent rdma+MC_FORCE_HCA paths as completion-uncertain."""
    monkeypatch.setenv("MC_FORCE_HCA", "1")
    sender = connectors("sender", protocol="rdma", native_tcp_proto_version=2)
    publish(sender)
    key = sender._make_key("key", "0", "1")
    sources, lengths = sender._local_buffers[key][:2]
    expected = [ctypes.string_at(address, size) for address, size in zip(sources, lengths)]
    destinations = [ctypes.create_string_buffer(size) for size in lengths]
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        sock.connect(f"tcp://127.0.0.1:{sender.zmq_port}")
        request = module.MooncakeAgentMetadata(
            "127.0.0.1",
            1,
            key,
            [ctypes.addressof(buffer) for buffer in destinations],
            lengths,
            protocol_version=2,
            native_tcp_proto_version=peer_capability,
        )
        sock.send(msgspec.msgpack.encode(request))
        reply = sock.recv()
        if peer_capability == 2:
            assert reply == module.TRANS_DONE
            assert len(sender.engine.calls) == 1
            assert [buffer.raw for buffer in destinations] == expected
        else:
            assert reply == module.TRANS_NOT_SUBMITTED
            assert not sender.engine.calls
            assert key in sender._local_buffers
    finally:
        sock.close(linger=0)
        ctx.term()


@pytest.mark.parametrize("peer_capability", [0, 1, 2])
def test_rdma_force_hca_receiver_requires_acknowledged_completion(connectors, monkeypatch, peer_capability):
    """Receiver rejects uncertain rdma+MC_FORCE_HCA before allocating or writing."""
    # Keep the sender on the verified RDMA path so the test isolates the
    # receiver-side capability guard. If that guard is removed, the fake native
    # write below can proceed and the negative cases fail for the right reason.
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)
    sender = connectors("sender", protocol="rdma", native_tcp_proto_version=2)
    monkeypatch.setenv("MC_FORCE_HCA", "1")
    monkeypatch.setattr(sender, "_requires_acknowledged_completion", lambda: False)
    receiver = connectors(protocol="rdma", native_tcp_proto_version=2)
    metadata = publish(sender)
    metadata["native_tcp_proto_version"] = peer_capability

    if peer_capability < 2:
        with pytest.raises(RuntimeError, match="acknowledged completion"):
            receive(receiver, metadata)
        assert not sender.engine.calls
        assert not receiver._pending_receives
    else:
        result, size = receive(receiver, metadata)
        assert size > 0
        assert result == {"value": 42}
        assert len(sender.engine.calls) == 1


def test_rdma_rejects_missing_hca(connectors, monkeypatch):
    monkeypatch.setattr(Engine, "topology", "{}")
    with pytest.raises(RuntimeError, match="available HCA"):
        connectors()


def test_rdma_rejects_unavailable_configured_hca(connectors, monkeypatch):
    with pytest.raises(RuntimeError, match="mlx5_1"):
        connectors(device_name="mlx5_1")


def test_rdma_force_hca_skips_python_topology_probe(connectors, monkeypatch):
    monkeypatch.setenv("MC_FORCE_HCA", "1")

    def fail_probe(self, device_name=None):
        raise AssertionError("topology probe should be skipped")

    monkeypatch.setattr(Engine, "get_local_topology", fail_probe)
    connectors()


def test_legacy_metadata_fails_before_write(connectors):
    sender, receiver = connectors("sender"), connectors()
    metadata = publish(sender)
    metadata.pop("protocol_version")
    with pytest.raises(RuntimeError, match="protocol v2"):
        receive(receiver, metadata)
    assert not sender.engine.calls
    assert not receiver._receiving_keys


def test_legacy_receiver_rejected_before_native_submission(connectors):
    sender = connectors("sender")
    publish(sender)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        sock.connect(f"tcp://127.0.0.1:{sender.zmq_port}")
        sock.send(msgspec.msgpack.encode(module.MooncakeAgentMetadata("127.0.0.1", 1, "key@0_1", [123], [8])))
        assert sock.recv() == module.TRANS_ERROR
        assert not sender.engine.calls
    finally:
        sock.close(linger=0)
        ctx.term()


def test_metadata_send_and_recv_share_one_budget(connectors, monkeypatch):
    receiver = connectors()
    clock = [10.0]
    options = {}

    class Socket:
        def setsockopt(self, option, value):
            options[option] = value

        def send(self, data):
            assert options[zmq.SNDTIMEO] == 1000
            clock[0] += 0.75

        def recv(self):
            assert options[zmq.RCVTIMEO] == 250
            return module.INFO_NOT_FOUND

    receiver._req_local.cache = {"tcp://127.0.0.1:1": Socket()}
    receiver._req_local.deadline = 11.0
    monkeypatch.setattr(module._time_mod, "monotonic", lambda: clock[0])
    try:
        assert receiver._query_metadata_at("key", "127.0.0.1", 1) is None
    finally:
        receiver._req_local.cache.clear()


def test_managed_source_is_owned_by_sender(connectors):
    sender, receiver = connectors("sender"), connectors()
    offset = sender.allocator.alloc(8)
    external = module.ManagedBuffer(sender.allocator, offset, 8, sender.pool)
    external.tensor.fill_(73)
    ok, _, metadata = sender.put("0", "1", "key", external)
    assert ok
    external.release()
    sender.pool[offset : offset + 8].fill_(2)
    result, size = receive(receiver, metadata)
    try:
        assert size == 8
        assert result.to_bytes() == bytes([73]) * 8
    finally:
        result.release()


def test_missing_source_is_a_safe_rejection(connectors, monkeypatch):
    sender, receiver = connectors("sender"), connectors()
    allocated = []
    allocate = receiver._alloc_recv_buffer

    def capture(*args):
        buffer, pointer = allocate(*args)
        allocated.append(buffer)
        return buffer, pointer

    monkeypatch.setattr(receiver, "_alloc_recv_buffer", capture)
    metadata = publish(sender)
    sender.cleanup(sender._make_key("key", "0", "1"))
    assert receive(receiver, metadata) is None
    assert not sender.engine.calls
    assert not receiver._pending_receives
    assert len(allocated) == 1 and allocated[0]._released


@pytest.fixture
def hunyuan_transfer_config():
    path = Path(__file__).resolve().parents[3] / "vllm_omni/deploy/hunyuan_image_3_moe.yaml"
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    sender, receiver = profile["stages"][:2]
    edge = (str(sender["stage_id"]), str(receiver["stage_id"]))
    name = sender["output_connectors"][f"to_stage_{edge[1]}"]
    assert receiver["input_connectors"][f"from_stage_{edge[0]}"] == name
    return OmniTransferConfig(connectors={edge: ConnectorSpec(**profile["connectors"][name])})


@pytest.mark.parametrize("stage_id", [0, 1])
def test_hunyuan_missing_capability_fails_before_stage_launch(hunyuan_transfer_config, stage_id):
    with pytest.raises(ValueError, match="native_tcp_proto_version=2"):
        get_stage_connector_config(hunyuan_transfer_config, stage_id)


@pytest.mark.parametrize("stage_id", [0, 1])
def test_hunyuan_declared_capability_passes_stage_preflight(hunyuan_transfer_config, stage_id, monkeypatch):
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory

    def unexpected_creation(*args, **kwargs):
        pytest.fail("stage configuration validation must not instantiate a native connector")

    monkeypatch.setattr(OmniConnectorFactory, "create_connector", unexpected_creation)
    hunyuan_transfer_config.connectors[("0", "1")].extra["native_tcp_proto_version"] = 2
    result = get_stage_connector_config(hunyuan_transfer_config, stage_id)
    edge_key = "to_stage_1" if stage_id == 0 else "from_stage_0"
    assert result[edge_key]["spec"]["extra"]["native_tcp_proto_version"] == 2


def test_mooncake_preflight_ignores_edges_of_other_stages(hunyuan_transfer_config):
    assert get_stage_connector_config(hunyuan_transfer_config, 2) == {}


def test_mooncake_default_connector_requires_capability():
    config = OmniTransferConfig(
        default_connector=ConnectorSpec(name="MooncakeTransferEngineConnector")
    )
    with pytest.raises(ValueError, match="native_tcp_proto_version=2"):
        get_stage_connector_config(config, 0)


@pytest.mark.parametrize("name", ["SharedMemoryConnector", "MoriTransferEngineConnector", "MooncakeStoreConnector"])
def test_stage_preflight_preserves_other_backend_defaults(name):
    config = OmniTransferConfig(connectors={("0", "1"): ConnectorSpec(name=name)})
    assert get_stage_connector_config(config, 1)["from_stage_0"]["spec"]["name"] == name


def test_stage_preflight_without_transfer_config():
    assert get_stage_connector_config(None, 0) == {}
