# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify the optional Linux SHM byte backend through the public connector."""

import importlib
import importlib.util
import multiprocessing as mp
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import Barrier
from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _kv(backend, *, send=False):
    return OmniKVTransferManager(
        OmniKVCacheConfig(
            connector_config={"type": "SharedMemoryConnector", "shm_backend": backend},
            need_send_cache=send,
            need_recv_cache=not send,
            stage_id=0 if send else 1,
            recv_timeout=0,
        )
    )


def test_python_never_imports_extension(monkeypatch):
    original = importlib.import_module

    def checked(name, *args, **kwargs):
        if name == "_omni_connector":
            pytest.fail("Python backend tried to load Rust")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", checked)
    for cfg in ({}, {"shm_backend": "python"}):
        with SharedMemoryConnector(cfg) as c:
            key = uuid.uuid4().hex
            assert c.put("0", "1", key, 10)[0]
            assert c.get("0", "1", key)[0] == 10


@pytest.mark.parametrize(
    "backend,module,match",
    [
        (None, None, "Invalid shm_backend"),
        ("other", None, "Invalid shm_backend"),
        ("rust", None, "_omni_connector"),
        ("rust", SimpleNamespace(ABI_VERSION=2), "ABI 1"),
        ("rust", SimpleNamespace(ABI_VERSION=1), "ABI 1"),
    ],
)
def test_configuration_failures_propagate(monkeypatch, backend, module, match):
    monkeypatch.setitem(sys.modules, "_omni_connector", module)
    cfg = {"shm_backend": backend}
    with pytest.raises((RuntimeError, ValueError), match=match):
        SharedMemoryConnector(cfg)
    with pytest.raises(ValueError, match=match):
        OmniConnectorFactory.create_connector(ConnectorSpec(name="SharedMemoryConnector", extra=cfg))
    for send in [False, True]:
        with pytest.raises((RuntimeError, ValueError), match=match):
            _kv(backend, send=send)


def test_rust_rejects_platform_override():
    class CustomStorage(SharedMemoryConnector):
        def _read_bytes(self, metadata):
            raise AssertionError

    with pytest.raises(ValueError, match="standard Linux"):
        CustomStorage({"shm_backend": "rust"})


@pytest.fixture
def native():
    if importlib.util.find_spec("_omni_connector") is None:
        pytest.skip("requires the optional Rust SHM extension")
    return importlib.import_module("_omni_connector")


def test_lazy_receiver_propagates_setup_failure(native, monkeypatch):
    manager = _kv("rust")
    try:
        assert manager._connector is None
        monkeypatch.setitem(sys.modules, "_omni_connector", None)
        with pytest.raises(ValueError, match="_omni_connector"):
            manager.receive_kv_cache_for_request("r")
        assert manager._connector is None
    finally:
        manager.close()


def _recv(channel):
    assert channel.poll(90)
    return channel.recv()


def _exchange(channel, producer, cases):
    for atomic, tx, rx, key in cases:
        backend = tx if producer else rx
        config = dict(stage_id=0 if producer else 1, shm_backend=backend, atomic_chunk_shm=atomic, wakeup_scope=key)
        with SharedMemoryConnector(config) as c:
            assert (c._rust is not None) == (backend == "rust")
            payload = {"data": [1, 2, b"payload"]}
            for i in range(2):
                name = f"{key}_{i}"
                if producer:
                    assert _recv(channel) == "ready"
                    ok, size, meta = c.put("0", "1", name, payload)
                    assert ok and size == meta["size"]
                    channel.send((meta, size))
                    assert _recv(channel) == "read"
                    assert not c._shm_exists(name)
                else:
                    channel.send("ready")
                    meta, size = _recv(channel)
                    assert c.get("0", "1", name, meta if i else None) == (payload, size)
                    assert c.get("0", "1", name) is None
                    channel.send("read")


def test_spawned_python_rust_interop(native):
    ctx = mp.get_context("spawn")
    left, right = ctx.Pipe()
    backends = ("python", "rust")
    cases = [(a, tx, rx, uuid.uuid4().hex) for a, tx, rx in product((False, True), backends, backends)]
    peers = [
        ctx.Process(target=_exchange, args=(left, True, cases)),
        ctx.Process(target=_exchange, args=(right, False, cases)),
    ]
    try:
        for p in peers:
            p.start()
        left.close()
        right.close()
        for p in peers:
            p.join(timeout=120)
            assert p.exitcode == 0
    finally:
        for p in peers:
            if p.is_alive():
                p.kill()
                p.join(timeout=10)


def _rust_connector(*, atomic=False):
    return SharedMemoryConnector(dict(shm_backend="rust", atomic_chunk_shm=atomic, wakeup_scope=uuid.uuid4().hex))


def test_unsafe_names_rejected_before_lock(native, monkeypatch):
    with _rust_connector() as c:
        monkeypatch.setattr(c, "_lock_file", lambda name: pytest.fail("attempted lock for invalid name"))
        for name in ("", ".", "..", "../bad", "a/b", "a\0b"):
            assert c.put("0", "1", name, 1) == (False, 0, None)
            with pytest.raises(ValueError, match="segment name"):
                c.get("0", "1", name)
            with pytest.raises(ValueError, match="segment name"):
                c.get("0", "1", "key", {"shm": {"name": name}})
            with pytest.raises(ValueError, match="segment name"):
                c.get("0", "1", name, {"shm": {"name": "key"}})


def test_locked_replacement_and_slicing(native):
    key = uuid.uuid4().hex
    with _rust_connector() as c:
        assert c.put("0", "1", key, 0)[0]
        ok, size, metadata = c.put("0", "1", key, "replacement")
        assert ok
        metadata["shm"]["size"] = size + 1
        assert c.get("0", "1", key, metadata) == ("replacement", size)
        with pytest.raises(ValueError):
            c._write_bytes(b"", key)
        for size in (None, -2, -10, 0, 8):
            meta = c._write_bytes(bytearray(b"data"), key)
            if size is None:
                del meta["size"]
            else:
                meta["size"] = size
            assert c._read_bytes(meta) == b"data"[:size]


@pytest.mark.parametrize("atomic", [False, True])
def test_failed_byte_io_before_claim(native, monkeypatch, atomic):
    def fail(*args):
        raise OSError("injected")

    key = uuid.uuid4().hex
    with _rust_connector(atomic=atomic) as c:
        with monkeypatch.context() as m:
            m.setattr(native, "publish_atomic" if atomic else "locked_write", fail)
            assert c.put("0", "1", key, 7) == (False, 0, None)
            assert not c._shm_exists(key) and key not in c._pending_keys
        assert c.put("0", "1", key, 8)[0]
        with monkeypatch.context() as m:
            m.setattr(native, "consume_atomic" if atomic else "locked_read", fail)
            assert c.get("0", "1", key) is None
            assert c._shm_exists(key) and key in c._pending_keys
        assert c.get("0", "1", key)[0] == 8


def test_cleanup_during_locked_read(native, monkeypatch):
    key = uuid.uuid4().hex
    read = native.locked_read
    with _rust_connector() as c:

        def consume(name, size):
            data = read(name, size)
            assert c.cleanup(key)
            return data

        assert c.put("0", "1", key, 9)[0]
        monkeypatch.setattr(native, "locked_read", consume)
        assert c.get("0", "1", key)[0] == 9
        assert not c._shm_exists(key) and key not in c._pending_keys


@pytest.mark.parametrize("atomic", [False, True])
def test_failure_after_claim(native, monkeypatch, atomic):
    key = uuid.uuid4().hex
    with _rust_connector(atomic=atomic) as c:
        target, method = (native, "consume_atomic") if atomic else (c, "_read_bytes")
        consume = getattr(target, method)

        def fail(*args):
            consume(*args)
            raise native.ClaimedError("after unlink")

        assert c.put("0", "1", key, 3)[0]
        monkeypatch.setattr(target, method, fail)
        with pytest.raises(PermanentTransferError, match="after unlink"):
            c.get("0", "1", key)
        assert c.health()["gets"] == 0
        assert not c._shm_exists(key) and key not in c._pending_keys
        assert not os.path.exists(c._lock_file(key))


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("error", [FileNotFoundError, BlockingIOError, None])
def test_decode_failure_after_claim(native, monkeypatch, atomic, error):
    def fail(raw):
        raise error("decode failed")

    def corrupt(value, buffer):
        buffer[:] = b"\xc1"
        return 1

    for backend in ("rust", "python"):
        key = uuid.uuid4().hex
        with SharedMemoryConnector(dict(shm_backend=backend, atomic_chunk_shm=atomic, wakeup_scope=key)) as c:
            if error is None:
                monkeypatch.setattr(c._serde, "serialize_into", corrupt)
            else:
                monkeypatch.setattr(c._serde, "deserialize", fail)
            ok, _, metadata = c.put("0", "1", key, 3)
            assert ok
            if backend == "rust":
                with pytest.raises(PermanentTransferError, match="claimed SHM"):
                    c.get("0", "1", key, metadata)
                assert key not in c._pending_keys
            else:
                assert c.get("0", "1", key, metadata) is None
            assert not c._shm_exists(key) and not os.path.exists(c._lock_file(key))
            assert c.health()["gets"] == 0


@pytest.mark.parametrize("atomic", [False, True])
def test_wakeup_failure_keeps_publication(native, monkeypatch, atomic):
    def fail(stage):
        raise RuntimeError("hint failure")

    key = uuid.uuid4().hex
    with _rust_connector(atomic=atomic) as c:
        monkeypatch.setattr(c, "_wake_receiver", fail)
        ok, size, _ = c.put("0", "1", key, 7)
        assert ok and c.health()["puts"] == 1
        assert c.get("0", "1", key) == (7, size)


def test_atomic_duplicate_and_competing_reads(native):
    key = uuid.uuid4().hex
    ready = Barrier(2, timeout=10)
    with _rust_connector(atomic=True) as c:

        def read():
            ready.wait()
            return c.get("0", "1", key)

        ok, size, _ = c.put("0", "1", key, "first")
        assert ok
        assert c.put("0", "1", key, "duplicate") == (False, 0, None)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(read), pool.submit(read)]
            results = [f.result(timeout=15) for f in futures]
        assert results.count(None) == results.count(("first", size)) == 1
        assert c.health()["gets"] == 1 and key not in c._pending_keys
