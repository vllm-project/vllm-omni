# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import ResolvedRevision

from vllm_omni.distributed.ec_transfer.client import connect_encoder
from vllm_omni.distributed.ec_transfer.server import (
    EncoderIPCConnector,
    EncoderProducerMixin,
    EncoderServer,
    EncoderWork,
    build_encoder_engine_args,
    run_encoder_step,
)
from vllm_omni.distributed.ec_transfer.transport import (
    capture_encoder_work,
    consume_embeddings,
    create_ec_connector,
    pack_embeddings,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_encoder_server_generic_protocol_session_scoping_and_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    tmp_path.chmod(0o700)
    mc = SimpleNamespace(model="generic-encoder", revision="abc123", dtype=torch.float32)

    class FakeModel:
        encoder_device = torch.device("cpu")

        @staticmethod
        def encoder_capabilities():
            return {"version": 1, "modes": ["dense"]}

        @staticmethod
        def scope_payload(peer: str, operation: str, payload):
            if operation != "stateful":
                return payload, ()
            scoped = [(peer, sid) for sid in payload]
            return scoped, scoped

    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.model_executor.driver_worker.worker.get_model.return_value = FakeModel()
    producer = create_ec_connector(str(tmp_path), "ec_producer")
    path = tmp_path / "generic.sock"

    with EncoderServer(path, tmp_path, engine) as server, ThreadPoolExecutor(1) as pool, ExitStack() as stack:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)

        channel, caps = connect_encoder(str(path), mc, stack)
        assert caps == {"version": 1, "modes": ["dense"]}

        # Stateless operation passes payload untouched and forwards timing spans.
        def call_timed():
            with capture_encoder_work(True) as spans:
                out = channel.call("dense", {"pixels": torch.ones(4, 4)})
            return out, spans

        future = pool.submit(call_timed)
        work = server.inbox.get(timeout=5)
        assert work.operation == "dense" and work.spans == []
        pixels = weakref.ref(work.payload["pixels"])
        work.spans.append((100, 250))
        packed, layout, rows = pack_embeddings([torch.ones(2, 4)])
        producer.save_caches({work.key: packed}, work.key)
        work.reply(True, (work.key, layout, rows))
        out, spans = future.result(timeout=5)
        torch.testing.assert_close(out[0], torch.ones(2, 4))
        assert spans == [(100, 250)]
        assert pixels() is None

        # Stateful operation scopes sessions per peer and releases them on disconnect.
        future = pool.submit(channel.call, "stateful", ["s1"])
        work = server.inbox.get(timeout=5)
        scoped_session = work.payload[0]
        assert isinstance(scoped_session, tuple) and scoped_session[1] == "s1"
        work.reply(True, pack_embeddings([None]))
        assert future.result(timeout=5) == [None]

        channel.sock.close()
        release = server.inbox.get(timeout=5)
        assert release.operation == "release" and release.payload == scoped_session


@pytest.mark.parametrize(
    ("revision", "other_revision"),
    [
        (None, "v1"),
        ("v1", None),
        (ResolvedRevision("a" * 40), ResolvedRevision("b" * 40)),
    ],
)
def test_encoder_handshake_checks_revision_and_socket_permissions(tmp_path, revision, other_revision):
    mc = SimpleNamespace(model="generic", revision=revision, dtype=torch.float32)
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.model_executor.driver_worker.worker.get_model.return_value = SimpleNamespace(
        encoder_capabilities=lambda: True
    )
    tmp_path.chmod(0o700)
    path = tmp_path / "e"
    with EncoderServer(path, tmp_path, engine) as server, ExitStack() as stack:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        with pytest.raises(ValueError, match="revision"):
            connect_encoder(str(path), SimpleNamespace(model=mc.model, revision=other_revision, dtype=mc.dtype), stack)
    tmp_path.chmod(0o755)
    with ExitStack() as stack, pytest.raises(ValueError, match="private"):
        connect_encoder(str(path), mc, stack)


def test_encoder_server_coalesces_releases_and_stops_on_owner_eof(tmp_path, monkeypatch):
    from vllm_omni.distributed.ec_transfer import server as ec_server

    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_seqs = 1
    engine.vllm_config.model_config = SimpleNamespace(model="generic", revision=None, dtype=torch.float32)
    engine.model_executor.driver_worker.worker.get_model.return_value = SimpleNamespace(
        encoder_capabilities=lambda: True
    )
    seen_batches: list[list[str]] = []
    monkeypatch.setattr(
        ec_server, "run_encoder_step", lambda _engine, _model, batch: seen_batches.append([w.operation for w in batch])
    )
    with EncoderServer(tmp_path / "e", tmp_path, engine) as server:
        server.inbox.put(EncoderWork("release", "s1"))
        server.inbox.put(EncoderWork("release", "s2"))
        server.inbox.put(EncoderWork("dense", []))
        server.inbox.put(None)
        server.run()
    assert seen_batches == [["release", "release", "dense"]]

    with EncoderServer(tmp_path / "e2", tmp_path, engine) as server:
        owner, child = socket.socketpair()
        with child:
            owner.close()
            server._watch_owner(child)
            server.run()
        engine.step.assert_not_called()

    # Shutdown sentinel arriving mid-drain fails already-dequeued works instead of hanging callers.
    engine.vllm_config.scheduler_config.max_num_seqs = 4
    with EncoderServer(tmp_path / "e3", tmp_path, engine) as server:
        pending_work = EncoderWork("dense", [])
        server.inbox.put(pending_work)
        server.inbox.put(None)
        server.run()
    assert pending_work.result.done() and pending_work.result.result() == (False, "Encoder server shutting down")

    # Works queued right behind the shutdown sentinel are drained and failed on exit.
    seen_batches.clear()
    with EncoderServer(tmp_path / "e4", tmp_path, engine) as server:
        trailing_a = EncoderWork("dense", [])
        trailing_b = EncoderWork("dense", [])
        server.inbox.put(None)
        server.inbox.put(trailing_a)
        server.inbox.put(trailing_b)
        server.run()
    assert seen_batches == []
    for work in (trailing_a, trailing_b):
        assert work.result.done() and work.result.result() == (False, "Encoder server shutting down")
    late_work = EncoderWork("dense", [])
    server.inbox.put(late_work)
    assert late_work.result.done() and late_work.result.result() == (False, "Encoder server shutting down")

    # Active idle connections are woken and shut down cleanly when server.run() exits.
    tmp_path.chmod(0o700)
    sock_path = tmp_path / "e5.sock"
    with EncoderServer(sock_path, tmp_path, engine) as server, ExitStack() as stack:
        runner = Thread(target=server.run, daemon=True)
        runner.start()
        channel, _ = connect_encoder(str(sock_path), engine.vllm_config.model_config, stack)
        server.inbox.put(None)
        runner.join(timeout=5)
        assert not runner.is_alive()
        with pytest.raises((EOFError, OSError)):
            channel.exchange(("dense", []))


def test_serve_encoder_engine_dev_shm_fallback_and_startup_sigterm(tmp_path, monkeypatch):
    import signal
    import tempfile
    from unittest.mock import MagicMock

    from vllm_omni.distributed.ec_transfer import server as ec_server
    from vllm_omni.distributed.ec_transfer.server import serve_encoder_engine

    orig_tempdir = tempfile.TemporaryDirectory

    def fake_tempdir(*, prefix="", dir=None):
        if dir == "/dev/shm":
            raise PermissionError("read-only /dev/shm")
        return orig_tempdir(prefix=prefix, dir=str(tmp_path))

    tmp_path.chmod(0o700)
    engine = Mock()
    seen_transfer: dict[str, str] = {}

    def fake_build_engine(_args, transfer):
        seen_transfer["path"] = transfer.ec_connector_extra_config["shared_storage_path"]
        return engine

    server_cm = MagicMock()
    server_cm.__enter__.return_value.model.pending_by_key = {}
    monkeypatch.setattr(tempfile, "TemporaryDirectory", fake_tempdir)
    monkeypatch.setattr(ec_server.signal, "signal", Mock())
    monkeypatch.setattr(ec_server, "EncoderServer", lambda *a, **kw: server_cm)
    monkeypatch.setattr(ec_server, "get_ec_transfer", lambda: Mock())
    args = SimpleNamespace(
        ec_transfer_config={"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"},
        control_fd=None,
        socket_path=tmp_path / "e.sock",
    )
    serve_encoder_engine(args, fake_build_engine)
    assert seen_transfer["path"].startswith(str(tmp_path))
    engine.shutdown.assert_called_once_with()

    # Startup SIGTERM with control_fd installs death signal, cleans temp dir, and returns cleanly.
    owner, child = socket.socketpair()
    created_dir: list[str] = []
    events: list[tuple[object, ...]] = []

    def interrupted_build(_args, transfer):
        events.append(("build_engine",))
        created_dir.append(transfer.ec_connector_extra_config["shared_storage_path"])
        raise KeyboardInterrupt

    monkeypatch.setattr(tempfile, "TemporaryDirectory", orig_tempdir)
    monkeypatch.setattr(
        "vllm_omni.engine.stage_init_utils.set_death_signal", lambda sig: events.append(("death_signal", sig))
    )
    monkeypatch.setattr(ec_server.signal, "signal", lambda sig, h: events.append(("signal", sig, h)))
    try:
        serve_encoder_engine(
            SimpleNamespace(
                ec_transfer_config={
                    "ec_connector": "ECExampleConnector",
                    "ec_role": "ec_producer",
                    "ec_connector_extra_config": {"shared_storage_path": str(tmp_path)},
                },
                control_fd=child.detach(),
                socket_path=None,
            ),
            interrupted_build,
        )
    finally:
        owner.close()
    assert events == [
        ("death_signal", signal.SIGTERM),
        ("signal", signal.SIGTERM, signal.default_int_handler),
        ("build_engine",),
    ]
    assert len(created_dir) == 1 and not (tmp_path / created_dir[0]).exists()

    # Reject non-ECExampleConnector configs and avoid mutating an explicit ec_transfer_config.
    with pytest.raises(ValueError, match="ECExampleConnector ec_producer"):
        serve_encoder_engine(
            SimpleNamespace(
                ec_transfer_config={"ec_connector": "CustomBackend", "ec_role": "ec_producer"},
                control_fd=None,
                socket_path=tmp_path / "bad.sock",
            ),
            fake_build_engine,
        )

    explicit = {
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {"shared_storage_path": str(tmp_path)},
    }
    seen_ipc: list[bool] = []

    def fake_server(*_a, **kw):
        seen_ipc.append(kw["ipc"])
        return server_cm

    owner2, child2 = socket.socketpair()
    monkeypatch.setattr(ec_server, "EncoderServer", fake_server)
    monkeypatch.setattr(ec_server.signal, "signal", Mock())
    try:
        serve_encoder_engine(
            SimpleNamespace(ec_transfer_config=explicit, control_fd=child2.detach(), socket_path=None),
            fake_build_engine,
        )
    finally:
        owner2.close()
    assert seen_ipc == [False]
    assert explicit["ec_connector"] == "ECExampleConnector"
    assert explicit["ec_connector_extra_config"] == {"shared_storage_path": str(tmp_path)}


def test_ipc_connector_publishes_to_slot_falls_back_to_ec_and_records_copy_error(tmp_path, monkeypatch):
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_producer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    connector = EncoderIPCConnector(
        SimpleNamespace(model_config=None, ec_transfer_config=transfer), ECConnectorRole.WORKER
    )
    consumer = create_ec_connector(str(tmp_path), "ec_consumer")
    tensors = [torch.arange(6, dtype=torch.float32).reshape(2, 3), None, torch.ones(1, 3)]
    packed, layout, rows = pack_embeddings(tensors)
    fits, overflow, no_slot, empty = (EncoderWork("patches", []) for _ in range(4))
    for w in (fits, overflow, no_slot):
        w.descriptor = (w.key, layout, rows)
    empty.descriptor = (None, layout, [None])
    fits.slot = Mock(buffer=torch.empty(packed.nbytes, dtype=torch.uint8))
    overflow.slot = Mock(buffer=torch.full((4,), 9, dtype=torch.uint8))
    connector.pending_by_key = {w.key: w for w in (fits, overflow, no_slot, empty)}

    cache = {
        fits.key: packed,
        overflow.key: packed,
        no_slot.key: packed,
        empty.key: packed[:0],
        "untracked": torch.ones(2, 2),
    }
    connector.save_caches(cache, fits.key)
    assert isinstance(fits.descriptor[0], dict) and not consumer.has_cache_item(fits.key)
    torch.testing.assert_close(consume_embeddings(None, tmp_path, fits.descriptor, fits.slot.buffer), tensors)

    connector.save_caches(cache, overflow.key)
    assert consumer.has_cache_item(overflow.key) and (overflow.slot.buffer == 9).all()

    connector.save_caches(cache, no_slot.key)
    assert consumer.has_cache_item(no_slot.key)

    connector.save_caches(cache, empty.key)
    assert not consumer.has_cache_item(empty.key)

    connector.save_caches(cache, "untracked")
    assert consumer.has_cache_item("untracked")

    broken = EncoderWork("patches", [])
    broken.descriptor = (broken.key, layout, rows)
    broken.slot = Mock(buffer=Mock(numel=Mock(return_value=packed.nbytes), device=packed.device))
    broken.slot.buffer.__getitem__ = Mock(side_effect=TypeError("slot copy failed"))
    connector.pending_by_key = {broken.key: broken}
    cache[broken.key] = packed
    connector.save_caches(cache, broken.key)
    assert broken.error is not None and "slot copy failed" in broken.error
    assert set(cache) == {"untracked"}


def test_run_encoder_step_clears_pending_on_error_and_orders_ipc_events():
    work = EncoderWork("dense", [1, 2])
    model = SimpleNamespace(
        pending=[],
        pending_by_key={},
        prepare_request=lambda w, index, budget: w.request(index, "image", 1, budget),
        discard_state=Mock(),
    )
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 64
    engine.step.side_effect = RuntimeError("scheduler crash")
    with pytest.raises(RuntimeError, match="scheduler crash"):
        run_encoder_step(engine, model, [work])
    engine.abort_requests.assert_called_once_with([work.key])
    assert not model.pending and not model.pending_by_key
    assert work.result.done() and work.result.result() == (False, "Encoder step failed")

    # IPC events: wait before step, record output before resolving future (including pre-admission error).
    slot = Mock(buffer=torch.empty(64, dtype=torch.uint8))
    ok_work = EncoderWork("dense", [], slot=slot)
    observed: list[bool] = []
    ok_work.result.add_done_callback(lambda _: observed.append(slot.sent.record.called))

    def finish_step():
        slot.received.wait.assert_called_once_with()
        slot.sent.record.assert_not_called()
        ok_work.descriptor = (ok_work.key, "layout", [1])
        item = SimpleNamespace(finished=True, request_id=ok_work.key, ec_transfer_params={ok_work.key: {}})
        return {0: SimpleNamespace(outputs=[item])}, True

    engine.step.side_effect = finish_step
    run_encoder_step(engine, model, [ok_work])
    assert observed == [True] and ok_work.result.result() == (True, ok_work.descriptor)

    bad_work = EncoderWork("dense", [], slot=slot)
    model.prepare_request = Mock(side_effect=AssertionError())
    run_encoder_step(engine, model, [bad_work])
    assert bad_work.result.result() == (False, "AssertionError")
    assert slot.sent.record.call_count == slot.received.wait.call_count == 2
    model.discard_state.assert_called_with(bad_work)

    # A failing add_request isolates only that work item instead of crashing the step loop.
    bad_add = EncoderWork("dense", [])
    good_add = EncoderWork("dense", [])
    model.prepare_request = lambda w, index, budget: w.request(index, "image", 1, budget)
    engine.add_request.side_effect = [ValueError("invalid request"), None]

    def finish_good():
        good_add.descriptor = (good_add.key, "layout", [1])
        item = SimpleNamespace(finished=True, request_id=good_add.key, ec_transfer_params={good_add.key: {}})
        return {0: SimpleNamespace(outputs=[item])}, True

    engine.step.side_effect = finish_good
    run_encoder_step(engine, model, [bad_add, good_add])
    assert bad_add.result.result() == (False, "invalid request")
    assert good_add.result.result() == (True, good_add.descriptor)


def test_encoder_producer_mixin_dispatch_spans_mrope_and_engine_args(monkeypatch):
    class Base:
        def get_mrope_input_positions(self, input_tokens, mm_features=None, **kwargs):
            return torch.full((3, len(input_tokens)), 7, dtype=torch.long), 42

    class DummyProducer(EncoderProducerMixin, Base):
        def __init__(self):
            self.config = SimpleNamespace(hidden_size=4)
            self._init_encoder_producer()
            self.calls = []

        def dispatch_encoder_work(self, operation, payload):
            self.calls.append((operation, list(payload)))
            return [torch.ones(1, 4) * x for x in payload]

    producer = DummyProducer()
    w1 = EncoderWork("vision", [1, 2], spans=[])
    w2 = EncoderWork("other", [4])
    producer.pending = [w1, w2]
    out = producer.embed_multimodal(duplex_slot=torch.tensor([0, 1]))
    assert len(out) == 2
    assert producer.calls == [("vision", [1, 2]), ("other", [4])]
    assert w1.spans and w2.spans is None
    assert w1.descriptor is not None and w2.descriptor is not None

    duplex_feature = SimpleNamespace(data={"duplex_slot": SimpleNamespace(data=torch.tensor([0]))})
    positions, delta = producer.get_mrope_input_positions([1, 2, 3, 4], mm_features=[duplex_feature])
    assert delta == 0 and positions.shape == (3, 4)
    torch.testing.assert_close(positions[0], torch.arange(4, dtype=torch.long))
    torch.testing.assert_close(positions[2], torch.arange(4, dtype=torch.long))

    normal_feature = SimpleNamespace(data={"image_grid_thw": SimpleNamespace(data=torch.tensor([[1, 2, 2]]))})
    fallback_pos, fallback_delta = producer.get_mrope_input_positions([1, 2, 3], mm_features=[normal_feature])
    assert fallback_delta == 42
    torch.testing.assert_close(fallback_pos, torch.full((3, 3), 7, dtype=torch.long))

    args = SimpleNamespace(
        model="m",
        revision=None,
        trust_remote_code=False,
        dtype="bfloat16",
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.1,
        hf_overrides={"a": 1},
        control_fd=None,
        enforce_eager=False,
    )
    stub = Mock()
    monkeypatch.setattr("vllm_omni.engine.arg_utils.OmniEngineArgs", stub)
    build_encoder_engine_args(args, Mock(), model_arch="Dummy", model_stage="thinker")
    kw = stub.call_args.kwargs
    assert kw["mm_encoder_only"] is True
    assert kw["enforce_eager"] is True
    assert kw["model_arch"] == "Dummy"
    assert kw["hf_overrides"] == {"a": 1}
