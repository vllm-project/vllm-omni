# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.distributed.ec_transfer.client import connect_encoder
from vllm_omni.distributed.ec_transfer.engine import EncoderWork
from vllm_omni.distributed.ec_transfer.server import EncoderServer
from vllm_omni.distributed.ec_transfer.transport import (
    capture_encoder_work,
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
                out = channel.call("dense", {"tag": 7})
            return out, spans

        future = pool.submit(call_timed)
        work = server.inbox.get(timeout=5)
        assert work.operation == "dense" and work.payload == {"tag": 7} and work.spans == []
        work.spans.append((100, 250))
        packed, layout, rows = pack_embeddings([torch.ones(2, 4)])
        producer.save_caches({work.key: packed}, work.key)
        work.reply(True, (work.key, layout, rows))
        out, spans = future.result(timeout=5)
        torch.testing.assert_close(out[0], torch.ones(2, 4))
        assert spans == [(100, 250)]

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


def test_encoder_server_coalesces_releases_and_stops_on_owner_eof(tmp_path, monkeypatch):
    from vllm_omni.distributed.ec_transfer import server as ec_server

    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_seqs = 1
    engine.vllm_config.model_config = SimpleNamespace(model="generic", revision=None, dtype=torch.float32)
    seen_batches: list[list[str]] = []
    monkeypatch.setattr(
        ec_server, "run_encoder_step", lambda _engine, _model, batch: seen_batches.append([w.operation for w in batch])
    )
    with EncoderServer(tmp_path / "e", tmp_path, engine, capabilities=True) as server:
        server.inbox.put(EncoderWork("release", "s1"))
        server.inbox.put(EncoderWork("release", "s2"))
        server.inbox.put(EncoderWork("dense", []))
        server.inbox.put(None)
        server.run()
    assert seen_batches == [["release", "release", "dense"]]

    with EncoderServer(tmp_path / "e2", tmp_path, engine, capabilities=True) as server:
        owner, child = socket.socketpair()
        with child:
            owner.close()
            server._watch_owner(child)
            server.run()
        engine.step.assert_not_called()
