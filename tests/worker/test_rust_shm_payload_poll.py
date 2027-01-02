# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import multiprocessing as mp
from contextlib import closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch

from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
native = pytest.importorskip("_omni_connector")
HOOKS = ("encode_tensor", "decode_tensor", "merge_payload")


def _endpoint(stage, scope, atomic):
    extra = dict(shm_backend="rust", wakeup_scope=scope, atomic_chunk_shm=atomic)
    config = SimpleNamespace(stage_id=stage, stage_connector_config={"name": "SharedMemoryConnector", "extra": extra})
    return closing(OmniRunnerDataPlane._create_connector(config))


def _chunk(index, width):
    return {
        "codes": {"text": [index], "audio": [index]},
        "embed": {
            "decode": torch.arange(2 * width).reshape(2, width) + 10 * index,
            "decode_token_start": index,
            "decode_token_end": index + 2,
        },
        "meta": {"finished": bool(index), "override_keys": [["codes", "audio"]]},
    }


def _watch_hooks(monkeypatch):
    for name in HOOKS:
        monkeypatch.setattr(native, name, Mock(wraps=getattr(native, name)))


def _receiver():
    plane = object.__new__(OmniRunnerDataPlane)
    plane.init_omni_connectors(SimpleNamespace(stage_id=1, async_chunk=True, worker_type="ar"))
    outputs: list[Any] = []
    plane.set_omni_connector_output_sink(outputs.append)
    return plane, outputs


def _assert_merged(plane):
    good = plane.get_local_stage_payload("good")
    assert good["codes"] == {"text": [0, 1], "audio": [1]}
    assert good["embed"]["decode_token_end"] == 3
    torch.testing.assert_close(good["embed"]["decode"], torch.tensor([[0, 1], [2, 3], [12, 13]]))


@pytest.mark.parametrize("atomic", [False, True])
def test_poll_rust_chunks_keeps_failed_merge_separate(monkeypatch, atomic):
    _watch_hooks(monkeypatch)
    plane, outputs = _receiver()
    streams = {"bad": uuid4().hex, "good": uuid4().hex}
    scope = uuid4().hex
    with _endpoint(0, scope, atomic) as tx, _endpoint(1, scope, atomic) as rx:
        plane._omni_connector = rx
        get = Mock(wraps=rx.get)
        monkeypatch.setattr(rx, "get", get)
        plane.register_receivers(
            [
                OmniChunkRecvHandle(request_id=req, external_req_id=stream, client_index=i)
                for i, (req, stream) in enumerate(streams.items(), 7)
            ]
        )

        for stream in streams.values():
            assert tx.put("0", "1", f"{stream}_0_0", _chunk(0, 2))[0]
        assert plane._poll_pending_requests_once(list(streams)) == list(streams)
        assert len(outputs) == 1 and outputs.pop().chunk_ready_req_ids == set(streams)
        previous = plane._send_side_request_payload[streams["bad"]]
        staged = plane.get_local_stage_payload("bad")

        for req, stream in streams.items():
            width = 3 if req == "bad" else 2
            assert tx.put("0", "1", f"{stream}_0_1", _chunk(1, width))[0]
        assert not plane._poll_pending_requests_once(list(streams))
        assert not plane._poll_pending_requests_once(list(streams))

        assert len(outputs) == 2
        failure, delivered = outputs
        assert not failure.chunk_ready_req_ids
        client, reason = failure.permanent_recv_failures["bad"]
        assert client == 7 and "merge failed" in reason
        assert delivered.chunk_ready_req_ids == delivered.chunk_finished_req_ids == {"good"}
        assert not delivered.permanent_recv_failures
        assert plane.get_local_stage_payload("bad") is staged
        assert plane._send_side_request_payload[streams["bad"]] is previous
        expected = _chunk(0, 2)
        for state in (staged, previous):
            assert state["meta"] == expected["meta"]
            assert state["codes"] == expected["codes"]
            torch.testing.assert_close(state["embed"], expected["embed"])
        _assert_merged(plane)
        assert not plane._pending_load_reqs
        assert not plane._active_recv_claim_keys
        assert plane._get_req_chunk == {"bad": 2, "good": 2}
        assert [call.args[2] for call in get.call_args_list] == [
            f"{stream}_0_{index}" for index in range(2) for stream in streams.values()
        ]
        assert [getattr(native, name).call_count for name in HOOKS] == [4, 4, 4]


def _produce(channel, cases):
    with channel, pytest.MonkeyPatch.context() as patch:
        _watch_hooks(patch)
        for atomic, scope, stream in cases:
            with _endpoint(0, scope, atomic) as tx:
                assert tx.worker_payload_codec is native and bool(tx._atomic_dir) == atomic
                assert channel.poll(90) and channel.recv() == "ready"
                for index in range(2):
                    channel.send(tx.put("0", "1", f"{stream}_0_{index}", _chunk(index, 2))[0])
                    assert channel.poll(90) and channel.recv() == "read"
        channel.send([getattr(native, name).call_count for name in HOOKS])


def test_spawned_worker_payload_poll(monkeypatch):
    _watch_hooks(monkeypatch)
    cases = [(atomic, uuid4().hex, uuid4().hex) for atomic in (False, True)]
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    sender = ctx.Process(target=_produce, args=(child, cases))
    sender.start()
    child.close()
    try:
        for atomic, scope, stream in cases:
            plane, outputs = _receiver()
            with _endpoint(1, scope, atomic) as rx:
                assert rx.worker_payload_codec is native and bool(rx._atomic_dir) == atomic
                plane._omni_connector = rx
                plane.register_receivers(
                    [OmniChunkRecvHandle(request_id="good", external_req_id=stream, client_index=7)]
                )
                parent.send("ready")
                for index in range(2):
                    assert parent.poll(90) and parent.recv() is True
                    plane._poll_pending_requests_once(["good"])
                    assert len(outputs) == 1
                    output = outputs.pop()
                    assert output.chunk_ready_req_ids == {"good"} and not output.permanent_recv_failures
                    assert output.chunk_finished_req_ids == ({"good"} if index else set())
                    assert rx.get("0", "1", f"{stream}_0_{index}") is None
                    parent.send("read")
                _assert_merged(plane)
        assert parent.poll(90) and parent.recv() == [4, 0, 0]
        assert [getattr(native, name).call_count for name in HOOKS] == [0, 4, 4]
        sender.join(90)
        assert sender.exitcode == 0
    finally:
        parent.close()
        if sender.is_alive():
            sender.kill()
            sender.join(10)
