# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import RLock, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client import ExternalEncoderRuntime, _connect
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import (
    MiniCPMODuplexEncoder,
    _EncoderServer,
    _step,
    _Work,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    _Channel,
    _connector,
    _publish,
    _receive,
    _send,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import EncoderRequestError
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMOConfig,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _thinker(endpoints, mode="duplex", colocated=False):
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=MiniCPMOConfig(duplex_encoder_instance=colocated),
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 1),
            session_mode=mode,
            enforce_eager=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        additional_config={"duplex_encoder_endpoints": endpoints},
    )
    return MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc)


def test_external_stage_skips_both_towers_and_checks_placement(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "_init_language_model", lambda *args: None)
    paths = ["/run/e0", "/run/e1"]
    model = _thinker(paths)
    assert model.uses_encoder_worker and not model.uses_encoder_stream
    assert model.vpm is model.apm is model.resampler is model.audio_projection_layer is None
    assert model.encoder_endpoints == tuple(paths)
    with pytest.raises(RuntimeError, match="restart"):
        model.validate_weight_reload()
    for bad in ("e", [], ["relative"], [paths[0]] * 2):
        with pytest.raises(ValueError, match="distinct absolute"):
            _thinker(bad)
    with pytest.raises(ValueError, match="CUDA duplex"):
        _thinker(paths, mode="turn")
    with pytest.raises(ValueError, match="either"):
        _thinker(paths, colocated=True)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA duplex"):
        _thinker(paths)


def test_scheduler_matches_ec_results_by_id_and_handles_a_failed_batch():
    runtime = Mock(sessions={"closed": object()})
    model = SimpleNamespace(
        runtime=runtime,
        config=SimpleNamespace(query_num=64, hidden_size=2),
        pending=[],
        parameters=lambda: iter([torch.ones(1)]),
    )
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 128
    vision = _Work("vision", [{"pixel_values": [[1, 2]]}])
    audio = _Work("audio", [("s", 0, {"audio_features": torch.zeros(1, 80, 100)})])
    too_big = _Work("vision", [{"pixel_values": [[1, 2, 3]]}])
    missing = _Work("reference", [0] * 640)
    runtime.dispatch.side_effect = [RuntimeError("bad input"), [[torch.ones(2, 2)]], torch.ones(1, 2)]

    def step():
        requests = [call.args[0] for call in engine.add_request.call_args_list]
        assert [req.num_tokens for req in requests] == [128, 25, 1]
        assert [req.mm_features[0].data["duplex_slot"].data.item() for req in requests] == [0, 1, 2]
        outputs = []
        for i in (1, 0, 2):
            work = model.pending[i]
            assert work.key == requests[i].mm_features[0].identifier
            MiniCPMODuplexEncoder._encode(model, work)
            metadata: dict[str, dict] = {work.key: {}} if work is not missing else {}
            outputs.append(SimpleNamespace(finished=True, request_id=work.key, ec_transfer_params=metadata))
        return {0: SimpleNamespace(outputs=outputs)}, True

    engine.step.side_effect = step
    _step(engine, model, [_Work("release", "closed"), vision, too_big, audio, missing])
    assert vision.result.result() == (True, vision.descriptor)
    assert vision.descriptor[0] == vision.key
    assert audio.result.result() == (False, "bad input")
    assert "exceeding" in too_big.result.result()[1]
    assert "did not publish" in missing.result.result()[1]
    assert not model.pending and not runtime.sessions
    engine.post_step.assert_called_once_with(True)


def test_clients_with_same_session_id_have_isolated_history_and_release_on_disconnect(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    mc = SimpleNamespace(model="mini", revision="v1", dtype=torch.float32)
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.model_executor.driver_worker.worker.get_model.return_value.runtime.batches_audio_encoder.return_value = True
    tmp_path.chmod(0o700)
    path = tmp_path / "e"
    producer = _connector(str(tmp_path), "ec_producer")
    with _EncoderServer(path, tmp_path, engine) as server, ThreadPoolExecutor(1) as executor, ExitStack() as stack:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        with pytest.raises(ValueError, match="revision"):
            _connect(str(path), SimpleNamespace(model="mini", revision=None, dtype=mc.dtype), stack)
        clients = [_connect(str(path), mc, stack)[0] for _ in range(2)]
        sessions = []
        for client in clients:
            future = executor.submit(client.call, "audio", [("s", 0, {})], "cpu")
            work = server.inbox.get(timeout=5)
            sessions.append(work.payload[0][0])
            work.result.set_result((True, _publish(producer, [torch.ones(2, 3)])))
            torch.testing.assert_close(future.result(timeout=5)[0], torch.ones(2, 3))
        assert sessions[0] != sessions[1]
        clients[0].exchange(("release", "s"), one_way=True)
        assert server.inbox.get(timeout=5).payload == sessions[0]
        clients[1].sock.close()
        assert server.inbox.get(timeout=5).payload == sessions[1]
        assert [p for p in tmp_path.iterdir() if p.is_dir()] == []
    tmp_path.chmod(0o755)
    with ExitStack() as stack, pytest.raises(ValueError, match="private"):
        _connect(str(path), mc, stack)


def _two_replicas():
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1), model_config=SimpleNamespace(dtype=torch.float32)
        ),
        thinker=SimpleNamespace(encoder_endpoints=("a", "b"), vision_packed_encode=False),
        processor=SimpleNamespace(),
    )
    return ExternalEncoderRuntime(stage, device="cpu")


@pytest.mark.parametrize("failure", ["release", "audio", "vision"])
def test_broken_connection_isolated_and_next_call_reconnects(tmp_path, monkeypatch, failure):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_client

    connected: list[tuple[str, socket.socket]] = []
    peers: list[socket.socket] = []

    def connect(path, mc, resources):
        local, peer = socket.socketpair()
        resources.enter_context(local)
        connected.append((path, local))
        peers.append(peer)
        peer.settimeout(5)
        if len(peers) == 3:
            _send(peer, (True, _publish(None, [None])))
        return _Channel(local, str(tmp_path)), True

    monkeypatch.setattr(encoder_client, "_connect", connect)
    runtime = _two_replicas()
    try:
        peers[0].close()
        if failure == "release":
            runtime.release_encoder_state(2)
        elif failure == "audio":
            with pytest.raises(EncoderRequestError):
                runtime._call("audio", [(2, 1, {})])
        else:
            _send(peers[1], (True, _publish(None, [None])))
            assert runtime._call("vision", []) == [None]
            assert _receive(peers[1])[0] == "vision"
        assert connected[0][1].fileno() == -1
        assert connected[1][1].fileno() >= 0
        assert len(connected) == 2
        _send(peers[1], (True, _publish(None, [None])))
        assert runtime._call("audio", [(1, 2, {})]) == [None]
        assert list(_receive(peers[1])[1][0][:2]) == [1, 2]
        runtime.release_encoder_state(2)
        assert len(connected) == 2
        assert runtime._call("audio", [(4, 0, {})]) == [None]
        assert list(_receive(peers[2])[1][0][:2]) == [4, 0]
        assert [path for path, _ in connected] == ["a", "b", "a"]
    finally:
        runtime.close()
        for peer in peers:
            peer.close()
    assert all(sock.fileno() == -1 for _, sock in connected)


def test_replica_affinity_reassembly_and_stateless_round_robin(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_client

    channels = [Mock(lock=RLock()), Mock(lock=RLock())]
    for channel in channels:
        channel.call.side_effect = lambda op, payload, device: [item[2] for item in payload] if op == "audio" else 1
    connect = Mock(side_effect=[(channel, True) for channel in channels])
    monkeypatch.setattr(encoder_client, "_connect", connect)
    runtime = _two_replicas()
    try:
        units = [(1, 0, 10), (2, 0, 20), (3, 0, 30)]
        assert runtime._call("audio", units) == [10, 20, 30]
        assert runtime._call("audio", [(3, 1, 31)]) == [31]
        runtime.release_encoder_state(3)
        channels[1].exchange.assert_called_once_with(("release", 3), one_way=True)
        assert channels[1].call.call_args_list[0].args[1] == units[::2]
        assert channels[0].call.call_count == 1
        for op in ("vision", "reference"):
            runtime._call(op, [])
        for channel, op in zip(channels, ("vision", "reference"), strict=True):
            assert channel.call.call_args.args[0] == op
    finally:
        runtime.close()


def test_only_tp_leader_contacts_encoder_and_all_ranks_receive_errors():
    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    runtime._tp = group = Mock(is_first_rank=True)
    runtime._route = Mock(side_effect=[[[torch.ones(2, 4)], None], EncoderRequestError("failed")])
    group.broadcast_tensor_dict.side_effect = lambda packet: dict(packet)
    expected = runtime._call("vision", [])
    replica = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    replica._tp = Mock(is_first_rank=False)
    replica._tp.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
    torch.testing.assert_close(replica._call("vision", []), expected)
    with pytest.raises(EncoderRequestError, match="failed"):
        runtime._call("audio", [])
    replica._tp.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
    with pytest.raises(EncoderRequestError, match="failed"):
        replica._call("audio", [])
    assert runtime._route.call_count == 2
