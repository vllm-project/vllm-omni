# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import socket
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from threading import Event, RLock, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from huggingface_hub import ResolvedRevision
from vllm import SamplingParams

from vllm_omni.benchmarks.duplex_session_metrics import session_stats_turn_metrics
from vllm_omni.core.sched.duplex_stage_work import DuplexStageWorkRecorder
from vllm_omni.core.sched.output import OmniNewRequestData, OmniSchedulerOutput
from vllm_omni.distributed.ec_transfer.client import connect_encoder as _connect
from vllm_omni.distributed.ec_transfer.client import launch_local_encoder as _local_encoder
from vllm_omni.distributed.ec_transfer.connector import EncoderIPCConnector
from vllm_omni.distributed.ec_transfer.engine import EncoderWork as _Work
from vllm_omni.distributed.ec_transfer.engine import run_encoder_step as _step
from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.distributed.ec_transfer.server import EncoderConnection as _Connection
from vllm_omni.distributed.ec_transfer.server import EncoderServer as _EncoderServer
from vllm_omni.distributed.ec_transfer.transport import (
    EncoderChannel as _Channel,
)
from vllm_omni.distributed.ec_transfer.transport import (
    consume_embeddings as _consume,
)
from vllm_omni.distributed.ec_transfer.transport import (
    create_ec_connector as _connector,
)
from vllm_omni.distributed.ec_transfer.transport import (
    pack_embeddings as _pack_embeddings,
)
from vllm_omni.distributed.ec_transfer.transport import (
    receive_message as _receive,
)
from vllm_omni.distributed.ec_transfer.transport import (
    send_message as _send,
)
from vllm_omni.distributed.ec_transfer.transport import (
    stage_tensors,
)
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.duplex.session.perf_ledger import SessionPerfLedger
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client import (
    ExternalEncoderRuntime,
    _encoder_options,
    _Endpoint,
    _PendingFrame,
    validate_encoder_config,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import (
    MiniCPMODuplexEncoder,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_inputs import vision_inputs
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    _MiniCPMO45AudioEncodeRequest,
    _MiniCPMO45Stage0SessionState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMOConfig,
)
from vllm_omni.platforms import current_omni_platform
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _thinker(endpoints, mode="duplex", config=None, tp=2):
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=MiniCPMOConfig(),
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 1),
            session_mode=mode,
            enforce_eager=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        additional_config={"duplex_encoder_endpoints": endpoints, "duplex_encoder_config": config},
    )
    return MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc)


def test_external_stage_skips_both_towers_and_checks_placement(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "_init_language_model", lambda *args: None)
    paths = ["/run/e0", "/run/e1"]
    model = _thinker(paths)
    assert model.uses_encoder_engine
    assert model.vpm is model.apm is model.resampler is model.audio_projection_layer is None
    assert model.encoder_endpoints == tuple(paths)
    for bad in ("e", [], ["relative"], [paths[0]] * 2):
        with pytest.raises(ValueError, match="distinct absolute"):
            _thinker(bad)
    with pytest.raises(ValueError, match="CUDA duplex"):
        _thinker(paths, mode="turn")
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA duplex"):
        _thinker(paths)


def test_managed_encoder_placement(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "_init_language_model", lambda *args: None)
    for config in ({}, {"max_num_seqs": 4}):
        model = _thinker(None, config=config, tp=1)
        assert model.uses_encoder_engine
        assert model.encoder_config == config and not model.encoder_endpoints
        assert model.vpm is model.apm is None
    with pytest.raises(ValueError, match="single-rank"):
        _thinker(None, config={})
    with pytest.raises(ValueError, match="without duplex_encoder_endpoints"):
        _thinker(["/run/e"], config={}, tp=1)
    with pytest.raises(ValueError, match="CUDA duplex"):
        _thinker(None, config={}, tp=1, mode="turn")


@pytest.mark.parametrize(
    "config",
    [
        [],
        {"model": "other"},
        {"device": 0},
        {"max_num_seqs": True},
        {"max_num_seqs": 0},
        {"max_num_batched_tokens": 1.5},
        {"gpu_memory_utilization": 1.1},
        {"gpu_memory_utilization": 0},
        {"ec_transfer_config": "bad"},
    ],
)
def test_invalid_managed_encoder_options(config):
    with pytest.raises(ValueError, match="duplex_encoder_config"):
        validate_encoder_config(config)


@pytest.mark.parametrize(
    "status", ["ready", "mismatch", "startup_error", "stalled_exit", "blank_visible", "out_of_range"]
)
def test_managed_encoder_command_and_cleanup(monkeypatch, status):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    mc = SimpleNamespace(
        model="mini", revision=ResolvedRevision("a" * 40), dtype=torch.bfloat16, trust_remote_code=True
    )
    config = dict(
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.15,
        ec_transfer_config={"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"},
    )
    mc.hf_config = MiniCPMOConfig()
    mc.hf_config.vision_config._attn_implementation = "sdpa"
    mc.hf_config.audio_config._attn_implementation = "eager"
    mc.hf_config.vision_batch_size = 12
    mc.hf_config.vision_packed_encode = False
    mc.hf_config.duplex_audio_encoder_batching = False
    mc.hf_config.vision_fused_layers = True
    mc._attn_implementation = "eager" if status == "blank_visible" else None
    vc = Mock(model_config=mc, additional_config={"vision_resampler_max_frames": 8})
    config = _encoder_options(vc, config)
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
        assert command[1:3] == ["-m", encoder_engine.__name__]
        monkeypatch.setattr("sys.argv", command[2:])
        args = encoder_engine._parse_args()
        assert args.model == "mini" and args.revision == "a" * 40 and args.dtype == "bfloat16"
        assert args.trust_remote_code and (args.control_fd,) == pass_fds
        assert {k: getattr(args, k) for k in config} == config
        engine_args = Mock()
        monkeypatch.setattr(encoder_engine, "OmniEngineArgs", engine_args)
        monkeypatch.setattr(encoder_engine, "EngineCore", Mock())
        monkeypatch.setattr(encoder_engine.ModelRegistry, "register_model", Mock())
        encoder_engine._create_engine(args, Mock())
        effective = engine_args.call_args.kwargs
        assert effective["additional_config"] == {"vision_resampler_max_frames": 8}
        hf = effective["hf_overrides"]
        assert hf["vision_packed_encode"] is False and hf["duplex_audio_encoder_batching"] is False
        assert hf["vision_fused_layers"] is True
        assert hf["vision_batch_size"] == 12
        assert hf["audio_config"]["_attn_implementation"] == "eager"
        assert hf["vision_config"]["_attn_implementation"] == (mc._attn_implementation or "sdpa")
        assert "architectures" not in hf
        with socket.fromfd(args.control_fd, socket.AF_UNIX, socket.SOCK_STREAM) as child:
            if status != "startup_error":
                _send(child, ("/run/e", "other" if status == "mismatch" else "owner"))
        result = MagicMock()
        result.__enter__.return_value = process
        return result

    monkeypatch.setattr(subprocess, "Popen", launch)
    if status in ("mismatch", "startup_error", "out_of_range"):
        with (
            pytest.raises(RuntimeError, match="share a GPU|before startup|out of range"),
            _local_encoder(mc, config, encoder_engine.__name__),
        ):
            pytest.fail("unexpected startup")
    else:
        with _local_encoder(mc, config, encoder_engine.__name__) as path:
            assert path == "/run/e"
            process.wait.assert_not_called()
    if status == "out_of_range":
        process.wait.assert_not_called()
    else:
        process.wait.assert_called_once()
    assert process.kill.called == (status == "stalled_exit")


def test_owner_eof_stops_encoder_before_another_batch(tmp_path):
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_seqs = 4
    mc = SimpleNamespace(model="mini", revision=None, dtype=torch.float32)
    engine.vllm_config.model_config = mc
    with _EncoderServer(tmp_path / "e", tmp_path, engine, capabilities=True) as server:
        owner, child = socket.socketpair()
        with child:
            owner.close()
            server._watch_owner(child)
            server.run()
        engine.step.assert_not_called()


def _slot_model(works):
    model = MiniCPMODuplexEncoder.__new__(MiniCPMODuplexEncoder)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(query_num=64, hidden_size=2)
    model.parameters = lambda: iter([torch.ones(1)])
    model.runtime = Mock(
        sessions={},
        thinker=SimpleNamespace(vision_packed_encode=True),
        batches_audio_encoder=Mock(return_value=True),
    )
    model.pending = works
    model.pending_by_key = {work.key: work for work in works}
    return model


def test_scheduler_matches_ec_results_by_id_and_handles_a_failed_batch():
    model = _slot_model([])
    runtime = model.runtime
    runtime.sessions.update({"closed": object(), "rejected": object(), "healthy": object()})
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 128
    vision = _Work("vision", [{"pixel_values": [[1, 2]]}])
    audio = _Work("audio", [("s", 0, {"audio_features": torch.zeros(1, 80, 100)})])
    too_big = _Work("vision", [{"pixel_values": [[1, 2, 3]]}])
    too_big_audio = _Work("audio", [("rejected", 1, {"audio_features": torch.zeros(1, 80, 600)})])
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
            model._encode(work)
            metadata: dict[str, dict] = {work.key: {}} if work is not missing else {}
            outputs.append(SimpleNamespace(finished=True, request_id=work.key, ec_transfer_params=metadata))
        return {0: SimpleNamespace(outputs=outputs)}, True

    engine.step.side_effect = step
    _step(engine, model, [_Work("release", "closed"), vision, too_big, too_big_audio, audio, missing])
    assert vision.result.result() == (True, vision.descriptor)
    assert vision.descriptor[0] == vision.key
    assert audio.result.result() == (False, "bad input")
    assert "exceeding" in too_big.result.result()[1]
    assert "exceeding" in too_big_audio.result.result()[1]
    assert "did not publish" in missing.result.result()[1]
    assert not model.pending and set(runtime.sessions) == {"healthy"}
    engine.post_step.assert_called_once_with(True)


@pytest.mark.parametrize(
    ("revision", "other_revision"),
    [
        (None, "v1"),
        ("v1", None),
        # The same Hub branch can resolve to different checkpoints.
        (ResolvedRevision("a" * 40), ResolvedRevision("b" * 40)),
    ],
)
def test_encoder_handshake_and_session_isolation(tmp_path, monkeypatch, revision, other_revision):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    mc = SimpleNamespace(model="mini", revision=revision, dtype=torch.float32)
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.model_executor.driver_worker.worker.get_model.return_value = SimpleNamespace(
        encoder_capabilities=lambda: True, scope_payload=MiniCPMODuplexEncoder.scope_payload
    )
    tmp_path.chmod(0o700)
    path = tmp_path / "e"
    producer = _connector(str(tmp_path), "ec_producer")
    with _EncoderServer(path, tmp_path, engine) as server, ThreadPoolExecutor(1) as executor, ExitStack() as stack:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        with pytest.raises(ValueError, match="revision"):
            _connect(str(path), SimpleNamespace(model=mc.model, revision=other_revision, dtype=mc.dtype), stack)
        clients = [_connect(str(path), mc, stack)[0] for _ in range(2)]
        sessions = []
        for client in clients:
            future = executor.submit(client.call, "audio", [("s", 0, {})])
            work = server.inbox.get(timeout=5)
            sessions.append(work.payload[0][0])
            packed, layout, rows = _pack_embeddings([torch.ones(2, 3)])
            producer.save_caches({work.key: packed}, work.key)
            work.result.set_result((True, (work.key, layout, rows)))
            torch.testing.assert_close(future.result(timeout=5)[0], torch.ones(2, 3))
        assert sessions[0] != sessions[1]
        clients[0].exchange(("release", "s"), one_way=True)
        assert server.inbox.get(timeout=5).payload == sessions[0]
        future = executor.submit(clients[1].call, "audio", [("s", 1, {})])
        server.inbox.get(timeout=5).reply(True, _pack_embeddings([None]))
        assert future.result(timeout=5) == [None]
        clients[1].sock.close()
        assert server.inbox.get(timeout=5).payload == sessions[1]
        assert [p for p in tmp_path.iterdir() if p.is_dir()] == []
    tmp_path.chmod(0o755)
    with ExitStack() as stack, pytest.raises(ValueError, match="private"):
        _connect(str(path), mc, stack)


def _two_replicas(**options):
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config=options,
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(dtype=torch.float32),
        ),
        thinker=SimpleNamespace(encoder_endpoints=("a", "b")),
        processor=SimpleNamespace(),
    )
    return ExternalEncoderRuntime(stage, device="cpu")


@pytest.mark.parametrize("failure", ["release", "audio", "vision"])
def test_broken_connection_isolated_and_next_call_reconnects(tmp_path, monkeypatch, failure):
    from vllm_omni.distributed.ec_transfer import client as encoder_client

    connected: list[tuple[str, socket.socket]] = []
    peers: list[socket.socket] = []

    def connect(path, mc, resources, timeout_s):
        local, peer = socket.socketpair()
        resources.enter_context(local)
        connected.append((path, local))
        peers.append(peer)
        peer.settimeout(5)
        if len(peers) == 3:
            _send(peer, (True, _pack_embeddings([None])))
        return _Channel(local, str(tmp_path)), True

    monkeypatch.setattr(encoder_client, "connect_encoder", connect)
    runtime = _two_replicas()
    try:
        runtime._main_channels[0]._sessions.add(2)
        runtime._main_channels[1]._sessions.add(1)
        peers[0].close()
        if failure == "release":
            runtime.release_encoder_state(2)
        elif failure == "audio":
            with pytest.raises(EncoderRequestError):
                runtime._call("audio", [(2, 1, {})])
        else:
            _send(peers[1], (True, _pack_embeddings([None])))
            assert runtime._call("vision", []) == [None]
            assert _receive(peers[1])[0] == "vision"
        assert connected[0][1].fileno() == -1
        assert connected[1][1].fileno() >= 0
        assert len(connected) == 2
        _send(peers[1], (True, _pack_embeddings([None])))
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
    from vllm_omni.distributed.ec_transfer import client as encoder_client

    channels = [Mock(lock=RLock(), slot=None), Mock(lock=RLock(), slot=None)]
    for channel in channels:
        channel.call.side_effect = lambda op, payload: (
            [item[2]["audio_features"] for item in payload] if op == "audio" else 1
        )
    connect = Mock(side_effect=[(channel, True) for channel in channels])
    monkeypatch.setattr(encoder_client, "connect_encoder", connect)
    runtime = _two_replicas()
    try:
        requests = [
            _MiniCPMO45AudioEncodeRequest(
                {"audio_features": sid * 10, "audio_feature_lens": [1]}, _MiniCPMO45Stage0SessionState(session_id=sid)
            )
            for sid in (1, 2, 3)
        ]
        assert runtime._stage_audio_embeddings_batch(requests) == [10, 20, 30]
        assert runtime._stage_audio_embeddings_batch(requests[-1:]) == [30]
        runtime.release_encoder_state(3)
        channels[1].exchange.assert_called_once_with(("release", 3), one_way=True)
        assert [unit[0] for unit in channels[1].call.call_args_list[0].args[1]] == [1, 3]
        assert channels[0].call.call_count == 1
        for op in ("vision", "reference"):
            runtime._call(op, [])
        for channel, op in zip(channels, ("vision", "reference"), strict=True):
            assert channel.call.call_args.args[0] == op
    finally:
        runtime.close()


def test_only_tp_leader_contacts_encoder_and_all_ranks_receive_errors(monkeypatch):
    from vllm_omni.distributed.ec_transfer import client as encoder_client

    init_group = Mock(is_first_rank=True)
    init_group.broadcast_object.side_effect = lambda obj: obj
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: init_group)
    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=RuntimeError("unexpected init failure")))
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=2), model_config=SimpleNamespace(dtype=torch.float32)
        ),
        thinker=SimpleNamespace(encoder_endpoints=("/run/e0",)),
        processor=SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="unexpected init failure"):
        ExternalEncoderRuntime(stage, device="cpu")
    init_group.broadcast_object.assert_called_once_with(("unexpected init failure", True))

    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    runtime._tp = group = Mock(is_first_rank=True)
    runtime._route = Mock(
        side_effect=[[[torch.ones(2, 4)], None], EncoderBatchRejectedError("failed"), KeyError("missing-key")]
    )
    group.broadcast_tensor_dict.side_effect = lambda packet: dict(packet)
    expected = runtime._call("vision", [])
    replica = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    replica._tp = Mock(is_first_rank=False)
    replica._tp.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
    torch.testing.assert_close(replica._call("vision", []), expected)
    for match, error in (("failed", EncoderBatchRejectedError), ("missing-key", EncoderRequestError)):
        with pytest.raises(error, match=match):
            runtime._call("audio", [])
        replica._tp.broadcast_tensor_dict.return_value = group.broadcast_tensor_dict.call_args.args[0]
        with pytest.raises(error, match=match):
            replica._call("audio", [])
    assert runtime._route.call_count == 3


def test_ipc_connector_routes_by_id_and_falls_back_on_overflow(tmp_path):
    fallback = Mock()
    connector = EncoderIPCConnector.__new__(EncoderIPCConnector)
    connector._fallback = fallback
    audio, vision, external = [_Work(op, []) for op in ("audio", "vision", "reference")]
    connector.pending_by_key = {work.key: work for work in (audio, vision, external)}
    for work in [audio, vision]:
        work.slot = Mock(buffer=torch.full((32,), 7, dtype=torch.uint8))
    tensors = [torch.arange(6).reshape(2, 3).float(), None, torch.ones(1, 3)]
    packed, layout, rows = _pack_embeddings(tensors)
    vision.descriptor = (vision.key, layout, rows)
    external.descriptor = (external.key, layout, rows)
    cache = {vision.key: packed, audio.key: torch.ones(2, 2), external.key: torch.ones(1)}
    connector.save_caches(cache, vision.key)
    fallback.save_caches.assert_called_once_with(cache, vision.key)
    assert (vision.slot.buffer == 7).all()
    vision.slot.buffer = torch.empty(packed.nbytes, dtype=torch.uint8)
    connector.save_caches(cache, vision.key)
    assert (audio.slot.buffer == 7).all()
    result = _consume(None, tmp_path, vision.descriptor, vision.slot.buffer)
    vision.slot.buffer.zero_()
    torch.testing.assert_close(result, tensors)
    connector.save_caches(cache, external.key)
    fallback.save_caches.assert_called_with(cache, external.key)
    connector.save_caches(cache, audio.key)
    assert fallback.save_caches.call_count == 2


def _finished_step(model):
    outputs = [SimpleNamespace(finished=True, request_id=w.key, ec_transfer_params={w.key: {}}) for w in model.pending]
    return {0: SimpleNamespace(outputs=outputs)}, True


@pytest.mark.parametrize("overflow", [False, True])
def test_native_ec_save_error_only_fails_its_audio_session(tmp_path, monkeypatch, overflow):
    import safetensors.torch
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.v1.worker.gpu import ec_connector

    from vllm_omni.distributed.ec_transfer import server as ec_server

    model = _slot_model([])
    model.runtime.sessions = {"good": object()}
    model.runtime.dispatch.side_effect = lambda op, units: [torch.ones(2, 2) for _ in units]
    config = SimpleNamespace(
        model_config=None,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_producer",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
    )
    connector = EncoderIPCConnector(config, ECConnectorRole.WORKER)
    connector.pending_by_key = model.pending_by_key
    monkeypatch.setattr(ec_connector, "get_ec_transfer", lambda: connector)
    cache: dict[str, torch.Tensor] = {}
    publisher = ec_connector.ActiveECConnector(config, cache)
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 128
    inputs = {"audio_features": torch.zeros(1, 80, 100)}
    good = _Work("audio", [("good", 1, inputs)])
    save = safetensors.torch.save_file

    def fail_one(tensors, filename):
        if "bad-entry" in filename:
            (tmp_path / "bad-entry" / "partial").touch()
            raise (safetensors.SafetensorError if overflow else OSError)("tmpfs full")
        save(tensors, filename)

    def step():
        with publisher.maybe_get_output(SimpleNamespace(ec_connector_metadata=Mock(), finished_req_ids=set())):
            for work in model.pending:
                cache[work.key] = model._encode(work)
        return _finished_step(model)

    def enqueue(work):
        if work.operation == "release":
            return
        work.key = "bad-entry"
        model.runtime.sessions[work.payload[0][0]] = object()
        if overflow:
            work.slot = Mock(buffer=torch.empty(1, dtype=torch.uint8))
        _step(engine, model, [work, good])

    monkeypatch.setattr(safetensors.torch, "save_file", fail_one)
    engine.step.side_effect = step
    server = Mock(directory=tmp_path, scope_payload=MiniCPMODuplexEncoder.scope_payload)
    server.inbox.put.side_effect = enqueue
    monkeypatch.setattr(ec_server, "receive_message", Mock(side_effect=[("audio", [("bad", 1, inputs)]), EOFError]))
    send = Mock()
    monkeypatch.setattr(ec_server, "send_message", send)
    _Connection(Mock(), None, server)
    ok, error = send.call_args.args[1]
    assert not ok and "tmpfs full" in error
    assert not (tmp_path / "bad-entry").exists()
    assert set(model.runtime.sessions) == {"good"}
    assert good.result.result() == (True, good.descriptor)
    assert (tmp_path / good.key / "encoder_cache.safetensors").is_file()
    following = _Work("audio", [("good", 2, inputs)])
    _step(engine, model, [following])
    assert following.result.result() == (True, following.descriptor)
    assert model.runtime.dispatch.call_count == 3


def test_ipc_step_waits_for_input_and_records_output_before_reply():
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 64
    slot = Mock(buffer=torch.empty(2048, dtype=torch.uint8))
    pixels = torch.arange(12, dtype=torch.float32)
    frames = [dict(pixel_values=[[pixels]], tgt_sizes=[torch.tensor([[1, 1]])])]
    inputs = vision_inputs(frames)
    work = _Work(inputs.operation, (*stage_tensors(inputs.tensors, slot.buffer), *inputs.metadata), slot=slot)
    model = _slot_model([])
    observed = []
    work.result.add_done_callback(lambda _: observed.append(slot.sent.record.called))

    def step():
        slot.received.wait.assert_called_once_with()
        slot.sent.record.assert_not_called()
        assert work.operation == "vision"
        torch.testing.assert_close(work.payload, frames)
        work.descriptor = (work.key, "layout", [64])
        item = SimpleNamespace(finished=True, request_id=work.key, ec_transfer_params={work.key: {}})
        return {0: SimpleNamespace(outputs=[item])}, True

    engine.step.side_effect = step
    _step(engine, model, [work])
    assert observed == [True]
    assert work.result.result() == (True, work.descriptor)
    rejected = _Work("reference", [0] * 640 * 65, slot=slot)
    _step(engine, model, [rejected])
    assert not rejected.result.result()[0]
    invalid = _Work("vision_ipc", (), slot=slot)
    _step(engine, model, [invalid])
    assert not invalid.result.result()[0]
    assert slot.sent.record.call_count == slot.received.wait.call_count == 3


def _managed_runtime(monkeypatch, *, config=None, device="cpu", connect=None, open_slot=None, events=None):
    from contextlib import contextmanager

    from vllm_omni.distributed.ec_transfer import client as encoder_client

    @contextmanager
    def local(mc, cfg, module):
        yield "/local"
        if events is not None:
            events.append("stop")

    monkeypatch.setattr(encoder_client, "launch_local_encoder", local)
    monkeypatch.setattr(encoder_client, "connect_encoder", connect or (lambda *args: (Mock(slot=None), True)))
    if open_slot is not None:
        monkeypatch.setattr(encoder_client.IpcSlot, "open", open_slot)
    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget", lambda: 4)
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1), model_config=SimpleNamespace(dtype=torch.float32)
        ),
        thinker=SimpleNamespace(encoder_endpoints=(), encoder_config=config or {}, uses_encoder_engine=True),
        processor=SimpleNamespace(),
    )
    return ExternalEncoderRuntime(stage, device=device)


@pytest.mark.parametrize("explicit_ec", [False, True])
def test_managed_slots_outlive_encoder_and_respect_explicit_ec(monkeypatch, explicit_ec):
    events: list[str] = []

    def open_slot(resources, device, exchange):
        resources.callback(events.append, "free")
        return object()

    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    cfg = {"ec_transfer_config": {"ec_connector": "ECExampleConnector"}} if explicit_ec else {}
    runtime = _managed_runtime(monkeypatch, config=cfg, open_slot=open_slot, events=events)
    main, early = runtime._main_channels[0].channel, runtime._early_channels[0].channel
    assert runtime._vision_executor is not None
    if explicit_ec:
        assert main.slot is early.slot is None
    else:
        assert main.slot is not None and early.slot is not None and main.slot is not early.slot
    runtime.close()
    assert events == (["stop"] if explicit_ec else ["stop", "free", "free"])


@pytest.mark.parametrize("failure", ["event", "stream", "eof"])
def test_late_ipc_failure_reconnects_before_first_request(monkeypatch, failure):
    from contextlib import contextmanager

    from vllm_omni.distributed.ec_transfer import client as encoder_client
    from vllm_omni.distributed.ec_transfer import transport as encoder_transport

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
    monkeypatch.setattr(encoder_transport, "cuda_ipc_buffer", buffer)
    monkeypatch.setattr(encoder_client, "connect_encoder", connect)
    with ExitStack() as exported:
        endpoint = encoder_client.EncoderEndpoint("/local", None)
        endpoint.enable_ipc(exported, torch.device("cpu"))
        first.exchange.assert_called_once_with(("open_ipc", (b"export", b"owner-event")))
        assert events == [first]
        assert endpoint.channel is second and second.slot is None
        endpoint.call("audio", [])
        first.call.assert_not_called()
        second.call.assert_called_once_with("audio", [])
        endpoint.close()
        assert events == [first, second]
    assert events == [first, second, "free"]


def test_managed_endpoint_reconnect_restores_ipc_once_then_warns_on_host_ec(monkeypatch):
    from vllm_omni.distributed.ec_transfer import client as encoder_client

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

    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=[(c, True) for c in channels]))
    monkeypatch.setattr(encoder_client.IpcSlot, "open", open_slot)
    warn = Mock()
    monkeypatch.setattr(encoder_client.logger, "warning", warn)
    with ExitStack() as exported:
        endpoint = _Endpoint("/local", None)
        endpoint.enable_ipc(exported, torch.device("cpu"))
        assert endpoint.channel is channels[0] and channels[0].slot is slots[0]

        # First disconnect re-opens CUDA IPC with a fresh slot.
        with pytest.raises(OSError, match="timeout 1"):
            endpoint.call("vision", [])
        assert endpoint.call("vision", []) == "ipc-recovered"
        assert endpoint.channel is channels[1] and channels[1].slot is slots[1]
        assert len(open_calls) == 2

        # Second disconnect exhausts the bounded reopen budget, logs a warning,
        # and falls back to host EC without allocating another IPC buffer.
        with pytest.raises(OSError, match="timeout 2"):
            endpoint.call("vision", [])
        assert endpoint.call("vision", []) == "host-ec-fallback"
        assert endpoint.channel is channels[2] and channels[2].slot is None
        assert len(open_calls) == 2
        warn.assert_called_once()
        endpoint.close()


@pytest.fixture
def pipeline(monkeypatch):
    from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime

    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    vars(runtime).update(vars(stage0_vision_runtime()))
    runtime._audio_stream = MagicMock()
    runtime._batch_audio = True
    runtime._audio_budget = 16384
    runtime._queued_audio = []
    runtime._pending_audio = {}
    runtime._audio_releases = {}
    runtime._release_lock = RLock()
    runtime._main_channels = [Mock()]
    runtime._early_vision_frames = {}
    runtime._early_vision_frames_lock = RLock()
    runtime.stage_model.sample_rate = 4
    runtime.stage_model._minicpmo45_duplex_request_session_map = lambda: {"request": "session"}
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    state = _MiniCPMO45Stage0SessionState(
        session_id="session",
        streaming_processor=runtime.processor,
        audio_encoder_chunk_idx=1,
        prepared_append_identity=(1, 5),
        attempted_append_identity=(1, 5),
        audio_buffer=np.array([7], dtype=np.float32),
    )
    runtime.sessions = {"session": state}
    waveform: np.ndarray = np.arange(4, dtype=np.float32)
    payload = {"audio": base64.b64encode(waveform.tobytes()).decode()}
    buffer = {"duplex": dict(session_id="session", epoch=1, seq=6, data_plane=True, payload=payload)}
    with ThreadPoolExecutor(max_workers=1) as runtime._audio_executor:
        yield runtime, state, buffer, waveform


def test_prefetched_encoder_dispatch_reaches_busy_rtf(pipeline, tmp_path, monkeypatch):
    """Exercise the producer, Unix socket, host EC, consumed audio and session stats together."""
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    runtime, state, buffer, waveform = pipeline
    runtime._tp = None
    ledger = SessionPerfLedger(stages=[(0, "thinker"), (1, "talker")], opened_at_ns=0)
    chunk = dict(epoch=1, seq=6, turn_id=0, turn_seq=0, submitted_ns=0)
    ledger.drop_chunk(ledger.open_chunk(**chunk))
    retry = ledger.open_chunk(**chunk)
    buffer["duplex"]["perf_chunk"] = list(retry)
    ms = 1_000_000
    monkeypatch.setattr(encoder_engine, "monotonic_ns", Mock(side_effect=[10 * ms, 40 * ms]))
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    model = _slot_model([])
    model.runtime.dispatch.return_value = [torch.ones(1, 2)]
    mc = SimpleNamespace(model="mini", revision=None, dtype=torch.float32)
    engine = Mock()
    engine.vllm_config.model_config = mc
    engine.model_executor.driver_worker.worker.get_model.return_value = model
    producer = _connector(str(tmp_path), "ec_producer")
    tmp_path.chmod(0o700)
    path = tmp_path / "e"
    with _EncoderServer(path, tmp_path, engine) as server, ExitStack() as stack:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        runtime._main_channels = [_connect(str(path), mc, stack)[0]]
        assert not runtime.input_ready("request", buffer)
        runtime.flush_encoder_inputs()
        work = server.inbox.get(timeout=5)
        packed = model._encode(work)
        producer.save_caches({work.key: packed}, work.key)
        work.reply(True, work.descriptor)
        runtime._pending_audio["session"].result.result(timeout=5)

    recorder = DuplexStageWorkRecorder(clock=Mock(side_effect=[50 * ms, 70 * ms]))
    request = OmniRequest("request", [1], SamplingParams(max_tokens=1), None, model_intermediate_buffer=buffer)
    step = OmniSchedulerOutput.make_empty()
    step.num_scheduled_tokens["request"] = 1
    step.scheduled_new_reqs.append(OmniNewRequestData.from_request(request, ([],), [1]))
    output = OmniEngineCoreOutput(request_id="request", new_token_ids=[])
    recorder.step_begin(step, {"request": request})
    runtime.stage_prefill_batch([(state, waveform, {"epoch": 1, "seq": 6})])
    assert runtime.take_staged_prefill(state, 1, 6)["success"]
    recorder.step_end(step, {0: OmniEngineCoreOutputs(outputs=[output])})
    assert output.stage_work == [[1, -1, 10 * ms, 30 * ms], [1, -1, 50 * ms, 20 * ms]]

    ledger.record_stage_work([(0, *row) for row in output.stage_work])
    ledger.record_stage_work([(1, *retry, 60 * ms, 30 * ms)])
    ledger.mark_handled([retry])
    ledger.bind_response(epoch=1, turn_id=0, response_id="r")
    ledger.record_audio(response_id="r", duration_ms=100)
    ledger.end_response("r")
    ledger.close_turns(epoch=1, up_to_turn_id=0)
    metrics = session_stats_turn_metrics(ledger.snapshot()["turns"][0], stage_ids=[0, 1])
    assert (metrics["generation_ms"], metrics["stall_ms"]) == (70, 20)
    assert (metrics["busy_rtf"], metrics["stall_ratio"]) == (0.7, 0.2)


def test_pending_audio_runs_once_and_preserves_carry(pipeline):
    runtime, state, buffer, waveform = pipeline
    started, resume = Event(), Event()

    def encode(operation, units):
        assert operation == "audio"
        (unit,) = units
        assert unit[:2] == ("session", 1)
        np.testing.assert_array_equal(unit[2]["audio_features"], [7, 0, 1, 2])
        started.set()
        assert resume.wait(timeout=5)
        return [torch.tensor([[0.75, 0.75]])]

    runtime._call = Mock(side_effect=encode)
    try:
        assert not runtime.input_ready("request", buffer)
        runtime.flush_encoder_inputs()
        assert started.wait(timeout=5)
        assert not runtime.input_ready("request", buffer)
        assert state.audio_encoder_chunk_idx == 1
        assert runtime.input_ready("other", {})
    finally:
        resume.set()
    runtime._pending_audio["session"].result.result(timeout=5)
    runtime._audio_stream.record_event.return_value.query.return_value = False
    assert runtime.input_ready("request", buffer)
    runtime.stage_prefill_batch([(state, waveform, {"epoch": 1, "seq": 6})])
    result = runtime.take_staged_prefill(state, 1, 6)
    assert result["success"]
    assert (result["inputs_embeds"] == 0.75).all(dim=-1).any()
    assert state.audio_encoder_chunk_idx == 2
    np.testing.assert_array_equal(state.audio_buffer, [3])
    runtime._call.assert_called_once()
    runtime._audio_stream.record_event.return_value.wait.assert_called_once()
    assert runtime.input_ready("request", buffer)
    assert not runtime._pending_audio


@pytest.mark.parametrize("case", ["mismatch", "cancelled_mismatch", "failed", "release"])
def test_pending_audio_is_never_replayed(pipeline, case):
    runtime, state, buffer, waveform = pipeline
    runtime._call = Mock(return_value=[torch.ones(1, 2)])
    if case == "failed":
        runtime._call.side_effect = EncoderRequestError("lost reply")
    assert not runtime.input_ready("request", buffer)
    pending = runtime._pending_audio["session"]
    if case == "cancelled_mismatch":
        # Pending work has not started yet; mismatch cancels cleanly and uses foreground.
        result = runtime._stage_prefill_embeddings_only(state, waveform, epoch=1, seq=7)
        assert result["success"] and pending.result.cancelled()
        runtime._call.assert_called_once()
        assert not runtime._pending_audio
        return
    runtime.flush_encoder_inputs()
    if case == "release":
        runtime.release_encoder_state("session")
        runtime._audio_executor.submit(lambda: None).result(timeout=5)
        runtime._main_channels[0].release.assert_called_once_with("session")
        assert pending.result.done() and not runtime._pending_audio
        return
    if case == "mismatch":
        pending.result.result(timeout=5)
    result = runtime._stage_prefill_embeddings_only(state, waveform, epoch=1, seq=7 if case == "mismatch" else 6)
    assert (
        "no longer matches" in result["request_error"]
        if case == "mismatch"
        else result["request_error"] == "lost reply"
    )
    runtime._call.assert_called_once()
    assert not runtime._pending_audio


@pytest.mark.parametrize("failed_vision", [None, [], [[]]])
def test_failed_vision_after_pipelined_audio_ends_request(pipeline, failed_vision):
    runtime, state, buffer, waveform = pipeline
    buffer["duplex"]["payload"]["video_frames"] = ["frame"]
    future: Future[list[_PendingFrame]] = Future()
    frame = _PendingFrame({}, Event())
    future.set_result([frame])
    runtime._early_vision_frames[("session", 1, 6)] = (("frame",), future, Event())
    runtime._call = Mock(return_value=[torch.ones(1, 2)])
    assert not runtime.input_ready("request", buffer)
    runtime.flush_encoder_inputs()
    runtime._pending_audio["session"].result.result(timeout=5)
    frame.result.set_result(None)
    runtime._encode_frames = Mock(return_value=failed_vision)
    result = runtime._stage_prefill_embeddings_only(state, waveform, epoch=1, seq=6, prepared_frames=[frame])
    assert result["request_error"] == "streaming vision embedding failed"
    assert not result["is_buffering"]
    runtime._encode_frames.assert_called_once_with([frame.frame])
    again = runtime._stage_prefill_embeddings_only(state, waveform, epoch=1, seq=7)
    assert again["request_error"] == result["request_error"]
    runtime._call.assert_called_once()


@pytest.mark.parametrize("cancelled", ["session", "unrelated"])
def test_finish_does_not_block_on_audio_rpc(pipeline, cancelled):
    runtime, _, buffer, _ = pipeline
    runtime._tp = None
    endpoint = _Endpoint.__new__(_Endpoint)
    endpoint.lock, endpoint.channel, endpoint.closed = RLock(), Mock(), False
    endpoint._sessions = {"session"}
    runtime._main_channels = [endpoint]
    started, resume = Event(), Event()
    events = []

    def encode(operation, units):
        sid, index, _ = units[0]
        if index:
            started.set()
            assert resume.wait(timeout=10)
        events.append((sid, index))
        return [torch.ones(1, 2)]

    endpoint.channel.call.side_effect = encode
    endpoint.channel.exchange.side_effect = lambda message, **kw: events.append(message)
    assert not runtime.input_ready("request", buffer)
    runtime.flush_encoder_inputs()
    with ThreadPoolExecutor(1) as runner:
        try:
            assert started.wait(timeout=5)
            runner.submit(runtime.release_encoder_state, cancelled).result(timeout=2)
            assert not events
            # A foreground first chunk can bypass the audio worker. It must
            # not race ahead of release when a session ID is reused.
            waiting = Event()
            release = runtime._audio_releases[cancelled]
            result = release.result

            def wait_for_release():
                waiting.set()
                return result(timeout=5)

            release.result = wait_for_release
            next_audio = runner.submit(runtime._call, "audio", [(cancelled, 0, {})])
            assert waiting.wait(timeout=5)
        finally:
            resume.set()
        next_audio.result(timeout=5)
    runtime._audio_executor.submit(lambda: None).result(timeout=5)
    assert events == [("session", 1), ("release", cancelled), (cancelled, 0)]
    assert not runtime._audio_releases


def test_pipeline_checks_vision_completion_and_session_ownership(pipeline):
    runtime, state, buffer, _ = pipeline
    assert runtime.input_ready("other", buffer)
    buffer["duplex"]["seq"] = 8
    assert runtime.input_ready("request", buffer)
    buffer["duplex"]["seq"] = 6
    buffer["duplex"]["payload"]["video_frames"] = ["frame"]
    # Vision miss keeps both vision and audio on foreground.
    assert runtime.input_ready("request", buffer)
    # First audio chunk stays on foreground even while early vision runs.
    state.audio_encoder_chunk_idx = 0
    first_future: Future = Future()
    first_frame = _PendingFrame({}, Event())
    first_future.set_result([first_frame])
    runtime._early_vision_frames[("session", 1, 6)] = (("frame",), first_future, Event())
    assert not runtime.input_ready("request", buffer)
    first_frame.result.set_result([torch.ones(1, 2)])
    assert runtime.input_ready("request", buffer)
    assert not runtime._pending_audio
    # Subsequent chunk starts audio once CPU vision finishes and waits for both.
    state.audio_encoder_chunk_idx = 1
    future: Future = Future()
    runtime._early_vision_frames[("session", 1, 6)] = (("frame",), future, Event())
    assert not runtime.input_ready("request", buffer)
    frame = _PendingFrame({}, Event(), ready=Mock())
    future.set_result([frame])
    assert not runtime.input_ready("request", buffer)
    assert len(runtime._queued_audio) == 1
    runtime._call = Mock(return_value=[torch.ones(1, 2)])
    runtime.flush_encoder_inputs()
    runtime._pending_audio["session"].result.result(timeout=5)
    assert not runtime.input_ready("request", buffer)
    frame.ready.query.return_value = False
    frame.result.set_result([torch.ones(1, 2)])
    assert runtime.input_ready("request", buffer)
    frame.ready.query.assert_not_called()
    runtime._call.assert_called_once()


@pytest.mark.parametrize("case", ["batch", "budget", "cancel", "mel_error", "short_reply", "no_batch"])
def test_pending_audio_groups_distinct_sessions_and_isolates_failures(pipeline, case):
    runtime, state, buffer, _ = pipeline
    runtime.stage_model._minicpmo45_duplex_request_session_map = lambda: {"request": "session", "other": "second"}
    runtime.sessions["second"] = replace(state, session_id="second", audio_encoder_chunk_idx=2)
    second = {"duplex": dict(buffer["duplex"], session_id="second")}
    runtime._batch_audio = case != "no_batch"
    runtime._audio_budget = 1 if case == "budget" else 2
    if case == "mel_error":
        runtime._streaming_audio_feature = Mock(
            side_effect=[ValueError("mel"), {"audio_features": torch.zeros(4), "audio_feature_lens": [4]}]
        )
    runtime._call = Mock(side_effect=lambda op, units: [] if case == "short_reply" else [idx for _, idx, _ in units])
    assert not runtime.input_ready("request", buffer)
    assert not runtime.input_ready("other", second)
    assert not runtime.input_ready("request", buffer)
    first, last = runtime._pending_audio.values()
    if case == "cancel":
        runtime.release_encoder_state("session")
    runtime.flush_encoder_inputs()
    runtime.flush_encoder_inputs()
    if case == "short_reply":
        for item in (first, last):
            with pytest.raises(EncoderRequestError, match="incomplete"):
                item.result.result(timeout=5)
    else:
        assert last.result.result(timeout=5)[1] == 2
        if case == "cancel":
            assert first.result.cancelled()
        elif case == "mel_error":
            with pytest.raises(ValueError, match="mel"):
                first.result.result(timeout=5)
        else:
            assert first.result.result(timeout=5)[1] == 1
    batches = [[sid for sid, _, _ in call.args[1]] for call in runtime._call.call_args_list]
    if case in ("cancel", "mel_error"):
        assert batches == [["second"]]
    elif case in ("budget", "no_batch"):
        assert batches == [["session"], ["second"]]
    else:
        assert batches == [["session", "second"]]


def test_audio_submit_failure_leaves_foreground_path_available(pipeline):
    runtime, _, buffer, _ = pipeline
    assert not runtime.input_ready("request", buffer)
    runtime._audio_executor.shutdown()
    runtime.flush_encoder_inputs()
    assert not runtime._pending_audio
    assert runtime.input_ready("request", buffer)


@pytest.mark.parametrize("operation", ["audio", "vision"])
def test_encoder_fuses_slots_and_restores_each_ec_payload(operation, monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    monkeypatch.setattr(encoder_engine, "monotonic_ns", Mock(side_effect=[123, 456]))
    items: list = [(sid, 0, {}) for sid in ("a", "b", "c")] if operation == "audio" else ["frame0", "frame1", "frame2"]
    first = _Work(operation, items[:2], spans=[])
    last = _Work(operation, items[2:], spans=[])
    model = _slot_model([first, last])
    values = [torch.full((n, 2), n) for n in (3, 1, 2)]
    model.runtime.dispatch.return_value = values if operation == "audio" else [[v] for v in values]
    outputs = model.embed_multimodal(duplex_slot=torch.tensor([1, 0]))
    model.runtime.dispatch.assert_called_once_with(operation, items[2:] + items[:2])
    assert first.spans == last.spans == [(123, 456)]
    torch.testing.assert_close(outputs[0], values[0])
    torch.testing.assert_close(outputs[1], torch.cat(values[1:]))
    assert first.descriptor[0] == first.key and first.descriptor[2] == [1, 2]
    assert last.descriptor[0] == last.key and last.descriptor[2] == [3]


@pytest.mark.parametrize(
    ("error", "expected"), [(RuntimeError("failed"), "failed"), (AssertionError(), "AssertionError")]
)
def test_encoder_does_not_replay_failed_stateful_batch_or_mix_missing_sessions(error, expected):
    inputs = {"audio_features": torch.zeros(1, 80, 100)}
    works = [_Work("audio", [(sid, 1, inputs)]) for sid in ("a", "b", "missing", "c")]
    model = _slot_model([])
    model.runtime.sessions = dict.fromkeys(["a", "b", "c"], object())
    model.runtime.dispatch.side_effect = [error, KeyError("missing"), [torch.ones(1, 2)]]
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 128

    def step():
        outputs = model.embed_multimodal(duplex_slot=torch.arange(4))
        assert [len(t) for t in outputs] == [0, 0, 0, 1]
        return _finished_step(model)

    engine.step.side_effect = step
    _step(engine, model, works)
    assert [w.error for w in works] == [expected, expected, "'missing'", None]
    assert list(model.runtime.sessions) == ["c"]
    assert model.runtime.dispatch.call_count == 3


def test_next_session_can_queue_while_audio_rpc_runs(pipeline):
    runtime, state, buffer, _ = pipeline
    runtime.stage_model._minicpmo45_duplex_request_session_map = lambda: {"request": "session", "other": "second"}
    runtime.sessions["second"] = replace(state, session_id="second")
    started, resume = Event(), Event()

    def encode(operation, units):
        started.set()
        assert resume.wait(timeout=5)
        return [units[0][0]]

    runtime._call = Mock(side_effect=encode)
    assert not runtime.input_ready("request", buffer)
    runtime.flush_encoder_inputs()
    try:
        assert started.wait(timeout=5)
        assert not runtime.input_ready("other", {"duplex": dict(buffer["duplex"], session_id="second")})
        runtime.flush_encoder_inputs()
        assert len(runtime._pending_audio) == 2
    finally:
        resume.set()
    for sid, item in runtime._pending_audio.items():
        assert item.result.result(timeout=5)[1] == sid
    assert runtime._call.call_count == 2


def test_close_interrupts_blocked_executors_before_stopping_encoder_and_freeing_ipc(tmp_path, monkeypatch):
    events: list[str] = []
    peers: list[socket.socket] = []

    def connect(path, mc, resources, timeout_s):
        local_sock, peer = socket.socketpair()
        resources.enter_context(local_sock)
        peers.append(peer)
        return _Channel(local_sock, str(tmp_path)), True

    def open_slot(resources, device, exchange):
        resources.callback(events.append, "free")
        return None

    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    runtime = _managed_runtime(monkeypatch, device="cuda:0", connect=connect, open_slot=open_slot, events=events)
    try:
        assert runtime._audio_executor is not None and runtime._vision_executor is not None
        audio_started, vision_started = Event(), Event()

        def block_call(endpoint, started, tag):
            started.set()
            try:
                endpoint.call("vision", [])
            except (OSError, EOFError):
                events.append(tag)

        audio_fut = runtime._audio_executor.submit(block_call, runtime._main_channels[0], audio_started, "audio_exit")
        vision_fut = runtime._vision_executor.submit(
            block_call, runtime._early_channels[0], vision_started, "vision_exit"
        )
        assert audio_started.wait(timeout=5) and vision_started.wait(timeout=5)
        assert _receive(peers[0])[0] == "vision"
        assert _receive(peers[1])[0] == "vision"
        from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
            MiniCPMO45OmniForConditionalGeneration,
        )
        from vllm_omni.worker_v2.omni_model_runner import GPUModelRunner, OmniGPUModelRunner

        model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model._minicpmo45_duplex_data_plane_helper = runtime
        runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
        runner._mm_rng_state = runner._omni_data_plane = None
        runner.model = model
        monkeypatch.setattr(GPUModelRunner, "shutdown", Mock())
        runner.shutdown()
        assert not runtime._finalize.alive
        model.close()
        audio_fut.result(timeout=5)
        vision_fut.result(timeout=5)
        assert set(events[:2]) == {"audio_exit", "vision_exit"}
        assert events[2:] == ["stop", "free", "free"]
    finally:
        for peer in peers:
            peer.close()


def _run_encoder_main(monkeypatch, *, ec_transfer_config, control_fd=None, socket_path=None, create_engine):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    args = SimpleNamespace(
        model="mini",
        revision=None,
        trust_remote_code=False,
        dtype="auto",
        gpu_memory_utilization=0.2,
        max_num_seqs=1,
        max_num_batched_tokens=16384,
        ec_transfer_config=ec_transfer_config,
        control_fd=control_fd,
        socket_path=socket_path,
    )
    server_cm = MagicMock()
    server_cm.__enter__.return_value.model.pending = []
    monkeypatch.setattr(encoder_engine, "_parse_args", lambda: args)
    monkeypatch.setattr(encoder_engine, "_create_engine", create_engine)
    monkeypatch.setattr(encoder_engine, "EncoderServer", lambda *a, **kw: server_cm)
    monkeypatch.setattr(encoder_engine, "get_ec_transfer", lambda: Mock())
    encoder_engine.main()


def test_encoder_engine_main_falls_back_when_dev_shm_unavailable(tmp_path, monkeypatch):
    import tempfile

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    orig_tempdir = tempfile.TemporaryDirectory

    def fake_tempdir(*, prefix="", dir=None):
        if dir == "/dev/shm":
            raise PermissionError("read-only /dev/shm")
        return orig_tempdir(prefix=prefix, dir=str(tmp_path))

    tmp_path.chmod(0o700)
    engine = Mock()
    seen_transfer = {}

    def fake_create_engine(_args, transfer):
        seen_transfer["path"] = transfer.ec_connector_extra_config["shared_storage_path"]
        return engine

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fake_tempdir)
    monkeypatch.setattr(encoder_engine.signal, "signal", Mock())
    _run_encoder_main(
        monkeypatch,
        ec_transfer_config={"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"},
        socket_path=tmp_path / "e.sock",
        create_engine=fake_create_engine,
    )
    assert seen_transfer["path"].startswith(str(tmp_path))
    engine.shutdown.assert_called_once_with()


def test_encoder_does_not_fuse_audio_slots_when_batching_disabled():
    inputs = {"audio_features": torch.zeros(1, 80, 100)}
    first = _Work("audio", [("a", 1, inputs)])
    second = _Work("audio", [("b", 1, inputs)])
    model = _slot_model([first, second])
    model.runtime.sessions = {"a": object(), "b": object()}
    model.runtime.batches_audio_encoder.return_value = False
    model.runtime.dispatch.side_effect = [RuntimeError("a failed"), [torch.ones(1, 2)]]
    outputs = model.embed_multimodal(duplex_slot=torch.tensor([0, 1]))
    assert [len(t) for t in outputs] == [0, 1]
    assert first.error == "a failed" and second.error is None
    assert model.runtime.dispatch.call_count == 2


def test_multi_replica_audio_batch_isolates_failing_replica_from_healthy_replica(monkeypatch):
    from transformers import BatchFeature

    from vllm_omni.distributed.ec_transfer import client as encoder_client

    entered = [Event(), Event()]
    channels = [Mock(lock=RLock(), slot=None), Mock(lock=RLock(), slot=None)]

    def fail_replica_0(op, payload):
        entered[0].set()
        assert entered[1].wait(timeout=5), "replicas should execute concurrently"
        raise OSError("replica 0 down")

    def run_replica_1(op, payload):
        entered[1].set()
        assert entered[0].wait(timeout=5), "replicas should execute concurrently"
        return [torch.full((1, 2), float(u[1])) for u in payload]

    channels[0].call.side_effect = fail_replica_0
    channels[1].call.side_effect = run_replica_1
    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=[(c, True) for c in channels]))
    runtime = _two_replicas()
    try:
        s0 = _MiniCPMO45Stage0SessionState(session_id=2)  # owner 0
        s1 = _MiniCPMO45Stage0SessionState(session_id=1)  # owner 1
        feat = BatchFeature({"audio_features": torch.zeros(1, 80, 4), "audio_feature_lens": [torch.tensor([4])]})
        feat.chunk_idx = 3
        runtime._main_channels[0]._sessions.add(2)
        runtime._main_channels[1]._sessions.add(1)
        embeds = runtime._stage_audio_embeddings_batch(
            [_MiniCPMO45AudioEncodeRequest(feat, s0), _MiniCPMO45AudioEncodeRequest(feat, s1)]
        )
        assert embeds[0] is None and s0.encoder_error is not None
        assert s1.encoder_error is None
        torch.testing.assert_close(embeds[1], torch.full((1, 2), 3.0))
    finally:
        runtime.close()


def test_stateless_failover_skips_cooled_down_replica_until_cooldown_expires(monkeypatch):
    from vllm_omni.distributed.ec_transfer import client as encoder_client

    now = [10.0]
    monkeypatch.setattr(encoder_client.time, "monotonic", lambda: now[0])
    channels = [Mock(lock=RLock(), slot=None), Mock(lock=RLock(), slot=None)]
    channels[0].call.side_effect = OSError("replica 0 down")
    channels[1].call.return_value = ["ok"]
    reconnected = Mock(lock=RLock(), slot=None)
    reconnected.call.return_value = ["recovered"]
    connect = Mock(side_effect=[(channels[0], True), (channels[1], True), (reconnected, True)])
    monkeypatch.setattr(encoder_client, "connect_encoder", connect)
    runtime = _two_replicas()
    try:
        assert runtime._call("vision", []) == ["ok"]
        assert connect.call_count == 2
        # Within cooldown, alternating round-robin turns skip replica 0 without reconnecting.
        assert runtime._call("vision", []) == ["ok"]
        assert runtime._call("vision", []) == ["ok"]
        assert connect.call_count == 2
        # After cooldown expires, replica 0 is probed and recovers.
        now[0] += encoder_client.FAILOVER_COOLDOWN_S + 0.1
        assert runtime._call("vision", []) == ["ok"]
        assert runtime._call("vision", []) == ["recovered"]
        assert connect.call_count == 3
    finally:
        runtime.close()


def test_encoder_server_coalesces_releases_without_consuming_batch_limit(tmp_path, monkeypatch):
    from vllm_omni.distributed.ec_transfer import server as ec_server

    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_seqs = 1
    engine.vllm_config.model_config = SimpleNamespace(model="mini", revision=None, dtype=torch.float32)
    seen_batches: list[list[str]] = []

    def fake_step(_engine, _model, batch):
        seen_batches.append([work.operation for work in batch])

    monkeypatch.setattr(ec_server, "run_encoder_step", fake_step)
    with _EncoderServer(tmp_path / "e", tmp_path, engine, capabilities=True) as server:
        server.inbox.put(_Work("release", "s1"))
        server.inbox.put(_Work("release", "s2"))
        server.inbox.put(_Work("vision", []))
        server.inbox.put(None)
        server.run()
    assert seen_batches == [["release", "release", "vision"]]


def test_step_clears_pending_and_pending_by_key_on_error():
    model = _slot_model([])
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 64
    engine.step.side_effect = RuntimeError("scheduler crash")
    work = _Work("reference", [0] * 640)
    with pytest.raises(RuntimeError, match="scheduler crash"):
        _step(engine, model, [work])
    assert not model.pending and not model.pending_by_key
    assert work.result.done()
    assert work.result.result() == (False, "Encoder step failed")


def test_weight_loading_splits_encoder_and_thinker_weights():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
        MiniCPMO45OmniForConditionalGeneration,
    )

    encoder_only = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    torch.nn.Module.__init__(encoder_only)
    encoder_only.vpm = encoder_only.resampler = encoder_only.llm = encoder_only.apm = None
    encoder_only.audio_projection_layer = None
    assert encoder_only.load_weights([("llm.model.weight", torch.ones(2, 2))]) == set()

    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.thinker = Mock(uses_encoder_engine=True)
    model.thinker.load_weights.return_value = {"llm.model.weight"}
    model.talker = None
    model._capture_duplex_audio_graphs = Mock()
    weights = [
        ("llm.model.weight", torch.ones(2)),
        ("vpm.encoder.weight", torch.ones(2)),
        ("resampler.proj", torch.ones(2)),
        ("apm.conv.weight", torch.ones(2)),
        ("audio_projection_layer.weight", torch.ones(2)),
    ]
    assert model.load_weights(weights) == {"thinker.llm.model.weight"}
    assert [k for k, _ in model.thinker.load_weights.call_args.args[0]] == ["llm.model.weight"]


def test_unreferenced_runtime_closes_replica_connections(monkeypatch):
    import gc
    import weakref

    from vllm_omni.distributed.ec_transfer import client as encoder_client

    channels = [Mock(), Mock()]
    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=[(channel, True) for channel in channels]))
    runtime = _two_replicas()
    ref = weakref.ref(runtime)
    del runtime
    gc.collect()
    assert ref() is None
    for channel in channels:
        channel.sock.shutdown.assert_called_with(socket.SHUT_RDWR)


@pytest.mark.parametrize("timeout_s", [0, -1, True, "10", float("nan"), float("inf")])
def test_invalid_encoder_rpc_timeout_rejected_before_connect(timeout_s):
    with pytest.raises(ValueError, match="duplex_encoder_rpc_timeout_s"):
        _two_replicas(duplex_encoder_rpc_timeout_s=timeout_s)


def test_stalled_audio_replica_times_out_without_replaying_or_losing_healthy_result(tmp_path, monkeypatch):
    from threading import Timer

    from vllm_omni.distributed.ec_transfer import client as encoder_client

    healthy = Mock()
    healthy.call.return_value = [torch.ones(1, 2)]
    sock, peer = socket.socketpair()

    def connect(path, mc, resources, timeout_s):
        if path == "a":
            return _Channel(resources.enter_context(sock), str(tmp_path), timeout_s), True
        return healthy, True

    monkeypatch.setattr(encoder_client, "connect_encoder", connect)
    with peer, sock, ExitStack() as stack:
        runtime = _two_replicas(duplex_encoder_rpc_timeout_s=0.1)
        stack.callback(runtime.close)
        watchdog = Timer(3, peer.close)
        watchdog.start()
        stack.callback(watchdog.cancel)
        bad, good = [_MiniCPMO45Stage0SessionState(session_id=sid) for sid in (2, 1)]
        features = {"audio_features": torch.ones(1, 80, 4), "audio_feature_lens": [4]}
        results = runtime._stage_audio_embeddings_batch(
            [_MiniCPMO45AudioEncodeRequest(features, s) for s in (bad, good)]
        )
        assert results[0] is None and "timed out" in bad.encoder_error
        assert good.encoder_error is None
        torch.testing.assert_close(results[1], torch.ones(1, 2))
        assert runtime._main_channels[0].channel is None
        assert sock.fileno() == -1
        assert _receive(peer)[0] == "audio"
        assert peer.recv(1) == b""
        healthy.call.assert_called_once()
        assert [item[0] for item in healthy.call.call_args.args[1]] == [1]


def test_unexpected_encoder_exceptions_isolated_across_vision_fallback_publish_and_admission():
    inputs = {"audio_features": torch.zeros(1, 80, 100)}
    model = _slot_model([])
    model.runtime.sessions = {"a": object(), "healthy": object()}
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 128

    def step():
        outputs = model.embed_multimodal(duplex_slot=torch.arange(len(model.pending)))
        assert len(outputs) == len(model.pending)
        return _finished_step(model)

    engine.step.side_effect = step

    # Single-slot unexpected exception isolates only the failing slot.
    single_bad = _Work("audio", [("a", 1, inputs)])
    single_ok = _Work("vision", [{"pixel_values": [[1]]}])
    model.runtime.dispatch.side_effect = [AssertionError(), [[torch.ones(1, 2)]]]
    _step(engine, model, [single_bad, single_ok])
    assert single_bad.result.result() == (False, "AssertionError")
    assert single_ok.result.result() == (True, single_ok.descriptor)
    assert set(model.runtime.sessions) == {"healthy"}

    # Fused stateless vision falls back to per-slot encode on unexpected failure.
    vision_bad = _Work("vision", [{"pixel_values": [[1]]}])
    vision_ok = _Work("vision", [{"pixel_values": [[1]]}])
    model.runtime.dispatch.side_effect = [TypeError("bad fused"), IndexError("bad frame"), [[torch.ones(1, 2)]]]
    _step(engine, model, [vision_bad, vision_ok])
    assert vision_bad.result.result() == (False, "bad frame")
    assert vision_ok.result.result() == (True, vision_ok.descriptor)

    # Unexpected IPC publish and pre-admission errors stay scoped to their work.
    connector = EncoderIPCConnector.__new__(EncoderIPCConnector)
    connector._fallback = Mock()
    work = _Work("vision", [])
    packed, layout, rows = _pack_embeddings([torch.ones(1, 2)])
    work.descriptor = (work.key, layout, rows)
    work.slot = Mock(buffer=Mock(numel=Mock(return_value=packed.nbytes), device=packed.device))
    work.slot.buffer.__getitem__ = Mock(side_effect=TypeError("slot copy failed"))
    connector.pending_by_key = {work.key: work}
    connector.save_caches({work.key: packed}, work.key)
    assert work.error is not None and "slot copy failed" in work.error

    model.runtime.sessions = {"c": object(), "healthy": object()}
    bad_req = _Work("audio", [("c", 1, inputs)])
    bad_req.request = Mock(side_effect=AssertionError())
    _step(engine, model, [bad_req])
    assert bad_req.result.result() == (False, "AssertionError")
    assert set(model.runtime.sessions) == {"healthy"}


def test_multi_replica_executor_sets_cuda_device_affinity(monkeypatch):
    from vllm_omni.distributed.ec_transfer import client as encoder_client

    seen_kwargs: list[dict] = []
    real_executor = ThreadPoolExecutor

    def spy_executor(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return real_executor(*args, **kwargs)

    channels = [Mock(lock=RLock(), slot=None), Mock(lock=RLock(), slot=None)]
    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=[(c, True) for c in channels]))
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client.ThreadPoolExecutor", spy_executor
    )
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={},
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(dtype=torch.float32),
        ),
        thinker=SimpleNamespace(encoder_endpoints=("a", "b")),
        processor=SimpleNamespace(),
    )
    runtime = ExternalEncoderRuntime(stage, device="cuda:1")
    try:
        replica_call = next(k for k in seen_kwargs if k.get("thread_name_prefix") == "minicpmo-replica")
        assert replica_call["initializer"] is torch.accelerator.set_device_index
        assert replica_call["initargs"] == (1,)
        assert runtime._route("audio", [], False) == []
    finally:
        runtime.close()


def test_duplex_encoder_init_builds_runtime_on_cpu_default_device(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    seen_device_type = []

    def fake_parent_init(self, *, vllm_config, prefix="", encoder_only=False):
        torch.nn.Module.__init__(self)

    def fake_runtime(thinker, *, model_path, device):
        seen_device_type.append(torch.get_default_device().type)
        return Mock()

    monkeypatch.setattr(encoder_engine, "patch_minicpmo_remote_config", lambda cfg: None)
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "__init__", fake_parent_init)
    monkeypatch.setattr(encoder_engine, "_ProducerRuntime", fake_runtime)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=MiniCPMOConfig(), model="mini"),
        device_config=SimpleNamespace(device="cuda:0"),
    )
    with torch.device("meta"):
        MiniCPMODuplexEncoder(vllm_config=vc)
    assert seen_device_type == ["cpu"]


def test_encoder_engine_main_installs_death_signal_and_handles_startup_sigterm(tmp_path, monkeypatch):
    import signal

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    owner, child = socket.socketpair()
    created_dir: list[str] = []
    events: list[tuple[object, ...]] = []

    def fake_create_engine(_args, transfer):
        events.append(("create_engine",))
        created_dir.append(transfer.ec_connector_extra_config["shared_storage_path"])
        raise KeyboardInterrupt

    monkeypatch.setattr(encoder_engine, "set_death_signal", lambda sig: events.append(("death_signal", sig)))
    monkeypatch.setattr(encoder_engine.signal, "signal", lambda sig, h: events.append(("signal", sig, h)))
    try:
        _run_encoder_main(
            monkeypatch,
            ec_transfer_config={
                "ec_connector": "ECExampleConnector",
                "ec_role": "ec_producer",
                "ec_connector_extra_config": {"shared_storage_path": str(tmp_path)},
            },
            control_fd=child.detach(),
            create_engine=fake_create_engine,
        )
    finally:
        owner.close()
    assert events == [
        ("death_signal", signal.SIGTERM),
        ("signal", signal.SIGTERM, signal.default_int_handler),
        ("create_engine",),
    ]
    assert len(created_dir) == 1 and not (tmp_path / created_dir[0]).exists()


def test_embed_dim_prefers_llm_config_and_falls_back_when_encoder_only(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.config import patch_minicpmo_remote_config

    cfg = MiniCPMOConfig(hidden_size=256, init_vision=False, init_audio=True)
    cfg.audio_config = SimpleNamespace(encoder_ffn_dim=64)
    patch_minicpmo_remote_config(cfg)
    assert cfg.hidden_size == 256
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=cfg,
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 1),
            session_mode="duplex",
            enforce_eager=True,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        additional_config={},
    )
    fake_llm = SimpleNamespace(
        config=SimpleNamespace(hidden_size=512),
        make_empty_intermediate_tensors=Mock(),
    )
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "_init_language_model", lambda *args: fake_llm)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm.MiniCPMWhisperEncoder",
        lambda audio_cfg: SimpleNamespace(config=SimpleNamespace(encoder_ffn_dim=64)),
    )
    default_model = MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc)
    assert default_model.audio_projection_layer.linear1.out_features == 512

    encoder_only = MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc, encoder_only=True)
    assert encoder_only.llm is None
    assert encoder_only.audio_projection_layer.linear1.out_features == 256


@pytest.mark.parametrize("case", ["fresh", "established", "prefetched"])
def test_audio_batch_excludes_stale_continuations_after_reconnect(monkeypatch, pipeline, case):
    from transformers import BatchFeature

    from vllm_omni.distributed.ec_transfer import client as encoder_client

    old, new = Mock(), Mock()
    old.call.side_effect = [[torch.ones(1, 2)], EOFError()]
    calls = []

    def encode(operation, units):
        assert operation == "audio"
        calls.append([(sid, index) for sid, index, _ in units])
        if any(sid == "a" for sid, _, _ in units):
            raise EncoderBatchRejectedError("missing history")
        return [torch.full((1, 2), index) for _, index, _ in units]

    new.call.side_effect = encode
    monkeypatch.setattr(encoder_client, "connect_encoder", Mock(side_effect=[(old, True), (new, True)]))
    runtime, state, buffer, _ = pipeline
    runtime._tp = None
    runtime._main_channels = [_Endpoint("/local", None)]
    a, b = (replace(state, session_id=sid) for sid in ("a", "b"))

    def request(session, index):
        feature = BatchFeature({"audio_features": torch.ones(4), "audio_feature_lens": [4]})
        feature.chunk_idx = index
        return _MiniCPMO45AudioEncodeRequest(feature, session)

    runtime._stage_audio_embeddings_batch([request(a, 0)])
    with pytest.raises(EncoderRequestError):
        runtime._call("reference", [])
    if case != "fresh":
        runtime._stage_audio_embeddings_batch([request(b, 0)])
    if case == "prefetched":
        runtime.sessions = {"a": a, "b": b}
        runtime.stage_model._minicpmo45_duplex_request_session_map = lambda: {"r1": "a", "r2": "b"}
        for rid, sid in (("r1", "a"), ("r2", "b")):
            assert not runtime.input_ready(rid, {"duplex": dict(buffer["duplex"], session_id=sid)})
        runtime.flush_encoder_inputs()
        with pytest.raises(EncoderRequestError, match="history"):
            runtime._pending_audio["a"].result.result(timeout=5)
        assert runtime._pending_audio["b"].result.result(timeout=5)[1][0, 0] == 1
    else:
        index = 0 if case == "fresh" else 1
        missing, valid = runtime._stage_audio_embeddings_batch([request(a, 1), request(b, index)])
        assert missing is None and "history" in a.encoder_error
        assert valid[0, 0] == index and b.encoder_error is None
        if index == 0:
            runtime._stage_audio_embeddings_batch([request(b, 1)])
    assert runtime._stage_audio_embeddings_batch([request(b, 2)])[0][0, 0] == 2
    assert calls == [[("b", 0)], [("b", 1)], [("b", 2)]]
    runtime._main_channels[0].close()
    assert runtime._main_channels[0]._sessions == set()


def test_encoder_options_defaults_when_unset_and_resampler_alias(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    mc = SimpleNamespace(
        model="mini",
        revision=None,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        hf_config=MiniCPMOConfig(),
    )
    vc = Mock(model_config=mc, additional_config={"minicpmo_resampler_max_frames": 6})
    options = _encoder_options(vc, {"max_num_seqs": 2})
    assert options["vision_resampler_max_frames"] == 6
    assert "vision_packed_encode" not in options["hf_overrides"]
    assert "vision_config" not in options["hf_overrides"]
    assert "audio_config" not in options["hf_overrides"]
    assert options["hf_overrides"]["vision_batch_size"] == mc.hf_config.vision_batch_size

    engine_args = Mock()
    monkeypatch.setattr(encoder_engine, "OmniEngineArgs", engine_args)
    monkeypatch.setattr(encoder_engine, "EngineCore", Mock())
    monkeypatch.setattr(encoder_engine.ModelRegistry, "register_model", Mock())
    args = SimpleNamespace(
        model="mini",
        revision=None,
        trust_remote_code=False,
        dtype="bfloat16",
        gpu_memory_utilization=0.15,
        max_num_seqs=2,
        max_num_batched_tokens=16384,
        vision_resampler_max_frames=options["vision_resampler_max_frames"],
        hf_overrides=options["hf_overrides"],
    )
    encoder_engine._create_engine(args, Mock())
    effective = engine_args.call_args.kwargs
    assert effective["hf_overrides"]["vision_packed_encode"] is True
    assert "vision_config" not in effective["hf_overrides"]
    assert "audio_config" not in effective["hf_overrides"]
    assert effective["additional_config"] == {"vision_resampler_max_frames": 6}


def test_reconnect_missing_socket_dir_keeps_private_path_off_caller(tmp_path):
    private_dir = tmp_path / "omni-ec-secret"
    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    runtime._tp = None
    endpoint = _Endpoint.__new__(_Endpoint)
    endpoint.lock = RLock()
    endpoint.closed = False
    endpoint.channel = None
    endpoint.resources = ExitStack()
    endpoint.path = str(private_dir / "encoder.sock")
    endpoint.mc = SimpleNamespace(model="mini", revision=None, dtype=torch.float32)
    endpoint.timeout_s = 1.0
    endpoint.capabilities = True
    endpoint.retry_after = 0.0
    endpoint._ipc_target = None
    endpoint._ipc_reopens_remaining = 0
    endpoint._sessions = {"s1"}
    runtime._main_channels = [endpoint]

    with pytest.raises(EncoderRequestError, match="Encoder transport failed") as exc_info:
        runtime._call("vision", [])
    assert str(private_dir) not in str(exc_info.value)
    assert endpoint._sessions == set()
