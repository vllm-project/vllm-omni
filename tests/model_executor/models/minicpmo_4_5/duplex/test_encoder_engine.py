# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import json
import socket
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from threading import Event, RLock, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.v1.request import Request

from vllm_omni.benchmarks.duplex_session_metrics import session_stats_turn_metrics
from vllm_omni.core.sched.duplex_stage_work import DuplexStageWorkRecorder
from vllm_omni.core.sched.output import OmniNewRequestData, OmniSchedulerOutput
from vllm_omni.distributed.ec_transfer import client as ec_client
from vllm_omni.distributed.ec_transfer import server as ec_server
from vllm_omni.distributed.ec_transfer.client import EncoderClient
from vllm_omni.distributed.ec_transfer.client import connect_encoder as _connect
from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.distributed.ec_transfer.server import EncoderConnection as _Connection
from vllm_omni.distributed.ec_transfer.server import EncoderIPCConnector
from vllm_omni.distributed.ec_transfer.server import EncoderServer as _EncoderServer
from vllm_omni.distributed.ec_transfer.server import EncoderWork as _Work
from vllm_omni.distributed.ec_transfer.server import run_encoder_step as _step
from vllm_omni.distributed.ec_transfer.transport import (
    EncoderChannel as _Channel,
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
    _PendingVision,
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
    with pytest.raises(ValueError, match="distinct absolute"):
        _thinker(["relative"])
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


@pytest.mark.parametrize("case", ["explicit", "engine_attn", "defaults_alias"])
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_managed_encoder_options_parse_and_create_engine(monkeypatch, case, enforce_eager):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    mc = SimpleNamespace(
        model="mini",
        revision="a" * 40 if case != "defaults_alias" else None,
        dtype=torch.bfloat16,
        trust_remote_code=case != "defaults_alias",
        enforce_eager=enforce_eager,
        duplex_max_sessions=4,
        hf_config=MiniCPMOConfig(),
    )
    if case != "defaults_alias":
        mc.hf_config.vision_config._attn_implementation = "sdpa"
        mc.hf_config.audio_config._attn_implementation = "eager"
        mc.hf_config.vision_batch_size = 12
        mc.hf_config.vision_packed_encode = False
        mc.hf_config.duplex_audio_encoder_batching = False
        mc.hf_config.vision_fused_layers = True
        graph_options = {
            "encoder_cuda_graph": case == "explicit",
            "encoder_cuda_graph_max_graphs": 0,
            "encoder_cuda_graph_min_capture_calls": 5,
            "encoder_cuda_graph_min_free_bytes": 2 << 30,
            "encoder_cuda_graph_share_pools": False,
            "vision_cuda_graph": True,
            "duplex_audio_encoder_cuda_graph": False,
            "duplex_audio_encoder_cuda_graph_batch_sizes": [1, 4],
            "duplex_audio_encoder_cuda_graph_cache_buckets": [250, 500],
            "duplex_audio_encoder_pinned_h2d": True,
            "duplex_audio_kv_page_positions": 128,
            "duplex_overlap_encoders": True,
        }
        for name, value in graph_options.items():
            setattr(mc.hf_config, name, value)
        mc._attn_implementation = "eager" if case == "engine_attn" else None
        base_config = dict(
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.15,
            ec_transfer_config={"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"},
        )
        additional = {"vision_resampler_max_frames": 8}
    else:
        base_config = {"max_num_seqs": 2}
        additional = {"minicpmo_resampler_max_frames": 6}
    vc = Mock(model_config=mc, additional_config=additional)
    options = _encoder_options(vc, base_config)
    argv = [encoder_engine.__name__, "--model", mc.model, "--dtype", "bfloat16", "--control-fd", "7"]
    if mc.trust_remote_code:
        argv.append("--trust-remote-code")
    if mc.revision:
        argv.extend(["--revision", mc.revision])
    for name, value in options.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv.append(f"{flag}={json.dumps(value) if isinstance(value, (dict, list)) else value}")
    monkeypatch.setattr("sys.argv", argv)
    args = encoder_engine._parse_args()
    assert {k: getattr(args, k) for k in options} == options
    engine_args = Mock()
    monkeypatch.setattr("vllm_omni.engine.arg_utils.OmniEngineArgs", engine_args)
    monkeypatch.setattr(encoder_engine, "EngineCore", Mock())
    monkeypatch.setattr(encoder_engine.ModelRegistry, "register_model", Mock())
    encoder_engine._create_engine(args, Mock())
    effective = engine_args.call_args.kwargs
    assert effective["enforce_eager"] is enforce_eager
    assert effective["duplex_max_sessions"] == 4
    hf = effective["hf_overrides"]
    assert "architectures" not in hf
    if case == "defaults_alias":
        assert "vision_packed_encode" not in options["hf_overrides"]
        assert "vision_config" not in hf and "audio_config" not in hf
        assert hf["vision_packed_encode"] is True
        assert hf["vision_batch_size"] == mc.hf_config.vision_batch_size
        assert effective["additional_config"] == {"vision_resampler_max_frames": 6}
    else:
        assert effective["additional_config"] == {"vision_resampler_max_frames": 8}
        assert hf["vision_packed_encode"] is False and hf["duplex_audio_encoder_batching"] is False
        assert hf["vision_fused_layers"] is True and hf["vision_batch_size"] == 12
        assert {key: hf[key] for key in graph_options} == graph_options
        assert hf["audio_config"]["_attn_implementation"] == "eager"
        assert hf["vision_config"]["_attn_implementation"] == ("eager" if case == "engine_attn" else "sdpa")


def test_standalone_encoder_keeps_eager_default(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_engine

    monkeypatch.setattr("sys.argv", [encoder_engine.__name__, "--model", "mini", "--socket-path", "/run/e.sock"])
    engine_args = Mock()
    monkeypatch.setattr("vllm_omni.engine.arg_utils.OmniEngineArgs", engine_args)
    monkeypatch.setattr(encoder_engine, "EngineCore", Mock())
    monkeypatch.setattr(encoder_engine.ModelRegistry, "register_model", Mock())
    encoder_engine._create_engine(encoder_engine._parse_args(), Mock())
    assert engine_args.call_args.kwargs["enforce_eager"] is True
    assert engine_args.call_args.kwargs["duplex_max_sessions"] == 16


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
            model._encode_work(work)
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


def test_chat_drains_duplex_work_before_and_after_its_step():
    model = _slot_model([])
    engine = Mock()
    engine.vllm_config.scheduler_config.max_num_batched_tokens = 256
    audio = _Work("audio", [("s", 0, {"audio_features": torch.zeros(1, 80, 128)})])
    chat = _Work("multimodal", {})
    vision = _Work("vision", [{"pixel_values": [[1]]}])
    steps = []
    waiting: list[Request] = []
    engine.add_request.side_effect = waiting.append

    def step():
        steps.append([req.request_id for req in waiting])
        outputs = []
        for req in waiting:
            work = model.pending_by_key[req.request_id]
            work.descriptor = (work.key, "layout", [1])
            outputs.append(SimpleNamespace(finished=True, request_id=work.key, ec_transfer_params={work.key: {}}))
        waiting.clear()
        return {0: SimpleNamespace(outputs=outputs)}, True

    engine.step.side_effect = step
    _step(engine, model, [audio, chat, vision])
    assert steps == [[audio.key], [chat.key], [vision.key]]


def test_minicpmo_scope_payload_scopes_audio_sessions_only():
    vision_payload = [{"pixel_values": [[1]]}]
    assert MiniCPMODuplexEncoder.scope_payload("p1", "vision", vision_payload) == (vision_payload, ())
    audio_payload = [("s1", 0, {"a": 1}), (None, 0, {"a": 2}), ("s2", 1, {"a": 3})]
    scoped, touched = MiniCPMODuplexEncoder.scope_payload("p1", "audio", audio_payload)
    assert scoped == [(("p1", "s1"), 0, {"a": 1}), (None, 0, {"a": 2}), (("p1", "s2"), 1, {"a": 3})]
    assert touched == [("p1", "s1"), ("p1", "s2")]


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


@pytest.mark.parametrize("failure", ["release", "audio"])
def test_broken_connection_isolated_and_next_call_reconnects(tmp_path, monkeypatch, failure):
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

    monkeypatch.setattr(ec_client, "connect_encoder", connect)
    runtime = _two_replicas()
    try:
        runtime._client.main[0]._sessions.add(2)
        runtime._client.main[1]._sessions.add(1)
        peers[0].close()
        if failure == "release":
            runtime.release_encoder_state(2)
        else:
            with pytest.raises(EncoderRequestError):
                runtime._call("audio", [(2, 1, {})])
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


def test_replica_affinity_reassembly_and_release(monkeypatch):
    channels = [Mock(lock=RLock(), slot=None), Mock(lock=RLock(), slot=None)]
    for channel in channels:
        channel.call.side_effect = lambda op, payload: [item[2]["audio_features"] for item in payload]
    connect = Mock(side_effect=[(channel, True) for channel in channels])
    monkeypatch.setattr(ec_client, "connect_encoder", connect)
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
    finally:
        runtime.close()


def _finished_step(model):
    outputs = [SimpleNamespace(finished=True, request_id=w.key, ec_transfer_params={w.key: {}}) for w in model.pending]
    return {0: SimpleNamespace(outputs=outputs)}, True


@pytest.mark.parametrize("overflow", [False, True])
def test_native_ec_save_error_only_fails_its_audio_session(tmp_path, monkeypatch, overflow):
    import safetensors.torch
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.v1.worker.gpu import ec_connector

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
                cache[work.key] = model._encode_work(work)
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
    assert not cache
    assert set(model.runtime.sessions) == {"good"}
    assert good.result.result() == (True, good.descriptor)
    assert (tmp_path / good.key / "encoder_cache.safetensors").is_file()
    following = _Work("audio", [("good", 2, inputs)])
    _step(engine, model, [following])
    assert following.result.result() == (True, following.descriptor)
    assert model.runtime.dispatch.call_count == 3


def test_prepare_request_unpacks_vision_ipc_and_rejects_invalid_inputs():
    slot = Mock(buffer=torch.empty(2048, dtype=torch.uint8))
    pixels = torch.arange(12, dtype=torch.float32)
    frames = [dict(pixel_values=[[pixels]], tgt_sizes=[torch.tensor([[1, 1]])])]
    inputs = vision_inputs(frames)
    work = _Work(inputs.operation, (*stage_tensors(inputs.tensors, slot.buffer), *inputs.metadata), slot=slot)
    model = _slot_model([])
    req = model.prepare_request(work, 0, budget=64)
    assert req.num_tokens == 64 and work.operation == "vision"
    torch.testing.assert_close(work.payload, frames)

    with pytest.raises(ValueError, match="exceeding"):
        model.prepare_request(_Work("reference", [0] * 640 * 65, slot=slot), 0, budget=64)
    with pytest.raises(ValueError):
        model.prepare_request(_Work("vision_ipc", (), slot=slot), 0, budget=64)


def _managed_runtime(monkeypatch, *, config=None, device="cpu", connect=None, open_slot=None, events=None):
    from contextlib import contextmanager

    @contextmanager
    def local(mc, cfg, module):
        yield "/local"
        if events is not None:
            events.append("stop")

    monkeypatch.setattr(ec_client, "launch_local_encoder", local)
    monkeypatch.setattr(ec_client, "connect_encoder", connect or (lambda *args: (Mock(slot=None), True)))
    if open_slot is not None:
        monkeypatch.setattr(ec_client.IpcSlot, "open", open_slot)
    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget", lambda: 4)
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(dtype=torch.float32, enforce_eager=False, duplex_max_sessions=4),
        ),
        thinker=SimpleNamespace(encoder_endpoints=(), encoder_config=config or {}, uses_encoder_engine=True),
        processor=SimpleNamespace(),
    )
    return ExternalEncoderRuntime(stage, device=device)


@pytest.mark.parametrize("explicit_ec", [False, True])
def test_managed_slots_outlive_encoder_and_respect_explicit_ec(monkeypatch, explicit_ec):
    events: list[str] = []

    def open_slot(resources, device, exchange, *, buffer_bytes=None):
        resources.callback(events.append, "free")
        return object()

    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    cfg = {"ec_transfer_config": {"ec_connector": "ECExampleConnector"}} if explicit_ec else {}
    runtime = _managed_runtime(monkeypatch, config=cfg, open_slot=open_slot, events=events)
    main, early = runtime._client.main[0].channel, runtime._client.early[0].channel
    assert runtime._vision_batcher is not None
    if explicit_ec:
        assert main.slot is early.slot is None
    else:
        assert main.slot is not None and early.slot is not None and main.slot is not early.slot
    runtime.close()
    assert events == (["stop"] if explicit_ec else ["stop", "free", "free"])


def _stub_client(endpoints=None):
    client = EncoderClient.__new__(EncoderClient)
    client.tp_group = None
    client.main = list(endpoints) if endpoints is not None else [Mock()]
    client.early = []
    client.endpoint_count = len(client.main) or 1
    client.capabilities = (True,) * len(client.main)
    client._stateless_cursor = 0
    client._prefetch_cursor = 0
    client._resources = ExitStack()
    client._teardowns = []
    client._closed = False
    return client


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
    runtime._replica_executor = None
    runtime._client = _stub_client()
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
    runtime, state, buffer, waveform = pipeline
    ledger = SessionPerfLedger(stages=[(0, "thinker"), (1, "talker")], opened_at_ns=0)
    chunk = dict(epoch=1, seq=6, turn_id=0, turn_seq=0, submitted_ns=0)
    ledger.drop_chunk(ledger.open_chunk(**chunk))
    retry = ledger.open_chunk(**chunk)
    buffer["duplex"]["perf_chunk"] = list(retry)
    ms = 1_000_000
    monkeypatch.setattr(ec_server, "monotonic_ns", Mock(side_effect=[10 * ms, 40 * ms]))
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
        runtime._client.main = [_connect(str(path), mc, stack)[0]]
        assert not runtime.input_ready("request", buffer)
        runtime.flush_encoder_inputs()
        work = server.inbox.get(timeout=5)
        packed = model._encode_work(work)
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
        runtime._client.main[0].release.assert_called_once_with("session")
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
    future: Future[list[_PendingVision]] = Future()
    frame = _PendingVision({}, Event())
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
    runtime._encode_frames.assert_called_once_with([frame.item])
    again = runtime._stage_prefill_embeddings_only(state, waveform, epoch=1, seq=7)
    assert again["request_error"] == result["request_error"]
    runtime._call.assert_called_once()


@pytest.mark.parametrize("cancelled", ["session", "unrelated"])
def test_finish_does_not_block_on_audio_rpc(pipeline, cancelled):
    runtime, _, buffer, _ = pipeline
    endpoint = _Endpoint.__new__(_Endpoint)
    endpoint.lock, endpoint.channel, endpoint.closed = RLock(), Mock(), False
    endpoint._sessions = {"session"}
    runtime._client.main = [endpoint]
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
    first_frame = _PendingVision({}, Event())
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
    frame = _PendingVision({}, Event(), ready=Mock())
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
    monkeypatch.setattr(ec_server, "monotonic_ns", Mock(side_effect=[123, 456]))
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

    def open_slot(resources, device, exchange, *, buffer_bytes=None):
        resources.callback(events.append, "free")
        return None

    bound: list[int] = []
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "set_device_index", bound.append)
    runtime = _managed_runtime(monkeypatch, device="cuda:1", connect=connect, open_slot=open_slot, events=events)
    try:
        assert runtime._audio_executor is not None and runtime._vision_batcher is not None
        audio_started, vision_started = Event(), Event()

        def block_call(endpoint, started, tag):
            started.set()
            try:
                endpoint.call("vision", [])
            except (OSError, EOFError):
                events.append(tag)

        audio_fut = runtime._audio_executor.submit(block_call, runtime._client.main[0], audio_started, "audio_exit")
        vision_fut = runtime._vision_batcher._executor.submit(
            block_call, runtime._client.early[0], vision_started, "vision_exit"
        )
        assert audio_started.wait(timeout=5) and vision_started.wait(timeout=5)
        assert _receive(peers[0])[0] == "vision"
        assert _receive(peers[1])[0] == "vision"
        from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
            MiniCPMO45OmniForConditionalGeneration,
        )
        from vllm_omni.worker.omni_model_runner import GPUModelRunner, OmniGPUModelRunner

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
        assert bound == [1, 1]
    finally:
        for peer in peers:
            peer.close()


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


@pytest.mark.parametrize("background", [False, True])
def test_unreferenced_runtime_closes_replica_connections(monkeypatch, background):
    import gc
    import weakref

    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget",
        lambda: 4 if background else 0,
    )
    channels = [Mock(slot=None) for _ in range(4 if background else 2)]
    monkeypatch.setattr(ec_client, "connect_encoder", Mock(side_effect=[(channel, True) for channel in channels]))
    stage = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={},
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(dtype=torch.float32),
        ),
        thinker=SimpleNamespace(encoder_endpoints=("a", "b"), uses_encoder_engine=True),
        processor=SimpleNamespace(),
    )
    runtime = ExternalEncoderRuntime(stage, device="cpu")
    assert (runtime._vision_batcher is not None) is background
    shutdown_spy = None
    if runtime._vision_batcher is not None:
        shutdown_spy = Mock(wraps=runtime._vision_batcher._executor.shutdown)
        runtime._vision_batcher._executor.shutdown = shutdown_spy  # type: ignore[method-assign]
    close_calls = 0
    orig_resources_close = runtime._client._resources.close

    def count_close():
        nonlocal close_calls
        close_calls += 1
        orig_resources_close()

    runtime._client._resources.close = count_close  # type: ignore[method-assign]
    ref = weakref.ref(runtime)
    del runtime
    gc.collect()
    assert ref() is None
    assert close_calls == 1
    for channel in channels:
        channel.sock.shutdown.assert_called_with(socket.SHUT_RDWR)
    if shutdown_spy is not None:
        shutdown_spy.assert_called_once_with(wait=True)


def test_stalled_audio_replica_times_out_concurrently_without_replaying_or_losing_healthy_result(tmp_path, monkeypatch):
    from threading import Timer

    healthy_entered = Event()
    healthy = Mock()

    def healthy_call(op, payload):
        healthy_entered.set()
        return [torch.ones(1, 2)]

    healthy.call.side_effect = healthy_call
    sock, peer = socket.socketpair()

    def connect(path, mc, resources, timeout_s):
        if path == "a":
            return _Channel(resources.enter_context(sock), str(tmp_path), timeout_s), True
        return healthy, True

    monkeypatch.setattr(ec_client, "connect_encoder", connect)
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
        assert healthy_entered.is_set()
        assert results[0] is None and "timed out" in bad.encoder_error
        assert good.encoder_error is None
        torch.testing.assert_close(results[1], torch.ones(1, 2))
        assert runtime._client.main[0].channel is None
        assert sock.fileno() == -1
        assert _receive(peer)[0] == "audio"
        assert peer.recv(1) == b""
        healthy.call.assert_called_once()
        assert [item[0] for item in healthy.call.call_args.args[1]] == [1]


def test_unexpected_encoder_exceptions_isolated_across_single_slot_and_vision_fallback():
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


@pytest.mark.parametrize("prefetched", [False, True])
@pytest.mark.parametrize("timeout", [False, True])
def test_stale_audio_keeps_history_error_when_valid_rows_fail(pipeline, monkeypatch, prefetched, timeout):
    from transformers import BatchFeature

    runtime, state, buffer, _ = pipeline
    channel = Mock()
    channel.call.side_effect = TimeoutError() if timeout else EncoderBatchRejectedError("bad audio")
    monkeypatch.setattr(ec_client, "connect_encoder", lambda *_: (channel, True))
    endpoint = _Endpoint("/local", None)
    runtime._client.main = [endpoint]
    endpoint._sessions.add("b")
    a, b = (replace(state, session_id=sid) for sid in ("a", "b"))
    expected = "timed out" if timeout else "bad audio"
    if prefetched:
        runtime.sessions = {"a": a, "b": b}
        runtime.stage_model._minicpmo45_duplex_request_session_map = lambda: {"r1": "a", "r2": "b"}
        for rid, sid in (("r1", "a"), ("r2", "b")):
            assert not runtime.input_ready(rid, {"duplex": dict(buffer["duplex"], session_id=sid)})
        runtime.flush_encoder_inputs()
        for sid, reason in (("a", "history"), ("b", expected)):
            with pytest.raises(EncoderRequestError, match=reason):
                runtime._pending_audio[sid].result.result(timeout=5)
    else:
        feature = BatchFeature({"audio_features": torch.ones(4), "audio_feature_lens": [4]})
        feature.chunk_idx = 1
        requests = [_MiniCPMO45AudioEncodeRequest(feature, session) for session in (a, b)]
        assert runtime._stage_audio_embeddings_batch(requests) == [None, None]
        assert "history" in a.encoder_error and expected in b.encoder_error
    assert [unit[0] for unit in channel.call.call_args.args[1]] == ["b"]
    assert not endpoint._sessions
    assert (endpoint.channel is None) == timeout
    assert (endpoint.retry_after > 0) == timeout
    endpoint.close()


def test_window_does_not_retain_other_sessions_packed_media(pipeline):
    runtime, state, _, waveform = pipeline
    state.window_enabled = True
    runtime.thinker.uses_encoder_engine = True
    packed = torch.arange(40, dtype=torch.float32).reshape(-1, 2)
    result = runtime._stage_prefill_embeddings_only(
        state,
        waveform,
        first_audio=(4, packed[:1]),
        encoded_frames=[[packed[1:3]]],
        seq=6,
    )
    assert result["success"]
    parts = state.pending_window_unit.embeds
    for value in (packed[:1], packed[1:3]):
        stored = next(part for part in parts if torch.equal(part, value))
        assert stored.untyped_storage().nbytes() == stored.nbytes


@pytest.mark.parametrize("case", ["fresh", "established", "prefetched"])
def test_audio_batch_excludes_stale_continuations_after_reconnect(monkeypatch, pipeline, case):
    from transformers import BatchFeature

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
    monkeypatch.setattr(ec_client, "connect_encoder", Mock(side_effect=[(old, True), (new, True)]))
    runtime, state, buffer, _ = pipeline
    runtime._client.main = [_Endpoint("/local", None)]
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
    runtime._client.main[0].close()
    assert runtime._client.main[0]._sessions == set()


@pytest.mark.parametrize(("device", "should_capture"), [("cuda:0", True), ("cpu", False)])
def test_duplex_encoder_load_weights_captures_audio_cuda_graph_on_cuda(monkeypatch, device, should_capture):
    model = MiniCPMODuplexEncoder.__new__(MiniCPMODuplexEncoder)
    torch.nn.Module.__init__(model)
    model.runtime = Mock(device=device)
    loaded_keys: list[str] = []

    def fake_load(self, weights):
        loaded_keys.extend(k for k, _ in weights)
        return set(loaded_keys)

    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "load_weights", fake_load)
    result = model.load_weights([("apm.conv.weight", torch.ones(2)), ("llm.ignored", torch.ones(2))])
    assert result == {"apm.conv.weight"}
    assert loaded_keys == ["apm.conv.weight"]
    assert model.runtime.build_audio_cuda_graph.call_count == int(should_capture)


def test_endpoint_audio_batch_allows_chunk_zero_and_continuation_in_same_payload():
    endpoint = _Endpoint.__new__(_Endpoint)
    endpoint._sessions = set()
    channel = Mock()
    channel.call.return_value = [torch.full((1, 2), 0.0), torch.full((1, 2), 1.0)]
    payload = [("s1", 0, {"f": 0}), ("s1", 1, {"f": 1}), ("stale", 1, {"f": 2})]

    outputs = endpoint._invoke(channel, "audio", payload)

    channel.call.assert_called_once_with("audio", [("s1", 0, {"f": 0}), ("s1", 1, {"f": 1})])
    torch.testing.assert_close(outputs[0], torch.full((1, 2), 0.0))
    torch.testing.assert_close(outputs[1], torch.full((1, 2), 1.0))
    assert isinstance(outputs[2], EncoderRequestError)
    assert endpoint._sessions == {"s1"}


def test_runtime_multimodal_embeddings_detaches_split_views_and_preserves_single_tensor():
    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    packed = torch.arange(32, dtype=torch.float32).view(8, 4)
    solo = torch.arange(16, dtype=torch.float32).view(4, 4)
    runtime._call = Mock(side_effect=[list(packed.split([1, 7])), [solo]])

    split_out = runtime.multimodal_embeddings({"pixel_values": torch.ones(2)})
    assert len(split_out) == 2
    assert split_out[0].untyped_storage().nbytes() == split_out[0].nbytes
    assert split_out[1].untyped_storage().nbytes() == split_out[1].nbytes
    assert split_out[0].untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()

    solo_out = runtime.multimodal_embeddings({"pixel_values": torch.ones(1)})
    assert len(solo_out) == 1 and solo_out[0] is solo
