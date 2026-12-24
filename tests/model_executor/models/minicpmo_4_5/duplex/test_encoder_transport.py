# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import BoundedSemaphore, Event, Lock, Timer
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import numpy as np
import pytest
import torch

from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.core.sched.duplex_stage_work import duplex_input_work
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_transport
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client import ExternalEncoderRuntime, _Endpoint
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import _ProducerRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_transport import (
    _Channel,
    _connector,
    _consume,
    _cuda_ipc_buffer,
    _IpcSlot,
    _mapped_vision_inputs,
    _pack_embeddings,
    _receive,
    _send,
    _stage_vision_inputs,
    _thread_codec,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    EncoderRequestError,
    _MiniCPMO45Stage0SessionState,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_ec_round_trip_preserves_frame_and_request_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = _connector(str(tmp_path), "ec_producer")
    consumer = _connector(str(tmp_path), "ec_consumer")
    audio = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
    video = torch.ones(64, 8, dtype=torch.bfloat16)
    output = ([video, video + 1], [None, audio, audio[:0]])
    packed, layout, rows = _pack_embeddings(output)
    key = uuid4().hex
    producer.save_caches({key: packed}, key)
    assert producer.has_cache_item(key)
    reader, writer = socket.socketpair()
    with reader, writer:
        _send(writer, (key, layout, rows))
        frames, requests = _consume(consumer, tmp_path, _receive(reader))
    assert len(frames) == 2 and len(requests) == 3 and requests[0] is None
    for expected, actual in zip([*output[0], *output[1][1:]], [*frames, *requests[1:]], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert list(tmp_path.iterdir()) == []


def test_encoder_tracks_streaming_history_per_session():
    encoder = object.__new__(_ProducerRuntime)
    encoder.sessions = {}

    def encode(requests):
        for request in requests:
            history = request.state.audio_past_key_values or []
            request.state.audio_past_key_values = [*history, request.batch_feature["tag"]]
        return [r.state.audio_past_key_values for r in requests]

    encoder._stage_audio_embeddings_batch = encode
    assert encoder.dispatch("audio", [("a", 0, {"tag": 1}), ("b", 0, {"tag": 2})]) == [[1], [2]]
    assert encoder.dispatch("audio", [("b", 1, {"tag": 3}), ("a", 1, {"tag": 4})]) == [[2, 3], [1, 4]]
    assert encoder.dispatch("audio", [("a", 0, {"tag": 5})]) == [[5]]
    with pytest.raises(KeyError):
        encoder.dispatch("audio", [("unknown", 1, {"tag": 6})])
    with pytest.raises(KeyError):
        encoder.dispatch("audio", [("c", 0, {"tag": 7}), ("unknown", 1, {"tag": 8})])
    assert "c" not in encoder.sessions


def test_failed_cuda_ipc_export_releases_slot_and_clears_error(monkeypatch):
    lib = Mock()
    lib.cudaIpcGetMemHandle.side_effect = RuntimeError("IPC unsupported")
    monkeypatch.setattr("vllm.distributed.device_communicators.cuda_wrapper.CudaRTLibrary", lambda: lib)
    with _cuda_ipc_buffer("cuda:0") as (buffer, handle):
        assert buffer is None and handle is None
        lib.cudaGetLastError.assert_called_once_with()
        lib.cudaFree.assert_called_once_with(lib.cudaMalloc.return_value)
    lib.cudaFree.assert_called_once()


def test_ipc_event_unavailable_releases_allocation(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_transport as enc

    released = Event()

    @contextmanager
    def allocate(device):
        try:
            yield torch.empty(8), b"memory"
        finally:
            released.set()

    monkeypatch.setattr(enc, "_cuda_ipc_buffer", allocate)
    monkeypatch.setattr(
        torch, "get_device_module", Mock(return_value=Mock(Event=Mock(side_effect=RuntimeError("no IPC"))))
    )
    exchange = Mock()
    with ExitStack() as resources:
        assert _IpcSlot.open(resources, torch.device("cuda"), exchange) is None
        assert released.is_set()
    exchange.assert_not_called()


@pytest.mark.parametrize(
    "pixels",
    [[torch.ones(9)], [torch.ones(1), torch.ones(1, dtype=torch.bfloat16)], []],
)
def test_ineligible_vision_inputs_leave_ipc_slot_untouched(pixels):
    slot = torch.full((32,), 17, dtype=torch.uint8)
    frames = [{"pixel_values": [pixels], "tgt_sizes": []}]
    assert _stage_vision_inputs(frames, slot) is None
    assert (slot == 17).all()


def test_closed_channel_never_writes_ipc_slot(monkeypatch):
    stage = Mock(return_value=None)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_transport._stage_vision_inputs", stage
    )
    peer, sock = socket.socketpair()
    with peer, sock:
        channel = _Channel(sock, ".")
        channel.slot = Mock()
        sock.close()
        with pytest.raises(OSError, match="closed"):
            channel.call("vision", [])
    stage.assert_not_called()


@pytest.mark.parametrize(("online_s", "profile_s"), [(10, 60), (0.5, 60), (90, 90)])
def test_multimodal_profile_rpc_timeout_is_scoped(online_s, profile_s, monkeypatch, mocker):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker_v2.omni_model_runner import OmniGPUModelRunner

    clock = mocker.patch.object(encoder_transport, "time")
    clock.monotonic.return_value = 0
    peer, sock = socket.socketpair()
    with peer, sock:
        peer.settimeout(1)
        channel = _Channel(sock, ".", timeout_s=online_s)

        def delayed_reply(sock, deadline):
            operation, _ = _receive(peer)
            if operation == "multimodal":
                clock.monotonic.return_value += 11
            _send(peer, (True, _pack_embeddings([])))
            return _receive(sock, deadline)

        def profile_run(self, randomize_inputs=False):
            assert randomize_inputs
            assert channel.call("multimodal", []) == []
            assert sock.gettimeout() == profile_s - 11
            assert channel.call("audio", []) == []
            assert sock.gettimeout() == online_s
            raise RuntimeError("profile interrupted")

        monkeypatch.setattr(encoder_transport, "_receive", delayed_reply)
        monkeypatch.setattr(GPUModelRunner, "profile_run", profile_run)
        runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
        with pytest.raises(RuntimeError, match="profile interrupted"):
            runner.profile_run(randomize_inputs=True)

        if online_s < 11:
            with pytest.raises(TimeoutError):
                channel.call("multimodal", [])
        else:
            assert channel.call("multimodal", []) == []
            assert sock.gettimeout() == online_s - 11


@pytest.mark.parametrize(
    ("failure", "error"),
    [("send", TimeoutError), ("partial", TimeoutError)],
)
def test_transport_failure_disconnects_endpoint(failure, error):
    peer, sock = socket.socketpair()
    with peer, sock:
        endpoint = _Endpoint.__new__(_Endpoint)
        endpoint.lock = Lock()
        endpoint.closed = False
        endpoint.channel = _Channel(sock, ".", timeout_s=0.1)
        endpoint.resources = ExitStack()
        endpoint.resources.enter_context(sock)
        payload = b""
        if failure == "send":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            payload = bytes(1024 * 1024)
        else:
            peer.sendall(b"\x00\x00\x00\x08x")
        watchdog = Timer(3, peer.close)
        watchdog.start()
        try:
            with pytest.raises(error):
                endpoint.call("vision", payload)
            assert endpoint.channel is None
        finally:
            watchdog.cancel()


def test_consume_wraps_ipc_and_ec_load_failures(tmp_path, monkeypatch):
    class UncopyableSlot(torch.Tensor):
        def clone(self, *args, **kwargs):
            raise torch.OutOfMemoryError("no memory for window replay")

    packed, layout, rows = _pack_embeddings([torch.ones(2, 2)])
    descriptor = ({"dtype": "float32", "shape": tuple(packed.shape)}, layout, rows)
    slot = torch.empty(64, dtype=torch.uint8).as_subclass(UncopyableSlot)
    with pytest.raises(EncoderRequestError, match="Failed to copy"):
        _consume(None, tmp_path, descriptor, slot)

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    consumer = _connector(str(tmp_path), "ec_consumer")
    with pytest.raises(EncoderRequestError, match="Invalid MiniCPM-o EC key"):
        _consume(consumer, tmp_path, ("../escape", layout, rows))
    with pytest.raises(EncoderRequestError, match="Failed to read"):
        _consume(consumer, tmp_path, (uuid4().hex, layout, rows))


def test_encoder_reload_rejected_before_writing_parameters():
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )

    thinker = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    thinker.uses_encoder_engine = True
    thinker.llm = torch.nn.Linear(2, 2, bias=False)
    old = thinker.llm.weight.detach().clone()
    config = Mock(lora_config=None)
    config.model_config.model = "checkpoint-a"
    with pytest.raises(RuntimeError, match="separate encoder"):
        reload_weights(config, thinker, None, "checkpoint-b", True)
    assert config.model_config.model == "checkpoint-a"
    with torch.no_grad(), pytest.raises(RuntimeError, match="separate encoder"):
        reload_weights(config, thinker, [("llm.weight", torch.zeros_like(old))], None, False)
    torch.testing.assert_close(thinker.llm.weight, old)
    thinker.uses_encoder_engine = False
    with torch.no_grad():
        reload_weights(config, thinker, [("llm.weight", torch.zeros_like(old))], None, False)
    torch.testing.assert_close(thinker.llm.weight, torch.zeros_like(old))


def test_on_requests_finished_completes_local_cleanup_when_encoder_release_fails():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    released = []

    def failing_release(session_id):
        released.append(session_id)
        raise OSError("broken pipe")

    forget_handed = Mock()
    helper = SimpleNamespace(
        sessions={"s1": object(), "s2": object()},
        forget_handed_window_units=forget_handed,
        release_encoder_state=failing_release,
    )
    model._minicpmo45_duplex_data_plane_helper = helper
    model._minicpmo45_duplex_request_sessions = {"req-1": "s1", "req-2": "s2"}
    model._action_capture_producer = Mock()
    model._minicpmo45_force_listen_applied_segments = {("req-1", 0), ("req-keep", 0)}
    model._mrv2_duplex_sampler = Mock()
    model.model = Mock()

    model.on_requests_finished(["req-1", "req-2"])

    assert model._minicpmo45_duplex_request_sessions == {}
    assert helper.sessions == {}
    model._action_capture_producer.forget_sessions.assert_called_once_with({"s1", "s2"})
    assert model._minicpmo45_force_listen_applied_segments == {("req-keep", 0)}
    model._mrv2_duplex_sampler.forget_requests.assert_called_once_with(["req-1", "req-2"])
    model.model.on_requests_finished.assert_called_once_with(["req-1", "req-2"])
    assert set(released) == {"s1", "s2"}


@pytest.mark.parametrize("operation", ["reference", "vision"])
def test_failed_session_input_reports_request_error(operation):
    runtime = stage0_vision_runtime()
    state = _MiniCPMO45Stage0SessionState(session_id="a")
    fail = Mock(side_effect=EncoderRequestError("encoder failed"))
    audio = np.zeros(4, dtype=np.float32)
    if operation == "reference":
        runtime._decode_ref_audio_from_session_config = lambda _: audio
        runtime._stage_ref_audio_embeddings = fail
        runtime._prepare_session_context(state, {})
    else:
        runtime._stage_vision_embeddings = fail
    result = runtime._stage_prefill_embeddings_only(state, audio, video_frames=[object()], seq=1)
    assert result["request_error"] == "encoder failed"
    assert not result["is_buffering"]
    fail.assert_called_once()


@pytest.fixture
def early_vision(monkeypatch):
    runtime = ExternalEncoderRuntime.__new__(ExternalEncoderRuntime)
    runtime._vision_queue = []
    runtime._vision_queue_lock = Lock()
    runtime._vision_stream = MagicMock()
    runtime._vision_executor = Mock()
    runtime._vision_prefetch_chunk_size = lambda: 3
    runtime._prepare_vision_payload = list
    runtime._encode_frames = Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: "thinker")
    return runtime


def test_early_vision_batches_live_frames_and_merges_scheduled_misses(early_vision):
    runtime = early_vision
    released = Event()
    runtime._prepare_early_vision_payload(("stale",), released)
    early = runtime._prepare_early_vision_payload(("a", "b"), Event())
    overflow = runtime._prepare_early_vision_payload(("c",), Event())
    assert overflow == ["c"]
    runtime._vision_executor.submit.assert_called_once_with(runtime._encode_queued_frames)
    released.set()
    a, b = Mock(), Mock()
    runtime._encode_frames.side_effect = [[[a], [b]], [["C"]]]
    runtime._encode_queued_frames()
    assert runtime._encode_processed_vision_batch([early[1], *overflow, early[0]]) == [[b], ["C"], [a]]
    assert [call.args[0] for call in runtime._encode_frames.call_args_list] == [["a", "b"], ["c"]]
    runtime._vision_stream.synchronize.assert_not_called()
    assert runtime._vision_stream.record_event.return_value.wait.call_count == 2
    for block in (a, b):
        block.record_stream.assert_called_once_with("thinker")


def test_only_consumed_measured_frames_receive_fused_dispatch_time(early_vision, monkeypatch, tmp_path):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0

    runtime = early_vision
    runtime._early_vision_frames = {}
    runtime._early_vision_frames_lock = Lock()
    runtime._early_vision_slots = BoundedSemaphore(3)
    runtime._vision_prefetch_workers = 1
    appends = [
        {"duplex": dict(session_id=sid, epoch=1, seq=2, data_plane=True, payload={"video_frames": [sid]})}
        for sid in ("used", "unused", "off")
    ]
    for buffer in appends[:2]:
        buffer["duplex"]["perf_chunk"] = [1, 2]
    with ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(stage0, "_frame_preprocess_pool", lambda *args, **kwargs: pool)
        for buffer in appends:
            runtime.prefetch_vision_cpu(buffer)

    def encode(frames, *, early):
        assert early
        channel.call("vision", frames)
        return [[Mock()] for _ in frames]

    runtime._encode_frames.side_effect = encode
    local, peer = socket.socketpair()
    with local, peer:
        peer.settimeout(5)
        channel = _Channel(local, str(tmp_path))
        _send(peer, (True, (_pack_embeddings([None]), [[10, 20]])))
        runtime._encode_queued_frames()
        assert list(_receive(peer)) == ["vision", ["used", "unused", "off"], True]
        _send(peer, (True, _pack_embeddings([None])))
        channel.call("vision", [])
        assert list(_receive(peer)) == ["vision", []]
    for sid in ("used", "off"):
        prepared = runtime._take_early_vision_frames((sid, 1, 2), (sid,)).result()
        runtime._encode_processed_vision_batch(prepared)
    assert duplex_input_work(appends[0]).spans == {(10, 20)}
    assert not duplex_input_work(appends[1]).spans
    assert duplex_input_work(appends[2]) is None


def test_scheduler_claims_queued_vision_without_duplicate_encoding(early_vision):
    runtime = early_vision
    queued = runtime._prepare_early_vision_payload(("frame",), Event())
    runtime._encode_frames.return_value = [["block"]]
    assert runtime._encode_processed_vision_batch(queued) == [["block"]]
    runtime._encode_queued_frames()
    runtime._encode_frames.assert_called_once_with(["frame"])


@pytest.mark.parametrize("failure", [None, [["incomplete"]], EncoderRequestError("failed batch")])
def test_failed_early_vision_can_retry_separately(early_vision, failure):
    runtime = early_vision
    queued = runtime._prepare_early_vision_payload(("first", "second"), Event())
    runtime._encode_frames.side_effect = [failure, [["recovered"]]]
    runtime._encode_queued_frames()
    assert runtime._encode_processed_vision_batch(queued[:1]) == [["recovered"]]
    runtime._encode_frames.assert_called_with(["first"])


def test_early_vision_transport_failure_reaches_every_waiter(early_vision):
    runtime = early_vision
    queued = runtime._prepare_early_vision_payload(("first", "second"), Event())
    runtime._encode_frames.side_effect = BrokenPipeError("lost encoder")
    runtime._encode_queued_frames()
    for item in queued:
        assert item.result.done()
        with pytest.raises(BrokenPipeError, match="lost encoder"):
            runtime._encode_processed_vision_batch([item])
    runtime._encode_frames.assert_called_once()


def test_early_vision_reuses_running_cpu_work_only_for_matching_payload(early_vision):
    runtime = early_vision
    key = ("s", 1, 2)
    runtime._early_vision_frames_lock = Lock()
    work: Future[list[str] | None] = Future()
    assert work.set_running_or_notify_cancel()
    runtime._early_vision_frames = {key: (("a",), work, Event())}
    assert runtime._take_early_vision_frames(key, ("b",)) is None
    assert runtime._take_early_vision_frames(key, ("a",)) is work
    assert not runtime._early_vision_frames


def test_early_vision_keeps_cpu_frames_when_background_encoding_unavailable(early_vision):
    runtime = early_vision
    runtime._vision_executor.submit.side_effect = RuntimeError("shutdown")
    assert runtime._prepare_early_vision_payload(("a",), Event()) == ["a"]
    runtime._vision_executor = None
    assert runtime._prepare_early_vision_payload(("b",), Event()) == ["b"]
    assert not runtime._vision_queue


def test_early_vision_joins_in_flight_encoding_once(early_vision):
    runtime = early_vision
    started, finish = Event(), Event()
    block = Mock()

    def encode(frames, *, early):
        assert early
        started.set()
        assert finish.wait(5)
        return [[block]]

    runtime._encode_frames.side_effect = encode
    with ThreadPoolExecutor(max_workers=1) as pool:
        runtime._vision_executor = pool
        queued = runtime._prepare_early_vision_payload(("a",), Event())
        assert started.wait(5)
        assert queued[0].result.running()
        finish.set()
        assert runtime._encode_processed_vision_batch(queued) == [[block]]
    runtime._encode_frames.assert_called_once_with(["a"], early=True)


def test_thread_local_msgpack_codec_isolates_threads():
    main_codec = _thread_codec()
    assert _thread_codec() is main_codec
    with ThreadPoolExecutor(max_workers=2) as pool:
        other = pool.submit(_thread_codec).result(timeout=5)
    assert other[0] is not main_codec[0] and other[1] is not main_codec[1]


@pytest.mark.parametrize("use_host_stage", [False, True])
def test_pack_single_tensor_and_flat_multi_slice_vision_staging(use_host_stage):
    single = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    packed, _, rows = _pack_embeddings([single])
    assert packed is single and rows == [2]

    slot = torch.empty(128, dtype=torch.uint8)
    host_stage = torch.empty(128, dtype=torch.uint8) if use_host_stage else None
    a = torch.arange(6, dtype=torch.bfloat16).view(3, 2).T  # non-contiguous
    b = torch.arange(6, 12, dtype=torch.bfloat16).view(3, 2)
    empty = torch.empty((0, 2), dtype=torch.bfloat16)
    frames = [{"pixel_values": [[a, empty, b]], "tgt_sizes": [torch.tensor([[1, 2]])]}]
    desc = _stage_vision_inputs(frames, slot, host_stage=host_stage)
    assert desc is not None
    restored = _mapped_vision_inputs(desc, slot)
    torch.testing.assert_close(restored[0]["pixel_values"][0][0], a)
    assert restored[0]["pixel_values"][0][1].shape == (0, 2)
    torch.testing.assert_close(restored[0]["pixel_values"][0][2], b)


def test_ipc_slot_accept_omits_unused_server_stream(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_transport as enc

    @contextmanager
    def map_buffer(device, *, handle=None):
        yield torch.empty(16, dtype=torch.uint8), handle

    event_cls = Mock()
    event_cls.return_value.ipc_handle.return_value = b"server-ev"
    monkeypatch.setattr(enc, "_cuda_ipc_buffer", map_buffer)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=Mock(Event=event_cls)))
    with ExitStack() as resources:
        slot, reply = _IpcSlot.accept(resources, torch.device("cpu"), (b"mem", b"client-ev"))
        assert slot is not None and slot.stream is None and slot.host_stage is None
        assert reply == b"server-ev"
