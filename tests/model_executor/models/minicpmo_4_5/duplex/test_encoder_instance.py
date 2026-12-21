# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from contextlib import contextmanager
from select import select
from threading import Event, Lock, Thread, Timer
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from transformers import BatchFeature

from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    EncoderConsumerRuntime,
    StreamEncoderRuntime,
    _Channel,
    _connector,
    _consume,
    _cuda_ipc_buffer,
    _ec_temp_dir,
    _ProducerRuntime,
    _publish,
    _receive,
    _send,
    _serve_loop,
    _stage_vision_inputs,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    EncoderRequestError,
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize(
    ("session_mode", "tp_size", "encoder_only", "load_format", "weights_file", "expected_worker"),
    [
        ("duplex", 1, False, "auto", "model.safetensors.index.json", True),
        ("duplex", 1, False, "safetensors", "model.safetensors", True),
        ("duplex", 1, False, "dummy", "model.safetensors", False),
        ("duplex", 1, False, "pt", "model.safetensors", False),
        ("duplex", 1, False, "auto", "pytorch_model.bin", False),
        ("duplex", 1, True, "auto", "model.safetensors", False),
        ("duplex", 2, False, "auto", "model.safetensors", False),
        ("turn", 1, False, "auto", "model.safetensors", False),
    ],
)
@pytest.mark.parametrize("placement", [True, "stream"])
def test_cuda_encoder_placement(
    monkeypatch, tmp_path, session_mode, tp_size, encoder_only, load_format, weights_file, expected_worker, placement
):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
        MiniCPMOConfig,
    )
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(MiniCPMO45OmniLLMForConditionalGeneration, "_init_language_model", lambda *args: None)
    (tmp_path / weights_file).touch()
    model_config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=MiniCPMOConfig(duplex_encoder_instance=placement, vision_cuda_graph=True, init_audio=False),
        multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 0),
        session_mode=session_mode,
        enforce_eager=False,
    )
    model = MiniCPMO45OmniLLMForConditionalGeneration(
        vllm_config=SimpleNamespace(
            model_config=model_config,
            load_config=SimpleNamespace(load_format=load_format),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            additional_config={},
        ),
        encoder_only=encoder_only,
    )
    assert model.uses_encoder_worker is (expected_worker and placement is True)
    assert model.uses_encoder_stream is (
        placement == "stream" and not encoder_only and session_mode == "duplex" and tp_size == 1
    )
    assert model.vision_cuda_graph is (not model.uses_encoder_stream)
    if model.uses_encoder_stream:
        assert model.vision_packed_encode
        with pytest.raises(RuntimeError, match="restart"):
            model.validate_weight_reload()


@pytest.mark.parametrize("ipc_buffer", [None, torch.empty(8, dtype=torch.uint8)])
def test_ec_round_trip_preserves_frame_and_request_boundaries(tmp_path, monkeypatch, ipc_buffer):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = _connector(str(tmp_path), "ec_producer")
    consumer = _connector(str(tmp_path), "ec_consumer")
    audio = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
    video = torch.ones(64, 8, dtype=torch.bfloat16)
    output = ([video, video + 1], [None, audio, audio[:0]])
    descriptor = _publish(producer, output, ipc_buffer)
    assert producer.has_cache_item(descriptor[0])
    reader, writer = socket.socketpair()
    with reader, writer:
        _send(writer, descriptor)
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


@pytest.mark.parametrize(
    "pixels",
    [[torch.ones(9)], [torch.ones(1), torch.ones(1, dtype=torch.bfloat16)], []],
)
def test_ineligible_vision_inputs_leave_ipc_slot_untouched(pixels):
    slot = torch.full((32,), 17, dtype=torch.uint8)
    frames = [{"pixel_values": [pixels], "tgt_sizes": []}]
    assert _stage_vision_inputs(frames, slot) is None
    assert (slot == 17).all()


def test_vision_call_after_close_never_writes_the_ipc_slot(monkeypatch):
    runtime = object.__new__(EncoderConsumerRuntime)
    stage = Mock(return_value=None)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance._stage_vision_inputs", stage
    )
    peer, channel = socket.socketpair()
    with peer, channel:
        runtime._main = _Channel(channel, ".")
        runtime.device = "cpu"
        runtime._main.slot = Mock()
        runtime._finalize = Mock()
        channel.close()
        with pytest.raises(OSError, match="closed"):
            runtime._call("vision", [])
    stage.assert_not_called()


@contextmanager
def _serve_encoder(encoder, producer):
    parent, child = socket.socketpair()

    def run_server():
        with child:
            try:
                _serve_loop(child, encoder, producer, "cpu")
            except EOFError:
                pass

    thread = Thread(target=run_server, daemon=True)
    thread.start()
    try:
        with parent:
            yield parent
    finally:
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_serve_loop_survives_request_errors_and_one_way_release(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = _connector(str(tmp_path), "ec_producer")
    consumer = _connector(str(tmp_path), "ec_consumer")
    encoder = object.__new__(_ProducerRuntime)
    encoder.sessions = {}
    fail_publish = {"flag": False}
    orig_save = producer.save_caches

    def maybe_fail_save(*args, **kwargs):
        if fail_publish["flag"]:
            fail_publish["flag"] = False
            raise OSError("tmpfs full")
        return orig_save(*args, **kwargs)

    producer.save_caches = maybe_fail_save

    def encode(requests):
        outputs = []
        for request in requests:
            if request.batch_feature.get("oom"):
                raise torch.OutOfMemoryError("CUDA out of memory")
            count = (request.state.audio_past_key_values or 0) + 1
            request.state.audio_past_key_values = count
            outputs.append(torch.full((1, 2), float(count), dtype=torch.float32))
        return outputs

    encoder._stage_audio_embeddings_batch = encode
    with _serve_encoder(encoder, producer) as parent:
        _send(parent, ("audio", [("a", 0, {})]))
        ok, desc = _receive(parent)
        assert ok is True
        torch.testing.assert_close(_consume(consumer, tmp_path, desc)[0], torch.full((1, 2), 1.0))

        _send(parent, ("audio", [("unknown", 1, {})]))
        ok, err = _receive(parent)
        assert ok is False and "KeyError" in err

        _send(parent, ("bogus", None))
        ok, err = _receive(parent)
        assert ok is False and "ValueError" in err

        _send(parent, ("audio", [("a", 1, {"oom": True})]))
        ok, err = _receive(parent)
        assert ok is False and "CUDA out of memory" in err

        assert "a" not in encoder.sessions
        fail_publish["flag"] = True
        _send(parent, ("audio", [("a", 0, {})]))
        ok, err = _receive(parent)
        assert ok is False and "tmpfs full" in err

        _send(parent, ("audio", [("a", 1, {})]))
        ok, err = _receive(parent)
        assert ok is False and "KeyError" in err

        _send(parent, ("audio", [("a", 0, {})]))
        ok, desc = _receive(parent)
        assert ok is True
        torch.testing.assert_close(_consume(consumer, tmp_path, desc)[0], torch.full((1, 2), 1.0))

        _send(parent, ("release", "a"))
        _send(parent, ("audio", [("a", 1, {})]))
        ok, err = _receive(parent)
        assert ok is False and "KeyError" in err

        _send(parent, ("audio", [("b", 0, {})]))
        ok, desc = _receive(parent)
        assert ok is True
        torch.testing.assert_close(_consume(consumer, tmp_path, desc)[0], torch.full((1, 2), 1.0))


def test_release_encoder_state_is_one_way_and_best_effort():
    runtime = object.__new__(EncoderConsumerRuntime)
    peer, channel = socket.socketpair()
    with peer, channel:
        runtime._main = _Channel(channel, ".")
        runtime.device = "cpu"
        runtime._finalize = Mock(side_effect=channel.close)
        runtime.release_encoder_state("sess-1")
        assert _receive(peer) == ["release", "sess-1"]
        assert not select([channel], [], [], 0)[0]
        peer.close()
        runtime.release_encoder_state("sess-2")
        runtime._finalize.assert_called_once_with()
        runtime.release_encoder_state("sess-3")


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


@pytest.mark.parametrize(
    ("failure", "error"),
    [("send", TimeoutError), ("partial", TimeoutError), ("disconnect", BrokenPipeError), ("eof", EOFError)],
)
def test_transport_failure_closes_runtime(monkeypatch, failure, error):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_instance

    monkeypatch.setattr(encoder_instance, "_RPC_TIMEOUT_S", 0.1)
    runtime = object.__new__(EncoderConsumerRuntime)
    peer, channel = socket.socketpair()
    with peer, channel:
        runtime._main = _Channel(channel, ".")
        runtime.device = "cpu"
        runtime._finalize = Mock(side_effect=channel.close)
        payload = b""
        if failure == "send":
            channel.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            payload = bytes(1024 * 1024)
        elif failure == "partial":
            peer.sendall(b"\x00\x00\x00\x08x")
        elif failure == "disconnect":
            peer.close()
        else:
            peer.shutdown(socket.SHUT_WR)
        watchdog = Timer(3, peer.close)
        watchdog.start()
        try:
            with pytest.raises(error):
                runtime._call("vision", payload)
            runtime.release_encoder_state("a")
            runtime._finalize.assert_called_once_with()
        finally:
            watchdog.cancel()


def test_ec_temp_dir_falls_back_when_dev_shm_unavailable(tmp_path, monkeypatch):
    import tempfile

    orig = tempfile.TemporaryDirectory

    def fake_tempdir(*, prefix="", dir=None):
        if dir == "/dev/shm":
            raise FileNotFoundError("/dev/shm")
        return orig(prefix=prefix, dir=str(tmp_path))

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fake_tempdir)
    with _ec_temp_dir() as directory:
        assert directory.startswith(str(tmp_path))


def test_failed_ec_save_removes_partial_file(tmp_path, monkeypatch):
    producer = _connector(str(tmp_path), "ec_producer")

    def fail_save(tensors, filename):
        with open(filename, "wb") as file:
            file.write(b"partial")
        raise OSError("tmpfs full")

    monkeypatch.setattr("safetensors.torch.save_file", fail_save)
    with pytest.raises(OSError, match="tmpfs full"):
        _publish(producer, [torch.ones(1, 2)])
    assert list(tmp_path.iterdir()) == []


def test_encoder_reload_rejected_before_writing_parameters():
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )

    thinker = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    thinker.uses_encoder_worker = True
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
    thinker.uses_encoder_worker = False
    with torch.no_grad():
        reload_weights(config, thinker, [("llm.weight", torch.zeros_like(old))], None, False)
    torch.testing.assert_close(thinker.llm.weight, torch.zeros_like(old))


@pytest.mark.parametrize("failure", ["save", "load", "load_oom", "ipc_oom"])
def test_failed_encoder_transfer_spares_chat_and_unrelated_sessions(tmp_path, monkeypatch, failure):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_instance
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = _connector(str(tmp_path), "ec_producer")
    encoder = object.__new__(_ProducerRuntime)
    encoder.sessions = {}

    def encode(requests):
        for req in requests:
            req.state.audio_past_key_values = (req.state.audio_past_key_values or 0) + 1
        return [torch.full((1, 2), float(req.state.audio_past_key_values)) for req in requests]

    encoder._stage_audio_embeddings_batch = encode
    runtime = object.__new__(EncoderConsumerRuntime)
    runtime.__dict__.update(vars(stage0_vision_runtime()))
    runtime._batch_audio = True

    runtime.processor.process_audio_streaming = lambda audio, **kwargs: BatchFeature(
        {"audio_features": torch.zeros(1, 80, 4), "audio_feature_lens": [torch.tensor([4])]}
    )
    runtime._prefetched_vision = {}
    runtime.sessions = {key: _MiniCPMO45Stage0SessionState(session_id=key) for key in ("a", "b", "c")}
    runtime._decode_audio_payload = lambda payload: np.zeros(4, dtype=np.float32)
    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = "llm"
    model._minicpmo45_duplex_data_plane_helper = runtime
    model.model = runtime.stage_model
    model.thinker = SimpleNamespace(uses_encoder_worker=True)
    encoder.device = "cpu"
    encoder.thinker = Mock()
    chat = (torch.arange(12, dtype=torch.bfloat16).view(3, 4), torch.ones(1, 4, dtype=torch.bfloat16))
    encoder.thinker.get_multimodal_embeddings.return_value = chat
    with _serve_encoder(encoder, producer) as parent:
        runtime._main = _Channel(parent, str(tmp_path))
        audio = np.zeros(4, dtype=np.float32)
        healthy = runtime.sessions["c"]
        assert runtime._stage_prefill_embeddings_only(healthy, audio, seq=1)["success"]
        infos = [
            {"req_id": key, "duplex": {"data_plane": True, "session_id": key, "seq": 1, "payload": {}}}
            for key in ("a", "b")
        ]
        with monkeypatch.context() as patch:
            if failure == "ipc_oom":

                class UncopyableSlot(torch.Tensor):
                    def clone(self, *args, **kwargs):
                        raise torch.OutOfMemoryError("no memory for window replay")

                buffer = torch.empty(64, dtype=torch.uint8)
                slot = MagicMock(buffer=buffer.as_subclass(UncopyableSlot))
                patch.setattr(runtime._main, "slot", slot)
                patch.setattr(torch.accelerator, "current_stream", Mock())
                patch.setattr(
                    encoder_instance,
                    "_publish",
                    lambda connector, output, _: _publish(connector, output, buffer if connector is producer else None),
                )
            elif failure == "save":
                patch.setattr(producer, "save_caches", Mock(side_effect=OSError("tmpfs full")))
            else:
                error = torch.OutOfMemoryError if failure == "load_oom" else OSError
                patch.setattr(runtime._main.consumer, "start_load_caches", Mock(side_effect=error("failed read")))
            model._preprocess_batch_mrv2(req_infos=infos, device=torch.device("cpu"))
            torch.testing.assert_close(model.embed_multimodal(pixel_values=torch.zeros(2, 3)), chat)
        for info in infos:
            _, _, updates = model.preprocess(torch.ones(2, dtype=torch.long), torch.zeros(2, 2), **info)
            assert updates["request_error"]
            assert updates["duplex"]["success"] is False
            assert updates["duplex"]["is_buffering"] is False
            assert runtime._stage_prefill_embeddings_only(runtime.sessions[info["req_id"]], audio, seq=2)[
                "request_error"
            ]
        assert not list(tmp_path.iterdir())
        model.on_requests_finished(["a", "b"])
        assert set(runtime.sessions) == {"c"}
        assert runtime._stage_prefill_embeddings_only(healthy, audio, seq=2)["success"]
        assert set(encoder.sessions) == {"c"}
        assert encoder.sessions["c"].audio_past_key_values == 2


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
    runtime = EncoderConsumerRuntime.__new__(EncoderConsumerRuntime)
    runtime._vision_queue = []
    runtime._vision_queue_lock = Lock()
    runtime._vision_lock = Lock()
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
    from concurrent.futures import Future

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
    from concurrent.futures import ThreadPoolExecutor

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


def test_foreground_audio_and_release_do_not_wait_for_vision_reply(tmp_path):
    """Hold the speculative socket open while the foreground channel makes progress."""
    from concurrent.futures import ThreadPoolExecutor

    runtime = object.__new__(EncoderConsumerRuntime)
    runtime.device = "cpu"
    parent, child = socket.socketpair()
    early, peer = socket.socketpair()
    runtime._main = _Channel(parent, str(tmp_path))
    runtime._early = _Channel(early, str(tmp_path))
    with ThreadPoolExecutor(2) as pool, parent, child, early, peer:
        child.settimeout(5)
        peer.settimeout(5)
        work = pool.submit(runtime._call, "vision", [], early=True)
        try:
            assert _receive(peer) == ["vision", []]
            audio = pool.submit(runtime._call, "audio", [])
            assert _receive(child) == ["audio", []]
            _send(child, (True, _publish(None, [None])))
            assert audio.result(timeout=5) == [None]
            runtime.release_encoder_state("finished")
            assert _receive(child) == ["release", "finished"]
            assert not work.done()
        finally:
            _send(peer, (True, _publish(None, [None])))
        assert work.result(timeout=5) == [None]


def test_scheduled_work_takes_priority_over_queued_prefetch():
    from contextlib import suppress

    calls = []

    def dispatch(operation, payload):
        calls.append(operation)
        return [None]

    main, child = socket.socketpair()
    early, peer = socket.socketpair()
    with main, child, early, peer:
        _send(early, ("vision", []))
        _send(main, ("audio", []))
        main.settimeout(5)
        early.settimeout(5)

        def serve():
            with suppress(EOFError):
                _serve_loop(child, Mock(dispatch=dispatch), None, "cpu", peer)

        thread = Thread(target=serve, daemon=True)
        thread.start()
        assert _receive(main)[0] and _receive(early)[0]
        main.shutdown(socket.SHUT_RDWR)
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert calls == ["audio", "vision"]


def test_ipc_event_unavailable_releases_allocation(monkeypatch):
    from contextlib import ExitStack

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_instance as enc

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
        assert enc._IpcSlot.open(resources, torch.device("cuda"), exchange) is None
        assert released.is_set()
    exchange.assert_not_called()


def test_stream_encoder_without_prefetch_uses_local_vision(monkeypatch):
    runtime = StreamEncoderRuntime.__new__(StreamEncoderRuntime)
    runtime._vision_executor = None
    runtime._vision_lock = Lock()
    local = Mock(return_value=[["block"]])
    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_encode_processed_vision_batch", local)
    assert runtime._encode_processed_vision_batch(["frame"]) == [["block"]]
    local.assert_called_once_with(runtime, ["frame"])
