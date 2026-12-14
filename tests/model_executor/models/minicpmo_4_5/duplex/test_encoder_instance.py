# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from multiprocessing import Pipe
from threading import RLock, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    EncoderConsumerRuntime,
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
def test_cuda_encoder_placement(
    monkeypatch, tmp_path, session_mode, tp_size, encoder_only, load_format, weights_file, expected_worker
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
        hf_config=MiniCPMOConfig(duplex_encoder_instance=True, init_audio=False),
        multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 0),
        session_mode=session_mode,
        enforce_eager=True,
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
    assert model.uses_encoder_worker is expected_worker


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
    reader, writer = Pipe(duplex=False)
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
    assert _stage_vision_inputs(frames, slot, None) is None
    assert (slot == 17).all()


def test_vision_call_after_close_never_writes_the_ipc_slot(monkeypatch):
    runtime = object.__new__(EncoderConsumerRuntime)
    runtime._lock = RLock()
    runtime._ipc_buffer = object()
    runtime._input_stream = object()
    stage = Mock(return_value=None)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance._stage_vision_inputs", stage
    )
    peer, channel = Pipe()
    with peer, channel:
        runtime._channel = channel
        channel.close()
        with pytest.raises(OSError, match="closed"):
            runtime._call("vision", [])
    stage.assert_not_called()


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
                raise RuntimeError("CUDA out of memory")
            count = (request.state.audio_past_key_values or 0) + 1
            request.state.audio_past_key_values = count
            outputs.append(torch.full((1, 2), float(count), dtype=torch.float32))
        return outputs

    encoder._stage_audio_embeddings_batch = encode
    parent, child = Pipe()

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

            fail_publish["flag"] = True
            _send(parent, ("audio", [("a", 1, {})]))
            ok, err = _receive(parent)
            assert ok is False and "tmpfs full" in err

            _send(parent, ("audio", [("a", 1, {})]))
            ok, desc = _receive(parent)
            assert ok is True
            torch.testing.assert_close(_consume(consumer, tmp_path, desc)[0], torch.full((1, 2), 3.0))

            _send(parent, ("release", "a"))
            _send(parent, ("audio", [("a", 1, {})]))
            ok, err = _receive(parent)
            assert ok is False and "KeyError" in err

            _send(parent, ("audio", [("b", 0, {})]))
            ok, desc = _receive(parent)
            assert ok is True
            torch.testing.assert_close(_consume(consumer, tmp_path, desc)[0], torch.full((1, 2), 1.0))
    finally:
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_release_encoder_state_is_one_way_and_best_effort():
    runtime = object.__new__(EncoderConsumerRuntime)
    runtime._lock = RLock()
    peer, channel = Pipe()
    with peer, channel:
        runtime._channel = channel
        runtime.release_encoder_state("sess-1")
        assert _receive(peer) == ["release", "sess-1"]
        assert not channel.poll(0)
        peer.close()
        runtime.release_encoder_state("sess-2")
        channel.close()
        runtime.release_encoder_state("sess-3")


def test_on_requests_finished_completes_local_cleanup_when_encoder_release_fails():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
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


def test_reply_timeout_and_eof_close_runtime():
    runtime = object.__new__(EncoderConsumerRuntime)
    runtime._lock = RLock()
    runtime._finalize = Mock()
    channel = Mock()
    channel.poll.return_value = False
    runtime._channel = channel
    with pytest.raises(TimeoutError, match="timed out"):
        runtime._reply()
    runtime._finalize.assert_called_once_with()

    runtime._finalize.reset_mock()
    peer, eof_channel = Pipe()
    with eof_channel:
        peer.close()
        runtime._channel = eof_channel
        with pytest.raises(EOFError):
            runtime._reply()
    runtime._finalize.assert_called_once_with()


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
