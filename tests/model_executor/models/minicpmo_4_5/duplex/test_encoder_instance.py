# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from multiprocessing import Pipe
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    EncoderConsumerRuntime,
    _connector,
    _consume,
    _cuda_ipc_buffer,
    _ProducerRuntime,
    _publish,
    _receive,
    _send,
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
