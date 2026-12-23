# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore, Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.core.sched.duplex_stage_work import duplex_input_work
from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.transport import (
    EncoderChannel as _Channel,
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
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_client import ExternalEncoderRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import _ProducerRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_inputs import _mapped_vision_inputs, vision_inputs
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    _MiniCPMO45Stage0SessionState,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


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


@pytest.mark.parametrize(
    "pixels",
    [[torch.ones(9)], [torch.ones(1), torch.ones(1, dtype=torch.bfloat16)], []],
)
def test_ineligible_vision_inputs_leave_ipc_slot_untouched(pixels):
    slot = torch.full((32,), 17, dtype=torch.uint8)
    frames = [{"pixel_values": [pixels], "tgt_sizes": []}]
    assert stage_tensors(vision_inputs(frames).tensors, slot) is None
    assert (slot == 17).all()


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
    audio: np.ndarray = np.zeros(4, dtype=np.float32)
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
    inputs = vision_inputs(frames)
    desc = stage_tensors(inputs.tensors, slot, host_stage=host_stage)
    assert desc is not None
    restored = _mapped_vision_inputs((*desc, *inputs.metadata), slot)
    torch.testing.assert_close(restored[0]["pixel_values"][0][0], a)
    assert restored[0]["pixel_values"][0][1].shape == (0, 2)
    torch.testing.assert_close(restored[0]["pixel_values"][0][2], b)
