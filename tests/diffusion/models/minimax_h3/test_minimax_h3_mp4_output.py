# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import threading

import av
import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.mp4_output import resolve_h3_mp4_output
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
from vllm_omni.diffusion.utils import media_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"max_pending": True},
        {"transfer_slots": -1},
        {"max_pending_bytes": 0},
        {"single_chunk": 1},
        {"finish_overlap": "1"},
        {"unknown": 1},
    ],
)
def test_mp4_output_rejects_invalid_configuration(value):
    with pytest.raises(ValueError, match="video_mp4_output"):
        resolve_h3_mp4_output({"video_mp4_output": value}, max_pending=3)


def test_mp4_output_defaults_preserve_existing_call_argument():
    options = resolve_h3_mp4_output({}, max_pending=3)
    assert (options.max_pending, options.transfer_slots, options.max_pending_bytes) == (3, 2, 256 * 1024**2)
    assert not options.single_chunk
    assert not options.finish_overlap


class _Component(torch.nn.Module):
    chunk_value_range = (0.0, 1.0)
    decode_dtype = torch.float16

    def __init__(self, name, events, failure=None, owner=True):
        super().__init__()
        self.name = name
        self.events = events
        self.failure = failure
        self.active = False
        self.owns_chunk_output = owner

    @property
    def decoder_component(self):
        return self

    def load_to_device(self):
        self.active = True
        self.events.append(("load", self.name))

    def offload_to_cpu(self):
        self.events.append(("offload", self.name))
        self.active = False
        if self.failure == "offload" and self.name == "video":
            raise RuntimeError("offload failed")

    def decode_latent(self, latent):
        assert self.active
        return torch.zeros(1, 1, 8)

    def is_distributed_enabled(self):
        return False

    def decode_with_chunks(self, latent, *, on_chunk):
        assert self.active
        self.events.append(("decode", self.name))
        if self.failure == "decode":
            raise RuntimeError("decode failed")
        if self.owns_chunk_output:
            on_chunk(torch.zeros(1, 3, 2, 4, 6))


class _Session:
    def __init__(self, component, events, captured, failure=None, **kwargs):
        self.component = component
        self.events = events
        self.failure = failure
        self.frame_counts = []
        captured.update(kwargs)

    def start(self, **kwargs):
        self.events.append(("start", "session"))

    def push(self, chunk):
        assert self.component.active
        self.frame_counts.append(int(chunk.shape[2]))

    def begin_finish(self):
        self.events.append(("begin", self.component.active))

    def finish(self):
        self.events.append(("finish", self.component.active))
        if self.failure == "finish":
            raise RuntimeError("finish failed")
        return [b"mp4"] if self.frame_counts else []

    def abort(self):
        self.events.append(("abort", "session"))


class _SessionFactory:
    def __init__(self, component, events, captured, failure=None):
        self.component = component
        self.events = events
        self.captured = captured
        self.failure = failure

    def __call__(self, **kwargs):
        return _Session(self.component, self.events, self.captured, self.failure, **kwargs)


def _decode(vae, latent, *, session, frame_counts):
    vae.decode_with_chunks(latent, on_chunk=session.push)
    result = session.finish()
    frame_counts.extend(session.frame_counts)
    return result


@pytest.mark.parametrize("pipeline_type", [MiniMaxH3Pipeline, MiniMaxH3DecoderPipeline])
@pytest.mark.parametrize("overlap,owner", [(False, True), (True, True), (True, False)])
def test_h3_queue_options_and_finish_scope(monkeypatch, pipeline_type, overlap, owner):
    events: list[tuple[str, str | bool]] = []
    captured: dict[str, object] = {}
    counts: list[int] = []
    video = _Component("video", events, owner=owner)
    pipeline = object.__new__(pipeline_type)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = video
    pipeline.audio_vae = _Component("audio", events)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = OmniDiffusionConfig(
        enable_distributed_layerwise_offload=True,
        additional_config={
            "video_mp4_output": {
                "max_pending": 4,
                "transfer_slots": 4,
                "max_pending_bytes": 1024**2,
                "single_chunk": True,
                "finish_overlap": overlap,
            }
        },
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session", _SessionFactory(video, events, captured)
    )
    monkeypatch.setattr("vllm_omni.diffusion.utils.chunked_video.decode_to_mp4", _decode)
    result = pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=4, width=6, frame_counts=counts)
    assert result == (b"mp4" if owner else b"")
    assert counts == ([2] if owner else [])
    assert (captured["max_pending"], captured["transfer_slots"], captured["max_pending_bytes"]) == (4, 4, 1024**2)
    assert captured["single_chunk"]
    if overlap:
        assert events.index(("begin", True)) < events.index(("offload", "video")) < events.index(("finish", False))
    else:
        assert ("begin", True) not in events
        assert events.index(("finish", True)) < events.index(("offload", "video"))


@pytest.mark.parametrize("failure", ["decode", "offload", "finish"])
def test_h3_split_finish_aborts_on_failure(monkeypatch, failure):
    events: list[tuple[str, str | bool]] = []
    captured: dict[str, object] = {}
    video = _Component("video", events, failure=failure)
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = video
    pipeline.audio_vae = _Component("audio", events)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = OmniDiffusionConfig(
        enable_distributed_layerwise_offload=True, additional_config={"video_mp4_output": {"finish_overlap": True}}
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.utils.chunked_video.ChunkedVideoMP4Session",
        _SessionFactory(video, events, captured, failure),
    )
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=4, width=6)
    assert ("abort", "session") in events
    assert not video.active


def test_real_mux_worker_finishes_while_decoder_offload_waits(monkeypatch):
    offload_started = threading.Event()
    mux_finished = threading.Event()
    events: list[tuple[str, str | bool]] = []
    original_mux = media_utils.mux_av_video_audio_bytes

    def mux_during_offload(frames, **kwargs):
        assert offload_started.wait(timeout=5)
        result = original_mux(frames, **kwargs)
        mux_finished.set()
        return result

    class WaitingVideo(_Component):
        def offload_to_cpu(self):
            offload_started.set()
            assert mux_finished.wait(timeout=5), "mux worker could not finish during offload"
            super().offload_to_cpu()

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = WaitingVideo("video", events)
    pipeline.audio_vae = _Component("audio", events)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = OmniDiffusionConfig(
        enable_layerwise_offload=True,
        additional_config={"video_mp4_output": {"finish_overlap": True}},
    )
    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", mux_during_offload)
    result = pipeline.decode_to_mp4(torch.zeros(1), torch.zeros(1), height=4, width=6)
    assert offload_started.is_set() and mux_finished.is_set()
    assert not pipeline.video_vae.active
    with av.open(io.BytesIO(result)) as container:
        assert len(list(container.decode(video=0))) == 2
