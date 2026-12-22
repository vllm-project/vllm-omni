# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading
from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RATE = 16000
SOUNDTRACK = torch.linspace(-1, 1, 3 * RATE).repeat(2, 1)
STANDALONE = torch.linspace(1, -1, 2 * RATE).repeat(2, 1)


class FakeAudioVAE:
    def __init__(self, events: list, *, fail: int = 0, error: type[Exception] = RuntimeError) -> None:
        self.events = events
        self.fail = fail
        self.error = error
        self.threads: list[int] = []
        self.decode_only = False

    def encode_waveform(self, waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, int]:
        self.events.append(("encode", waveform.shape[-1]))
        self.threads.append(threading.get_ident())
        if self.fail:
            self.fail -= 1
            raise self.error("audio WVAE failed")
        return torch.full((100, 32), float(waveform.sum()) + sample_rate), 100


class FakeVideoVAE:
    def encode_video(self, frames):
        return torch.full((4, 96), float(frames.sum())), (1, 2, 2)

    def is_distributed_enabled(self) -> bool:
        return False


class FrameJob:
    def __init__(self, events: list) -> None:
        self.events = events

    def result(self) -> torch.Tensor:
        self.events.append("frames")
        return torch.zeros(124, 64, 64, 3, dtype=torch.uint8)

    def cancel(self) -> None:
        pass


def _prepare(monkeypatch, events, *, frames=True, standalone=True, reference_audio=None, broken_soundtrack=False):
    def reference(path, has_audio):
        item = {"original_path": path, "prepared_path": path, "input_has_audio": has_audio}
        if frames:
            item.update(prepared_path=None, frames=FrameJob(events))
        return item

    def load_frames(path):
        events.append("frames")
        return np.zeros((124, 64, 64, 3), dtype=np.uint8)

    def load_audio(path, **kwargs):
        if path == "broken.mp4":
            raise RuntimeError("soundtrack decode failed")
        return SOUNDTRACK, RATE

    if broken_soundtrack:
        references = [reference("broken.mp4", True), reference("ref.mp4", True)]
    else:
        references = [reference("ref.mp4", True), reference("ref.mp4", False)]
    monkeypatch.setattr(processing, "prepare_reference_videos", lambda *args, **kwargs: references)
    monkeypatch.setattr(processing, "load_video_frames", load_frames)
    monkeypatch.setattr(processing, "load_video_audio", load_audio)
    media = {"video": ["ref.mp4", "ref.mp4"], **({"audio": (STANDALONE, RATE)} if standalone else {})}
    return processing.prepare_encoder_inputs(
        {"prompt": "reference", "multi_modal_data": media},
        OmniDiffusionSamplingParams(height=64, width=64, extra_args={"task": "ref2va", "duration": 4.4}),
        reference_audio=reference_audio,
    )


def _encode(media, audio_vae, staged, reference_audio=None):
    @contextmanager
    def scope(component):
        staged.append(component)
        yield

    return processing.encode_media(
        media,
        video_vae=FakeVideoVAE(),
        audio_vae=audio_vae,
        emit_conditioning=True,
        component_scope=scope,
        reference_audio=reference_audio,
    )


@pytest.mark.parametrize(
    ("frames", "standalone", "fail", "error", "codec_encodes"),
    [
        (True, True, 0, RuntimeError, [2 * RATE]),
        (True, False, 0, RuntimeError, []),
        (True, True, 1, RuntimeError, [3 * RATE, 2 * RATE]),
        (True, True, 1, ValueError, [3 * RATE, 2 * RATE]),
        (False, True, 0, RuntimeError, [3 * RATE, 2 * RATE]),
    ],
    ids=["soundtrack_early", "all_early", "early_failure", "early_value_error", "prepared_video"],
)
def test_soundtracks_are_encoded_while_the_frames_decode(monkeypatch, frames, standalone, fail, error, codec_encodes):
    events: list = []
    vae = FakeAudioVAE(events, fail=fail, error=error)
    encodings = processing.ReferenceAudioEncodings(vae)
    prepared = _prepare(monkeypatch, events, frames=frames, standalone=standalone, reference_audio=encodings)
    assert events == ([("encode", 3 * RATE)] if frames else []) + ["frames", "frames"]
    assert vae.threads == [threading.get_ident()] * (1 if frames else 0)

    del events[:]
    staged: list = []
    early = _encode(prepared.media, vae, staged, encodings)
    assert events == [("encode", samples) for samples in codec_encodes]
    assert (vae in staged) == bool(codec_encodes)
    serial = _encode(_prepare(monkeypatch, [], standalone=standalone).media, FakeAudioVAE([]), [])
    for field in fields(serial):
        expected, actual = getattr(serial, field.name), getattr(early, field.name)
        assert torch.equal(actual, expected) if isinstance(expected, torch.Tensor) else actual == expected, field.name


def test_a_failed_soundtrack_decode_fails_where_it_does_without_the_early_encode(monkeypatch):
    serial_events: list = []
    with pytest.raises(RuntimeError, match="soundtrack decode failed"):
        _prepare(monkeypatch, serial_events, broken_soundtrack=True)
    events: list = []
    encodings = processing.ReferenceAudioEncodings(FakeAudioVAE(events))
    with pytest.raises(RuntimeError, match="soundtrack decode failed"):
        _prepare(monkeypatch, events, broken_soundtrack=True, reference_audio=encodings)
    assert serial_events == ["frames"]
    assert events == [("encode", 3 * RATE), *serial_events]


def test_other_early_encode_errors_propagate(monkeypatch):
    events: list = []
    encodings = processing.ReferenceAudioEncodings(FakeAudioVAE(events, fail=1, error=TypeError))
    with pytest.raises(TypeError, match="audio WVAE failed"):
        _prepare(monkeypatch, events, reference_audio=encodings)
    assert events == [("encode", 3 * RATE)]


def _media_pipeline(audio_vae):
    pipeline = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = FakeVideoVAE()
    pipeline.audio_vae = audio_vae
    pipeline._component_on_device = lambda component: nullcontext()
    return pipeline


def test_an_audio_value_error_stays_a_client_error_with_the_early_encode(monkeypatch):
    for early in (False, True):
        pipeline = _media_pipeline(FakeAudioVAE([], fail=2, error=ValueError))
        encodings = processing.ReferenceAudioEncodings(pipeline.audio_vae) if early else None
        prepared = _prepare(monkeypatch, [], standalone=False, reference_audio=encodings)
        with pytest.raises(OmniClientError, match="audio WVAE failed"):
            pipeline._encode_local_media(prepared.media, reference_audio=encodings)
        assert pipeline.audio_vae.fail == 2 - 1 - early


def test_the_local_media_encode_reuses_the_early_rows(monkeypatch):
    events: list = []
    pipeline = _media_pipeline(FakeAudioVAE(events))
    encodings = processing.ReferenceAudioEncodings(pipeline.audio_vae)
    prepared = _prepare(monkeypatch, events, standalone=False, reference_audio=encodings)
    del events[:]
    pipeline._encode_local_media(prepared.media, reference_audio=encodings)
    assert events == []


def test_an_audio_edit_stages_the_audio_vae_after_every_soundtrack_was_encoded_early(monkeypatch):
    events: list = []
    vae = FakeAudioVAE(events)
    encodings = processing.ReferenceAudioEncodings(vae)
    media = _prepare(monkeypatch, events, standalone=False, reference_audio=encodings).media
    del events[:]

    def stop(rows, source_audio_t, *, target_audio_t):
        raise RuntimeError("stop after the audio edit encode")

    monkeypatch.setattr(processing, "_fit_audio_edit_rows", stop)
    staged: list = []
    with pytest.raises(RuntimeError, match="stop after the audio edit encode"):
        _encode(replace(media, audio_edit=(STANDALONE, RATE)), vae, staged, encodings)
    assert vae in staged
    assert events == [("encode", 2 * RATE)]


def test_take_hands_out_rows_once_and_only_for_the_encoded_waveform():
    waveform = torch.linspace(-1, 1, 64).view(2, 32)
    encodings = processing.ReferenceAudioEncodings(FakeAudioVAE([]))
    encodings.encode([(waveform, RATE)])
    for other, rate in (
        (waveform + 1, RATE),
        (waveform, 2 * RATE),
        (waveform.double(), RATE),
        (waveform.t().contiguous().t(), RATE),
    ):
        assert encodings.take(other, rate) is None
    rows, length = encodings.take(waveform.clone(), RATE)
    assert torch.equal(rows, torch.full((100, 32), float(waveform.sum()) + RATE)) and length == 100
    assert encodings.take(waveform, RATE) is None


@pytest.mark.parametrize(("decode_only", "encoded"), [(False, True), (False, False), (True, False)])
def test_rank0_hands_early_rows_to_the_media_encode(monkeypatch, mocker, decode_only, encoded):
    pipeline = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline._fasth3 = None
    pipeline.supported_tasks = ("ref2va",)
    pipeline.od_config = OmniDiffusionConfig()
    pipeline.audio_vae = FakeAudioVAE([])
    pipeline.audio_vae.decode_only = decode_only
    scope = mocker.spy(pipeline, "_audio_encoding_component_on_device")
    prepare = pipeline_module.prepare_encoder_inputs
    seen = {}

    def prepare_early(*args, reference_audio=None, **kwargs):
        seen["prepare"] = reference_audio
        if encoded:
            reference_audio.encode([(SOUNDTRACK, RATE)])
        return prepare(*args, **kwargs)

    def encode_local_media(media, **kwargs):
        seen["media"] = kwargs
        raise RuntimeError("stop after the media encode")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", prepare_early)
    text = (torch.zeros(2, 4), torch.ones(2, dtype=torch.long))
    monkeypatch.setattr(pipeline, "encode_prompt", lambda prepared: text)
    monkeypatch.setattr(pipeline, "_encode_local_media", encode_local_media)
    sampling = OmniDiffusionSamplingParams(height=64, width=64, seed=42, extra_args={"task": "ref2va", "duration": 4.4})
    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    with pytest.raises(RuntimeError, match="stop after the media encode"):
        pipeline._prepare_local_conditioning(prompt, sampling, request_context={})
    if encoded:
        scope.assert_called_once_with(pipeline.audio_vae)
    assert (seen["prepare"] is None) == decode_only
    assert seen["media"] == {"reference_audio": seen["prepare"]}
