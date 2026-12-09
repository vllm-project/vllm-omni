# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Vidu S3 duplex ticks: request-mode AR-Diffusion requests that render one chunk each."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner
from tests.diffusion.models.vidu_s3.test_pipeline import _config_for
from tests.diffusion.models.vidu_s3.test_vidu_s3_ar_realtime import _Codec
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, BODY_FRAMES, HEAD_AUDIO, ViduS3PagedHistory
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _png(color=(80, 120, 160)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buffer, format="PNG")
    return buffer.getvalue()


class _AudioEncoder:
    def __init__(self, *_args):
        self.chunks = 0

    def encode_head(self, device):
        return torch.zeros(1, 64, HEAD_AUDIO), torch.zeros(1, 768, HEAD_AUDIO)

    def encode_chunk(self, wave, device):
        self.chunks += 1
        stereo = wave[0].expand(2, -1).clone()
        return torch.full((1, 64, BODY_AUDIO), float(self.chunks)), torch.zeros(1, 768, BODY_AUDIO), stereo


def _pipeline(tmp_path, monkeypatch, task):
    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)
    config = _config_for(tmp_path, f"{task}-mini")
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)
    assert pipe.tick_mode and pipe.realtime
    monkeypatch.setattr(vidu, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setattr(vidu, "StreamingAvatarAudioEncoder", _AudioEncoder)
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.ones(1, len(text.split()), 4) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )
    codec = _Codec()
    codec.encode_chunk = lambda pixels: torch.zeros(1, 48, 1, pixels.size(-2) // 16, pixels.size(-1) // 16)
    pipe.vae = codec
    pipe.audio_vae = pipe.speech_encoder = object()
    pipe.refiner = SimpleNamespace(
        reset=lambda: None,
        infer=lambda req: req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2),
    )
    calls = []

    def infer(req, *, ar_kv):
        first = req.mode == "prefill"
        frames = BODY_FRAMES if task == "avatar" and not first else 1
        audio = (HEAD_AUDIO if first else BODY_AUDIO) if task == "avatar" else 0
        paged = ViduS3PagedHistory(ar_kv, frames, audio)
        calls.append(req)
        rows = [torch.full((frames, 32, 4), float(len(calls))) for _ in range(2)]
        layers = [
            (row, -row, (row[:1] + 50).expand(audio, -1, -1), -(row[:1] + 50).expand(audio, -1, -1))
            if audio
            else (row, -row)
            for row in rows
        ]
        paged.append(layers, sink_chunks=2 if audio else 1, window_chunks=5 if audio else 6)
        return torch.zeros(1, 48, frames, 1, 1)

    pipe.backbone = SimpleNamespace(infer=infer, reset=lambda: None)
    monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
    return pipe, calls


def _run(runner, pipe, tick: ARDiffusionTickRequest, media: dict):
    request = OmniDiffusionRequest(
        prompt={"prompt": tick.prompt, "multi_modal_data": media},
        request_id=tick.request_id,
        sampling_params=OmniDiffusionSamplingParams(
            seed=0, extra_args={**tick.to_extra_args(), "backbone_resolution": "384"}
        ),
    )
    output = runner.execute_model(request)
    if output.error:
        raise OmniClientError(output.error)
    return vidu.vidu_s3_post_process(output.output)["payload"]


@pytest.fixture
def request_mode(monkeypatch):
    def forward(self, req, kv_prefetch_job=None, diffusion_kv_metadata=None):
        try:
            return self.pipeline.forward(DiffusionRequestBatch(requests=[req]))
        except OmniClientError as exc:
            return vidu.DiffusionOutput(error=str(exc))

    monkeypatch.setattr(DiffusionModelRunner, "execute_model", forward)


def _tick(index: int, *, prompt="a person talks", session="s/epoch0") -> ARDiffusionTickRequest:
    return ARDiffusionTickRequest(
        session_id=session, request_id=f"unit{index}", chunk_index=index, prompt=prompt, reset=index == 0
    )


def test_avatar_ticks_render_chunks_past_the_planned_length(tmp_path, monkeypatch, request_mode):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    runner = make_runner(pipe)
    speech = (np.full(24000, 0.5, dtype=np.float32), 48000)

    first = _run(runner, pipe, _tick(0), {"audio": speech, vidu.TICK_REFERENCES_KEY: [_png()]})
    assert first["video"].shape == (13, 32, 32, 3)
    assert first["audio"].shape == (26000, 2)
    assert not first["audio"][:2000].any() and first["audio"][2000:].all()
    assert calls[0].mode == "prefill" and calls[0].audio_ref.size(-1) == HEAD_AUDIO
    assert calls[1].audio_ref.size(-1) == BODY_AUDIO

    # Far past 1441 frames: a duplex session has no planned end.
    for index in range(1, 130):
        if index >= 64:
            prompt = "a person smiles"
        else:
            prompt = "a person talks"
        chunk = _run(runner, pipe, _tick(index, prompt=prompt), {"audio": speech})
        assert chunk["video"].shape == (12, 32, 32, 3) and chunk["audio"].shape == (24000, 2)
        if index == 64:
            assert calls[-1].prompt is not None and calls[-1].prompt.size(-2) == 3
        elif index > 1:
            assert calls[-1].prompt is None
    assert pipe._tick_sessions["s/epoch0"].next_chunk == 130

    with pytest.raises(OmniClientError, match="portrait is fixed"):
        _run(runner, pipe, _tick(130), {"audio": speech, vidu.TICK_REFERENCES_KEY: [_png()]})
    # A failed tick ends the rollout; the session has to start over.
    assert not pipe._tick_sessions
    with pytest.raises(OmniClientError, match="out of order"):
        _run(runner, pipe, _tick(131), {"audio": speech})


def test_a_new_epoch_replaces_the_previous_rollout(tmp_path, monkeypatch, request_mode):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    runner = make_runner(pipe)
    speech = (np.zeros(24000, dtype=np.float32), 48000)
    _run(runner, pipe, _tick(0), {"audio": speech, vidu.TICK_REFERENCES_KEY: [_png()]})
    _run(runner, pipe, _tick(1), {"audio": speech})
    _run(runner, pipe, _tick(0, session="s/epoch1"), {"audio": speech, vidu.TICK_REFERENCES_KEY: [_png()]})
    assert list(pipe._tick_sessions) == ["s/epoch1"]
    assert pipe._active_session == "s/epoch1"
    runner.close_session("s/epoch1")
    assert not pipe._tick_sessions and pipe._active_session is None


def test_avatar_tick_needs_exact_half_second(tmp_path, monkeypatch, request_mode):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    runner = make_runner(pipe)
    with pytest.raises(OmniClientError, match="24000"):
        _run(
            runner,
            pipe,
            _tick(0),
            {"audio": (np.zeros(16000, dtype=np.float32), 48000), vidu.TICK_REFERENCES_KEY: [_png()]},
        )


def test_editing_ticks_consume_one_then_four_frames_and_swap_references(tmp_path, monkeypatch, request_mode):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "editing")
    runner = make_runner(pipe)
    frames = [_png((i * 20, 0, 0)) for i in range(4)]

    first = _run(
        runner, pipe, _tick(0), {vidu.TICK_VIDEO_FRAMES_KEY: frames, vidu.TICK_REFERENCES_KEY: [_png(), _png()]}
    )
    assert first["video"].shape == (1, 32, 32, 3) and "audio" not in first
    assert calls[0].mode == "prefill" and len(calls[0].reference_latents) == 2
    session = pipe._tick_sessions["s/epoch0"]
    assert len(session.source_frames) == 3  # the head took one frame

    second = _run(runner, pipe, _tick(1), {vidu.TICK_VIDEO_FRAMES_KEY: frames})
    assert second["video"].shape == (4, 32, 32, 3)
    assert calls[-1].prompt is None and calls[-1].reference_latents == ()
    assert len(session.source_frames) == 3

    _run(runner, pipe, _tick(2), {vidu.TICK_VIDEO_FRAMES_KEY: frames, vidu.TICK_REFERENCES_KEY: [_png()]})
    assert len(calls[-1].reference_latents) == 1
    _run(runner, pipe, _tick(3, prompt="make it snow"), {vidu.TICK_VIDEO_FRAMES_KEY: frames})
    assert calls[-1].prompt is not None and calls[-1].prompt.size(-2) == 3


def test_tick_mode_refuses_requests_without_a_tick(tmp_path, monkeypatch, request_mode):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    batch = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt={"prompt": "x"}, request_id="r", sampling_params=OmniDiffusionSamplingParams(seed=0)
            )
        ]
    )
    with pytest.raises(OmniClientError, match="ticks only"):
        pipe.forward(batch)
