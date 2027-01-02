# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Vidu S3 unit streaming: one held step-execution request, one chunk per unit."""

import io
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from vllm.config import CompilationConfig, DeviceConfig, VllmConfig
from vllm.ir.op import IrOp

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner
from tests.diffusion.models.vidu_s3.test_pipeline import _config_for
from tests.diffusion.models.vidu_s3.test_vidu_s3_ar_realtime import _Codec
from tests.diffusion.test_diffusion_step_pipeline import _make_vllm_config
from vllm_omni.diffusion.data import (
    STREAM_UNIT_CONDITION_KEY,
    STREAM_UNIT_PREPARED_KEY,
    DiffusionKVCacheMode,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3 import unit_stream
from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, BODY_FRAMES, HEAD_AUDIO, ViduS3PagedHistory
from vllm_omni.diffusion.models.vidu_s3.rollout import (
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionRequestStatus
from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.diffusion.stage_diffusion_client import OmniMsgpackDecoder, OmniMsgpackEncoder
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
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
    monkeypatch.setattr(vidu.current_omni_platform, "is_available", lambda: False)
    monkeypatch.setattr(vidu.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(vidu.current_omni_platform, "max_memory_allocated", lambda: 0)
    config = _config_for(tmp_path, f"{task}-mini")
    config.engine_backend = vidu.AR_ENGINE
    config.step_execution = config.streaming_output = True
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)
    monkeypatch.setattr(vidu, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setattr(unit_stream, "StreamingAvatarAudioEncoder", _AudioEncoder)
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
    codec.source_chunks = []

    def encode_chunk(pixels):
        codec.source_chunks.append(pixels)
        return torch.zeros(1, 48, 1, pixels.size(-2) // 16, pixels.size(-1) // 16)

    codec.encode_chunk = encode_chunk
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


class _Stage:
    """The engine's busy loop over the real step scheduler, AR runner and interaction coordinator."""

    def __init__(self, pipe) -> None:
        self.pipe = pipe
        self.runner = make_runner(pipe, step_execution=True)
        self.runner.vllm_config = _make_vllm_config()
        config = self.runner.od_config
        config.model_class_name = "ViduS3Pipeline"
        config.streaming_output = True
        config.kv_transfer_config = config.cfg_kv_collect_func = config.cache_backend = None
        config.diffusion_use_graph = config.enable_prompt_embed_cache = False
        config.prompt_embed_cache_size = 32
        config.diffusion_kv_mode = DiffusionKVCacheMode.DENSE_LEGACY
        config.parallel_config = SimpleNamespace(data_parallel_size=1, cfg_parallel_size=1, use_hsdp=False)
        config.diffusion_attention_schedule = None
        self.runner.cache_backend = self.runner.offload_backend = None
        self.runner.kv_transfer_manager = SimpleNamespace(
            receive_multi_kv_cache_distributed=lambda req, cfg_kv_collect_func=None, target_device=None: None
        )
        self.runner._interaction_coordinator = InteractionCoordinator.build(pipe, config)
        pipe._interaction_coordinator = self.runner._interaction_coordinator
        self.scheduler = StepScheduler()
        self.pages_after_head = 0
        self.scheduler.initialize(OmniDiffusionConfig(max_num_seqs=1, diffusion_attention_schedule=None))

    @property
    def free_pages(self) -> int:
        return self.runner.kv_cache.manager.block_pool.get_num_free_blocks()

    def open(self, request_id: str, prompt: str, unit: dict) -> None:
        self.scheduler.add_request(
            OmniDiffusionRequest(
                prompt={"prompt": prompt, "multi_modal_data": {UNIT_KEY: unit}},
                request_id=request_id,
                sampling_params=OmniDiffusionSamplingParams(
                    seed=0, num_inference_steps=1, extra_args={"backbone_resolution": "384"}
                ),
            )
        )

    def send(self, request_id: str, unit: dict, *, prompt: str | None = None) -> None:
        event: dict[str, object] = {"multi_modal_data": {UNIT_KEY: unit}}
        if prompt is not None:
            event["prompt"] = prompt
        message = OmniMsgpackDecoder().decode(OmniMsgpackEncoder().encode({"event_id": "unit", "event": event}))
        self.runner.submit_interaction(request_id, message)
        self.scheduler.notify_interaction(request_id)

    def wait_for_encoding(self) -> None:
        self.pipe._condition_executor.submit(lambda: None).result(timeout=5)

    def run(self) -> list[dict]:
        """Step until every request waits or ended; return the rendered payloads."""
        chunks: list[dict] = []
        while True:
            scheduled = self.scheduler.schedule()
            if scheduled.is_empty:
                return chunks
            output = self.runner.execute_stepwise(scheduled)
            self.scheduler.update_from_output(scheduled, output)
            for request_id in scheduled.scheduled_request_ids:
                result = output.get_request_output(request_id).result
                if result.error:
                    raise OmniClientError(result.error)
                assert not result.finished
                if STREAM_UNIT_PREPARED_KEY in (result.custom_output or {}):
                    if STREAM_UNIT_CONDITION_KEY in result.custom_output:
                        self.condition = result.custom_output[STREAM_UNIT_CONDITION_KEY]
                    continue
                self.metadata = result.output["metadata"]["vidu_s3"]
                chunks.append(vidu.vidu_s3_post_process(result.output)["payload"])

    def abort(self, request_id: str) -> None:
        self.scheduler.finish_requests(request_id, DiffusionRequestStatus.FINISHED_ABORTED)


SPEECH = np.full(24000, 0.5, dtype=np.float32)


def _speech_unit(**extra) -> dict:
    return {UNIT_AUDIO_KEY: SPEECH, **extra}


def test_avatar_request_waits_for_each_unit_and_has_no_planned_end(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    stage.open("s/epoch0", "a person talks", _speech_unit(**{UNIT_REFERENCES_KEY: [_png()]}))

    (first,) = stage.run()
    assert first["video"].shape == (13, 32, 32, 3)
    assert first["audio"].shape == (26000, 2)
    assert not first["audio"][:2000].any() and first["audio"][2000:].all()
    assert calls[0].mode == "prefill" and calls[0].audio_ref.size(-1) == HEAD_AUDIO
    assert calls[1].audio_ref.size(-1) == BODY_AUDIO
    assert stage.run() == []
    assert stage.scheduler.get_execution_wait_timeout(0.0) is None

    for index in range(1, 130):
        prompt = "a person smiles" if index == 64 else None
        stage.send("s/epoch0", _speech_unit(), prompt=prompt)
        (chunk,) = stage.run()
        assert chunk["video"].shape == (12, 32, 32, 3) and chunk["audio"].shape == (24000, 2)
        if index == 64:
            assert calls[-1].prompt is not None and calls[-1].prompt.size(-2) == 3
        else:
            assert calls[-1].prompt is None


def test_queued_units_render_in_order_without_waiting(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    stage.open("s/epoch0", "a person talks", _speech_unit(**{UNIT_REFERENCES_KEY: [_png()]}))
    stage.run()
    for level in (0.1, 0.2, 0.3):
        stage.send("s/epoch0", {UNIT_AUDIO_KEY: np.full(24000, level, dtype=np.float32)})
    chunks = stage.run()
    assert [round(float(chunk["audio"][0, 0]), 1) for chunk in chunks] == [0.1, 0.2, 0.3]


def test_aborting_a_held_request_frees_its_kv_and_the_next_one_starts(tmp_path, monkeypatch):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    free = stage.free_pages
    unit = _speech_unit(**{UNIT_REFERENCES_KEY: [_png()]})
    stage.open("s/epoch0", "a person talks", unit)
    stage.run()
    assert stage.free_pages < free and pipe._active_session == "s/epoch0"

    stage.abort("s/epoch0")
    stage.open("s/epoch1", "a person talks", unit)
    (chunk,) = stage.run()
    assert chunk["video"].shape[0] == 13
    assert pipe._active_session == "s/epoch1" and list(stage.runner.state_cache) == ["s/epoch1"]

    stage.abort("s/epoch1")
    stage.runner.execute_stepwise(stage.scheduler.schedule())
    assert stage.free_pages == free and pipe._active_session is None


@pytest.mark.parametrize(
    ("unit", "message"),
    [
        ({UNIT_AUDIO_KEY: np.zeros(16000, dtype=np.float32)}, "24000"),
        (_speech_unit(**{UNIT_REFERENCES_KEY: [_png()]}), "cannot carry a portrait"),
    ],
)
def test_a_bad_avatar_unit_ends_the_request(tmp_path, monkeypatch, unit, message):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    free = stage.free_pages
    stage.open("s/epoch0", "a person talks", _speech_unit(**{UNIT_REFERENCES_KEY: [_png()]}))
    stage.run()
    stage.send("s/epoch0", unit)
    with pytest.raises(OmniClientError, match=message):
        stage.run()
    assert stage.free_pages == free and pipe._active_session is None


def test_editing_units_take_one_then_four_frames_with_fixed_conditions(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "editing")
    stage = _Stage(pipe)
    frames = [_png((i * 20, 0, 0)) for i in range(4)]

    stage.open("s/epoch0", "a talk", {UNIT_VIDEO_FRAMES_KEY: frames[:1], UNIT_REFERENCES_KEY: [_png(), _png()]})
    with patch.object(unit_stream, "decode_images", wraps=unit_stream.decode_images) as decode:
        (first,) = stage.run()
    assert decode.call_count == 2
    assert first["video"].shape == (1, 32, 32, 3) and "audio" not in first
    assert calls[0].mode == "prefill" and len(calls[0].reference_latents) == 2

    stage.send("s/epoch0", {UNIT_VIDEO_FRAMES_KEY: frames})
    (second,) = stage.run()
    assert second["video"].shape == (4, 32, 32, 3)
    assert calls[-1].prompt is None and calls[-1].reference_latents == ()
    assert [chunk.size(2) for chunk in pipe.vae.source_chunks] == [1, 4]

    with pytest.raises(ValueError, match="mid-stream prompt updates"):
        stage.send("s/epoch0", {UNIT_VIDEO_FRAMES_KEY: frames}, prompt="make it snow")
    stage.send("s/epoch0", {UNIT_VIDEO_FRAMES_KEY: frames})
    (third,) = stage.run()
    assert third["video"].shape == (4, 32, 32, 3)
    assert calls[-1].prompt is None and calls[-1].reference_latents == ()

    stage.send("s/epoch0", {UNIT_VIDEO_FRAMES_KEY: frames, UNIT_REFERENCES_KEY: [_png()]})
    with pytest.raises(OmniClientError, match="references are fixed"):
        stage.run()


def test_avatar_prefill_before_speech_and_nonblocking_update(tmp_path, monkeypatch):
    from threading import Event

    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    stage.open("s", "hello", {"prepare": "hello", "revision": 1, UNIT_REFERENCES_KEY: [_png()]})
    assert stage.run() == []
    assert [req.mode for req in calls] == ["prefill"]
    ready = Event()

    def encode(text):
        assert ready.wait(5)
        if text == "fail":
            raise ValueError("bad prompt")
        return pipe._encode_text([text], None)

    monkeypatch.setattr(pipe, "_encode_update", encode)
    stage.send("s", {"prepare": "new words", "revision": 2})
    assert stage.run() == []
    stage.send("s", _speech_unit())
    (chunk,) = stage.run()
    assert chunk["video"].shape[0] == 13 and chunk["audio"].shape[0] == 26000
    assert calls[-1].prompt is None
    ready.set()
    stage.wait_for_encoding()
    stage.send("s", _speech_unit())
    stage.run()
    assert stage.metadata["updates"] == [{"type": "prompt.applied", "revision": 2, "chunk_seq": 1}]
    assert calls[-1].prompt is not None and calls[-1].prompt.shape[1] == 2
    stage.send("s", {"prepare": "fail", "revision": 3})
    assert not stage.run()
    stage.wait_for_encoding()
    stage.send("s", _speech_unit())
    stage.run()
    assert stage.metadata["updates"][0]["fallback_revision"] == 2
    assert calls[-1].prompt is None
    assert [req.mode for req in calls] == ["prefill", "decode", "decode", "decode"]
    stage.abort("s")


def test_new_portrait_and_superseded_prompts_before_first_speech(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    monkeypatch.setattr(pipe, "_encode_update", lambda text: pipe._encode_text([text], None))
    stage = _Stage(pipe)
    free = stage.free_pages
    stage.open("s", "a", {"prepare": "a", "revision": 1, UNIT_REFERENCES_KEY: [_png()]})
    assert not stage.run()
    after_head = stage.free_pages
    stage.send("s", {"prepare": "a", "revision": 2, UNIT_REFERENCES_KEY: [_png((0, 0, 0))]})
    stage.send("s", {"prepare": "old", "revision": 3})
    stage.send("s", {"prepare": "new prompt", "revision": 4})
    assert not stage.run() and stage.free_pages == after_head
    stage.wait_for_encoding()
    stage.send("s", _speech_unit())
    (first,) = stage.run()
    assert first["video"].shape[0] == 13
    assert [req.mode for req in calls] == ["prefill", "prefill", "decode"]
    assert stage.metadata["updates"] == [
        {"type": "reference.switched", "revision": 2, "chunk_seq": 0},
        {"type": "prompt.failed", "revision": 3, "reason": "superseded"},
        {"type": "prompt.applied", "revision": 4, "chunk_seq": 0},
    ]
    stage.abort("s")
    stage.runner.execute_stepwise(stage.scheduler.schedule())
    assert stage.free_pages == free and pipe._condition_executor is None


@pytest.fixture
def editing(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "editing")
    monkeypatch.setattr(pipe, "_encode_update", lambda text: pipe._encode_text([text], None))
    stage = _Stage(pipe)
    stage.open("s", "a", {UNIT_VIDEO_FRAMES_KEY: [_png()], UNIT_REFERENCES_KEY: [_png()]})
    stage.run()
    yield stage, calls
    stage.abort("s")


def test_editing_prepares_and_switches_without_an_extra_frame(editing):
    stage, calls = editing
    unit = {UNIT_VIDEO_FRAMES_KEY: [_png()]}
    after_head = stage.free_pages
    stage.send("s", {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4})
    stage.send("s", {"prepare": "a", "revision": 1, UNIT_REFERENCES_KEY: [_png()] * 2})
    stage.send("s", {"prepare": "make snow", "revision": 2, UNIT_REFERENCES_KEY: [_png()] * 2})
    (old,) = stage.run()
    assert old["video"].shape[0] == 4
    stage.wait_for_encoding()
    with patch("vllm_omni.diffusion.sched.step_scheduler.time", monotonic=lambda: time.monotonic() + 1):
        assert stage.run() == []
    assert stage.condition == {"ready": True, "revision": 2}
    stage.send("s", {**unit, "switch_revision": 2})
    (new,) = stage.run()
    assert stage.metadata["updates"] == [{"type": "editing.switched", "revision": 2, "chunk_seq": 2}]
    assert new["video"].shape[0] == 1 and stage.free_pages == after_head
    assert len(calls[-1].reference_latents) == 2
    assert calls[-1].prompt.shape[1] == 2
    stage.send("s", {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4})
    (next_chunk,) = stage.run()
    assert next_chunk["video"].shape[0] == 4
    assert [req.mode for req in calls] == ["prefill", "decode", "prefill", "decode"]


@pytest.fixture
def avatar(tmp_path, monkeypatch):
    """An Avatar rollout two chunks in, with every refiner request recorded."""
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    monkeypatch.setattr(pipe, "_encode_update", lambda text: pipe._encode_text([text], None))
    refined, refine = [], pipe.refiner.infer

    def record(req):
        refined.append(req)
        return refine(req)

    pipe.refiner.infer = record
    stage = _Stage(pipe)
    stage.open("s", "a person talks", {"prepare": "a person talks", "revision": 1, UNIT_REFERENCES_KEY: [_png()]})
    assert stage.run() == []
    stage.pages_after_head = stage.free_pages
    for _ in range(2):
        stage.send("s", _speech_unit())
        stage.run()
    yield stage, calls, refined
    stage.abort("s")


def test_avatar_kv_reset_restarts_the_history_and_keeps_the_timeline(avatar):
    stage, calls, refined = avatar
    assert stage.metadata["frame_start"] == 13 and stage.free_pages < stage.pages_after_head
    opening_head, portrait = calls[0], refined[0].reference_latent
    calls.clear()

    stage.send("s", {"prepare": "", "reset_kv": 2})
    assert stage.run() == []
    assert stage.free_pages == stage.pages_after_head
    stage.send("s", _speech_unit())
    (chunk,) = stage.run()

    assert stage.metadata["updates"] == [{"type": "kv.reset", "revision": 2, "chunk_seq": 2}]
    assert (stage.metadata["chunk_index"], stage.metadata["frame_start"]) == (2, 25)
    assert chunk["video"].shape[0] == 13 and chunk["audio"].shape == (26000, 2)
    assert not chunk["audio"][:2000].any() and chunk["audio"][2000:].all()
    assert [req.mode for req in calls] == ["prefill", "decode"]
    assert calls[0].cond_video_latent is opening_head.cond_video_latent and calls[0].prompt is opening_head.prompt
    assert refined[-1].latent_start == 0 and refined[-1].reference_latent is portrait

    stage.send("s", _speech_unit())
    (chunk,) = stage.run()
    assert chunk["video"].shape[0] == 12 and stage.metadata["frame_start"] == 38
    assert "updates" not in stage.metadata


def test_avatar_kv_reset_does_not_drop_a_prompt_that_is_still_encoding(avatar):
    stage, calls, _ = avatar
    stage.send("s", {"prepare": "new words", "revision": 2})
    stage.send("s", {"prepare": "", "reset_kv": 3})
    assert stage.run() == []
    assert calls[-1].prompt.size(-2) == 3
    stage.wait_for_encoding()
    stage.send("s", _speech_unit())
    stage.run()
    assert [update["type"] for update in stage.metadata["updates"]] == ["kv.reset", "prompt.applied"]
    assert calls[-1].prompt.size(-2) == 2

    stage.send("s", {"prepare": "", "reset_kv": 4})
    stage.run()
    assert calls[-1].mode == "prefill" and calls[-1].prompt.size(-2) == 2


def test_avatar_reference_update_switches_the_portrait_and_keeps_the_frame_size(avatar, mocker):
    stage, calls, refined = avatar
    encode = mocker.spy(stage.pipe.vae, "encode")
    tall = Image.new("RGB", (32, 128), (0, 0, 0))
    tall.paste((255, 255, 255), (0, 44, 32, 84))
    buffer = io.BytesIO()
    tall.save(buffer, format="PNG")

    stage.send("s", {"prepare": "a person talks", "revision": 2, UNIT_REFERENCES_KEY: [buffer.getvalue()]})
    assert stage.run() == []
    encoded = [call.args[0] for call in encode.call_args_list]
    assert [tuple(pixels.shape[-2:]) for pixels in encoded] == [(16, 16), (32, 32)]
    assert all((pixels > 0.99).all() for pixels in encoded)
    assert stage.condition == {"revision": 2, "ready": True}
    assert stage.free_pages == stage.pages_after_head and calls[-1].mode == "prefill"

    stage.send("s", _speech_unit())
    (chunk,) = stage.run()
    assert chunk["video"].shape == (13, 32, 32, 3) and stage.metadata["frame_start"] == 25
    assert stage.metadata["updates"] == [{"type": "reference.switched", "revision": 2, "chunk_seq": 2}]

    switched = refined[-1].reference_latent
    stage.send("s", {"prepare": "", "reset_kv": 3})
    stage.send("s", _speech_unit())
    stage.run()
    assert refined[-1].reference_latent is switched


@pytest.mark.parametrize("oversized", [False, True], ids=["unreadable", "oversized"])
def test_avatar_reference_update_that_fails_leaves_the_rollout_running(avatar, monkeypatch, oversized):
    stage, calls, _ = avatar
    pages, submitted = stage.free_pages, len(calls)
    portrait = _png() if oversized else b"not an image"
    with monkeypatch.context() as limit:
        if oversized:
            limit.setattr(Image, "MAX_IMAGE_PIXELS", 16)
        stage.send("s", {"prepare": "a person talks", "revision": 2, UNIT_REFERENCES_KEY: [portrait]})
        assert stage.run() == []
    assert stage.condition == {"revision": 2, "ready": False, "reason": "reference_encoding_failed"}
    assert (stage.free_pages, len(calls)) == (pages, submitted)
    stage.send("s", _speech_unit())
    (chunk,) = stage.run()
    assert chunk["video"].shape[0] == 12
    assert len(calls) == submitted + 1 and calls[-1].mode == "decode"
    assert stage.metadata["updates"] == [
        {
            "type": "reference.failed",
            "revision": 2,
            "fallback_revision": 1,
            "reason": "reference_encoding_failed",
        }
    ]


def test_avatar_prompt_and_portrait_fall_back_to_their_own_revision(avatar):
    stage, _, _ = avatar
    stage.send("s", {"prepare": "new words", "revision": 2})
    stage.run()
    stage.wait_for_encoding()
    stage.send("s", _speech_unit())
    stage.run()
    assert stage.metadata["updates"][0]["type"] == "prompt.applied"
    stage.send("s", {"prepare": "new words", "revision": 3, UNIT_REFERENCES_KEY: [b"not an image"]})
    stage.send("s", _speech_unit())
    stage.run()
    (update,) = stage.metadata["updates"]
    assert (update["type"], update["fallback_revision"]) == ("reference.failed", 1)


def test_editing_kv_reset_opens_on_one_frame_with_the_same_conditions(editing):
    stage, calls = editing
    head, body = {UNIT_VIDEO_FRAMES_KEY: [_png()]}, {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4}
    after_head = stage.free_pages
    stage.send("s", body)
    stage.run()
    stage.send("s", {**head, "reset_kv": 1})
    (chunk,) = stage.run()
    assert chunk["video"].shape[0] == 1 and stage.free_pages == after_head
    assert (stage.metadata["chunk_index"], stage.metadata["frame_start"]) == (2, 5)
    assert stage.metadata["updates"] == [{"type": "kv.reset", "revision": 1, "chunk_seq": 2}]
    assert calls[-1].mode == "prefill" and calls[-1].prompt is calls[0].prompt
    assert calls[-1].reference_latents is calls[0].reference_latents

    stage.send("s", {"prepare": "make it snow", "revision": 2})
    stage.run()
    stage.wait_for_encoding()
    with patch("vllm_omni.diffusion.sched.step_scheduler.time", monotonic=lambda: time.monotonic() + 1):
        stage.run()
    stage.send("s", {**head, "reset_kv": 3, "switch_revision": 2})
    stage.run()
    assert {update["type"] for update in stage.metadata["updates"]} == {"editing.switched", "kv.reset"}
    assert calls[-1].prompt.size(-2) == 3


def test_editing_rejects_a_four_frame_head(tmp_path, monkeypatch):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "editing")
    stage = _Stage(pipe)
    stage.open("s/epoch0", "a talk", {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4, UNIT_REFERENCES_KEY: [_png()]})
    with pytest.raises(OmniClientError, match="opens with one"):
        stage.run()


def test_a_planned_rollout_refuses_units_and_never_waits(tmp_path, monkeypatch):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    stage = _Stage(pipe)
    state = StepRequestState("planned", OmniDiffusionSamplingParams(), {"prompt": "x"})
    stage.runner.state_cache["planned"] = state
    with pytest.raises(ValueError, match="opened with one"):
        stage.send("planned", _speech_unit())
    assert pipe.ar_diffusion_step_wait(state) is None


def test_unit_audio_runs_the_dac_on_the_pipeline_device(tmp_path, monkeypatch):
    """A CPU-resident DAC moves to the GPU for a unit, as it does for an offline request."""
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    moves = []

    class Dac:
        device = cpu

        def to(self, device):
            moves.append(device)

        def parameters(self):
            return [torch.zeros(4)]

        def buffers(self):
            return []

    pipe.audio_vae = Dac()
    monkeypatch.setattr(pipe, "device", gpu)
    monkeypatch.setattr(vidu.current_omni_platform, "get_free_memory", lambda device: 1 << 40)
    seen = []

    def stop_after_encode(group, encode, *, client_error):
        del group, client_error
        with pytest.raises(RuntimeError, match="stop"):
            encode()
        raise OmniClientError("done")

    class Encoder(_AudioEncoder):
        def encode_head(self, device):
            seen.append((pipe.audio_vae.device, device))
            raise RuntimeError("stop")

    monkeypatch.setattr(unit_stream, "StreamingAvatarAudioEncoder", Encoder)
    monkeypatch.setattr(unit_stream, "run_on_rank_zero", stop_after_encode)
    stream = unit_stream.ViduS3UnitRollout(canvas=(16, 16), backbone_side=16)
    with pytest.raises(OmniClientError, match="done"):
        pipe._encode_unit_audio(_speech_unit(), stream, True, None)
    assert seen == [(gpu, gpu)]
    assert moves == [gpu, cpu] and pipe.audio_vae.device == cpu


def test_streaming_audio_encoder_keeps_its_tails_when_a_chunk_fails():
    """A chunk that runs out of memory is encoded again from the same tails."""
    fail = [False]

    def encode(wave):
        return wave[:, :1, ::960].expand(-1, 64, -1)[..., : round(wave.shape[-1] / 960)]

    def speech(wave):
        if fail[0]:
            raise torch.OutOfMemoryError("wav2vec")
        return torch.zeros(1, round(wave.shape[-1] / 960), 768)

    cpu = torch.device("cpu")
    encoder = unit_stream.StreamingAvatarAudioEncoder(SimpleNamespace(downsampling_ratio=960, encode=encode), speech)
    encoder.encode_head(cpu)
    encoder.encode_chunk(torch.full((1, 1, 24000), 0.1), cpu)
    dac_tail, w2v_tail = encoder._dac_tail, encoder._w2v_tail
    fail[0] = True
    with pytest.raises(torch.OutOfMemoryError):
        encoder.encode_chunk(torch.full((1, 1, 24000), 0.2), cpu)
    assert encoder._dac_tail is dac_tail and encoder._w2v_tail is w2v_tail


def test_streaming_audio_encoder_keeps_the_token_grid_and_a_bounded_tail():
    dac_inputs, speech_inputs = [], []

    def encode(wave):
        dac_inputs.append(wave)
        return wave[:, :1, ::960].expand(-1, 64, -1)[..., : round(wave.shape[-1] / 960)]

    def speech(wave):
        speech_inputs.append(wave)
        return torch.zeros(1, round(wave.shape[-1] / 960), 768)

    cpu = torch.device("cpu")
    encoder = unit_stream.StreamingAvatarAudioEncoder(SimpleNamespace(downsampling_ratio=960, encode=encode), speech)
    encoder.encode_head(cpu)
    for index in range(5):
        audio_ref, speech_cond, stereo = encoder.encode_chunk(torch.full((1, 1, 24000), index / 10), cpu)
        assert audio_ref.shape == (1, 64, BODY_AUDIO) and (audio_ref == torch.tensor(index / 10)).all()
        assert speech_cond.shape == (1, 768, BODY_AUDIO) and stereo.shape == (2, 24000)
    assert [wave.shape[-1] for wave in dac_inputs] == [8000, 24000, 28800, 28800, 28800, 28800]
    assert max(wave.shape[-1] for wave in speech_inputs) == 72000


def test_avatar_prompt_lru(tmp_path, monkeypatch):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "avatar")
    encoded = []

    def encode(text):
        encoded.append(text)
        return pipe._encode_text([text], None)

    monkeypatch.setattr(pipe, "_encode_update", encode)
    stage = _Stage(pipe)
    stage.open("s", "a", {"prepare": "a", "revision": 1, UNIT_REFERENCES_KEY: [_png()]})
    stage.run()
    for revision, text in enumerate("bcdaeb", 2):
        stage.send("s", {"prepare": text, "revision": revision})
        stage.run()
        stage.wait_for_encoding()
        stage.send("s", _speech_unit())
        stage.run()
        assert stage.metadata["updates"][0]["revision"] == revision
    assert encoded == list("bcdeb")
    stage.abort("s")


def test_editing_slow_or_failed_prepare_keeps_decoding(tmp_path, monkeypatch):
    from threading import Event

    pipe, calls = _pipeline(tmp_path, monkeypatch, "editing")
    ready = Event()

    def fail(text):
        assert ready.wait(5)
        raise ValueError("bad prompt")

    monkeypatch.setattr(pipe, "_encode_update", fail)
    stage = _Stage(pipe)
    stage.open("s", "a", {UNIT_VIDEO_FRAMES_KEY: [_png()], UNIT_REFERENCES_KEY: [_png()]})
    stage.run()
    stage.send("s", {"prepare": "replacement", "revision": 1})
    body = {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4}
    stage.send("s", body)
    assert len(stage.run()) == 1
    assert not hasattr(stage, "condition")
    ready.set()
    stage.wait_for_encoding()
    stage.send("s", body)
    assert len(stage.run()) == 1
    assert stage.condition == {"revision": 1, "ready": False, "reason": "prompt_encoding_failed"}
    assert stage.metadata["updates"][0]["type"] == "editing.failed"
    assert [req.mode for req in calls] == ["prefill", "decode", "decode"]
    stage.abort("s")


def test_editing_invalid_replacement_preserves_active_history(editing):
    stage, calls = editing
    stage.send("s", {"prepare": "b", "revision": 1, UNIT_REFERENCES_KEY: [b"invalid"]})
    assert stage.run() == []
    assert stage.condition == {"revision": 1, "ready": False, "reason": "reference_encoding_failed"}
    stage.send("s", {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4})
    assert len(stage.run()) == 1
    assert stage.metadata["updates"][0]["reason"] == "reference_encoding_failed"
    assert [req.mode for req in calls] == ["prefill", "decode"]


@pytest.mark.parametrize("task", ["avatar", "editing"])
def test_sharded_prepare_keeps_decoding_when_the_prompt_cannot_be_tokenized(tmp_path, monkeypatch, task):
    pipe, _ = _pipeline(tmp_path, monkeypatch, task)
    pipe.text_encoder_sharded = True
    pipe.text_encoder = lambda **_: pytest.fail("no rank may enter the sharded encoder")

    def tokenizer(*_args, **_kwargs):
        raise ValueError("bad prompt")

    pipe.tokenizer = tokenizer
    if task == "avatar":
        opening, body = _speech_unit(**{UNIT_REFERENCES_KEY: [_png()]}), _speech_unit()
    else:
        opening = {UNIT_VIDEO_FRAMES_KEY: [_png()], UNIT_REFERENCES_KEY: [_png()]}
        body = {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4}
    stage = _Stage(pipe)
    stage.open("s", "a", opening)
    stage.run()
    active = stage.runner.state_cache["s"].extra["vidu_s3"].prompt_embeds

    stage.send("s", {"prepare": "replacement", "revision": 1})
    assert stage.run() == []
    stage.send("s", body)
    assert len(stage.run()) == 1
    assert stage.metadata["updates"] == [
        {
            "type": "prompt.failed" if task == "avatar" else "editing.failed",
            "revision": 1,
            "fallback_revision": 0,
            "reason": "prompt_encoding_failed",
        }
    ]
    assert stage.runner.state_cache["s"].extra["vidu_s3"].prompt_embeds is active
    stage.abort("s")


def test_sharded_prepare_propagates_a_failed_forward(tmp_path, monkeypatch):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "editing")
    pipe.text_encoder_sharded = True
    pipe.tokenizer = lambda *_args, **_kwargs: {
        "input_ids": torch.ones(1, 2, dtype=torch.long),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
    }

    class FailingEncoder(torch.nn.Linear):
        def forward(self, input_ids, attention_mask):
            raise RuntimeError("collective failed")

    pipe.text_encoder = FailingEncoder(1, 1)
    stage = _Stage(pipe)
    stage.open("s", "a", {UNIT_VIDEO_FRAMES_KEY: [_png()], UNIT_REFERENCES_KEY: [_png()]})
    stage.run()
    stage.send("s", {"prepare": "replacement", "revision": 1})
    with pytest.raises(RuntimeError, match="collective failed"):
        stage.run()


@pytest.mark.parametrize("rank", [0, 1])
def test_every_rank_gets_the_tokenizer_verdict_of_rank_zero(tmp_path, monkeypatch, rank):
    pipe, _ = _pipeline(tmp_path, monkeypatch, "editing")
    tokenized = []

    def tokenizer(prompts, **_kwargs):
        tokenized.append(prompts)
        raise ValueError("bad prompt")

    pipe.tokenizer = tokenizer
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        broadcast_object=lambda value, src: (False, None),
    )
    assert pipe._encode_sharded_update("text", group) is False
    assert tokenized == ([["text"]] if rank == 0 else [])


@pytest.mark.parametrize("sharded", [False, True])
def test_opening_and_update_encode_the_same_prompt_alike(tmp_path, monkeypatch, sharded):
    """The text encoder dispatches its vLLM ops with one priority wherever a prompt is encoded."""
    op = IrOp.registry["rotary_embedding"]
    monkeypatch.setattr(op, "_priority_impls", [])
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"), compilation_config=CompilationConfig())
    priorities = vllm_config.kernel_config.ir_op_priority
    monkeypatch.setattr(priorities, "_iter_op_priorities", lambda: iter([(op, ["native"])]))
    if not sharded:
        priorities.set_default()

    class PriorityEncoder(torch.nn.Linear):
        def forward(self, input_ids, attention_mask):
            return torch.full((*input_ids.shape, 4), float(len(op.get_priority())))

    pipe, _ = _pipeline(tmp_path, monkeypatch, "editing")
    monkeypatch.setattr(pipe, "_encode_text", vidu.ViduS3Pipeline._encode_text.__get__(pipe))
    pipe.text_encoder_sharded = sharded
    pipe.text_encoder = PriorityEncoder(1, 1)
    pipe.tokenizer = lambda prompts, **_kwargs: {
        "input_ids": torch.ones(len(prompts), 2, dtype=torch.long),
        "attention_mask": torch.ones(len(prompts), 2, dtype=torch.long),
    }
    stage = _Stage(pipe)
    stage.runner.vllm_config = vllm_config
    stage.open("s", "same prompt", {UNIT_VIDEO_FRAMES_KEY: [_png()], UNIT_REFERENCES_KEY: [_png()]})
    stage.run()
    opening = stage.runner.state_cache["s"].extra["vidu_s3"].prompt_embeds[0]
    stage.send("s", {"prepare": "same prompt", "revision": 1})
    stage.run()
    if not sharded:
        stage.wait_for_encoding()
        stage.send("s", {UNIT_VIDEO_FRAMES_KEY: [_png()] * 4})
        stage.run()
    stage.send("s", {UNIT_VIDEO_FRAMES_KEY: [_png()], "switch_revision": 1})
    stage.run()
    update = stage.runner.state_cache["s"].extra["vidu_s3"].prompt_embeds[0]

    assert update is not opening
    assert torch.equal(update, opening) and torch.all(opening == 1)
    stage.abort("s")
