# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner, scheduler_output
from tests.diffusion.models.vidu_s3.test_pipeline import _batch, _config_for
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3.interaction import ViduS3PromptInteractionHandler
from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, BODY_FRAMES, HEAD_AUDIO, ViduS3PagedHistory
from vllm_omni.diffusion.models.vidu_s3.weights import validate_export
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(("kind", "field"), [("mini", "gemm_backend"), ("refiner", "precision"), ("pro", "precision")])
def test_vidu_export_precision_fields(tmp_path, kind, field):
    precision = "w4a8" if kind == "pro" else "int8"
    config = {"task": "avatar", "gemm_backend": precision}
    manifest = {"task": "avatar", "kind": kind, field: precision, "shards": ["model.safetensors"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "export_manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "model.safetensors").touch()
    validate_export(tmp_path, "avatar", kind)
    manifest["gemm_backend"] = "bf16"
    (tmp_path / "export_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"expected avatar {kind} {precision} weights"):
        validate_export(tmp_path, "avatar", kind)


class _Codec:
    started = False

    def encode(self, pixels, *, image=False):
        frames = 1 if image else (pixels.size(2) - 1) // 4 + 1
        return torch.zeros(1, 48, frames, pixels.size(-2) // 16, pixels.size(-1) // 16)

    def decode_chunk(self, latents):
        count = 4 * latents.size(2) - (0 if self.started else 3)
        self.started = True
        return torch.zeros(1, 3, count, latents.size(-2) * 16, latents.size(-1) * 16)

    def reset_causal_state(self):
        self.started = False


@pytest.mark.parametrize(("task", "abort"), [("avatar", False), ("avatar", True), ("editing", False)])
def test_vidu_realtime_runner_owns_pages_and_causal_state(tmp_path, monkeypatch, task, abort):
    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)
    config = _config_for(tmp_path, f"{task}-mini")
    config.step_execution = True
    config.streaming_output = True
    with pytest.raises(ValueError, match="ARDiffusionEngine"):
        vidu.ViduS3Pipeline(od_config=config)
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vidu, "get_world_group", lambda: group)
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.ones(1, len(text.split()), 4) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )
    pipe.vae = _Codec()
    pipe.refiner = SimpleNamespace(
        reset=lambda: None,
        infer=lambda req: req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2),
    )
    chunks = []

    def infer(req, *, ar_kv):
        first = req.mode == "prefill"
        frames = BODY_FRAMES if task == "avatar" and not first else 1
        audio = (HEAD_AUDIO if first else BODY_AUDIO) if task == "avatar" else 0
        paged = ViduS3PagedHistory(ar_kv, frames, audio)
        for layer, history in enumerate(paged.layers):
            for key, value, *packed_audio in history:
                torch.testing.assert_close(value, -key)
                assert key[0, 0, 0].item() // 100 == layer
                if packed_audio:
                    ak, av = packed_audio
                    torch.testing.assert_close(av, -ak)
                    torch.testing.assert_close(ak[0], key[0] + 50)
        chunks.append(req)
        rows = [torch.full((frames, 32, 4), i * 100.0 + len(chunks)) for i in range(2)]
        layers = [
            (row, -row, (row[:1] + 50).expand(audio, -1, -1), -(row[:1] + 50).expand(audio, -1, -1))
            if audio
            else (row, -row)
            for row in rows
        ]
        paged.append(layers, sink_chunks=2 if audio else 1, window_chunks=5 if audio else 6)
        return torch.zeros(1, 48, frames, 1, 1)

    pipe.backbone = SimpleNamespace(infer=infer, reset=lambda: None)
    if task == "avatar":
        monkeypatch.setattr(vidu, "build_avatar_audio", lambda *_args, **_kwargs: torch.zeros(1, 65, 58))
        state = StepRequestState(
            request_id="req-1",
            prompt={
                "prompt": "speak",
                "multi_modal_data": {"image": Image.new("RGB", (16, 16)), "audio": (torch.ones(48_000), 48_000)},
            },
            sampling=OmniDiffusionSamplingParams(num_frames=25, extra_args={"backbone_resolution": "384"}),
        )
    else:
        req = _batch(
            tmp_path, task="editing", size=(16, 16), num_frames=3, extra_overrides={"backbone_resolution": "384"}
        )
        state = StepRequestState("req-1", req.sampling_params, req.prompts[0])
    runner = make_runner(pipe, step_execution=True)
    free_pages = runner.kv_cache.manager.block_pool.get_num_free_blocks()
    with pytest.raises(RuntimeError, match="session binding"):
        pipe.prepare_encode(state)

    def execute(self, _scheduled):
        if not state.chunk_index:
            pipe.prepare_encode(state)
            self.state_cache[state.request_id] = state
        pipe.prepare_next_chunk(state)
        pipe.denoise_step(InputBatch.make_batch([state]), states=[state])
        result = pipe.post_decode(state)
        return BatchRunnerOutput.from_list(
            [RunnerOutput(request_id=state.request_id, finished=result.finished, result=result)]
        )

    monkeypatch.setattr(DiffusionModelRunner, "execute_stepwise", execute)
    first = runner.execute_stepwise(scheduler_output()).get_request_output(state.request_id).result
    assert pipe._bound_ar_kv is None
    assert runner.kv_cache.manager.block_pool.get_num_free_blocks() < free_pages
    media = vidu.vidu_s3_post_process(first.output)["payload"]
    handler = ViduS3PromptInteractionHandler.from_pipeline(pipe)
    event = dict(event_id="prompt", received_at=1.0, payload={"prompt": "smile and wave"}, transition_chunks=2)
    if task == "avatar":
        assert media["video"].shape == (13, 32, 32, 3)
        assert media["audio"].shape == (26_000, 1)
        assert not media["audio"][:2000].any()
        assert media["audio"][2000:].all()
        handler.enqueue(state, **event)
        handler.apply_at_chunk_boundary(state, boundary_at=2.0)
    else:
        assert media["video"].shape == (1, 32, 32, 3)
        assert "audio" not in media
        with pytest.raises(ValueError, match="Editing does not support"):
            handler.enqueue(state, **event)
    if abort:
        runner.release_step_requests([state.request_id])
    else:
        last = runner.execute_stepwise(scheduler_output()).get_request_output(state.request_id).result
        assert last.finished
        payload = last.output["payload"]
        assert len(payload["video"]) == (12 if task == "avatar" else 2)
        if task == "avatar":
            assert len(payload["audio"]) == 24_000
            assert chunks[-1].prompt.size(-2) == 3
    assert runner.kv_cache.manager.block_pool.get_num_free_blocks() == free_pages
    assert pipe._active_session is None
    assert not pipe.vae.started


def test_vidu_paged_avatar_keeps_sink_and_exact_audio_spans():
    from tests.diffusion.ar_diffusion.test_segmented_kv import make_cache, make_state
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec

    pool = make_cache(segmented=ARDiffusionSegmentedKVSpec(16, 67, 3, 28, 1, 95))
    owner = make_state(pool)
    cache = owner.segmented("main")
    for index in range(7):
        n = 1 if index == 0 else 3
        a = HEAD_AUDIO if index == 0 else BODY_AUDIO
        history = ViduS3PagedHistory(cache, n, a)
        saved = [0, *range(max(1, index - 2), index)] if index else []
        for cached in history.layers:
            assert [int(key[0, 0, 0]) for key, *_ in cached] == saved
            assert [len(audio) for _, _, audio, _ in cached] == (
                [HEAD_AUDIO] + [BODY_AUDIO] * (len(saved) - 1) if saved else []
            )
        video = torch.full((n, 2, 4), float(index))
        audio = torch.full((a, 2, 4), float(index + 10))
        history.append([(video, -video, audio, -audio)] * 2, sink_chunks=1, window_chunks=2)
    owner.close()
    assert not pool._adapters
