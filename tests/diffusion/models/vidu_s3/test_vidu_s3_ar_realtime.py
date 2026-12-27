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


@pytest.mark.parametrize("task", ["avatar", "editing"])
def test_vidu_moe_backbone_paged_kv_history_and_eviction(task, monkeypatch):
    from torch import nn

    from tests.diffusion.ar_diffusion.test_segmented_kv import make_cache, make_state
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as moe_mod
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import ViduS3MoEBackbone
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec

    monkeypatch.setattr(moe_mod, "video_rotary", lambda *_a, **_kw: None)
    monkeypatch.setattr(moe_mod, "temporal_rotary", lambda *_a, **_kw: None)

    hidden, heads, head_dim = 32, 2, 16
    channels, text_dim, dac_ch, speech_ch = 4, 4, 2, 2

    class _StubBlock(nn.Module):
        def __init__(self, layer_index: int):
            super().__init__()
            self.layer_index = layer_index
            self.seen_history_ids: list[list[int]] = []

        def forward(self, operation, *args, **kwargs):
            return operation(*args, **kwargs)

        def avatar(self, x, audio, refs, caption, step, pos, history, **_kwargs):
            self.seen_history_ids.append([int(key[0, 0, 0]) for key, _, _, _ in history])
            tag = float(backbone.chunk_index + self.layer_index * 100)
            vk = torch.full((len(x), heads, head_dim), tag, dtype=torch.float32)
            ak = torch.full((len(audio), heads, head_dim), tag + 50.0, dtype=torch.float32)
            return x, audio, refs, caption, (vk, -vk, ak, -ak)

        def prefill_editing(self, refs, caption, *_args):
            return refs, caption, "cond"

        def editing(self, x, source, step, condition, pos, history, cache_sink, **_kwargs):
            self.seen_history_ids.append([int(key[0, 0, 0]) for key, _ in history])
            tag = float(backbone.chunk_index + self.layer_index * 100)
            vk = torch.full((len(x), heads, head_dim), tag, dtype=torch.float32)
            return x, source, (vk, -vk)

    backbone = object.__new__(ViduS3MoEBackbone)
    nn.Module.__init__(backbone)
    backbone.task = task
    backbone.device = torch.device("cpu")
    backbone.dtype = torch.float32
    backbone.tp_group = None
    backbone.num_heads = heads
    backbone.dac_channels = dac_ch
    backbone.speech_channels = speech_ch
    backbone.rope_interpolate_factor = 1.0
    backbone.timesteps = (0.0, 0.5, 1.0)
    backbone.timestep_indices = {0.0: 0, 0.5: 1, 1.0: 2}
    backbone.sink_frames = 4 if task == "avatar" else 1
    backbone.cache_frames = 10 if task == "avatar" else 3
    backbone.patch_embed = nn.Sequential(nn.Linear(channels, hidden, bias=False))
    backbone.c_embed = nn.Module()
    backbone.c_embed.y_proj = nn.Linear(text_dim, hidden, bias=False)
    backbone.c_embed.forward = backbone.c_embed.y_proj.forward
    backbone.a_embed = nn.Linear(dac_ch + speech_ch, hidden, bias=False)
    backbone.vidu_blocks = nn.ModuleList([_StubBlock(0), _StubBlock(1)])
    backbone.final_layer = lambda x, _step: x[:, :channels]
    backbone.reset()

    if task == "avatar":
        pool = make_cache(
            num_layers=2,
            num_kv_heads=heads,
            head_size=head_dim,
            dtype=torch.float32,
            segmented=ARDiffusionSegmentedKVSpec(16, 120, 4, 32, 1, 160),
        )
    else:
        pool = make_cache(
            num_layers=2,
            num_kv_heads=heads,
            head_size=head_dim,
            dtype=torch.float32,
            segmented=ARDiffusionSegmentedKVSpec(16, 16, 3, 8, 1, 32),
        )
    owner = make_state(pool)
    cache = owner.segmented("main")

    prompt = torch.ones(1, 2, text_dim)
    if task == "avatar":
        audio_ref = torch.zeros(1, dac_ch, HEAD_AUDIO + 5 * BODY_AUDIO)
        speech_cond = torch.zeros(1, speech_ch, HEAD_AUDIO + 5 * BODY_AUDIO)
        for index in range(5):
            req = ViduS3AvatarBackboneRequest(
                resolution=(16, 16),
                duration=2.5,
                seed=7,
                cond_video_latent=torch.zeros(1, channels, 1, 1, 1) if index == 0 else None,
                audio_ref=audio_ref,
                speech_cond=speech_cond,
                mode="prefill" if index == 0 else "decode",
                prompt=prompt if index == 0 else None,
            )
            out = backbone.infer(req, ar_kv=cache)
            assert out.shape == (1, channels, 1 if index == 0 else BODY_FRAMES, 1, 1)
        assert backbone.vidu_blocks[0].seen_history_ids[-1] == [0, 1, 2, 3]
        assert len(cache.handles) == 4
        assert [handle.num_tokens for handle in cache.handles] == [1 + HEAD_AUDIO] + [BODY_FRAMES + BODY_AUDIO] * 3
    else:
        src = torch.zeros(1, channels, 5, 1, 1)
        ref = torch.zeros(1, channels, 1, 1, 1)
        for index in range(5):
            req = ViduS3EditingBackboneRequest(
                source_latent=src,
                reference_latents=(ref,),
                seed=7,
                mode="prefill" if index == 0 else "decode",
                prompt=prompt,
            )
            out = backbone.infer(req, ar_kv=cache)
            assert out.shape == (1, channels, 1, 1, 1)
        assert backbone.vidu_blocks[0].seen_history_ids[-1] == [0, 2, 3]
        assert len(cache.handles) == 3

    assert backbone.history == ((), ())
    owner.close()
    assert not pool._adapters


def test_vidu_realtime_cpu_offload_moves_stages_back_to_cpu_on_close(tmp_path, monkeypatch):
    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "cpu_offload"
    pipe = vidu.ViduS3Pipeline(od_config=config)

    moves: list[tuple[str, str]] = []

    class _Stage:
        def __init__(self, name: str):
            self.name = name
            self.reset_calls = 0

        def to(self, device):
            moves.append((self.name, str(device)))
            return self

        def reset(self):
            self.reset_calls += 1

    pipe.backbone = _Stage("backbone")
    pipe.refiner = _Stage("refiner")
    pipe.vae = _Codec()
    pipe.vae.started = True
    pipe._active_session = "req-offload"

    pipe.close_ar_diffusion_session("req-offload")

    assert pipe._active_session is None
    assert pipe.backbone.reset_calls == 1
    assert pipe.refiner.reset_calls == 1
    assert not pipe.vae.started
    assert moves == [("backbone", "cpu"), ("refiner", "cpu")]

    def _fail_to(_device):
        raise RuntimeError("offload failed")

    pipe.backbone.to = _fail_to
    pipe.vae.started = True
    pipe._active_session = "req-fail"
    with pytest.raises(RuntimeError, match="offload failed"):
        pipe.close_ar_diffusion_session("req-fail")
    assert pipe.backbone.reset_calls == 2
    assert pipe.refiner.reset_calls == 2
    assert not pipe.vae.started


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_vidu_editing_transparent_references_composite_over_white(tmp_path, mode):
    from vllm_omni.diffusion.models.vidu_s3.conditioning import load_editing_reference

    path = tmp_path / f"ref_{mode}.png"
    if mode == "RGBA":
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    elif mode == "LA":
        img = Image.new("LA", (32, 32), (0, 0))
    else:
        img = Image.new("P", (32, 32), 0)
        img.putpalette([0, 0, 0, 255, 0, 0] + [0] * (256 * 3 - 6))
        img.info["transparency"] = 0
    img.save(path, format="PNG", **({"transparency": 0} if mode == "P" else {}))

    from_disk = load_editing_reference(str(path), (16, 16))
    with Image.open(path) as opened:
        opened.load()
        from_pil = load_editing_reference(opened, (16, 16))

    assert from_disk.eq(1).all()
    torch.testing.assert_close(from_disk, from_pil)


def test_vidu_editing_realtime_max_frames_checked_before_full_scan(tmp_path, monkeypatch):
    from vllm_omni.errors import OmniClientError

    probed: list[tuple[int | None, int | None]] = []

    def fake_probe(_path, frame_limit, *, max_frames=None):
        probed.append((frame_limit, max_frames))
        return 64, 64, (max_frames + 1 if max_frames is not None else 10)

    monkeypatch.setattr(vidu, "probe_editing_source", fake_probe)

    req_explicit = _batch(tmp_path, task="editing", size=(16, 16), num_frames=100)
    with pytest.raises(OmniClientError, match="at most 10 frames"):
        vidu.build_payload(req_explicit, "editing", max_frames=10)
    assert probed == []

    req_auto = _batch(tmp_path, task="editing", size=(16, 16), num_frames=1)
    with pytest.raises(OmniClientError, match="at most 10 frames"):
        vidu.build_payload(req_auto, "editing", max_frames=10)
    assert probed == [(None, 10)]


def test_vidu_prompt_interaction_rejects_negative_transition_chunks():
    pipe = SimpleNamespace(encode_prompt=lambda *_a, **_kw: (torch.ones(1, 2, 4), None), device="cpu", task="avatar")
    handler = ViduS3PromptInteractionHandler.from_pipeline(pipe)
    state = StepRequestState(request_id="req-1", prompt="hi", sampling=OmniDiffusionSamplingParams())
    state.prompt_embeds = torch.ones(1, 2, 4)

    with pytest.raises(ValueError, match="transition_chunks must be >= 0"):
        handler.enqueue(state, event_id="e1", received_at=1.0, payload={"prompt": "wave"}, transition_chunks=-1)


def test_vidu_realtime_prepare_encode_error_leaves_active_session_unset(tmp_path, monkeypatch):
    from vllm_omni.errors import OmniClientError

    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    pipe = vidu.ViduS3Pipeline(od_config=config)
    pipe._bound_ar_kv = object()

    bad_state = StepRequestState(request_id="req-bad", prompt="", sampling=OmniDiffusionSamplingParams())
    with pytest.raises(OmniClientError, match="non-empty text prompt"):
        pipe.prepare_encode(bad_state)
    assert pipe._active_session is None


def test_vidu_avatar_reference_interaction_and_composite_events(tmp_path, monkeypatch):
    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
    from vllm_omni.diffusion.models.vidu_s3.interaction import ViduS3ReferenceInteractionHandler

    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vidu, "get_world_group", lambda: group)
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(vidu, "build_avatar_audio", lambda *_a, **_kw: torch.zeros(1, 65, HEAD_AUDIO + 3 * BODY_AUDIO))

    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)

    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.ones(1, len(text.split()), 4) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )
    encode_calls = []

    class _TrackingCodec(_Codec):
        def encode(self, pixels, *, image=False):
            encode_calls.append(tuple(pixels.shape[-2:]))
            return torch.full((1, 48, 1, pixels.size(-2) // 16, pixels.size(-1) // 16), float(len(encode_calls)))

    pipe.vae = _TrackingCodec()
    pipe.refiner = SimpleNamespace(
        reset=lambda: None,
        infer=lambda req: req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2),
    )

    seen_requests = []

    def infer(req, *, ar_kv):
        first = req.mode == "prefill"
        frames = 1 if first else BODY_FRAMES
        audio = HEAD_AUDIO if first else BODY_AUDIO
        paged = ViduS3PagedHistory(ar_kv, frames, audio)
        seen_requests.append(req)
        rows = [torch.full((frames, 32, 4), float(len(seen_requests))) for _ in range(2)]
        layers = [(row, -row, row[:1].expand(audio, -1, -1), -row[:1].expand(audio, -1, -1)) for row in rows]
        paged.append(layers, sink_chunks=2, window_chunks=5)
        return torch.zeros(1, 48, frames, 1, 1)

    pipe.backbone = SimpleNamespace(infer=infer, reset=lambda: None)

    ref0 = tmp_path / "ref0.png"
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    for idx, path in enumerate((ref0, ref1, ref2)):
        Image.new("RGB", (16, 16), (idx * 50, 0, 0)).save(path)

    coordinator = InteractionCoordinator.build(pipe, config)
    assert coordinator.has_modality("prompt")
    assert coordinator.has_modality("reference")

    state = StepRequestState(
        request_id="req-1",
        prompt={
            "prompt": "hello",
            "multi_modal_data": {"image": Image.new("RGB", (16, 16)), "audio": (torch.ones(72_000), 48_000)},
        },
        sampling=OmniDiffusionSamplingParams(
            num_frames=37,
            extra_args={"backbone_resolution": "384", "reference_image_paths": [str(ref0)]},
        ),
    )
    runner = make_runner(pipe, step_execution=True)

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

    runner.execute_stepwise(scheduler_output())
    assert len(seen_requests) == 2
    assert seen_requests[0].cache_references is True
    assert seen_requests[1].cache_references is True
    assert len(seen_requests[0].references) == 1
    assert seen_requests[1].references is seen_requests[0].references

    with pytest.raises(ValueError, match="at most 3"):
        coordinator.enqueue_parts(
            state,
            parts=[
                ("prompt", {"prompt": "should not enqueue"}),
                ("reference", {"reference_image_paths": [str(ref0)] * 4}),
            ],
            event_id="bad-composite",
            received_at=1.0,
            transition_chunks=0,
        )
    assert "prompt" not in state.interaction_sessions
    assert "reference" not in state.interaction_sessions

    wide_img = Image.new("RGB", (64, 16))
    encode_before = len(encode_calls)
    with pytest.raises(ValueError, match="ar_diffusion_max_grid_tokens"):
        coordinator.enqueue_parts(
            state,
            parts=[("reference", {"images": [wide_img]})],
            event_id="too-wide",
            received_at=1.1,
            transition_chunks=0,
        )
    assert len(encode_calls) == encode_before

    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"reference_image_paths": [str(ref1)]})],
        event_id="ref-old",
        received_at=1.2,
        transition_chunks=0,
    )
    coordinator.enqueue_parts(
        state,
        parts=[
            ("prompt", {"prompt": "hold red mug"}),
            ("reference", {"reference_image_paths": [str(ref1), str(ref2)]}),
        ],
        event_id="ref-new",
        received_at=1.3,
        transition_chunks=2,
    )
    meta = coordinator.apply_at_chunk_boundary(state, boundary_at=2.0)
    assert meta.started_event_ids == ["ref-new"]
    assert meta.completed_event_ids == ["ref-new"]
    assert meta.coalesced_event_ids == ["ref-old"]

    runner.execute_stepwise(scheduler_output())
    assert len(seen_requests) == 3
    assert seen_requests[2].prompt.size(-2) == 3
    assert len(seen_requests[2].references) == 2
    assert seen_requests[2].cache_references is True

    encode_before_clear = len(encode_calls)
    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"images": []})],
        event_id="ref-clear",
        received_at=2.5,
        transition_chunks=0,
    )
    assert len(encode_calls) == encode_before_clear
    coordinator.apply_at_chunk_boundary(state, boundary_at=3.0)
    last = runner.execute_stepwise(scheduler_output()).get_request_output(state.request_id).result
    assert last.finished
    assert seen_requests[3].references == ()
    assert seen_requests[3].cache_references is True

    edit_dir = tmp_path / "edit"
    edit_dir.mkdir()
    edit_config = _config_for(edit_dir, "editing-mini")
    edit_config.step_execution = True
    edit_config.streaming_output = True
    edit_config.engine_backend = vidu.AR_ENGINE
    edit_pipe = vidu.ViduS3Pipeline(od_config=edit_config)
    edit_handler = ViduS3ReferenceInteractionHandler.from_pipeline(edit_pipe)
    with pytest.raises(ValueError, match="Editing does not support"):
        edit_handler.enqueue(
            state,
            event_id="edit-ref",
            received_at=1.0,
            payload={"images": []},
            transition_chunks=0,
        )


def test_vidu_avatar_realtime_reference_timeline_lazy_startup_and_live_override(tmp_path, monkeypatch):
    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator

    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vidu, "get_world_group", lambda: group)
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(vidu, "build_avatar_audio", lambda *_a, **_kw: torch.zeros(1, 65, HEAD_AUDIO + 4 * BODY_AUDIO))

    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)

    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.ones(1, len(text.split()), 4) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )
    encode_calls: list[tuple[int, int]] = []

    class _TrackingCodec(_Codec):
        def encode(self, pixels, *, image=False):
            encode_calls.append(tuple(pixels.shape[-2:]))
            return torch.full((1, 48, 1, pixels.size(-2) // 16, pixels.size(-1) // 16), float(len(encode_calls)))

    pipe.vae = _TrackingCodec()
    pipe.refiner = SimpleNamespace(
        reset=lambda: None,
        infer=lambda req: req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2),
    )

    seen_requests = []
    peak_live_refs = 0

    def infer(req, *, ar_kv):
        nonlocal peak_live_refs
        first = req.mode == "prefill"
        frames = 1 if first else BODY_FRAMES
        audio = HEAD_AUDIO if first else BODY_AUDIO
        paged = ViduS3PagedHistory(ar_kv, frames, audio)
        seen_requests.append(req)
        rollout = state.extra["vidu_s3"]
        live_now = len(rollout.ref_latents) + sum(len(entry) for entry in rollout.ref_timeline_latents)
        peak_live_refs = max(peak_live_refs, live_now)
        rows = [torch.full((frames, 32, 4), float(len(seen_requests))) for _ in range(2)]
        layers = [(row, -row, row[:1].expand(audio, -1, -1), -row[:1].expand(audio, -1, -1)) for row in rows]
        paged.append(layers, sink_chunks=2, window_chunks=5)
        return torch.zeros(1, 48, frames, 1, 1)

    pipe.backbone = SimpleNamespace(infer=infer, reset=lambda: None)

    refs = []
    for idx in range(6):
        path = tmp_path / f"rt_ref_{idx}.png"
        Image.new("RGB", (16, 16), (idx * 40, 10, 0)).save(path)
        refs.append(path)

    coordinator = InteractionCoordinator.build(pipe, config)
    state = StepRequestState(
        request_id="req-1",
        prompt={
            "prompt": "hello",
            "multi_modal_data": {"image": Image.new("RGB", (16, 16)), "audio": (torch.ones(96_000), 48_000)},
        },
        sampling=OmniDiffusionSamplingParams(
            num_frames=49,
            extra_args={
                "backbone_resolution": "384",
                "reference_timeline": [
                    {"start": 0.0, "images": [str(refs[0]), str(refs[1])]},
                    {"start": 0.5, "images": [str(refs[2])]},
                    {"start": 1.0, "images": [str(refs[3]), str(refs[4]), str(refs[5])]},
                    {"start": 1.5, "images": []},
                ],
            },
        ),
    )
    runner = make_runner(pipe, step_execution=True)

    startup_encodes: list[int] = []

    def execute(self, _scheduled):
        if not state.chunk_index:
            pipe.prepare_encode(state)
            startup_encodes.append(len(encode_calls))
            rollout = state.extra["vidu_s3"]
            assert rollout.ref_latents == ()
            assert rollout.ref_timeline_latents == []
            self.state_cache[state.request_id] = state
        pipe.prepare_next_chunk(state)
        pipe.denoise_step(InputBatch.make_batch([state]), states=[state])
        result = pipe.post_decode(state)
        return BatchRunnerOutput.from_list(
            [RunnerOutput(request_id=state.request_id, finished=result.finished, result=result)]
        )

    monkeypatch.setattr(DiffusionModelRunner, "execute_stepwise", execute)

    runner.execute_stepwise(scheduler_output())
    assert startup_encodes == [2]
    assert len(encode_calls) == 5
    assert [len(req.references) for req in seen_requests] == [2, 2]
    assert seen_requests[1].references is seen_requests[0].references

    runner.execute_stepwise(scheduler_output())
    assert len(encode_calls) == 7
    assert len(seen_requests[2].references) == 1

    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"reference_image_paths": [str(refs[3]), str(refs[4])]})],
        event_id="live-override",
        received_at=1.0,
        transition_chunks=0,
    )
    coordinator.apply_at_chunk_boundary(state, boundary_at=1.0)
    runner.execute_stepwise(scheduler_output())
    rollout = state.extra["vidu_s3"]
    assert len(seen_requests[3].references) == 2
    assert rollout.ref_timeline_starts == []
    assert rollout.ref_timeline_specs == []
    assert rollout.ref_timeline_latents == []
    assert peak_live_refs == 2


def test_vidu_avatar_composite_encode_failure_restores_pending_prompt_and_reuses_prepared_image(tmp_path, monkeypatch):
    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
    from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptSession
    from vllm_omni.diffusion.models.vidu_s3 import conditioning as vidu_cond

    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)

    class _Group:
        world_size = 1
        rank_in_group = 0

    monkeypatch.setattr(vidu, "get_world_group", lambda: _Group())
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(vidu, "build_avatar_audio", lambda *_a, **_kw: torch.zeros(1, 65, HEAD_AUDIO + 3 * BODY_AUDIO))

    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "resident"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)
    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.full((1, len(text.split()), 4), float(len(text))) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )

    fail_vae = False

    class _ToggleCodec(_Codec):
        def encode(self, pixels, *, image=False):
            if fail_vae and image:
                raise RuntimeError("injected reference encode failure")
            return super().encode(pixels, image=image)

    class _RefinerStub:
        def reset(self):
            return None

        def infer(self, req):
            return req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)

    seen_requests = []

    class _BackboneStub:
        def reset(self):
            return None

        def infer(self, req, *, ar_kv):
            first = req.mode == "prefill"
            frames = 1 if first else BODY_FRAMES
            audio = HEAD_AUDIO if first else BODY_AUDIO
            paged = ViduS3PagedHistory(ar_kv, frames, audio)
            seen_requests.append(req)
            rows = [torch.full((frames, 32, 4), float(len(seen_requests))) for _ in range(2)]
            layers = [(row, -row, row[:1].expand(audio, -1, -1), -row[:1].expand(audio, -1, -1)) for row in rows]
            paged.append(layers, sink_chunks=2, window_chunks=5)
            return torch.zeros(1, 48, frames, 1, 1)

    pipe.vae = _ToggleCodec()
    pipe.refiner = _RefinerStub()
    pipe.backbone = _BackboneStub()

    ref_file = tmp_path / "single_read_ref.png"
    Image.new("RGB", (16, 16), (90, 40, 20)).save(ref_file)

    coordinator = InteractionCoordinator.build(pipe, config)
    state = StepRequestState(
        request_id="req-1",
        prompt={
            "prompt": "initial prompt",
            "multi_modal_data": {"image": Image.new("RGB", (16, 16)), "audio": (torch.ones(72_000), 48_000)},
        },
        sampling=OmniDiffusionSamplingParams(num_frames=37, extra_args={"backbone_resolution": "384"}),
    )
    runner = make_runner(pipe, step_execution=True)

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
    runner.execute_stepwise(scheduler_output())

    coordinator.enqueue_parts(
        state,
        parts=[("prompt", {"prompt": "oldest"})],
        event_id="p0",
        received_at=1.0,
        transition_chunks=0,
    )
    coordinator.enqueue_parts(
        state,
        parts=[("prompt", {"prompt": "earlier pending prompt"})],
        event_id="p1",
        received_at=1.1,
        transition_chunks=0,
    )
    prompt_session = state.interaction_sessions["prompt"]
    assert isinstance(prompt_session, PromptSession)
    assert prompt_session.pending_event is not None and prompt_session.pending_event.event_id == "p1"
    assert prompt_session.coalesced_event_ids == ["p0"]

    fail_vae = True
    with pytest.raises(RuntimeError, match="injected reference encode failure"):
        coordinator.enqueue_parts(
            state,
            parts=[
                ("prompt", {"prompt": "failed composite prompt that must roll back"}),
                ("reference", {"reference_image_paths": [str(ref_file)]}),
            ],
            event_id="failed-composite",
            received_at=1.2,
            transition_chunks=0,
        )
    assert prompt_session.pending_event is not None
    assert prompt_session.pending_event.event_id == "p1"
    assert prompt_session.pending_event.prompt == "earlier pending prompt"
    assert prompt_session.coalesced_event_ids == ["p0"]
    assert "reference" not in state.interaction_sessions

    extra_before_validate = dict(state.extra)
    ref_handler = coordinator.get_handler("reference")
    ref_handler.validate_payload(
        state,
        event_id="validate-only",
        payload={"reference_image_paths": [str(ref_file)]},
        transition_chunks=0,
    )
    assert state.extra == extra_before_validate
    assert "reference" not in state.interaction_sessions

    fail_vae = False
    open_calls = 0
    real_open_local_image = vidu_cond.open_local_image

    def counting_open(path, label="image", *, expected_digest=None):
        nonlocal open_calls
        open_calls += 1
        return real_open_local_image(path, label, expected_digest=expected_digest)

    monkeypatch.setattr(vidu_cond, "open_local_image", counting_open)
    monkeypatch.setattr(vidu, "open_local_image", counting_open)

    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"reference_image_paths": [str(ref_file)]})],
        event_id="ref-ok",
        received_at=1.3,
        transition_chunks=0,
    )
    assert open_calls == 1
    ref_session = state.interaction_sessions["reference"]
    assert not hasattr(ref_session, "active_event")

    meta = coordinator.apply_at_chunk_boundary(state, boundary_at=2.0)
    assert meta.started_event_ids == ["p1", "ref-ok"]
    assert meta.coalesced_event_ids == ["p0"]
    runner.execute_stepwise(scheduler_output())
    assert seen_requests[-1].prompt.size(-2) == 3
    assert len(seen_requests[-1].references) == 1


def test_vidu_avatar_cpu_offload_reference_swap_and_clear(tmp_path, monkeypatch):
    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator

    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", lambda: None)

    class _Group:
        world_size = 1
        rank_in_group = 0

    monkeypatch.setattr(vidu, "get_world_group", lambda: _Group())
    monkeypatch.setattr(
        vidu, "resolve_checkpoint", lambda *_: ({"num_attention_heads": 32, "hidden_size": 128, "num_layers": 2}, None)
    )
    monkeypatch.setitem(vidu.RESOLUTION_PRESETS, "384", 16)
    monkeypatch.setattr(vidu, "build_avatar_audio", lambda *_a, **_kw: torch.zeros(1, 65, HEAD_AUDIO + 3 * BODY_AUDIO))

    config = _config_for(tmp_path, "avatar-mini")
    config.step_execution = True
    config.streaming_output = True
    config.engine_backend = vidu.AR_ENGINE
    config.model_config["stage_residency"] = "cpu_offload"
    config.model_config["ar_diffusion_max_grid_tokens"] = 1
    pipe = vidu.ViduS3Pipeline(od_config=config)
    monkeypatch.setattr(
        pipe,
        "_encode_text",
        lambda texts, _: (
            [torch.ones(1, len(text.split()), 4) for text in texts],
            [torch.ones(1, len(text.split()), dtype=torch.bool) for text in texts],
        ),
    )

    stage_transitions: list[tuple[str, object]] = []
    seen_ref_counts: list[int] = []

    class _OffloadBackbone(torch.nn.Module):
        def reset(self):
            return None

        def to(self, *args, **kwargs):
            stage_transitions.append(("backbone", args[0] if args else None))
            return self

        def infer(self, req, *, ar_kv):
            first = req.mode == "prefill"
            frames = 1 if first else BODY_FRAMES
            audio = HEAD_AUDIO if first else BODY_AUDIO
            paged = ViduS3PagedHistory(ar_kv, frames, audio)
            seen_ref_counts.append(len(req.references))
            rows = [torch.ones((frames, 32, 4)) for _ in range(2)]
            layers = [(row, -row, row[:1].expand(audio, -1, -1), -row[:1].expand(audio, -1, -1)) for row in rows]
            paged.append(layers, sink_chunks=2, window_chunks=5)
            return torch.zeros(1, 48, frames, 1, 1)

    class _OffloadRefiner(torch.nn.Module):
        def reset(self):
            return None

        def to(self, *args, **kwargs):
            stage_transitions.append(("refiner", args[0] if args else None))
            return self

        def infer(self, req):
            return req.video_latent.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)

    pipe.vae = _Codec()
    pipe.backbone = _OffloadBackbone()
    pipe.refiner = _OffloadRefiner()

    ref_a = tmp_path / "offload_a.png"
    ref_b = tmp_path / "offload_b.png"
    Image.new("RGB", (16, 16), (20, 40, 60)).save(ref_a)
    Image.new("RGB", (16, 16), (80, 100, 120)).save(ref_b)

    coordinator = InteractionCoordinator.build(pipe, config)
    state = StepRequestState(
        request_id="req-1",
        prompt={
            "prompt": "hello",
            "multi_modal_data": {"image": Image.new("RGB", (16, 16)), "audio": (torch.ones(72_000), 48_000)},
        },
        sampling=OmniDiffusionSamplingParams(
            num_frames=37,
            extra_args={"backbone_resolution": "384", "reference_image_paths": [str(ref_a)]},
        ),
    )
    runner = make_runner(pipe, step_execution=True)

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
    runner.execute_stepwise(scheduler_output())

    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"reference_image_paths": [str(ref_a), str(ref_b)]})],
        event_id="swap-two",
        received_at=1.0,
        transition_chunks=0,
    )
    coordinator.apply_at_chunk_boundary(state, boundary_at=1.0)
    runner.execute_stepwise(scheduler_output())

    coordinator.enqueue_parts(
        state,
        parts=[("reference", {"images": []})],
        event_id="clear-zero",
        received_at=2.0,
        transition_chunks=0,
    )
    coordinator.apply_at_chunk_boundary(state, boundary_at=2.0)
    runner.execute_stepwise(scheduler_output())

    assert seen_ref_counts == [1, 1, 2, 0]
    assert len(stage_transitions) == 14
    assert stage_transitions[:4] == [
        ("refiner", "cpu"),
        ("backbone", pipe.device),
        ("backbone", "cpu"),
        ("refiner", pipe.device),
    ]
    assert stage_transitions[-2:] == [("backbone", "cpu"), ("refiner", "cpu")]


def _avatar_cp2_pipeline(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )

    def broadcast_object(value, src):
        values = [value]
        dist.broadcast_object_list(values, src=src)
        return values[0]

    parallel_state._WORLD = SimpleNamespace(
        world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD, broadcast_object=broadcast_object
    )
    decoder = _Codec()
    codec = object.__new__(ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.vae = SimpleNamespace(_feat_map=[], clear_cache=decoder.reset_causal_state)
    codec.mean = torch.zeros(1)
    codec.encode_tile = lambda pixels: pixels[..., ::16, ::16]
    codec.decode_chunk = decoder.decode_chunk
    codec.group = None
    pipe = object.__new__(vidu.ViduS3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.task = "avatar"
    pipe.ar_grid_tokens = 1152
    pipe.vae = codec
    pipe.od_config = SimpleNamespace(model_class_name="ViduS3Pipeline", step_execution=True, streaming_output=True)
    return pipe


def _run_avatar_cp2(rank, rendezvous, image_path):
    import torch.distributed as dist

    from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerProc, WorkerWrapperBase

    pipe = _avatar_cp2_pipeline(rank, rendezvous)
    codec = pipe.vae
    prompt_calls = []

    def encode_prompt(prompt, **kwargs):
        prompt_calls.append(prompt)
        dist.barrier()
        return torch.ones(1, 4, 2), None

    def encode_tile(pixels):
        if rank == 1 and event_id in ("local-encode", "sharded-encode"):
            raise RuntimeError("rank-local VAE failure")
        return pixels[..., ::16, ::16]

    codec.encode_tile = encode_tile
    pipe.encode_prompt = encode_prompt
    state = StepRequestState(request_id="cp2", prompt="hello", sampling=OmniDiffusionSamplingParams())
    state.prompt_embeds = torch.zeros(1, 4, 2)
    state.extra["vidu_s3"] = SimpleNamespace(resolution="384")
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = pipe.od_config
    runner.pipeline = pipe
    runner.state_cache = {state.request_id: state}
    coordinator = runner._interaction_coordinator = InteractionCoordinator.build(pipe, pipe.od_config)
    proc = object.__new__(WorkerProc)
    proc.gpu_id = rank
    proc.result_mq = object() if rank == 0 else None
    proc.worker = object.__new__(WorkerWrapperBase)
    proc.worker.worker = object.__new__(DiffusionWorker)
    proc.worker.worker.model_runner = runner
    gather = proc._gather_rpc_rank_statuses

    def vote(status):
        if event_id == "reject" and rank == 1:
            status["ok"] = False
        if event_id == "vote-error":
            raise RuntimeError("injected vote failure")
        return gather(status)

    proc._gather_rpc_rank_statuses = vote

    def submit():
        path = image_path + ".missing" if event_id == "read" and rank == 1 else image_path
        event = {"prompt": event_id, "multi_modal_data": {"reference": {"reference_image_paths": [path]}}}
        result, reply = proc._execute_rpc(
            {
                "method": "submit_interaction",
                "args": ("cp2", {"event_id": event_id, "event": event}),
                "output_rank": 0,
                "exec_all_ranks": True,
                "collect_rank_status": True,
            }
        )
        assert reply == (rank == 0)
        if reply:
            assert all(item["ok"] for item in result["rank_statuses"]) == (
                event_id in ("initial", "first", "pending", "next")
            )

    try:
        event_id = "initial"
        submit()
        coordinator.apply_at_chunk_boundary(state, boundary_at=1)
        for event_id in ("first", "pending"):
            submit()
        reference = state.interaction_sessions["reference"]
        active = reference.active_latents
        for event_id in ("read", "missing-vae", "local-encode", "reject", "vote-error", "sharded-encode"):
            pipe.vae = None if rank == 1 and event_id == "missing-vae" else codec
            if event_id == "sharded-encode":
                codec.group = dist.group.WORLD
            if event_id == "vote-error":
                with pytest.raises(RuntimeError, match="injected vote failure"):
                    submit()
            else:
                submit()
            assert "read" not in prompt_calls and "missing-vae" not in prompt_calls
            for session in (state.interaction_sessions["prompt"], reference):
                assert session.pending_event.event_id == "pending"
                assert session.coalesced_event_ids == ["first"]
            assert reference.version == 1
            assert reference.active_latents is active

        event_id = "next"
        submit()
        meta = coordinator.apply_at_chunk_boundary(state, boundary_at=2)
        assert meta.started_event_ids == ["next"]
        assert meta.coalesced_event_ids == ["first", "pending"]
        assert reference.version == 2
        assert reference.pending_event is None
    finally:
        dist.destroy_process_group()


def test_avatar_cp2_rank_local_interaction_failure_is_atomic(tmp_path):
    reference = tmp_path / "reference.png"
    Image.new("RGB", (32, 32)).save(reference)
    torch.multiprocessing.spawn(_run_avatar_cp2, args=(str(tmp_path / "rendezvous"), str(reference)), nprocs=2)


def _run_avatar_timeline_cp2(rank, rendezvous, paths, patch_size):
    from unittest.mock import patch

    import torch.distributed as dist

    pipe = _avatar_cp2_pipeline(rank, rendezvous)
    pipe.vae.group = dist.group.WORLD if patch_size == 2 else None
    pipe.variant = "mini"
    pipe.stage_residency = "resident"
    pipe.conditioning = vidu.ConditioningCache(0)
    pipe._bound_ar_kv = object()
    pipe._encode_text = lambda texts, _: ([torch.ones(1, 2, 4) for _ in texts], [None] * len(texts))
    pipe._encode_avatar_audio = lambda *_: torch.zeros(1, 65, HEAD_AUDIO + 2 * BODY_AUDIO)
    pipe.refiner = SimpleNamespace(reset=lambda: None, infer=lambda req: req.video_latent)
    seen = []

    def infer(req, *, ar_kv):
        seen.append(req.references)
        dist.barrier()
        return torch.zeros(1, 48, 1 if req.mode == "prefill" else BODY_FRAMES, 2, 2)

    def fail_on_rank_one(obj, method, fail=True):
        error = RuntimeError("rank-local failure") if rank == 1 and fail else None
        return patch.object(obj, method, wraps=getattr(obj, method), side_effect=error)

    pipe.backbone = SimpleNamespace(infer=infer, reset=seen.clear)
    timeline = [{"start": i * 0.5, "images": [path]} for i, path in enumerate(paths)]
    prompt = {
        "prompt": '[[0, 0.5, "first"], [0.5, 1.5, "second"]]',
        "multi_modal_data": {"image": Image.new("RGB", (32, 32)), "audio": (torch.ones(48_000), 48_000)},
    }
    try:
        with patch.dict(vidu.RESOLUTION_PRESETS, {"384": 32}):
            for index, failure in enumerate(("read", None, "encode", None)):
                state = StepRequestState(
                    request_id=f"timeline-{index}",
                    prompt=prompt,
                    sampling=OmniDiffusionSamplingParams(
                        num_frames=25, extra_args={"backbone_resolution": "384", "reference_timeline": timeline}
                    ),
                )
                pipe.prepare_encode(state)
                rollout = state.extra["vidu_s3"]
                pipe.denoise_step(None, states=[state])
                assert not pipe.post_decode(state).finished
                assert rollout.ref_timeline_index == 0
                active, specs = rollout.ref_latents, rollout.ref_timeline_specs.copy()
                if failure:
                    stage = "preparation" if failure == "read" else "encode"
                    with (
                        fail_on_rank_one(vidu, "load_avatar_reference", failure == "read"),
                        fail_on_rank_one(pipe.vae, "encode_tile", failure == "encode") as tile,
                        pytest.raises(RuntimeError, match=f"Vidu S3 Avatar reference {stage} failed"),
                    ):
                        pipe.denoise_step(None, states=[state])
                    if failure == "read":
                        tile.assert_not_called()
                    assert len(seen) == 2
                    assert rollout.ref_latents is active
                    assert rollout.ref_timeline_specs == specs
                    assert rollout.ref_timeline_index == rollout.timeline_index == 0
                    assert rollout.pending_window is None
                    assert state.chunk_index == state.step_index == 1
                else:
                    pipe.denoise_step(None, states=[state])
                    assert pipe.post_decode(state).finished
                    assert len(seen) == 3
                    assert rollout.ref_timeline_index == rollout.timeline_index == 1
                    assert not torch.equal(active[0], seen[-1][0])
                pipe.close_ar_diffusion_session(state.request_id)
                assert pipe._active_session is None

        # Resident offline timelines must not cache a rank's success if a peer failed.
        pipe.conditioning = vidu.ConditioningCache(1)
        spec = ((paths[1], (32, 32)),)
        digests = {paths[1]: vidu.media_digest(paths[1])}
        with (
            fail_on_rank_one(pipe.vae, "encode_tile"),
            pytest.raises(RuntimeError, match="Vidu S3 Avatar reference encode failed"),
        ):
            pipe._encode_timeline_entry(spec, digests, "384")
        assert not pipe.conditioning.entries["avatar_reference"]
        assert len(pipe._encode_timeline_entry(spec, digests, "384")) == 1
        assert len(pipe.conditioning.entries["avatar_reference"]) == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("patch_size", [1, 2])
def test_avatar_cp2_deferred_timeline_failure_and_recovery(tmp_path, patch_size):
    paths = [tmp_path / "first.png", tmp_path / "second.png"]
    for path, color in zip(paths, ("red", "blue"), strict=True):
        Image.new("RGB", (32, 32), color).save(path)
    torch.multiprocessing.spawn(
        _run_avatar_timeline_cp2, args=(str(tmp_path / "rendezvous"), list(map(str, paths)), patch_size), nprocs=2
    )
