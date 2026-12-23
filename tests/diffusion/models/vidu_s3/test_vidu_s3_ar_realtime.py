# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner, scheduler_output
from tests.diffusion.models.vidu_s3.test_pipeline import _batch, _config_for
from vllm_omni.diffusion.data import DiffusionOutput, FatalDiffusionWorkerError
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3.interaction import ViduS3PromptInteractionHandler
from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, BODY_FRAMES, HEAD_AUDIO, ViduS3PagedHistory
from vllm_omni.diffusion.models.vidu_s3.overlap import BackboneLane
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


@pytest.mark.parametrize(
    ("task", "abort", "overlap", "fail_window"),
    [
        (task, abort, overlap, None)
        for overlap in (False, True)
        for task, abort in (("avatar", False), ("avatar", True), ("editing", False))
    ]
    + [("avatar", False, True, failure) for failure in (0, 1, "device", "output", "rejected")],
)
def test_vidu_realtime_runner_owns_pages_and_causal_state(tmp_path, monkeypatch, task, abort, overlap, fail_window):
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
    if overlap:
        pipe._backbone_lane = BackboneLane(torch.device("cpu"))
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
        if fail_window == "rejected":
            result = DiffusionOutput.from_exception(ValueError("invalid request"))
            return BatchRunnerOutput.from_list(
                [RunnerOutput(request_id=state.request_id, finished=True, result=result)]
            )
        if not state.chunk_index:
            pipe.prepare_encode(state)
            self.state_cache[state.request_id] = state
        pipe.prepare_next_chunk(state)
        pipe.denoise_step(InputBatch.make_batch([state]), states=[state])
        result = pipe.post_decode(state)
        if fail_window == "output":
            # The base runner converts post-decode/transport exceptions into a request result.
            result = DiffusionOutput.from_exception(RuntimeError("output failed"))
        return BatchRunnerOutput.from_list(
            [RunnerOutput(request_id=state.request_id, finished=result.finished, result=result)]
        )

    monkeypatch.setattr(DiffusionModelRunner, "execute_stepwise", execute)
    if fail_window == "rejected":
        output = runner.execute_stepwise(scheduler_output())
        assert output.get_request_output(state.request_id).result.error == "invalid request"
        assert not pipe._backbone_lane.aborted
        assert not runner._sessions
        return
    if fail_window is not None:
        lane = pipe._backbone_lane
        denoise = pipe._denoise_window

        def fail_after_append(rollout, index, live_prompt, *, ar_kv):
            result = denoise(rollout, index, live_prompt, ar_kv=ar_kv)
            if index == fail_window:
                raise RuntimeError("backbone failed after KV append")
            return result

        monkeypatch.setattr(pipe, "_denoise_window", fail_after_append)
        drain = Mock()
        monkeypatch.setattr(lane, "drain", drain)
        error = "output failed" if fail_window == "output" else "backbone failed after KV append"
        if fail_window in (1, "device"):
            runner.execute_stepwise(scheduler_output())
        if fail_window == "device":
            error = "asynchronous backbone kernel failed"
            completion_event = Mock()
            completion_event.synchronize.side_effect = RuntimeError(error)
            window, _ = pipe._next_window.result()
            monkeypatch.setattr(pipe._next_window, "result", lambda *, timeout: (window, completion_event))
        with pytest.raises(FatalDiffusionWorkerError) as aborted:
            runner.execute_stepwise(scheduler_output())
        assert str(aborted.value.__cause__) == error
        assert lane.aborted
        # Fatal workers must not release or reuse pages still owned by device work.
        drain.assert_not_called()
        assert state.request_id in runner._sessions
        assert runner.kv_cache.manager.block_pool.get_num_free_blocks() < free_pages
        assert len(runner._perf_e2e_times) == int(fail_window in (1, "device"))
        return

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
        if overlap:
            lane = pipe._backbone_lane
            drain = lane.drain
            pages_at_drain = []

            def observe_drain(window):
                drain(window)
                pages_at_drain.append(runner.kv_cache.manager.block_pool.get_num_free_blocks())

            monkeypatch.setattr(lane, "drain", observe_drain)
        runner.release_step_requests([state.request_id])
        if overlap:
            assert len(pages_at_drain) == 1 and pages_at_drain[0] < free_pages
            assert runner.kv_cache.manager.block_pool.get_num_free_blocks() == free_pages
            # A normal disconnect leaves the same worker usable for a fresh session.
            state = StepRequestState("req-2", state.sampling, state.prompt)
            next_request = scheduler_output((state.request_id,))
            assert not runner.execute_stepwise(next_request).get_request_output(state.request_id).finished
            assert runner.execute_stepwise(next_request).get_request_output(state.request_id).finished
    else:
        last = runner.execute_stepwise(scheduler_output()).get_request_output(state.request_id).result
        assert last.finished
        payload = last.output["payload"]
        assert len(payload["video"]) == (12 if task == "avatar" else 2)
        if task == "avatar":
            assert len(payload["audio"]) == 24_000
            if overlap:
                assert chunks[-1].prompt is None
            else:
                assert chunks[-1].prompt.size(-2) == 3
    assert runner.kv_cache.manager.block_pool.get_num_free_blocks() == free_pages
    assert pipe._active_session is None
    assert pipe._next_window is None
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
