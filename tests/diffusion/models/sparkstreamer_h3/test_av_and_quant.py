# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 AV chunking, RoLA dispatch, SGF+ writer, and request validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3 import attention, rola
from vllm_omni.diffusion.models.sparkstreamer_h3 import runtime as cache_module
from vllm_omni.diffusion.models.sparkstreamer_h3 import transformer as av
from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import _writer_hook, writing
from vllm_omni.diffusion.models.sparkstreamer_h3.quantization import QATMixedConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("pacing", [{"streaming_pacing": {"max_lead_ms": 1000}}, {"streaming_buffer_seconds": 1.0}])
async def test_ar_rejects_pacing_before_delayed_eos(pacing):
    from vllm_omni.diffusion.models.sparkstreamer_h3.pipeline import SparkStreamerH3Pipeline
    from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
    from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler

    request = VideoGenerationRequest(prompt="hi", num_frames=22, **pacing)
    handler = OmniStreamingVideoOutputHandler(SimpleNamespace())
    prompt, sampling, _ = await handler._build_prompt_and_sampling_params(request)
    assert sampling.num_frames == 22
    assert sampling.streaming_buffer_seconds == 1.0
    pipe = object.__new__(SparkStreamerH3Pipeline)
    pipe._ar_state = SimpleNamespace(session_id="short")  # type: ignore[assignment]
    pipe._stage_spec = SimpleNamespace(sampler="sgf")  # type: ignore[assignment]
    state = SimpleNamespace(prompt=prompt, sampling=sampling)
    with pytest.raises(ValueError, match=next(iter(pacing))):
        pipe.prepare_encode(state)  # type: ignore[arg-type]


def test_plan_matches_native_chunk_assignment():
    plan = av.SparkARAVPlan.build(10, lag_latents=12)
    assert plan.num_latents == 271 == av.audio_latents_for_chunks(10, lag_latents=12)
    assert [int(c.numel()) for c in plan.chunk_latents] == [16, 28, 29, 28, 28, 29, 28, 28, 29, 28]
    assert int(plan.latents(0)[0]) == 0
    assert int(plan.latents(9)[-1]) == 270
    rows = plan.row_latents(plan.latents(1))
    assert rows.numel() == 56
    assert torch.equal(rows[:28], rows[28:])
    assert av.audio_window_start(1) == 29
    assert av.audio_window_start(3) == 85
    assert av.audio_time_shift(3) == 85.0
    with pytest.raises(ValueError, match="window rule"):
        av.SparkARAVPlan.build(10, lag_latents=12, window_rule="trim")
    with pytest.raises(ValueError, match="leaves no audio"):
        av.audio_latents_for_chunks(1, lag_latents=40)


def test_window_trims_only_the_oldest_chunk_of_a_shifted_window():
    plan = av.SparkARAVPlan.build(10, lag_latents=12)
    first, kept = plan.window(3, 5)
    assert first == 0
    assert [chunk for chunk, _ in kept] == [0, 1, 2]
    assert all(rows is None for _, rows in kept)
    first, kept = plan.window(6, 5)
    assert first == 1
    assert [chunk for chunk, _ in kept] == [1, 2, 3, 4, 5]
    trimmed = plan.row_latents(plan.latents(1))[kept[0][1]]
    assert trimmed.numel() == 30
    assert int(trimmed.min()) == 29
    assert torch.equal(trimmed[:15], trimmed[15:])
    assert all(rows is None for _, rows in kept[1:])
    untrimmed = av.SparkARAVPlan.build(10, lag_latents=12, window_rule="none")
    assert all(rows is None for _, rows in untrimmed.window(6, 5)[1])
    _, latents = plan.window_row_latents(6, 5)
    assert latents.numel() == 30 + sum(2 * int(plan.latents(c).numel()) for c in range(2, 7))


def test_audio_kv_stream_commits_with_the_video_and_keeps_five_chunks():
    cache = cache_module.SparkARServingKVCache(2)
    for chunk in range(7):
        for layer in range(2):
            cache.stage(layer, chunk, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
            cache.stage_audio(
                layer, chunk, torch.full((1, 2 + chunk, 1, 2), float(chunk)), torch.zeros(1, 2 + chunk, 1, 2)
            )
        cache.commit_chunk(chunk)
    history = cache.audio_history(0, 7)
    assert [entry[0] for entry in history] == [2, 3, 4, 5, 6]
    assert [entry[1].shape[1] for entry in history] == [4, 5, 6, 7, 8]
    cache.stage(0, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage(1, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))
    with pytest.raises(RuntimeError, match="audio KV commit"):
        cache.commit_chunk(7)
    cache.abort()
    assert not cache.pending
    assert not cache.audio_pending


@torch.no_grad()
def test_rollout_attention_av_stages_video_and_audio_kv():
    def rope(positions):
        inv_freq = 10000 ** -(torch.arange(16, dtype=torch.float32) / 16)
        half = (positions[0].float().unsqueeze(-1) * inv_freq).flatten(1)
        return torch.cat((half, half), dim=-1)

    plan = av.SparkARAVPlan.build(4, lag_latents=12)
    index, heads = 2, 2
    tags = torch.tensor([1, 0])
    views = torch.eye(4).repeat(1, 21, 1, 1)
    views[0, :, 0, 3] = torch.arange(21) * 0.13
    intrinsics = torch.eye(3).repeat(1, 21, 1, 1)
    cache = cache_module.SparkARServingKVCache(1)
    for chunk in range(index):
        count = int(plan.latents(chunk).numel())
        history = torch.Generator().manual_seed(10 + chunk)
        cache.stage(0, chunk, *(torch.randn(1, 10, heads, 128, generator=history) for _ in range(2)))
        cache.stage_audio(0, chunk, *(torch.randn(1, 2 * count, heads, 128, generator=history) for _ in range(2)))
        cache.commit_chunk(chunk)
    layout = av.build_layout(tags, 5, 2, 4, int(plan.latents(index).numel()))
    control = attention.prepare_sparkar_rotaries(
        attention.SparkARAttentionContext(layout, views, intrinsics, index, cache, commit_cache=True, av_plan=plan),
        rope,
    )
    rows = int(layout.sequence_length)
    q, k, v = (torch.randn(1, rows, heads, 128, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2, 3))
    out = attention.sparkar_rollout_attention(q, k, v, control=control, layer=0)
    assert out.shape == (1, rows, heads, 128)
    assert torch.isfinite(out).all()
    assert cache.pending[0][0] == index and cache.pending[0][1].shape == (1, 10, heads, 128)
    assert cache.audio_pending[0][0] == index
    assert cache.audio_pending[0][1].shape == (1, 2 * int(plan.latents(index).numel()), heads, 128)


def test_triton_kernel_runs_for_triton_and_auto_providers(monkeypatch):
    calls: list[str] = []

    def _record_triton(*_args, **_kwargs) -> str:
        calls.append("triton")
        return "t"

    def _record_torch(*_args, **_kwargs) -> str:
        calls.append("torch")
        return "l"

    monkeypatch.setattr(rola, "triton_block_sparse_attention", _record_triton)
    monkeypatch.setattr(rola, "_torch_block_sparse", _record_torch)
    query = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(1, 2, 64, 128))
    for provider, expected in (("auto", "triton"), ("triton", "triton"), ("torch", "torch")):
        config = rola.SparkARServingRoLaConfig(enabled=True, provider=provider, fallback="error")
        rola.dispatch_sparse_attention(
            query,  # type: ignore[arg-type]
            query,  # type: ignore[arg-type]
            query,  # type: ignore[arg-type]
            torch.ones(1, 2, 1, 1, dtype=torch.bool),
            config=config,
            prefix_rows=0,
            current_key_start=0,
        )
        assert calls[-1] == expected


def test_adaln_bf16_routing():
    config = QATMixedConfig()
    assert config.quantizes_prefix("transformer_blocks.0.adaln_proj") is False
    assert config.quantizes_prefix("transformer_blocks.0.attn.to_q") is True
    assert config.quantizes_prefix("transformer_blocks.0.ff.net.2") is True


def test_writer_hook_respects_writing_contextvar():
    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sparkstreamer_writer = lambda x: torch.ones_like(x) * 3.0

    mod = _Dummy()
    x = torch.zeros(2, 4)
    base = torch.ones(2, 4)
    assert torch.equal(_writer_hook(mod, (x,), base), base)
    with writing(True):
        assert torch.equal(_writer_hook(mod, (x,), base), base + 3.0)
    assert torch.equal(_writer_hook(mod, (x,), base), base)


def test_writing_context_propagates_to_transformer():
    assert av.is_writing() is False
    with writing(True):
        assert av.is_writing() is True
    assert av.is_writing() is False


@pytest.mark.parametrize(
    "extra",
    [
        {"sparkstreamer_condition": "condition.safetensors"},
        {"sparkstreamer_history": "gt", "sparkstreamer_history_path": "history.safetensors"},
        {"sparkstreamer_history_path": "history.safetensors"},
        {"sparkstreamer_history": "gt_video"},
    ],
)
def test_request_rejects_file_diagnostics_before_read(monkeypatch, extra):
    import safetensors.torch

    from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline

    def unexpected_read(*args, **kwargs):
        pytest.fail("request attempted a file read")

    monkeypatch.setattr(safetensors.torch, "load_file", unexpected_read)
    monkeypatch.setattr(pipeline.Path, "read_bytes", unexpected_read)
    monkeypatch.setattr(pipeline.Image, "open", unexpected_read)
    with pytest.raises(ValueError, match="offline"):
        pipeline.parse_request(
            {"prompt": "test"},
            SimpleNamespace(extra_args=extra),  # type: ignore[arg-type]
            height=256,
            width=256,
        )


def test_request_requires_decoded_image(monkeypatch):
    from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline

    prepared = SimpleNamespace(viewmats=torch.eye(4)[None])
    monkeypatch.setattr(pipeline, "prepare_camera", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(pipeline.Image, "open", lambda *_: pytest.fail("request opened a local image"))
    camera = {"schema": pipeline.CAMERA_SCHEMA, "c2w": [], "intrinsics": []}
    sampling = SimpleNamespace(extra_args={"camera": camera})
    prompt = {"prompt": "test", "multi_modal_data": {"image": "frame.png"}}
    with pytest.raises(ValueError, match="decoded PIL"):
        pipeline.parse_request(prompt, sampling, height=256, width=256)  # type: ignore[arg-type]
    prompt = {"prompt": "test", "multi_modal_data": {"image": pipeline.Image.new("RGB", (16, 16))}}
    request = pipeline.parse_request(prompt, sampling, height=256, width=256)  # type: ignore[arg-type]
    assert request.image.size == (256, 256)
