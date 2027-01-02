# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 AV chunking, RoLA dispatch, fastpath, and QAT."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    attention,
    rola,
)
from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    quantization as fake_quant,
)
from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    runtime as cache_module,
)
from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    transformer as av,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.quantization import QATMixedConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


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
def test_fast_current_row_attention_equals_the_full_forward():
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
    outputs = []
    for fast in (False, True):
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
        condition = int(layout.condition_indices.numel())
        q, k, v = (
            torch.randn(1, rows, heads, 128, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2, 3)
        )
        if fast:
            out = attention.av_current_attention(
                q[:, condition:],
                k[:, condition:],
                v[:, condition:],
                control=control,
                layer=0,
                condition_key=k[:, :condition],
                condition_value=v[:, :condition],
            )
        else:
            out = attention.sparkar_rollout_attention(q, k, v, control=control, layer=0)[:, condition:]
        outputs.append((out, cache.pending, cache.audio_pending))
    (full, full_video, full_audio), (fast_out, fast_video, fast_audio) = outputs
    assert torch.equal(fast_out, full)
    for full_staged, fast_staged in ((full_video, fast_video), (full_audio, fast_audio)):
        assert full_staged.keys() == fast_staged.keys() == {0}
        assert full_staged[0][0] == fast_staged[0][0] == index
        assert torch.equal(full_staged[0][1], fast_staged[0][1])
        assert torch.equal(full_staged[0][2], fast_staged[0][2])


def test_triton_kernel_runs_only_when_asked_for(monkeypatch):
    calls: list[str] = []

    def _record_triton(*_args, **_kwargs) -> str:
        calls.append("triton")
        return "t"

    def _record_legacy(*_args, **_kwargs) -> str:
        calls.append("legacy")
        return "l"

    monkeypatch.setattr(rola, "triton_block_sparse_attention", _record_triton)
    monkeypatch.setattr(rola, "sparse_attention", _record_legacy)
    query = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(1, 2, 64, 128))
    for provider, expected in (("auto", "legacy"), ("triton", "triton"), ("torch", "legacy")):
        config = rola.SparkARServingRoLaConfig(enabled=True, provider=provider, fallback="error")
        rola.dispatch_sparse_attention(
            query,
            query,
            query,
            None,
            None,
            config=config,
            query_padded=query,
            key_padded=query,
            prefix_rows=0,
            current_key_start=0,
        )
        assert calls[-1] == expected


def _pipeline(**rola_kwargs):
    attn = SimpleNamespace(num_kv_heads=8, num_heads=8, head_dim=128)
    transformer = SimpleNamespace(
        rola_config=rola.SparkARServingRoLaConfig(**rola_kwargs),
        _activation_dtype=torch.bfloat16,
        blocks=[SimpleNamespace(attn=attn)],
    )
    return SimpleNamespace(transformer=transformer, _relay_steps=0, _offload_blocks=0, _adaln_offload=False)


def test_fast_path_refuses_what_it_cannot_reproduce(monkeypatch):
    monkeypatch.setattr(attention, "_FUSE_ROPE_PROPE", False)
    assert "fuse_rope_prope" in (attention.supported(_pipeline()) or "")
    monkeypatch.setattr(attention, "_FUSE_ROPE_PROPE", True)
    for lowrank in (True, False):
        monkeypatch.setattr(rola, "_LOWRANK_ENABLED", lowrank)
        assert attention.supported(_pipeline(enabled=True, provider="triton")) is None
    assert attention.supported(_pipeline()) is None
    assert "provider=auto" in (attention.supported(_pipeline(enabled=True, provider="auto")) or "")
    relay = _pipeline()
    relay._relay_steps = 2
    assert "relay" in (attention.supported(relay) or "")


def test_resolve_quant_and_adaln_bf16_routing():
    trained = {"weight_format": "nvfp4", "activation_format": "nvfp4"}
    assert fake_quant.resolve_quant("auto", None) is None
    assert fake_quant.resolve_quant("auto", trained).weight_format == "nvfp4"
    assert fake_quant.resolve_quant("off", trained) is None
    assert fake_quant.resolve_quant("on", trained).weight_format == "nvfp4"
    with pytest.raises(ValueError, match="needs a QAT-trained checkpoint"):
        fake_quant.resolve_quant("on", None)

    config = QATMixedConfig()
    assert config.quantizes_prefix("transformer_blocks.0.adaln_proj") is False
    assert config.quantizes_prefix("transformer_blocks.0.attn.to_q") is True
    assert config.quantizes_prefix("transformer_blocks.0.ff.net.2") is True


def test_writer_hook_respects_writing_contextvar():
    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import _writer_hook, writing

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


def test_writing_context_propagates_to_attention_and_transformer():
    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import writing

    fast = SimpleNamespace(sgf_plus=True)
    assert attention.is_writing() is False
    assert av.is_writing() is False
    assert attention.role(fast) is False

    with writing(True):
        assert attention.is_writing() is True
        assert av.is_writing() is True
        assert attention.role(fast) is True

    assert attention.is_writing() is False
    assert av.is_writing() is False
    assert attention.role(fast) is False

    with attention.writing(True):
        assert attention.is_writing() is True
        assert av.is_writing() is True
    assert attention.is_writing() is False


def test_host_window_waits_for_previous_copy_before_reusing_slot():
    stager = object.__new__(cache_module._HostWindowStager)
    key = torch.ones(1, 1, 1, 1)
    pinned = torch.zeros_like(key)

    class PreviousCopy:
        def synchronize(self):
            assert pinned.item() == 0
            raise TimeoutError("copy still in flight")

    stager.ready = [PreviousCopy(), None]
    stager.width = 1
    stager.pin = [(pinned, pinned)]
    with pytest.raises(TimeoutError, match="copy still in flight"):
        stager.prefetch(2, [(0, key, key)], None)
    assert pinned.item() == 0


def test_failed_writer_does_not_affect_next_projection():
    from vllm_omni.diffusion.models.sparkstreamer_h3 import checkpoint

    class Projection(torch.nn.Module):
        def forward(self, x):
            if x.item() < 0:
                raise RuntimeError("projection failed")
            return x * 2

    projection = Projection()
    projection.sparkstreamer_lora_writer = torch.nn.Identity()
    checkpoint._install_writer_hooks(projection)
    x = torch.tensor([3.0])
    with checkpoint.writing(True):
        with pytest.raises(RuntimeError, match="projection failed"):
            projection(-x)
        assert "_sparkar_writer_input" not in vars(projection)
    torch.testing.assert_close(projection(x), Projection()(x))
    with checkpoint.writing(True):
        torch.testing.assert_close(projection(x), Projection()(x) + x)


def test_visible_window_matches_uncached_across_writer_switch(monkeypatch):
    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import writing

    windows: dict[int, dict[str, Any]] = {}
    for writer in (False, True, False):
        prefix = torch.full((1, 2, 1, 1), 2.0 if writer else 1.0)
        parts = dict(
            prefix_key=prefix,
            history_keys=[prefix + 1],
            current_key=prefix + 2,
            prefix_value=prefix + 3,
            history_values=[prefix + 4],
            current_value=prefix + 5,
        )
        with writing(writer):
            monkeypatch.setattr(attention, "_VISIBLE_ENABLED", False)
            expected = attention.visible_window(0, 1, windows=windows, **parts)
            monkeypatch.setattr(attention, "_VISIBLE_ENABLED", True)
            actual = attention.visible_window(0, 1, windows=windows, **parts)
            torch.testing.assert_close(actual, expected)
