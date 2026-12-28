# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for the TaoMate-H3 streaming port."""

from __future__ import annotations

import json
from contextlib import contextmanager
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from vllm_omni.diffusion.models.taomate_h3 import geometry as geo
from vllm_omni.diffusion.models.taomate_h3.kv_cache import (
    AUDIO_TOKEN_TAG,
    TEXT_TOKEN_TAG,
    VIDEO_TOKEN_TAG,
    TaoMateKVHistory,
)
from vllm_omni.diffusion.models.taomate_h3.lora import (
    TaoMateLoRAError,
    prepare_taomate_lora,
    taomate_lora_targets,
)
from vllm_omni.diffusion.models.taomate_h3.packed import (
    prompt_rope_start,
    taomate_audio_only_frozen_prefix_packed_layout,
    taomate_audio_only_packed_layout,
    taomate_phase_packed_layout,
)
from vllm_omni.diffusion.models.taomate_h3.schedule import (
    euler_eta0_update_,
    student_sigmas,
    teacher_sigmas,
    time_shift_sigmas,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

# ----------------------------------------------------------------------------
# geometry


def test_direct_plan_matches_the_official_request_geometry() -> None:
    plan = geo.direct_5s_plan()
    assert plan.native_frame_count == 124
    assert [p.frame_count for p in plan.phases] == [39, 34, 34, 17]
    assert [p.video_latent_count for p in plan.phases] == [12, 10, 10, 5]
    assert plan.video_latent_count == 37
    assert plan.audio_latent_count == 207
    assert [p.audio_latent_start for p in plan.phases] == [0, 65, 122, 178]


def test_continuation_plan_has_steady_geometry_and_rounded_audio() -> None:
    first = geo.request_plan(1)
    assert first.native_frame_count == 119
    assert [p.video_latent_count for p in first.phases] == [10, 10, 10, 5]
    assert first.audio_latent_count in (198, 199)
    # Audio boundaries are rounded on the global timeline: request k starts at
    # frame 124 + 119 (k - 1).
    for k in (1, 2, 5, 12):
        plan = geo.request_plan(k)
        start_frame = 124 + 119 * (k - 1)
        expected = geo.audio_latent_boundary(start_frame + 119) - geo.audio_latent_boundary(start_frame)
        assert plan.audio_latent_count == expected
        assert plan.phases[0].audio_latent_start == 0


def test_video_temporal_positions_follow_the_release_spacing() -> None:
    assert geo.video_temporal_position(0) == 0
    assert geo.video_temporal_position(1) == Fraction(5, 3)
    assert geo.video_temporal_position(2) == Fraction(5, 3) * 5
    # Five latents span 17 frames * 5/3 = 85/3 RoPE units.
    assert geo.video_temporal_position(5) == Fraction(85, 3)


def test_canvas_geometry_and_frame_budget() -> None:
    canvas = geo.CanvasGeometry(height=864, width=480)
    assert (canvas.latent_h, canvas.latent_w, canvas.frame_rows) == (54, 30, 405)
    with pytest.raises(ValueError):
        geo.CanvasGeometry(height=720, width=1280)
    assert geo.phases_for_frames(1) == 4
    assert geo.phases_for_frames(124) == 4
    assert geo.phases_for_frames(125) == 8
    assert geo.phases_for_frames(124 + 119 * 3) == 16


# ----------------------------------------------------------------------------
# schedules


def test_student_and_teacher_sigma_ladders() -> None:
    video, audio = student_sigmas()
    assert len(video) == len(audio) == 4
    assert video[0] == pytest.approx(1.0) and video[-1] == pytest.approx(0.0)
    full = time_shift_sigmas(num_steps=50, shift_scale=12.0)
    assert video == [full[0], full[16], full[33], full[49]]
    t_video, t_audio = teacher_sigmas()
    assert len(t_video) == len(t_audio) == 10
    assert t_video[3] > t_audio[3]  # video shift 12 keeps more noise than audio shift 3


def test_euler_eta0_update_matches_reference_formula() -> None:
    state = torch.randn(7, 4)
    velocity = torch.randn(7, 4)
    sigma, sigma_next = 0.7, 0.3
    expected_denoised = state + sigma * velocity
    expected = (sigma_next / sigma) * state + (1 - sigma_next / sigma) * expected_denoised
    out = euler_eta0_update_(state.clone(), velocity, sigma_curr=sigma, sigma_next=sigma_next)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------
# packed layouts


def test_phase_layout_times_sit_on_the_global_timeline() -> None:
    plan = geo.request_plan(1)
    phase = plan.phases[2]
    text_len = 11
    origin = 17  # first request's text length
    video_offset, audio_offset = 37, 207
    packed = taomate_phase_packed_layout(
        text_len=text_len,
        phase=phase,
        latent_h=54,
        latent_w=30,
        media_time_origin=origin,
        video_latent_offset=video_offset,
        audio_latent_offset=audio_offset,
    )
    seq_len = int(packed["seq_len"])
    used = text_len + 2 * phase.audio_latent_count + phase.video_latent_count * 405
    assert seq_len % 64 == 0 and seq_len >= used
    assert int(packed["cu_seqlens"][1]) == used
    grid = packed["img_position_ids"]
    text_pos = packed["text_pos"].view(-1)
    start = prompt_rope_start(text_len=text_len, media_time_origin=origin, video_latent_offset=video_offset)
    assert grid[text_pos[0], 0].item() == pytest.approx(start)
    assert grid[text_pos[-1], 0].item() == pytest.approx(start + text_len - 1)
    first_video_row = packed["img_pos"].view(-1)[0]
    expected_video_time = float(origin + geo.video_temporal_position(video_offset + phase.video_latent_start))
    assert grid[first_video_row, 0].item() == pytest.approx(expected_video_time)
    audio_pos = packed["audio_pos"].view(-1).view(2, phase.audio_latent_count)
    assert grid[audio_pos[0, 0], 0].item() == pytest.approx(origin + audio_offset + phase.audio_latent_start)
    assert grid[audio_pos[1, -1], 0].item() == pytest.approx(origin + audio_offset + phase.audio_latent_stop - 1)
    tags = packed["token_tags"]
    assert (tags[text_pos] == TEXT_TOKEN_TAG).all()
    assert (tags[packed["audio_pos"].view(-1)] == AUDIO_TOKEN_TAG).all()
    assert (tags[packed["img_pos"].view(-1)] == VIDEO_TOKEN_TAG).all()
    assert (tags[used:] == -1).all()


@pytest.mark.parametrize("text_len", [9, 34])
def test_audio_only_layouts(text_len) -> None:
    plain = taomate_audio_only_packed_layout(text_len=text_len, audio_t=207, latent_h=54, latent_w=30)
    assert plain["img_pos"].numel() == 0 and plain["update_mask"].numel() == 0
    assert plain["audio_pos"].numel() == 2 * 207
    assert plain["audio_update_mask"].all()
    assert int(plain["cu_seqlens"][1]) == text_len + 414
    frozen = taomate_audio_only_frozen_prefix_packed_layout(
        text_len=text_len,
        ref_audio_t=40,
        audio_t=198,
        latent_h=54,
        latent_w=30,
        reference_time_start=text_len + 207 - 40,
        target_time_start=text_len + 207,
    )
    mask = frozen["audio_update_mask"]
    assert mask.shape[0] == 2 * (40 + 198)
    assert not mask[:80].any() and mask[80:].all()
    grid = frozen["img_position_ids"]
    audio_pos = frozen["audio_pos"].view(-1)
    assert grid[audio_pos[0], 0].item() == pytest.approx(text_len + 207 - 40)
    assert grid[audio_pos[80], 0].item() == pytest.approx(text_len + 207)


def test_audio_only_shared_builder_rejects_visual_prefixes() -> None:
    from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks

    with pytest.raises(ValueError, match="audio-only"):
        minimax_h3_packed_sequence_ref2va_blocks(
            text_len=9,
            latent_t=0,
            latent_h=54,
            latent_w=30,
            audio_t=198,
            ref_blocks=({"kind": "image", "latent_h": 54, "latent_w": 30},),
        )


# ----------------------------------------------------------------------------
# KV cache


def _segmented_cache(*, num_layers=2, heads=2, head_dim=4, capacity=80):
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
    from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
    from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

    pool = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=16, window_chunks=1, gpu_memory_fraction=0.01),
        num_layers=num_layers,
        num_kv_heads=heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
        block_size=16,
        max_model_len=100000,
        available_bytes=128 * 1024**2,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=1,
        device=torch.device("cpu"),
        segmented=ARDiffusionSegmentedKVSpec(
            block_size=16,
            max_retained_tokens=capacity,
            max_retained_segments=5,
            max_pending_tokens=capacity,
            max_pending_segments=2,
            initial_staging_tokens=capacity * 2 + 8,
        ),
    )
    state = ARDiffusionKVState(pool, "test", {"main": pool.begin_request("test")}, num_layers=num_layers)
    return state, state.segmented("main")


def test_segmented_retention_matches_dense_history_over_thirteen_windows():
    torch.manual_seed(1)
    state, cache = _segmented_cache()
    ledger = TaoMateKVHistory(lambda: cache)
    reference: list[tuple[torch.Tensor, torch.Tensor]] = []
    try:
        for window in range(13):
            if window == 12:
                expected_drop = sum(pair[0].shape[0] for pair in reference[-2:])
                assert ledger.drop_audio_history() == expected_drop
                reference = [(a[:0], v) for a, v in reference]
            for phase in range(4):
                audio, video, text = (
                    3 + ((window + phase) % 3),
                    (12 if not reference else 10) if phase == 0 else (10, 10, 5)[phase - 1],
                    3,
                )
                cache.prepare_layer_views(media_tokens=audio + video, condition_tokens=text)
                if len(reference) <= 2:
                    retained = [tensor for pair in reference for tensor in pair]
                else:
                    retained = [reference[0][1]] + [tensor for pair in reference[-2:] for tensor in pair]
                expected_history = torch.cat(retained) if retained else torch.empty(0, 2, 2, 4, dtype=torch.bfloat16)
                assert cache.history_tokens == expected_history.shape[0]
                media = torch.randn(audio + video, 2, 2, 4, dtype=torch.bfloat16)
                condition = torch.randn(text, 2, 2, 4, dtype=torch.bfloat16)
                for noisy in range(3):
                    for layer in range(2):
                        k, v = cache.assemble(layer, condition[:, 0], condition[:, 1], media[:, 0], media[:, 1])
                        torch.testing.assert_close(k[: cache.history_tokens], expected_history[:, 0], rtol=0, atol=0)
                        torch.testing.assert_close(v[: cache.history_tokens], expected_history[:, 1], rtol=0, atol=0)
                        torch.testing.assert_close(
                            k[cache.history_tokens :], torch.cat((media[:, 0], condition[:, 0])), rtol=0, atol=0
                        )
                    assert ledger.committed_phases == window * 4 + phase
                ledger.begin_commit(audio_tokens=audio, video_tokens=video)
                for layer in range(2):
                    cache.assemble(layer, condition[:, 0], condition[:, 1], media[:, 0], media[:, 1])
                    cache.stage(layer)
                ledger.commit()
                reference.append((media[:audio].clone(), media[audio:].clone()))
        assert ledger.committed_phases == 52
    finally:
        state.close()


def test_segmented_failed_commit_rolls_back_without_advancing_model_history():
    state, cache = _segmented_cache()
    ledger = TaoMateKVHistory(lambda: cache)
    try:
        cache.prepare_layer_views(media_tokens=5, condition_tokens=1)
        ledger.begin_commit(audio_tokens=2, video_tokens=3)
        x = torch.ones(5, 2, 4, dtype=torch.bfloat16)
        cache.assemble(0, x[:1], x[:1], x, x)
        cache.stage(0)
        with pytest.raises(RuntimeError):
            ledger.commit()
        assert ledger.committed_phases == 0 and cache.history_tokens == 0
        ledger.rollback()
        ledger.begin_commit(audio_tokens=2, video_tokens=3)
        for layer in range(2):
            cache.assemble(layer, x[:1], x[:1], x, x)
            cache.stage(layer)
        ledger.commit()
        assert ledger.committed_phases == 1 and cache.history_tokens == 5
    finally:
        state.close()


# ----------------------------------------------------------------------------
# attention compatibility


@pytest.fixture
def vdn_window():
    from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout

    return VDNLayout(
        used=2,
        text_len=1,
        video_start=1,
        num_frames=1,
        frame_height=1,
        frame_width=1,
        chunk=1,
        radius=0,
    )


@pytest.mark.parametrize("refiner", [False, True], ids=["teacher", "refiner"])
@pytest.mark.parametrize("with_vdn", [False, True])
def test_attention_preserves_upstream_vdn_argument_on_base_path(monkeypatch, vdn_window, refiner, with_vdn):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import (
        MiniMaxH3Attention,
        StreamContext,
        TaoMateH3StreamingAttention,
        stream_context,
    )

    attention = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attention)
    attention.layer_name = None if refiner else "blocks.0.attn"
    hidden = torch.zeros(2, 4)
    base_forward = Mock(return_value=hidden)
    monkeypatch.setattr(MiniMaxH3Attention, "forward", base_forward)
    window = vdn_window if with_vdn else None
    # The teacher has no streaming context; a refiner must use base attention
    # even when the surrounding student forward has installed one.
    context = stream_context(Mock(spec=StreamContext)) if refiner else nullcontext()
    with context:
        output = attention(
            hidden,
            rope_table=None,
            cu_seqlens=torch.tensor([0, 2]),
            max_seqlen=2,
            vdn_window=window,
        )
    assert output is hidden
    assert base_forward.call_args.kwargs["vdn_window"] is window


def _streaming_rows(query_rows: int, kv_rows: int, *, heads: int = 2, head_dim: int = 8):
    generator = torch.Generator().manual_seed(8301)
    query = torch.randn(query_rows, 3, heads, head_dim, generator=generator).unbind(1)[0]
    key = torch.randn(kv_rows, heads, head_dim, generator=generator)
    value = torch.randn(kv_rows, heads, head_dim, generator=generator)
    return query, key, value


@pytest.mark.parametrize(("query_rows", "kv_rows"), [(7, 7), (5, 11)], ids=["condition", "media"])
def test_platform_attention_runs_one_tnd_document_through_the_ascend_backend(monkeypatch, query_rows, kv_rows):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.attention import layer as layer_mod
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
    from vllm_omni.diffusion.models.taomate_h3 import attention as streaming
    from vllm_omni.platforms import current_omni_platform

    heads, head_dim = 2, 8
    scale = head_dim**-0.5
    query, key, value = _streaming_rows(query_rows, kv_rows, heads=heads, head_dim=head_dim)
    assert not query.is_contiguous()
    expected = streaming._dense_attention(query, key, value, scale=scale, flash_attn_func=None)

    def varlen_kernel(q, k, v, cu_seqlens_q, cu_seqlens_k, *, softmax_scale):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert (cu_seqlens_q, cu_seqlens_k) == ([0, query_rows], [0, kv_rows])
        return streaming._dense_attention(q, k, v, scale=softmax_scale, flash_attn_func=None)

    kernel = Mock(side_effect=varlen_kernel)
    dense = Mock()
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    monkeypatch.setitem(
        sys.modules, "mindiesd", SimpleNamespace(attention_forward=dense, attention_forward_varlen=kernel)
    )
    monkeypatch.setattr(layer_mod, "get_attn_backend_for_role", lambda **_: (FlashAttentionBackend, None))
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)

    attention = streaming._build_platform_attention(
        num_heads=heads, head_dim=head_dim, softmax_scale=scale, prefix="blocks.0.attn.stream"
    )
    actual = streaming._platform_dense_attention(attention, query, key, value)

    assert (attention.role, attention.role_category) == ("taomate_h3.stream", "self")
    assert attention.skip_sequence_parallel
    torch.testing.assert_close(actual, expected)
    kernel.assert_called_once()
    assert kernel.call_args.kwargs == {"softmax_scale": scale}
    dense.assert_not_called()


def test_dense_attention_keeps_cpu_rows_off_the_platform_layer():
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import _dense_attention

    query, key, value = (rows.to(torch.bfloat16) for rows in _streaming_rows(5, 11))
    platform_attention = Mock()
    expected = _dense_attention(query, key, value, scale=0.5, flash_attn_func=None)

    actual = _dense_attention(query, key, value, scale=0.5, flash_attn_func=None, platform_attention=platform_attention)

    platform_attention.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("query_rows", "kv_rows"), [(7, 7), (5, 11)], ids=["condition", "media"])
def test_dense_attention_runs_one_unpadded_document_through_requested_fa3(query_rows, kv_rows):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import _dense_attention

    query, key, value = _streaming_rows(query_rows, kv_rows)
    assert not query.is_contiguous() and query.stride(-1) == 1
    expected = _dense_attention(query, key, value, scale=0.25, flash_attn_func=None)

    def varlen_kernel(*, q, k, v, softmax_scale, **_):
        return _dense_attention(q, k, v, scale=softmax_scale, flash_attn_func=None)

    kernel = Mock(side_effect=varlen_kernel)
    dense, platform_attention = Mock(), Mock()

    actual = _dense_attention(
        query,
        key,
        value,
        scale=0.25,
        flash_attn_func=dense,
        platform_attention=platform_attention,
        fa3_varlen_func=kernel,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dense.assert_not_called()
    platform_attention.assert_not_called()
    kernel.assert_called_once()
    assert not kernel.call_args.args
    kwargs = dict(kernel.call_args.kwargs)
    # The strided rows reach the kernel without a copy.
    assert kwargs.pop("q") is query and kwargs.pop("k") is key and kwargs.pop("v") is value
    bounds_q, bounds_k = kwargs.pop("cu_seqlens_q"), kwargs.pop("cu_seqlens_k")
    assert bounds_q.dtype == bounds_k.dtype == torch.int32
    assert (bounds_q.tolist(), bounds_k.tolist()) == ([0, query_rows], [0, kv_rows])
    assert kwargs == {
        "max_seqlen_q": query_rows,
        "max_seqlen_k": kv_rows,
        "softmax_scale": 0.25,
        "causal": False,
        "fa_version": 3,
    }


def _stream_fa3_probes(monkeypatch, *, major=9, resolve=None, dispatcher="kernel"):
    """Replace every probe of ``_stream_fa3`` and give it a cache of its own."""
    from functools import lru_cache
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.attention.backends.utils import fa
    from vllm_omni.diffusion.models.taomate_h3 import attention as streaming

    kernel = Mock(name="vllm_flash_attn_varlen")
    probes = SimpleNamespace(
        kernel=kernel,
        capability=Mock(return_value=(major, 0)),
        resolve=Mock(return_value=3) if resolve is None else Mock(side_effect=resolve),
        dispatcher=Mock(return_value=kernel if dispatcher == "kernel" else None),
        logger=Mock(),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", probes.capability)
    monkeypatch.setattr(fa, "resolve_vllm_flash_attn_version", probes.resolve)
    monkeypatch.setattr(fa, "_vllm_flash_attn_varlen", probes.dispatcher)
    monkeypatch.setattr(streaming, "logger", probes.logger)
    # A private cache: nothing resolved here outlives the test.
    monkeypatch.setattr(streaming, "_stream_fa3", lru_cache(maxsize=16)(streaming._stream_fa3.__wrapped__))
    return streaming, probes


def test_stream_fa3_resolves_bundled_fa3_once_per_sm90_device(monkeypatch):
    streaming, probes = _stream_fa3_probes(monkeypatch)
    first, second = torch.device("cuda", 0), torch.device("cuda", 1)

    assert streaming._stream_fa3(first, torch.bfloat16) is probes.kernel
    assert streaming._stream_fa3(first, torch.bfloat16) is probes.kernel
    probes.capability.assert_called_once_with(first)
    probes.resolve.assert_called_once_with(3)
    probes.logger.info.assert_called_once()

    assert streaming._stream_fa3(second, torch.bfloat16) is probes.kernel
    assert [call.args for call in probes.capability.call_args_list] == [(first,), (second,)]
    probes.logger.warning.assert_not_called()


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.bfloat16), ("cuda:0", torch.float16), ("cuda:0", torch.float32)],
    ids=["cpu", "fp16", "fp32"],
)
def test_stream_fa3_leaves_other_devices_and_dtypes_alone(monkeypatch, device, dtype):
    streaming, probes = _stream_fa3_probes(monkeypatch)

    assert streaming._stream_fa3(torch.device(device), dtype) is None

    probes.capability.assert_not_called()
    probes.resolve.assert_not_called()
    probes.dispatcher.assert_not_called()
    probes.logger.warning.assert_not_called()


@pytest.mark.parametrize(
    ("probe_kwargs", "resolves"),
    [
        ({"major": 8}, False),
        ({"major": 10}, False),
        ({"resolve": RuntimeError("FlashAttention 3 is unavailable on this device")}, True),
        ({"resolve": ImportError("No module named 'vllm.vllm_flash_attn'")}, True),
        ({"dispatcher": None}, True),
    ],
    ids=["sm80", "sm100", "fa3-unsupported", "fa3-missing", "no-dispatcher"],
)
def test_stream_fa3_reports_an_unavailable_kernel_once(monkeypatch, probe_kwargs, resolves):
    streaming, probes = _stream_fa3_probes(monkeypatch, **probe_kwargs)
    device = torch.device("cuda", 0)

    assert streaming._stream_fa3(device, torch.bfloat16) is None
    assert streaming._stream_fa3(device, torch.bfloat16) is None

    probes.capability.assert_called_once_with(device)
    assert probes.resolve.call_count == int(resolves)
    probes.logger.warning.assert_called_once()
    probes.logger.info.assert_not_called()


@pytest.mark.parametrize("is_npu", [False, True], ids=["other", "npu"])
def test_streaming_attention_builds_the_platform_layer_only_on_npu(monkeypatch, is_npu):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3 import attention as streaming
    from vllm_omni.platforms import current_omni_platform

    def base_init(self, *, prefix):
        nn.Module.__init__(self)
        self.num_heads, self.head_dim, self.softmax_scale, self._prefix = 8, 4, 0.5, prefix

    platform_attention = nn.Identity()
    build = Mock(return_value=platform_attention)
    monkeypatch.setattr(streaming.MiniMaxH3Attention, "__init__", base_init)
    monkeypatch.setattr(streaming, "_ulysses_state", lambda: (4, 0, None))
    monkeypatch.setattr(streaming, "_resolve_flash_attention", lambda: None)
    monkeypatch.setattr(streaming, "_build_platform_attention", build)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: is_npu)

    attention = streaming.TaoMateH3StreamingAttention(prefix="blocks.3.attn")

    if is_npu:
        assert attention.platform_attention is platform_attention
        build.assert_called_once_with(num_heads=2, head_dim=4, softmax_scale=0.5, prefix="blocks.3.attn.stream")
    else:
        assert attention.platform_attention is None
        build.assert_not_called()


def test_streaming_attention_rejects_vdn_before_running_kernels(vdn_window):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import (
        StreamContext,
        TaoMateH3StreamingAttention,
        stream_context,
    )

    attention = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attention)
    attention.layer_name = "blocks.0.attn"
    with stream_context(Mock(spec=StreamContext)), pytest.raises(ValueError, match="does not support VDN windows"):
        attention(
            torch.zeros(2, 4),
            rope_table=None,
            cu_seqlens=torch.tensor([0, 2]),
            max_seqlen=2,
            vdn_window=vdn_window,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reference_kv_state": object()},
        {"reference_kv_compact": True},
        {"reference_kv_layer_index": 3},
    ],
    ids=["state", "compact", "layer_index"],
)
def test_streaming_attention_rejects_reference_kv_reuse(kwargs):
    """Any reference-KV request inside a streaming context fails fast, including
    a lone ``reference_kv_layer_index`` that the guard previously ignored."""
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import (
        StreamContext,
        TaoMateH3StreamingAttention,
        stream_context,
    )

    attention = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attention)
    attention.layer_name = "blocks.0.attn"
    with (
        stream_context(Mock(spec=StreamContext)),
        pytest.raises(ValueError, match="does not support reference KV reuse"),
    ):
        attention(
            torch.zeros(2, 4),
            rope_table=None,
            cu_seqlens=torch.tensor([0, 2]),
            max_seqlen=2,
            **kwargs,
        )


def test_dit_block_without_reference_kv_runs_streaming_attention():
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTBlock
    from vllm_omni.diffusion.models.taomate_h3.attention import (
        StreamContext,
        TaoMateH3StreamingAttention,
        stream_context,
    )

    # Exercise both forward methods without model weights or accelerator kernels.
    hidden = torch.ones(2, 4)
    block = object.__new__(MiniMaxH3DiTBlock)
    nn.Module.__init__(block)
    block.layer_index = 3
    block.adaln_proj = Mock(return_value=(torch.zeros(1, 4),) * 6)
    block.norm1 = block.norm2 = Mock(weight=torch.ones(4), variance_epsilon=1e-6)
    block.mlp = nn.Identity()
    attn = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attn)
    block.attn = attn
    attn.layer_name = "blocks.3.attn"
    attn.ulysses_world_size = attn.num_heads = 1
    attn.head_dim = 4
    qkv = hidden.unsqueeze(1)
    attn._project_qkv = Mock(return_value=(qkv, qkv, qkv, None, None))
    attn._streaming_attention = Mock(return_value=qkv)
    attn.out_proj = Mock(return_value=(hidden, None))

    context = Mock(spec=StreamContext)
    with stream_context(context):
        result = block(
            hidden,
            t_emb=torch.zeros(1, 4),
            combined_indices=torch.zeros(2, dtype=torch.long),
            rope_table=torch.ones(2, 4),
            cu_seqlens=torch.tensor([0, 2]),
            max_seqlen=2,
            packed_total=2,
        )
    attn._streaming_attention.assert_called_once_with(qkv, qkv, qkv, context)
    torch.testing.assert_close(result, hidden)


def test_streaming_attention_forwards_reference_kv_kwargs_on_base_path(monkeypatch):
    """Outside a streaming context (refiner / teacher path) the three
    reference-KV kwargs reach ``MiniMaxH3Attention.forward`` unchanged."""
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3.attention import (
        MiniMaxH3Attention,
        TaoMateH3StreamingAttention,
    )

    attention = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attention)
    attention.layer_name = None
    hidden = torch.zeros(2, 4)
    base_forward = Mock(return_value=hidden)
    monkeypatch.setattr(MiniMaxH3Attention, "forward", base_forward)
    kv_state = object()
    output = attention(
        hidden,
        rope_table=None,
        cu_seqlens=torch.tensor([0, 2]),
        max_seqlen=2,
        reference_kv_state=kv_state,
        reference_kv_layer_index=3,
        reference_kv_compact=False,
    )
    assert output is hidden
    assert base_forward.call_args.kwargs["reference_kv_state"] is kv_state
    assert base_forward.call_args.kwargs["reference_kv_layer_index"] == 3
    assert base_forward.call_args.kwargs["reference_kv_compact"] is False


# ----------------------------------------------------------------------------
# LoRA adapter


class _TinyArch:
    num_layers = 1
    token_refiner_num_layers = 1
    num_attention_heads = 2
    attention_head_dim = 4
    hidden_size = 8
    ffn_hidden_size = 6


class _TupleLinear(nn.Linear):
    """A linear returning ``(out, bias)`` like vLLM's parallel linears."""

    def forward(self, x: torch.Tensor):  # type: ignore[override]
        return super().forward(x), None


def _tiny_transformer() -> nn.Module:
    arch = _TinyArch()
    inner = arch.num_attention_heads * arch.attention_head_dim
    model = nn.Module()
    model.arch = arch
    for block in ("token_refiner.blocks.0", "blocks.0"):
        parent = model
        for part in block.split("."):
            child = getattr(parent, part, None)
            if child is None:
                child = nn.Module()
                parent.add_module(part, child)
            parent = child
        attn = nn.Module()
        attn.qkv_proj = _TupleLinear(arch.hidden_size, 3 * inner, bias=False)
        attn.out_proj = _TupleLinear(inner, arch.hidden_size, bias=False)
        mlp = nn.Module()
        mlp.fc1 = _TupleLinear(arch.hidden_size, 2 * arch.ffn_hidden_size, bias=False)
        mlp.fc2 = _TupleLinear(arch.ffn_hidden_size, arch.hidden_size, bias=False)
        parent.add_module("attn", attn)
        parent.add_module("mlp", mlp)
    return model


def _write_adapter(tmp_path, model: nn.Module, rank: int = 3, alpha: float = 6.0) -> str:
    tensors = {}
    modules = dict(model.named_modules())
    for target in taomate_lora_targets(num_blocks=1, num_refiner_blocks=1):
        weight = modules[target].weight
        out_features, in_features = weight.shape
        tensors[f"{target}.lora_a"] = torch.randn(rank, in_features)
        tensors[f"{target}.lora_b"] = torch.randn(out_features, rank)
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"rank": rank, "alpha": alpha}))
    return str(tmp_path)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_native_lora_preserves_fused_rows_and_unscaled_bf16_factors(tmp_path, scale) -> None:
    torch.manual_seed(0)
    model = _tiny_transformer()
    adapter_dir = _write_adapter(tmp_path, model, rank=3, alpha=3 * scale)
    lora, peft, bank = prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"))
    assert peft.r == 3 and peft.lora_alpha == 3 * scale
    assert len(lora.loras) == 8 and bank is None
    assert set(peft.target_modules) == set(lora.loras)
    assert lora.clone(42).id == 42
    artifact = load_file(str(tmp_path / "adapter_model.safetensors"))
    for name, weights in lora.loras.items():
        target = name.removeprefix("transformer.")
        assert weights.scaling == scale
        assert weights.lora_a.dtype == weights.lora_b.dtype == torch.bfloat16
        # Neither QKV/fc1 row order nor B's numerical values may change here.
        assert torch.equal(weights.lora_a, artifact[f"{target}.lora_a"].bfloat16())
        assert torch.equal(weights.lora_b, artifact[f"{target}.lora_b"].bfloat16())
        assert not model.get_submodule(target)._forward_hooks


@pytest.mark.parametrize("artifact", ["peft_keys", "incomplete_inventory", "corrupt_file", "missing_file"])
def test_native_lora_rejects_unrelated_or_unreadable_artifacts(tmp_path, artifact) -> None:
    model = _tiny_transformer()
    _write_adapter(tmp_path, model)
    path = tmp_path / "adapter_model.safetensors"
    if artifact == "peft_keys":
        save_file({"blocks.0.attn.qkv_proj.lora_A.weight": torch.zeros(3, 8)}, str(path))
    elif artifact == "incomplete_inventory":
        tensors = {key: value for key, value in load_file(str(path)).items() if not key.startswith("blocks.0.mlp.fc2")}
        save_file(tensors, str(path))
    elif artifact == "corrupt_file":
        path.write_bytes(b"not a safetensors file")
    else:
        path.unlink()
    match = "inventory" if artifact in {"peft_keys", "incomplete_inventory"} else "cannot read"
    with pytest.raises(TaoMateLoRAError, match=match):
        prepare_taomate_lora(tmp_path, transformer=model, device=torch.device("cpu"))


@contextmanager
def _native_manager_case(tmp_path, monkeypatch, *, merge, scale, device="cpu"):
    """Exercise a native artifact and production bindings with tiny real linears."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
    from vllm_omni.diffusion.models.taomate_h3.audio_teacher import TaoMateAudioTeacher
    from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline

    device = torch.device(device)
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    if device.type == "cpu":
        monkeypatch.setattr(
            linear,
            "dispatch_unquantized_gemm",
            lambda *_args, **_kwargs: lambda _layer, x, weight, bias=None: torch.nn.functional.linear(x, weight, bias),
        )
    with set_current_vllm_config(VllmConfig()):
        torch.manual_seed(17)
        transformer = _tiny_transformer()
        originals = {}
        for target in taomate_lora_targets(num_blocks=1, num_refiner_blocks=1):
            parent_name, _, leaf = target.rpartition(".")
            parent = transformer.get_submodule(parent_name)
            old = getattr(parent, leaf)
            if leaf == "qkv_proj":
                layer = linear.QKVParallelLinear(8, 4, 2, bias=False, params_dtype=torch.bfloat16)
            elif leaf == "fc1":
                layer = linear.MergedColumnParallelLinear(8, [6, 6], bias=False, params_dtype=torch.bfloat16)
            else:
                layer = linear.RowParallelLinear(
                    old.in_features, old.out_features, bias=False, params_dtype=torch.bfloat16
                )
            layer.to(device=device)
            layer.weight.data.copy_(old.weight)
            setattr(parent, leaf, layer)
            originals[f"transformer.{target}"] = layer
        adapter_dir = _write_adapter(tmp_path, transformer, rank=8, alpha=8 * scale)
        prepared = prepare_taomate_lora(adapter_dir, transformer=transformer, device=device, merge=merge)
        pipeline = TaoMateH3Pipeline.__new__(TaoMateH3Pipeline)
        nn.Module.__init__(pipeline)
        pipeline.transformer = transformer
        pipeline._tm_prepared_lora = prepared
        pipeline._tm_lora_manager = None
        pipeline._tm_teacher_graph = pipeline._tm_text_graph = None
        pipeline._tm_teacher = TaoMateAudioTeacher(transformer, manager=None, device=device)
        pipeline._turbo_lora_specs = {}
        pipeline._native_lora_specs = {}
        base = {name: layer.weight for name, layer in originals.items()}
        manager = DiffusionLoRAManager(pipeline, device, torch.bfloat16, lora_path=adapter_dir, lora_scale=0.0)
        try:
            yield pipeline, manager, prepared, base, originals
        finally:
            manager.close()


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_native_artifact_uses_real_manager_and_preserves_teacher(tmp_path, monkeypatch, merge, scale) -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class MatmulCount(TorchDispatchMode):
        def __init__(self):
            self.mm = self.addmm = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.mm += func._schema.name in {"aten::linear", "aten::matmul", "aten::mm"}
            self.addmm += func._schema.name in {"aten::addmm_", "aten::addmm"}
            return func(*args, **(kwargs or {}))

    with _native_manager_case(tmp_path, monkeypatch, merge=merge, scale=scale) as case:
        pipeline, manager, prepared, base, originals = case
        assert pipeline._lora_manager_ref() is manager
        assert pipeline._tm_teacher.manager is manager and pipeline._tm_prepared_lora is None

        def unexpected_reload(*args, **kwargs):
            pytest.fail("teacher/request transition reloaded or rebound the fixed adapter")

        monkeypatch.setattr(manager, "_load_adapter", unexpected_reload)
        monkeypatch.setattr(manager, "_bind_adapter_weights", unexpected_reload)
        manager.set_request_adapter(None, 0.0)
        with torch.inference_mode():
            for name, original in originals.items():
                layer = pipeline.get_submodule(name)
                assert layer.base_layer is original and layer.n_slices == 1
                weights = prepared[0].loras[name]
                assert weights.scaling == scale and weights.lora_a.device.type == "cpu"
                x = torch.randn(5, weights.lora_a.shape[1]).bfloat16()
                if merge:
                    merged = (base[name].float() + weights.lora_b.float() @ weights.lora_a.float() * scale).bfloat16()
                    expected = torch.nn.functional.linear(x, merged)
                else:
                    expected = torch.nn.functional.linear(x, base[name])
                    expected.addmm_(x @ weights.lora_a.T, weights.lora_b.T, alpha=scale)
                pointers = (layer.lora_a_stacked[0].data_ptr(), layer.lora_b_stacked[0].data_ptr())
                with MatmulCount() as count:
                    actual = layer(x)[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                # One base GEMM, plus one shrink and one fused expansion. QKV
                # and fc1 must not repeat shrink for each logical slice.
                assert (count.mm, count.addmm) == ((1, 0) if merge else (2, 1))
                with pipeline._tm_teacher.manager.suspended():
                    assert layer.base_layer.weight is base[name]
                    torch.testing.assert_close(layer(x)[0], torch.nn.functional.linear(x, base[name]), rtol=0, atol=0)
                torch.testing.assert_close(layer(x)[0], expected, rtol=0, atol=0)
                assert pointers == (layer.lora_a_stacked[0].data_ptr(), layer.lora_b_stacked[0].data_ptr())
        manager.close()
        assert pipeline._lora_manager_ref is None
        assert pipeline._tm_teacher.manager is None
        assert all(pipeline.get_submodule(name) is original for name, original in originals.items())
        assert all(original.weight is base[name] for name, original in originals.items())


# ----------------------------------------------------------------------------
# streaming audio decoder tail handling


class _FakeAudioVAE:
    sample_rate = 32000

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        # 800 samples per latent, value = latent index of the window position.
        steps = int(latent.shape[-1])
        wave = latent[0, 0].repeat_interleave(800).view(1, 1, steps * 800).expand(1, 2, -1)
        return wave.float()


def test_audio_decoder_pads_the_rounded_tail_but_rejects_missing_audio() -> None:
    from vllm_omni.diffusion.models.taomate_h3.stream_decode import StreamingAudioDecoder

    decoder = StreamingAudioDecoder(_FakeAudioVAE(), device=torch.device("cpu"))
    latents = torch.zeros(2, 32, 603)
    latents[0, 0] = torch.arange(603, dtype=torch.float32)
    decoder.append(latents)
    # 362 frames at 24 fps need 482666 samples; 603 latents give 482400.
    samples = decoder.decode_range(453333, 482666)
    assert samples.shape == (482666 - 453333, 2)
    assert samples[-1, 0] == 0.0 and samples[-267, 0] == 602.0
    with pytest.raises(RuntimeError, match="do not cover"):
        decoder.decode_range(482400, 482400 + 2000)


# ----------------------------------------------------------------------------
# pinned packed lengths


def _session(*, cache=None, pad_text_tokens=128):
    from vllm_omni.diffusion.models.taomate_h3.pipeline import _Session

    return _Session(
        session_id="s",
        canvas=geo.CanvasGeometry(height=864, width=480),
        seed=7,
        cache=cache,
        video_decoder=None,  # type: ignore[arg-type]
        audio_decoder=None,  # type: ignore[arg-type]
        audio_kv_reset_requests=12,
        pad_text_tokens=pad_text_tokens,
    )


def test_pinned_lengths_cover_every_phase_and_teacher_document() -> None:
    from vllm_omni.diffusion.models.taomate_h3.audio_teacher import ROLLOVER_LATENTS_PER_CHANNEL

    session = _session()
    seen: set[tuple[int, int]] = set()
    for request_index in range(6):
        plan = geo.request_plan(request_index)
        for phase in plan.phases:
            pinned = session.pinned_phase_seq_len(phase, text_len=40)
            assert pinned is not None and pinned % 64 == 0
            used = 40 + 2 * phase.audio_latent_count + phase.video_latent_count * session.canvas.frame_rows
            assert used <= pinned < used + 64 + 64  # one 64-token bucket of text padding plus the 64-row alignment
            seen.add((phase.index, pinned))
    # Two shapes for phase 0 (12 latents once, then 10) and one per later phase.
    assert len(seen) == 5
    teacher_first = session.pinned_teacher_seq_len(40, with_reference=False)
    teacher_next = session.pinned_teacher_seq_len(40, with_reference=True)
    # A 40-token prompt reserves one 64-token bucket, not the whole 128-token budget.
    assert teacher_first == -(-(64 + 2 * 207) // 64) * 64
    assert teacher_next == -(-(64 + 2 * (207 + ROLLOVER_LATENTS_PER_CHANNEL)) // 64) * 64
    assert session.text_budget(40) == 64 and session.text_budget(65) == 128 and session.text_budget(300) == 128
    assert session.pinned_phase_seq_len(plan.phases[0], text_len=200) is None


# ----------------------------------------------------------------------------
# just-in-time prompt hold (model_config.taomate_h3_hold_for_prompt)


_NUM_PHASES = 4  # 34/34/34/17-frame phases per five-second request


class _RequestStartedError(Exception):
    pass


def _hold_pipeline(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline

    pipe = object.__new__(TaoMateH3Pipeline)  # no weights: only the boundary logic runs
    pipe._tm_hold_for_prompt = True
    pipe._tm_hold_poll_seconds = 0.0
    pipe._tm_hold_max_seconds = 0.0
    pipe._tm_hold_fallback_prompt = None
    pipe._tm_hold_fallback_encoded = None
    monkeypatch.setattr(TaoMateH3Pipeline, "device", torch.device("cpu"), raising=False)

    def begin_request(**kwargs):
        raise _RequestStartedError

    session = SimpleNamespace(begin_request=begin_request)
    monkeypatch.setattr(pipe, "_session", lambda state: session, raising=False)
    monkeypatch.setattr(pipe, "_require_bound_ar_state", lambda: None, raising=False)
    return pipe


def _hold_state(chunk_index: int, applied_version: int):
    from types import SimpleNamespace

    state = _prompt_state(text_len=4)
    state.chunk_index = chunk_index
    state.total_chunks = 400
    state.chunk_num_steps = 3
    state.step_in_chunk = 3
    state.step_index = 3  # end of the previous phase, as the runner leaves it
    state.timesteps = torch.tensor([1.0, 0.6, 0.3])
    state.extra["taomate_prompt_version"] = applied_version
    state.interaction_sessions["prompt"] = SimpleNamespace(version=applied_version)
    return state


def test_hold_idles_at_a_request_boundary_until_a_prompt_update(monkeypatch) -> None:
    pipe = _hold_pipeline(monkeypatch)
    state = _hold_state(chunk_index=_NUM_PHASES, applied_version=1)  # request 1, no new prompt yet
    pipe.prepare_next_chunk(state)
    assert state.extra["taomate_held"] is True
    assert state.step_in_chunk == 3  # no fake step or timestep reset while waiting
    assert pipe.supports_chunk_step_grouping is True
    assert pipe.ar_diffusion_step_wait(state).timeout_seconds is None
    with pytest.raises(RuntimeError, match="waiting requests"):
        pipe.denoise_step(None, states=[state])

    def apply_prompt(s):
        s.interaction_sessions["prompt"].version += 1

    monkeypatch.setattr(pipe, "apply_interaction_at_chunk_boundary", apply_prompt, raising=False)
    with pytest.raises(_RequestStartedError):
        pipe.ar_diffusion_resume_step(state, "interaction")
    assert state.extra["taomate_held"] is False
    assert state.extra["taomate_prompt_version"] == 2
    assert pipe.ar_diffusion_step_wait(state) is None


def test_hold_never_blocks_the_first_request_or_request_mode(monkeypatch) -> None:
    pipe = _hold_pipeline(monkeypatch)
    with pytest.raises(_RequestStartedError):  # request 0 uses the session.start prompt
        pipe.prepare_next_chunk(_hold_state(chunk_index=0, applied_version=0))
    state = _hold_state(chunk_index=_NUM_PHASES, applied_version=1)
    state.extra["taomate_no_hold"] = True
    with pytest.raises(_RequestStartedError):
        pipe.prepare_next_chunk(state)
    pipe._tm_hold_for_prompt = False
    with pytest.raises(_RequestStartedError):  # default: free-running stream keeps the last prompt
        pipe.prepare_next_chunk(_hold_state(chunk_index=_NUM_PHASES, applied_version=1))


# ----------------------------------------------------------------------------
# request validation


@pytest.fixture
def prepare_encode_pipeline(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3 import pipeline as pipeline_module
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    pipe = object.__new__(pipeline_module.TaoMateH3Pipeline)
    monkeypatch.setattr(pipeline_module.TaoMateH3Pipeline, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(pipeline_module, "StreamingVideoDecoder", Mock())
    monkeypatch.setattr(pipeline_module, "StreamingAudioDecoder", Mock())
    pipe._ar_diffusion_kv_state = SimpleNamespace(session_id="session", segmented=lambda branch: Mock(), reset=Mock())
    pipe._tm_teacher = object()
    pipe._tm_default_height = 864
    pipe._tm_default_width = 480
    pipe._tm_default_canvas = geo.CanvasGeometry(height=864, width=480)
    pipe._tm_default_seed = 8301
    pipe._tm_output_rank = True
    pipe._tm_audio_kv_reset_requests = 12
    pipe._tm_pad_text_tokens = 0
    pipe._tm_vae_cuda_graph = False
    pipe.transformer = SimpleNamespace(
        arch=SimpleNamespace(num_layers=1, attention_head_dim=4), streaming_local_heads=1
    )
    pipe.video_vae = object()
    pipe.audio_vae = object()
    pipe.encode_prompt = Mock(return_value=(torch.zeros(2, 8), torch.ones(2, dtype=torch.long)))
    previous = Mock()
    pipe._tm_sessions = {"session": previous}
    state = StepRequestState(
        request_id="request",
        sampling=OmniDiffusionSamplingParams(num_frames=124),
        prompt="A presenter greets the audience.",
    )
    return pipe, state, previous


@pytest.mark.parametrize(
    ("fps", "frame_rate", "modality"),
    [
        (30, None, None),
        (None, 30, None),
        (30, 24, None),
        (24, 30, None),
        (0, None, None),
        (float("nan"), None, None),
        (None, float("inf"), None),
        (None, None, "image"),
        (None, None, "video"),
        (None, None, "audio"),
    ],
)
def test_prepare_encode_rejects_invalid_requests_before_encoding(prepare_encode_pipeline, fps, frame_rate, modality):
    from vllm_omni.errors import OmniClientError

    pipe, state, previous = prepare_encode_pipeline
    state.sampling.fps = fps
    state.sampling.frame_rate = frame_rate
    if modality:
        state.prompt = {"prompt": state.prompt, "multi_modal_data": {modality: object()}}
    with pytest.raises(OmniClientError, match="text prompts only" if modality else "24 fps"):
        pipe.prepare_encode(state)
    pipe.encode_prompt.assert_not_called()
    previous.close.assert_not_called()
    assert pipe._tm_sessions == {"session": previous}
    assert state.prompt_embeds is None and state.extra == {}


@pytest.mark.parametrize(("fps", "frame_rate"), [(None, None), (24, None), (None, 24), (24.0, 24.0)])
@pytest.mark.parametrize("structured_prompt", [False, True])
def test_prepare_encode_accepts_text_at_native_or_omitted_rates(
    prepare_encode_pipeline, fps, frame_rate, structured_prompt
):
    pipe, state, previous = prepare_encode_pipeline
    state.sampling.fps = fps
    state.sampling.frame_rate = frame_rate
    prompt = state.prompt
    if structured_prompt:
        state.prompt = {"prompt": prompt, "multi_modal_data": {}}
    assert pipe.prepare_encode(state) is state
    pipe.encode_prompt.assert_called_once_with(prompt=prompt)
    previous.close.assert_called_once_with()
    assert pipe._tm_sessions["session"] is not previous
    assert state.prompt_embeds is pipe.encode_prompt.return_value[0]
    assert state.extra["taomate_session_id"] == "session"


# ----------------------------------------------------------------------------
# load-time warmup (model_config.taomate_h3_warmup_requests)


def test_warmup_session_visits_every_teacher_shape():
    """Four warmup requests cover the first request and the three-request audio latent cycle."""
    from vllm_omni.diffusion.models.taomate_h3.geometry import (
        REQUEST_NATIVE_FRAMES,
        STEADY_NATIVE_FRAMES,
        phases_for_frames,
        request_plan,
    )
    from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline

    pipe = object.__new__(TaoMateH3Pipeline)
    pipe._tm_warmup_requests = 4
    pipe._tm_warmup_session_ids = set()
    pipe._tm_default_height = 864
    pipe._tm_default_width = 480
    pipe._tm_default_seed = 8301
    requests = list(pipe.ar_diffusion_warmup_requests("warmup"))
    assert len(requests) == 1
    num_frames = requests[0].sampling_params.num_frames
    assert num_frames == REQUEST_NATIVE_FRAMES + 3 * STEADY_NATIVE_FRAMES
    assert phases_for_frames(num_frames) == 4 * _NUM_PHASES
    assert requests[0].sampling_params.extra_args["session_id"] == "warmup"
    assert pipe._tm_warmup_session_ids == {"warmup"}  # the load-time graph pre-capture keys on it
    # The teacher document shape is set by the request's audio latent count;
    # every count of the steady-state cycle appears within the first four requests.
    counts = {request_plan(index).audio_latent_count for index in range(4)}
    assert counts == {request_plan(index).audio_latent_count for index in range(40)}


# ----------------------------------------------------------------------------
# prompt updates keep the runner's recorded prompt length and the token tags in step


def _prompt_state(text_len: int):
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    state = StepRequestState(request_id="r", sampling=OmniDiffusionSamplingParams())
    state.prompt_embeds = torch.zeros(text_len, 8)
    state.txt_seq_lens = [text_len]
    state.extra = {"text_tags": torch.ones(text_len, dtype=torch.long)}
    # Enough denoise state for InputBatch.make_batch.
    state.latents = torch.zeros(2, 3)
    state.timesteps = torch.tensor([1.0, 0.5])
    state.step_index = 0
    return state


@pytest.mark.parametrize("new_len", [3, 7])
def test_prompt_update_records_the_new_length_and_tags(new_len: int, monkeypatch, ahead_session) -> None:
    """A shorter or longer prompt must not be padded or truncated to the first prompt's length."""
    from vllm_omni.diffusion.interaction.modality_handlers.taomate_h3_prompt import (
        TaoMateH3PromptInteractionHandler,
        TaoMateQueuedPromptEvent,
    )
    from vllm_omni.diffusion.worker.input_batch import InputBatch

    calls: list[str] = []

    def encode(*, prompt: str, **kwargs):
        calls.append(prompt)
        rows = len(prompt.split())
        tags = torch.ones(rows, dtype=torch.long)
        tags[0] = 0  # the encoder marks template tokens with tag 0
        return torch.full((rows, 8), float(rows)), tags

    handler = TaoMateH3PromptInteractionHandler(encode_prompt=encode, device=torch.device("cpu"), dtype=torch.bfloat16)
    state = _prompt_state(text_len=4)
    session, transformer = ahead_session
    previous = session.begin_request(
        text_embeddings=state.prompt_embeds, text_tags=state.extra["text_tags"], device=torch.device("cpu")
    )
    prompt = " ".join(["word"] * new_len)
    handler.enqueue(state, event_id="e1", received_at=0.0, payload={"prompt": prompt}, transition_chunks=5)
    event = state.interaction_sessions["prompt"].pending_event
    assert isinstance(event, TaoMateQueuedPromptEvent) and event.transition_chunks == 0  # always a hard switch
    assert calls == [prompt]

    metadata = handler.apply_at_chunk_boundary(state, boundary_at=1.0)
    assert metadata is not None
    assert metadata.started_event_ids == metadata.active_event_ids == metadata.completed_event_ids == ["e1"]
    assert state.prompt_embeds is not None and tuple(state.prompt_embeds.shape) == (new_len, 8)
    assert state.txt_seq_lens == [new_len] and state.prompt_embeds_mask is None
    assert torch.equal(state.extra["text_tags"], event.target_text_tags)
    assert int(state.extra["text_tags"][0]) == 0

    # The step runner's batch now pads to the new length, i.e. not at all.
    batch = InputBatch.make_batch([state])
    assert batch.prompt_embeds is not None and tuple(batch.prompt_embeds.shape) == (1, new_len, 8)
    assert torch.equal(batch.prompt_embeds[0], torch.full((new_len, 8), float(new_len)))
    assert tuple(state.prompt_embeds.shape[-2:]) == (new_len, 8)

    # A second boundary without a new prompt changes nothing.
    handler.apply_at_chunk_boundary(state, boundary_at=2.0)
    assert state.txt_seq_lens == [new_len]

    # Acknowledgement precedes conditioning when installed inside an existing window.
    pipe = _hold_pipeline(monkeypatch)
    pipe._tm_hold_for_prompt = False
    pipe.transformer = transformer
    monkeypatch.setattr(pipe, "_session", lambda state: session)
    state.total_chunks, state.chunk_num_steps, state.chunk_index = 8, 3, 3
    pipe.prepare_next_chunk(state)
    assert session.request is previous and session.phase.branch.text_len == 4
    assert torch.equal(session.phase.branch.text_embeddings_dev, previous.text_embeddings)
    session.finish_request()
    state.chunk_index = 4
    pipe.prepare_next_chunk(state)
    assert session.request is not previous and session.phase.branch.text_len == new_len
    assert torch.equal(session.phase.branch.text_embeddings_dev, event.target_prompt_embeds)


def test_teacher_warm_shapes_cover_the_request_cycle(monkeypatch) -> None:
    """Session-start warming runs one forward per distinct teacher document shape (three)."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cuda_graph import kwargs_signature
    from vllm_omni.diffusion.models.taomate_h3.audio_teacher import TaoMateAudioTeacher
    from vllm_omni.diffusion.models.taomate_h3.geometry import CanvasGeometry

    teacher = TaoMateAudioTeacher(SimpleNamespace(), manager=None, device=torch.device("cpu"))
    assert (
        teacher.warm_shapes(
            text_embeddings=torch.zeros(5, 5120),
            text_tags=torch.ones(5, dtype=torch.long),
            canvas=CanvasGeometry(height=864, width=480),
            seq_len_for=lambda with_reference: None,
        )
        == 0
    )  # no graph: nothing to warm

    class _Graph:
        enabled = True
        captures = 0

    signatures: list = []

    def fake_forward(forward_kwargs, *, plan, pin=False):
        signatures.append(kwargs_signature(forward_kwargs))
        _Graph.captures += 1
        return None, None

    teacher.graph = _Graph()
    monkeypatch.setattr(teacher, "_forward", fake_forward)
    captured = teacher.warm_shapes(
        text_embeddings=torch.zeros(5, 5120),
        text_tags=torch.ones(5, dtype=torch.long),
        canvas=CanvasGeometry(height=864, width=480),
        seq_len_for=lambda with_reference: 640 if with_reference else 576,
    )
    assert captured == 3 and len(signatures) == 3 and len(set(signatures)) == 3
    audio_rows = sorted(dict(sig[1])["audio_x"][1][1] for sig in signatures)
    assert audio_rows == [576, 640, 640]  # x/audio_x carry the pinned document length


def test_teacher_graph_text_length_range_parses() -> None:
    from vllm_omni.diffusion.models.taomate_h3.pipeline import parse_text_length_range

    assert parse_text_length_range(None) is None and parse_text_length_range("") is None
    assert list(parse_text_length_range("8-10")) == [8, 9, 10]
    assert list(parse_text_length_range([3, 4])) == [3, 4]
    assert list(parse_text_length_range(7)) == [7]
    for bad in ("10-8", "0-4", "a-b", "1-2-3", 0):
        with pytest.raises(ValueError):
            parse_text_length_range(bad)


# ----------------------------------------------------------------------------
# host preparation of the next phase overlapped with the device decode


@pytest.fixture
def ahead_session():
    from types import SimpleNamespace

    state, cache = _segmented_cache(num_layers=1, heads=1, head_dim=8, capacity=20000)
    try:
        yield _session(cache=lambda: cache), SimpleNamespace()
    finally:
        state.close()


def test_prepare_ahead_layout_matches_a_fresh_one_and_noise_is_reused(ahead_session) -> None:
    from vllm_omni.diffusion.models.taomate_h3 import geometry as geo
    from vllm_omni.diffusion.models.taomate_h3.packed import taomate_phase_packed_layout

    session, transformer = ahead_session
    device = torch.device("cpu")
    session.begin_request(
        text_embeddings=torch.zeros(40, 5120), text_tags=torch.ones(40, dtype=torch.long), device=device
    )
    session.begin_phase(0, transformer=transformer, device=device)
    session.prepare_ahead(completed_phase_index=0)
    assert session.layout_ahead is not None and session.noise_ahead is None
    ahead_packed = session.layout_ahead[1]
    fresh = taomate_phase_packed_layout(
        text_len=40,
        phase=geo.request_plan(0).phases[1],
        latent_h=session.canvas.latent_h,
        latent_w=session.canvas.latent_w,
        media_time_origin=session.media_time_origin,
        video_latent_offset=0,
        audio_latent_offset=0,
        seq_len=session.pinned_phase_seq_len(geo.request_plan(0).phases[1], 40),
    )
    for key in ("img_position_ids", "img_pos", "audio_pos", "token_tags", "cu_seqlens"):
        assert torch.equal(ahead_packed[key], fresh[key]), key
    phase_state = session.begin_phase(1, transformer=transformer, device=device)
    assert session.layout_ahead is None and phase_state.seq_len == int(fresh["seq_len"])
    # Across the request boundary: the noise draws of request 1 are made ahead and consumed.
    session.begin_phase(3, transformer=transformer, device=device)
    session.prepare_ahead(completed_phase_index=3)
    assert session.noise_ahead is not None
    assert session.noise_ahead.result()[0] == 1
    expected_audio, expected_video = session._request_noise(1)
    session.finish_request()
    request = session.begin_request(
        text_embeddings=torch.zeros(40, 5120), text_tags=torch.ones(40, dtype=torch.long), device=device
    )
    assert session.noise_ahead is None and request.index == 1
    fresh_request_rows = expected_audio.view(2, geo.REQUEST_AUDIO_LATENTS, 32)[
        :, geo.REQUEST_AUDIO_LATENTS - request.plan.audio_latent_count :
    ]
    assert torch.equal(request.audio_rows.view(2, -1, 32), fresh_request_rows)
    # A prompt of another length at the boundary makes begin_phase rebuild the layout.
    session.finish_request()
    session.begin_request(
        text_embeddings=torch.zeros(40, 5120), text_tags=torch.ones(40, dtype=torch.long), device=device
    )
    session.begin_phase(3, transformer=transformer, device=device)
    session.prepare_ahead(completed_phase_index=3)
    session.finish_request()
    session.begin_request(
        text_embeddings=torch.zeros(50, 5120), text_tags=torch.ones(50, dtype=torch.long), device=device
    )
    phase_state = session.begin_phase(0, transformer=transformer, device=device)
    assert phase_state.branch.text_len == 50 and session.layout_ahead is None


def test_student_forward_kwargs_matches_branch_forward_kwargs(ahead_session) -> None:
    from vllm_omni.diffusion.models.taomate_h3.student_inputs import student_forward_kwargs

    session, transformer = ahead_session
    device = torch.device("cpu")
    session.begin_request(
        text_embeddings=torch.zeros(40, 5120), text_tags=torch.ones(40, dtype=torch.long), device=device
    )
    branch = session.begin_phase(0, transformer=transformer, device=device).branch
    gen = torch.Generator().manual_seed(3)
    video_rows = torch.rand((branch.img_pos.numel(), branch.x_base.shape[-1]), generator=gen)
    audio_rows = torch.rand((branch.audio_pos.numel(), branch.audio_x_base.shape[-1]), generator=gen)
    # The two production call sites: the student step (moving timesteps) and
    # the clean commit (all ones); the parity must hold under the documented
    # conditioning invariant (imgvid_cond_timestep == t_video, audio_ref == 1.0).
    for t_video, t_audio in ((0.75, 0.25), (1.0, 1.0)):
        got = student_forward_kwargs(
            branch, video_rows=video_rows, audio_rows=audio_rows, t_video=t_video, t_audio=t_audio
        )
        ref = branch.forward_kwargs(
            video_rows=video_rows,
            audio_rows=audio_rows,
            t_video=t_video,
            t_audio=t_audio,
            imgvid_cond_timestep=t_video,
            audio_ref_cond_timestep=1.0,
        )
        assert set(got) == set(ref)
        for key in ("x", "audio_x", "unique_timesteps", "inverse_indices"):
            assert torch.equal(got[key], ref[key]), key


def test_session_close_with_pending_noise_future_is_clean(ahead_session) -> None:
    from types import SimpleNamespace

    session, transformer = ahead_session
    # The bare _session() helper has no decoders; close() resets them.
    session.video_decoder = SimpleNamespace(reset=lambda: None)
    session.audio_decoder = SimpleNamespace(reset=lambda: None)
    device = torch.device("cpu")
    session.begin_request(
        text_embeddings=torch.zeros(40, 5120), text_tags=torch.ones(40, dtype=torch.long), device=device
    )
    session.begin_phase(3, transformer=transformer, device=device)
    session.prepare_ahead(completed_phase_index=3)
    assert session.noise_ahead is not None
    session.close()
    assert session.noise_ahead is None and session._noise_executor is None
    session.close()  # idempotent


class _FakeVideoModel:
    # The temporal-window contract StreamingVideoDecoder pins at construction.
    tokens_chunk_size = 5
    token_overlap = 2
    frame_pre_padding = 3
    frame_overlap = 5
    isolated_first_frame = False
    isolated_last_frame = False

    def _adaptive_decode(self, clip: torch.Tensor) -> torch.Tensor:
        # [1, 24, n, H, W] -> [1, 3, 4n, 2H, 2W]; frame f carries clip[0, 0, f // 4].
        per_frame = clip[0, 0].repeat_interleave(4, dim=0)
        per_frame = per_frame.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        return per_frame[None, None].expand(1, 3, *per_frame.shape).contiguous()

    def blend(self, overlap: torch.Tensor, primary: torch.Tensor, frames: int, dim: int) -> torch.Tensor:
        # Linear ramp over the first ``frames`` frames on the temporal axis.
        shape = [frames if d == (dim % primary.ndim) else 1 for d in range(primary.ndim)]
        ramp = torch.linspace(0.0, 1.0, frames + 2, dtype=primary.dtype)[1:-1].view(shape)
        out = primary.clone()
        out[:, :, :frames] = overlap[:, :, :frames] * (1.0 - ramp) + primary[:, :, :frames] * ramp
        return out


class _FakeVideoVAE:
    def __init__(self) -> None:
        self.model = _FakeVideoModel()

    def _denormalize_latent(self, latents: torch.Tensor) -> torch.Tensor:
        return latents.to(torch.float32)

    def _decode_tiling_context(self, clip: torch.Tensor):
        from contextlib import nullcontext

        return nullcontext()

    def _revert_decoded_inplace(self, frames: torch.Tensor) -> torch.Tensor:
        return frames


def test_flush_device_overlap_path_matches_eager_flush_path() -> None:
    import numpy as np

    from vllm_omni.diffusion.models.taomate_h3.stream_decode import StreamingVideoDecoder

    gen = torch.Generator().manual_seed(11)
    chunks = [torch.rand((1, 24, 7, 1, 2), generator=gen) for _ in range(2)]

    def overlap_path() -> list[tuple[int, np.ndarray | None]]:
        decoder = StreamingVideoDecoder(_FakeVideoVAE(), device=torch.device("cpu"), height=2, width=4)
        results = []
        for index, chunk in enumerate(chunks):
            # post_decode's decode-overlap branch: flush_device on the final
            # chunk, concatenated in the device domain, fetched once at the end.
            frame_start, frames = decoder.push_device(chunk)
            if index == len(chunks) - 1:
                flush_start, flushed = decoder.flush_device()
                if flushed is not None:
                    if frames is None:
                        frames, frame_start = flushed, flush_start
                    elif isinstance(frames, torch.Tensor):
                        frames = torch.cat((frames, flushed), dim=0)
                    else:
                        frames = np.concatenate((frames, flushed), axis=0)
            results.append((frame_start, StreamingVideoDecoder.to_host(frames)))
        return results

    def eager_path() -> list[tuple[int, np.ndarray | None]]:
        decoder = StreamingVideoDecoder(_FakeVideoVAE(), device=torch.device("cpu"), height=2, width=4)
        results = []
        for index, chunk in enumerate(chunks):
            # post_decode's eager branch: fetch first, then flush on the host.
            frame_start, frames_device = decoder.push_device(chunk)
            frames = StreamingVideoDecoder.to_host(frames_device)
            if index == len(chunks) - 1:
                flush_start, flushed = decoder.flush()
                if flushed is not None:
                    frames = flushed if frames is None else np.concatenate((frames, flushed), axis=0)
                    if frames is flushed:
                        frame_start = flush_start
            results.append((frame_start, frames))
        return results

    overlap, eager = overlap_path(), eager_path()
    assert len(overlap) == len(eager)
    for (start_overlap, frames_overlap), (start_eager, frames_eager) in zip(overlap, eager, strict=True):
        assert start_overlap == start_eager
        assert frames_overlap is not None and frames_eager is not None
        assert frames_overlap.shape == frames_eager.shape
        assert np.array_equal(frames_overlap, frames_eager)
    # The final chunk must carry the held overlap: one 17-frame window per
    # push, plus the five-frame tail concatenated on the final one.
    assert [None if frames is None else frames.shape[0] for _, frames in eager] == [17, 17 + 5]


def test_decode_range_device_matches_host_decode_range() -> None:
    import numpy as np

    from vllm_omni.diffusion.models.taomate_h3.stream_decode import StreamingAudioDecoder

    def latents() -> torch.Tensor:
        tensor = torch.zeros(2, 32, 603)
        tensor[0, 0] = torch.arange(603, dtype=torch.float32)
        return tensor

    spans = ((0, 800), (800, 1600), (453_333, 482_666))
    host_decoder = StreamingAudioDecoder(_FakeAudioVAE(), device=torch.device("cpu"))
    host_decoder.append(latents())
    device_decoder = StreamingAudioDecoder(_FakeAudioVAE(), device=torch.device("cpu"))
    device_decoder.append(latents())
    for s0, s1 in spans:
        host = host_decoder.decode_range(s0, s1)
        device = device_decoder.decode_range_device(s0, s1).cpu().numpy()
        assert host.shape == device.shape, (s0, s1)
        assert np.array_equal(host, device), (s0, s1)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_merged_student_preserves_bf16_rounding_and_base_storage(tmp_path, scale) -> None:
    from types import SimpleNamespace

    torch.manual_seed(7)
    model = _tiny_transformer().bfloat16()
    fc2 = model.get_submodule("blocks.0.mlp.fc2")
    base_weight = fc2.weight
    base_values = base_weight.detach().clone()
    adapter_dir = _write_adapter(tmp_path, model, rank=3, alpha=3 * scale)
    lora, _, bank = prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"), merge=True)
    assert bank is not None
    weights = lora.loras["transformer.blocks.0.mlp.fc2"]
    expected = (base_values.float() + weights.lora_b.float() @ weights.lora_a.float() * scale).bfloat16()
    shadow = fc2.taomate_student
    assert torch.equal(shadow.weight, expected)
    assert fc2.weight is base_weight
    assert not shadow._forward_hooks
    with pytest.raises(TaoMateLoRAError, match="bound after quantization"):
        bank.activate()

    wrappers = {
        name: SimpleNamespace(base_layer=model.get_submodule(name.removeprefix("transformer."))) for name in lora.loras
    }
    bank.bind(wrappers)
    bank.activate()
    student_weight = fc2.weight
    assert student_weight is shadow.weight
    x = torch.randn(5, 6).bfloat16()
    student_output, _ = fc2(x)
    assert torch.equal(student_output, torch.nn.functional.linear(x, expected))
    bank.suspend()
    assert fc2.weight is base_weight and torch.equal(fc2.weight, base_values)
    bank.activate()
    assert fc2.weight is student_weight
    bank.close()
    bank.close()
    assert fc2.weight is base_weight and not hasattr(fc2, "taomate_student")


def test_merged_student_snapshots_parameters_only_after_final_quantization(tmp_path) -> None:
    model = _tiny_transformer()
    adapter_dir = _write_adapter(tmp_path, model)
    lora, _, bank = prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"), merge=True)
    assert bank is not None
    modules = {name: model.get_submodule(name.removeprefix("transformer.")) for name in lora.loras}
    # Model loading can replace both parameter objects and quantization buffers
    # between preparation and binding. The bank must retain those final objects.
    for module in modules.values():
        module.weight = nn.Parameter(module.weight.bfloat16(), requires_grad=False)
        module.register_buffer("weight_scale", torch.tensor(2.0))
        module.taomate_student.weight = nn.Parameter(module.taomate_student.weight.bfloat16(), requires_grad=False)
        module.taomate_student.register_buffer("weight_scale", torch.tensor(3.0))
    fc2 = modules["transformer.blocks.0.mlp.fc2"]
    base_weight, base_scale = fc2.weight, fc2.weight_scale
    student_weight, student_scale = fc2.taomate_student.weight, fc2.taomate_student.weight_scale
    bank.bind(modules)
    bank.activate()
    assert fc2.weight is student_weight and fc2.weight_scale is student_scale
    bank.suspend()
    assert fc2.weight is base_weight and fc2.weight_scale is base_scale
    bank.close()


def test_merged_student_preparation_and_binding_failures_preserve_base(tmp_path, monkeypatch) -> None:
    from vllm_omni.diffusion.models.taomate_h3 import lora as lora_module

    model = _tiny_transformer()
    adapter_dir = _write_adapter(tmp_path, model)
    original_weights = {name: module.weight for name, module in model.named_modules() if hasattr(module, "weight")}
    original_shadow = lora_module._shadow_linear
    calls = 0

    def fail_after_first_shadow(module, weight):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected shadow failure")
        return original_shadow(module, weight)

    with monkeypatch.context() as patch:
        patch.setattr(lora_module, "_shadow_linear", fail_after_first_shadow)
        with pytest.raises(RuntimeError, match="injected shadow failure"):
            prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"), merge=True)
    for name, weight in original_weights.items():
        assert model.get_submodule(name).weight is weight
        assert not hasattr(model.get_submodule(name), "taomate_student")
    lora, _, bank = prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"), merge=True)
    assert bank is not None
    with pytest.raises(TaoMateLoRAError, match="original linear"):
        bank.bind({})
    bank.close()
    for name, weight in original_weights.items():
        assert model.get_submodule(name).weight is weight
        assert not hasattr(model.get_submodule(name), "taomate_student")


@pytest.mark.parametrize("transpose", [False, True])
def test_merged_student_requantizes_already_fp8_base_and_restores_scales(tmp_path, transpose) -> None:
    model = _tiny_transformer()
    adapter_dir = _write_adapter(tmp_path, model, rank=3, alpha=1.5)

    class FP8Method:
        def process_weights_after_loading(self, module):
            value = module.weight.detach().float()
            scale = value.abs().amax(dim=1, keepdim=True).clamp_min(1e-5) / 240
            quantized = (value / scale).to(torch.float8_e4m3fn)
            module.weight = nn.Parameter(quantized.t().contiguous() if transpose else quantized, requires_grad=False)
            module.weight_scale = nn.Parameter(scale, requires_grad=False)

    targets = {
        target: model.get_submodule(target) for target in taomate_lora_targets(num_blocks=1, num_refiner_blocks=1)
    }
    for module in targets.values():
        module.output_size, module.input_size = module.weight.shape
        module.quant_method = FP8Method()
        module.quant_method.process_weights_after_loading(module)
    fc2 = targets["blocks.0.mlp.fc2"]
    base_weight, base_scale = fc2.weight, fc2.weight_scale
    base = base_weight.t().float() if transpose else base_weight.float()
    base = base * base_scale
    lora, _, bank = prepare_taomate_lora(adapter_dir, transformer=model, device=torch.device("cpu"), merge=True)
    assert bank is not None
    pair = lora.loras["transformer.blocks.0.mlp.fc2"]
    merged = (base + pair.lora_b.float() @ pair.lora_a.float() * 0.5).bfloat16().float()
    expected_scale = merged.abs().amax(dim=1, keepdim=True).clamp_min(1e-5) / 240
    expected_weight = (merged / expected_scale).to(torch.float8_e4m3fn)
    if transpose:
        expected_weight = expected_weight.t().contiguous()
    bank.bind({f"transformer.{target}": module for target, module in targets.items()})
    bank.activate()
    assert torch.equal(fc2.weight.float(), expected_weight.float())
    assert torch.equal(fc2.weight_scale, expected_scale)
    bank.suspend()
    assert fc2.weight is base_weight and fc2.weight_scale is base_scale
    bank.close()


def test_hold_is_released_after_its_time_bound(monkeypatch) -> None:
    """taomate_h3_hold_max_seconds: a slow prompt decision stalls the stream at most that long."""
    pipe = _hold_pipeline(monkeypatch)
    pipe._tm_hold_max_seconds = 0.05
    state = _hold_state(chunk_index=_NUM_PHASES, applied_version=1)  # request 1, no new prompt
    pipe.prepare_next_chunk(state)
    assert pipe.ar_diffusion_step_wait(state).timeout_seconds == 0.05
    pipe.prepare_next_chunk(state)
    assert state.extra["taomate_held"] is True
    with pytest.raises(_RequestStartedError):
        pipe.ar_diffusion_resume_step(state, "timeout")
    assert state.extra["taomate_held"] is False
    assert state.extra["taomate_prompt_version"] == 1


def test_hold_bound_can_fall_back_to_a_neutral_prompt(monkeypatch) -> None:
    """With taomate_h3_hold_fallback_prompt the expired hold runs a neutral prompt, not the previous line."""
    pipe = _hold_pipeline(monkeypatch)
    pipe._tm_hold_max_seconds = 0.05
    pipe._tm_hold_fallback_prompt = "She listens quietly."
    calls: list[str] = []

    def encode_prompt(prompt: str):
        calls.append(prompt)
        tags = torch.ones(6, dtype=torch.long)
        tags[0] = 0
        return torch.full((6, 8), 7.0), tags

    monkeypatch.setattr(pipe, "encode_prompt", encode_prompt, raising=False)
    state = _hold_state(chunk_index=_NUM_PHASES, applied_version=1)
    pipe.prepare_next_chunk(state)
    with pytest.raises(_RequestStartedError):
        pipe.ar_diffusion_resume_step(state, "timeout")
    assert calls == ["She listens quietly."]
    assert tuple(state.prompt_embeds.shape) == (6, 8) and state.txt_seq_lens == [6]
    assert int(state.extra["text_tags"][0]) == 0
    # The encoding is cached: a second expiry does not re-encode.
    state2 = _hold_state(chunk_index=2 * _NUM_PHASES, applied_version=1)
    pipe.prepare_next_chunk(state2)
    with pytest.raises(_RequestStartedError):
        pipe.ar_diffusion_resume_step(state2, "timeout")
    assert calls == ["She listens quietly."]


def test_fp8_activation_quant_is_pointed_at_the_cuda_kernel() -> None:
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.taomate_h3.pipeline import use_cuda_fp8_activation_quant

    class _Quant:
        def __init__(self) -> None:
            self._forward_method = self.forward_native

        def forward_native(self, x):
            return "native"

        def forward_cuda(self, x):
            return "cuda"

    quant = _Quant()
    linear = torch.nn.Linear(2, 2)
    linear.quant_method = SimpleNamespace(fp8_linear=SimpleNamespace(quant_fp8=quant))  # type: ignore[attr-defined]
    plain = torch.nn.Linear(2, 2)  # no quant method: untouched
    root = torch.nn.Sequential(linear, plain)
    assert use_cuda_fp8_activation_quant(root) == 1
    assert quant._forward_method("x") == "cuda"
    assert use_cuda_fp8_activation_quant(root) == 0  # idempotent


# ----------------------------------------------------------------------------
# buffered K/V cache: in-place assembly, staging and compaction match the reference semantics


def test_contiguous_span_detection() -> None:
    from vllm_omni.diffusion.models.taomate_h3.pipeline import _contiguous_span

    assert _contiguous_span(torch.arange(5, 12)) == (5, 7)
    assert _contiguous_span(torch.tensor([3])) == (3, 1)
    assert _contiguous_span(torch.tensor([1, 2, 4])) is None
    assert _contiguous_span(torch.tensor([], dtype=torch.long)) is None


def test_request_mode_reusing_session_starts_with_empty_engine_kv(prepare_encode_pipeline):
    pipe, request, _ = prepare_encode_pipeline
    bound, _ = _segmented_cache()
    pipe._ar_diffusion_kv_state = bound
    pipe._tm_sessions = {}
    try:
        pipe.prepare_encode(request)
        first = pipe._tm_sessions[bound.session_id]
        first.cache.prepare_layer_views(media_tokens=5, condition_tokens=1)
        first.history.begin_commit(audio_tokens=2, video_tokens=3)
        x = torch.ones(5, 2, 4, dtype=torch.bfloat16)
        for layer in range(2):
            first.cache.assemble(layer, x[:1], x[:1], x, x)
            first.cache.stage(layer)
        first.history.commit()
        first_cache = first.cache
        assert first_cache.history_tokens == 5
        pipe.prepare_encode(request)
        second = pipe._tm_sessions[bound.session_id]
        assert second.cache is not first_cache
        assert second.cache.history_tokens == 0
        assert second.history.committed_phases == 0 and second.media_time_origin is None
        with pytest.raises(RuntimeError, match="closed"):
            first_cache.prepare_layer_views(media_tokens=5, condition_tokens=1)
    finally:
        bound.close()


def test_model_kv_requires_current_matching_ar_binding(prepare_encode_pipeline):
    pipe, request, _ = prepare_encode_pipeline
    pipe.prepare_encode(request)
    session = pipe._tm_sessions["session"]
    pipe._ar_diffusion_kv_state.session_id = "another-session"
    with pytest.raises(RuntimeError, match="outside its bound session"):
        _ = session.cache
    pipe._ar_diffusion_kv_state = None
    with pytest.raises(RuntimeError, match="requires the AR-Diffusion engine"):
        _ = session.cache


def test_streaming_attention_preserves_minimax_forward_contract() -> None:
    from inspect import Parameter, signature

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention
    from vllm_omni.diffusion.models.taomate_h3.attention import TaoMateH3StreamingAttention

    base = signature(MiniMaxH3Attention.forward).parameters
    streaming = signature(TaoMateH3StreamingAttention.forward).parameters
    for name, param in base.items():
        assert name in streaming, name
        if param.kind is Parameter.KEYWORD_ONLY:
            assert streaming[name].kind is Parameter.KEYWORD_ONLY, name
        assert streaming[name].default == param.default, (
            f"{name}: streaming default {streaming[name].default!r} diverges from base {param.default!r}"
        )
    for name, param in streaming.items():
        if name not in base:
            assert param.default is not Parameter.empty, (
                f"{name}: streaming-only parameter must have a default so base callers stay valid"
            )


def _segmented_streaming_case(*, heads: int, dim: int, conditions: int, media: int):
    """One weightless streaming layer over an empty segmented KV pool, and its q/k/v rows."""
    from vllm_omni.diffusion.models.taomate_h3.attention import TaoMateH3StreamingAttention
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
    from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
    from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
    from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

    cache = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=16, window_chunks=2),
        num_layers=1,
        num_kv_heads=heads,
        head_size=dim,
        dtype=torch.float32,
        block_size=16,
        max_model_len=128,
        available_bytes=1 << 20,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=1,
        device=torch.device("cpu"),
        segmented=ARDiffusionSegmentedKVSpec(
            block_size=16,
            max_retained_tokens=32,
            max_retained_segments=2,
            max_pending_tokens=16,
            max_pending_segments=2,
            initial_staging_tokens=64,
        ),
    )
    segmented = ARDiffusionKVState(cache, "s", {"main": cache.begin_request("s")}, num_layers=1).segmented("main")
    segmented.prepare_layer_views(media, conditions)
    attention = object.__new__(TaoMateH3StreamingAttention)
    nn.Module.__init__(attention)
    attention.layer_name, attention.layer_index = "blocks.0.attn", 0
    attention.softmax_scale, attention._flash_attn_func = 0.5, None
    attention.platform_attention = None
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(conditions + media + 1, heads, dim, generator=generator) for _ in range(3))
    return attention, segmented, q, k, v


def test_staged_condition_attention_matches_the_full_document():
    """Media rows see the same keys whether the condition rows run in the document
    or their K/V were written into the staging beforehand."""
    from vllm_omni.diffusion.models.taomate_h3.attention import StreamContext, StreamMode

    heads, dim, conditions, media = 2, 4, 5, 6
    attention, segmented, q, k, v = _segmented_streaming_case(heads=heads, dim=dim, conditions=conditions, media=media)

    full = attention._streaming_attention(
        q,
        k,
        v,
        StreamContext(
            cache=segmented,
            mode=StreamMode.NOISY,
            condition_rows=torch.arange(conditions),
            media_rows=torch.arange(conditions, conditions + media),
            seq_len=conditions + media + 1,
            condition_span=(0, conditions),
            media_span=(conditions, media),
        ),
    )
    stored = tuple(view.clone() for view in segmented.condition_views(0))
    for view in segmented.condition_views(0):
        view.zero_()
    restored = []

    def restore(layer):
        # The rows arrive only now, as from an asynchronous restore.
        for view, saved in zip(segmented.condition_views(layer), stored):
            view.copy_(saved)
        restored.append(layer)

    media_only = slice(conditions, conditions + media + 1)
    staged = attention._streaming_attention(
        q[media_only],
        k[media_only],
        v[media_only],
        StreamContext(
            cache=segmented,
            mode=StreamMode.NOISY,
            condition_rows=torch.arange(0),
            media_rows=torch.arange(media),
            seq_len=media + 1,
            condition_span=(0, 0),
            media_span=(0, media),
            condition_staged=True,
            before_condition_read=restore,
        ),
    )
    assert restored == [0]
    torch.testing.assert_close(staged[:media], full[conditions : conditions + media], rtol=0, atol=0)
    assert torch.equal(staged[media:], torch.zeros_like(staged[media:]))


@pytest.mark.parametrize(
    ("padding", "prefix", "supports_out"),
    [(0, True, True), (3, True, True), (3, True, False), (3, False, True)],
)
def test_staged_attention_direct_fa3_output(padding, prefix, supports_out):
    from vllm_omni.diffusion.models.taomate_h3.attention import StreamContext, StreamMode

    conditions, media = 5, 6
    attention, cache, q, k, v = _segmented_streaming_case(heads=2, dim=4, conditions=conditions, media=media)
    tokens = media + padding
    start = 0 if prefix else 1
    context = StreamContext(
        cache=cache,
        mode=StreamMode.NOISY,
        condition_rows=torch.empty(0, dtype=torch.long),
        media_rows=torch.arange(start, start + media),
        seq_len=tokens,
        media_span=(start, media),
        condition_staged=True,
    )
    qkv = q[:tokens], k[:tokens], v[:tokens]
    destinations = []

    def with_out(*, q, k, v, out=None, **_):
        assert k.shape[0] == v.shape[0] == media + conditions
        destinations.append(out)
        if out is None:
            return -q
        return torch.neg(q, out=out)

    def without_out(*, q, k, v, **kwargs):
        assert "out" not in kwargs
        return with_out(q=q, k=k, v=v, **kwargs)

    kernel = with_out if supports_out else without_out
    assert StreamContext.direct_fa3_output is False
    assert StreamContext.direct_output_exchange is False
    baseline = attention._staged_condition_attention(*qkv, context, 0.5, kernel)
    context.direct_fa3_output = True
    actual = attention._staged_condition_attention(*qkv, context, 0.5, kernel)
    assert torch.equal(actual, baseline)
    assert actual.is_contiguous()
    assert torch.count_nonzero(actual[:start]).item() == 0
    assert torch.count_nonzero(actual[start + media :]).item() == 0
    assert destinations[0] is None
    if prefix and supports_out:
        assert destinations[1] is not None and destinations[1].data_ptr() == actual.data_ptr()
    else:
        assert destinations[1] is None


def test_streaming_attention_sends_all_three_dense_calls_to_requested_fa3(monkeypatch):
    """``use_fa3`` moves the condition, media and staged-condition calls to the
    resolved kernel; without the flag, or without a kernel, nothing changes."""
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_h3 import attention as streaming
    from vllm_omni.diffusion.models.taomate_h3.attention import StreamContext, StreamMode

    heads, dim, conditions, media = 2, 4, 5, 6
    attention, segmented, q, k, v = _segmented_streaming_case(heads=heads, dim=dim, conditions=conditions, media=media)
    lengths = []

    def varlen_kernel(*, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, **options):
        assert options == {"causal": False, "fa_version": 3}
        assert softmax_scale == 0.5
        assert cu_seqlens_q.tolist() == [0, q.shape[0]] and max_seqlen_q == q.shape[0]
        assert cu_seqlens_k.tolist() == [0, k.shape[0]] and max_seqlen_k == k.shape[0]
        assert v.shape == k.shape
        lengths.append((q.shape[0], k.shape[0]))
        return streaming._dense_attention(q, k, v, scale=softmax_scale, flash_attn_func=None)

    resolver = Mock(return_value=varlen_kernel)
    monkeypatch.setattr(streaming, "_stream_fa3", resolver)

    def run(*, staged, **flags):
        if staged:
            rows = slice(conditions, conditions + media + 1)
            layout = {
                "condition_rows": torch.arange(0),
                "media_rows": torch.arange(media),
                "seq_len": media + 1,
                "condition_span": (0, 0),
                "media_span": (0, media),
                "condition_staged": True,
            }
        else:
            rows = slice(None)
            layout = {
                "condition_rows": torch.arange(conditions),
                "media_rows": torch.arange(conditions, conditions + media),
                "seq_len": conditions + media + 1,
                "condition_span": (0, conditions),
                "media_span": (conditions, media),
            }
        context = StreamContext(cache=segmented, mode=StreamMode.NOISY, **layout, **flags)
        return attention._streaming_attention(q[rows], k[rows], v[rows], context)

    # Default: the flag is off, so the kernel is not even resolved.
    assert StreamContext.use_fa3 is False
    default_full = run(staged=False)
    default_staged = run(staged=True)
    resolver.assert_not_called()
    assert not lengths

    fa3_full = run(staged=False, use_fa3=True)
    assert lengths == [(conditions, conditions), (media, media + conditions)]
    fa3_staged = run(staged=True, use_fa3=True)
    assert lengths[2:] == [(media, media + conditions)]
    assert [call.args for call in resolver.call_args_list] == [(q.device, q.dtype)] * 2
    torch.testing.assert_close(fa3_full, default_full)
    torch.testing.assert_close(fa3_staged, default_staged)

    # Requested, but the kernel is unavailable for these rows: the default path runs.
    resolver.return_value = None
    del lengths[:]
    torch.testing.assert_close(run(staged=False, use_fa3=True), default_full, rtol=0, atol=0)
    torch.testing.assert_close(run(staged=True, use_fa3=True), default_staged, rtol=0, atol=0)
    assert not lengths
