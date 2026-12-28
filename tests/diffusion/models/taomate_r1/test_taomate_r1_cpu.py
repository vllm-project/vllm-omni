# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for the TaoMate-R1 streaming port."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.models.taomate_h3.attention import _STREAM_CONTEXT, StreamMode
from vllm_omni.diffusion.models.taomate_h3.geometry import CanvasGeometry
from vllm_omni.diffusion.models.taomate_h3.lora import TaoMateLoRAError, prepare_taomate_lora, taomate_lora_targets
from vllm_omni.diffusion.models.taomate_h3.schedule import student_sigmas
from vllm_omni.diffusion.models.taomate_r1.chunks import (
    align_frame_count,
    bank_for_chunk,
    chunk_audio_ids,
    compact_chunk_layout,
    plan_session,
)
from vllm_omni.diffusion.models.taomate_r1.conditioning import (
    build_encoder_inputs,
    condition_labels,
    extract_reference_images,
    reference_size,
    resize_references,
    validate_reference_short_edge,
)
from vllm_omni.diffusion.models.taomate_r1.lora import read_taomate_r1_banks
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

# ----------------------------------------------------------------------------
# session geometry and chunk plan


@pytest.mark.parametrize(
    ("num_frames", "aligned", "video_latents", "chunk_latents", "audio_latents"),
    [
        (107, 107, 32, [12, 10, 10], 178),
        (124, 124, 37, [12, 10, 10, 5], 207),
        (240, 243, 72, [12, 10, 10, 10, 10, 10, 10], 405),
        (22, 22, 7, [7], 37),
        (6, 22, 7, [7], 37),
    ],
)
def test_plan_follows_the_release_chunking(num_frames, aligned, video_latents, chunk_latents, audio_latents) -> None:
    plan = plan_session(num_frames)
    assert plan.frame_count == aligned == align_frame_count(num_frames)
    assert plan.video_latent_t == video_latents
    assert plan.audio_latent_t == audio_latents
    assert [chunk.video_latent_count for chunk in plan.chunks] == chunk_latents
    # Chunks tile the session without gaps on every axis.
    assert plan.chunks[0].frame_start == plan.chunks[0].video_latent_start == plan.chunks[0].audio_latent_start == 0
    for left, right in zip(plan.chunks, plan.chunks[1:]):
        assert left.frame_stop == right.frame_start
        assert left.video_latent_stop == right.video_latent_start
        assert left.audio_latent_stop == right.audio_latent_start
    last = plan.chunks[-1]
    assert (last.frame_stop, last.video_latent_stop, last.audio_latent_stop) == (aligned, video_latents, audio_latents)


@pytest.mark.parametrize("frames", [1, 2, 5])
def test_session_must_fill_the_first_video_decode_window(frames: int) -> None:
    with pytest.raises(OmniClientError, match="at least 6"):
        plan_session(frames)


def test_three_chunks_select_cold_warm_warm_and_skip_the_terminal_commit() -> None:
    plan = plan_session(39 + 34 + 34)
    assert [chunk.bank for chunk in plan.chunks] == ["cold", "warm", "warm"]
    assert [plan.commits_clean_history(chunk.index) for chunk in plan.chunks] == [True, True, False]
    assert bank_for_chunk(0) == "cold" and bank_for_chunk(7) == "warm"
    with pytest.raises(IndexError):
        plan.commits_clean_history(3)


def test_chunk_audio_ids_are_channel_major() -> None:
    plan = plan_session(107)
    ids = chunk_audio_ids(plan.chunks[1], audio_latent_t=plan.audio_latent_t)
    assert ids.tolist() == list(range(65, 122)) + list(range(178 + 65, 178 + 122))


# ----------------------------------------------------------------------------
# compact chunk layout


def _session_packed(*, text_len=7, canvas=CanvasGeometry(height=864, width=480), refs=((6, 4), (4, 8)), frames=107):
    plan = plan_session(frames)
    blocks = [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in refs]
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=text_len,
        latent_t=plan.video_latent_t,
        latent_h=canvas.latent_h,
        latent_w=canvas.latent_w,
        audio_t=plan.audio_latent_t,
        ref_blocks=blocks,
    )
    reference_rows = sum((h // 2) * (w // 2) for h, w in refs)
    return plan, packed, reference_rows, canvas


def test_compact_layout_gathers_global_positions_for_every_chunk() -> None:
    plan, packed, reference_rows, canvas = _session_packed()
    text_tags = torch.tensor([1, 1, 0, 0, 1, 1, 1])
    packed["token_tags"][packed["text_pos"]] = text_tags
    img_pos = packed["img_pos"].view(-1)
    for chunk in plan.chunks:
        layout = compact_chunk_layout(
            packed,
            reference_rows=reference_rows,
            chunk=chunk,
            frame_rows=canvas.frame_rows,
            audio_latent_t=plan.audio_latent_t,
        )
        nt, nr = 7, reference_rows
        na = 2 * chunk.audio_latent_count
        nv = chunk.video_latent_count * canvas.frame_rows
        used = nt + nr + na + nv
        assert layout["seq_len"] % 64 == 0 and layout["seq_len"] >= used
        assert layout["cu_seqlens"].tolist() == [0, used, layout["seq_len"]]
        # Text and references are the same rows in every chunk; targets move along the session.
        grid = packed["img_position_ids"]
        assert torch.equal(layout["img_position_ids"][:nt], grid[packed["text_pos"]])
        assert torch.equal(layout["img_position_ids"][nt : nt + nr], grid[img_pos[:nr]])
        video_global = img_pos[nr:][
            chunk.video_latent_start * canvas.frame_rows : chunk.video_latent_stop * canvas.frame_rows
        ]
        assert torch.equal(layout["img_position_ids"][nt + nr + na : used], grid[video_global])
        assert torch.equal(layout["token_tags"][:nt], text_tags)
        assert (layout["token_tags"][used:] == -1).all()
        assert layout["update_mask"].tolist() == [False] * nr + [True] * nv
        assert layout["audio_pos"].tolist() == list(range(nt + nr, nt + nr + na))
        assert layout["video_spans"][0]["start"] == nt + nr + na


def test_media_layout_keeps_the_full_layouts_media_rows_and_positions() -> None:
    plan, packed, reference_rows, canvas = _session_packed()
    for chunk in plan.chunks:
        options = dict(
            reference_rows=reference_rows, chunk=chunk, frame_rows=canvas.frame_rows, audio_latent_t=plan.audio_latent_t
        )
        full = compact_chunk_layout(packed, **options)
        media = compact_chunk_layout(packed, with_condition=False, **options)
        conditions = 7 + reference_rows
        used = int(full["cu_seqlens"][1]) - conditions
        assert media["text_pos"].numel() == 0 and media["update_mask"].all()
        assert media["cu_seqlens"].tolist() == [0, used, media["seq_len"]] and media["seq_len"] % 64 == 0
        # Same media rows in the same order, with the same global RoPE positions and tags.
        assert torch.equal(media["img_position_ids"][:used], full["img_position_ids"][conditions : conditions + used])
        assert torch.equal(media["token_tags"][:used], full["token_tags"][conditions : conditions + used])
        assert torch.equal(media["audio_pos"], full["audio_pos"] - conditions)
        assert media["video_spans"][0]["start"] == full["video_spans"][0]["start"] - conditions


@pytest.mark.parametrize("failure", ["register", "stream"])
def test_condition_kv_cache_retries_failed_host_allocation(monkeypatch, failure):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_r1 import condition_kv

    cache = condition_kv.R1ConditionKVCache(
        phases=1,
        num_layers=1,
        capacity_rows=8,
        heads=1,
        head_dim=2,
        dtype=torch.float32,
        device="cuda",
        host_quantization="int8",
    )
    # Exercise CUDA pool ownership with small CPU tensors.
    empty = torch.empty
    monkeypatch.setattr(
        condition_kv,
        "torch",
        SimpleNamespace(
            empty=lambda shape, *, dtype, **kwargs: empty(shape, dtype=dtype), float32=torch.float32, int8=torch.int8
        ),
    )
    register, unregister, stream = Mock(), Mock(), Mock()
    monkeypatch.setattr(condition_kv, "_register_host_memory", register)
    monkeypatch.setattr(condition_kv, "_unregister_host_memory", unregister)
    monkeypatch.setattr(condition_kv, "current_omni_platform", SimpleNamespace(Stream=stream))
    failing = register if failure == "register" else stream
    failing.side_effect = RuntimeError("injected failure")
    with pytest.raises(RuntimeError, match="injected failure"):
        cache.claim("first", 4)
    assert not cache.owns("first")
    assert cache._storage is cache._ring is cache._scales is cache._copy_stream is None
    if failure == "stream":
        unregister.assert_called_once_with(register.call_args.args[0])
    else:
        unregister.assert_not_called()

    failing.side_effect = None
    assert cache.claim("retry", 4)
    assert register.call_count == 2
    assert cache._storage is register.call_args.args[0]
    assert cache._scales is not None and cache._ring is not None
    assert cache._copy_stream is stream.return_value


def test_condition_kv_cache_refuses_sessions_past_its_capacity() -> None:
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    shape = dict(phases=4, num_layers=2, capacity_rows=8, heads=1, head_dim=2, dtype=torch.bfloat16)
    assert R1ConditionKVCache.device_bytes(**shape) == 4 * 2 * 2 * 8 * 1 * 2 * 2
    # The host tier keeps only a restore ring and one layer's temporaries on the device.
    assert R1ConditionKVCache.device_bytes(**shape, host_quantization="none") == 0
    assert R1ConditionKVCache.device_bytes(**shape, host_quantization="fp8") == 2 * 2 * 8 * 2 + 2 * 2 * 8 * 2 * 2
    assert R1ConditionKVCache.storage_bytes(**shape, host_quantization="int8") == 4 * 2 * 2 * 8 * 1 * 2
    cache = R1ConditionKVCache(**shape, device="cpu")
    assert cache.claim("a", 8) and cache.owns("a") and not cache.ready("a", 0)
    # A larger session takes the cache away from "a" but runs uncached.
    assert not cache.claim("b", 9) and not cache.owns("a") and not cache.owns("b")
    assert cache.claim("c", 3)
    cache.release("a")
    assert cache.owns("c")
    cache.release("c")
    assert not cache.owns("c")


class _ConditionStaging:
    """Stands in for the segmented KV's staged condition rows: one K/V pair per layer."""

    def __init__(self, layers, rows, heads, dim):
        self.views = [
            (torch.zeros(rows, heads, dim, dtype=torch.bfloat16), torch.zeros(rows, heads, dim, dtype=torch.bfloat16))
            for _ in range(layers)
        ]

    def condition_views(self, layer):
        return self.views[layer]


@pytest.mark.parametrize(("host_quantization", "atol"), [(None, 0.0), ("none", 0.0), ("fp8", 0.13), ("int8", 0.02)])
def test_condition_kv_cache_restores_each_phase_from_device_or_host(host_quantization, atol) -> None:
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    layers, rows, heads, dim = 3, 5, 2, 4
    cache = R1ConditionKVCache(
        phases=2,
        num_layers=layers,
        capacity_rows=8,
        heads=heads,
        head_dim=dim,
        dtype=torch.bfloat16,
        device="cpu",
        host_quantization=host_quantization,
    )
    assert cache.claim("s", rows)
    staging = _ConditionStaging(layers, rows, heads, dim)
    generator = torch.Generator().manual_seed(0)
    phases = []
    for phase in range(2):
        written = [
            tuple(torch.randn(rows, heads, dim, generator=generator).to(torch.bfloat16) for _ in range(2))
            for _ in range(layers)
        ]
        for view, values in zip(staging.views, written):
            for target, value in zip(view, values):
                target.copy_(value)
        cache.store("s", phase, staging)
        phases.append(written)
    for phase in (1, 0):
        for view in staging.views:
            for target in view:
                target.zero_()
        cache.restore("s", phase, staging)
        for layer in range(layers):
            cache.wait_layer(layer)
            for got, want in zip(staging.views[layer], phases[phase][layer]):
                torch.testing.assert_close(got, want, rtol=0.07, atol=atol)
    if host_quantization is None:
        assert cache._storage.device.type == "cpu" and cache._ring is None
    else:
        assert cache.offloaded and (cache._ring is None) == (host_quantization == "none")


def _hybrid_cache(layers=5, host_layers=2, rows=5, heads=2, dim=4, overlap_d2d=False):
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    cache = R1ConditionKVCache(
        phases=4,
        num_layers=layers,
        capacity_rows=8,
        heads=heads,
        head_dim=dim,
        dtype=torch.bfloat16,
        device="cpu",
        host_quantization="none",
        host_layers=host_layers,
        overlap_d2d=overlap_d2d,
    )
    return cache, _ConditionStaging(layers, rows, heads, dim)


def _fill_staging(staging, generator):
    written = [
        tuple(torch.randn(target.shape, generator=generator).to(torch.bfloat16) for target in view)
        for view in staging.views
    ]
    for view, values in zip(staging.views, written):
        for target, value in zip(view, values):
            target.copy_(value)
    return written


def _assert_restores(cache, staging, phase, want) -> None:
    for view in staging.views:
        for target in view:
            target.zero_()
    cache.restore("s", phase, staging)
    for layer, values in enumerate(want):
        cache.wait_layer(layer)
        for got, value in zip(staging.views[layer], values):
            assert torch.equal(got, value)


def test_condition_kv_cache_splits_layers_between_device_and_host() -> None:
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    cache, staging = _hybrid_cache()
    shape = dict(phases=4, num_layers=5, capacity_rows=8, heads=2, head_dim=4, dtype=torch.bfloat16)
    layer_bytes = 4 * 2 * 8 * 2 * 4 * 2
    # The device holds the first three layers, the host the last two.
    assert R1ConditionKVCache.device_bytes(**shape, host_quantization="none", host_layers=2) == 3 * layer_bytes
    assert R1ConditionKVCache.device_bytes(**shape, host_quantization="none") == 0
    assert R1ConditionKVCache.device_bytes(**shape) == 5 * layer_bytes
    assert all(tensor is None for tensor in (cache._storage, cache._resident))
    assert cache.claim("s", 5)
    assert cache._resident is not None and cache._storage is not None
    assert cache._resident.shape == (4, 3, 2, 8, 2, 4) and cache._storage.shape == (4, 2, 2, 8, 2, 4)
    assert cache._ring is None and cache._scales is None and cache.offloaded
    assert cache._resident.nbytes == 3 * layer_bytes and cache._storage.nbytes == 2 * layer_bytes

    generator = torch.Generator().manual_seed(0)
    phases = []
    for phase in range(4):
        phases.append(_fill_staging(staging, generator))
        assert not cache.ready("s", phase)
        cache.store("s", phase, staging)
    for phase in (3, 0, 2, 1):
        _assert_restores(cache, staging, phase, phases[phase])
    # Each layer sits on its own tier.
    assert torch.equal(cache._resident[1, 2, 0, :5], phases[1][2][0])
    assert torch.equal(cache._storage[1, 0, 1, :5], phases[1][3][1])

    # Overwriting one phase leaves the others.
    phases[2] = _fill_staging(staging, generator)
    cache.store("s", 2, staging)
    for phase in range(4):
        _assert_restores(cache, staging, phase, phases[phase])

    resident, storage = cache._resident, cache._storage
    cache.release("s")
    assert not cache.owns("s") and not any(cache.ready("s", phase) for phase in range(4))
    with pytest.raises(RuntimeError, match="not stored"):
        cache.restore("s", 0, staging)
    with pytest.raises(RuntimeError, match="not held"):
        cache.store("s", 0, staging)
    # The next session reuses both tiers and starts with nothing stored.
    assert cache.claim("s", 5) and not cache.ready("s", 0)
    assert cache._resident is resident and cache._storage is storage
    assert not cache.claim("large", 9) and not cache.owns("s")


@pytest.mark.parametrize(
    ("host_layers", "host_quantization", "match"),
    [
        (0, "none", "between 1 and 4"),
        (5, "none", "between 1 and 4"),
        (-1, "none", "between 1 and 4"),
        (True, "none", "integer"),
        (2.0, "none", "integer"),
        ("2", "none", "integer"),
        (2, None, "lossless"),
        (2, "fp8", "lossless"),
        (2, "int8", "lossless"),
    ],
)
def test_condition_kv_cache_rejects_bad_layer_splits(host_layers, host_quantization, match) -> None:
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    shape = dict(
        phases=4,
        num_layers=5,
        capacity_rows=8,
        heads=2,
        head_dim=4,
        dtype=torch.bfloat16,
        host_quantization=host_quantization,
        host_layers=host_layers,
    )
    with pytest.raises(ValueError, match=match):
        R1ConditionKVCache(**shape, device="cpu")
    with pytest.raises(ValueError, match=match):
        R1ConditionKVCache.device_bytes(**shape)


def test_condition_kv_cache_split_restore_issues_host_layers_first(monkeypatch) -> None:
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.taomate_r1 import condition_kv

    cache, staging = _hybrid_cache()
    assert cache.claim("s", 5)
    written = _fill_staging(staging, torch.Generator().manual_seed(1))
    log: list[tuple] = []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            log.append((self.name, "wait", event.stream))

        def synchronize(self):
            log.append((self.name, "sync"))

    class _Event:
        def record(self, stream):
            self.stream = stream.name

    compute, copy = _Stream("compute"), _Stream("copy")
    active = [compute]

    @contextmanager
    def use(stream):
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(
        condition_kv,
        "current_omni_platform",
        SimpleNamespace(Event=_Event, stream=use, current_stream=lambda: active[-1]),
    )
    # Stand in for the GPU's copy stream; the tensors stay on the CPU.
    cache._copy_stream = copy
    for name in ("_store_layers", "_restore_layer"):
        method = getattr(cache, name)

        def logged(*args, _name=name, _method=method):
            log.append((active[-1].name, _name, *args[1:-1]))
            return _method(*args)

        monkeypatch.setattr(cache, name, logged)

    cache.store("s", 0, staging)
    # The store waits for the forward that filled the staging; the next forward waits for the store.
    assert log == [("copy", "wait", "compute"), ("copy", "_store_layers"), ("compute", "wait", "copy")]
    log.clear()
    for view in staging.views:
        for target in view:
            target.zero_()
    cache.restore("s", 0, staging)
    # Host layers go to the copy stream behind the staging's last reader, then
    # the resident layers copy on the compute stream without waiting for them.
    assert log == [
        ("copy", "wait", "compute"),
        ("copy", "_restore_layer", 3),
        ("copy", "_restore_layer", 4),
        ("compute", "_restore_layer", 0),
        ("compute", "_restore_layer", 1),
        ("compute", "_restore_layer", 2),
    ]
    log.clear()
    for layer in range(5):
        cache.wait_layer(layer)
    assert log == [("compute", "wait", "copy")] * 2
    for view, values in zip(staging.views, written):
        assert torch.equal(view[0], values[0]) and torch.equal(view[1], values[1])
    log.clear()
    cache.release("s")
    assert log == [("copy", "sync")]
    # Waits of the released restore are gone.
    cache.wait_layer(4)
    assert log == [("copy", "sync")]


def _recording_streams(monkeypatch, cache, log):
    """Fake compute/copy/D2D streams on ``cache``; the tensors stay on the CPU."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.taomate_r1 import condition_kv

    class _Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            log.append((self.name, "wait", event.stream))

        def synchronize(self):
            log.append((self.name, "sync"))

    class _Event:
        def record(self, stream):
            self.stream = stream.name

    active = [_Stream("compute")]

    @contextmanager
    def use(stream):
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(
        condition_kv,
        "current_omni_platform",
        SimpleNamespace(Event=_Event, stream=use, current_stream=lambda: active[-1]),
    )
    cache._copy_stream = _Stream("copy")
    cache._d2d_stream = _Stream("d2d")
    restore_layer = cache._restore_layer

    def logged(phase, layer, segmented):
        log.append((active[-1].name, "restore", layer))
        return restore_layer(phase, layer, segmented)

    monkeypatch.setattr(cache, "_restore_layer", logged)


def _zero_staging(staging) -> None:
    for view in staging.views:
        for target in view:
            target.zero_()


def _assert_staged(staging, written) -> None:
    for view, values in zip(staging.views, written):
        assert torch.equal(view[0], values[0]) and torch.equal(view[1], values[1])


def test_condition_kv_cache_overlap_d2d_restores_resident_layers_on_a_second_stream(monkeypatch) -> None:
    cache, staging = _hybrid_cache(overlap_d2d=True)
    assert cache.overlap_d2d and cache.claim("s", 5)
    written = _fill_staging(staging, torch.Generator().manual_seed(2))
    log: list[tuple] = []
    _recording_streams(monkeypatch, cache, log)

    cache.store("s", 0, staging)
    # Stores stay on the copy stream, fenced on the compute stream as without the switch.
    assert log == [("copy", "wait", "compute"), ("compute", "wait", "copy")]
    log.clear()
    _zero_staging(staging)
    cache.restore("s", 0, staging)
    # Both side streams start behind the staging's last reader; nothing runs on the compute stream.
    assert log == [
        ("copy", "wait", "compute"),
        ("d2d", "wait", "compute"),
        ("copy", "restore", 3),
        ("copy", "restore", 4),
        ("d2d", "restore", 0),
        ("d2d", "restore", 1),
        ("d2d", "restore", 2),
    ]
    log.clear()
    for layer in range(5):
        cache.wait_layer(layer)
    # Every layer is waited for on the stream that copied it.
    assert log == [("compute", "wait", "d2d")] * 3 + [("compute", "wait", "copy")] * 2
    _assert_staged(staging, written)
    log.clear()
    cache.release("s")
    assert log == [("copy", "sync"), ("d2d", "sync")]
    log.clear()

    # Switched off on a cache that owns the second stream: the original path,
    # resident layers on the compute stream and never waited for.
    cache.overlap_d2d = False
    assert cache.claim("s", 5)
    cache.store("s", 0, staging)
    log.clear()
    _zero_staging(staging)
    cache.restore("s", 0, staging)
    assert log == [
        ("copy", "wait", "compute"),
        ("copy", "restore", 3),
        ("copy", "restore", 4),
        ("compute", "restore", 0),
        ("compute", "restore", 1),
        ("compute", "restore", 2),
    ]
    log.clear()
    for layer in range(5):
        cache.wait_layer(layer)
    assert log == [("compute", "wait", "copy")] * 2
    _assert_staged(staging, written)
    log.clear()
    # A claim by the next session drains both streams too.
    assert cache.claim("next", 5)
    assert log == [("copy", "sync"), ("d2d", "sync")]


@pytest.mark.parametrize("failing_layer", [3, 1])
def test_condition_kv_cache_overlap_d2d_drains_both_streams_when_a_restore_fails(monkeypatch, failing_layer) -> None:
    cache, staging = _hybrid_cache(overlap_d2d=True)
    assert cache.claim("s", 5)
    written = _fill_staging(staging, torch.Generator().manual_seed(3))
    log: list[tuple] = []
    _recording_streams(monkeypatch, cache, log)
    cache.store("s", 0, staging)
    cache.restore("s", 0, staging)
    assert cache._layer_ready is not None
    restore_layer = cache._restore_layer
    fail = [True]

    def failing(phase, layer, segmented):
        if layer == failing_layer and fail[0]:
            raise KeyboardInterrupt
        return restore_layer(phase, layer, segmented)

    monkeypatch.setattr(cache, "_restore_layer", failing)
    log.clear()
    # Layer 3 is the first copy issued, layer 1 fails after the host layers were issued.
    with pytest.raises(KeyboardInterrupt):
        cache.restore("s", 0, staging)
    assert log[-2:] == [("copy", "sync"), ("d2d", "sync")]
    # No wait survives from this or the previous restore.
    assert cache._layer_ready is None
    log.clear()
    cache.wait_layer(0)
    assert log == []

    fail[0] = False
    _zero_staging(staging)
    cache.restore("s", 0, staging)
    _assert_staged(staging, written)


def test_condition_kv_cache_overlap_d2d_needs_a_split_and_keeps_the_cpu_path() -> None:
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    shape = dict(phases=4, num_layers=5, capacity_rows=8, heads=2, head_dim=4, dtype=torch.bfloat16)
    for host_quantization in (None, "none", "fp8"):
        with pytest.raises(ValueError, match="overlap_d2d needs host_layers"):
            R1ConditionKVCache(**shape, device="cpu", host_quantization=host_quantization, overlap_d2d=True)
    split = dict(shape, host_quantization="none", host_layers=2)
    # A second stream, no device memory.
    assert R1ConditionKVCache.device_bytes(**split, overlap_d2d=True) == R1ConditionKVCache.device_bytes(**split)
    assert not R1ConditionKVCache(**split, device="cpu").overlap_d2d

    # On the CPU there is no side stream: the switch changes nothing.
    cache, staging = _hybrid_cache(overlap_d2d=True)
    assert cache.claim("s", 5)
    assert cache._copy_stream is None and cache._d2d_stream is None
    generator = torch.Generator().manual_seed(4)
    phases = []
    for phase in range(4):
        phases.append(_fill_staging(staging, generator))
        cache.store("s", phase, staging)
    for phase in (2, 0, 3, 1):
        _assert_restores(cache, staging, phase, phases[phase])
    assert cache._layer_ready is None


@pytest.mark.parametrize("overlap_d2d", [False, True])
def test_condition_kv_cache_creates_the_d2d_stream_only_when_enabled(monkeypatch, overlap_d2d) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_r1 import condition_kv

    cache = condition_kv.R1ConditionKVCache(
        phases=1,
        num_layers=2,
        capacity_rows=8,
        heads=1,
        head_dim=2,
        dtype=torch.float32,
        device="cuda",
        host_quantization="none",
        host_layers=1,
        overlap_d2d=overlap_d2d,
    )
    # Exercise CUDA pool ownership with small CPU tensors.
    empty = torch.empty
    monkeypatch.setattr(
        condition_kv, "torch", SimpleNamespace(empty=lambda shape, *, dtype, **kwargs: empty(shape, dtype=dtype))
    )
    monkeypatch.setattr(condition_kv, "_register_host_memory", Mock())
    monkeypatch.setattr(condition_kv, "_unregister_host_memory", Mock())
    copy, d2d = Mock(), Mock()
    stream = Mock(side_effect=[copy, d2d])
    monkeypatch.setattr(condition_kv, "current_omni_platform", SimpleNamespace(Stream=stream))
    assert cache.claim("s", 4)
    assert cache._copy_stream is copy
    assert cache._d2d_stream is (d2d if overlap_d2d else None)
    assert stream.call_count == 1 + overlap_d2d
    cache.release("s")
    copy.synchronize.assert_called_once_with()
    assert d2d.synchronize.call_count == int(overlap_d2d)


def test_condition_kv_overlap_d2d_config_requires_host_layers() -> None:
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache
    from vllm_omni.diffusion.models.taomate_r1.pipeline import condition_kv_overlap_d2d

    assert condition_kv_overlap_d2d(False, None) is False
    assert condition_kv_overlap_d2d(False, 16) is False
    assert condition_kv_overlap_d2d(True, 16) is True
    with pytest.raises(ValueError, match="requires taomate_r1_condition_kv_host_layers"):
        condition_kv_overlap_d2d(True, None)

    pipeline = _r1_pipeline(
        transformer=SimpleNamespace(arch=SimpleNamespace(num_layers=5, attention_head_dim=4), streaming_local_heads=2),
        _r1_condition_tokens=8,
        _r1_condition_kv_enabled=True,
        _r1_condition_kv_host="none",
        _r1_condition_kv_host_layers=2,
    )
    # Pipelines without the attribute keep the original restore.
    shape = pipeline._condition_kv_shape()
    assert shape["overlap_d2d"] is False
    assert not R1ConditionKVCache(**shape, device="cpu").overlap_d2d
    pipeline._r1_condition_kv_overlap_d2d = True
    shape = pipeline._condition_kv_shape()
    assert R1ConditionKVCache(**shape, device="cpu").overlap_d2d
    assert pipeline._condition_kv_bytes() == R1ConditionKVCache.device_bytes(**dict(shape, overlap_d2d=False))


def test_condition_kv_host_layers_config_requires_the_lossless_host_cache() -> None:
    from vllm_omni.diffusion.models.taomate_r1.pipeline import condition_kv_host_layers

    assert condition_kv_host_layers(None, False, None) is None
    assert condition_kv_host_layers(None, True, "fp8") is None
    assert condition_kv_host_layers(16, True, "none") == 16
    for value in (0, -3, True, 16.0, "16", [16]):
        with pytest.raises(ValueError, match="positive integer"):
            condition_kv_host_layers(value, True, "none")
    for enabled, host in ((False, "none"), (True, None), (True, "fp8"), (True, "int8")):
        with pytest.raises(ValueError, match="kv_host_quantization"):
            condition_kv_host_layers(16, enabled, host)


def test_r1_usp2_experiment_deploy_opts_into_the_split_cache() -> None:
    from vllm_omni.config.stage_config import load_deploy_config
    from vllm_omni.diffusion.models.taomate_r1.pipeline import (
        condition_kv_host_layers,
        condition_kv_host_quantization,
    )

    deploy = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / "taomate_r1_usp2_realtime.yaml"
    stage = load_deploy_config(deploy).stages[0]
    model_config = stage.engine_extras["model_config"]
    assert model_config["taomate_r1_condition_kv_cache"] is True
    assert model_config["taomate_r1_condition_tokens"] == 16640
    assert model_config["taomate_r1_fa3"] is True and model_config["taomate_r1_pack_qkv"] is True
    assert model_config["taomate_h3_vae_stack_tiling"] is False and model_config["taomate_h3_decode_overlap"] is True
    # The release's 2048-pixel reference short edge stays the default.
    assert "taomate_r1_reference_short_edge" not in model_config
    host = condition_kv_host_quantization(True, stage.kv_offload_config)
    assert host == "none"
    assert condition_kv_host_layers(model_config["taomate_r1_condition_kv_host_layers"], True, host) == 16


@pytest.mark.parametrize("mode", ["realtime", "full_request"])
def test_r1_deploy_cache_is_opt_in(mode: str) -> None:
    from vllm_omni.config.stage_config import load_deploy_config

    deploy = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / f"taomate_r1_usp4_{mode}.yaml"
    stage = load_deploy_config(deploy).stages[0]
    assert stage.engine_extras["model_config"]["taomate_r1_condition_kv_cache"] is False
    assert stage.kv_offload_config is None


def test_kv_offload_config_moves_the_condition_kv_cache_to_the_host() -> None:
    from vllm_omni.diffusion.models.taomate_r1.pipeline import condition_kv_host_quantization

    assert condition_kv_host_quantization(True, None) is None
    assert condition_kv_host_quantization(False, None) is None
    assert condition_kv_host_quantization(True, {"mode": "on"}) == "none"
    assert condition_kv_host_quantization(True, {"mode": "on", "kv_host_quantization": "fp8"}) == "fp8"
    with pytest.raises(ValueError, match="taomate_r1_condition_kv_cache"):
        condition_kv_host_quantization(False, {"mode": "on"})


def test_compact_layout_rejects_a_mismatched_canvas() -> None:
    plan, packed, reference_rows, canvas = _session_packed()
    with pytest.raises(ValueError, match="latent_grid"):
        compact_chunk_layout(
            packed,
            reference_rows=reference_rows,
            chunk=plan.chunks[0],
            frame_rows=canvas.frame_rows + 1,
            audio_latent_t=plan.audio_latent_t,
        )


# ----------------------------------------------------------------------------
# references


def test_reference_size_follows_the_release_rule() -> None:
    assert [image.size for image in resize_references([Image.new("RGB", (1024, 1536))], 768)] == [(768, 1152)]
    assert validate_reference_short_edge(768) == 768
    for bad in (100, 770, 8192):
        with pytest.raises(ValueError, match="multiple of 32"):
            validate_reference_short_edge(bad)
    assert reference_size(1024, 1536) == (2048, 3072)
    assert reference_size(1080, 1920) == (2048, 3648)
    assert reference_size(777, 513) == (3104, 2048)
    assert reference_size(1, 4) == (2048, 8192)
    assert reference_size(4, 1) == (8192, 2048)


def test_reference_pixel_budget_accepts_aligned_total_at_limit(monkeypatch) -> None:
    from vllm_omni.diffusion.models.taomate_r1 import conditioning

    monkeypatch.setattr(conditioning, "_MAX_TOTAL_REFERENCE_PIXELS", 2 * 256 * 1024)
    images = [Image.new("RGB", (1025, 256)), Image.new("RGB", (256, 1025))]
    assert [image.size for image in resize_references(images, 256)] == [(1024, 256), (256, 1024)]


@pytest.mark.parametrize("sizes", [[(1, 4096)], [(4096, 1)], [(9, 1), (1, 9), (1, 1)]])
def test_reference_pixel_budget_rejects_before_any_resize(sizes, monkeypatch) -> None:
    images = [Image.new("RGB", size) for size in sizes]

    def unexpected_resize(*args, **kwargs):
        pytest.fail("all references must be validated before resizing the first image")

    monkeypatch.setattr(Image.Image, "resize", unexpected_resize)
    with pytest.raises(OmniClientError, match="total pixels"):
        resize_references(images)


def test_references_keep_order_and_reject_other_modalities() -> None:
    first, second = Image.new("RGB", (40, 30), "red"), Image.new("RGB", (30, 40), "blue")
    images = extract_reference_images({"image": [first, second]})
    assert [image.size for image in images] == [(40, 30), (30, 40)]
    assert condition_labels(2) == [("image", 1), ("image", 2)]
    with pytest.raises(OmniClientError, match="at least one image"):
        extract_reference_images({})
    with pytest.raises(OmniClientError, match="unsupported inputs"):
        extract_reference_images({"image": [first], "video": ["clip.mp4"]})
    with pytest.raises(OmniClientError, match="1 to 9"):
        extract_reference_images({"image": [first] * 10})


def test_encoder_inputs_describe_the_whole_session() -> None:
    plan = plan_session(107)
    images = [Image.new("RGB", (64, 96), "red"), Image.new("RGB", (96, 64), "blue")]
    prepared = build_encoder_inputs("<Picture 2> beside <Picture 1>", images, plan=plan, height=1344, width=768)
    assert prepared.condition_labels == [("image", 1), ("image", 2)]
    assert prepared.media.task == "ref2va"
    assert (prepared.media.latent_t, prepared.media.audio_t) == (plan.video_latent_t, plan.audio_latent_t)
    assert [tuple(image.shape) for image in prepared.media.images] == [(96, 64, 3), (64, 96, 3)]
    with pytest.raises(OmniClientError):
        build_encoder_inputs("  ", images, plan=plan, height=1344, width=768)


# ----------------------------------------------------------------------------
# LoRA banks


class _TinyArch:
    num_layers = 1
    token_refiner_num_layers = 1
    num_attention_heads = 2
    attention_head_dim = 4
    hidden_size = 8
    ffn_hidden_size = 6


def _tiny_targets() -> tuple[str, ...]:
    return taomate_lora_targets(num_blocks=1, num_refiner_blocks=1)


def _write_banks(root: Path, shapes: dict[str, tuple[int, int]], *, rank=4, alpha=4.0, seeds=(1, 2)) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for role, seed in zip(("cold", "warm"), seeds):
        generator = torch.Generator().manual_seed(seed)
        tensors = {}
        for target, (out_features, in_features) in shapes.items():
            tensors[f"{target}.lora_a"] = torch.randn(rank, in_features, generator=generator)
            tensors[f"{target}.lora_b"] = torch.randn(out_features, rank, generator=generator)
        (root / role).mkdir(exist_ok=True)
        save_file(tensors, str(root / role / "adapter_model.safetensors"))
        (root / role / "config.json").write_text(json.dumps({"rank": rank, "alpha": alpha}))
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_variant": "Ref2VA",
                "rank": rank,
                "alpha": alpha,
                "banks": {"cold": "cold/adapter_model.safetensors", "warm": "warm/adapter_model.safetensors"},
            }
        )
    )
    return root


def test_bank_config_resolves_both_adapter_directories(tmp_path) -> None:
    shapes = {target: (4, 8) for target in _tiny_targets()}
    root = _write_banks(tmp_path / "r1", shapes)
    banks = read_taomate_r1_banks(root)
    assert banks == {"cold": (root / "cold").resolve(), "warm": (root / "warm").resolve()}


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda config: config.update(model_variant="FL2VA"), "Ref2VA"),
        (lambda config: config["banks"].pop("warm"), "exactly the banks"),
        (lambda config: config["banks"].update(warm="../outside/adapter_model.safetensors"), "inside"),
        (lambda config: config["banks"].update(warm="warm/other.safetensors"), "adapter_model.safetensors"),
        (lambda config: config["banks"].update(warm="cold/adapter_model.safetensors"), "distinct"),
        (lambda config: config.update(rank=8), "differs from the root"),
    ],
)
def test_bank_config_rejects_unrelated_layouts(tmp_path, mutate, match) -> None:
    shapes = {target: (4, 8) for target in _tiny_targets()}
    root = _write_banks(tmp_path / "r1", shapes)
    config = json.loads((root / "config.json").read_text())
    mutate(config)
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(TaoMateLoRAError, match=match):
        read_taomate_r1_banks(root)


def test_bank_config_requires_the_root_directory(tmp_path) -> None:
    root = _write_banks(tmp_path / "r1", {target: (4, 8) for target in _tiny_targets()})
    with pytest.raises(TaoMateLoRAError, match="TaoMate-R1 root"):
        read_taomate_r1_banks(root / "cold")


def _r1_pipeline(**attributes):
    from vllm_omni.diffusion.models.taomate_r1.pipeline import TaoMateR1Pipeline

    pipeline = TaoMateR1Pipeline.__new__(TaoMateR1Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._tm_lora_manager = None
    pipeline._r1_active_bank = "cold"
    pipeline._r1_bank_dirs = {}
    pipeline._r1_prepared = {}
    pipeline._r1_sessions = {}
    pipeline._r1_dump_latents_dir = None
    pipeline._r1_condition_kv = None
    pipeline._tm_decode_overlap = False
    pipeline._tm_profile_chunk = None
    pipeline._tm_profiler = None
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}
    for name, value in attributes.items():
        setattr(pipeline, name, value)
    return pipeline


@contextmanager
def _bank_manager_case(tmp_path, monkeypatch):
    """Two real TaoMate banks behind the production LoRA manager on tiny vLLM linears."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        linear,
        "dispatch_unquantized_gemm",
        lambda *_args, **_kwargs: lambda _layer, x, weight, bias=None: torch.nn.functional.linear(x, weight, bias),
    )
    with set_current_vllm_config(VllmConfig()):
        torch.manual_seed(5)
        transformer = nn.Module()
        transformer.arch = _TinyArch()
        layers = {}
        for target in _tiny_targets():
            parent = transformer
            *path, leaf = target.split(".")
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            if leaf == "qkv_proj":
                layer = linear.QKVParallelLinear(8, 4, 2, bias=False, params_dtype=torch.bfloat16)
            elif leaf == "fc1":
                layer = linear.MergedColumnParallelLinear(8, [6, 6], bias=False, params_dtype=torch.bfloat16)
            elif leaf == "out_proj":
                layer = linear.RowParallelLinear(8, 8, bias=False, params_dtype=torch.bfloat16)
            else:
                layer = linear.RowParallelLinear(6, 8, bias=False, params_dtype=torch.bfloat16)
            layer.weight.data.normal_()
            parent.add_module(leaf, layer)
            layers[f"transformer.{target}"] = layer
        shapes = {target.removeprefix("transformer."): tuple(layer.weight.shape) for target, layer in layers.items()}
        root = _write_banks(tmp_path / "r1", shapes, rank=8, alpha=8.0)
        bank_dirs = read_taomate_r1_banks(root)
        prepared = {}
        for role, bank_dir in bank_dirs.items():
            model, peft, _ = prepare_taomate_lora(bank_dir, transformer=transformer, device=torch.device("cpu"))
            prepared[role] = (model, peft)
        pipeline = _r1_pipeline(transformer=transformer, _r1_bank_dirs=bank_dirs, _r1_prepared=dict(prepared))
        manager = DiffusionLoRAManager(
            pipeline, torch.device("cpu"), torch.bfloat16, lora_path=str(root), lora_scale=0.0
        )
        try:
            yield pipeline, manager, prepared, layers
        finally:
            manager.close()


def test_manager_pins_both_banks_and_follows_the_pipelines_active_bank(tmp_path, monkeypatch) -> None:
    with _bank_manager_case(tmp_path, monkeypatch) as (pipeline, manager, prepared, layers):
        assert pipeline._tm_lora_manager is manager and pipeline._r1_prepared == {}
        bank_ids = {role: request.lora_int_id for role, request in manager._fixed_bank_requests.items()}
        assert set(bank_ids) == {"cold", "warm"} and len(set(bank_ids.values())) == 2
        assert set(bank_ids.values()) <= manager._pinned_adapters
        assert all(not manager.remove_adapter(adapter_id) for adapter_id in bank_ids.values())
        name = "transformer.blocks.0.attn.out_proj"
        x = torch.randn(3, 8).bfloat16()

        def expected(role: str) -> torch.Tensor:
            weights = prepared[role][0].loras[name]
            out = torch.nn.functional.linear(x, layers[name].weight)
            return out.addmm_(x @ weights.lora_a.T, weights.lora_b.T, alpha=weights.scaling)

        layer = pipeline.get_submodule(name)
        with torch.inference_mode():
            # The worker's per-step reselection keeps whichever bank the pipeline selected,
            # whatever the request carries.
            manager.set_request_adapters(None, 1.0)
            assert manager._active_adapter_id == bank_ids["cold"]
            torch.testing.assert_close(layer(x)[0], expected("cold"), rtol=0, atol=0)
            pipeline._select_bank("warm")
            assert manager._active_adapter_id == bank_ids["warm"]
            torch.testing.assert_close(layer(x)[0], expected("warm"), rtol=0, atol=0)
            manager.set_request_adapters(None, 1.0)
            assert manager._active_adapter_id == bank_ids["warm"]
            pipeline._select_bank("cold")
            torch.testing.assert_close(layer(x)[0], expected("cold"), rtol=0, atol=0)
            assert not torch.equal(expected("cold"), expected("warm"))


def test_lora_hooks_map_requests_to_their_bank(tmp_path) -> None:
    from vllm_omni.lora.request import LoRARequest

    root = _write_banks(tmp_path / "r1", {target: (4, 8) for target in _tiny_targets()})
    banks = read_taomate_r1_banks(root)
    cold, warm = object(), object()

    class _Model:
        def __init__(self, tag):
            self.tag = tag

        def clone(self, lora_id):
            return (self.tag, lora_id)

    pipeline = _r1_pipeline(
        _r1_bank_dirs=banks, _r1_prepared={"cold": (_Model(cold), "pc"), "warm": (_Model(warm), "pw")}
    )
    assert pipeline.diffusion_lora_fixed_banks(str(root)) == {role: str(path) for role, path in banks.items()}
    request = LoRARequest(lora_name="static:warm", lora_int_id=7, lora_path=str(banks["warm"]))
    assert pipeline._load_diffusion_lora_adapter(lora_request=request, lora_path=str(banks["warm"]), dtype=None) == (
        (warm, 7),
        "pw",
    )
    stray = LoRARequest(lora_name="x", lora_int_id=8, lora_path=str(tmp_path))
    with pytest.raises(ValueError, match="fixed cold/warm banks"):
        pipeline._load_diffusion_lora_adapter(lora_request=stray, lora_path=str(tmp_path), dtype=None)


# ----------------------------------------------------------------------------
# step execution over three chunks


def _segmented_state(*, capacity: int, heads=1, head_dim=2):
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
    from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
    from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

    pool = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=16, window_chunks=1, gpu_memory_fraction=0.01),
        num_layers=1,
        num_kv_heads=heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
        block_size=64,
        max_model_len=1_000_000,
        available_bytes=512 * 1024**2,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=1,
        device=torch.device("cpu"),
        segmented=ARDiffusionSegmentedKVSpec(
            block_size=64,
            max_retained_tokens=capacity,
            max_retained_segments=5,
            max_pending_tokens=capacity,
            max_pending_segments=2,
            initial_staging_tokens=capacity * 2,
        ),
    )
    return ARDiffusionKVState(pool, "test", {"main": pool.begin_request("test")}, num_layers=1)


@pytest.mark.parametrize("local_failure", [True, False])
def test_condition_kv_allocation_failure_aborts_all_ranks_and_retries(monkeypatch, local_failure):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache

    state = _segmented_state(capacity=64)
    pool = state.segmented("main").cache
    vote = Mock(return_value=False)
    monkeypatch.setattr(pool, "_agree_staging_allocation", vote)
    shape = dict(phases=1, num_layers=1, capacity_rows=8, heads=1, head_dim=2, dtype=torch.float32)
    cache = R1ConditionKVCache(**shape, device="cpu")
    pipeline = _r1_pipeline(
        _ar_diffusion_kv_state=state,
        _r1_condition_kv_enabled=True,
        _r1_condition_kv=cache,
        _r1_condition_tokens=8,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(pipeline, "_condition_kv_shape", lambda: shape)
    if local_failure:
        monkeypatch.setattr(cache, "_allocate", Mock(side_effect=RuntimeError("host registration failed")))
    with pytest.raises(RuntimeError, match="condition K/V allocation failed") as exc:
        pipeline._claim_condition_kv("test", 4)
    assert vote.call_args_list[0].args == (not local_failure,)
    assert (exc.value.__cause__ is not None) == local_failure
    assert not cache.owns("test")
    assert pipeline._r1_condition_kv is not cache

    vote.side_effect = bool
    assert pipeline._claim_condition_kv("test", 4)
    assert pipeline._r1_condition_kv.owns("test")
    pipeline._r1_condition_kv.release("test")
    assert not pipeline._claim_condition_kv("test", 9)
    assert not pipeline._r1_condition_kv.owns("test")


@pytest.mark.parametrize("enabled", [False, True])
def test_direct_output_exchange_must_match_on_every_rank(monkeypatch, enabled) -> None:
    from unittest.mock import Mock

    pool = _segmented_state(capacity=64).segmented("main").cache
    pipeline = _r1_pipeline(_r1_direct_output_exchange=enabled)
    # Every rank agrees with this one: both votes run, exactly one passes.
    vote = Mock(side_effect=bool)
    monkeypatch.setattr(pool, "_agree_staging_allocation", vote)
    pipeline._agree_direct_output_exchange(pool)
    assert [call.args for call in vote.call_args_list] == [(enabled,), (not enabled,)]

    # Another rank has the other setting: the all-rank minimum fails both votes.
    vote = Mock(return_value=False)
    monkeypatch.setattr(pool, "_agree_staging_allocation", vote)
    with pytest.raises(RuntimeError, match="disagree on taomate_r1_direct_output_exchange"):
        pipeline._agree_direct_output_exchange(pool)
    assert vote.call_count == 2

    # A pipeline without the attribute (older stubs) votes as disabled.
    vote = Mock(side_effect=bool)
    monkeypatch.setattr(pool, "_agree_staging_allocation", vote)
    _r1_pipeline()._agree_direct_output_exchange(pool)
    assert [call.args for call in vote.call_args_list] == [(False,), (True,)]


def test_default_condition_staging_covers_two_release_references() -> None:
    from vllm_omni.diffusion.models.taomate_r1.conditioning import default_condition_tokens

    # Two 3072x2048 references: 6144 Qwen3-VL tokens and 6144 anchor rows each.
    assert default_condition_tokens(2048) == 2 * 2 * 6144 + 1024
    assert default_condition_tokens(768) == 2 * 2 * 24 * 36 + 1024


def test_condition_staging_grows_at_admission_or_rejects_the_session(monkeypatch) -> None:
    pipeline = _r1_pipeline(_tm_default_canvas=CanvasGeometry(height=864, width=480), _r1_condition_tokens=128)
    state = _segmented_state(capacity=64)
    segmented = state.segmented("main")
    retained_rows, chunk_rows = pipeline._media_staging_rows()

    pipeline._reserve_condition_staging(segmented, 3000)
    assert segmented._staging().capacity >= retained_rows + chunk_rows + 3000

    def refuse(kv_branch, tokens):
        raise RuntimeError("AR-Diffusion memory budget cannot fit expanded segmented KV staging")

    monkeypatch.setattr(segmented.cache, "ensure_segmented_staging", refuse)
    with pytest.raises(OmniClientError, match="need 40000 condition rows; the deployment reserves 128"):
        pipeline._reserve_condition_staging(segmented, 40000)


class _RecordingManager:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.selected: list[str] = []

    def set_request_adapter(self, request, scale=1.0):
        assert request is None
        self.selected.append(self.pipeline.diffusion_lora_active_bank())


class _FakeTransformer(nn.Module):
    """Returns a bank-dependent constant velocity and stages K/V like the streaming attention."""

    VELOCITY = {"cold": 0.25, "warm": -0.5}

    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.calls: list[tuple[str, str, int]] = []
        # Condition K the media-only forwards found staged (each full forward writes its call index).
        self.staged: list[float] = []
        # (use_fa3, pack_qkv) the pipeline set on each forward's stream context.
        self.attention_flags: set[tuple[bool, bool]] = set()
        # (condition_staged, direct_fa3_output, direct_output_exchange) of each forward.
        self.direct_flags: set[tuple[bool, bool, bool]] = set()

    def plan_local_embed(self, **_kwargs):
        return None

    def forward(self, **kwargs):
        context = _STREAM_CONTEXT.get()
        assert context is not None
        self.attention_flags.add((context.use_fa3, context.pack_qkv))
        self.direct_flags.add((context.condition_staged, context.direct_fa3_output, context.direct_output_exchange))
        bank = self.pipeline.diffusion_lora_active_bank()
        session = next(iter(self.pipeline._r1_sessions.values()))
        img_pos = kwargs["img_pos_info"]["position_ids"]
        x = kwargs["x"][0]
        m_start, m_len = context.media_span
        heads, dim = context.cache.cache.num_kv_heads, context.cache.cache.head_size
        rows = lambda count, fill=0.0: torch.full((count, heads, dim), fill, dtype=torch.bfloat16)  # noqa: E731
        if context.condition_staged:
            # Media rows only: no text, no anchors.
            reference_rows = 0
            assert kwargs["text_pos_info"]["position_ids"].numel() == 0
            assert m_start == 0 and context.seq_len == x.shape[0]
            self.staged.append(float(context.cache.condition_views(0)[0][0, 0, 0]))
            context.cache.assemble(0, None, None, rows(m_len), rows(m_len))
        else:
            reference_rows = session.reference_rows
            # Anchors lead the visual rows of every full forward.
            assert torch.equal(x[img_pos[:reference_rows]], session.anchors)
            c_len = context.condition_span[1]
            fill = float(len(self.calls))
            context.cache.assemble(0, rows(c_len, fill), rows(c_len, fill), rows(m_len), rows(m_len))
        if context.mode is StreamMode.CLEAN_COMMIT:
            context.cache.stage(0)
        self.calls.append((bank, context.mode.value, m_len))
        velocity = self.VELOCITY[bank]
        video = torch.full((img_pos.numel(), 96), velocity)
        video[:reference_rows] = 0
        audio = torch.full((kwargs["audio_pos_info"]["position_ids"].numel(), 32), velocity)
        return video, audio


class _FakeVideoDecoder:
    def __init__(self):
        self.pushed: list[torch.Tensor] = []
        self.flushed = 0

    def push_device(self, latents):
        self.pushed.append(latents)
        frames = 34 if self.pushed[:-1] else 34
        start = 34 * (len(self.pushed) - 1)
        return start, np.zeros((frames, 2, 2, 3), np.uint8)

    @staticmethod
    def to_host(frames):
        return frames

    def flush(self):
        self.flushed += 1
        return 34 * len(self.pushed), np.zeros((5, 2, 2, 3), np.uint8)

    def reset(self):
        pass


class _FakeAudioDecoder:
    def __init__(self):
        self.appended: list[torch.Tensor] = []

    def append(self, latents):
        self.appended.append(latents)

    def decode_range(self, s0, s1):
        return np.zeros((s1 - s0, 2), np.float32)

    def skip_range(self, s1):
        pass

    def reset(self):
        pass


@pytest.mark.parametrize("condition_kv_cache", ["off", "device", "host_fp8"])
def test_three_chunk_session_runs_banks_commits_and_release_euler(tmp_path, condition_kv_cache) -> None:
    from vllm_omni.diffusion.models.taomate_r1 import pipeline as r1
    from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    plan, packed, reference_rows, canvas = _session_packed(text_len=5, refs=((2, 4),), frames=107)
    chunk_rows = max(c.video_latent_count * canvas.frame_rows + 2 * c.audio_latent_count for c in plan.chunks)
    bound = _segmented_state(capacity=3 * chunk_rows + 12 * canvas.frame_rows)
    pipeline = _r1_pipeline(
        device=torch.device("cpu"),
        _ar_diffusion_kv_state=bound,
        _tm_log_timings=False,
        _tm_output_rank=True,
        _r1_dump_latents_dir=tmp_path / "dump",
    )
    # The cached runs opt into FA3; packed QKV keeps its default everywhere.
    if condition_kv_cache != "off":
        pipeline._r1_fa3 = True
    # The two direct-output switches are independent: one cached run sets each.
    direct_fa3_output = condition_kv_cache == "device"
    direct_output_exchange = condition_kv_cache == "host_fp8"
    if direct_fa3_output:
        pipeline._r1_direct_fa3_output = True
    if direct_output_exchange:
        pipeline._r1_direct_output_exchange = True
    transformer = _FakeTransformer(pipeline)
    pipeline.transformer = transformer
    manager = _RecordingManager(pipeline)
    pipeline._tm_lora_manager = manager
    video_decoder, audio_decoder = _FakeVideoDecoder(), _FakeAudioDecoder()
    session = r1._R1Session(
        session_id="test",
        canvas=canvas,
        seed=9111,
        plan=plan,
        packed=packed,
        reference_rows=reference_rows,
        anchors=torch.randn(reference_rows, 96),
        text_embeddings=torch.randn(5, 16),
        cache=lambda: bound.segmented("main"),
        video_decoder=video_decoder,
        audio_decoder=audio_decoder,
    )
    pipeline._r1_sessions["test"] = session
    if condition_kv_cache != "off":
        host_quantization = "fp8" if condition_kv_cache == "host_fp8" else None
        pipeline._r1_condition_kv = R1ConditionKVCache(
            phases=4,
            num_layers=1,
            capacity_rows=64,
            heads=1,
            head_dim=2,
            dtype=torch.bfloat16,
            device="cpu",
            host_quantization=host_quantization,
        )
        session.condition_cached = pipeline._r1_condition_kv.claim("test", 5 + reference_rows)
        assert session.condition_cached
    built_layouts = []
    build_layout = session._chunk_layout

    def counting_layout(chunk):
        built_layouts.append(chunk.index)
        return build_layout(chunk)

    session._chunk_layout = counting_layout
    state = StepRequestState(request_id="req", sampling=OmniDiffusionSamplingParams(num_frames=107), prompt="p")
    state.chunk_num_steps, state.total_chunks, state.chunk_index = 3, plan.total_chunks, 0
    state.step_index = state.step_in_chunk = 0
    state.extra = {"taomate_session_id": "test"}

    sigmas_video, sigmas_audio = student_sigmas()
    outputs = []
    layouts_ahead = []
    while not state.request_denoise_completed:
        ahead = session.layout_ahead
        pipeline.prepare_next_chunk(state)
        layouts_ahead.append(None if ahead is None else ahead[0])
        chunk = plan.chunks[state.chunk_index]
        generator = torch.Generator().manual_seed(9111 + chunk.index * 97)
        noise_video = torch.randn(state.latents.shape, generator=generator)
        noise_audio = torch.randn(state.extra["audio_rows"].shape, generator=generator)
        assert torch.equal(state.latents, noise_video) and torch.equal(state.extra["audio_rows"], noise_audio)
        for _ in range(3):
            velocity = pipeline.denoise_step(None, states=[state])
            pipeline.step_scheduler(state, velocity)
        v = _FakeTransformer.VELOCITY[chunk.bank]
        expected_video = noise_video.clone()
        expected_audio = noise_audio.clone()
        for step in range(3):
            expected_video = expected_video + (sigmas_video[step] - sigmas_video[step + 1]) * torch.full_like(
                noise_video, v
            )
            expected_audio = expected_audio + (sigmas_audio[step] - sigmas_audio[step + 1]) * torch.full_like(
                noise_audio, v
            )
        torch.testing.assert_close(state.latents, expected_video, rtol=0, atol=0)
        torch.testing.assert_close(state.extra["audio_rows"], expected_audio, rtol=0, atol=0)
        outputs.append(pipeline.post_decode(state))

    facts = [output.output["metadata"]["stream"]["model"] for output in outputs]
    assert [(item["lora_bank"], item["clean_commit"]) for item in facts] == [
        ("cold", True),
        ("warm", True),
        ("warm", False),
    ]
    modes = [(bank, mode) for bank, mode, _ in transformer.calls]
    assert modes == (
        [("cold", "noisy")] * 3
        + [("cold", "clean_commit")]
        + [("warm", "noisy")] * 3
        + [("warm", "clean_commit")]
        + [("warm", "noisy")] * 3
    )
    assert set(manager.selected) == {"cold", "warm"}
    assert transformer.attention_flags == {(condition_kv_cache != "off", False)}
    # Only the media-only (staged-condition) forwards get the direct output exchange.
    want_direct = {(False, direct_fa3_output, False)}
    if condition_kv_cache != "off":
        want_direct.add((True, direct_fa3_output, direct_output_exchange))
    assert transformer.direct_flags == want_direct
    if condition_kv_cache != "off":
        # Chunk 1 (calls 4-7) stores the warm phases; chunk 2's student steps restore phases 0-2.
        assert transformer.staged == [4.0, 5.0, 6.0]
    else:
        assert transformer.staged == []
    # Two commits: chunk 0 (also the video sink) and chunk 1 are the retained history.
    committed = [m_len for _, mode, m_len in transformer.calls if mode == "clean_commit"]
    assert bound.segmented("main").history_tokens == sum(committed)
    assert [output.finished for output in outputs] == [False, False, True]
    # Chunks 1 and 2 reuse the layout prepared during the previous chunk's decode; nothing follows chunk 2.
    assert layouts_ahead == [None, 1, 2] and session.layout_ahead is None
    assert built_layouts == [0, 1, 2]
    assert video_decoder.flushed == 1 and len(audio_decoder.appended) == 3
    assert [tuple(latent.shape[2:3]) for latent in video_decoder.pushed] == [(12,), (10,), (10,)]
    assert sum(item.shape[-1] for item in audio_decoder.appended) == plan.audio_latent_t
    dumps = [torch.load(path) for path in sorted((tmp_path / "dump" / "test").glob("chunk_*.pt"))]
    assert [(item["lora_bank"], item["clean_commit"]) for item in dumps] == [
        ("cold", True),
        ("warm", True),
        ("warm", False),
    ]
    assert torch.equal(dumps[0]["anchors"], session.anchors) and dumps[1]["anchors"] is None


def test_video_api_leaves_reference_resizing_to_the_pipeline() -> None:
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
    from vllm_omni.model_extras.registry import should_preserve_reference_image_size

    # /v1/videos would otherwise stretch every reference to the output canvas before the 2048-edge resize.
    assert should_preserve_reference_image_size("TaoMateR1Pipeline", model=None)
    metadata = get_diffusion_model_metadata("TaoMateR1Pipeline")
    assert metadata.supports_multimodal_inputs and metadata.max_multimodal_image_inputs == 9
    assert metadata.final_output_type == "video"
