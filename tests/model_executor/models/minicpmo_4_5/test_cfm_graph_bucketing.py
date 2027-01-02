# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the CFM mel-frame bucketing decision.

Steady-state chunk lengths vary per request; without bucketing every length
becomes its own CUDA-graph capture shape (428 captures / 13 flushes in the
#6628 regression). ``_cfm_pad_frames`` aligns the frame axis onto a grid so
steady-state calls share one capture shape; ``_decode_cfm`` trims the output
back. These tests pin the decision math on CPU, no CUDA required.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
    CFMGraphWrapper,
    SharedPromptAttCache,
    WholeEulerCFMGraphWrapper,
    _att_keep_ranges,
    _build_capture_mask,
    _capture_query_width,
    _copy_att_cache_range,
    _copy_attention_cache,
    _format_memory_delta,
    _matches_frame_segments,
    _memory_snapshot,
    _split_segments_before_tail,
    _whole_euler_att_segments,
    _zero_padded_cnn_cache,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    _cfm_pad_frames,
    _zero_padded_frames,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_shared_prompt_attention_cache_is_bit_exact_and_range_copyable():
    prefix = torch.arange(2 * 2 * 2 * 2 * 1 * 3 * 4, dtype=torch.float32).reshape(2, 2, 2, 2, 1, 3, 4) + 1000
    prompt = torch.arange(2 * 2 * 2 * 2 * 1 * 5 * 4, dtype=torch.float32).reshape(2, 2, 2, 2, 1, 5, 4)
    shared = SharedPromptAttCache(prefix, prompt)
    assert shared.ndim == 7
    assert shared.shape == (2, 2, 2, 2, 1, 8, 4)
    torch.testing.assert_close(shared.materialize(), torch.cat((prefix, prompt), dim=5), rtol=0, atol=0)
    copied = torch.empty_like(shared.materialize())
    shared.copy_range_to(copied[..., :4, :], 0, 4)
    shared.copy_range_to(copied[..., 4:, :], 4, 4)
    torch.testing.assert_close(copied, shared.materialize(), rtol=0, atol=0)

    with pytest.raises(ValueError, match="7-D"):
        SharedPromptAttCache(torch.zeros(2, 2, 2, 1, 3, 4), torch.zeros(2, 2, 2, 1, 5, 4))


def test_secondary_cfm_attention_copy_splits_strided_history_by_solver_step():
    source = torch.arange(5 * 2 * 8 * 4, dtype=torch.float32).reshape(5, 2, 8, 4)[:, :, ::2, :]
    arena = torch.full((5, 2, 7, 4), -1.0)
    target = arena[:, :, 1:5, :]
    step_bytes = source[0].numel() * source.element_size()
    copied_steps = []

    class RecordCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default:
                copied_steps.append(args[1].shape[0])
            return func(*args, **(kwargs or {}))

    with RecordCopies():
        _copy_attention_cache(target, source, max_copy_bytes=2 * step_bytes)

    assert copied_steps == [2, 2, 1]
    assert torch.equal(target, source)
    assert torch.all(arena[:, :, :1] == -1) and torch.all(arena[:, :, 5:] == -1)


@pytest.mark.parametrize(
    ("mel_frames", "offset", "capacity", "bucket", "disabled", "padding"),
    [
        pytest.param(50, 0, 1000, 16, False, 14, id="partial"),
        pytest.param(64, 0, 1000, 16, False, 0, id="aligned"),
        pytest.param(50, 0, 1000, 16, True, 0, id="ragged"),
        pytest.param(50, 0, 1000, 0, False, 0, id="disabled-grid"),
        pytest.param(50, 0, 1000, 1, False, 0, id="unit-grid"),
        pytest.param(50, 50, 110, 16, False, 0, id="padding-exceeds-noise"),
        pytest.param(50, 50, 114, 16, False, 14, id="padding-fits-noise-exactly"),
        pytest.param(50, 50, 120, 16, False, 14, id="padding-fits-noise"),
    ],
)
def test_cfm_padding_respects_grid_and_noise_capacity(mel_frames, offset, capacity, bucket, disabled, padding):
    assert (
        _cfm_pad_frames(
            mel_frames=mel_frames, offset=offset, noise_capacity=capacity, bucket_frames=bucket, disabled=disabled
        )
        == padding
    )


def test_varied_chunk_lengths_collapse_onto_few_widths():
    """Bucketing exists for the varied-length calls, not the steady 50-frame one.

    The first/last chunk and the ``plan_token2wav_encode_slices`` splits land on
    arbitrary lengths; those are the calls that would each become their own
    capture shape. Pin that a realistic mix collapses onto a few padded widths.
    """
    varied = (7, 12, 17, 25, 33, 50, 51, 64)
    padded = {
        mel
        + _cfm_pad_frames(
            mel_frames=mel,
            offset=300,
            noise_capacity=30000,
            bucket_frames=16,
            disabled=False,
        )
        for mel in varied
    }
    assert len(padded) == 4, sorted(padded)  # 16 / 32 / 48 / 64
    assert len(padded) < len(varied)


def test_capture_query_width_collapses_decode_grid_onto_one_bucket():
    """Whole-Euler capture bucket is the #7416 pad helper with a 64-wide decode grid."""
    assert _capture_query_width(16, 0) == 16
    assert _capture_query_width(16, 1) == 16
    assert {_capture_query_width(w, 64) for w in (16, 32, 48, 50, 64)} == {64}
    assert _capture_query_width(304, 64) == 320
    assert _capture_query_width(320, 64) == 320


def test_att_keep_ranges_match_the_streaming_trim():
    """Past ``prompt_len + 100`` frames the cache keeps its first ``prompt_len`` and last 100."""
    assert _att_keep_ranges(368, (300, 100)) == [(0, 368)]
    assert _att_keep_ranges(400, (300, 100)) == [(0, 400)]
    assert _att_keep_ranges(464, (300, 100)) == [(0, 300), (364, 100)]
    assert _att_keep_ranges(464, None) == [(0, 464)]


def test_whole_euler_att_segments_skip_capture_padding():
    # Steady chunk: capture width == chunk width, so only the trim applies.
    assert _whole_euler_att_segments(mel_width=64, query_cap=64, offset=400, keep=(300, 100)) == [
        (0, 300),
        (364, 100),
    ]
    # A 32-wide chunk on the 64 capture: the graph wrote [current 64 | cache 400];
    # frames 32:64 are capture padding and the cache starts at 64.
    assert _whole_euler_att_segments(mel_width=32, query_cap=64, offset=400, keep=None) == [(0, 32), (64, 400)]
    assert _whole_euler_att_segments(mel_width=32, query_cap=64, offset=400, keep=(300, 100)) == [
        (0, 32),
        (64, 268),
        (364, 100),
    ]
    # First chunk: no cache, only the tail of the capture width is dropped.
    assert _whole_euler_att_segments(mel_width=304, query_cap=320, offset=0, keep=None) == [(0, 304)]


def test_capture_mask_moves_the_cache_block_past_capture_padding():
    width, cap, offset, valid = 32, 64, 8, 30
    caller = torch.ones(2, width, width + offset, dtype=torch.bool)
    caller[:, :, valid:width] = False
    mask = _build_capture_mask(
        attn_mask=caller,
        batch_size=1,
        query_cap=cap,
        offset=offset,
        mel_width=width,
        mel_frames=valid,
        device=torch.device("cpu"),
    )
    assert mask.shape == (2, cap, cap + offset)
    assert mask[:, :, :valid].all()
    assert not mask[:, :, valid:cap].any()
    assert mask[:, :, cap:].all()
    # Capture-padding query rows are never empty, so SDPA cannot produce NaN there.
    assert mask.any(dim=-1).all()

    implicit = _build_capture_mask(
        attn_mask=None,
        batch_size=1,
        query_cap=cap,
        offset=offset,
        mel_width=width,
        mel_frames=width,
        device=torch.device("cpu"),
    )
    assert implicit[:, :, :width].all()
    assert not implicit[:, :, width:cap].any()
    assert implicit[:, :, cap:].all()


def test_zero_padded_frames_survives_an_integration_step():
    """The padded region must stay zero after ``x = x + dt * velocity``.

    Zeroing once before the CFM loop is not enough: the update touches every
    column, so the padded region becomes non-zero again (0 -> 0.010 -> 0.020
    over the first steps). Pin the helper that re-zeroes it each step.
    """
    mel, pad = 50, 14
    x = torch.zeros(2, 4, mel + pad)
    x[..., :mel] = 0.05
    _zero_padded_frames(x, mel)
    assert torch.all(x[..., mel:] == 0.0)
    for _ in range(3):
        x = x + 0.02 * torch.ones_like(x)  # the integration step
        _zero_padded_frames(x, mel)
        assert torch.all(x[..., mel:] == 0.0)
        assert torch.all(x[..., :mel] > 0.0)


def test_zero_padded_frames_is_a_noop_without_padding():
    x = torch.ones(1, 2, 32)
    _zero_padded_frames(x, None)
    _zero_padded_frames(x, 32)
    assert torch.all(x == 1.0)


def _cnn_cache_estimator(widths):
    return SimpleNamespace(
        blocks=[
            SimpleNamespace(conv=SimpleNamespace(block=[None, SimpleNamespace(causal_padding=(width, 0))]))
            for width in widths
        ]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("noncontiguous", [False, True])
@pytest.mark.parametrize(
    "widths,cache_width,pad_frames,cache_depth",
    [
        ((4, 4), 4, 1, 2),
        ((4, 4), 4, 0, 2),
        ((4, 4), 4, 7, 2),
        ((4, 2), 4, 1, 2),
        ((2, 2), 4, 1, 2),
        ((6, 6), 4, 1, 2),
        ((0, 4, -1), 4, 1, 3),
        ((0, -1), 4, 7, 2),
        ((4, 4), 4, -1, 2),
        ((4, 4), 4, 1, 3),
        ((), 4, 1, 1),
    ],
)
def test_zero_padded_cnn_cache_matches_per_block_writes(
    dtype, noncontiguous, widths, cache_width, pad_frames, cache_depth
):
    # Compare all storage, including the untouched columns of a strided view.
    storage_width = cache_width * (2 if noncontiguous else 1)
    original = torch.arange(cache_depth * 2 * 3 * storage_width, dtype=torch.float32)
    original = (original.reshape(cache_depth, 2, 3, storage_width) + 1).to(dtype)
    expected_storage = original.clone()
    actual_storage = original.clone()
    expected = expected_storage[..., ::2] if noncontiguous else expected_storage
    actual = actual_storage[..., ::2] if noncontiguous else actual_storage
    for index, width in enumerate(widths):
        if width > 0:
            zero_from = max(0, width - pad_frames)
            if zero_from < width:
                expected[index][..., zero_from:] = 0.0

    result = _zero_padded_cnn_cache(actual, _cnn_cache_estimator(widths), pad_frames)

    assert result is None
    assert torch.equal(actual_storage, expected_storage)
    assert actual.dtype == dtype
    assert actual.stride() == expected.stride()


def test_zero_padded_cnn_cache_uniform_blocks_use_one_write():
    cache = torch.ones(16, 2, 3, 4)
    version = cache._version

    _zero_padded_cnn_cache(cache, _cnn_cache_estimator([4] * 16), 1)

    # CPU mutation count pins the mechanism without making a CUDA timing claim.
    assert cache._version - version == 1
    assert torch.equal(cache[..., :3], torch.ones(16, 2, 3, 3))
    assert torch.count_nonzero(cache[..., 3:]) == 0


@pytest.mark.parametrize("prompt_frames", [52, 300])
@pytest.mark.parametrize(("device_type", "expected_tail"), [("cuda", 56), ("cpu", 100)])
@pytest.mark.parametrize("max_graphs", [15, 32])
def test_precapture_covers_final_chunk_without_displacing_steady_graphs(
    monkeypatch, max_graphs, device_type, expected_tail, prompt_frames
):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs as graph_module

    captured = []
    stats = {"captures": 0}

    def entry(*, graph_batch, query_cap, offset, **kwargs):
        captured.append((graph_batch, query_cap, offset))
        stats["captures"] += 1
        return ()

    wrapper = SimpleNamespace(
        enabled=True,
        att_slots=0,
        _att_capacity=0,
        offset_bucket_frames=50,
        query_widths=(50,),
        _tail_query_width=0,
        _graph_batches=lambda: [1, 2, 4, 8, 16],
        max_graphs=max_graphs,
        _cache={},
        _slot_graphs={},
        device=torch.device(device_type),
        dtype=torch.float32,
        _euler_dtype=torch.float32,
        _ensure_graph=entry,
        _precapture_fill=lambda statics: None,
        _stats=stats,
        arena=SimpleNamespace(att_bytes=lambda: 0),
    )
    monkeypatch.setattr(torch.version, "hip", None)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: empty(*args, **{**kwargs, "device": "cpu"}))
    monkeypatch.setattr(graph_module, "_memory_snapshot", lambda device: None)
    count = WholeEulerCFMGraphWrapper.precapture(
        wrapper,
        offsets=range(300, 401),
        steady=400,
        channels=4,
        spk_dim=4,
        keep=(prompt_frames, 100),
        setup_batch_limit=4,
        tail_frames=6,
    )
    assert captured[:15] == [(b, 50, o) for b in [16, 8, 4, 2, 1] for o in [400, 350, 300]]
    assert count == min(max_graphs, 32)
    assert wrapper.query_widths == (50,)
    for width, expected in [(50, 50), (51, expected_tail), (56, expected_tail), (57, 100), (150, 150)]:
        assert _capture_query_width(width, wrapper.query_widths, wrapper._tail_query_width) == expected
    if max_graphs == 32:
        assert (1, expected_tail, 350) in captured
        assert captured[15:30] == [(b, expected_tail, o) for b in [16, 8, 4, 2, 1] for o in [400, 350, 300]]
        setup_width = expected_tail if prompt_frames == 52 else prompt_frames
        assert captured[30:] == [(2, setup_width, 0), (4, setup_width, 0)]


@pytest.mark.parametrize("width,valid", [(0, 0), (3, 2), (8, 8)])
def test_uniform_capture_mask_cache_reuses_only_key_storage(width, valid):
    cache: dict[tuple[int, int, int, int, int, torch.device], torch.Tensor] = {}
    args = dict(
        attn_mask=None,
        query_cap=8,
        offset=2,
        mel_width=width,
        mel_frames=valid,
        device=torch.device("cpu"),
        offset_cap=4,
        key_masks=cache,
    )
    first = _build_capture_mask(batch_size=1, **args)
    larger = _build_capture_mask(batch_size=4, **args)
    expected = torch.zeros(8, 8, 12, dtype=torch.bool)
    expected[:, :width, :valid] = True
    expected[:, :width, 8:10] = True
    if width < 8:
        expected[:, width:] = expected[:, :1]
    torch.testing.assert_close(larger, expected)
    assert first.data_ptr() == larger.data_ptr()
    assert larger.untyped_storage().nbytes() == 12
    # The CFG split used when filling graph inputs must preserve broadcasting.
    target = torch.empty_like(larger)
    target.unflatten(0, (2, 4)).copy_(larger.unflatten(0, (2, 4)))
    torch.testing.assert_close(target, expected)


def test_capture_key_mask_cache_is_bounded_and_excludes_dynamic_masks():
    cache: dict[tuple[int, int, int, int, int, torch.device], torch.Tensor] = {}
    args = dict(batch_size=1, query_cap=4, mel_width=3, mel_frames=2, device=torch.device("cpu"), key_masks=cache)
    first = _build_capture_mask(attn_mask=None, offset=0, **args)
    retained = first.clone()
    for offset in range(70):
        _build_capture_mask(attn_mask=None, offset=offset, **args)
    assert len(cache) == 64
    torch.testing.assert_close(first, retained)
    caller = torch.ones(2, 3, 3, dtype=torch.bool)
    a = _build_capture_mask(attn_mask=caller, offset=0, **args)
    caller[0, :, 1] = False
    b = _build_capture_mask(attn_mask=caller, offset=0, **args)
    assert a[0, :, 1].all() and not b[0, :, 1].any()
    assert len(cache) == 64


@pytest.mark.parametrize("device_type", ["cuda", "npu", "cpu"])
def test_graph_memory_telemetry_uses_device_allocator(monkeypatch, device_type):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs as graph_module

    device = SimpleNamespace(type=device_type)
    api = Mock()
    api.memory_allocated.return_value = 10
    api.memory_reserved.return_value = 20
    api.max_memory_allocated.return_value = 30
    api.max_memory_reserved.return_value = 40
    monkeypatch.setattr(torch, "npu", api if device_type == "npu" else Mock(), raising=False)
    monkeypatch.setattr(torch, "accelerator", api if device_type == "cuda" else Mock())
    if device_type == "cpu":
        assert graph_module._memory_snapshot(device) is None
        assert graph_module._memory_peak(device) is None
        assert not api.mock_calls
    else:
        assert graph_module._memory_snapshot(device) == (10, 20)
        assert graph_module._memory_peak(device) == (30, 40)
        for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
            getattr(api, name).assert_called_once_with(device)


def test_aligned_reserve_does_not_retry_same_allocation(mocker):
    arena = mocker.Mock()
    arena.att_cache_fits.return_value = False
    arena.att_cache_view.side_effect = torch.OutOfMemoryError("arena")
    wrapper = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        arena=arena,
        _cache={("old",): object()},
        _unsupported=set(),
        _att_capacity=0,
        _reserved_frames=0,
        query_bucket_frames=0,
        micro_batch_size=1,
        att_slots=0,
        _flush=mocker.Mock(),
        _statics=mocker.Mock(),
    )
    key = ("new",)
    assert (
        WholeEulerCFMGraphWrapper._capture(
            wrapper, key, graph_batch=1, channels=4, query_cap=6, spk_dim=4, offset=16, fill=None
        )
        is None
    )
    arena.att_cache_view.assert_called_once()
    assert wrapper._unsupported == {key}


@pytest.mark.parametrize(
    ("limit", "room", "cost", "retained"),
    [
        (15, 3, 0, 0),
        (16, 0, 0, 0),
        (16, 1, 0, 1),
        (16, 3, 1024, 3),
        (16, 3, 1025, 0),
        (16, 3, None, 0),
    ],
)
def test_companion_precapture_respects_capacity_and_memory(monkeypatch, limit, room, cost, retained):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs

    monkeypatch.setattr(graphs, "WholeEulerExecutionArena", lambda **kw: SimpleNamespace(att_bytes=lambda: 0))
    wrapper = WholeEulerCFMGraphWrapper(
        torch.nn.Linear(1, 1, dtype=torch.float16),
        micro_batch_size=8,
        max_graphs=16 + room,
        query_bucket_frames=50,
        ragged_body=Mock(),
    )
    wrapper.enabled = True
    wrapper.device = torch.device("cuda")
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, *, dtype, **kw: empty(shape, dtype=dtype, device="cpu"))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    flush = Mock()

    def capture(self, *, graph_batch, query_cap, offset, x, **kw):
        key = wrapper._graph_key(graph_batch, query_cap, offset, x)
        if self is wrapper:
            self._stats["captures"] += 1
        self._cache[key] = ()
        return key

    def new_peer():
        worker = SimpleNamespace(_cache={}, _capture_stream=Mock(), _flush=flush)
        worker._ensure_graph = lambda **kwargs: capture(worker, **kwargs)
        return worker

    create = Mock(side_effect=new_peer)
    monkeypatch.setattr(wrapper, "_new_companion", create)
    monkeypatch.setattr(WholeEulerCFMGraphWrapper, "_ensure_graph", capture)

    def snapshot(device):
        if cost is None and create.called:
            return None
        return (create.call_count * (cost or 0), 0)

    monkeypatch.setattr(graphs, "_memory_snapshot", snapshot)
    captured = wrapper.precapture(
        offsets=[100, 150],
        steady=150,
        channels=4,
        spk_dim=4,
        tail_frames=6,
        startup_batch_limit=limit,
        max_graph_bytes=1024,
    )
    assert captured == 16 + retained
    assert len(wrapper._cache) == 16
    assert wrapper.stats_snapshot()["cache_size"] == 16 + retained
    discarded = int(cost is None or cost > 1024)
    assert create.call_count == retained + discarded
    assert flush.call_count == discarded


@pytest.mark.parametrize("estimator_dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_npu_precapture_stops_after_graph_exceeds_memory_budget(monkeypatch, estimator_dtype):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs as graph_module

    api = Mock()
    api.memory_allocated.return_value = 0
    api.memory_reserved.side_effect = [0, 2048]
    monkeypatch.setattr(torch, "npu", api, raising=False)
    # Keep tensor allocation on CPU; exercise the real NPU telemetry and
    # precapture stop policy without requiring a device or graph capture.
    empty = torch.empty
    monkeypatch.setattr(
        graph_module.torch, "empty", lambda shape, *, dtype, **kwargs: empty(shape, device="cpu", dtype=dtype)
    )
    wrapper = WholeEulerCFMGraphWrapper.__new__(WholeEulerCFMGraphWrapper)
    wrapper.enabled = True
    wrapper.att_slots = 0
    wrapper._att_capacity = 0
    wrapper.offset_bucket_frames = 50
    wrapper.query_widths = (50,)
    wrapper._graph_batches = lambda: [1]
    wrapper.max_graphs = 10
    wrapper._cache = {}
    wrapper._slot_graphs = {}
    wrapper.device = SimpleNamespace(type="npu")
    wrapper.dtype = estimator_dtype
    wrapper._stats = {"captures": 0}
    wrapper.arena = Mock()
    wrapper.arena.att_bytes.return_value = 0

    def entry(*, x, **kwargs):
        assert x.dtype == torch.float32
        wrapper._stats["captures"] += 1
        return ()

    wrapper._ensure_graph = entry
    assert wrapper.precapture(offsets=[50, 100, 150], steady=150, channels=4, spk_dim=4, max_graph_bytes=1024) == 1
    assert api.memory_reserved.call_count == 2


def _make_history_preserving_token2wav(prompt_len: int = 10):
    import torch.nn as nn

    class _HistoryEncoder(nn.Module):
        encoders = ()

        def forward_chunk(self, xs, last_chunk=False, cnn_cache=None, att_cache=None):
            del last_chunk, cnn_cache
            batch, length, _ = xs.shape
            old_length = 0 if att_cache is None else att_cache.shape[3]
            output = xs[:, : max(1, length - 1)]
            cnn = xs[:, :1, :].transpose(1, 2).contiguous()
            cur = output.unsqueeze(0).unsqueeze(2).expand(1, batch, 1, output.shape[1], 1)
            att = cur if att_cache is None else torch.cat((cur, att_cache), dim=3)
            assert att.shape[3] == old_length + output.shape[1]
            return output, cnn, att

    class _HistoryEstimator(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = True
            conv1 = SimpleNamespace(causal_padding=(1, 0))
            self.blocks = [
                SimpleNamespace(
                    conv=SimpleNamespace(in_channels=1, out_channels=1, block=[None, conv1]),
                    attn=SimpleNamespace(num_heads=1, head_dim=1),
                )
            ]
            self.register_buffer("att_cache_buffer", torch.ones(1), persistent=False)
            self.register_buffer("cnn_cache_buffer", torch.ones(1), persistent=False)

        def t_embedder(self, time):
            return time[:, None]

        def blocks_forward_chunk(self, inputs, time, mask, cnn_cache, att_cache, cnn_out, att_out):
            del time, cnn_cache
            batch_2x, _, frames = inputs.shape
            x_feat = inputs[:, :1, :].reshape(1, batch_2x, 1, frames, 1)
            new_kv = torch.cat((x_feat, x_feat + 0.5), dim=-1)
            if isinstance(att_cache, torch.Tensor):
                att_out[:, :, :, :frames].copy_(new_kv)
                att_out[:, :, :, frames:].copy_(att_cache)
            else:
                att_out.copy_(new_kv)
            kv_sum = (att_out * 0.05).mean(dim=(0, 2, 3, 4)).reshape(batch_2x, 1, 1)
            if mask is not None:
                kv_sum = kv_sum * mask.to(inputs.dtype).mean(dim=(1, 2)).reshape(batch_2x, 1, 1)
            cnn_out.copy_(inputs[:, :1, :1].reshape(1, batch_2x, 1, 1).expand_as(cnn_out))
            return inputs[:, 1:2] + kv_sum

    class _HistoryDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.estimator = _HistoryEstimator()
            self.inference_cfg_rate = 0.7
            self.register_buffer("rand_noise", torch.zeros(1, 1, 512), persistent=False)

    class _HistoryFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _HistoryEncoder()
            self.encoder_proj = nn.Identity()
            self.decoder = _HistoryDecoder()
            self.spk_embed_affine_layer = nn.Identity()

        def input_embedding(self, tokens):
            return tokens.to(torch.float32).unsqueeze(-1)

    class _HistoryHiFT(nn.Module):
        def inference(self, mel, source):
            del source
            speech = mel[:, 0].repeat_interleave(2, dim=1)
            return speech, speech[:, None]

    class _HistoryToken2Wav:
        def __init__(self):
            self.flow = _HistoryFlow()
            self.hift = _HistoryHiFT()
            self.float16 = False
            self.n_timesteps = 2
            self.mel_cache_len = 1
            self.source_cache_len = 2
            self.speech_window = torch.hamming_window(4, periodic=False)
            self._prompt_len = prompt_len

        def _prepare_prompt(self, prompt_wav):
            seed = float(sum(ord(ch) for ch in str(prompt_wav)) % 7 + 1)
            # _create_initial_states appends 3 lookahead tokens and _HistoryEncoder trims 1 frame.
            tok_len = max(1, self._prompt_len - 2)
            tokens = torch.arange(tok_len, dtype=torch.long).unsqueeze(0) + int(seed)
            mels = torch.arange(self._prompt_len, dtype=torch.float32).reshape(1, self._prompt_len, 1) * 0.1 + seed
            return (
                tokens,
                torch.tensor([tok_len], dtype=torch.int32),
                torch.full((1, 1), seed),
                mels,
                torch.tensor([self._prompt_len], dtype=torch.int32),
            )

    return _HistoryToken2Wav()


def test_batched_token2wav_prompt_att_sharing_matches_unshared_across_trims(monkeypatch, caplog):
    import logging

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
        BatchedToken2Wav,
        _trim_streaming_cache,
    )

    # Set trim suffix < prompt_len (6 < 10) so multi-chunk decoding crosses
    # prompt_len + _CACHE_TRIM_SUFFIX and exercises _att_keep_ranges eviction.
    monkeypatch.setattr(btw_mod, "_CACHE_TRIM_SUFFIX", 6)

    unshared = BatchedToken2Wav(_make_history_preserving_token2wav(prompt_len=10))
    shared = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=10),
        cfm_graph_config={"prompt_att_sharing": True},
    )

    feat_u = unshared.prepare_prompt("voice-a", "/fake/a.wav")
    feat_s = shared.prepare_prompt("voice-a", "/fake/a.wav")

    states_u = unshared.setup_batch(feat_u, 2)
    states_s = shared.setup_batch(feat_s, 2)
    # Initial states share the raw setup cache before any chunk runs.
    prompt_suffix = shared._prompt_att_caches[feat_s.cache_key]
    assert prompt_suffix.shape[5] == 6
    assert torch.equal(prompt_suffix, states_s[0].flow_cache["estimator_att_cache"][..., -6:, :])

    orig_equal = torch.equal
    eq_calls_per_step: list[int] = []
    with caplog.at_level(logging.INFO, logger=btw_mod.logger.name):
        for step in range(4):
            toks = torch.full((2, 5), 10 + step * 3, dtype=torch.long)
            toks[1] += 1
            aud_u, states_u = unshared.decode_batch(toks, feat_u, states_u, last_chunk=(step == 3))
            step_eq_calls = 0

            def _counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
                nonlocal step_eq_calls
                step_eq_calls += 1
                return orig_equal(a, b)

            monkeypatch.setattr(btw_mod.torch, "equal", _counting_equal)
            try:
                aud_s, states_s = shared.decode_batch(toks, feat_s, states_s, last_chunk=(step == 3))
            finally:
                monkeypatch.setattr(btw_mod.torch, "equal", orig_equal)
            eq_calls_per_step.append(step_eq_calls)
            for row in range(2):
                torch.testing.assert_close(aud_s[row], aud_u[row], rtol=0, atol=0)
                att_s = states_s[row].flow_cache["estimator_att_cache"]
                assert isinstance(att_s, SharedPromptAttCache)
                assert att_s.prompt.data_ptr() == prompt_suffix.data_ptr()
                torch.testing.assert_close(
                    att_s.materialize(),
                    states_u[row].flow_cache["estimator_att_cache"],
                    rtol=0,
                    atol=0,
                )

    assert eq_calls_per_step[0] > 0
    assert eq_calls_per_step[1:] == [0, 0, 0]
    assert feat_s.cache_key in shared._prompt_att_verified
    assert any("CFM prompt attention suffix verified bit-exact" in rec.message for rec in caplog.records)
    assert any(rec.levelname == "INFO" and "prompt=voice-a" in rec.message for rec in caplog.records)
    assert states_s[0].flow_cache["estimator_att_cache"].prefix.data_ptr() != (
        states_s[1].flow_cache["estimator_att_cache"].prefix.data_ptr()
    )
    # _trim_streaming_cache keeps SharedPromptAttCache valid when trimming further.
    extra_trimmed = _trim_streaming_cache(states_s[0].flow_cache["estimator_att_cache"], 4)
    assert isinstance(extra_trimmed, SharedPromptAttCache)
    assert extra_trimmed.shape[5] == 10

    # Inject a corrupted prompt suffix for an unverified voice key to confirm
    # first-time validation catches mismatches and disables sharing cleanly.
    bad_key = ("voice-corrupt", "/fake/corrupt.wav")
    shared._record_prompt_att_cache(bad_key, prompt_suffix)
    corrupted = states_s[0].flow_cache["estimator_att_cache"].materialize()
    corrupted[..., -1:, :] += 9.0
    rejected_rows = shared._share_prompt_att_rows(bad_key, prompt_suffix, [corrupted])
    assert isinstance(rejected_rows[0], torch.Tensor)
    assert bad_key in shared._prompt_att_rejected
    assert any("CFM prompt attention suffix differs" in rec.message for rec in caplog.records)


def test_decode_ragged_batch_shares_prompt_suffix_single_and_mixed_voices(monkeypatch, mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
        _pack_att_cache,
        _packed_att_buffer,
        _unpack_att_cache,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    monkeypatch.setattr(btw_mod, "_CACHE_TRIM_SUFFIX", 6)

    def _mock_ragged_body(estimator, x, time_emb, mask, old_cnn, old_att, cnn_out, att_out, valid_lengths):
        del valid_lengths
        packed_out = _packed_att_buffer(att_out)
        out = estimator.blocks_forward_chunk(x, time_emb, mask, old_cnn, _pack_att_cache(old_att), cnn_out, packed_out)
        _unpack_att_cache(packed_out, att_out)
        return out

    # Single-voice ragged batch
    unshared = BatchedToken2Wav(_make_history_preserving_token2wav(prompt_len=8))
    shared = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=8),
        setup_cache_size=2,
        cfm_graph_config={"prompt_att_sharing": True},
    )
    monkeypatch.setattr(unshared, "_ragged_body", _mock_ragged_body)
    monkeypatch.setattr(shared, "_ragged_body", _mock_ragged_body)
    feat_u = unshared.prepare_prompt("voice-r", "/fake/r.wav")
    feat_s = shared.prepare_prompt("voice-r", "/fake/r.wav")
    states_u = unshared.setup_batch(feat_u, 2)
    states_s = shared.setup_batch(feat_s, 2)
    ragged_toks = [torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23, 24])]
    aud_u, next_u = unshared.decode_ragged_batch(ragged_toks, feat_u, states_u, last_chunks=[False, True])
    aud_s, next_s = shared.decode_ragged_batch(ragged_toks, feat_s, states_s, last_chunks=[False, True])
    for row in range(2):
        torch.testing.assert_close(aud_s[row], aud_u[row], rtol=0, atol=0)
        att_s = next_s[row].flow_cache["estimator_att_cache"]
        assert isinstance(att_s, SharedPromptAttCache)
        assert att_s.prompt.data_ptr() == shared._prompt_att_caches[feat_s.cache_key].data_ptr()
        torch.testing.assert_close(att_s.materialize(), next_u[row].flow_cache["estimator_att_cache"], rtol=0, atol=0)

    # Mixed-voice ragged batch via setup_prompts + list[PromptFeatures]
    feat_u_pair = [
        unshared.prepare_prompt("voice-m1", "/fake/m1.wav"),
        unshared.prepare_prompt("voice-m2", "/fake/m2.wav"),
    ]
    feat_s_pair = [
        shared.prepare_prompt("voice-m1", "/fake/m1.wav"),
        shared.prepare_prompt("voice-m2", "/fake/m2.wav"),
    ]
    mixed_u = unshared.setup_prompts(feat_u_pair, max_batch=2)
    mixed_s = shared.setup_prompts(feat_s_pair, max_batch=2)
    m_aud_u, m_next_u = unshared.decode_ragged_batch(ragged_toks, feat_u_pair, mixed_u, last_chunks=[False, False])
    m_aud_s, m_next_s = shared.decode_ragged_batch(ragged_toks, feat_s_pair, mixed_s, last_chunks=[False, False])
    for row, feat in enumerate(feat_s_pair):
        torch.testing.assert_close(m_aud_s[row], m_aud_u[row], rtol=0, atol=0)
        att_s = m_next_s[row].flow_cache["estimator_att_cache"]
        assert isinstance(att_s, SharedPromptAttCache)
        assert att_s.prompt.data_ptr() == shared._prompt_att_caches[feat.cache_key].data_ptr()
        assert m_next_s[row].prompt_att_generation == shared._prompt_att_generations[feat.cache_key]
        torch.testing.assert_close(att_s.materialize(), m_next_u[row].flow_cache["estimator_att_cache"], rtol=0, atol=0)

    hift = mocker.Mock(width_pad_bucket=8, _exact_keys=None, _legit_shapes=set())
    hift._width_pad_target.return_value = 8
    hift.replay_from_parts.return_value = None
    hift.replay.side_effect = shared.hift.inference
    monkeypatch.setattr(shared, "hift_graph_wrapper", hift)
    for flags in ([False, False], [False, True]):
        expected, _ = unshared.decode_ragged_batch(ragged_toks, feat_u_pair, mixed_u, last_chunks=flags)
        audio, updated = shared.decode_ragged_batch(
            ragged_toks, feat_s_pair, mixed_s, last_chunks=flags, discard_final=True
        )
        hift.replay.assert_called_once()
        assert hift.replay.call_args.args[0].shape == (2, 1, 8)
        hift.replay.reset_mock()
        for row, feat in enumerate(feat_s_pair):
            torch.testing.assert_close(audio[row], expected[row], rtol=0, atol=0)
            if flags[row]:
                assert updated[row] is mixed_s[row]
            else:
                assert updated[row] is not mixed_s[row]
                assert updated[row].prompt_att_generation == shared._prompt_att_generations[feat.cache_key]

    # can_merge_state_shapes accepts mixed SharedPromptAttCache and Tensor rows
    monkeypatch.setattr(shared, "_whole_euler_ragged_active", lambda: True)
    mixed_states = [m_next_s[0], mixed_s[1]]
    assert shared.can_merge_state_shapes(mixed_states, [3, 4]) is True


def test_split_segments_before_tail_and_matches():
    assert _split_segments_before_tail([(0, 300), (350, 100)], 100) == ([(0, 300)], [(350, 100)])
    assert _split_segments_before_tail([(0, 350)], 100) == ([(0, 250)], [(250, 100)])
    assert _split_segments_before_tail([(0, 200), (250, 150)], 100) == ([(0, 200), (250, 50)], [(300, 100)])

    src = torch.arange(20, dtype=torch.float32).reshape(1, 1, 1, 1, 1, 10, 2)
    tail = torch.cat((src[..., 2:4, :], src[..., 7:10, :]), dim=5)
    assert _matches_frame_segments(src, [(2, 2), (7, 3)], tail) is True
    assert _matches_frame_segments(src, [(2, 2), (7, 3)], tail + 1.0) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for WholeEulerCFMGraphWrapper replay")
def test_whole_euler_replay_reuses_shared_prompt_att_cache_in_place(monkeypatch):
    import torch.nn as nn

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs as cgw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    class _FakePad(nn.Module):
        def __init__(self, causal_padding=(2, 0)):
            super().__init__()
            self.causal_padding = causal_padding

    class _FakeConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_channels = 1
            self.out_channels = 1
            self.block = nn.ModuleList([nn.Identity(), _FakePad()])

    class _FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 1
            self.head_dim = 2

    class _FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = _FakeConv()
            self.attn = _FakeAttn()

    class _FakeTEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, 4)

        def forward(self, t):
            return self.proj(t.unsqueeze(-1))

    class _CudaEstimator(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_FakeBlock()])
            self.t_embedder = _FakeTEmbedder()
            self.bias = nn.Parameter(torch.zeros(1))

        def blocks_forward_chunk(self, inputs, time, mask, cnn_cache, att_cache, cnn_out, att_out):
            del time, mask, cnn_cache
            batch_2x, _, frames = inputs.shape
            x_feat = inputs[:, :1, :].reshape(1, batch_2x, 1, frames, 1)
            new_kv = torch.cat((x_feat, x_feat + 0.5, x_feat + 1.0, x_feat + 1.5), dim=-1)
            att_out[:, :, :, :frames].copy_(new_kv)
            if att_cache is not None and att_cache[0] is not None:
                att_out[0, :, :, frames : frames + att_cache[0].shape[-2]].copy_(att_cache[0])
            cnn_out.copy_(inputs[:, :1, :2].reshape(1, batch_2x, 1, 2).expand_as(cnn_out))
            return inputs[:, :2] + (att_out * 0.01).mean(dim=(0, 2, 3, 4)).reshape(batch_2x, 1, 1)

    estimator = _CudaEstimator().cuda().eval()

    class _FakeDecoder(nn.Module):
        def __init__(self, estimator):
            super().__init__()
            self.estimator = estimator
            self.inference_cfg_rate = 0.7
            self.register_buffer("rand_noise", torch.zeros(1, 2, 64, device="cuda"))

    class _FakeFlow(nn.Module):
        def __init__(self, estimator):
            super().__init__()
            self.decoder = _FakeDecoder(estimator)
            self.encoder = SimpleNamespace(pre_lookahead_layer=SimpleNamespace(pre_lookahead_len=3))
            self.spk_embed_affine_layer = nn.Identity()
            self.token_mel_ratio = 2

    class _FakeHift(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, 1)
            self.conv_pre = SimpleNamespace(in_channels=2)

        def inference(self, mel, source):
            del source
            return (
                torch.zeros((1, 1), device=mel.device, dtype=mel.dtype),
                torch.zeros((1, 1, 0), device=mel.device, dtype=mel.dtype),
            )

    class _CudaToken2Wav:
        def __init__(self):
            self.flow = _FakeFlow(estimator).cuda()
            self.hift = _FakeHift().cuda()
            self.float16 = False
            self.n_timesteps = 1
            self.mel_cache_len = 1
            self.source_cache_len = 2
            self.speech_window = torch.ones(2)

    orig_suffix = btw_mod._CACHE_TRIM_SUFFIX
    btw_mod._CACHE_TRIM_SUFFIX = 4
    try:
        token2wav = _CudaToken2Wav()
        b_shared = BatchedToken2Wav(
            token2wav,
            cfm_graph_config={
                "enabled": True,
                "enable_whole_euler": True,
                "fused_body": False,
                "prompt_att_sharing": True,
                "capture_frames": [4],
                "offset_bucket_frames": 1,
                "micro_batch_size": 2,
                "max_graph_batch": 2,
            },
        )
        b_unshared = BatchedToken2Wav(
            token2wav,
            cfm_graph_config={
                "enabled": True,
                "enable_whole_euler": True,
                "fused_body": False,
                "prompt_att_sharing": False,
                "capture_frames": [4],
                "offset_bucket_frames": 1,
                "micro_batch_size": 2,
                "max_graph_batch": 2,
            },
        )
        assert b_shared._whole_euler_graph_wrapper is not None
        prompt_att = torch.arange(1 * 1 * 2 * 2 * 1 * 6 * 2, device="cuda", dtype=torch.float32).reshape(
            1, 1, 2, 2, 1, 6, 2
        )
        cache_key = ("cuda-voice", "v1")
        b_shared._record_prompt_att_cache(cache_key, prompt_att)
        prompt_seg = b_shared._prompt_att_caches[cache_key]

        att_init_u = [prompt_att.clone(), prompt_att.clone()]
        att_init_s = [prompt_att.clone(), prompt_att.clone()]
        kwargs = dict(
            mu=torch.ones(2, 2, 3, device="cuda"),
            speakers=torch.ones(2, 1, device="cuda"),
            cond=torch.zeros(2, 2, 3, device="cuda"),
            cnn_cache=None,
            att_keep=(6, 4),
        )
        match_calls = 0
        orig_matches = cgw_mod._matches_frame_segments

        def _counting_matches(src, segments, reference):
            nonlocal match_calls
            match_calls += 1
            return orig_matches(src, segments, reference)

        monkeypatch.setattr(cgw_mod, "_matches_frame_segments", _counting_matches)
        mel_u1, cnn_u1, out_u1 = b_unshared._decode_cfm(**kwargs, att_cache=att_init_u)
        mel_s1, cnn_s1, out_s1 = b_shared._decode_cfm(
            **kwargs,
            att_cache=att_init_s,
            prompt_att_cache=prompt_seg,
            prompt_cache_key=cache_key,
            prompt_att_segments=[prompt_seg, prompt_seg],
        )
        assert match_calls == 2
        assert cache_key in b_shared._prompt_att_verified
        torch.testing.assert_close(mel_s1, mel_u1, rtol=0, atol=0)
        for row in range(2):
            assert isinstance(out_s1[row], SharedPromptAttCache)
            assert out_s1[row].prompt.data_ptr() == prompt_seg.data_ptr()
            # Prefix room is sum(keep) - shared_len (= 6 frames), strictly < 10 frames.
            assert out_s1[row].prefix.stride(-3) // 2 == 6
            torch.testing.assert_close(out_s1[row].materialize(), out_u1[row], rtol=0, atol=0)

        prev_ptrs = [row.prefix.data_ptr() for row in out_s1]
        match_calls = 0
        mel_u2, _, out_u2 = b_unshared._decode_cfm(**kwargs, att_cache=out_u1)
        mel_s2, _, out_s2 = b_shared._decode_cfm(
            **kwargs,
            att_cache=out_s1,
            prompt_att_cache=prompt_seg,
            prompt_cache_key=cache_key,
            prompt_att_segments=[prompt_seg, prompt_seg],
        )
        # Verified voice skips frame-segment sync comparison in steady state.
        assert match_calls == 0
        torch.testing.assert_close(mel_s2, mel_u2, rtol=0, atol=0)
        for row in range(2):
            assert isinstance(out_s2[row], SharedPromptAttCache)
            # In-place prefix reuse across chunks: zero fresh cache buffer allocation.
            assert out_s2[row].prefix.data_ptr() == prev_ptrs[row]
            torch.testing.assert_close(out_s2[row].materialize(), out_u2[row], rtol=0, atol=0)

        # For an unverified voice, if one row's prompt suffix mismatches, WholeEuler replay falls back
        # to a full Tensor for that row and _share_prompt_att_rows materializes sibling rows.
        bad_key = ("cuda-voice-bad", "v1")
        b_shared._record_prompt_att_cache(bad_key, prompt_att)
        prompt_seg_bad = b_shared._prompt_att_caches[bad_key]
        corrupted = out_u2[1].clone()
        corrupted[..., -1, :] += 5.0
        row0_shared = SharedPromptAttCache(out_s2[0].prefix.clone(), prompt_seg_bad)
        mel_u3, _, out_u3 = b_unshared._decode_cfm(**kwargs, att_cache=[out_u2[0], corrupted.clone()])
        mel_s3, _, out_s3 = b_shared._decode_cfm(
            **kwargs,
            att_cache=[row0_shared, corrupted],
            prompt_att_cache=prompt_seg_bad,
            prompt_cache_key=bad_key,
            prompt_att_segments=[prompt_seg_bad, prompt_seg_bad],
        )
        torch.testing.assert_close(mel_s3, mel_u3, rtol=0, atol=0)
        assert bad_key in b_shared._prompt_att_rejected
        assert all(isinstance(row, torch.Tensor) for row in out_s3)
        for row in range(2):
            torch.testing.assert_close(out_s3[row], out_u3[row], rtol=0, atol=0)

        # Replacing the cached prompt suffix starts a new generation: even if the new generation is
        # verified, a stale SharedPromptAttCache row from an older generation (and direct replay
        # calls passing prompt_att_verified=[True]) must still re-validate instead of sharing the
        # replacement suffix.
        alt_prompt = prompt_att + 10.0
        gen2 = b_shared._record_prompt_att_cache(cache_key, alt_prompt)
        assert cache_key not in b_shared._prompt_att_verified
        alt_seg = b_shared._prompt_att_caches[cache_key]
        gen2_init = [alt_prompt.clone()]
        match_calls = 0
        mel_gen2_u, _, out_gen2_u = b_unshared._decode_cfm(
            mu=kwargs["mu"][:1],
            speakers=kwargs["speakers"][:1],
            cond=kwargs["cond"][:1],
            cnn_cache=None,
            att_keep=kwargs["att_keep"],
            att_cache=[alt_prompt.clone()],
        )
        mel_gen2_s, _, out_gen2_s = b_shared._decode_cfm(
            mu=kwargs["mu"][:1],
            speakers=kwargs["speakers"][:1],
            cond=kwargs["cond"][:1],
            cnn_cache=None,
            att_keep=kwargs["att_keep"],
            att_cache=gen2_init,
            prompt_att_cache=alt_seg,
            prompt_cache_key=cache_key,
            prompt_att_segments=[alt_seg],
            prompt_att_row_generations=[gen2],
        )
        assert match_calls == 1
        assert b_shared._prompt_att_verified.get(cache_key) == gen2
        assert isinstance(out_gen2_s[0], SharedPromptAttCache)
        assert out_gen2_s[0].prompt is alt_seg
        torch.testing.assert_close(mel_gen2_s, mel_gen2_u, rtol=0, atol=0)

        # Stale gen1 SharedPromptAttCache row (even if prompt_att_verified=[True] is passed directly)
        match_calls = 0
        mel_stale_u, _, out_stale_u = b_unshared._decode_cfm(
            mu=kwargs["mu"][:1],
            speakers=kwargs["speakers"][:1],
            cond=kwargs["cond"][:1],
            cnn_cache=None,
            att_keep=kwargs["att_keep"],
            att_cache=[out_u2[0].clone()],
        )
        mel_stale_s, _, out_stale_s = b_shared._decode_cfm(
            mu=kwargs["mu"][:1],
            speakers=kwargs["speakers"][:1],
            cond=kwargs["cond"][:1],
            cnn_cache=None,
            att_keep=kwargs["att_keep"],
            att_cache=[SharedPromptAttCache(out_s2[0].prefix.clone(), out_s2[0].prompt)],
            prompt_att_cache=alt_seg,
            prompt_cache_key=cache_key,
            prompt_att_segments=[alt_seg],
            prompt_att_verified=[True],
        )
        assert match_calls == 1
        assert isinstance(out_stale_s[0], torch.Tensor)
        torch.testing.assert_close(mel_stale_s, mel_stale_u, rtol=0, atol=0)
        torch.testing.assert_close(out_stale_s[0], out_stale_u[0], rtol=0, atol=0)
        assert cache_key not in b_shared._prompt_att_rejected
    finally:
        btw_mod._CACHE_TRIM_SUFFIX = orig_suffix


def test_prompt_att_verification_is_scoped_by_generation(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    monkeypatch.setattr(btw_mod, "_CACHE_TRIM_SUFFIX", 6)

    unshared = BatchedToken2Wav(_make_history_preserving_token2wav(prompt_len=10), setup_cache_size=2)
    shared = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=10),
        cfm_graph_config={"prompt_att_sharing": True},
        setup_cache_size=2,
    )

    feat_u = unshared.prepare_prompt("voice-gen", "/fake/gen.wav")
    feat_s = shared.prepare_prompt("voice-gen", "/fake/gen.wav")

    # Setup 1 creates initial request states (both fresh Tensor and chunked SharedPromptAttCache).
    r1_u_init = unshared.setup_batch(feat_u, 1)
    r1_s_init = shared.setup_batch(feat_s, 1)
    assert r1_s_init[0].prompt_att_generation == 1
    # Cache hits on setup_batch preserve verification and object identity when active.
    assert shared.setup_batch(feat_s, 1)[0] is r1_s_init[0]

    toks_chunk0 = torch.full((1, 5), 11, dtype=torch.long)
    _, r1_u_chunk = unshared.decode_batch(toks_chunk0, feat_u, r1_u_init, last_chunk=False)
    _, r1_s_chunk = shared.decode_batch(toks_chunk0, feat_s, r1_s_init, last_chunk=False)
    assert shared._prompt_att_verified[feat_s.cache_key] == 1
    assert isinstance(r1_s_chunk[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
    assert r1_s_chunk[0].prompt_att_generation == 1

    # Cache hit after verification does NOT invalidate _prompt_att_verified.
    r1_s_hit = shared.setup_batch(feat_s, 1)
    assert r1_s_hit[0] is r1_s_init[0]
    assert shared._prompt_att_verified[feat_s.cache_key] == 1

    # Setup 2 replaces the voice's cached suffix with a distinct generation (S2 != S1).
    alt_suffix = shared._prompt_att_caches[feat_s.cache_key] + 7.0
    gen2 = shared._record_prompt_att_cache(feat_s.cache_key, alt_suffix)
    assert gen2 == 2
    assert feat_s.cache_key not in shared._prompt_att_verified

    r2_init_state = btw_mod.BatchedToken2WavState(
        flow_cache={
            **r1_s_init[0].flow_cache,
            "estimator_att_cache": r1_s_init[0].flow_cache["estimator_att_cache"] + 7.0,
        },
        hift_cache=r1_s_init[0].hift_cache,
        prompt_att_generation=gen2,
    )
    r2_u_init = btw_mod.BatchedToken2WavState(
        flow_cache={
            **r1_u_init[0].flow_cache,
            "estimator_att_cache": r1_u_init[0].flow_cache["estimator_att_cache"] + 7.0,
        },
        hift_cache=r1_u_init[0].hift_cache,
    )
    _, r2_u = unshared.decode_batch(toks_chunk0, feat_u, [r2_u_init], last_chunk=False)
    _, r2_s = shared.decode_batch(toks_chunk0, feat_s, [r2_init_state], last_chunk=False)
    assert shared._prompt_att_verified[feat_s.cache_key] == gen2
    assert isinstance(r2_s[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
    assert r2_s[0].prompt_att_generation == gen2

    orig_equal = torch.equal
    eq_calls = 0

    def _counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        nonlocal eq_calls
        eq_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(btw_mod.torch, "equal", _counting_equal)
    try:
        # Stale gen1 initial Tensor row and stale gen1 SharedPromptAttCache row must NOT
        # skip verification or be corrupted with gen2's prompt suffix, nor reject gen2.
        toks_next = torch.full((1, 5), 17, dtype=torch.long)
        aud_init_u, next_init_u = unshared.decode_batch(toks_next, feat_u, r1_u_init, last_chunk=False)
        aud_init_s, next_init_s = shared.decode_batch(toks_next, feat_s, r1_s_init, last_chunk=False)
        assert eq_calls > 0
        assert isinstance(next_init_s[0].flow_cache["estimator_att_cache"], torch.Tensor)
        assert next_init_s[0].prompt_att_generation == 1
        torch.testing.assert_close(aud_init_s[0], aud_init_u[0], rtol=0, atol=0)
        torch.testing.assert_close(
            next_init_s[0].flow_cache["estimator_att_cache"],
            next_init_u[0].flow_cache["estimator_att_cache"],
            rtol=0,
            atol=0,
        )

        eq_calls = 0
        aud_chunk_u, next_chunk_u = unshared.decode_batch(toks_next, feat_u, r1_u_chunk, last_chunk=False)
        aud_chunk_s, next_chunk_s = shared.decode_batch(toks_next, feat_s, r1_s_chunk, last_chunk=False)
        assert eq_calls > 0
        assert isinstance(next_chunk_s[0].flow_cache["estimator_att_cache"], torch.Tensor)
        assert next_chunk_s[0].prompt_att_generation == 1
        torch.testing.assert_close(aud_chunk_s[0], aud_chunk_u[0], rtol=0, atol=0)
        torch.testing.assert_close(
            next_chunk_s[0].flow_cache["estimator_att_cache"],
            next_chunk_u[0].flow_cache["estimator_att_cache"],
            rtol=0,
            atol=0,
        )

        # Gen2 itself stays verified and continues running zero-sync without rejection.
        assert feat_s.cache_key not in shared._prompt_att_rejected
        assert shared._prompt_att_verified[feat_s.cache_key] == gen2
        eq_calls = 0
        aud_r2_u, _ = unshared.decode_batch(toks_next, feat_u, r2_u, last_chunk=True)
        aud_r2_s, next_r2_s = shared.decode_batch(toks_next, feat_s, r2_s, last_chunk=True)
        assert eq_calls == 0
        assert isinstance(next_r2_s[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
        torch.testing.assert_close(aud_r2_s[0], aud_r2_u[0], rtol=0, atol=0)

        # A stale-generation row whose tail genuinely equals the new generation re-verifies and upgrades.
        gen3 = shared._record_prompt_att_cache(
            feat_s.cache_key,
            r1_u_init[0].flow_cache["estimator_att_cache"],
        )
        assert gen3 == 3
        eq_calls = 0
        _, upgraded_s = shared.decode_batch(toks_chunk0, feat_s, r1_s_init, last_chunk=False)
        assert eq_calls > 0
        assert isinstance(upgraded_s[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
        assert upgraded_s[0].prompt_att_generation == gen3
        assert shared._prompt_att_verified[feat_s.cache_key] == gen3
        eq_calls = 0
        _, upgraded_next = shared.decode_batch(toks_next, feat_s, upgraded_s, last_chunk=True)
        assert eq_calls == 0
        assert isinstance(upgraded_next[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
    finally:
        monkeypatch.setattr(btw_mod.torch, "equal", orig_equal)


class _InputSignature(NamedTuple):
    """The three properties ``replay`` reads from an input before capturing.

    Everything ``replay`` does ahead of the capture decision -- the device
    check and the cache key -- comes from these, and ``_capture`` is mocked
    out, so the tests need no CUDA tensors and no GPU.
    """

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


def _cfm_input_signatures(chunk_size: int) -> tuple[_InputSignature, ...]:
    device = torch.device("cuda:0")
    shapes = ((2, 16, chunk_size), (2, 1, 8), (2, 2, 8, 2), (2, 2, 1, 4, 8), (2, 2, 8, 2), (2, 2, 1, 12, 8))
    return tuple(_InputSignature(shape, torch.float32, device) for shape in shapes)


def _wrapper(monkeypatch: pytest.MonkeyPatch, *, max_graphs: int = 4) -> CFMGraphWrapper:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrapper = object.__new__(CFMGraphWrapper)
    wrapper.max_graphs = max_graphs
    wrapper.enabled = True
    wrapper.graph_fn = Mock(return_value=torch.tensor([42.0]))
    wrapper.device = torch.device("cuda:0")
    wrapper._cache = {}
    wrapper._unsupported = set()
    wrapper._stats = {"calls": 0, "hits": 0, "captures": 0, "flushes": 0, "eager": 0}
    wrapper._capture = Mock(return_value=None)
    return wrapper


def test_capture_is_not_gated_on_free_device_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whether to capture must not be decided from free device memory.

    A capture is served by the caching allocator out of its private graph
    pool, and the allocator falls back on memory it has already reserved. Free
    device memory is therefore neither an upper nor a lower bound on what a
    capture can draw, and a threshold on it decides the wrong question -- one
    whose answer also silently varies with card size and with whatever else
    shares the device. Anything consulting it here would fail this test.
    """
    import vllm_omni.platforms as platforms_module

    def _saturated(device: torch.device | None = None) -> int:
        raise AssertionError("capture must not depend on device-level free memory")

    # Setting the attribute on the module shadows the lazy ``__getattr__``, so
    # this neither builds nor requires a real platform singleton.
    monkeypatch.setattr(
        platforms_module,
        "current_omni_platform",
        Mock(get_free_memory=_saturated),
        raising=False,
    )

    wrapper = _wrapper(monkeypatch)
    wrapper.replay(*_cfm_input_signatures(10))

    wrapper._capture.assert_called_once()


def test_memory_reporting_is_inert_off_cuda() -> None:
    """Capture logging must not break the platforms that have no such counters."""
    assert _memory_snapshot(torch.device("cpu")) is None
    assert _format_memory_delta(None, (1, 2)) == ""
    assert _format_memory_delta((1, 2), None) == ""
    assert "allocated" in _format_memory_delta((0, 0), (1 << 20, 2 << 20))


def test_copy_att_cache_range_preserves_solver_step_copy_split() -> None:
    """Per-row arena copies must keep the solver-step byte bound for tensor and shared rows."""
    raw = torch.arange(5 * 2 * 2 * 2 * 1 * 8 * 4, dtype=torch.float32).reshape(5, 2, 2, 2, 1, 8, 4)
    strided_tensor = raw[..., ::2, :]  # 4 frames, strided
    arena = torch.full((5, 2, 2, 2, 1, 7, 4), -1.0)
    target = arena[..., 1:5, :]
    step_bytes = strided_tensor[0].numel() * strided_tensor.element_size()
    copied_steps: list[int] = []

    class RecordCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default:
                copied_steps.append(args[1].shape[0])
            return func(*args, **(kwargs or {}))

    with RecordCopies():
        _copy_att_cache_range(target, strided_tensor, 0, 4, max_copy_bytes=2 * step_bytes)

    assert copied_steps == [2, 2, 1]
    assert torch.equal(target, strided_tensor)
    assert torch.all(arena[..., :1, :] == -1) and torch.all(arena[..., 5:, :] == -1)

    prefix = (torch.arange(5 * 2 * 2 * 2 * 1 * 4 * 4, dtype=torch.float32).reshape(5, 2, 2, 2, 1, 4, 4) + 100)[
        ..., ::2, :
    ]  # 2 frames, strided
    prompt = (torch.arange(5 * 2 * 2 * 2 * 1 * 6 * 4, dtype=torch.float32).reshape(5, 2, 2, 2, 1, 6, 4) + 500)[
        ..., ::2, :
    ]  # 3 frames, strided
    shared = SharedPromptAttCache(prefix, prompt)
    shared_arena = torch.full((5, 2, 2, 2, 1, 5, 4), -2.0)
    prefix_step_bytes = prefix[0].numel() * prefix.element_size()
    copied_steps.clear()

    with RecordCopies():
        _copy_att_cache_range(shared_arena, shared, 0, 5, max_copy_bytes=2 * prefix_step_bytes)

    # Prefix (2 frames) splits into [2, 2, 1]; prompt (3 frames, 1.5x larger per step) splits into [1, 1, 1, 1, 1].
    assert copied_steps == [2, 2, 1, 1, 1, 1, 1, 1]
    assert torch.equal(shared_arena, shared.materialize())


def test_prompt_att_cache_respects_setup_cache_size_lru_bound(monkeypatch) -> None:
    """Accelerator-resident prompt attention suffixes obey setup_cache_size LRU eviction."""
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    monkeypatch.setattr(btw_mod, "_CACHE_TRIM_SUFFIX", 6)

    disabled = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=10),
        setup_cache_size=0,
        cfm_graph_config={"prompt_att_sharing": True},
    )
    feat0 = disabled.prepare_prompt("voice-0", "/fake/0.wav")
    disabled.setup_batch(feat0, 1)
    assert len(disabled._prompt_att_caches) == 0

    bounded = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=10),
        setup_cache_size=2,
        cfm_graph_config={"prompt_att_sharing": True},
    )
    f1 = bounded.prepare_prompt("voice-1", "/fake/1.wav")
    f2 = bounded.prepare_prompt("voice-2", "/fake/2.wav")
    f3 = bounded.prepare_prompt("voice-3", "/fake/3.wav")

    bounded.setup_batch(f1, 1)
    s2 = bounded.setup_batch(f2, 1)
    assert list(bounded._prompt_att_caches.keys()) == [f1.cache_key, f2.cache_key]

    # Decode one chunk for voice-2 so s2 holds an active SharedPromptAttCache row.
    _, s2 = bounded.decode_batch(torch.full((1, 5), 11, dtype=torch.long), f2, s2, last_chunk=False)
    assert isinstance(s2[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)

    # Touch voice-1 (moves it to MRU), then insert voice-3 -> voice-2 is evicted by LRU.
    bounded.setup_batch(f1, 1)
    bounded.setup_batch(f3, 1)
    assert list(bounded._prompt_att_caches.keys()) == [f1.cache_key, f3.cache_key]
    assert f2.cache_key not in bounded._prompt_att_generations
    assert f2.cache_key not in bounded._prompt_att_verified

    # Active voice-2 stream still decodes cleanly after cache eviction without rejecting voice-2.
    _, s2_next = bounded.decode_batch(torch.full((1, 5), 14, dtype=torch.long), f2, s2, last_chunk=True)
    assert isinstance(s2_next[0].flow_cache["estimator_att_cache"], torch.Tensor)
    assert f2.cache_key not in bounded._prompt_att_rejected


def test_decode_ragged_batch_npu_discard_att_rows_skips_prompt_sharing(monkeypatch) -> None:
    """NPU ragged final rows reuse the setup flow dict and must not be popped twice by prompt sharing."""
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import token2wav as btw_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
        _pack_att_cache,
        _packed_att_buffer,
        _unpack_att_cache,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    monkeypatch.setattr(btw_mod, "_CACHE_TRIM_SUFFIX", 6)

    def _mock_ragged_body(estimator, x, time_emb, mask, old_cnn, old_att, cnn_out, att_out, valid_lengths):
        del valid_lengths
        packed_out = _packed_att_buffer(att_out)
        out = estimator.blocks_forward_chunk(x, time_emb, mask, old_cnn, _pack_att_cache(old_att), cnn_out, packed_out)
        _unpack_att_cache(packed_out, att_out)
        return out

    shared = BatchedToken2Wav(
        _make_history_preserving_token2wav(prompt_len=8),
        setup_cache_size=2,
        cfm_graph_config={"prompt_att_sharing": True},
    )
    monkeypatch.setattr(shared, "_ragged_body", _mock_ragged_body)

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return SimpleNamespace(type="npu")

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            plain_args = tuple(a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args)
            return func(*plain_args, **kwargs)

    orig_pad = btw_mod._pad_hidden_rows
    monkeypatch.setattr(
        btw_mod,
        "_pad_hidden_rows",
        lambda rows, lengths: orig_pad(rows, lengths).as_subclass(_FakeNpuTensor),
    )

    feat = shared.prepare_prompt("voice-npu-discard", "/fake/npu.wav")
    states = shared.setup_batch(feat, 2)
    assert states[0].flow_cache is states[1].flow_cache
    orig_att = states[0].flow_cache["estimator_att_cache"]

    ragged_toks = [torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23, 24])]
    _, next_states = shared.decode_ragged_batch(
        ragged_toks, feat, states, last_chunks=[True, True], discard_final=False
    )
    assert next_states[0].flow_cache["estimator_att_cache"] is orig_att
    assert next_states[1].flow_cache["estimator_att_cache"] is orig_att
    assert states[0].flow_cache["estimator_att_cache"] is orig_att

    # The cached setup state remains intact and usable for subsequent requests.
    followup_states = shared.setup_batch(feat, 1)
    assert followup_states[0].flow_cache["estimator_att_cache"] is orig_att
    _, followup_next = shared.decode_batch(
        torch.full((1, 4), 31, dtype=torch.long), feat, followup_states, last_chunk=False
    )
    assert isinstance(followup_next[0].flow_cache["estimator_att_cache"], SharedPromptAttCache)
