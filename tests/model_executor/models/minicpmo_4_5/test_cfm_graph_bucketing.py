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
    WholeEulerCFMGraphWrapper,
    _att_keep_ranges,
    _build_capture_mask,
    _capture_query_width,
    _copy_attention_cache,
    _format_memory_delta,
    _memory_snapshot,
    _whole_euler_att_segments,
    _zero_padded_cnn_cache,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    _cfm_pad_frames,
    _zero_padded_frames,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
