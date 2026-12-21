# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for the NPU branch of the chunked-overlap gate and runner reuse.

The shared dispatch tests wrap CPU tensors as CUDA tensors, so they never enter the
NPU arm. These tests report an NPU device without a card, pin the mode/capture
helpers, and exercise the 3 MiB per-peer boundary, the graph-capture fallback, and
the runner's buffer reuse across repeated calls with changing shapes.
"""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest
import torch

from vllm_omni.diffusion.attention import layer
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel import ulysses_overlap_npu as npu_overlap

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_NPU_DEVICE = SimpleNamespace(type="npu")


class _NpuTensor:
    """A CPU tensor that reports an NPU device, so the NPU gate arm can be tested on CPU."""

    is_cuda = False

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    @property
    def device(self):
        return _NPU_DEVICE

    def __getattr__(self, name):
        return getattr(self._tensor, name)


@pytest.fixture(autouse=True)
def _npu_gate_env(monkeypatch):
    monkeypatch.setattr(layer, "get_ulysses_mode", lambda default="strict": "strict")
    monkeypatch.setattr(layer, "_stream_capture_active", lambda device_type: False)
    yield
    npu_overlap._RUNNERS.clear()


def _case(seq: int, *, heads: int = 8, head_dim: int = 64, world: int = 2, chunks: int = 2):
    strategy = SimpleNamespace(
        name="ulysses",
        ce_overlap_chunks=chunks,
        _ulysses_a2a_permute=False,
        _scatter_idx=2,
        _gather_idx=1,
        _sp_group=SimpleNamespace(ring_world_size=1, ulysses_world_size=world),
    )
    attention = SimpleNamespace(use_ring=False, _explicit_cross_contract=False, _has_custom_attention=False)
    tensor = _NpuTensor(torch.empty(1, seq, heads, head_dim, dtype=torch.bfloat16))
    return attention, strategy, tensor, AttentionMetadata()


def _gate(attention, strategy, tensor, metadata) -> int:
    return layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, tensor, tensor, tensor, metadata, False)


@pytest.mark.parametrize("seq, expected", [(12287, 0), (12288, 2), (12289, 2)])
def test_npu_gate_three_mib_boundary(seq, expected):
    # Per peer and chunk: seq * (heads / (world * chunks)) * head_dim * 2 bytes.
    # 12288 * 2 * 64 * 2 == 3 MiB exactly, so the strict "<" accepts the equal point.
    attention, strategy, tensor, metadata = _case(seq)
    assert _gate(attention, strategy, tensor, metadata) == expected


@pytest.mark.parametrize("grouped", [False, True])
def test_npu_gate_falls_back_during_graph_capture(monkeypatch, grouped):
    attention, strategy, tensor, metadata = _case(12288)
    if grouped:
        strategy.qkv_head_partitions = 4
        metadata.extra["qkv_head_partitions"] = 4
        tensor = _NpuTensor(torch.empty(4, 12288, 2, 64, dtype=torch.bfloat16))
    assert _gate(attention, strategy, tensor, metadata) == 2
    monkeypatch.setattr(layer, "_stream_capture_active", lambda device_type: True)
    assert _gate(attention, strategy, tensor, metadata) == 0


@pytest.mark.parametrize(
    "chunk_sizes,expected",
    [((2, 10, 2), 3), ((5, 4, 5), 3), ((1, 12, 1), 3), ((2, 9, 2), 0), ((7, 7), 0), (None, 0)],
)
def test_npu_explicit_chunk_sizes_must_cover_each_rank(chunk_sizes, expected):
    attention, strategy, tensor, metadata = _case(9440, heads=56, head_dim=128, world=4, chunks=3)
    strategy.ce_overlap_chunk_sizes = chunk_sizes
    assert _gate(attention, strategy, tensor, metadata) == expected


def test_explicit_head_count_mismatch_warns_once(monkeypatch):
    attention, strategy, tensor, metadata = _case(9440, heads=56, head_dim=128, world=4, chunks=3)
    handle = Mock()
    monkeypatch.setattr(layer.logger, "handle", handle)

    for chunk_sizes in (None, (2, 10, 2)):
        strategy.ce_overlap_chunk_sizes = chunk_sizes
        _gate(attention, strategy, tensor, metadata)
    handle.assert_not_called()

    strategy.ce_overlap_chunk_sizes = (3, 8, 2)
    for _ in range(2):
        assert _gate(attention, strategy, tensor, metadata) == 0
    handle.assert_called_once()
    message = handle.call_args.args[0].getMessage()
    assert "(3, 8, 2) require 13 heads per rank, but this layer has 14" in message
    assert "standard exchange" in message


def test_small_equal_groups_require_explicit_chunk_sizes():
    attention, strategy, tensor, metadata = _case(4720, heads=56, head_dim=128, world=8, chunks=7)
    assert _gate(attention, strategy, tensor, metadata) == 0
    strategy.ce_overlap_chunk_sizes = (1,) * 7
    assert _gate(attention, strategy, tensor, metadata) == 7


def test_explicit_narrow_edge_groups_keep_other_guards(monkeypatch):
    attention, strategy, tensor, metadata = _case(4720, heads=56, head_dim=128, world=8, chunks=3)
    strategy.ce_overlap_chunk_sizes = (1, 5, 1)
    assert _gate(attention, strategy, tensor, metadata) == 3
    monkeypatch.setattr(layer, "_stream_capture_active", lambda device_type: True)
    assert _gate(attention, strategy, tensor, metadata) == 0


def test_layer_forwards_ordered_chunk_sizes_to_npu_runner(monkeypatch):
    attention, strategy, tensor, metadata = _case(8, heads=56, world=4, chunks=3)
    attention._with_kv_cache_dtype = lambda m: m
    strategy._ulysses_pg = object()
    strategy.ce_overlap_chunk_sizes = (2, 9, 3)
    runner = Mock(return_value=tensor)
    monkeypatch.setattr(npu_overlap, "run_ulysses_overlap_npu", runner)

    chunks = _gate(attention, strategy, tensor, metadata)
    layer.Attention._forward_ulysses_ce_overlap(attention, strategy, tensor, tensor, tensor, metadata, chunks)

    runner.assert_called_once_with(strategy._ulysses_pg, tensor, tensor, tensor, ANY, chunks=3, chunk_sizes=(2, 9, 3))


def _stub_npu(monkeypatch):
    stub = SimpleNamespace(
        Stream=lambda *args, **kwargs: SimpleNamespace(wait_stream=lambda *a, **k: None),
        Event=lambda *args, **kwargs: SimpleNamespace(record=lambda *a, **k: None),
        synchronize=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(npu_overlap.torch, "npu", stub, raising=False)
    monkeypatch.setattr(npu_overlap.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(npu_overlap.dist, "get_rank", lambda group: 0)


def test_runner_reuses_buffers_for_the_same_layout_and_reallocates_on_change(monkeypatch):
    _stub_npu(monkeypatch)
    runner = npu_overlap.NPUOverlapUlysses(SimpleNamespace(group_name="g"), device=torch.device("cpu"))
    runner._configure(64, 8, 64, 2, torch.bfloat16)
    first_input, first_output = runner.fwd_in[0], runner.output
    assert tuple(first_output.shape) == (1, 64, 8, 64)

    runner._configure(64, 8, 64, 2, torch.bfloat16)
    assert runner.fwd_in[0] is first_input and runner.output is first_output

    runner._configure(128, 8, 64, 2, torch.bfloat16)
    assert runner.fwd_in[0] is not first_input
    assert runner.s == 128 and tuple(runner.output.shape) == (1, 128, 8, 64)


def test_runner_cache_reuses_one_instance_across_shape_changes(monkeypatch):
    _stub_npu(monkeypatch)
    configured: list[tuple] = []

    class _FakeRunner:
        device = torch.device("cpu")

        def _configure(self, *shape):
            configured.append(shape)

        def run(self, query, key, value, attn_fn):
            return query

    pg = SimpleNamespace(group_name="g")
    fake = _FakeRunner()
    npu_overlap._RUNNERS[(pg.group_name, torch.device("cpu"))] = fake
    attn = lambda q, k, v: q  # noqa: E731
    q64 = torch.empty(1, 64, 8, 64, dtype=torch.bfloat16)
    q128 = torch.empty(1, 128, 8, 64, dtype=torch.bfloat16)

    assert npu_overlap.run_ulysses_overlap_npu(pg, q64, q64, q64, attn, chunks=2) is q64
    assert npu_overlap.run_ulysses_overlap_npu(pg, q128, q128, q128, attn, chunks=2) is q128
    assert configured == [
        (64, 8, 64, 2, torch.bfloat16, 1, None),
        (128, 8, 64, 2, torch.bfloat16, 1, None),
    ]
    assert npu_overlap._RUNNERS[(pg.group_name, torch.device("cpu"))] is fake


def test_ordered_chunk_sizes_control_buffers_and_wire_offsets(monkeypatch):
    _stub_npu(monkeypatch)
    compute = object()
    active = compute

    @contextmanager
    def stream_context(stream):
        nonlocal active
        previous, active = active, stream
        try:
            yield
        finally:
            active = previous

    torch.npu.current_stream = lambda device: active
    torch.npu.stream = stream_context
    runner = npu_overlap.NPUOverlapUlysses(SimpleNamespace(group_name="g"), device=torch.device("cpu"))
    runner.stream.wait_event = lambda ev: None
    runner._configure(3, 12, 2, 3, torch.float32, chunk_sizes=(1, 3, 2))
    first = runner.fwd_in[0]
    runner._configure(3, 12, 2, 3, torch.float32, chunk_sizes=(2, 3, 1))
    assert first is not runner.fwd_in[0]
    assert [buf.shape[-2] for buf in runner.rev_staging] == [2, 3, 1]
    q, k, v = torch.arange(3 * 36 * 2, dtype=torch.float32).view(1, 3, 36, 2).chunk(3, dim=2)
    sent = []
    waits = []

    def exchange(dst, src, *, group, async_op):
        assert group is runner.group and async_op
        assert active is runner.stream
        sent.append(src)
        dst.copy_(src)
        return SimpleNamespace(wait=lambda: waits.append(1))

    monkeypatch.setattr(npu_overlap.dist, "all_to_all_single", exchange)

    calls: list[int] = []

    def attention(q, k, v):
        assert active is compute
        assert len(sent) == 9 + len(calls)
        calls.append(q.shape[2])
        assert len(waits) == 3 * len(calls)
        return q + k * 2 + v * 3

    result = runner.run(q, k, v, attention)
    assert calls == [2, 3, 1]
    assert len(sent) == len(waits) == 12
    for i, (start, end) in enumerate([(0, 2), (2, 5), (5, 6)]):
        for j, x in enumerate((q, k, v)):
            expected = torch.stack([x[0, :, start:end], x[0, :, 6 + start : 6 + end]])
            assert torch.equal(sent[3 * i + j].squeeze(2), expected)
    assert torch.equal(result, q + k * 2 + v * 3)


@pytest.mark.parametrize("chunk_sizes", [(2, 0, 4), (2, 3, 2), (3, 3), (True, 3, 2)])
def test_invalid_layout_never_launches_an_exchange(monkeypatch, chunk_sizes):
    _stub_npu(monkeypatch)
    runner = npu_overlap.NPUOverlapUlysses(SimpleNamespace(group_name="g"), device=torch.device("cpu"))
    with pytest.raises(ValueError, match="positive chunk sizes"):
        runner._configure(3, 12, 2, 3, torch.float32, chunk_sizes=chunk_sizes)
    assert runner.layout is None


@pytest.mark.parametrize(("seq", "expected"), [(12287, 0), (12288, 2)])
def test_grouped_overlap_requires_metadata_and_uses_actual_peer_size(seq, expected):
    attention, strategy, _, metadata = _case(seq)
    strategy.qkv_head_partitions = 4
    x = _NpuTensor(torch.empty(4, seq, 2, 64, dtype=torch.bfloat16))
    assert _gate(attention, strategy, x, metadata) == 0
    metadata.extra["qkv_head_partitions"] = 4
    assert _gate(attention, strategy, x, metadata) == expected
    strategy.ce_overlap_chunk_sizes = (1, 3)
    assert _gate(attention, strategy, x, metadata) == 0


@pytest.mark.parametrize("grouped", [False, True])
def test_chunk_exchange_preserves_head_order(monkeypatch, grouped):
    _stub_npu(monkeypatch)
    stream = SimpleNamespace(wait_stream=lambda _: None, wait_event=lambda _: None)
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: stream, raising=False)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext(), raising=False)
    monkeypatch.setattr(npu_overlap.dist, "get_world_size", lambda _: 4)
    runner = npu_overlap.NPUOverlapUlysses(object(), device=torch.device("cpu"))
    runner._configure(5, 56, 8, 2, torch.float32, 8 if grouped else 1)
    assert len(runner.fwd_in) == (0 if grouped else 2)
    dense = torch.arange(3 * 5 * 56 * 8, dtype=torch.float32).view(3, 1, 5, 56, 8)
    inputs = [x.view(5, 8, 7, 8).transpose(0, 1).contiguous() if grouped else x for x in dense]
    calls: list[torch.Size] = []

    def exchange(output, send, *, group, async_op):
        assert async_op and send.is_contiguous()
        if len(calls) < 6:
            chunk, t = divmod(len(calls), 3)
            if grouped:
                expected = inputs[t][chunk * 4 : (chunk + 1) * 4]
                assert send.data_ptr() == expected.data_ptr()
            else:
                expected = dense[t].view(5, 4, 2, 7, 8)[:, :, chunk].transpose(0, 1)
            assert torch.equal(send.squeeze(2), expected)
        calls.append(send.shape)
        output.copy_(send)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(npu_overlap.dist, "all_to_all_single", exchange)
    out = runner.run(*inputs, lambda q, k, v: q + 2 * k + 3 * v)
    assert len(calls) == 8
    assert torch.equal(out, dense[0] + 2 * dense[1] + 3 * dense[2])
