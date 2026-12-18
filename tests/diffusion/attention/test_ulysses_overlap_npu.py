# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for the NPU branch of the chunked-overlap gate and runner reuse.

The shared dispatch tests wrap CPU tensors as CUDA tensors, so they never enter the
NPU arm. These tests report an NPU device without a card, pin the mode/capture
helpers, and exercise the 3 MiB per-peer boundary, the graph-capture fallback, and
the runner's buffer reuse across repeated calls with changing shapes.
"""

from contextlib import nullcontext
from types import SimpleNamespace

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


@pytest.mark.parametrize("seq, expected", [(4095, 0), (4096, 2), (9296, 2)])
def test_npu_gate_uses_smallest_local_chunk_h3_sp8(seq, expected):
    assert _gate(*_case(seq, heads=56, head_dim=128, world=8)) == expected


@pytest.mark.parametrize("heads, chunks", [(57, 2), (56, 8)])
def test_npu_gate_requires_equal_rank_shards_and_nonempty_chunks(heads, chunks):
    assert _gate(*_case(12288, heads=heads, head_dim=128, world=8, chunks=chunks)) == 0


def test_npu_gate_falls_back_during_graph_capture(monkeypatch):
    attention, strategy, tensor, metadata = _case(12288)
    monkeypatch.setattr(layer, "_stream_capture_active", lambda device_type: True)
    assert _gate(attention, strategy, tensor, metadata) == 0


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


@pytest.mark.parametrize("widths", [(3, 4), (2, 2, 3), (4, 4)])
def test_npu_runner_reassembles_dense_heads_from_strided_qkv(monkeypatch, widths):
    _stub_npu(monkeypatch)
    npu = npu_overlap.torch.npu
    npu.current_stream = lambda device: None
    npu.stream = lambda stream: nullcontext()
    pg = SimpleNamespace(group_name="g")
    runner = npu_overlap.NPUOverlapUlysses(pg, device=torch.device("cpu"))
    runner.stream.wait_event = lambda event: None
    heads = 2 * sum(widths)
    runner._configure(3, heads, 4, len(widths), torch.float32)
    q, k, v = torch.arange(3 * 3 * heads * 4, dtype=torch.float32).reshape(1, 3, 3, heads, 4).unbind(2)
    seen = []

    def swap_peers(output, source, *, group, async_op):
        assert group is pg and async_op and source.is_contiguous()
        return SimpleNamespace(wait=lambda: output.copy_(source.flip(0)))

    def attend(query, key, value):
        seen.append(query.shape[2])
        assert query.shape == key.shape == value.shape == (1, 6, seen[-1], 4)
        return query + 2 * key + 3 * value

    monkeypatch.setattr(npu_overlap.dist, "all_to_all_single", swap_peers)
    out = runner.run(q, k, v, attend)
    assert seen == list(widths)
    assert torch.equal(out, q + 2 * k + 3 * v)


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
        (64, 8, 64, 2, torch.bfloat16),
        (128, 8, 64, 2, torch.bfloat16),
    ]
    assert npu_overlap._RUNNERS[(pg.group_name, torch.device("cpu"))] is fake
