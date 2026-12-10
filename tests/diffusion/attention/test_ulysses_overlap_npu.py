# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for the NPU branch of the chunked-overlap gate and runner reuse.

The shared dispatch tests wrap CPU tensors as CUDA tensors, so they never enter the
NPU arm. These tests report an NPU device without a card, pin the mode/capture
helpers, and exercise the 3 MiB per-peer boundary, the graph-capture fallback, and
the runner's buffer reuse across repeated calls with changing shapes.
"""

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


@pytest.mark.parametrize(
    "prefix, spans, strategy, heads, expected",
    [
        (2, [[(2, 24578)]], "front", 8, 2),
        (2, [[(0, 24578)]], "front", 8, 0),
        (2, [[(2, 24576)]], "front", 8, 0),
        (2, [[(2, 24578), (24578, 24580)]], "front", 8, 0),
        (2, [[(2, 24578)], [(2, 24578)]], "front", 8, 0),
        (2, None, "front", 8, 0),
        (2, [[(2, 24578)]], "rear", 8, 0),
        (2, [[(2, 24578)]], "front", 4, 0),
        (0, [[(0, 24576)]], "front", 8, 0),
    ],
)
def test_npu_joint_prefix_eligibility(prefix, spans, strategy, heads, expected):
    attention, parallel, tensor, _ = _case(12288)
    joint = torch.empty(1, prefix, heads, 64, dtype=torch.bfloat16)
    metadata = AttentionMetadata(
        joint_query=joint,
        joint_key=joint,
        joint_value=joint,
        joint_strategy=strategy,
        full_attn_spans=spans,
    )
    assert _gate(attention, parallel, tensor, metadata) == expected


@pytest.mark.parametrize("seq, expected", [(12287, 0), (12288, 2), (12289, 2)])
def test_npu_gate_three_mib_boundary(seq, expected):
    # Per peer and chunk: seq * (heads / (world * chunks)) * head_dim * 2 bytes.
    # 12288 * 2 * 64 * 2 == 3 MiB exactly, so the strict "<" accepts the equal point.
    attention, strategy, tensor, metadata = _case(seq)
    assert _gate(attention, strategy, tensor, metadata) == expected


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
