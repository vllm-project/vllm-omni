# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Workspace sizing and teardown of the copy-engine overlap runners, without GPUs."""

import sys

import pytest
import torch

from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap
from vllm_omni.diffusion.distributed import a2a_permute

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Group:
    group_name = "ulysses"


class _Handle:
    def __init__(self, alloc):
        self.buffer_ptrs = [alloc.data_ptr(), alloc.data_ptr()]


@pytest.fixture
def fake_runtime(monkeypatch):
    allocations, events = [], []

    def empty_strided_p2p(size, stride, dtype, device):
        events.append("alloc")
        alloc = torch.empty(size, dtype=dtype)
        allocations.append(alloc)
        return alloc

    monkeypatch.setattr(ulysses_ce_overlap.symm_mem._SymmetricMemory, "empty_strided_p2p", empty_strided_p2p)
    monkeypatch.setattr(ulysses_ce_overlap.symm_mem, "rendezvous", lambda alloc, name: _Handle(alloc))
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(ulysses_ce_overlap.dist, "barrier", lambda group: events.append("barrier"))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: events.append("sync"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ulysses_ce_overlap, "_driver", lambda: None)
    monkeypatch.setattr(ulysses_ce_overlap, "_ce_runtime", lambda: None)
    monkeypatch.setattr(ulysses_ce_overlap, "_RUNNERS", {})
    return allocations, events


def _configure(shape):
    seq, heads, chunks = shape
    key = ("ulysses", torch.device("cpu"))
    runner = ulysses_ce_overlap._RUNNERS.get(key)
    if runner is None:
        runner = ulysses_ce_overlap._RUNNERS[key] = ulysses_ce_overlap.CEOverlapUlysses(
            _Group(), device=torch.device("cpu")
        )
    runner._configure(seq, heads, 128, chunks, torch.bfloat16)
    return runner


def test_mixed_shapes_share_one_grow_only_workspace(fake_runtime):
    allocations, events = fake_runtime
    runner = _configure((384, 56, 7))
    assert len(allocations) == 1
    assert events[:3] == ["sync", "empty_cache", "alloc"]
    first = runner.alloc
    # Smaller sequences, fewer chunks and fewer heads reuse the same allocation.
    events.clear()
    for shape in ((256, 56, 7), (384, 56, 2), (128, 16, 4), (384, 56, 7)):
        assert _configure(shape) is runner
        assert runner.alloc is first
    assert len(allocations) == 1
    assert "empty_cache" not in events
    # A larger sequence grows it once, after synchronizing so nothing still reads the old allocation.
    events.clear()
    _configure((768, 56, 7))
    assert len(allocations) == 2 and runner.alloc is allocations[-1]
    assert events[:3] == ["sync", "empty_cache", "alloc"]
    # More chunks than the flag region holds also grows it.
    _configure((768, 56, 14))
    assert len(allocations) == 3
    assert len(ulysses_ce_overlap._RUNNERS) == 1


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("kv_heads", [2, 8])
def test_prefix_and_different_kv_lengths_share_the_workspace(fake_runtime, monkeypatch, rank, kv_heads):
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_rank", lambda group: rank)
    runner = _configure((32, 16, 2))
    first = runner.alloc
    for kv_rows, prefix in [(9, 5), (11, 1), (4, 0), (9, 5)]:
        runner._configure(7, 16, 128, 2, torch.bfloat16, kv_seq_local=kv_rows, kv_heads=kv_heads, prefix_len=prefix)
        assert runner.alloc is first
        assert runner.output.shape == (1, 7, 16, 128)
        assert runner.out_off - runner.data_off == (7 * 16 + (prefix + 2 * kv_rows) * kv_heads) * 128 * 2
        first.zero_()
        for i, dst in enumerate(runner.self_inputs[:3]):
            offset, step, reuse = runner.banks[i]
            for j, part in enumerate(dst):
                assert part.data_ptr() - first.data_ptr() == offset + j * step
            assert dst.size(0) * reuse == 2
            dst.fill_(i + 1)
        for i, dst in enumerate(runner.self_inputs[3:]):
            dst.fill_(i + 4)
        for q, k, v in runner.inputs:
            assert q.shape == (1, 14, 4, 128)
            assert k.shape == v.shape == (1, prefix + 2 * kv_rows, max(kv_heads // 4, 1), 128)
            assert q[:, rank * 7 : (rank + 1) * 7].eq(1).all()
            for i, x in enumerate((k, v)):
                assert x[:, :prefix].eq(i + 4).all()
                own = prefix + rank * kv_rows
                peer = prefix + (1 - rank) * kv_rows
                assert x[:, own : own + kv_rows].eq(i + 2).all()
                assert x[:, peer : peer + kv_rows].eq(0).all()
        assert not runner.output.count_nonzero()
        for i, dst in enumerate(runner.self_outputs):
            dst.fill_(i + 1)
            start = rank * 8 + i * 4
            assert runner.output[:, :, start : start + 4].eq(i + 1).all()
        assert not runner.output[:, :, (1 - rank) * 8 : (2 - rank) * 8].count_nonzero()


@pytest.mark.parametrize("matching", [True, False])
@pytest.mark.parametrize("kv_heads", [2, 8])
def test_kernel_probe_uses_only_finished_input_region(fake_runtime, matching, kv_heads):
    runner = _configure((32, 16, 2))
    runner._configure(7, 16, 128, 2, torch.bfloat16, kv_seq_local=9, kv_heads=kv_heads, prefix_len=5)
    runner.alloc.fill_(17)
    calls = []

    def attend(q, k, v):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert k.shape == v.shape and not torch.equal(k, v)
        calls.append((q.shape, k.shape))
        return q if matching or q.size(2) == 8 else q + 1

    state = torch.random.get_rng_state()
    assert ulysses_ce_overlap.verify_ulysses_ce_kernel(_Group(), runner.device, attend) == matching
    assert torch.equal(state, torch.random.get_rng_state())
    assert calls == [
        ((1, 14, 8, 128), (1, 23, kv_heads // 2, 128)),
        ((1, 14, 4, 128), (1, 23, max(kv_heads // 4, 1), 128)),
    ]
    assert runner.alloc[: runner.data_off].eq(17).all()
    assert runner.alloc[runner.out_off :].eq(17).all()


def test_grow_during_capture_preserves_workspace(fake_runtime, monkeypatch):
    _, events = fake_runtime
    runner = _configure((384, 56, 7))
    first = runner.alloc
    events.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    with pytest.raises(RuntimeError, match="cannot grow"):
        _configure((768, 56, 7))

    assert events == []
    assert runner.alloc is first


def test_views_fit_in_the_workspace_after_the_flags(fake_runtime):
    runner = _configure((384, 56, 7))
    _configure((128, 16, 4))
    base = runner.alloc.data_ptr()
    end = base + runner.capacity
    flags_end = base + 4 * runner.n * (runner.max_chunks + 2)
    views = [*(t for chunk in runner.inputs for t in chunk), runner.output, *runner.self_inputs]
    for view in views:
        assert view.data_ptr() >= flags_end
        span = sum((size - 1) * stride for size, stride in zip(view.shape, view.stride()))
        assert view.data_ptr() + span * view.element_size() < end
    # Flag slots stay at fixed addresses below the data, whatever the chunk count.
    assert runner._slot("in", 1, runner.k - 1) < runner.data_off
    assert runner._slot("out", 1) < runner.data_off


def test_a2a_permute_teardown_releases_the_runners(fake_runtime, monkeypatch):
    allocations, events = fake_runtime
    _configure((384, 56, 7))
    assert ulysses_ce_overlap._RUNNERS
    monkeypatch.setitem(sys.modules, ulysses_ce_overlap.__name__, ulysses_ce_overlap)
    events.clear()
    a2a_permute.clear_a2a_permute_workspaces()
    assert not ulysses_ce_overlap._RUNNERS
    assert events == ["sync"]


@pytest.mark.parametrize(("heads", "kv_heads", "chunks"), [(16, 2, 4), (16, 4, 4), (16, 8, 2), (64, 8, 8)])
def test_gqa_workspace_shares_complete_heads(fake_runtime, heads, kv_heads, chunks):
    runner = _configure((7, 8, 2))
    runner._configure(7, heads, 128, chunks, torch.bfloat16, kv_heads=kv_heads)
    assert runner.out_off - runner.data_off == 7 * (heads + 2 * kv_heads) * 128 * 2
    for dst in runner.self_inputs:
        dst.copy_(torch.arange(dst.numel()).reshape(dst.shape))
    kv_reuse = max(1, 2 * chunks // kv_heads)
    for c, (q, k, v) in enumerate(runner.inputs):
        assert q.shape == (1, 14, heads // (2 * chunks), 128)
        assert k.shape == v.shape == (1, 14, max(kv_heads // (2 * chunks), 1), 128)
        for i, (tensor, source, reuse) in enumerate(zip((q, k, v), runner.self_inputs, (1, kv_reuse, kv_reuse))):
            torch.testing.assert_close(tensor[0, :7], source[c // reuse], rtol=0, atol=0)
            if c:
                assert (tensor.data_ptr() == runner.inputs[c - 1][i].data_ptr()) == bool(c % reuse)


def test_gqa_overlap_rejects_split_kv_group(fake_runtime):
    runner = _configure((7, 8, 2))
    with pytest.raises(ValueError, match="align with KV head groups"):
        runner._configure(7, 24, 128, 3, torch.bfloat16, kv_heads=4)
