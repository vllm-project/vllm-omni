# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Workspace sizing and teardown of the copy-engine overlap runners, without GPUs."""

import ctypes
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap
from vllm_omni.diffusion.distributed import a2a_permute

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_stream_memop_driver_abi():
    assert ctypes.sizeof(ulysses_ce_overlap._MemOp) == 48
    assert ulysses_ce_overlap._ValueOp.address.offset == 8
    assert ulysses_ce_overlap._ValueOp.value.offset == 16


class _Group:
    group_name = "ulysses"


class _Handle:
    def __init__(self, alloc):
        self.buffer_ptrs = [alloc.data_ptr(), alloc.data_ptr()]


@pytest.fixture
def fake_runtime(monkeypatch):
    allocations, events = [], []

    def empty_strided_p2p(size, stride, dtype, device):
        alloc = torch.empty(size, dtype=dtype)
        allocations.append(alloc)
        return alloc

    monkeypatch.setattr(ulysses_ce_overlap.symm_mem._SymmetricMemory, "empty_strided_p2p", empty_strided_p2p)
    monkeypatch.setattr(ulysses_ce_overlap.symm_mem, "rendezvous", lambda alloc, name: _Handle(alloc))
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(ulysses_ce_overlap.dist, "barrier", lambda group: events.append("barrier"))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: events.append("sync"))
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
    first = runner.alloc
    # Smaller sequences, fewer chunks and fewer heads reuse the same allocation.
    for shape in ((256, 56, 7), (384, 56, 2), (128, 16, 4), (384, 56, 7)):
        assert _configure(shape) is runner
        assert runner.alloc is first
    assert len(allocations) == 1
    # A larger sequence grows it once, after synchronizing so nothing still reads the old allocation.
    events.clear()
    _configure((768, 56, 7))
    assert len(allocations) == 2 and runner.alloc is allocations[-1]
    assert events[0] == "sync"
    # More chunks than the flag region holds also grows it.
    _configure((768, 56, 14))
    assert len(allocations) == 3
    assert len(ulysses_ce_overlap._RUNNERS) == 1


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


def test_partition_views_share_allocation_without_connect_or_sync(fake_runtime):
    allocations, events = fake_runtime
    runner = _configure((384, 32, 2))
    before = list(events)
    views = [runner.partition_view((h, 16 - h)) for h in range(1, 9)]
    assert len(allocations) == 1 and events == before
    for plan in views:
        assert plan.alloc is runner.alloc and plan.handle is runner.handle
        assert plan.epoch is runner.epoch
        assert plan.t_in is runner.t_in and plan.ev_attn is runner.ev_attn
        assert plan.output.data_ptr() == runner.output.data_ptr()
        assert plan.out_off == runner.out_off
    assert runner.widths == (8, 8)


def test_graph_flags_batch_all_peers_and_keep_eager_epochs_separate(fake_runtime, monkeypatch):
    submissions = []

    def batch(stream, count, operations, flags):
        submissions.append(
            [(op.value_op.operation, op.value_op.address, op.value_op.value, op.value_op.flags) for op in operations]
        )
        assert count == len(operations) and flags == 0
        return 0

    monkeypatch.setattr(ulysses_ce_overlap, "_driver", lambda: SimpleNamespace(cuStreamBatchMemOp_v2=batch))
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(
        ulysses_ce_overlap.symm_mem,
        "rendezvous",
        lambda alloc, name: SimpleNamespace(buffer_ptrs=[alloc.data_ptr() + rank * 2**24 for rank in range(4)]),
    )
    runner = _configure((128, 32, 2))
    stream = SimpleNamespace(cuda_stream=17)
    for epoch in (None, 7, None, 8):
        runner.active_epoch = epoch
        submissions.clear()
        for peer in runner.peers:
            runner._signal(stream, peer, "ready")
        for kind, chunk in (("in", 0), ("in", 1), ("out", 0)):
            for peer in runner.peers:
                runner._wait(stream, peer, kind, chunk)
        assert len(submissions) == 4
        region = 0 if epoch is None else runner._epoch_offset(runner.max_chunks)
        value = 1 if epoch is None else epoch
        assert submissions[0] == [
            (2, runner.peer_base[peer] + region + runner._slot("ready", runner.rank), value, 0) for peer in runner.peers
        ]
        for operations, (kind, chunk) in zip(submissions[1:], (("in", 0), ("in", 1), ("out", 0))):
            expected = []
            for peer in runner.peers:
                address = runner.local_base + region + runner._slot(kind, peer, chunk)
                expected.append((1, address, value, 0))
                if epoch is None:
                    expected.append((2, address, 0, 0))
            assert operations == expected


def test_graph_input_dependencies_share_workspace_lifetime(fake_runtime, monkeypatch):
    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_world_size", lambda group: 4)
    runner = _configure((128, 32, 4))
    events = tuple(runner.ev_input_ready)
    assert len(events) == 3
    for widths in ((1, 7), (3, 5), (1, 6, 1), (8,)):
        view = runner.partition_view(widths)
        assert view.ev_input_ready is runner.ev_input_ready
        assert tuple(view.ev_input_ready) == events


def test_nearby_prefix_lengths_do_not_reallocate_or_synchronize(fake_runtime):
    allocations, events = fake_runtime
    runner = _configure((128, 16, 2))
    runner._configure(128, 16, 128, (1, 7), torch.bfloat16, prefix=1024, query_prefix=1024)
    allocation, count = runner.alloc, len(allocations)
    events.clear()
    for length in range(1025, 1041):
        runner._configure(128, 16, 128, (1, 7), torch.bfloat16, prefix=length, query_prefix=length)
        assert runner.alloc is allocation
    assert len(allocations) == count and not events
    payload = runner.out_off + runner.output_table.numel() * runner.output_table.element_size()
    assert payload <= runner.capacity


def test_large_growth_caps_unused_capacity(fake_runtime):
    runner = _configure((128, 16, 2))
    required = 512 * 1024**2
    runner._grow(required, runner.max_chunks)
    assert runner.capacity - required == 16 * 1024**2


def test_packed_preparation_reuses_output_but_keeps_document_lengths(fake_runtime, monkeypatch):
    from vllm_omni.diffusion.attention.backends.utils import fa
    from vllm_omni.diffusion.attention.parallel.head_overlap.packed import prepare_packed_attention

    runner = _configure((128, 56, 2))
    calls: list[tuple[int, int, int]] = []

    def attention(**kwargs):
        calls.append((kwargs["out"].data_ptr(), kwargs["max_seqlen_q"], kwargs["num_splits"]))
        kwargs["out"].zero_()

    monkeypatch.setattr(fa, "flash_attn_varlen_func", attention)
    monkeypatch.setattr(fa, "vllm_varlen_version_kwargs", lambda function: {"fa_version": 3})
    key = (2, (), (), None, None, 128**-0.5, True, (239, 239))
    first = prepare_packed_attention(key, runner)
    allocation = runner.packed_output
    second = prepare_packed_attention((*key[:-1], (237, 237)), runner)
    assert runner.packed_output is allocation
    assert first.output.data_ptr() == second.output.data_ptr()
    assert first.cu.tolist() == [0, 239, 256]
    assert second.cu.tolist() == [0, 237, 256]
    groups = first.outputs((4, 20, 4))
    assert all(group.is_contiguous() for group in groups)
    assert sum(group.numel() for group in groups) == first.output.numel()
    assert groups[1].data_ptr() == groups[0].data_ptr() + groups[0].numel() * groups[0].element_size()
    inputs = [torch.randn(1, 256, 4, 128) for _ in range(3)]
    out = first.output[:, :, :4]
    call = first.bind(*inputs, out)
    arguments = dict(call.keywords)
    for _ in range(3):
        call()
    assert all(call.keywords[key] is value for key, value in arguments.items())
    assert all(pointer == out.data_ptr() for pointer, _, _ in calls)
    assert all(maximum == 239 and splits == 1 for _, maximum, splits in calls)
    assert runner.packed_output is allocation


@pytest.mark.parametrize("widths, expected_splits", [((8,), 0), ((4, 4), 1), ((1, 6, 1), 1)])
def test_prefix_single_group_preserves_native_split_k(widths, expected_splits):
    from vllm_omni.diffusion.attention.parallel.head_overlap.piecewise import PrefixAttention

    calls = []

    def attention(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    prepared = PrefixAttention((), 5, 9, 8, 128, 128**-0.5, "cpu", attention, {"fa_version": 3})
    for output in prepared.outputs(widths):
        inputs = [torch.empty_like(output) for _ in range(3)]
        call = prepared.bind(*inputs, output)
        assert call().data_ptr() == output[:, 5:].data_ptr()
        assert calls[-1]["q"].shape == (9, output.shape[2], 128)
        assert calls[-1]["k"].shape == (14, output.shape[2], 128)
        assert calls[-1]["num_splits"] == expected_splits
        assert calls[-1]["cu_seqlens_q"].tolist() == [0, 9]
        assert calls[-1]["cu_seqlens_k"].tolist() == [0, 14]


@pytest.mark.parametrize("rank", [0, 1])
def test_packed_direct_output_owns_disjoint_rows_and_columns(fake_runtime, monkeypatch, rank):
    from vllm_omni.diffusion.attention.parallel.head_overlap import packed

    monkeypatch.setattr(ulysses_ce_overlap.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(packed, "packed_backend", lambda: (lambda **kwargs: None, {"fa_version": 3}))
    runner = _configure((128, 56, 2))
    key = (2, (), (), None, None, 128**-0.5, True, (239, 239))
    normal = packed.prepare_packed_attention(key, runner)
    previous_bytes = runner.out_off + runner.output_table.numel() * runner.output_table.element_size()
    previous_bytes += runner.packed_output.numel() * runner.packed_output.element_size()
    runner.packed_output = None
    runner._configure(128, 56, 128, (4, 20, 4), torch.bfloat16, direct_output=True)
    prepared = packed.prepare_packed_attention(key, runner)
    payload = runner.out_off + runner.output_table.numel() * runner.output_table.element_size()
    assert payload == previous_bytes
    assert 0 <= runner.capacity - payload <= min(payload // 16, 16 * 1024**2)
    assert runner.packed_output is None
    assert runner.output_table.shape == (1, 256, 56, 128)
    assert runner.output.shape == (1, 128, 56, 128)
    assert runner.output.is_contiguous()
    assert runner.peer_output_rows == (0, 128)
    runner.output_table.fill_(-1)
    for widths in ((4, 20, 4), (3, 25)):
        view = runner.partition_view(widths)
        assert view.direct_output and view.output.data_ptr() == runner.output.data_ptr()
        outputs = prepared.outputs(widths)
        for index, output in enumerate(outputs):
            assert output.stride(1) == 56 * 128
            assert output.stride(-1) == 1 and output.stride(-2) == 128
            output.fill_(index)
        first = rank * 28
        assert torch.all(runner.output_table[:, :, :first] == -1)
        assert torch.all(runner.output_table[:, :, first + 28 :] == -1)
        assert torch.all(runner.output[:, :, first : first + widths[0]] == 0)
    assert normal.output.shape == (1, 256, 28, 128)


@pytest.mark.parametrize("kwargs", [dict(prefix=1), dict(query_prefix=1), dict(tail=1)])
def test_direct_output_rejects_replicated_and_permuted_layouts(fake_runtime, kwargs):
    runner = _configure((128, 56, 2))
    with pytest.raises(ValueError, match="Direct packed outputs require"):
        runner._configure(128, 56, 128, 2, torch.bfloat16, direct_output=True, **kwargs)


@pytest.mark.parametrize("front", [False, True])
def test_joint_query_views_cover_prefix_and_target_without_copy_out(fake_runtime, front):
    runner = _configure((127, 32, 2))
    runner._configure(127, 32, 128, (1, 15), torch.bfloat16, prefix=19, query_prefix=11, front=front)
    assert runner.output.shape == (1, 138, 32, 128)
    assert runner.output_image.shape == (1, 127, 32, 128)
    assert runner.output_joint.shape == (1, 11, 32, 128)
    assert runner.image_row == (11 if front else 0)
    assert runner.joint_row == (0 if front else 127)
    for qkv, local, replicated in zip(runner.inputs, runner.local_inputs, runner.prefix_inputs, strict=True):
        assert [x.shape[1] for x in qkv] == [265, 273, 273]
        assert [x.shape[1] for x in local] == [127, 127, 127]
        assert [x.shape[1] for x in replicated] == [11, 19, 19]
    view = runner.partition_view((3, 13))
    assert view.query_prefix == 11 and view.output.data_ptr() == runner.output.data_ptr()
