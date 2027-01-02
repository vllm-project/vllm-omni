# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded rank-local Unit copies and reversible live tensor bindings."""

import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.offload.test_module_transaction import module_case, tied_model
from vllm_omni.diffusion.weight_management.errors import LifecycleError, RuntimeFault

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def prepare_transfer(ctx, plan):
    from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer
    from vllm_omni.diffusion.weight_management.startup import ResourceLedger

    service = UnitTransfer(ctx, plan, ledger=ResourceLedger())
    try:
        service.prepare_fixed()
        service.prepare_copies(staging=True)
        service.prepare_views()
    except BaseException:
        service._ledger.close()
        raise
    return service


@pytest.fixture
def transfer_case():
    """Bind real CPU tensors while shrinking only the planned staging budget."""
    model = tied_model(
        strided=torch.arange(20, dtype=torch.float32).as_strided((2, 3), (8, 2)),
        transposed=torch.arange(12, dtype=torch.float32).reshape(4, 3).T,
    )
    case = module_case(model)
    case.refs = {name: (tensor,) for name, tensor in model.named_parameters(remove_duplicate=False)}
    case.refs.update({name: (tensor,) for name, tensor in model.named_buffers(remove_duplicate=False)})
    case.expected = {name: tensor[0].clone().detach() for name, tensor in case.refs.items()}
    case.identities = {name: id(tensor[0]) for name, tensor in case.refs.items()}
    case.transfer = prepare_transfer(case.ctx, case.plan)
    return case


def test_capture_load_yield_preserves_values_layout_aliases_and_identity(transfer_case):
    """Repeated activation reads immutable host bytes without replacing tensor objects."""
    case = transfer_case
    case.transfer.bind(case.refs.__getitem__)
    assert all(tensor[0].numel() == 0 for tensor in case.refs.values())
    for _ in range(2):
        case.transfer.load("text/module")
        assert case.transfer.resident("text/module") and not case.transfer.resident("dit/module")
        for name in ("text.weight", "text.tie", "text.strided"):
            live = case.refs[name][0]
            assert id(live) == case.identities[name] and torch.equal(live, case.expected[name])
        assert case.model.text.weight is case.model.text.tie
        assert case.model.text.strided.stride() == (8, 2)
        output = case.model.text(torch.ones(1, 3))
        assert torch.equal(output, torch.ones(1, 3) @ case.expected["text.weight"].T)
        with torch.no_grad():
            case.model.text.weight.add_(123)
        case.transfer.release("text/module")
        assert case.model.text.weight.numel() == case.model.text.strided.numel() == 0
        assert not case.transfer.resident("text/module")
    case.transfer._ledger.close()
    case.transfer._ledger.close()
    assert all(tensor[0].numel() == 0 for tensor in case.refs.values())
    with pytest.raises(LifecycleError):
        case.transfer.load("text/module")


def test_sync_copies_are_bounded_and_leave_sources_unchanged(transfer_case, monkeypatch):
    """Each real byte copy fits one staging chunk, including strided storage gaps."""
    case = transfer_case
    original = torch.Tensor.copy_
    copies = []

    def copy(target, source, non_blocking=False):
        copies.append((target.numel(), non_blocking))
        return original(target, source, non_blocking=non_blocking)

    case.transfer.bind(case.refs.__getitem__)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    case.transfer.load("text/module")
    case.transfer.release("text/module")
    case.transfer.load("text/module")
    assert copies and max(size for size, _ in copies) <= 16
    assert all(not nonblocking for _, nonblocking in copies)
    assert torch.equal(case.model.text.strided, case.expected["text.strided"])
    case.transfer._ledger.close()


def test_pinned_staging_waits_before_reuse_and_publication(transfer_case, monkeypatch):
    """CPU event doubles prove ordering, without claiming pinned hardware coverage."""
    from vllm_omni.diffusion.weight_management.offload import transfer as module

    case = transfer_case
    case.transfer._ledger.close()
    plan = replace(case.plan, pin_cpu_memory=True)
    allocate = torch.empty
    original_copy = torch.Tensor.copy_
    events = []
    buffers = []

    def empty(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        tensor = allocate(*args, **kwargs)
        if pinned:
            buffers.append(tensor.data_ptr())
        return tensor

    class Event:
        """Record completion waits for an actual CPU byte-copy sequence."""

        def __init__(self, index):
            self.index = index

        def synchronize(self):
            events.append(("wait", self.index))

    def record():
        index = sum(kind == "record" for kind, _ in events)
        events.append(("record", index))
        return Event(index)

    def copy(target, source, non_blocking=False):
        if target.data_ptr() in buffers:
            events.append(("fill", buffers.index(target.data_ptr())))
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    monkeypatch.setattr(
        module, "current_omni_platform", SimpleNamespace(record_device_event=record, synchronize=lambda: None)
    )
    service = prepare_transfer(case.ctx, plan)
    service.bind(case.refs.__getitem__)
    service.load("text/module")
    first_reuse = [i for i, event in enumerate(events) if event == ("fill", 0)][1]
    assert events.index(("wait", 0)) < first_reuse
    assert sum(kind == "wait" for kind, _ in events) == sum(kind == "record" for kind, _ in events)
    assert torch.equal(case.model.text.weight, case.expected["text.weight"])
    service._ledger.close()


def test_failed_copy_drops_partial_device_allocation_with_exception_retained(transfer_case, monkeypatch):
    """An injected copy failure restores placeholders and releases its partial Unit."""
    case = transfer_case
    case.transfer.bind(case.refs.__getitem__)
    allocate = torch.empty
    original_copy = torch.Tensor.copy_
    allocations = []
    calls = 0

    def empty(*args, **kwargs):
        tensor = allocate(*args, **kwargs)
        if tensor.numel() == case.plan.units["text/module"].device_bytes:
            allocations.append(weakref.ref(tensor))
        return tensor

    def copy(target, source, non_blocking=False):
        """Mimic a native failure without a Python frame retaining its tensor arguments."""
        nonlocal calls
        calls += 1
        if calls == 2:
            target = source = None
            raise ValueError("injected staged copy failure")
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises(RuntimeFault) as caught:
        case.transfer.load("text/module")
    assert isinstance(caught.value.__cause__, ValueError)
    assert allocations and all(ref() is None for ref in allocations)
    assert not case.transfer.resident("text/module") and case.model.text.weight.numel() == 0
    monkeypatch.setattr(torch.Tensor, "copy_", original_copy)
    case.transfer.load("text/module")
    assert torch.equal(case.model.text.weight, case.expected["text.weight"])
    case.transfer._ledger.close()


def test_transfer_lifecycle_rejects_unbound_unknown_and_duplicate_bind(transfer_case):
    """Lifecycle errors cannot silently activate an unowned Unit."""
    case = transfer_case
    with pytest.raises(LifecycleError):
        case.transfer.load("text/module")
    case.transfer.bind(case.refs.__getitem__)
    with pytest.raises(LifecycleError):
        case.transfer.bind(case.refs.__getitem__)
    with pytest.raises(LifecycleError):
        case.transfer.load("absent")
    case.transfer._ledger.close()


def test_close_attempts_all_cleanup_after_event_wait_failure(transfer_case):
    """A failed readiness wait cannot suppress another chunk or binding cleanup."""
    case = transfer_case
    case.transfer.bind(case.refs.__getitem__)
    case.transfer.load("text/module")
    stages = case.transfer._staging
    buffers = [weakref.ref(stage.buffer) for stage in stages]
    calls = []

    class Event:
        """Inject an ordinary completion failure during teardown."""

        def __init__(self, index):
            self.index = index

        def synchronize(self):
            calls.append(self.index)
            if self.index == 1:
                raise ValueError("injected event wait failure")

    for index, stage in enumerate(stages):
        stage.event = Event(index)
    with pytest.raises(LifecycleError) as caught:
        case.transfer._ledger.close()
    assert isinstance(caught.value.__cause__, ValueError)
    assert sorted(calls) == [0, 1] and all(ref() is None for ref in buffers)
    assert all(tensors[0].numel() == 0 for tensors in case.refs.values())
    case.transfer._ledger.close()


@pytest.mark.parametrize("registered", [False, True])
def test_contiguous_host_views_share_one_copy_span(transfer_case, registered):
    """Both transports from local host memory reuse one zero-copy span across activations."""
    case = transfer_case
    key = "text/module"
    arena = torch.arange(64, dtype=torch.float32)
    offset = 0
    for name in ("text.strided", "text.transposed", "text.weight"):
        tensor = case.refs[name][0]
        tensor.data = arena.as_strided(tensor.shape, tensor.stride(), offset)
        case.expected[name] = tensor.detach().clone()
        offset += 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    case.transfer.bind(case.refs.__getitem__, frozenset([key]) if registered else frozenset())
    record = case.transfer.record(key)
    ((span, start),) = record.spans
    assert start == 0 and span.data_ptr() == arena.data_ptr() and span.numel() == offset * arena.element_size()
    for _ in range(2):
        case.transfer.load(key)
        assert case.model.text.transposed.stride() == (1, 3)
        for name in ("text.strided", "text.transposed", "text.weight"):
            assert torch.equal(case.refs[name][0], case.expected[name])
        case.transfer.release(key)
    case.transfer._ledger.close()
    assert not record.spans and not record.sources
