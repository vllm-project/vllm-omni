# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from typing import Any

import pytest
import torch

from tests.helpers.device import DEVICE_MODULE, DEVICE_TYPE
from tests.helpers.mark import hardware_test

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("slots", [1, 4])
def test_pinned_host_buffer_fences_reuse_across_streams_and_exceptions(slots):
    if not DEVICE_MODULE.is_available():
        pytest.skip(f"no {DEVICE_TYPE} device")
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    buffer = PinnedHostBuffer(slots=slots)
    device = torch.device(DEVICE_TYPE)
    streams = [DEVICE_MODULE.Stream(), DEVICE_MODULE.Stream()]
    copies = []
    for i in range(20):
        shape = (3, 257 if i < 4 else 65537)
        dtype = torch.long if i < 10 else torch.uint8
        with DEVICE_MODULE.stream(streams[i % 2]), torch.inference_mode(i % 2 == 0):
            try:
                with buffer.stage(shape, dtype, device) as host:
                    assert host.is_pinned() and not host.is_inference()
                    host.fill_(i)
                    DEVICE_MODULE._sleep(1_000_000)
                    copies.append(host.to(device, non_blocking=True))
                    if i % 3 == 0:
                        raise ArithmeticError("interrupted after enqueue")
            except ArithmeticError:
                pass
    for stream in streams:
        stream.synchronize()
    for i, result in enumerate(copies):
        assert (result.cpu() == i).all()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_pinned_host_buffer_presizes_without_realloc():
    if not DEVICE_MODULE.is_available():
        pytest.skip(f"no {DEVICE_TYPE} device")
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    buffer = PinnedHostBuffer()
    device = torch.device(DEVICE_TYPE)
    with buffer.stage((1, 16), torch.uint8, device, min_elements=256) as host1:
        ptr1 = host1.data_ptr()
        assert host1.shape == (1, 16)
        assert buffer._host is not None and buffer._host.numel() >= 256
    with buffer.stage((8, 16), torch.uint8, device, min_elements=256) as host2:
        assert host2.data_ptr() == ptr1
        assert host2.shape == (8, 16)


@pytest.mark.cpu
@pytest.mark.parametrize("slots", [0, -1, True, 1.5])
def test_pinned_host_buffer_rejects_invalid_slots(slots):
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    with pytest.raises(ValueError, match="slots"):
        PinnedHostBuffer(slots=slots)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_pinned_host_buffer_multi_slot_ring():
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    if not DEVICE_MODULE.is_available():
        pytest.skip(f"no {DEVICE_TYPE} device")

    buffer = PinnedHostBuffer(slots=4)
    device = torch.device(DEVICE_TYPE)
    copies = []
    ptrs = []
    for i in range(12):
        with buffer.stage((4, 1024), torch.int32, device, min_elements=4096) as host:
            assert host.is_pinned()
            ptrs.append(host.data_ptr())
            host.fill_(i)
            copies.append(host.to(device, non_blocking=True))
    DEVICE_MODULE.synchronize()
    for i, res in enumerate(copies):
        assert (res.cpu() == i).all()
    assert len(set(ptrs)) <= 4
    # Once synchronized, subsequent stages reuse an already-allocated slot without allocating more.
    allocated_before = len(buffer._ring)
    with buffer.stage((4, 1024), torch.int32, device, min_elements=4096) as host:
        assert host.data_ptr() in ptrs
    assert len(buffer._ring) == allocated_before


@pytest.fixture
def staging_events(monkeypatch):
    """Simulate independent stream completions without allocating on an accelerator."""
    sync_calls: list[int] = []
    events: list[Any] = []

    class _FakeEvent:
        def __init__(self, device=None) -> None:
            self.device = device
            self.ready = False
            self.fail_record = False
            self.idx = len(events)
            events.append(self)

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            sync_calls.append(self.idx)
            self.ready = True

        def record(self, stream) -> None:
            assert self.device == stream.device
            if self.fail_record:
                raise RuntimeError("record failed")
            self.ready = False

    class _FakeStream:
        def __init__(self, device):
            self.device = device

    orig_empty = torch.empty

    def _fake_empty(*args, pin_memory=False, **kwargs):
        return orig_empty(*args, pin_memory=False, **kwargs)

    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "current_stream", _FakeStream)
    monkeypatch.setattr(torch, "empty", _fake_empty)
    return events, sync_calls


@pytest.mark.cpu
def test_pinned_host_buffer_lazy_ring_behavior_cpu(staging_events) -> None:
    """Deterministically verify lazy growth, zero-sync reuse, and backpressure on slots=4."""
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    events, sync_calls = staging_events
    buf = PinnedHostBuffer(slots=4)
    ptrs: list[int] = []
    # First 4 stages while all prior events remain busy -> lazy growth 1..4 with 0 syncs.
    for _ in range(4):
        with buf.stage((4,), torch.int32, torch.device("cpu"), min_elements=8) as host:
            ptrs.append(host.data_ptr())
    assert len(set(ptrs)) == 4
    assert sync_calls == []

    # 5th stage while all 4 busy -> backpressure syncs oldest slot (0) and reuses ptrs[0].
    with buf.stage((4,), torch.int32, torch.device("cpu"), min_elements=8) as host:
        assert host.data_ptr() == ptrs[0]
    assert sync_calls == [0]

    # Mark slot 2 ready -> 6th stage reuses slot 2 with ZERO syncs.
    events[2].ready = True
    with buf.stage((4,), torch.int32, torch.device("cpu"), min_elements=8) as host:
        assert host.data_ptr() == ptrs[2]
    assert sync_calls == [0]

    # Slot 1 is still oldest even though slot 2 completed out of order.
    with buf.stage((4,), torch.int32, torch.device("cpu")) as host:
        assert host.data_ptr() == ptrs[1]
    assert sync_calls == [0, 1]
    assert len(events) == 4


@pytest.mark.cpu
@pytest.mark.parametrize("slots", [1, 2])
def test_pinned_host_buffer_retires_failed_record(staging_events, slots):
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    events, sync_calls = staging_events
    buf = PinnedHostBuffer(slots=slots)
    device = torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="record failed"):
        with buf.stage((8,), torch.int32, device) as failed:
            events[-1].fail_record = True
    assert buf._host is buf._done is buf._device is None
    with buf.stage((8,), torch.int32, device) as fresh:
        assert fresh.data_ptr() != failed.data_ptr()
        assert buf._done is events[1]
    assert sync_calls == []


@pytest.mark.cpu
def test_pinned_host_buffer_fences_before_rebinding_device(staging_events):
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    events, sync_calls = staging_events
    buf = PinnedHostBuffer(slots=2)
    first, second = torch.device("cuda:0"), torch.device("cuda:1")
    with buf.stage((8,), torch.int32, first) as a:
        pass
    with buf.stage((8,), torch.int32, first) as b:
        assert b.data_ptr() != a.data_ptr()
    with buf.stage((8,), torch.int32, second) as c:
        assert sync_calls == [0]
        assert c.data_ptr() == a.data_ptr()
        assert buf._device == second and buf._done is events[2]
    events[1].ready = True
    with buf.stage((8,), torch.int32, first) as d:
        assert d.data_ptr() == b.data_ptr()
        assert buf._done is events[1]
    assert sync_calls == [0]
