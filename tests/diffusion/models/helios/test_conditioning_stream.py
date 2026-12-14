# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""record_stream coverage for non-CUDA conditioning K/V borrowers.

The cache-hit path in HeliosConditioningCache and ConditioningKVScope.lookup
must pin the borrowed projected embeddings and K/V to the consumer stream on
every accelerator backend, not only where ``tensor.is_cuda`` holds. The CPU
tests here pin the helper's device dispatch with a spy, so a silent no-op
regression (the pre-fix NPU behavior) fails without any accelerator; the
``@hardware_test`` NPU tests then prove the same dispatch against real
torch_npu machinery on A3 CI, including the full cache-hit path on a
non-default consumer stream.
"""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.conditioning import _record_stream
from vllm_omni.diffusion.models.helios.conditioning_cache import HeliosConditioningCache

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _StubDevice:
    """Minimal device duck-type reporting a non-CUDA accelerator type."""

    type = "npu"


class _StreamSpy(torch.Tensor):
    """Tensor subclass whose ``record_stream`` calls land in ``recorded``.

    The overridden ``device`` reports the stub accelerator type so the
    helper's device dispatch runs instead of taking the CPU early return.
    """

    recorded: list = []
    stub_device = _StubDevice()

    @property
    def device(self):
        return type(self).stub_device

    def record_stream(self, stream):
        _StreamSpy.recorded.append(stream)


class _RecordSpy:
    """Observe ``torch.Tensor.record_stream`` calls as ``(tensor, stream)`` pairs.

    ``torch.Tensor.record_stream`` is monkeypatched with a wrapper that records
    the call and then delegates to the original implementation, so real NPU
    stream pinning still happens underneath the spy.
    """

    def __init__(self) -> None:
        self.records: list[tuple[torch.Tensor, object]] = []

    def install(self, monkeypatch) -> "_RecordSpy":
        records, orig = self.records, torch.Tensor.record_stream

        def spy(tensor, stream):
            records.append((tensor, stream))
            return orig(tensor, stream)

        monkeypatch.setattr(torch.Tensor, "record_stream", spy)
        return self

    def stream_handle(self, stream) -> int:
        """Stable identity for a stream object across backend wrappers."""
        for attr in ("npu_stream", "cuda_stream", "stream_id"):
            value = getattr(stream, attr, None)
            if isinstance(value, int):
                return value
        return id(stream)

    def tensors_recorded_on(self, stream) -> set[int]:
        handle = self.stream_handle(stream)
        return {id(t) for t, s in self.records if self.stream_handle(s) == handle}


def _old_cuda_only_record(tensor: torch.Tensor) -> None:
    """The pre-PR guard, verbatim: only CUDA tensors were pinned.

    Used to prove the behavioural tests below fail against the old guard: on
    NPU ``tensor.is_cuda`` is always False, so the old guard records nothing.
    """
    if tensor.is_cuda:
        tensor.record_stream(torch.cuda.current_stream(tensor.device))


@pytest.mark.cpu
def test_record_stream_is_a_noop_on_cpu():
    tensor = torch.zeros(3, device="cpu")
    # Must not raise (and must not touch any stream API).
    _record_stream(tensor)


@pytest.mark.cpu
def test_record_stream_covers_non_cuda_devices(monkeypatch):
    """The dispatch must not stop at ``is_cuda``: with a torch.npu exposing
    ``current_stream``, the tensor is recorded on exactly that stream."""
    sentinel = object()
    fake_npu = type("FakeNpu", (), {"current_stream": staticmethod(lambda device=None: sentinel)})()
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    tensor = torch.zeros(3).as_subclass(_StreamSpy)
    _StreamSpy.recorded.clear()
    _record_stream(tensor)
    assert _StreamSpy.recorded == [sentinel]


@pytest.mark.cpu
def test_record_stream_skips_backends_without_current_stream(monkeypatch):
    """A backend module without ``current_stream`` (e.g. torch.mps on some
    builds) stays a silent no-op rather than raising."""
    monkeypatch.setattr(torch, "npu", object(), raising=False)

    tensor = torch.zeros(3).as_subclass(_StreamSpy)
    _StreamSpy.recorded.clear()
    _record_stream(tensor)  # must not raise
    assert _StreamSpy.recorded == []


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_record_stream_covers_npu_devices(monkeypatch):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU not available")
    spy = _RecordSpy().install(monkeypatch)
    stream = torch.npu.current_stream()
    with torch.npu.stream(stream):
        tensor = torch.zeros(3, device="npu")
        # Regression: previously skipped because is_cuda is False on NPU.
        _record_stream(tensor)
    torch.npu.synchronize()
    # The spy sees the real record_stream call (and the original still ran).
    assert id(tensor) in spy.tensors_recorded_on(stream), (
        f"tensor not recorded on the current stream {stream}: {spy.records}"
    )


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_old_cuda_only_guard_skips_npu_recording(monkeypatch):
    """Sensitivity check: the behavioural assertions must fail under the old guard.

    The old CUDA-only guard, applied verbatim to an NPU tensor, records
    nothing (``is_cuda`` is False on NPU), while the device-dispatched helper
    records the tensor on the current stream. Any assertion built on the
    helper therefore fails against the pre-fix behaviour.
    """
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU not available")
    spy = _RecordSpy().install(monkeypatch)
    stream = torch.npu.current_stream()
    tensor = torch.randn(3, device="npu")

    # The old CUDA-only guard records nothing for an NPU tensor.
    _old_cuda_only_record(tensor)
    assert all(t is not tensor for t, _ in spy.records), "old guard unexpectedly recorded"

    # The fixed helper does record it on the current stream.
    _record_stream(tensor)
    torch.npu.synchronize()
    assert id(tensor) in spy.tensors_recorded_on(stream)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_cache_hit_records_projection_and_kv_on_consuming_stream(monkeypatch):
    """Cache hit must pin the projection *and* the returned K/V on the consumer stream.

    The hit path returns K/V straight from ``entry.scope.lookup`` and the
    cached projection from the entry; before the fix the ``if tensor.is_cuda``
    guard skipped all of them on NPU, while HeliosCrossAttention consumes the
    returned tensors without re-projecting. The scope may close before the
    consumer stream finishes, so a missing ``record_stream`` could let the
    storage be freed under in-flight reads. A non-default consumer stream is
    used, matching the overlap scenario that motivates the guard.
    """
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU not available")
    spy = _RecordSpy().install(monkeypatch)

    source = torch.randn(2, 8, device="npu")
    projected = torch.randn(2, 8, device="npu")
    layer_kv = [(torch.randn(1, 4, 2, 8, device="npu"), torch.randn(1, 4, 2, 8, device="npu")) for _ in range(2)]
    builds = {"n": 0}

    def build(src: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        builds["n"] += 1
        return projected, layer_kv

    cache = HeliosConditioningCache(request_id="spy")
    with cache.activate():
        # First prepare builds and publishes on a dedicated (non-consumer) stream.
        build_stream = torch.npu.Stream()
        with torch.npu.stream(build_stream):
            cache.prepare(source, branch="positive", projection_revision="r1", build=build)

        # Second prepare on the consuming stream must take the cache-hit path.
        # No device-wide sync before the lookup: the consumer stream relies on
        # the publication readiness event to order the build-stream writes.
        consumer = torch.npu.Stream()
        with torch.npu.stream(consumer):
            out_projected, kvs = cache.prepare(source, branch="positive", projection_revision="r1", build=build)
        torch.npu.synchronize()

    assert builds["n"] == 1, "second prepare must take the cache-hit path"
    assert out_projected is projected
    assert len(kvs) == len(layer_kv)
    for (got_k, got_v), (k, v) in zip(kvs, layer_kv):
        assert torch.equal(got_k, k)
        assert torch.equal(got_v, v)
    expected = [id(out_projected)] + [id(t) for layer in kvs for t in layer]
    recorded_on_consumer = spy.tensors_recorded_on(consumer)
    missing = [i for i in expected if i not in recorded_on_consumer]
    assert not missing, (
        "cache-hit path skipped record_stream on the consuming stream "
        f"for {len(missing)}/{len(expected)} returned tensors"
    )
