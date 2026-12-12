# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for LayerwiseKVOffloader, ReferenceKVConfig, and MiniMax-H3 Tier2 compatibility."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
import torch

from vllm_omni.diffusion.kv_offload_config import ReferenceKVConfig, parse_reference_kv_config


def _load_kv_offloader_module() -> ModuleType:
    module_name = "vllm_omni.diffusion.offloader.layerwise_kv_offloader"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != "diffusers":
            raise
    module_path = Path(__file__).resolve().parents[3] / "vllm_omni/diffusion/offloader/layerwise_kv_offloader.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


kv_offloader_module = _load_kv_offloader_module()
LayerwiseKVOffloader = kv_offloader_module.LayerwiseKVOffloader
LayerwiseKVOffloadStats = kv_offloader_module.LayerwiseKVOffloadStats

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _FakeEvent:
    def __init__(self, event_id: int, trace: list[tuple[str, str, int]]) -> None:
        self.event_id = event_id
        self._trace = trace
        self.recorded_on: str | None = None

    def record(self, stream: object = None) -> None:
        stream_name = stream.name if isinstance(stream, _FakeStream) else "unknown"
        self.recorded_on = stream_name
        self._trace.append(("record", stream_name, self.event_id))


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple[str, str, int]]) -> None:
        self.name = name
        self._trace = trace
        self.sync_count = 0

    def wait_event(self, event: object) -> None:
        assert isinstance(event, _FakeEvent)
        self._trace.append(("wait", self.name, event.event_id))

    def synchronize(self) -> None:
        self.sync_count += 1
        self._trace.append(("sync", self.name, -1))


class _FakeAsyncPlatform:
    """Typed stand-in for current_omni_platform to verify stream/event ordering on CPU."""

    def __init__(self, *, fail_stream_init: bool = False, fail_event_at: int | None = None) -> None:
        self.trace: list[tuple[str, str, int]] = []
        self.compute_stream = _FakeStream("compute", self.trace)
        self.copy_streams: list[_FakeStream] = []
        self.stream_init_attempts = 0
        self._next_event_id = 0
        self._fail_stream_init = fail_stream_init
        self._fail_event_at = fail_event_at

    def Stream(self) -> _FakeStream:
        self.stream_init_attempts += 1
        if self._fail_stream_init:
            raise RuntimeError("simulated stream init failure")
        stream = _FakeStream(f"copy{len(self.copy_streams)}", self.trace)
        self.copy_streams.append(stream)
        return stream

    def Event(self) -> _FakeEvent:
        event_id = self._next_event_id
        self._next_event_id += 1
        if self._fail_event_at is not None and event_id == self._fail_event_at:
            raise RuntimeError("simulated async event failure")
        return _FakeEvent(event_id, self.trace)

    def current_stream(self) -> _FakeStream:
        return self.compute_stream

    @contextmanager
    def stream(self, target_stream: _FakeStream) -> Iterator[None]:
        self.trace.append(("enter_stream", target_stream.name, -1))
        yield
        self.trace.append(("exit_stream", target_stream.name, -1))


def _make_layer_kvs(
    num_layers: int,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 7,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        scale = float(layer_idx + 1) * 0.25
        k = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype) * scale
        v = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype) * (scale + 0.5)
        pairs.append((k, v))
    return pairs


def test_parse_reference_kv_config_defaults_and_new_options():
    assert parse_reference_kv_config(None) is None

    default_cfg = parse_reference_kv_config({"mode": "on"})
    assert default_cfg == ReferenceKVConfig(
        mode="on",
        kv_refresh_interval=2,
        kv_host_quantization="none",
        ring_size=2,
        pin_memory=True,
    )

    custom_raw = {
        "mode": "on",
        "kv_refresh_interval": 0,
        "kv_host_quantization": "int8",
        "ring_size": 3,
        "pin_memory": False,
    }
    custom_cfg = parse_reference_kv_config(custom_raw)
    assert custom_cfg == ReferenceKVConfig(
        mode="on",
        kv_refresh_interval=0,
        kv_host_quantization="int8",
        ring_size=3,
        pin_memory=False,
    )


@pytest.mark.parametrize(
    "raw,match",
    [
        ({"mode": "on", "ring_size": 1}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "ring_size": 4}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "ring_size": True}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "pin_memory": 1}, "pin_memory must be a boolean"),
        ({"mode": "on", "pin_memory": "true"}, "pin_memory must be a boolean"),
        ({"mode": "on", "extra": 1}, "unknown kv_offload_config keys"),
    ],
)
def test_parse_reference_kv_config_rejects_invalid_ring_and_pin(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_reference_kv_config(raw)


def test_omni_diffusion_config_validates_reference_kv_options():
    pytest.importorskip("diffusers")
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    custom_raw = {
        "mode": "on",
        "kv_refresh_interval": 0,
        "kv_host_quantization": "int8",
        "ring_size": 3,
        "pin_memory": False,
    }
    od_cfg = OmniDiffusionConfig(kv_offload_config=custom_raw)
    assert od_cfg.kv_offload_config == custom_raw

    for raw, match in [
        ({"mode": "on", "ring_size": 1}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "ring_size": 4}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "ring_size": True}, "ring_size must be an integer equal to 2 or 3"),
        ({"mode": "on", "pin_memory": 1}, "pin_memory must be a boolean"),
        ({"mode": "on", "pin_memory": "true"}, "pin_memory must be a boolean"),
        ({"mode": "on", "extra": 1}, "unknown kv_offload_config keys"),
    ]:
        with pytest.raises(ValueError, match=match):
            OmniDiffusionConfig(kv_offload_config=raw)


@pytest.mark.parametrize("ring_size", [2, 3])
@pytest.mark.parametrize(
    "shape,head_axis",
    [
        ((8, 4, 16), -2),
        ((1, 8, 4, 16), -2),
        ((1, 4, 8, 16), 1),
    ],
)
def test_populate_once_multi_pass_read_and_borrow_exact(ring_size, shape, head_axis):
    num_layers = 6
    pairs = _make_layer_kvs(num_layers, shape, dtype=torch.bfloat16)
    offloader = LayerwiseKVOffloader(
        num_layers=num_layers,
        device=torch.device("cpu"),
        ring_size=ring_size,
        pin_memory=False,
        host_quantization="none",
        head_axis=head_axis,
    )

    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    assert offloader.has_host_pool
    assert offloader.kv_shape == shape
    expected_layer_bytes = 2 * pairs[0][0].numel() * pairs[0][0].element_size()
    assert offloader.layer_bytes == expected_layer_bytes
    assert offloader.host_bytes == num_layers * expected_layer_bytes

    offloader.begin_pass()
    assert offloader.device_staging_bytes == ring_size * expected_layer_bytes
    assert offloader._device_ring is not None
    owned_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx in range(num_layers):
        out_k, out_v = offloader.read_layer(idx)
        assert out_k.data_ptr() != offloader._device_ring[0, 0].data_ptr()
        owned_outputs.append((out_k, out_v))
    offloader.end_pass()

    for idx, ((exp_k, exp_v), (got_k, got_v)) in enumerate(zip(pairs, owned_outputs)):
        assert torch.equal(got_k, exp_k), f"layer {idx} key mismatch"
        assert torch.equal(got_v, exp_v), f"layer {idx} value mismatch"

    offloader.begin_pass()
    ring_base = offloader._device_ring.data_ptr()
    ring_end = ring_base + offloader._device_ring.numel() * offloader._device_ring.element_size()
    for idx in range(num_layers):
        with offloader.borrow_layer(idx) as (got_k, got_v):
            assert ring_base <= got_k.data_ptr() < ring_end
            assert ring_base <= got_v.data_ptr() < ring_end
            assert torch.equal(got_k, pairs[idx][0])
            assert torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()

    assert isinstance(offloader.stats, LayerwiseKVOffloadStats)
    assert offloader.stats.read_layers == 2 * num_layers
    assert offloader.stats.prefetched_layers == 2 * num_layers
    assert offloader.stats.h2d_bytes == 2 * num_layers * expected_layer_bytes

    offloader.close()
    assert not offloader.has_host_pool
    assert offloader.host_bytes == 0
    assert offloader.device_staging_bytes == 0


def test_int8_quantization_preserves_per_head_dynamic_range_and_fp16_zero_heads():
    num_layers = 4
    shape = (1, 16, 4, 8)
    gen = torch.Generator().manual_seed(11)
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    head_scales = torch.tensor([0.05, 0.5, 5.0, 50.0]).view(1, 1, 4, 1)
    for _ in range(num_layers):
        k = torch.randn(shape, generator=gen, dtype=torch.float32) * head_scales
        v = torch.randn(shape, generator=gen, dtype=torch.float32) * head_scales
        pairs.append((k, v))

    offloader = LayerwiseKVOffloader(
        num_layers=num_layers,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
        host_quantization="int8",
        head_axis=-2,
    )
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    assert offloader.effective_host_quantization == "int8"
    assert offloader._host_scale_pool is not None
    assert tuple(offloader._host_scale_pool.shape) == (num_layers, 2, 4)

    offloader.begin_pass()
    for idx, (exp_k, exp_v) in enumerate(pairs):
        with offloader.borrow_layer(idx, dtype=torch.float32) as (got_k, got_v):
            for head in range(4):
                rel_tol = float(head_scales[0, 0, head, 0]) * 0.05
                assert torch.allclose(got_k[:, :, head, :], exp_k[:, :, head, :], atol=rel_tol, rtol=0.05)
                assert torch.allclose(got_v[:, :, head, :], exp_v[:, :, head, :], atol=rel_tol, rtol=0.05)
    offloader.end_pass()
    assert offloader.stats.dequantized_layers == num_layers

    fp16_offloader = LayerwiseKVOffloader(
        num_layers=2,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
        host_quantization="int8",
        head_axis=-2,
    )
    zero_k = torch.zeros((1, 8, 4, 8), dtype=torch.float16)
    zero_v = torch.zeros((1, 8, 4, 8), dtype=torch.float16)
    zero_k[:, :, 1, :] = 1.5
    zero_v[:, :, 2, :] = -2.0
    for idx in range(2):
        fp16_offloader.write_layer(idx, zero_k, zero_v)
    fp16_offloader.begin_pass()
    for idx in range(2):
        got_k, got_v = fp16_offloader.read_layer(idx, dtype=torch.float16)
        assert not torch.isnan(got_k).any()
        assert not torch.isnan(got_v).any()
        assert torch.equal(got_k[:, :, 0, :], torch.zeros_like(got_k[:, :, 0, :]))
        assert torch.allclose(got_k, zero_k, atol=0.05, rtol=0.05)
        assert torch.allclose(got_v, zero_v, atol=0.05, rtol=0.05)
    fp16_offloader.end_pass()


def test_int8_probe_moves_scales_to_target_device(monkeypatch):
    seen_scale_devices: list[torch.device] = []
    original_to = torch.Tensor.to

    def _recording_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if "device" in kwargs and self.ndim == 2 and self.dtype == torch.float32:
            seen_scale_devices.append(torch.device(str(kwargs["device"])))
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _recording_to)
    offloader = LayerwiseKVOffloader(
        num_layers=2,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
        host_quantization="int8",
    )
    pair = _make_layer_kvs(1, (4, 2, 8), dtype=torch.bfloat16)[0]
    offloader.write_layer(0, *pair)
    assert offloader.effective_host_quantization == "int8"
    assert torch.device("cpu") in seen_scale_devices


def test_fp8_quantization_same_dtype_copy_and_fallback_to_int8(monkeypatch):
    pairs = _make_layer_kvs(4, (6, 2, 8), dtype=torch.bfloat16)

    offloader = LayerwiseKVOffloader(
        num_layers=4,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
        host_quantization="fp8",
    )
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)
    offloader.begin_pass()
    for idx, (exp_k, exp_v) in enumerate(pairs):
        got_k, got_v = offloader.read_layer(idx, dtype=torch.bfloat16)
        assert got_k.dtype == torch.bfloat16
        assert torch.allclose(got_k.float(), exp_k.float(), atol=0.25, rtol=0.15)
        assert torch.allclose(got_v.float(), exp_v.float(), atol=0.25, rtol=0.15)
    offloader.end_pass()

    if offloader.effective_host_quantization == "fp8":
        dequant_before = offloader.stats.dequantized_layers
        offloader.begin_pass()
        fp8_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx in range(4):
            got_k, got_v = offloader.read_layer(idx, dtype=torch.float8_e4m3fn)
            assert got_k.dtype == torch.float8_e4m3fn
            fp8_outputs.append((got_k, got_v))
        offloader.end_pass()
        assert offloader.stats.dequantized_layers == dequant_before
        for idx, (got_k, got_v) in enumerate(fp8_outputs):
            assert torch.equal(got_k.float(), offloader._host_pool[idx, 0].float())
            assert torch.equal(got_v.float(), offloader._host_pool[idx, 1].float())

        offloader.begin_pass()
        assert offloader._device_ring is not None
        ring_base = offloader._device_ring.data_ptr()
        ring_end = ring_base + offloader._device_ring.numel() * offloader._device_ring.element_size()
        for idx in range(4):
            with offloader.borrow_layer(idx, dtype=torch.float8_e4m3fn) as (got_k, got_v):
                assert ring_base <= got_k.data_ptr() < ring_end
                assert ring_base <= got_v.data_ptr() < ring_end
        offloader.end_pass()
        assert offloader.stats.dequantized_layers == dequant_before

    monkeypatch.setattr(torch, "float8_e4m3fn", None, raising=False)
    fallback_offloader = LayerwiseKVOffloader(
        num_layers=3,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
        host_quantization="fp8",
    )
    fallback_offloader.write_layer(0, *pairs[0])
    assert fallback_offloader.effective_host_quantization == "int8"
    assert fallback_offloader.stats.quantization_fallbacks == 1


def test_partial_population_fails_closed_on_unwritten_layer():
    pairs = _make_layer_kvs(3, (4, 2, 8), dtype=torch.float32)
    offloader = LayerwiseKVOffloader(num_layers=3, device=torch.device("cpu"), pin_memory=False)
    offloader.write_layer(0, *pairs[0])
    offloader.write_layer(2, *pairs[2])

    offloader.begin_pass()
    with pytest.raises(RuntimeError, match="layer 1 was not populated"):
        offloader.read_layer(0)
    offloader.abort_pass()


def test_dynamic_skip_layers():
    num_layers = 6
    pairs = _make_layer_kvs(num_layers, (4, 2, 8), dtype=torch.float32)
    offloader = LayerwiseKVOffloader(
        num_layers=num_layers,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
    )
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    offloader.begin_pass()
    k0, v0 = offloader.read_layer(0)
    assert torch.equal(k0, pairs[0][0]) and torch.equal(v0, pairs[0][1])
    offloader.skip_layers([1, 2, 3])
    for idx in (4, 5):
        got_k, got_v = offloader.read_layer(idx)
        assert torch.equal(got_k, pairs[idx][0])
        assert torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()
    assert offloader.stats.read_layers == 3

    offloader.begin_pass()
    offloader.read_layer(0)
    with pytest.raises(RuntimeError, match="sequential"):
        offloader.skip_layers([3])
    offloader.abort_pass()


def test_borrow_layer_guards_retry_and_exception_cleanup():
    pairs = _make_layer_kvs(4, (4, 2, 8), dtype=torch.float32)
    offloader = LayerwiseKVOffloader(num_layers=4, device=torch.device("cpu"), pin_memory=False)
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    offloader.begin_pass()
    with offloader.borrow_layer(0):
        with pytest.raises(RuntimeError, match="borrow is still active"):
            offloader.read_layer(1)
        with pytest.raises(RuntimeError, match="cannot end pass"):
            offloader.end_pass()
        with pytest.raises(RuntimeError, match="cannot skip layers"):
            offloader.skip_layers([1])
        with pytest.raises(RuntimeError, match="read pass is active"):
            offloader.write_layer(0, *pairs[0])

    with pytest.raises(ValueError, match="transient"), offloader.borrow_layer(1):
        raise ValueError("transient")
    assert offloader._active_borrow_layer is None
    with offloader.borrow_layer(1) as (got_k1, got_v1):
        assert torch.equal(got_k1, pairs[1][0]) and torch.equal(got_v1, pairs[1][1])
    for idx in (2, 3):
        with offloader.borrow_layer(idx) as (got_k, got_v):
            assert torch.equal(got_k, pairs[idx][0]) and torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()

    offloader.begin_pass()
    with pytest.raises(ValueError, match="fatal"), offloader.borrow_layer(0):
        raise ValueError("fatal")
    offloader.abort_pass()
    assert not offloader.is_pass_active
    assert offloader.has_host_pool
    assert offloader.device_staging_bytes == 0


def test_async_stream_event_ordering_cross_pass_and_write_sync(monkeypatch):
    fake_platform = _FakeAsyncPlatform()
    monkeypatch.setattr(kv_offloader_module, "current_omni_platform", fake_platform)

    pairs = _make_layer_kvs(4, (4, 2, 8), dtype=torch.float32)
    offloader = LayerwiseKVOffloader(
        num_layers=4,
        device=torch.device("cpu"),
        ring_size=2,
        pin_memory=False,
    )
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    offloader._ensure_device_ring()
    offloader._copy_stream = fake_platform.Stream()

    offloader.begin_pass()
    assert ("record", "copy0", 0) in fake_platform.trace

    with offloader.borrow_layer(0) as (k0, v0):
        assert torch.equal(k0, pairs[0][0]) and torch.equal(v0, pairs[0][1])
        assert ("wait", "compute", 0) in fake_platform.trace
        assert ("record", "copy0", 1) in fake_platform.trace
        assert not any(op == "record" and stream == "compute" for op, stream, _ in fake_platform.trace)

    assert ("record", "compute", 2) in fake_platform.trace

    with offloader.borrow_layer(1) as (k1, v1):
        assert torch.equal(k1, pairs[1][0]) and torch.equal(v1, pairs[1][1])
        assert ("wait", "copy0", 2) in fake_platform.trace

    for idx in (2, 3):
        with offloader.borrow_layer(idx) as (got_k, got_v):
            assert torch.equal(got_k, pairs[idx][0]) and torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()

    slot0_consumed = offloader._consumed_events[0]
    assert isinstance(slot0_consumed, _FakeEvent)
    offloader.begin_pass()
    assert ("wait", "copy0", slot0_consumed.event_id) in fake_platform.trace
    for idx in range(4):
        offloader.read_layer(idx)
    offloader.end_pass()

    sync_before = fake_platform.copy_streams[0].sync_count
    offloader.write_layer(0, *pairs[0])
    assert fake_platform.copy_streams[0].sync_count == sync_before + 1
    offloader.write_layer(1, *pairs[1])
    assert fake_platform.copy_streams[0].sync_count == sync_before + 1


def test_async_stream_init_and_prefetch_failures_fall_back_to_sync(monkeypatch):
    init_fail_platform = _FakeAsyncPlatform(fail_stream_init=True)
    monkeypatch.setattr(kv_offloader_module, "current_omni_platform", init_fail_platform)
    original_empty = torch.empty
    original_is_pinned = torch.Tensor.is_pinned

    def _cpu_backed_empty(*args: object, **kwargs: object) -> torch.Tensor:
        if "device" in kwargs:
            kwargs = {**kwargs, "device": "cpu"}
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_backed_empty)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _self: True)
    pairs = _make_layer_kvs(3, (4, 2, 8), dtype=torch.float32)
    init_fail_offloader = LayerwiseKVOffloader(
        num_layers=3,
        device=torch.device("meta"),
        ring_size=2,
        pin_memory=False,
    )
    for idx, (k, v) in enumerate(pairs):
        init_fail_offloader.write_layer(idx, k, v)
    init_fail_offloader.begin_pass()
    assert init_fail_platform.stream_init_attempts == 1
    assert init_fail_offloader._copy_stream is None
    for idx in range(3):
        got_k, got_v = init_fail_offloader.read_layer(idx)
        assert torch.equal(got_k, pairs[idx][0])
        assert torch.equal(got_v, pairs[idx][1])
    init_fail_offloader.end_pass()
    monkeypatch.setattr(torch.Tensor, "is_pinned", original_is_pinned)
    monkeypatch.setattr(torch, "empty", original_empty)

    fake_platform = _FakeAsyncPlatform(fail_event_at=2)
    monkeypatch.setattr(kv_offloader_module, "current_omni_platform", fake_platform)
    offloader = LayerwiseKVOffloader(num_layers=3, device=torch.device("cpu"), ring_size=2, pin_memory=False)
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)
    offloader._ensure_device_ring()
    offloader._copy_stream = fake_platform.Stream()

    offloader.begin_pass()
    for idx in range(3):
        got_k, got_v = offloader.read_layer(idx)
        assert torch.equal(got_k, pairs[idx][0])
        assert torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()
    assert offloader._copy_stream is None
    assert fake_platform.copy_streams[0].sync_count == 1


def test_unpinned_non_cpu_warns_and_uses_sync_h2d(monkeypatch, caplog):
    fake_platform = _FakeAsyncPlatform()
    monkeypatch.setattr(kv_offloader_module, "current_omni_platform", fake_platform)
    original_empty = torch.empty

    def _cpu_backed_empty(*args: object, **kwargs: object) -> torch.Tensor:
        if "device" in kwargs:
            kwargs = {**kwargs, "device": "cpu"}
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_backed_empty)
    pairs = _make_layer_kvs(3, (4, 2, 8), dtype=torch.float32)
    offloader = LayerwiseKVOffloader(
        num_layers=3,
        device=torch.device("meta"),
        ring_size=2,
        pin_memory=False,
    )
    for idx, (k, v) in enumerate(pairs):
        offloader.write_layer(idx, k, v)

    with caplog.at_level(logging.WARNING, logger=kv_offloader_module._log.name):
        offloader.begin_pass()

    assert any("unpinned" in rec.message and "synchronous layerwise H2D" in rec.message for rec in caplog.records)
    assert fake_platform.stream_init_attempts == 0
    assert offloader._copy_stream is None
    assert not offloader._has_pending_async_reads
    for idx in range(3):
        got_k, got_v = offloader.read_layer(idx)
        assert torch.equal(got_k, pairs[idx][0])
        assert torch.equal(got_v, pairs[idx][1])
    offloader.end_pass()
    assert offloader.stats.ready_wait_layers == 0
    assert not offloader._has_pending_async_reads


def test_minimax_h3_tier2_refresh_reuse_skip_and_isolation_compat():
    try:
        from vllm_omni.diffusion.models.minimax_h3.reference_isolation_cache import create_isolated_reference_cache
        from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm_omni"):
            raise
        pytest.skip(f"optional diffusion dependency unavailable: {exc.name}")

    num_layers = 4
    seq_len = 10
    ref_rows = 4
    mask = torch.tensor([True] * ref_rows + [False] * (seq_len - ref_rows), dtype=torch.bool)
    cfg = ReferenceKVConfig(
        mode="on",
        kv_refresh_interval=2,
        kv_host_quantization="none",
        ring_size=3,
        pin_memory=False,
    )
    state = MiniMaxH3ReferenceKVTier2State.from_config(
        config=cfg,
        num_layers=num_layers,
        global_reference_rows=ref_rows,
        device=torch.device("cpu"),
    )
    assert state is not None
    assert state.ring_size == 3
    assert state.pin_memory is False
    state.set_global_reference_mask(mask)

    step0_kvs = _make_layer_kvs(num_layers, (1, seq_len, 2, 8), dtype=torch.float32, seed=100)
    step2_kvs = _make_layer_kvs(num_layers, (1, seq_len, 2, 8), dtype=torch.float32, seed=200)
    target_kvs = _make_layer_kvs(num_layers, (1, seq_len - ref_rows, 2, 8), dtype=torch.float32, seed=300)

    state.begin_step(0)
    assert state.is_reference_refresh_step
    for idx in range(num_layers):
        out_k, out_v = state.process_post_parallel_layer(
            idx, *step0_kvs[idx], compact=False, parallel_strategy="ulysses"
        )
        assert torch.equal(out_k, step0_kvs[idx][0])
        assert torch.equal(out_v, step0_kvs[idx][1])
    state.end_step()
    assert state.stats.refresh_steps == 1
    assert state.stats.captured_layers == num_layers

    state.begin_step(1)
    assert not state.is_reference_refresh_step
    out_k0, out_v0 = state.process_post_parallel_layer(0, *target_kvs[0], compact=True, parallel_strategy="ulysses")
    assert torch.equal(out_k0[:, :ref_rows], step0_kvs[0][0][:, :ref_rows])
    assert torch.equal(out_v0[:, :ref_rows], step0_kvs[0][1][:, :ref_rows])

    state.mark_block_cache_skipped([1, 2])
    out_k3, out_v3 = state.process_post_parallel_layer(3, *target_kvs[3], compact=True, parallel_strategy="ulysses")
    assert torch.equal(out_k3[:, :ref_rows], step0_kvs[3][0][:, :ref_rows])
    assert torch.equal(out_v3[:, :ref_rows], step0_kvs[3][1][:, :ref_rows])
    state.end_step()

    assert state.stats.h2d_steps == 1
    assert state.stats.block_cached_layers == 2
    assert state.stats.substituted_layers == 2
    assert state.stats.max_device_staging_bytes > 0

    state.begin_step(2)
    assert state.is_reference_refresh_step
    for idx in range(num_layers):
        state.process_post_parallel_layer(idx, *step2_kvs[idx], compact=False, parallel_strategy="none")
    state.end_step()

    state.begin_step(3)
    for idx in range(num_layers):
        out_k, out_v = state.process_post_parallel_layer(idx, *target_kvs[idx], compact=True, parallel_strategy="none")
        assert torch.equal(out_k[:, :ref_rows], step2_kvs[idx][0][:, :ref_rows])
        assert torch.equal(out_v[:, :ref_rows], step2_kvs[idx][1][:, :ref_rows])
    state.end_step()

    assert state.host_bytes > 0
    assert state.device_staging_bytes > 0
    state.abort_step()
    assert state.device_staging_bytes == 0
    assert state.host_bytes > 0
    state.close()
    assert state.host_bytes == 0

    iso = create_isolated_reference_cache(num_layers=2, global_reference_rows=2, device=torch.device("cpu"))
    assert iso is not None
    assert iso.refresh_interval == 0
    assert iso.ring_size == 2
    assert iso.host_quantization == "int8"
    iso.close()
