# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for OmniPlatform.record_device_event implementations."""

import pytest

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model]


class TestOmniPlatformRecordDeviceEventInterface:
    """The base implementation serves every backend; only NPU still overrides."""

    @pytest.mark.cpu
    def test_base_class_records_when_an_accelerator_is_available(self, mocker):
        from vllm_omni.platforms.interface import OmniPlatform

        mock_event = mocker.MagicMock()
        mocker.patch("torch.accelerator.is_available", return_value=True)
        mocker.patch("torch.Event", return_value=mock_event)

        result = OmniPlatform.record_device_event()

        assert result is mock_event
        mock_event.record.assert_called_once()

    @pytest.mark.cpu
    def test_base_class_returns_none_without_an_accelerator(self, mocker):
        from vllm_omni.platforms.interface import OmniPlatform

        event_cls = mocker.patch("torch.Event")
        mocker.patch("torch.accelerator.is_available", return_value=False)

        assert OmniPlatform.record_device_event() is None
        event_cls.assert_not_called()

    @pytest.mark.cpu
    def test_base_class_returns_none_on_failure(self, mocker):
        from vllm_omni.platforms.interface import OmniPlatform

        mocker.patch("torch.accelerator.is_available", return_value=True)
        mocker.patch("torch.Event", side_effect=RuntimeError("no device"))

        assert OmniPlatform.record_device_event() is None


class TestCudaOmniPlatformRecordDeviceEvent:
    """CUDA inherits the base implementation; no override should reappear."""

    @pytest.mark.cpu
    def test_records_event_successfully(self, mocker):
        from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

        mock_event = mocker.MagicMock()
        mocker.patch("torch.accelerator.is_available", return_value=True)
        mocker.patch("torch.Event", return_value=mock_event)

        result = CudaOmniPlatform.record_device_event()
        assert result is mock_event
        mock_event.record.assert_called_once()


class TestXPUOmniPlatformRecordDeviceEvent:
    """XPU must record a device-agnostic ``torch.Event``, not ``torch.xpu.Event``.

    The async diffusion output thread gates its D2H copy with
    ``torch.Stream.wait_event`` on a generic ``torch.Stream``, and that binding
    silently drops the dependency for a ``torch.xpu.Event`` — the copy then races
    the still-running forward and the host reads a partially written tensor
    (garbage rows at the bottom of the image).
    """

    @pytest.mark.cpu
    def test_records_device_agnostic_torch_event(self, mocker):
        # vLLM's XPUPlatform imports vllm_xpu_kernels at module scope, and that
        # package is absent on non-XPU images.
        pytest.importorskip("vllm_xpu_kernels")

        from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

        mock_event = mocker.MagicMock()
        mocker.patch("torch.accelerator.is_available", return_value=True)
        mocker.patch("torch.Event", return_value=mock_event)
        xpu_event = mocker.patch("torch.xpu.Event")

        result = XPUOmniPlatform.record_device_event()

        assert result is mock_event
        mock_event.record.assert_called_once()
        xpu_event.assert_not_called()

    @hardware_test(res={"xpu": "B60"})
    def test_recorded_event_orders_side_stream_d2h(self):
        """On-device: the event must make a side-stream D2H wait for compute."""
        import torch

        if not torch.xpu.is_available():
            pytest.skip("XPU not available")

        from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

        device = torch.device("xpu", 0)
        # Normalized so the matmul chain stays finite; the ``* 0.0`` term keeps
        # every element exactly 7.0 while still depending on the whole chain.
        base = torch.randn(4096, 4096, device=device) / 64.0
        chained = base.clone()
        for _ in range(40):
            chained = chained @ base
        tensor = torch.full_like(chained, 7.0) + chained * 0.0

        event = XPUOmniPlatform.record_device_event()
        assert event is not None

        # Mirrors WorkerProc._async_output_loop.
        d2h_stream = torch.Stream(device=device)
        d2h_stream.wait_event(event)
        previous = torch.accelerator.current_stream()
        torch.accelerator.set_stream(d2h_stream)
        try:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            host.copy_(tensor, non_blocking=True)
        finally:
            torch.accelerator.set_stream(previous)
        d2h_stream.synchronize()

        copied_early = int((host != 7.0).sum())
        assert copied_early == 0, f"{copied_early} elements copied before compute finished"


class TestNPUOmniPlatformRecordDeviceEvent:
    """NPU takes the shared implementation: no host sync, generic event.

    The platform used to override this method to synchronize the current
    stream on the host before recording. #11289 moved the generic
    ``torch.Event`` body into ``OmniPlatform.record_device_event()``, so the
    override is gone and NPU uses the base implementation unchanged.

    The recorded event is the only cross-stream ordering primitive: the async
    output thread waits on it through the public ``torch.Stream`` wrapper
    before its D2H copies. A ``current_stream().synchronize()`` would block the
    worker's event loop for the whole device tail without ordering any other
    stream (#7894), which is why there is nothing left to assert about it.
    """

    @pytest.mark.cpu
    def test_npu_inherits_the_base_implementation(self):
        try:
            from vllm_omni.platforms.npu.platform import NPUOmniPlatform
        except ModuleNotFoundError:
            pytest.skip("vllm_ascend not available")

        from vllm_omni.platforms.interface import OmniPlatform

        assert NPUOmniPlatform.record_device_event.__func__ is OmniPlatform.record_device_event.__func__

    @hardware_test(res={"npu": "A2"})
    def test_recorded_event_orders_side_stream_d2h(self):
        """On-device: the event must make a side-stream D2H wait for compute."""
        import torch

        if not torch.xpu.is_available():
            pytest.skip("XPU not available")

        from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

        device = torch.device("xpu", 0)
        # Normalized so the matmul chain stays finite; the ``* 0.0`` term keeps
        # every element exactly 7.0 while still depending on the whole chain.
        base = torch.randn(4096, 4096, device=device) / 64.0
        chained = base.clone()
        for _ in range(40):
            chained = chained @ base
        tensor = torch.full_like(chained, 7.0) + chained * 0.0

        event = XPUOmniPlatform.record_device_event()
        assert event is not None

        # Mirrors WorkerProc._async_output_loop.
        d2h_stream = torch.Stream(device=device)
        d2h_stream.wait_event(event)
        previous = torch.accelerator.current_stream()
        torch.accelerator.set_stream(d2h_stream)
        try:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            host.copy_(tensor, non_blocking=True)
        finally:
            torch.accelerator.set_stream(previous)
        d2h_stream.synchronize()

        copied_early = int((host != 7.0).sum())
        assert copied_early == 0, f"{copied_early} elements copied before compute finished"


class TestNPUOmniPlatformRecordDeviceEvent:
    """NPU records a generic ``torch.Event`` and never touches host stream state.

    The recorded event is the only cross-stream ordering primitive: the async
    output thread waits on it through the public ``torch.Stream`` wrapper before
    its D2H copies. A ``current_stream().synchronize()`` would block the worker's
    event loop for the whole device tail without ordering any other stream
    (#7894), so the mocked cases assert it is never consulted.
    """

    @pytest.mark.cpu
    def test_returns_none_on_failure(self, mocker):
        """When event recording fails, return None."""
        try:
            from vllm_omni.platforms.npu.platform import NPUOmniPlatform
        except ModuleNotFoundError:
            pytest.skip("vllm_ascend not available")

        mock_event = mocker.MagicMock()
        mock_event.record.side_effect = RuntimeError("no NPU")
        mock_torch = mocker.MagicMock()
        mock_torch.Event.return_value = mock_event
        mocker.patch("vllm_omni.platforms.npu.platform.torch", mock_torch)

        result = NPUOmniPlatform.record_device_event()
        assert result is None

    @pytest.mark.cpu
    def test_records_generic_event_without_host_sync(self, mocker):
        """NPU should return an event consumable by the generic torch.Stream."""
        try:
            from vllm_omni.platforms.npu.platform import NPUOmniPlatform
        except ModuleNotFoundError:
            pytest.skip("vllm_ascend not available")

        mock_event = mocker.MagicMock()
        mock_torch = mocker.MagicMock()
        mock_torch.Event.return_value = mock_event
        mocker.patch("vllm_omni.platforms.npu.platform.torch", mock_torch)

        result = NPUOmniPlatform.record_device_event()

        mock_torch.Event.assert_called_once()
        mock_torch.npu.Event.assert_not_called()
        mock_event.record.assert_called_once()
        assert result is mock_event
        # The host-side stream must neither be synchronized nor even consulted.
        mock_torch.npu.current_stream.assert_not_called()

    @hardware_test(res={"npu": "A2"})
    def test_recorded_event_orders_side_stream_d2h(self):
        """On-device: the event must make a side-stream D2H wait for compute."""
        import torch

        if not torch.npu.is_available():
            pytest.skip("NPU not available")

        from vllm_omni.platforms.npu.platform import NPUOmniPlatform

        device = torch.device("npu", 0)
        base = torch.randn(4096, 4096, device=device) / 64.0
        chained = base.clone()
        for _ in range(40):
            chained = chained @ base
        tensor = torch.full_like(chained, 7.0) + chained * 0.0

        event = NPUOmniPlatform.record_device_event()
        assert event is not None

        d2h_stream = torch.Stream(device=device)
        d2h_stream.wait_event(event)
        previous = torch.npu.current_stream()
        torch.npu.set_stream(d2h_stream)
        try:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            host.copy_(tensor, non_blocking=True)
        finally:
            torch.npu.set_stream(previous)
        d2h_stream.synchronize()

        copied_early = int((host != 7.0).sum())
        assert copied_early == 0, f"{copied_early} elements copied before compute finished"
