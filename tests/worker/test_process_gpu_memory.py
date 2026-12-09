# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for process-scoped GPU memory accounting."""

import os
import sys

import pytest
from pytest_mock import MockerFixture

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TestParseCudaVisibleDevices:
    def test_empty(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import parse_cuda_visible_devices

        mocker.patch.dict(os.environ, {}, clear=True)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        assert parse_cuda_visible_devices() == []

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""})
        assert parse_cuda_visible_devices() == []

    def test_integer_indices(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import parse_cuda_visible_devices

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3,5"})
        assert parse_cuda_visible_devices() == [2, 3, 5]

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
        assert parse_cuda_visible_devices() == [0]

    def test_uuids(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import parse_cuda_visible_devices

        uuid1 = "GPU-12345678-1234-1234-1234-123456789abc"
        uuid2 = "GPU-87654321-4321-4321-4321-cba987654321"
        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": f"{uuid1},{uuid2}"})
        assert parse_cuda_visible_devices() == [uuid1, uuid2]

    def test_mig_ids(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import parse_cuda_visible_devices

        mig1 = "MIG-GPU-12345678-1234-1234-1234-123456789abc/0/0"
        mig2 = "MIG-GPU-12345678-1234-1234-1234-123456789abc/1/0"
        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": f"{mig1},{mig2}"})
        assert parse_cuda_visible_devices() == [mig1, mig2]

    def test_spaces(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import parse_cuda_visible_devices

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": " 2 , 3 , 5 "})
        assert parse_cuda_visible_devices() == [2, 3, 5]


class TestGetProcessGpuMemory:
    def test_raises_on_invalid_device(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        mocker.patch("vllm.third_party.pynvml.nvmlDeviceGetCount", return_value=1)

        with pytest.raises(RuntimeError, match="Invalid GPU device"):
            get_process_gpu_memory(5)

    def test_returns_none_when_process_not_found(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        mocker.patch("vllm.third_party.pynvml.nvmlDeviceGetCount", return_value=8)
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlDeviceGetHandleByIndex")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlDeviceGetComputeRunningProcesses", return_value=[])

        memory = get_process_gpu_memory(0)
        # A PID that never appears in NVML's process list means we cannot
        # attribute GPU memory to this process — return None (not 0) so callers
        # fall back to profiling instead of assuming zero usage.
        assert memory is None

    def test_uses_uuid_when_provided(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

        uuid = "GPU-12345678-1234-1234-1234-123456789abc"
        mock_handle = mocker.MagicMock()

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": uuid})
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        mock_by_uuid = mocker.patch("vllm.third_party.pynvml.nvmlDeviceGetHandleByUUID", return_value=mock_handle)
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlDeviceGetComputeRunningProcesses", return_value=[])

        memory = get_process_gpu_memory(0)
        assert memory is None
        mock_by_uuid.assert_called_once_with(uuid)

    def test_raises_on_invalid_uuid(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

        uuid = "GPU-invalid-uuid"

        mocker.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": uuid})
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        mocker.patch("vllm.third_party.pynvml.nvmlDeviceGetHandleByUUID", side_effect=Exception("Invalid UUID"))

        with pytest.raises(RuntimeError, match="Failed to get NVML handle"):
            get_process_gpu_memory(0)

    def test_returns_none_on_nvml_init_failure(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit", side_effect=Exception("NVML unavailable"))
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.current_omni_platform.is_rocm", return_value=False)
        result = get_process_gpu_memory(0)
        assert result is None

    def test_rocm_reads_kfd_counter(self, mocker: MockerFixture, tmp_path):
        from vllm_omni.worker import gpu_memory_utils

        amdsmi = mocker.MagicMock()
        amdsmi.amdsmi_get_processor_handles.return_value = [mocker.sentinel.gpu0, mocker.sentinel.gpu1]
        amdsmi.amdsmi_get_gpu_kfd_info.return_value = {"kfd_id": 26434}
        mocker.patch.dict(sys.modules, {"amdsmi": amdsmi})
        mocker.patch.object(gpu_memory_utils, "nvmlInit", side_effect=Exception("NVML unavailable"))
        mocker.patch.object(gpu_memory_utils.current_omni_platform, "is_rocm", return_value=True)
        mocker.patch("vllm.platforms.current_platform.device_id_to_physical_device_id", return_value=1)
        mocker.patch.object(gpu_memory_utils, "_KFD_PROC_DIR", str(tmp_path))
        (tmp_path / str(os.getpid())).mkdir()
        (tmp_path / str(os.getpid()) / "vram_26434").write_text("1073741824\n")

        assert gpu_memory_utils.get_process_gpu_memory(0) == 1 << 30
        amdsmi.amdsmi_get_gpu_kfd_info.assert_called_once_with(mocker.sentinel.gpu1)
        amdsmi.amdsmi_shut_down.assert_called_once()


class TestIsProcessScopedMemoryAvailable:
    def test_returns_true_when_nvml_works(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import is_process_scoped_memory_available

        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlInit")
        mocker.patch("vllm_omni.worker.gpu_memory_utils.nvmlShutdown")
        assert is_process_scoped_memory_available() is True

    def test_returns_false_when_nvml_fails(self, mocker: MockerFixture):
        from vllm_omni.worker.gpu_memory_utils import is_process_scoped_memory_available

        mocker.patch(
            "vllm_omni.worker.gpu_memory_utils.nvmlInit",
            side_effect=Exception("NVML unavailable"),
        )
        assert is_process_scoped_memory_available() is False
