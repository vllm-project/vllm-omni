# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from tests.helpers import hardware


class _UnspecifiedPlatform:
    """CPU client: real device count is 0, but ``device_count()`` follows torch.cpu."""

    def get_device_count(self) -> int:
        return 0

    def device_count(self) -> int:
        return 1

    def get_device_name(self, device_id: int = 0) -> str:
        raise NotImplementedError


class _NamedPlatform:
    def __init__(self, name: str | None = None, *, fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.calls = 0

    def get_device_count(self) -> int:
        return 1

    def get_device_name(self, device_id: int = 0) -> str:
        self.calls += 1
        if self.fail:
            raise NotImplementedError
        assert self.name is not None
        return self.name


def test_unspecified_platform_uses_npu_smi_instead_of_cpu_device_count(monkeypatch):
    platform = _UnspecifiedPlatform()
    monkeypatch.setattr(hardware, "_load_omni_platform", lambda: platform)
    monkeypatch.setattr(hardware, "_read_torch_device_name", lambda *, device_id=0: None)

    def run(command, **kwargs):
        assert command == ["npu-smi", "info", "-t", "board", "-i", "0"]
        return subprocess.CompletedProcess(command, 0, stdout="Chip Name : Ascend910\n", stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware._read_runtime_device_name() == "Ascend910"
    assert hardware.get_runtime_resource_label(refresh=True) == "910"


def test_platform_get_device_name_failure_uses_torch_cuda(monkeypatch):
    platform = _NamedPlatform(fail=True)
    monkeypatch.setattr(hardware, "_load_omni_platform", lambda: platform)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda device_id: "NVIDIA H100 80GB HBM3",
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=None, cuda=cuda))

    def fail_smi(*args, **kwargs):
        raise AssertionError("npu-smi must not run after torch.cuda names the device")

    monkeypatch.setattr(hardware.subprocess, "run", fail_smi)
    assert hardware._read_runtime_device_name() == "NVIDIA H100 80GB HBM3"
    assert platform.calls == 1
    assert hardware.get_runtime_resource_label(refresh=True) == "H100"


def test_cuda_platform_name_is_used_directly(monkeypatch):
    platform = _NamedPlatform("NVIDIA H100 80GB HBM3")
    monkeypatch.setattr(hardware, "_load_omni_platform", lambda: platform)

    def fail_torch(*, device_id: int = 0):
        raise AssertionError("torch fallback is only for a missing platform name")

    def fail_smi(*args, **kwargs):
        raise AssertionError("npu-smi must not replace a CUDA platform name")

    monkeypatch.setattr(hardware, "_read_torch_device_name", fail_torch)
    monkeypatch.setattr(hardware.subprocess, "run", fail_smi)
    assert hardware.get_runtime_resource_label(refresh=True) == "H100"


def test_npu_smi_info_table_names_the_requested_device(monkeypatch):
    monkeypatch.setattr(hardware, "_load_omni_platform", lambda: None)
    monkeypatch.setattr(hardware, "_read_torch_device_name", lambda *, device_id=0: None)
    table = "\n".join(
        [
            "| 0     910B4               | OK            |",
            "| 0                         | 0000:C1:00.0  |",
            "| 1     Ascend910           | OK            |",
        ]
    )

    def run(command, **kwargs):
        if command[:4] == ["npu-smi", "info", "-t", "board"]:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        assert command == ["npu-smi", "info"]
        return subprocess.CompletedProcess(command, 0, stdout=table, stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware._read_npu_smi_device_name(device_id=0) == "910B4"
    assert hardware._read_npu_smi_device_name(device_id=1) == "Ascend910"
    assert hardware._normalize_runtime_device_label("910B4") == "910B4"
    assert hardware._normalize_runtime_device_label("Ascend910") == "910"


def test_missing_npu_smi_stays_unknown(monkeypatch):
    monkeypatch.setattr(hardware, "_load_omni_platform", lambda: _UnspecifiedPlatform())
    monkeypatch.setattr(hardware, "_read_torch_device_name", lambda *, device_id=0: None)

    def run(*args, **kwargs):
        raise FileNotFoundError("npu-smi")

    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware.get_runtime_resource_label(refresh=True) == "na"
