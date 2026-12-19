# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Ascend part gate of the tiled NPU modulation kernel, without an NPU."""

import types

import pytest
import torch

from vllm_omni.diffusion.layers import indexed_modulation as im

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEVICE = torch.device("cpu:0")


@pytest.fixture(autouse=True)
def _clear_part_cache():
    im._NPU_TILED_SOC_VERIFIED.clear()
    yield
    im._NPU_TILED_SOC_VERIFIED.clear()


def _fake_npu(monkeypatch, name=None, error=None):
    """Install a stand-in for ``torch.npu`` and return the device indices it is asked about."""
    reads = []

    def get_device_name(index):
        reads.append(index)
        if error is not None:
            raise error
        return name

    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(get_device_name=get_device_name, current_device=lambda: 0),
        raising=False,
    )
    return reads


@pytest.mark.parametrize("name", ["Ascend910_9382", "Ascend910B4"])
def test_gate_accepts_the_measured_part_and_reads_it_once(monkeypatch, name: str) -> None:
    """Each measured part enables the tiled kernel, and its name is read once per device."""
    reads = _fake_npu(monkeypatch, name)
    assert im._npu_tiled_soc_verified(_DEVICE)
    assert im._npu_tiled_soc_verified(_DEVICE)
    assert reads == [0]


@pytest.mark.parametrize("name", ["Ascend910_9382x", "Ascend910B4-1"])
def test_gate_matches_the_measured_name_as_a_prefix(monkeypatch, name: str) -> None:
    """The gate matches each measured name as a prefix of the lower-cased device name."""
    _fake_npu(monkeypatch, name)
    assert im._npu_tiled_soc_verified(_DEVICE)


@pytest.mark.parametrize("name", ["Ascend910C", "Ascend910_93", "Ascend910B", "Ascend910B3", "Ascend310P3", ""])
def test_gate_rejects_every_other_part(monkeypatch, name: str) -> None:
    """A part whose parity was not measured keeps the whole-row kernel."""
    _fake_npu(monkeypatch, name)
    assert not im._npu_tiled_soc_verified(_DEVICE)


def test_gate_fails_closed_and_retries_when_the_name_cannot_be_read(monkeypatch) -> None:
    """An unreadable part keeps the whole-row kernel, and the failed read is not cached."""
    _fake_npu(monkeypatch, error=RuntimeError("no device"))
    assert not im._npu_tiled_soc_verified(_DEVICE)
    assert im._NPU_TILED_SOC_VERIFIED == {}
