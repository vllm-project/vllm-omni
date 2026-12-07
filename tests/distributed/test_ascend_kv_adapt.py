# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the Ascend-NPU-only Mooncake KV connector adapter.

The on-NPU behavior (patch applies, idempotent) is exercised on Ascend
hardware; these unit tests pin the cross-platform contract that runs on
every backend including CPU/CI runners.
"""

from vllm_omni import _ascend_kv_adapt
from vllm_omni import platforms as omni_platforms


class _FakePlatform:
    def __init__(self, npu: bool) -> None:
        self._npu = npu

    def is_npu(self) -> bool:
        return self._npu


def test_off_npu_install_is_noop(monkeypatch) -> None:
    """Off Ascend NPU install() must decline and never throw."""
    monkeypatch.setattr(omni_platforms, "current_omni_platform", _FakePlatform(False))

    assert _ascend_kv_adapt.install() is False


class _BoomPlatform:
    def is_npu(self) -> bool:
        raise RuntimeError("platform not resolvable")


def test_unknown_platform_install_fails_closed(monkeypatch) -> None:
    """An unresolvable platform must also fail closed (no patch applied)."""
    monkeypatch.setattr(omni_platforms, "current_omni_platform", _BoomPlatform())

    assert _ascend_kv_adapt.install() is False
