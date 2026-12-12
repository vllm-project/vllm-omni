# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_ascend")

from vllm_ascend.compilation import compiler_interface

from vllm_omni.platforms.npu.worker import npu_omni_model_runner as runner_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ReachedBaseRunnerError(Exception):
    """Stop before the real base runner allocates accelerator state."""


def _init_runner(monkeypatch, stage: str) -> None:
    def stop_before_device_init(self, *args, **kwargs):
        raise _ReachedBaseRunnerError

    monkeypatch.setattr(runner_module.NPUOmniV2RunnerMixin, "__init__", stop_before_device_init)
    monkeypatch.setenv("MINICPMO_TALKER_STATIC_EXCLUDED_OP", "ScatterPaKvCache")
    config = SimpleNamespace(model_config=SimpleNamespace(model_stage=stage, architectures=[]))
    with pytest.raises(_ReachedBaseRunnerError):
        runner_module.NPUOmniARModelRunner(config)


def test_talker_exclusion_uses_ascend_static_kernel_blacklist(monkeypatch):
    static_kernel = pytest.importorskip("vllm_ascend.compilation.static_kernel")
    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)
    original = ("TopKV2",)
    monkeypatch.setattr(static_kernel, "STATIC_KERNEL_BLACKLIST", original)

    _init_runner(monkeypatch, "llm")
    assert static_kernel.STATIC_KERNEL_BLACKLIST == original

    _init_runner(monkeypatch, "tts")
    _init_runner(monkeypatch, "tts")
    assert static_kernel.STATIC_KERNEL_BLACKLIST == ("TopKV2", "ScatterPaKvCache")


def test_talker_exclusion_keeps_legacy_ascend_blacklist_hook(monkeypatch):
    monkeypatch.setattr(runner_module, "find_spec", lambda _: None, raising=False)
    received: list[list[str]] = []
    monkeypatch.setattr(compiler_interface, "_set_static_kernel_blacklist", received.append, raising=False)

    _init_runner(monkeypatch, "tts")
    blacklist = ["TopKV2"]
    compiler_interface._set_static_kernel_blacklist(blacklist)
    assert received == [["TopKV2", "ScatterPaKvCache"]]
    assert blacklist == ["TopKV2"]
