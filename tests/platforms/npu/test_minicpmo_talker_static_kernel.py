# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("vllm_ascend")

from vllm_ascend.compilation import compiler_interface

from vllm_omni.platforms.npu.worker import npu_omni_model_runner as runner_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ReachedBaseRunnerError(Exception):
    pass


def test_talker_blacklist_is_idempotent():
    updated = runner_module._talker_blacklist(("TopKV2",), "ScatterPaKvCache")
    assert updated == ("TopKV2", "ScatterPaKvCache")
    assert runner_module._talker_blacklist(updated, "ScatterPaKvCache") == updated


@pytest.mark.parametrize("stage", ["llm", "tts"])
def test_runner_only_excludes_static_op_for_talker(monkeypatch, stage):
    def stop_before_device_init(self, *args, **kwargs):
        raise _ReachedBaseRunnerError

    monkeypatch.setattr(runner_module.NPUOmniV2RunnerMixin, "__init__", stop_before_device_init)
    exclude = Mock()
    monkeypatch.setattr(runner_module, "_exclude_talker_static_kernel_op", exclude)
    monkeypatch.setenv("MINICPMO_TALKER_STATIC_EXCLUDED_OP", "ScatterPaKvCache")
    config = SimpleNamespace(model_config=SimpleNamespace(model_stage=stage, architectures=[]))
    with pytest.raises(_ReachedBaseRunnerError):
        runner_module.NPUOmniARModelRunner(config)
    if stage == "tts":
        exclude.assert_called_once_with("ScatterPaKvCache")
    else:
        exclude.assert_not_called()


@pytest.mark.skipif(find_spec("vllm_ascend.compilation.static_kernel") is None, reason="Legacy vLLM-Ascend")
@pytest.mark.parametrize("container", [list, tuple])
def test_talker_exclusion_uses_ascend_static_kernel_blacklist(monkeypatch, container):
    from vllm_ascend.compilation import static_kernel

    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)
    original = container(["TopKV2"])
    monkeypatch.setattr(static_kernel, "STATIC_KERNEL_BLACKLIST", original)

    runner_module._exclude_talker_static_kernel_op("ScatterPaKvCache")
    runner_module._exclude_talker_static_kernel_op("ScatterPaKvCache")
    assert original == container(["TopKV2"])
    assert static_kernel.STATIC_KERNEL_BLACKLIST == container(["TopKV2", "ScatterPaKvCache"])


@pytest.fixture
def legacy_ascend(monkeypatch):
    def legacy_find_spec(name):
        return None if name == "vllm_ascend.compilation.static_kernel" else find_spec(name)

    monkeypatch.setattr("importlib.util.find_spec", legacy_find_spec)
    monkeypatch.delattr(compiler_interface, "_set_static_kernel_blacklist", raising=False)


def test_talker_exclusion_requires_a_blacklist_hook(legacy_ascend):
    with pytest.raises(RuntimeError, match="ScatterPaKvCache.*STATIC_KERNEL_BLACKLIST.*_set_static_kernel_blacklist"):
        runner_module._exclude_talker_static_kernel_op("ScatterPaKvCache")


def test_talker_exclusion_keeps_legacy_ascend_blacklist_hook(monkeypatch, legacy_ascend):
    received: list[list[str]] = []
    monkeypatch.setattr(compiler_interface, "_set_static_kernel_blacklist", received.append, raising=False)

    runner_module._exclude_talker_static_kernel_op("ScatterPaKvCache")
    blacklist = ["TopKV2"]
    compiler_interface._set_static_kernel_blacklist(blacklist)
    assert received == [["TopKV2", "ScatterPaKvCache"]]
    assert blacklist == ["TopKV2"]
