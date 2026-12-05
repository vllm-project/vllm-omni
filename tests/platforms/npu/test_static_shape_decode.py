# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import vllm
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, ForwardContext

from vllm_omni.platforms.npu.attention import static_shape_decode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_aclgraph_wrapper_handles_missing_capture_monitor_flag(monkeypatch):
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=BatchDescriptor(num_tokens=1),
    )
    monitor = ModuleType("vllm.compilation.monitor")

    compilation = ModuleType("vllm.compilation")
    setattr(compilation, "monitor", monitor)
    forward_context = ModuleType("vllm.forward_context")
    setattr(forward_context, "get_forward_context", lambda: context)

    class ACLGraphWrapper:
        runtime_mode = CUDAGraphMode.FULL

        def __init__(self):
            self.concrete_aclgraph_entries = {}
            self.runnable = Mock(return_value="eager")

        def __call__(self, *args, **kwargs):
            raise AssertionError("uncaptured graph should run eagerly")

    acl_graph = ModuleType("vllm_ascend.compilation.acl_graph")
    setattr(acl_graph, "ACLGraphWrapper", ACLGraphWrapper)
    ascend_compilation = ModuleType("vllm_ascend.compilation")
    setattr(ascend_compilation, "acl_graph", acl_graph)
    ascend = ModuleType("vllm_ascend")
    setattr(ascend, "__path__", [])
    setattr(ascend, "compilation", ascend_compilation)

    monkeypatch.setattr(vllm, "compilation", compilation, raising=False)
    monkeypatch.setattr(vllm, "forward_context", forward_context, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.compilation", compilation)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ascend)
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", ascend_compilation)
    monkeypatch.setattr(static_shape_decode, "current_capacity", lambda: None)
    monkeypatch.setattr(static_shape_decode, "_capture_bucket", None)

    static_shape_decode.install_into_ascend_aclgraph()
    wrapper = ACLGraphWrapper()

    assert wrapper() == "eager"
    wrapper.runnable.assert_called_once_with()
