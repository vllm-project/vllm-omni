# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
from vllm import forward_context
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, ForwardContext

from vllm_omni.platforms.npu.attention import static_shape_decode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("runtime_mode", "entry", "expected"),
    [
        pytest.param(CUDAGraphMode.FULL, None, "eager", id="missing-entry"),
        pytest.param(CUDAGraphMode.FULL, Mock(aclgraph=None), "eager", id="uncaptured-entry"),
        pytest.param(CUDAGraphMode.FULL, Mock(aclgraph=object()), "stock", id="captured-entry"),
        pytest.param(CUDAGraphMode.NONE, None, "stock", id="other-mode"),
    ],
)
def test_aclgraph_wrapper_without_static_capacity(monkeypatch, runtime_mode, entry, expected):
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=runtime_mode,
        batch_descriptor=BatchDescriptor(num_tokens=1),
    )

    class ACLGraphWrapper:
        runtime_mode = CUDAGraphMode.FULL

        def __init__(self):
            self.concrete_aclgraph_entries = {} if entry is None else {context.batch_descriptor: entry}
            self.runnable = Mock(return_value="eager")
            self.stock_call = Mock(return_value="stock")

        def __call__(self, *args, **kwargs):
            return self.stock_call(*args, **kwargs)

    acl_graph = ModuleType("vllm_ascend.compilation.acl_graph")
    setattr(acl_graph, "ACLGraphWrapper", ACLGraphWrapper)
    ascend_compilation = ModuleType("vllm_ascend.compilation")
    setattr(ascend_compilation, "acl_graph", acl_graph)
    ascend = ModuleType("vllm_ascend")
    setattr(ascend, "__path__", [])
    setattr(ascend, "compilation", ascend_compilation)

    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ascend)
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", ascend_compilation)
    monkeypatch.setattr(static_shape_decode, "_runtime_bucket", None)
    monkeypatch.setattr(static_shape_decode, "_capture_bucket", None)

    static_shape_decode.install_into_ascend_aclgraph()
    wrapper = ACLGraphWrapper()

    assert wrapper() == expected
    if expected == "eager":
        wrapper.runnable.assert_called_once_with()
        wrapper.stock_call.assert_not_called()
    else:
        wrapper.stock_call.assert_called_once_with()
        wrapper.runnable.assert_not_called()
