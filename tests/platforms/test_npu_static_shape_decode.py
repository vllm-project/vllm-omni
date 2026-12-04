# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
from vllm.compilation import monitor
from vllm.forward_context import ForwardContext

from vllm_omni.platforms.npu.attention import static_shape_decode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("flag", "cached", "expected"),
    [
        (None, False, "stock"),
        (None, True, "stock"),
        (False, False, "eager"),
        (True, False, "stock"),
    ],
)
def test_static_shape_wrapper_capture_dispatch(monkeypatch, flag, cached, expected):
    """Keep the legacy eager guard and delegate when vLLM removes its flag."""
    if flag is None:
        monkeypatch.delattr(monitor, "cudagraph_capturing_enabled", raising=False)
    else:
        monkeypatch.setattr(monitor, "cudagraph_capturing_enabled", flag, raising=False)

    class ACLGraphWrapper:
        def __call__(self):
            return "stock"

    acl_graph = ModuleType("vllm_ascend.compilation.acl_graph")
    acl_graph.ACLGraphWrapper = ACLGraphWrapper
    compilation = ModuleType("vllm_ascend.compilation")
    compilation.acl_graph = acl_graph
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", compilation)

    wrapper = ACLGraphWrapper()
    wrapper.runtime_mode = "piecewise"
    wrapper.runnable = Mock(return_value="eager")
    entry = Mock(aclgraph=object())
    wrapper.concrete_aclgraph_entries = {"batch": entry} if cached else {}

    context = Mock(spec=ForwardContext, batch_descriptor="batch", cudagraph_runtime_mode="piecewise")
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: context)

    static_shape_decode.install_into_ascend_aclgraph()

    assert wrapper() == expected
