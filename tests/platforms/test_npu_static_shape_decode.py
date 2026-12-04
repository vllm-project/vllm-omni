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
        def __init__(self) -> None:
            self.runtime_mode = "piecewise"
            self.runnable = Mock(return_value="eager")
            self.concrete_aclgraph_entries = {"batch": Mock(aclgraph=object())} if cached else {}

        def __call__(self):
            return "stock"

    acl_graph = ModuleType("vllm_ascend.compilation.acl_graph")
    acl_graph.__dict__["ACLGraphWrapper"] = ACLGraphWrapper
    compilation = ModuleType("vllm_ascend.compilation")
    compilation.__dict__["acl_graph"] = acl_graph
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", compilation)

    wrapper = ACLGraphWrapper()

    context = Mock(spec=ForwardContext, batch_descriptor="batch", cudagraph_runtime_mode="piecewise")
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: context)

    static_shape_decode.install_into_ascend_aclgraph()

    assert wrapper() == expected
