# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
from vllm import forward_context
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, ForwardContext

from vllm_omni.platforms.npu import ascend_warmup_patch
from vllm_omni.platforms.npu.attention import static_shape_decode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("runtime_mode", "entry", "kstep", "soc", "expected"),
    [
        pytest.param(CUDAGraphMode.FULL, None, False, "Ascend910B3", "stock", id="missing-entry"),
        pytest.param(CUDAGraphMode.FULL, Mock(aclgraph=None), False, "Ascend910B3", "stock", id="uncaptured-entry"),
        pytest.param(CUDAGraphMode.FULL, Mock(aclgraph=object()), True, "Ascend910B3", "stock", id="captured-kstep"),
        pytest.param(CUDAGraphMode.NONE, None, True, "Ascend910B3", "stock", id="other-mode"),
        pytest.param(None, None, False, "Ascend910B3", "stock", id="no-forward-context"),
        pytest.param(CUDAGraphMode.FULL, None, True, "Ascend910B3", "eager", id="910b-kstep"),
        pytest.param(CUDAGraphMode.FULL, None, True, "", "eager", id="unknown-device-kstep"),
        pytest.param(CUDAGraphMode.FULL, None, True, "Ascend910C", "stock", id="other-device-kstep"),
    ],
)
def test_aclgraph_wrapper_without_static_capacity(monkeypatch, runtime_mode, entry, kstep, soc, expected):
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=runtime_mode if runtime_mode is not None else CUDAGraphMode.FULL,
        batch_descriptor=BatchDescriptor(num_tokens=1),
    )

    class ACLGraphWrapper:
        runtime_mode = CUDAGraphMode.FULL

        def __init__(self):
            self.concrete_aclgraph_entries = {} if entry is None else {context.batch_descriptor: entry}
            self.vllm_config = Mock(
                model_config=Mock(model_stage="tts"),
                speculative_config=Mock(method="ngram", num_speculative_tokens=15) if kstep else None,
            )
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

    get_context = Mock(return_value=context)
    if runtime_mode is None:
        get_context.side_effect = AssertionError("Forward context is unavailable")
    monkeypatch.setattr(forward_context, "get_forward_context", get_context)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: runtime_mode is not None)
    monkeypatch.setattr(ascend_warmup_patch, "_probe_soc_name", lambda: soc)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ascend)
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", ascend_compilation)
    monkeypatch.setattr(static_shape_decode, "_runtime_bucket", None)
    monkeypatch.setattr(static_shape_decode, "_capture_bucket", None)

    static_shape_decode.install_into_ascend_aclgraph()
    wrapper = ACLGraphWrapper()

    assert wrapper("input", keyword="value") == expected
    if runtime_mode is None:
        get_context.assert_not_called()
    if expected == "stock":
        wrapper.stock_call.assert_called_once_with("input", keyword="value")
        wrapper.runnable.assert_not_called()
    else:
        wrapper.runnable.assert_called_once_with("input", keyword="value")
        wrapper.stock_call.assert_not_called()
