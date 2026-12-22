# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import inspect
import weakref

import pytest
from torch import nn

from vllm_omni.model_executor.custom_process_mixin import CustomProcessMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Stage(nn.Module, CustomProcessMixin):
    def __init__(self) -> None:
        super().__init__()
        self.set_custom_preprocess(self.stage_preprocess)
        self.set_custom_postprocess(self.stage_postprocess)

    def stage_preprocess(self, input_ids, input_embeds, **info):
        return self, input_ids, input_embeds, info

    def stage_postprocess(self, model_output, **info):
        return self, model_output, info


def test_own_methods_stay_callable():
    stage = _Stage()
    assert stage.preprocess(1, input_embeds=2, request_id="a") == (stage, 1, 2, {"request_id": "a"})
    assert stage.postprocess(3, request_id="a") == (stage, 3, {"request_id": "a"})
    assert inspect.signature(stage.preprocess) == inspect.signature(stage.stage_preprocess)


def test_own_methods_do_not_keep_a_dropped_stage_alive():
    stage = _Stage()
    ref = weakref.ref(stage)
    gc.collect()
    gc.disable()
    try:
        del stage
        assert ref() is None
    finally:
        gc.enable()


def test_other_callables_are_stored_as_is():
    stage, other = _Stage(), _Stage()

    def plain(*args, **kwargs):
        return None

    stage.set_custom_preprocess(plain)
    assert stage.preprocess is plain
    stage.set_custom_postprocess(other.stage_postprocess)
    ref = weakref.ref(other)
    del other
    assert stage.postprocess(3) == (ref(), 3, {})
