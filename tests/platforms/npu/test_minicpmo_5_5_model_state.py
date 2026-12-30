# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

from tests.helpers.mark import hardware_marks
from vllm_omni.config.model import OmniModelConfig
from vllm_omni.platforms.npu.models.minicpmo_5_5_model_state import NPUMiniCPMO55ModelState
from vllm_omni.worker.model_states import init_omni_model_state
from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.omni,
    *hardware_marks(res={"npu": "A3"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


def test_hybrid_state_uses_ascend_attention_and_gdn(monkeypatch):
    state = NPUMiniCPMO55ModelState.__new__(NPUMiniCPMO55ModelState)
    assert isinstance(state, OmniMambaHybridModelState)
    assert state.uses_ascend_attn_metadata
    assert state.preprocess_state.__func__ is AscendMambaHybridModelState.preprocess_state

    prepare = Mock(return_value={})
    monkeypatch.setattr(AscendMambaHybridModelState, "prepare_attn", prepare)
    batch = Mock()
    assert state.prepare_attn(batch, CUDAGraphMode.NONE, (), None, [], None) is prepare.return_value
    assert prepare.call_args.args[0] is batch


def test_thinker_routes_hybrid_attention_to_ascend(monkeypatch):
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5")

    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

    config = Mock(spec=VllmConfig, model_config=Mock(spec=OmniModelConfig, is_hybrid=True))
    thinker = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    monkeypatch.setattr(OmniMambaHybridModelState, "__init__", lambda *_args: None)
    state = init_omni_model_state(config, thinker, None, torch.device("npu"))
    assert type(state) is NPUMiniCPMO55ModelState

    cpu = init_omni_model_state(config, thinker, None, torch.device("cpu"))
    assert type(cpu) is OmniMambaHybridModelState
