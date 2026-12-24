# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu.worker.base import OmniNPUWorkerBase

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("case", ["enabled", "unset", "disabled", "talker", "non_npu", "no_audio"])
def test_audio_warmup_before_serving(monkeypatch, case):
    tower = Qwen3OmniMoeAudioEncoder.__new__(Qwen3OmniMoeAudioEncoder)
    torch.nn.Module.__init__(tower)
    tower.n_window = 50
    tower.num_mel_bins = 128
    tower.conv2d1 = torch.nn.Conv2d(1, 2, 3, dtype=torch.bfloat16)
    tower.prepare_encoder_metadata = Mock(return_value={"chunk_lengths": [100]})
    tower.forward_with_encoder_metadata = Mock()
    sync = Mock()
    monkeypatch.setattr(current_omni_platform, "synchronize", sync)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: case != "non_npu")
    model = Qwen3OmniMoeForConditionalGeneration.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = "talker" if case == "talker" else "thinker"
    model.thinker = SimpleNamespace() if case == "no_audio" else SimpleNamespace(audio_tower=tower)
    config = {} if case == "unset" else {"npu_audio_warmup": case != "disabled"}
    model.vllm_config = SimpleNamespace(additional_config=config)
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    OmniNPUWorkerBase._capture_auxiliary_graphs(worker)
    if case != "enabled":
        tower.prepare_encoder_metadata.assert_not_called()
        tower.forward_with_encoder_metadata.assert_not_called()
        sync.assert_not_called()
        return
    tower.prepare_encoder_metadata.assert_called_once_with([100])
    tower.forward_with_encoder_metadata.assert_called_once()
    mel, metadata = tower.forward_with_encoder_metadata.call_args.args
    torch.testing.assert_close(mel, torch.zeros((128, 100), dtype=torch.bfloat16))
    assert metadata is tower.prepare_encoder_metadata.return_value
    sync.assert_called_once_with()
