# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm_omni.platforms.npu.worker import npu_omni_model_runner as runner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("case", ["enabled", "unset", "disabled", "talker", "other_model", "no_audio"])
def test_audio_warmup_on_load(monkeypatch, case):
    key = "VLLM_OMNI_QWEN3_NPU_AUDIO_WARMUP"
    if case == "unset":
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, "0" if case == "disabled" else "1")

    tower = Qwen3OmniMoeAudioEncoder.__new__(Qwen3OmniMoeAudioEncoder)
    torch.nn.Module.__init__(tower)
    tower.n_window = 50
    tower.num_mel_bins = 128
    tower.conv2d1 = torch.nn.Conv2d(1, 2, 3, dtype=torch.bfloat16)
    tower.prepare_encoder_metadata = Mock(return_value={"chunk_lengths": [100]})
    tower.forward_with_encoder_metadata = Mock()
    sync = Mock()
    monkeypatch.setattr(torch.npu, "synchronize", sync)
    monkeypatch.setattr(runner.OmniGPUModelRunner, "load_model", Mock())
    obj = SimpleNamespace(
        model=torch.nn.Identity() if case == "no_audio" else torch.nn.Sequential(tower),
        model_config=SimpleNamespace(
            model_stage="talker" if case == "talker" else "thinker",
            architectures=["Other" if case == "other_model" else "Qwen3OmniMoeForConditionalGeneration"],
        ),
        model_state=SimpleNamespace(uses_ascend_attn_metadata=True),
    )
    runner.NPUOmniARModelRunner.load_model(obj)
    if case != "enabled":
        tower.forward_with_encoder_metadata.assert_not_called()
        sync.assert_not_called()
        return
    tower.prepare_encoder_metadata.assert_called_once_with([100])
    tower.forward_with_encoder_metadata.assert_called_once()
    mel, metadata = tower.forward_with_encoder_metadata.call_args.args
    torch.testing.assert_close(mel, torch.zeros((128, 100), dtype=torch.bfloat16))
    assert metadata is tower.prepare_encoder_metadata.return_value
    sync.assert_called_once_with()
