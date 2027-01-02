# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MiniCPM-o 4.5 Stage-0 duplex runtime is built with the model, not in the first session."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5 import config as model_config
from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
    MiniCPMO45OmniForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _StageModel(torch.nn.Module):
    logits_vocab_size = 6562

    def make_empty_intermediate_tensors(self):
        return None


@pytest.mark.parametrize(
    ("model_stage", "session_mode", "expected_builds"),
    [
        ("llm", "duplex", 1),
        ("llm", "turn", 0),
        ("tts", "duplex", 0),
    ],
)
def test_init_builds_duplex_runtime_only_for_duplex_thinker(
    monkeypatch: pytest.MonkeyPatch,
    model_stage: str,
    session_mode: str,
    expected_builds: int,
) -> None:
    monkeypatch.setattr(minicpmo_4_5_omni, "init_vllm_registered_model", lambda **kwargs: _StageModel())
    monkeypatch.setattr(model_config, "patch_minicpmo_remote_config", lambda config: None)
    build_devices: list[torch.device] = []
    monkeypatch.setattr(
        MiniCPMO45OmniForConditionalGeneration,
        "_duplex_data_plane_helper",
        lambda self: build_devices.append(torch.get_default_device()),
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            multimodal_config=None,
            model_stage=model_stage,
            session_mode=session_mode,
        ),
    )

    # The loader constructs the model under the target-device context.
    with torch.device("meta"):
        MiniCPMO45OmniForConditionalGeneration(vllm_config=vllm_config)

    assert build_devices == [torch.device("cpu")] * expected_builds


@pytest.mark.parametrize(
    ("additional_config", "mrv2", "supported", "enabled"),
    [
        ({}, True, True, False),
        ({"duplex_dedicated_preparation": True, "_minicpmo_colocated_npu_duplex": False}, True, True, True),
        ({"duplex_dedicated_preparation": True}, False, True, False),
        ({"duplex_dedicated_preparation": True}, True, False, False),
    ],
)
def test_dedicated_npu_duplex_preparation(monkeypatch, additional_config, mrv2, supported, enabled):
    monkeypatch.setattr(minicpmo_4_5_omni.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(model_config, "supports_colocated_npu_duplex_preparation", lambda: supported)
    monkeypatch.setattr(model_config, "patch_minicpmo_remote_config", lambda config: None)
    monkeypatch.setattr(minicpmo_4_5_omni, "init_vllm_registered_model", lambda **kwargs: _StageModel())
    helper = SimpleNamespace(_vision_prefetch_workers=2, prefetch_vision_cpu=object())
    monkeypatch.setattr(MiniCPMO45OmniForConditionalGeneration, "_duplex_data_plane_helper", lambda self: helper)
    config = SimpleNamespace(
        additional_config=additional_config,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            multimodal_config=None,
            model_stage="llm",
            session_mode="duplex",
            use_v2_model_runner=mrv2,
        ),
    )
    model = MiniCPMO45OmniForConditionalGeneration(vllm_config=config)
    assert model._colocated_npu_duplex is enabled
    assert model.prepare_duplex_audio_before_kv_sizing() == 0
    if enabled:
        config.additional_config = {
            model_config.COLOCATED_NPU_DUPLEX_PLACEMENT_KEY: model_config.MiniCPMODuplexPlacement.COLOCATED_SINGLE_NPU,
        }
        config.model_config.enable_whisper_paged_kv = False
        disabled = MiniCPMO45OmniForConditionalGeneration(vllm_config=config)
        assert disabled._colocated_npu_duplex and disabled.prepare_duplex_audio_before_kv_sizing() == 0
        config.model_config.enable_whisper_paged_kv = True
        assert MiniCPMO45OmniForConditionalGeneration(vllm_config=config)._whisper_paged_kv
    config.additional_config = {"duplex_dedicated_preparation": 1}
    with pytest.raises(ValueError, match="duplex_dedicated_preparation"):
        MiniCPMO45OmniForConditionalGeneration(vllm_config=config)
    assert (getattr(model, "early_input_prefetch", None) is helper.prefetch_vision_cpu) is enabled
