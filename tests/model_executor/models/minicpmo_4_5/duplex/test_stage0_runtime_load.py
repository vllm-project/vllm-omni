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
@pytest.mark.parametrize("prefetch", [True, False])
def test_init_builds_duplex_runtime_only_for_duplex_thinker(
    monkeypatch: pytest.MonkeyPatch,
    model_stage: str,
    session_mode: str,
    expected_builds: int,
    prefetch: bool,
) -> None:
    monkeypatch.setattr(minicpmo_4_5_omni, "init_vllm_registered_model", lambda **kwargs: _StageModel())
    monkeypatch.setattr(model_config, "patch_minicpmo_remote_config", lambda config: None)
    build_devices: list[torch.device] = []
    helper = SimpleNamespace(vision_cpu_prefetch_enabled=prefetch, prefetch_vision_cpu=object())

    def build_helper(self):
        build_devices.append(torch.get_default_device())
        return helper

    monkeypatch.setattr(MiniCPMO45OmniForConditionalGeneration, "_duplex_data_plane_helper", build_helper)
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
        model = MiniCPMO45OmniForConditionalGeneration(vllm_config=vllm_config)

    assert build_devices == [torch.device("cpu")] * expected_builds
    expected_hook = helper.prefetch_vision_cpu if expected_builds and prefetch else None
    assert getattr(model, "early_input_prefetch", None) is expected_hook


@pytest.mark.parametrize(
    ("additional_config", "mrv2", "supported", "enabled"),
    [
        ({}, True, True, False),
        ({"duplex_dedicated_preparation": True}, True, True, True),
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
    config.additional_config = {"duplex_dedicated_preparation": 1}
    with pytest.raises(ValueError, match="duplex_dedicated_preparation"):
        MiniCPMO45OmniForConditionalGeneration(vllm_config=config)
    assert (getattr(model, "early_input_prefetch", None) is helper.prefetch_vision_cpu) is enabled


@torch.no_grad()
def test_kernel_weight_reload_invalidates_duplex_audio_caches() -> None:
    import numpy as np
    from vllm.model_executor.model_loader.reload.inplace import reload_weights_from_iterator

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
        MiniCPMO45Stage0DuplexRuntime,
        _MiniCPMO45Stage0SessionState,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioGraphEncoder

    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    thinker = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    model.thinker = thinker
    thinker.audio_projection_layer = torch.nn.Linear(1, 1, bias=False)
    thinker.audio_projection_layer.weight.fill_(1)
    graph = StreamingAudioGraphEncoder.__new__(StreamingAudioGraphEncoder)
    thinker._duplex_audio_cuda_graph_encoder = graph
    graph._silent_start = object()
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    model._minicpmo45_duplex_data_plane_helper = runtime
    encode_calls = 0

    def _encode_ref(samples):
        nonlocal encode_calls
        encode_calls += 1
        return torch.full((1, 2), float(thinker.audio_projection_layer.weight.item()))

    runtime.stage_model = model
    runtime.thinker = thinker
    runtime.processor = SimpleNamespace(process_audio=lambda refs: refs[0])
    thinker.get_audio_hidden_states = _encode_ref
    runtime._reference_embed_cache = {}
    runtime._ref_raw_embed_cache = {(8, b"raw-key"): torch.ones(1, 2)}
    samples = np.array([1.0, 2.0], dtype=np.float32)
    state = _MiniCPMO45Stage0SessionState(session_id="reload-test")
    first = runtime._default_reference_embeddings(samples, state)
    assert first is not None and torch.equal(first, torch.ones(1, 2))
    assert encode_calls == 1
    assert len(runtime._reference_embed_cache) == 1
    assert len(runtime._ref_raw_embed_cache) == 1

    # Kernel-format updates copy the tensors without calling either model's load_weights.
    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization=None), load_config=SimpleNamespace(), lora_config=None
    )
    reload_weights_from_iterator(
        config, model, [("thinker.audio_projection_layer.weight", torch.full((1, 1), 2.0))], is_checkpoint_format=False
    )
    assert thinker.audio_projection_layer.weight.item() == 2
    assert runtime._reference_embed_cache == {}
    assert runtime._ref_raw_embed_cache == {}
    assert graph._silent_start is None
    second = runtime._default_reference_embeddings(samples, state)
    assert second is not None and torch.equal(second, torch.full((1, 2), 2.0))
    assert encode_calls == 2
