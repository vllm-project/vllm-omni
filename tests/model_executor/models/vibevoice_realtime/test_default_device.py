# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.vibevoice_realtime.vibevoice_realtime import (
    VibeVoiceRealtimeForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_load_failure_restores_default_device(monkeypatch):
    modules = {}
    for name in (
        "vibevoice.modular.configuration_vibevoice_streaming",
        "vibevoice.modular.modeling_vibevoice_streaming_inference",
        "vibevoice.modular.modular_vibevoice_text_tokenizer",
        "vibevoice.processor.vibevoice_streaming_processor",
        "vibevoice.processor.vibevoice_tokenizer_processor",
    ):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])

    class MissingConfig:
        @staticmethod
        def from_pretrained(model_path):
            raise FileNotFoundError(model_path)

    setattr(
        modules["vibevoice.modular.configuration_vibevoice_streaming"],
        "VibeVoiceStreamingConfig",
        MissingConfig,
    )
    setattr(
        modules["vibevoice.modular.modeling_vibevoice_streaming_inference"],
        "VibeVoiceStreamingForConditionalGenerationInference",
        type("Model", (), {}),
    )
    setattr(
        modules["vibevoice.modular.modular_vibevoice_text_tokenizer"],
        "VibeVoiceTextTokenizerFast",
        type("Tokenizer", (), {}),
    )
    setattr(
        modules["vibevoice.processor.vibevoice_streaming_processor"],
        "VibeVoiceStreamingProcessor",
        type("Processor", (), {}),
    )
    setattr(
        modules["vibevoice.processor.vibevoice_tokenizer_processor"],
        "VibeVoiceTokenizerProcessor",
        type("AudioProcessor", (), {}),
    )
    monkeypatch.delenv("VIBEVOICE_SOURCE", raising=False)
    download = {}

    def resolve_checkpoint(**kwargs):
        download.update(kwargs)
        return "/missing/checkpoint"

    monkeypatch.setattr(
        "vllm_omni.model_executor.models.vibevoice_realtime.vibevoice_realtime.download_weights_from_hf_specific",
        resolve_checkpoint,
    )
    config = SimpleNamespace(
        device_config=SimpleNamespace(device=torch.device("cpu")),
        model_config=SimpleNamespace(
            model="microsoft/VibeVoice-Realtime-0.5B",
            download_dir=None,
            revision="test-revision",
        ),
    )

    previous_device = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        with pytest.raises(FileNotFoundError, match="/missing/checkpoint"):
            VibeVoiceRealtimeForConditionalGeneration(vllm_config=config)
        assert download == {
            "model_name_or_path": "microsoft/VibeVoice-Realtime-0.5B",
            "cache_dir": None,
            "allow_patterns": ["config.json", "model.safetensors"],
            "revision": "test-revision",
            "require_all": True,
        }
        assert torch.empty(1).device.type == "meta"
    finally:
        torch.set_default_device(previous_device)


def test_voice_preset_rejects_arbitrary_paths(tmp_path, monkeypatch):
    model = object.__new__(VibeVoiceRealtimeForConditionalGeneration)
    model._voice_cache = {}
    model.voice_preset_dir = tmp_path / "presets"
    model.device = torch.device("cpu")
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"untrusted")
    model.voice_preset_dir.mkdir()
    (model.voice_preset_dir / "en-Carter_man.pt").write_bytes(b"preset")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})

    with pytest.raises(ValueError, match="preset name"):
        model._load_voice(str(outside))
    assert model._load_voice("en-Carter_man") == {}
