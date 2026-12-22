# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchFeature, HYV3Config
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_omni.config.omni_config import VllmOmniARStageConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.model_executor.models.hy_simulmt import hy_simulmt
from vllm_omni.model_executor.models.hy_simulmt.hy_simulmt import HYV3SpeechForCausalLM
from vllm_omni.model_executor.models.hy_simulmt.processing import HySimulMTMultiModalProcessor
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_flat_config_and_pipeline():
    config = HYV3Config.from_dict(
        {
            "model_type": "hy_v3",
            "architectures": ["HYV3SpeechForCausalLM"],
            "audio_token_id": 120023,
            "audio_config": {"sample_rate": 16000, "max_samples": 480000},
        }
    )
    model_config = SimpleNamespace(hf_config=config)
    stt = HYV3SpeechForCausalLM.get_speech_to_text_config(model_config, "translate")
    assert stt.sample_rate == 16000
    assert stt.max_audio_clip_s == 30
    assert not stt.allow_audio_chunking
    pipeline = OMNI_PIPELINES["hy_simulmt"]
    assert config.architectures == list(pipeline.hf_architectures)
    (stage,) = pipeline.stages
    assert stage.final_output_type == "text"
    assert stage.requires_multimodal_data
    assert _derive_supported_tasks([VllmOmniARStageConfig(stage_pipeline_config=stage)]) == (
        "generate",
        "transcription",
    )


@pytest.mark.parametrize(
    ("frames", "offsets"), [(800, [0, 104]), (801, [0, 104, 105]), (3000, [0, 104, 208, 312, 390])]
)
def test_encoder_window_boundaries(frames, offsets):
    encoder = Qwen3OmniMoeAudioEncoder.__new__(Qwen3OmniMoeAudioEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.n_window = 50
    encoder.n_window_infer = 800
    encoder.conv2d1 = torch.nn.Conv2d(1, 1, 3)
    encoder.attn_backend = AttentionBackendEnum.TORCH_SDPA
    metadata = encoder.prepare_encoder_metadata([frames])
    assert metadata["cu_seqlens"].tolist() == offsets


@pytest.mark.parametrize(
    ("request_cls", "task", "source", "instruction"),
    [
        (TranslationRequest, "translate", "zh", "翻译成英文"),
        (TranscriptionRequest, "transcribe", "zh", "翻译成英文"),
        (TranscriptionRequest, "transcribe", "en", "翻译成中文"),
    ],
)
def test_batch_and_realtime_prompt_contract(monkeypatch, request_cls, task, source, instruction):
    assert "language" in request_cls.model_fields
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(audio_config={"sample_rate": 16000, "max_samples": 480000})
    )
    audio = np.zeros(16000, dtype=np.float32)

    def apply_template(messages, **kwargs):
        text, marker = messages[0]["content"]
        assert instruction in text["text"]
        assert text["text"].endswith("prior translation context")
        assert marker == {"type": "audio"}
        assert kwargs["add_generation_prompt"]
        return [120024, 120023, 120026]

    tokenizer = SimpleNamespace(apply_chat_template=apply_template)
    monkeypatch.setattr(hy_simulmt, "cached_tokenizer_from_config", lambda _: tokenizer)
    params = SpeechToTextParams(
        audio=audio,
        stt_config=HYV3SpeechForCausalLM.get_speech_to_text_config(model_config, task),
        model_config=model_config,
        task_type=task,
        language=source,
        request_prompt="prior translation context",
    )
    prompt = HYV3SpeechForCausalLM.get_generation_prompt(params)
    assert prompt["multi_modal_data"]["audio"] is audio
    assert prompt["prompt_token_ids"] == [120024, 120023, 120026]


@pytest.mark.parametrize(
    ("task", "lang", "samples", "error"),
    [
        ("translate", "en", 16000, "targets English"),
        ("transcribe", "", 16000, "requires source language"),
        ("transcribe", "fr", 16000, "requires source language"),
        ("transcribe", "en", 496000, "at most 30 seconds"),
    ],
)
def test_invalid_batch_request(task, lang, samples, error):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(audio_config={"sample_rate": 16000, "max_samples": 480000})
    )
    params = SpeechToTextParams(
        audio=np.zeros(samples, dtype=np.float32),
        stt_config=HYV3SpeechForCausalLM.get_speech_to_text_config(model_config, task),
        model_config=model_config,
        task_type=task,
        language=lang,
    )
    with pytest.raises(ValueError, match=error):
        HYV3SpeechForCausalLM.get_generation_prompt(params)


@pytest.mark.parametrize("chunks", [("<thi", "nk></think>Hello"), ("He", "llo")])
def test_stream_strips_only_leading_think_scaffolding(chunks):
    processor = HYV3SpeechForCausalLM.get_streaming_post_processor_cls()()
    assert processor.process_delta(chunks[0], False) + processor.process_delta(chunks[1], True) == "Hello"


def test_placeholder_span_crosses_first_window():
    config = SimpleNamespace(audio_token_id=120023, audio_config={"n_window": 50, "fsk_size": 2})
    processor = object.__new__(HySimulMTMultiModalProcessor)
    processor.info = SimpleNamespace(get_hf_config=lambda: config)
    inputs = BatchFeature({"audio_mel": [torch.zeros(128, 801)]})
    kwargs = MultiModalKwargsItems.from_hf_inputs(inputs, processor._get_mm_fields_config(inputs, {}))
    (update,) = processor._get_prompt_updates(MultiModalDataItems({}), {}, kwargs)
    assert update.target == [120023]
    assert update.replacement(0) == [120023] * 53


def test_weight_prefixes_route_to_their_checkpoint_owners():
    paths = [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "lm_head.weight",
        "audio_tower.speech_encoder.layers.0.self_attn.q_proj.weight",
        "audio_tower.speech_adapter.layers.4.weight",
    ]
    assert HYV3SpeechForCausalLM.hf_to_vllm_mapper.apply_list(paths) == [
        "language_model.model.layers.1.mlp.experts.0.gate_proj.weight",
        "language_model.lm_head.weight",
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        "audio_adapter.layers.4.weight",
    ]
