# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchFeature, HYV3Config
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed import parallel_state
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems

from vllm_omni.config.omni_config import VllmOmniARStageConfig
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.model_executor.models.hy_simulmt import hy_simulmt
from vllm_omni.model_executor.models.hy_simulmt.hy_simulmt import HYV3SpeechForCausalLM
from vllm_omni.model_executor.models.hy_simulmt.processing import HySimulMTMultiModalProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def checkpoint_config():
    return HYV3Config.from_dict(
        {
            "model_type": "hy_v3",
            "architectures": ["HYV3SpeechForCausalLM"],
            "audio_token_id": 120023,
            "audio_config": {
                "num_mel_bins": 128,
                "max_source_positions": 1500,
                "n_window": 50,
                "n_window_infer": 800,
                "conv_chunksize": 500,
                "sample_rate": 16000,
                "hop_length": 160,
                "max_samples": 480000,
                "fsk_size": 2,
                "attn_implementation": "sdpa",
                "encoder_layers": 0,
                "encoder_attention_heads": 2,
                "d_model": 32,
                "downsample_hidden_size": 8,
                "output_dim": 32,
                "encoder_dim": 32,
                "llm_dim": 32,
            },
        }
    )


def test_flat_config_and_pipeline(tmp_path, checkpoint_config):
    checkpoint_config.save_pretrained(tmp_path)
    model_config = SimpleNamespace(hf_config=checkpoint_config)
    stt = HYV3SpeechForCausalLM.get_speech_to_text_config(model_config, "translate")
    assert stt.sample_rate == 16000
    assert stt.max_audio_clip_s == 30
    assert not stt.allow_audio_chunking

    resolved = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=False,
        deploy_config_path=None,
        cli_overrides=None,
        stage_overrides=None,
        strategy_config_path=None,
    )
    assert resolved.pipeline_config.model_type == "hy_simulmt"
    assert Path(resolved.config_path).name == "hy_simulmt.yaml"
    (stage,) = resolved.stage_configs
    assert isinstance(stage, VllmOmniARStageConfig)
    assert stage.model_config.model_arch == "HYV3SpeechForCausalLM"
    assert stage.final_output_type == "text"
    assert stage.requires_multimodal_data
    assert stage.model_config.limit_mm_per_prompt == {"audio": 1}
    assert stage.model_config.default_sampling_params["temperature"] == 0.0
    assert stage.model_config.default_sampling_params["max_tokens"] == 64
    assert _derive_supported_tasks(resolved.stage_configs) == ("generate", "transcription")


@pytest.fixture
def speech_model(checkpoint_config, monkeypatch):
    decoder = torch.nn.Identity()
    decoder.make_empty_intermediate_tensors = None
    monkeypatch.setattr(hy_simulmt, "HYV3ForCausalLM", lambda **_: decoder)
    monkeypatch.setattr(HYV3SpeechForCausalLM, "_mark_tower_model", lambda *_: nullcontext())
    monkeypatch.setattr(HYV3SpeechForCausalLM, "_mark_language_model", lambda *_: nullcontext())
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    vllm_config = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(hf_config=checkpoint_config),
        with_hf_config=lambda _, **kwargs: None,
    )
    with set_current_vllm_config(VllmConfig()):
        return HYV3SpeechForCausalLM(vllm_config=vllm_config)


@pytest.mark.parametrize(
    ("frames", "offsets"), [(800, [0, 104]), (801, [0, 104, 105]), (3000, [0, 104, 208, 312, 390])]
)
def test_encoder_window_boundaries(speech_model, frames, offsets):
    audio_encoder = speech_model.audio_encoder
    assert audio_encoder.n_window_infer == 800
    metadata = audio_encoder.prepare_encoder_metadata([frames])
    assert metadata["cu_seqlens"].tolist() == offsets


def test_embed_multimodal_preserves_frame_order(speech_model, monkeypatch):
    encoded = torch.arange(96, dtype=torch.float32).reshape(3, 32)
    monkeypatch.setattr(speech_model.audio_encoder, "forward_with_encoder_metadata", lambda *_: encoded)
    monkeypatch.setattr(speech_model.audio_adapter, "forward", lambda frames: frames[::2])
    (embedding,) = speech_model.embed_multimodal(audio_mel=[torch.zeros(128, 17)])
    torch.testing.assert_close(embedding, encoded[[0, 2]])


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
def test_output_strips_only_leading_think_scaffolding(chunks):
    assert HYV3SpeechForCausalLM.post_process_output("".join(chunks)) == "Hello"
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
