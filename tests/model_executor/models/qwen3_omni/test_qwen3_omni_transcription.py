# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.model_executor.models.interfaces import supports_transcription

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("model", [Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeThinkerForConditionalGeneration])
def test_native_transcription_uses_processor_audio_limits_and_language_prompt(model, mocker):
    processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(chunk_length=30, sampling_rate=16000),
        apply_chat_template=mocker.Mock(return_value="rendered audio prompt"),
    )
    load = mocker.patch(
        "vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker.cached_processor_from_config",
        return_value=processor,
    )
    assert supports_transcription(model)
    config = object()
    speech = model.get_speech_to_text_config(config, "transcribe")
    assert (speech.max_audio_clip_s, speech.sample_rate) == (30, 16000)
    audio = np.arange(160, dtype=np.float32) / 160
    prompt = model.get_generation_prompt(
        SpeechToTextParams(
            audio=audio,
            stt_config=speech,
            model_config=config,
            task_type="transcribe",
            language="de",
            request_prompt="Names: Anna",
        )
    )
    load.assert_called_with(config, processor_cls=Qwen3OmniMoeProcessor)
    assert prompt["prompt"] == "rendered audio prompt"
    (message,) = processor.apply_chat_template.call_args.args[0]
    assert processor.apply_chat_template.call_args.kwargs == {"tokenize": False, "add_generation_prompt": True}
    assert message["role"] == "user"
    assert "<|audio_start|><|audio_pad|><|audio_end|>" in message["content"]
    assert "Transcribe this audio into German" in message["content"]
    assert "Names: Anna" in message["content"]
    samples, rate = prompt["multi_modal_data"]["audio"]
    np.testing.assert_array_equal(samples, audio)
    assert rate == 16000
    assert model.post_process_output("recognized", config) == "recognized"
    assert {"ja", "zh"} <= model.no_space_languages
