# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Mel constants keep FP32 state independent of the caller's torch defaults."""

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_mel_caches_stay_fp32_when_first_built_under_bf16_default():
    from vllm_omni.model_executor.models.qwen3_tts import prompt_embeds_builder as builder

    builder._cached_mel_filter_bank.cache_clear()
    builder._cached_hann_window.cache_clear()
    default_dtype = torch.get_default_dtype()
    try:
        # Model loading runs under the model dtype; a first call there must not
        # cache BF16 constants that later FP32 requests multiply against.
        torch.set_default_dtype(torch.bfloat16)
        assert builder._cached_mel_filter_bank(24000, 1024, 128, 0, 12000).dtype == torch.float32
        assert builder._cached_hann_window(1024).dtype == torch.float32
    finally:
        torch.set_default_dtype(default_dtype)
    wav = torch.randn(1, 24000)
    mels = builder.mel_spectrogram(
        wav, n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000
    )
    assert mels.dtype == torch.float32 and mels.shape[1] == 128


def test_reference_encoder_loads_flat_mimi_checkpoint_and_encodes():
    from transformers import MimiConfig
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Encoder,
    )

    config = MimiConfig(
        hidden_size=16,
        num_filters=4,
        upsampling_ratios=[2, 2],
        upsample_groups=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        codebook_size=8,
        codebook_dim=8,
        vector_quantization_hidden_dimension=8,
        num_quantizers=4,
        sampling_rate=160,
        frame_rate=20,
    )
    config._attn_implementation = "eager"
    original_config = config.to_dict()
    encoder = Qwen3TTSTokenizerV2Encoder._from_config(config).eval()
    assert config.to_dict() == original_config
    assert encoder.config is not config
    # Mimi's SEANet lives directly under the model on the allowed flat
    # layout, and under MimiEncoderModel on the nested layout.
    seanet = getattr(encoder.encoder, "encoder_seanet", encoder.encoder)
    transformer = (
        encoder.encoder.encoder_transformer
        if hasattr(encoder.encoder, "encoder_seanet")
        else encoder.encoder_transformer
    )
    downsample = encoder.encoder.downsample if hasattr(encoder.encoder, "encoder_seanet") else encoder.downsample
    holder = torch.nn.Module()
    holder.encoder = encoder
    # These are the original speech_tokenizer/ checkpoint's namespaces,
    # including a persistent VQ buffer rather than only model parameters.
    weights = [
        (
            "encoder.encoder.layers.0.conv.weight",
            torch.full_like(seanet.layers[0].conv.weight, 0.125),
        ),
        ("encoder.encoder_transformer.layers.0.input_layernorm.weight", torch.full((16,), 0.75)),
        ("encoder.downsample.conv.weight", torch.full_like(downsample.conv.weight, 0.25)),
        ("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum", torch.ones(8, 8)),
    ]
    codebook = encoder.quantizer.semantic_residual_vector_quantizer.layers[0].codebook
    destinations = [
        seanet.layers[0].conv.weight,
        transformer.layers[0].input_layernorm.weight,
        downsample.conv.weight,
        codebook.embed_sum,
    ]
    storage = [tensor.data_ptr() for tensor in destinations]
    loaded = AutoWeightsLoader(holder).load_weights(weights)
    assert len(loaded) == len(weights)
    assert [tensor.data_ptr() for tensor in destinations] == storage
    for tensor, value in zip(destinations, (0.125, 0.75, 0.25, 1)):
        assert torch.all(tensor == value)
    assert encoder.decoder is None
    # Nested Mimi exposes decoder submodules as read-only compatibility
    # properties, while flat Mimi owns them as separate modules.
    assert not {"decoder", "decoder_transformer", "upsample"}.intersection(dict(encoder.named_children()))
    with torch.inference_mode():
        codes = encoder.encode(torch.zeros(1, 1, 160), num_quantizers=2, return_dict=True).audio_codes
    assert codes.shape == (1, 2, 20)
    assert torch.all((codes >= 0) & (codes < 8))


@pytest.mark.parametrize(
    "variant,stage,silence,cuda,load_format,needs_encoder",
    [
        ("custom_voice", 0, 0, True, "auto", False),
        ("base", 0, 0, True, "auto", True),
        ("voice_design", 0, 0, True, "auto", True),
        (None, 0, 0, True, "auto", True),
        ("custom_voice", 2, 0, True, "auto", True),
        ("custom_voice", 0, 2, True, "auto", True),
        ("custom_voice", 0, 0, False, "auto", True),
        ("custom_voice", 0, 0, True, "dummy", True),
    ],
)
def test_talker_reference_encoder_loading(mocker, variant, stage, silence, cuda, load_format, needs_encoder):
    from contextlib import nullcontext

    from vllm.config import CompilationConfig, DeviceConfig, LoadConfig, SchedulerConfig, VllmConfig

    from vllm_omni.config.model import OmniModelConfig
    from vllm_omni.model_executor.models.qwen3_tts import qwen3_tts_talker as module
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import PRECOMPUTED_TEXT_IDS_KEY
    from vllm_omni.platforms import current_omni_platform

    hf_config = module.Qwen3TTSConfig(
        tts_model_type=variant,
        tts_pad_token_id=0,
        tts_bos_token_id=1,
        tts_eos_token_id=2,
        talker_config={"hidden_size": 16, "text_hidden_size": 16, "text_vocab_size": 16, "codec_eos_token_id": 2150},
    )
    config = mocker.Mock(
        spec=VllmConfig,
        model_config=mocker.Mock(
            spec=OmniModelConfig,
            model="unused",
            hf_config=hf_config,
            stage_id=stage,
            silence_ban_frames=silence,
            revision=None,
            dtype=torch.bfloat16,
            stage_connector_config={},
            subtalker_sampling_params=None,
        ),
        load_config=LoadConfig(load_format=load_format),
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(),
        scheduler_config=mocker.Mock(spec=SchedulerConfig, max_num_seqs=1),
    )
    mocker.patch.object(current_omni_platform, "is_cuda", return_value=cuda)
    mocker.patch.object(module, "talker_first_audio_enabled", return_value=False)
    mocker.patch.object(module, "get_pp_group").return_value.is_last_rank = False
    mocker.patch.object(module, "Qwen3Model")
    mocker.patch.object(module, "ECAPATimeDelayNet")
    mocker.patch("vllm.config.vllm.set_current_vllm_config", return_value=nullcontext())
    predictor = mocker.patch.object(module, "Qwen3TTSTalkerCodePredictorForConditionalGenerationVLLM")
    predictor._stage_connector_extra_config.return_value = {}
    predictor.return_value.get_input_embeddings.return_value = []
    tokenizer_config = mocker.patch.object(module.Qwen3TTSTokenizerV2Config, "from_pretrained")
    extractor = mocker.patch.object(module.AutoFeatureExtractor, "from_pretrained")
    encoder = torch.nn.Linear(2, 2, bias=False)
    build = mocker.patch.object(module.Qwen3TTSTokenizerV2Encoder, "_from_config", return_value=encoder)
    loader = mocker.patch.object(module, "DefaultModelLoader")
    loader.return_value._get_weights_iterator.return_value = [("encoder.weight", torch.ones(2, 2))]

    talker = module.Qwen3TTSTalkerForConditionalGeneration(vllm_config=config)
    assert tokenizer_config.called == build.called == extractor.called == needs_encoder
    if load_format == "dummy":
        return
    silence_mask = mocker.patch.object(talker, "_init_silence_mask")
    talker.validate_weight_reload()
    loaded = talker.load_weights([])
    talker.process_weights_after_loading()
    silence_mask.assert_called_once_with()
    assert loader.called == needs_encoder
    assert ("encoder.weight" in loaded) == needs_encoder
    if needs_encoder:
        assert torch.all(encoder.weight == 1)
    else:
        assert talker.encoder is None
        talker.model.embed_input_ids = torch.nn.Embedding(8192, 16)
        talker.talker_config.spk_id = {"vivian": 5}
        prompt = {"text": ["hello"], PRECOMPUTED_TEXT_IDS_KEY: torch.arange(12).unsqueeze(0)}
        ids = torch.zeros(4, dtype=torch.long)
        _, embeds, updates = talker.preprocess(
            ids, None, task_type=["Base"], ref_audio=[[[0.0] * 1920, 24000]], ref_text=["hi"], **prompt
        )
        assert "Base checkpoint" in updates["request_error"]
        assert embeds.shape == (4, 16)
        _, embeds, updates = talker.preprocess(ids, None, task_type=["CustomVoice"], speaker=["vivian"], **prompt)
        assert "request_error" not in updates
        assert embeds.shape == (4, 16)
