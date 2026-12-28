# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.model_executor.models.registry import (
    _VLLM_MODELS,
    _LazyRegisteredModel,
    _ModelRegistry,
    _resolve_module_name,
)

_OMNI_MODELS = {
    "Alpamayo2EdgePolicy": ("alpamayo2_edge", "alpamayo2_edge", "Alpamayo2EdgePolicyForConditionalGeneration"),
    "Alpamayo2SuperPolicy": ("alpamayo2_super", "alpamayo2_super", "Alpamayo2SuperPolicyForConditionalGeneration"),
    "Lfm3OmniForConditionalGeneration": ("lfm3_omni", "model", "Lfm3OmniForConditionalGeneration"),
    "Lfm3OmniCode2Wav": ("lfm3_omni", "code2wav", "Lfm3OmniCode2Wav"),
    "Lfm3AudioForConditionalGeneration": ("lfm3_audio", "model", "Lfm3AudioForConditionalGeneration"),
    "BreezeForConditionalGeneration": ("breeze_tts_2", "modeling_breeze", "BreezeForConditionalGeneration"),
    "BreezeCode2Wav": ("breeze_tts_2", "code2wav", "BreezeCode2Wav"),
    "Qwen2_5OmniForConditionalGeneration": (
        "qwen2_5_omni",
        "qwen2_5_omni",
        "Qwen2_5OmniForConditionalGeneration",
    ),
    "Qwen2_5OmniThinkerModel": (
        "qwen2_5_omni",
        "qwen2_5_omni_thinker",
        "Qwen2_5OmniThinkerForConditionalGeneration",
    ),
    "Qwen2_5OmniTalkerModel": (
        "qwen2_5_omni",
        "qwen2_5_omni_talker",
        "Qwen2_5OmniTalkerForConditionalGeneration",
    ),
    "Qwen2_5OmniToken2WavModel": (
        "qwen2_5_omni",
        "qwen2_5_omni_token2wav",
        "Qwen2_5OmniToken2WavForConditionalGenerationVLLM",
    ),
    "Qwen2_5OmniToken2WavDiTModel": (
        "qwen2_5_omni",
        "qwen2_5_omni_token2wav",
        "Qwen2_5OmniToken2WavModel",
    ),
    "Qwen2ForCausalLM_old": ("qwen2_5_omni", "qwen2_old", "Qwen2ForCausalLM"),  # need to discuss
    # Qwen3 Omni MoE models
    "Qwen3OmniMoeForConditionalGeneration": (
        "qwen3_omni",
        "qwen3_omni",
        "Qwen3OmniMoeForConditionalGeneration",
    ),
    "Qwen3OmniMoeThinkerForConditionalGeneration": (
        "qwen3_omni",
        "qwen3_omni_moe_thinker",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
    ),
    "Qwen3OmniMoeTalkerForConditionalGeneration": (
        "qwen3_omni",
        "qwen3_omni_moe_talker",
        "Qwen3OmniMoeTalkerForConditionalGeneration",
    ),
    "Qwen3OmniMoeCode2Wav": (
        "qwen3_omni",
        "qwen3_omni_code2wav",
        "Qwen3OmniMoeCode2Wav",
    ),
    # Step-Audio2 models
    "StepAudio2ForCausalLM": (
        "step_audio2",
        "step_audio2",
        "StepAudio2ForConditionalGeneration",
    ),
    "StepAudio2ForConditionalGeneration": (
        "step_audio2",
        "step_audio2",
        "StepAudio2ForConditionalGeneration",
    ),
    "StepAudio2ThinkerForConditionalGeneration": (
        "step_audio2",
        "step_audio2_thinker",
        "StepAudio2ThinkerForConditionalGeneration",
    ),
    "StepAudio2Token2WavModel": (
        "step_audio2",
        "step_audio2_token2wav",
        "StepAudio2Token2WavForConditionalGeneration",
    ),
    "StepAudio2Token2WavForConditionalGeneration": (
        "step_audio2",
        "step_audio2_token2wav",
        "StepAudio2Token2WavForConditionalGeneration",
    ),
    ## chatterbox
    "ChatterboxForConditionalGeneration": (
        "chatterbox",
        "chatterbox",
        "ChatterboxForConditionalGeneration",
    ),
    "CosyVoice3Model": (
        "cosyvoice3",
        "cosyvoice3",
        "CosyVoice3Model",
    ),
    "AuKForConditionalGeneration": (
        "auk",
        "auk",
        "AuKForConditionalGeneration",
    ),
    "NemotronDenseForCausalLM": (
        "audex",
        "audex_thinker",
        "NemotronDenseForCausalLM",
    ),
    "AudexCode2Wav": (
        "audex",
        "audex_code2wav",
        "AudexCode2Wav",
    ),
    "AudexXCodec1": (
        "audex",
        "audex_xcodec",
        "AudexXCodec1",
    ),
    "NemotronDenseAudexForConditionalGeneration": (
        "audex",
        "audex_omni",
        "NemotronDenseAudexForConditionalGeneration",
    ),
    "NemotronHAudexForConditionalGeneration": (
        "audex",
        "audex_omni",
        "NemotronHAudexForConditionalGeneration",
    ),
    "OmniVoiceModel": (
        "omnivoice",
        "omnivoice",
        "OmniVoiceModel",
    ),
    "MammothModa2Qwen2ForCausalLM": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2Qwen2ForCausalLM",
    ),
    "MammothModa2ARForConditionalGeneration": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2ARForConditionalGeneration",
    ),
    "MammothModa2Qwen3ARForConditionalGeneration": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2Qwen3ARForConditionalGeneration",
    ),
    "MammothModa2Qwen3ForCausalLM": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2Qwen3ForCausalLM",
    ),
    "MammothModa2ForConditionalGeneration": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2ForConditionalGeneration",
    ),
    "Mammothmoda2Model": (
        "mammoth_moda2",
        "mammoth_moda2",
        "MammothModa2ForConditionalGeneration",
    ),
    "Qwen3TTSForConditionalGeneration": (
        "qwen3_tts",
        "qwen3_tts_talker",
        "Qwen3TTSTalkerForConditionalGeneration",
    ),
    "Qwen3TTSTalkerForConditionalGeneration": (
        "qwen3_tts",
        "qwen3_tts_talker",
        "Qwen3TTSTalkerForConditionalGeneration",
    ),
    "Qwen3TTSCode2Wav": (
        "qwen3_tts",
        "qwen3_tts_code2wav",
        "Qwen3TTSCode2Wav",
    ),
    ## Confucius4-TTS
    "Confucius4TTSTalkerForConditionalGeneration": (
        "confucius4_tts",
        "confucius4_tts_talker",
        "Confucius4TTSTalkerForConditionalGeneration",
    ),
    "Confucius4TTSS2ADecoder": (
        "confucius4_tts",
        "confucius4_tts_decoder",
        "Confucius4TTSS2ADecoder",
    ),
    ## sophon_realtime (Sophon-Realtime-32B Tag / Flash: DuplexJev thinker -> streaming talker -> vocoder)
    "DuplexJevForConditionalGeneration": (
        "sophon_realtime",
        "thinker",
        "DuplexJevForConditionalGeneration",
    ),
    "DuplexJevVisionForConditionalGeneration": (
        "sophon_realtime",
        "thinker_vision",
        "DuplexJevVisionForConditionalGeneration",
    ),
    "SophonTagTalker": (
        "sophon_realtime",
        "talker_tag",
        "SophonTagTalker",
    ),
    "SophonFlashTalker": (
        "sophon_realtime",
        "talker_flash",
        "SophonFlashTalker",
    ),
    ## personaplex (Moshi finetune, full-duplex S2S; 2-stage audio->audio offline pipeline)
    # built by lead: personaplex_talker module + PersonaPlexTalkerForConditionalGeneration.
    "PersonaPlexTalkerForConditionalGeneration": (
        "personaplex",
        "personaplex_talker",
        "PersonaPlexTalkerForConditionalGeneration",
    ),
    "PersonaPlexCode2Wav": (
        "personaplex",
        "personaplex_code2wav",
        "PersonaPlexCode2Wav",
    ),
    "MagentaRT3ForConditionalGeneration": (
        "magenta_realtime_3",
        "mrt3",
        "MagentaRT3ForConditionalGeneration",
    ),
    ## nemotron_voicechat (NVIDIA-NemotronLabs-VoiceChat-11B, full-duplex S2S;
    ## 3-stage offline speech->speech pipeline: thinker/talker/code2wav)
    "NemotronVoiceChatThinkerForConditionalGeneration": (
        "nemotron_voicechat",
        "nemotron_voicechat_thinker",
        "NemotronVoiceChatThinkerForConditionalGeneration",
    ),
    "NemotronVoiceChatTalkerForConditionalGeneration": (
        "nemotron_voicechat",
        "nemotron_voicechat_talker",
        "NemotronVoiceChatTalkerForConditionalGeneration",
    ),
    "NemotronVoiceChatCode2Wav": (
        "nemotron_voicechat",
        "nemotron_voicechat_code2wav",
        "NemotronVoiceChatCode2Wav",
    ),
    ## higgs-audio v2
    "HiggsAudioV2ForConditionalGeneration": (
        "higgs_audio_v2",
        "higgs_audio_v2_talker",
        "HiggsAudioV2TalkerForConditionalGeneration",
    ),
    "HiggsAudioV2TalkerForConditionalGeneration": (
        "higgs_audio_v2",
        "higgs_audio_v2_talker",
        "HiggsAudioV2TalkerForConditionalGeneration",
    ),
    "HiggsAudioV2Code2WavForConditionalGeneration": (
        "higgs_audio_v2",
        "higgs_audio_v2_code2wav",
        "HiggsAudioV2Code2WavForConditionalGeneration",
    ),
    ## higgs-audio v3
    "HiggsMultimodalQwen3ForConditionalGeneration": (
        "higgs_audio_v3",
        "higgs_audio_v3_talker",
        "HiggsAudioV3TalkerForConditionalGeneration",
    ),
    "HiggsAudioV3TalkerForConditionalGeneration": (
        "higgs_audio_v3",
        "higgs_audio_v3_talker",
        "HiggsAudioV3TalkerForConditionalGeneration",
    ),
    "HiggsAudioV3Code2WavForConditionalGeneration": (
        "higgs_audio_v3",
        "higgs_audio_v3_code2wav",
        "HiggsAudioV3Code2WavForConditionalGeneration",
    ),
    ## mimo_audio
    "MiMoAudioModel": (
        "mimo_audio",
        "mimo_audio",
        "MiMoAudioForConditionalGeneration",
    ),
    "MiMoV2ASRForCausalLM": (
        "mimo_audio",
        "mimo_audio",
        "MiMoAudioForConditionalGeneration",
    ),
    "MiMoAudioLLMModel": (
        "mimo_audio",
        "mimo_audio_llm",
        "MiMoAudioLLMForConditionalGeneration",
    ),
    "MiMoAudioToken2WavModel": (
        "mimo_audio",
        "mimo_audio_code2wav",
        "MiMoAudioToken2WavForConditionalGenerationVLLM",
    ),
    ## ming-tts
    "MingTTSForConditionalGeneration": (
        "ming_tts",
        "ming_tts",
        "MingTTSForConditionalGeneration",
    ),
    "MingLLMModel": (
        "ming_tts",
        "ming_tts_llm",
        "MingLLMModel",
    ),
    "MingAudioVAEModel": (
        "ming_tts",
        "ming_tts_audio_vae",
        "MingAudioVAEModel",
    ),
    ## Ming3 audio
    "BailingMoeV3AudioForConditionalGeneration": (
        "ming3_audio",
        "ming3_audio",
        "BailingMoeV3AudioForConditionalGeneration",
    ),
    "BailingTalker2": (
        "ming_flash_omni",
        "ming_flash_omni_talker",
        "MingFlashOmniTalkerForConditionalGeneration",
    ),
    ## Ming-3.0-TTS
    # Architecture retained in the public HF checkpoint's config.json.
    "LingV3TTSForConditionalGeneration": (
        "ming3_tts",
        "ming3_tts",
        "Ming3TTSForConditionalGeneration",
    ),
    "Ming3TTSForConditionalGeneration": (
        "ming3_tts",
        "ming3_tts",
        "Ming3TTSForConditionalGeneration",
    ),
    "Ming3TTSLLMModel": (
        "ming3_tts",
        "ming3_tts_llm",
        "Ming3TTSLLMModel",
    ),
    "Ming3TTSAudioVAEModel": (
        "ming3_tts",
        "ming3_tts_audio_vae",
        "Ming3TTSAudioVAEModel",
    ),
    ## glm_image
    "GlmImageForConditionalGeneration": (
        "glm_image",
        "glm_image_ar",
        "GlmImageForConditionalGeneration",
    ),
    ## glm_tts
    "GLMTTSForConditionalGeneration": (
        "glm_tts",
        "glm_tts",
        "GLMTTSForConditionalGeneration",
    ),
    "OmniBagelForConditionalGeneration": (
        "bagel",
        "bagel",
        "OmniBagelForConditionalGeneration",
    ),
    "HunyuanImage3ForCausalMM": (
        "hunyuan_image3",
        "hunyuan_image3",
        "HunyuanImage3ForConditionalGeneration",
    ),
    ## fish_omni (Fish Audio Drama 3)
    "FishOmniForConditionalGeneration": (
        "fish_omni",
        "fish_omni_model",
        "FishOmniForConditionalGeneration",
    ),
    ## fish_realtime (Fish Audio Realtime1-Mini Thinker & ATD)
    "FishOmniModel": (
        "fish_realtime",
        "thinker",
        "FishRealtimeThinkerForConditionalGeneration",
    ),
    "FishRealtimeThinkerMTP": (
        "fish_realtime",
        "thinker",
        "FishRealtimeThinkerMTP",
    ),
    "FishAtdForConditionalGeneration": (
        "fish_realtime",
        "atd",
        "FishAtdForConditionalGeneration",
    ),
    ## fish_speech (Fish Speech S2 Pro)
    "FishSpeechSlowARForConditionalGeneration": (
        "fish_speech",
        "fish_speech_slow_ar",
        "FishSpeechSlowARForConditionalGeneration",
    ),
    "FishSpeechDACDecoder": (
        "fish_speech",
        "fish_speech_dac_decoder",
        "FishSpeechDACDecoder",
    ),
    ## Gepard-1.0 (nineninesix) — single-stage native-AR FSQ/NanoCodec TTS
    "GepardTalkerForConditionalGeneration": (
        "gepard",
        "gepard_talker",
        "GepardTalkerForConditionalGeneration",
    ),
    ## Haru-4B (higurashi-ai) — full-duplex S2S, one AR stage with in-step audio hooks
    "HaruForConditionalGeneration": (
        "haru",
        "haru",
        "HaruForConditionalGeneration",
    ),
    ## audio8_tts (Audio8 TTS Preview 0.6B)
    "Audio8TTSSlowARForConditionalGeneration": (
        "audio8_tts",
        "audio8_tts_slow_ar",
        "Audio8TTSSlowARForConditionalGeneration",
    ),
    "Audio8TTSCodecDecoder": (
        "audio8_tts",
        "audio8_tts_codec_decoder",
        "Audio8TTSCodecDecoder",
    ),
    ## VibeVoice
    "VibeVoiceForConditionalGeneration": (
        "vibevoice",
        "vibevoice",
        "VibeVoiceForConditionalGeneration",
    ),
    "PhononTalkerForConditionalGeneration": ("phonon", "phonon_talker", "PhononTalkerForConditionalGeneration"),
    ## VoxCPM2
    "VoxCPM2TalkerForConditionalGeneration": (
        "voxcpm2",
        "voxcpm2_talker",
        "VoxCPM2TalkerForConditionalGeneration",
    ),
    ## Voxtral TTS
    "VoxtralTTSForConditionalGeneration": (
        "voxtral_tts",
        "voxtral_tts",
        "VoxtralTTSForConditionalGeneration",
    ),
    "VoxtralTTSAudioGeneration": (
        "voxtral_tts",
        "voxtral_tts_audio_generation",
        "VoxtralTTSAudioGenerationForConditionalGeneration",
    ),
    "VoxtralTTSAudioTokenizer": ("voxtral_tts", "voxtral_tts_audio_tokenizer", "VoxtralTTSAudioTokenizer"),
    ## covo_audio
    "CovoAudioForCausalLM": (
        "covo_audio",
        "covo_audio",
        "CovoAudioForConditionalGeneration",
    ),
    "CovoAudioForConditionalGeneration": (
        "covo_audio",
        "covo_audio",
        "CovoAudioForConditionalGeneration",
    ),
    "CovoAudioModel": (
        "covo_audio",
        "covo_audio",
        "CovoAudioForConditionalGeneration",
    ),
    "CovoAudioLLMModel": (
        "covo_audio",
        "covo_audio_llm",
        "CovoAudioLLMForConditionalGeneration",
    ),
    "CovoAudioCode2WavModel": (
        "covo_audio",
        "covo_audio_code2wav",
        "CovoAudioCode2WavForConditionalGeneration",
    ),
    ## MOSS-TTS-Nano
    "MossTTSNanoForCausalLM": (
        "moss_tts_nano",
        "modeling_moss_tts_nano",
        "MossTTSNanoForGeneration",
    ),
    ## Miso TTS (MisoLabs/MisoTTS, Sesame-style CSM + Mimi)
    "MisoTTSTalkerForConditionalGeneration": (
        "miso_tts",
        "miso_tts_talker",
        "MisoTTSTalkerForConditionalGeneration",
    ),
    "MisoTTSMimiDecoder": (
        "miso_tts",
        "miso_tts_mimi",
        "MisoTTSMimiDecoder",
    ),
    "MisoTTSForCausalLM": (
        "miso_tts",
        "miso_tts_talker",
        "MisoTTSTalkerForConditionalGeneration",
    ),
    ## MOSS-TTS (full variants: Delay + Realtime)
    # MossTTSDelayModel: MOSS-TTS (8B), MOSS-TTSD (8B), MOSS-SoundEffect (8B), MOSS-VoiceGenerator (1.7B)
    "MossTTSDelayModel": (
        "moss_tts",
        "modeling_moss_tts_talker",
        "MossTTSDelayTalkerForGeneration",
    ),
    # MossTTSRealtime: MOSS-TTS-Realtime (1.7B)
    "MossTTSRealtime": (
        "moss_tts",
        "modeling_moss_tts_talker",
        "MossTTSRealtimeTalkerForGeneration",
    ),
    # MossTTSLocalModel: MOSS-TTS-Local-Transformer-v1.5
    "MossTTSLocalModel": (
        "moss_tts",
        "modeling_moss_tts_talker",
        "MossTTSLocalTalkerForGeneration",
    ),
    # Stage-1 codec decoder (shared by all 5 variants)
    "MossTTSCodecDecoder": (
        "moss_tts",
        "modeling_moss_tts_codec",
        "MossTTSCodecDecoder",
    ),
    ## IndexTTS2
    "IndexTTS2TalkerForConditionalGeneration": (
        "indextts2",
        "indextts2_talker",
        "IndexTTS2TalkerForConditionalGeneration",
    ),
    "IndexTTS2S2MelDecoder": (
        "indextts2",
        "indextts2_s2mel_decoder",
        "IndexTTS2S2MelDecoder",
    ),
    ## IndexTTS 2.5 (shared implementations, versioned HF config)
    "IndexTTS25TalkerForConditionalGeneration": (
        "indextts2",
        "indextts2_talker",
        "IndexTTS2TalkerForConditionalGeneration",
    ),
    "IndexTTS25S2MelDecoder": (
        "indextts2",
        "indextts2_s2mel_decoder",
        "IndexTTS2S2MelDecoder",
    ),
    ## Ming-flash-omni-2.0
    "MingFlashOmniForConditionalGeneration": (
        "ming_flash_omni",
        "ming_flash_omni",
        "MingFlashOmniForConditionalGeneration",
    ),
    "MingFlashOmniThinkerForConditionalGeneration": (
        "ming_flash_omni",
        "ming_flash_omni_thinker",
        "MingFlashOmniThinkerForConditionalGeneration",
    ),
    "MingImageForConditionalGeneration": (
        "ming_image",
        "model",
        "MingImageForConditionalGeneration",
    ),
    "MingFlashOmniTalkerForConditionalGeneration": (
        "ming_flash_omni",
        "ming_flash_omni_talker",
        "MingFlashOmniTalkerForConditionalGeneration",
    ),
    # Alias: HF repo currently ships this architecture name in config.json
    "BailingMM2NativeForConditionalGeneration": (
        "ming_flash_omni",
        "ming_flash_omni",
        "MingFlashOmniForConditionalGeneration",
    ),
    "MiniCPMO55Code2Wav": ("minicpmo_5_5", "code2wav", "MiniCPMO55Code2Wav"),
    "MiniCPMO55OmniForConditionalGeneration": (
        "minicpmo_5_5",
        "thinker",
        "MiniCPMO55OmniForConditionalGeneration",
    ),
    # MiniCPM-o 4.5 Omni models
    "MiniCPMO45OmniForConditionalGeneration": (
        "minicpmo_4_5",
        "minicpmo_4_5_omni",
        "MiniCPMO45OmniForConditionalGeneration",
    ),
    "MiniCPMO45OmniLLMForConditionalGeneration": (
        "minicpmo_4_5",
        "minicpmo_4_5_omni_llm",
        "MiniCPMO45OmniLLMForConditionalGeneration",
    ),
    "MiniCPMO45OmniTTSForConditionalGeneration": (
        "minicpmo_4_5",
        "minicpmo_4_5_omni_tts",
        "MiniCPMO45OmniTTSForConditionalGeneration",
    ),
    "MiniCPMO45Code2Wav": (
        "minicpmo_4_5",
        "minicpmo_4_5_code2wav",
        "MiniCPMO45Code2Wav",
    ),
    "AuraQwen3VLForConditionalGeneration": (
        "aura_omni",
        "qwen3_vl",
        "AuraQwen3VLForConditionalGeneration",
    ),
    "AuraQwen3_5ForConditionalGeneration": (
        "aura_omni",
        "qwen3_5",
        "AuraQwen3_5ForConditionalGeneration",
    ),
    ## Response-judge stage models
    "ResponseJudgeQwen3ForCausalLM": (
        "response_judge",
        "qwen3",
        "ResponseJudgeQwen3ForCausalLM",
    ),
    "LayaDecisionModel": (
        "response_judge",
        "laya",
        "LayaDecisionModel",
    ),
    "MiniMaxH3Encoder": (
        "minimax_h3",
        "encoder",
        "MiniMaxH3Encoder",
    ),
    "MiniMaxH3StandaloneEncoder": (
        "minimax_h3",
        "encoder",
        "MiniMaxH3StandaloneEncoder",
    ),
    ## MiniMax-Music3 (text-to-music; AR talker -> flow-matching acoustic decoder)
    "MiniMaxMusic3TalkerForConditionalGeneration": (
        "minimax_music3",
        "talker",
        "MiniMaxMusic3TalkerForConditionalGeneration",
    ),
    "MiniMaxMusic3AcousticForConditionalGeneration": (
        "minimax_music3",
        "acoustic",
        "MiniMaxMusic3AcousticForConditionalGeneration",
    ),
    ## YuE2-3B (text-to-music; single-stage native-AR with terminal NAR/VAE)
    "Yue2ForCausalLM": (
        "yue2",
        "runtime",
        "Yue2ForCausalLM",
    ),
    ## ACE-Music-V1-Flash (text-to-music; looped Qwen3.5 AR -> 2B DiT + 48 kHz SpecDecoder)
    "AceMusicFlashARForConditionalGeneration": (
        "ace_music_flash",
        "loop_lm",
        "AceMusicFlashARForConditionalGeneration",
    ),
    "AceMusicFlashAcousticForConditionalGeneration": (
        "ace_music_flash",
        "acoustic",
        "AceMusicFlashAcousticForConditionalGeneration",
    ),
}


_VLLM_OMNI_MODELS = {
    **_VLLM_MODELS,
    **_OMNI_MODELS,
}

OmniModelRegistry = _ModelRegistry(
    {
        **{
            model_arch: _LazyRegisteredModel(
                module_name=_resolve_module_name(mod_relname),
                class_name=cls_name,
            )
            for model_arch, (mod_relname, cls_name) in _VLLM_MODELS.items()
        },
        **{
            model_arch: _LazyRegisteredModel(
                module_name=f"vllm_omni.model_executor.models.{mod_folder}.{mod_relname}",
                class_name=cls_name,
            )
            for model_arch, (mod_folder, mod_relname, cls_name) in _OMNI_MODELS.items()
        },
    }
)
