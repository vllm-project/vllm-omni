# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Custom model configs that cannot be expressed via HuggingFace Transformers alone,
following the same pattern as vllm.transformers_utils.configs.
"""

from __future__ import annotations

import importlib

_CLASS_TO_MODULE: dict[str, str] = {
    "RealtimeVenusOmniConfig": "vllm_omni.transformers_utils.configs.realtime_venus",
    "Audio8TTSConfig": "vllm_omni.transformers_utils.configs.audio8_tts",
    "Audio8TTSSlowARConfig": "vllm_omni.transformers_utils.configs.audio8_tts",
    "Audio8TTSFastARConfig": "vllm_omni.transformers_utils.configs.audio8_tts",
    "HiggsAudioV3Config": "vllm_omni.transformers_utils.configs.higgs_audio_v3",
    "Mammothmoda2Config": "vllm_omni.transformers_utils.configs.mammoth_moda2",
    "Mammothmoda2Qwen2_5_VLConfig": "vllm_omni.transformers_utils.configs.mammoth_moda2",
    "Mammothmoda2Qwen2_5_VLTextConfig": "vllm_omni.transformers_utils.configs.mammoth_moda2",
    "Mammothmoda2Qwen2_5_VLVisionConfig": "vllm_omni.transformers_utils.configs.mammoth_moda2",
    "FishAtdConfig": "vllm_omni.transformers_utils.configs.fish_atd",
    "FishOmniConfig": "vllm_omni.transformers_utils.configs.fish_omni",
    "FishSpeechConfig": "vllm_omni.transformers_utils.configs.fish_speech",
    "FishSpeechSlowARConfig": "vllm_omni.transformers_utils.configs.fish_speech",
    "FishSpeechFastARConfig": "vllm_omni.transformers_utils.configs.fish_speech",
    "GLMTTSConfig": "vllm_omni.transformers_utils.configs.glm_tts",
    "HaruConfig": "vllm_omni.transformers_utils.configs.haru",
    "VibeVoiceConfig": "vllm_omni.transformers_utils.configs.vibevoice",
    "VibeVoiceDiffusionHeadConfig": "vllm_omni.transformers_utils.configs.vibevoice",
    "VoxCPM2Config": "vllm_omni.transformers_utils.configs.voxcpm2",
    "VoxtralTTSConfig": "vllm_omni.transformers_utils.configs.voxtral_tts",
    "CosyVoice3Config": "vllm_omni.transformers_utils.configs.cosyvoice3",
    "Confucius4Config": "vllm_omni.transformers_utils.configs.confucius4_tts",
    "Confucius4TTSConfig": "vllm_omni.transformers_utils.configs.confucius4_tts",
    "MiniMaxMusic3Config": "vllm_omni.transformers_utils.configs.minimax_music3",
    "Yue2Config": "vllm_omni.transformers_utils.configs.yue2",
    "OmniVoiceConfig": "vllm_omni.transformers_utils.configs.omnivoice",
    "BailingMoeV2Config": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "BailingMM2Config": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "MingImageGenConfig": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "MingFlashOmniConfig": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "Qwen3VLMoeVisionConfig": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "BailingMoeV3AudioConfig": "vllm_omni.transformers_utils.configs.ming3_audio",
    "BailingMoeV3AudioEncoderConfig": "vllm_omni.transformers_utils.configs.ming3_audio",
    "BailingMoeV3TextConfig": "vllm_omni.transformers_utils.configs.ming3_audio",
    "WhisperEncoderConfig": "vllm_omni.transformers_utils.configs.ming_flash_omni",
    "MisoTTSConfig": "vllm_omni.transformers_utils.configs.miso_tts",
    "AuKConfig": "vllm_omni.transformers_utils.configs.auk",
    "SenseNovaU1Config": "vllm_omni.transformers_utils.configs.sensenova_u1",
    "SophonRealtimeConfig": "vllm_omni.transformers_utils.configs.sophon_realtime",
    "Qwen3ASREncoderConfig": "vllm_omni.transformers_utils.configs.sophon_realtime",
    "SenseNovaU1MoELLMConfig": "vllm_omni.transformers_utils.configs.sensenova_u1",
    "ChatterboxConfig": "vllm_omni.transformers_utils.configs.chatterbox",
    "MagentaRealtime3Config": "vllm_omni.transformers_utils.configs.magenta_realtime_3",
}

__all__ = [
    "Audio8TTSConfig",
    "AuKConfig",
    "Audio8TTSFastARConfig",
    "Audio8TTSSlowARConfig",
    "HiggsAudioV3Config",
    "Mammothmoda2Config",
    "Mammothmoda2Qwen2_5_VLConfig",
    "Mammothmoda2Qwen2_5_VLTextConfig",
    "Mammothmoda2Qwen2_5_VLVisionConfig",
    "FishAtdConfig",
    "FishOmniConfig",
    "FishSpeechConfig",
    "FishSpeechSlowARConfig",
    "FishSpeechFastARConfig",
    "GLMTTSConfig",
    "HaruConfig",
    "VibeVoiceConfig",
    "VibeVoiceDiffusionHeadConfig",
    "VoxCPM2Config",
    "VoxtralTTSConfig",
    "CosyVoice3Config",
    "Confucius4Config",
    "Confucius4TTSConfig",
    "MiniMaxMusic3Config",
    "Yue2Config",
    "OmniVoiceConfig",
    "BailingMoeV2Config",
    "BailingMM2Config",
    "MingImageGenConfig",
    "MingFlashOmniConfig",
    "Qwen3VLMoeVisionConfig",
    "BailingMoeV3AudioConfig",
    "BailingMoeV3AudioEncoderConfig",
    "BailingMoeV3TextConfig",
    "WhisperEncoderConfig",
    "MisoTTSConfig",
    "SenseNovaU1Config",
    "SenseNovaU1MoELLMConfig",
    "ChatterboxConfig",
    "MagentaRealtime3Config",
    "SophonRealtimeConfig",
    "Qwen3ASREncoderConfig",
]


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'vllm_omni.transformers_utils.configs' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))


# Eagerly import all config modules so their AutoConfig.register() side-effects
# run as soon as `vllm_omni.transformers_utils.configs` is imported.
# vLLM added its own LFM3 config classes: `lfm3_audio` in 0.34 and `lfm3_omni`
# in 0.35. In an Omni process the LFM3-Audio and LFM3-Omni architectures
# resolve to the Omni models, which build their layers from the checkpoint's
# modeling code and need the checkpoint's config classes, so vLLM's entries
# are never the right ones here. This runs at import because the first
# `get_config` call (pipeline resolution) comes before any model-load hook and
# registers the class with AutoConfig for the rest of the process.
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402

from vllm_omni.transformers_utils.configs import audio8_tts as _audio8_tts  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import auk as _auk  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import chatterbox as _chatterbox  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import confucius4_tts as _confucius4_tts  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import cosyvoice3 as _cosyvoice3  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import fish_atd as _fish_atd  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import fish_omni as _fish_omni  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import fish_speech as _fish_speech  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import glm_tts as _glm_tts  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import haru as _haru  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import higgs_audio_v3 as _higgs_audio_v3  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import magenta_realtime_3 as _magenta_realtime_3  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import mammoth_moda2 as _mammoth_moda2  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import ming3_audio as _ming3_audio  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import ming_flash_omni as _ming_flash_omni  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import minimax_music3 as _minimax_music3  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import miso_tts as _miso_tts  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import omnivoice as _omnivoice  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import phonon as _phonon  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import realtime_venus as _realtime_venus  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import sensenova_u1 as _sensenova_u1  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import sophon_realtime as _sophon_realtime  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import vibevoice as _vibevoice  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import voxcpm2 as _voxcpm2  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import voxtral_tts as _voxtral_tts  # noqa: F401, E402
from vllm_omni.transformers_utils.configs import yue2 as _yue2  # noqa: F401, E402

for _model_type in ("lfm3_audio", "lfm3_omni"):
    _CONFIG_REGISTRY.pop(_model_type, None)
