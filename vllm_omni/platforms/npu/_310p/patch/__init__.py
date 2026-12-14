# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Apply 310P patches."""

from __future__ import annotations

_WORKER_PATCHED = False
_MINICPMO_ARCHES = frozenset(
    {
        "MiniCPMO",
        "MiniCPMO45OmniForConditionalGeneration",
        "MiniCPMO45OmniLLMForConditionalGeneration",
        "MiniCPMO45OmniTTSForConditionalGeneration",
        "MiniCPMO45Code2Wav",
    }
)
_QWEN3_TTS_TALKER_ARCH = "Qwen3TTSTalkerForConditionalGeneration"
_QWEN3_TTS_CODE2WAV_ARCH = "Qwen3TTSCode2Wav"


def apply_patches() -> None:
    global _WORKER_PATCHED

    if _WORKER_PATCHED:
        return

    from vllm_omni.platforms.npu._310p.patch.worker import apply_patch

    apply_patch()
    _WORKER_PATCHED = True


def _declared_arches(model_config) -> tuple[str, ...]:
    """Architectures the stage may resolve to, pipeline override first."""
    arches: list[str] = []
    model_arch = getattr(model_config, "model_arch", None)
    if model_arch:
        arches.append(model_arch)
    hf_config = getattr(model_config, "hf_config", None)
    for arch in getattr(hf_config, "architectures", None) or ():
        if arch not in arches:
            arches.append(arch)
    return tuple(arches)


def apply_model_patches(model_config) -> None:
    model_arches = _declared_arches(model_config)
    if _MINICPMO_ARCHES.intersection(model_arches):
        from vllm_omni.platforms.npu._310p.patch.minicpmo_4_5 import (
            apply_minicpmo_4_5_patches,
        )

        apply_minicpmo_4_5_patches()
        return
    if _QWEN3_TTS_TALKER_ARCH in model_arches:
        from vllm_omni.platforms.npu._310p.patch.qwen3_tts import apply_talker_patches

        apply_talker_patches()
        return
    elif _QWEN3_TTS_CODE2WAV_ARCH in model_arches:
        from vllm_omni.platforms.npu._310p.patch.qwen3_tts import apply_code2wav_patches

        apply_code2wav_patches()
