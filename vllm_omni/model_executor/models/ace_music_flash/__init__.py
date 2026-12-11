# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ACE-Music-V1-Flash text-to-music model integration for vLLM-Omni."""

from .acoustic import AceMusicFlashAcousticForConditionalGeneration
from .loop_lm import AceMusicFlashARForConditionalGeneration
from .pipeline import ACE_MUSIC_V1_FLASH_PIPELINE

__all__ = [
    "ACE_MUSIC_V1_FLASH_PIPELINE",
    "AceMusicFlashARForConditionalGeneration",
    "AceMusicFlashAcousticForConditionalGeneration",
]
