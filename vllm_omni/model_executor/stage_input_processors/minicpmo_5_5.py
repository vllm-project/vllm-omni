# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Forward each completed Talker unit to the causal vocoder."""

from functools import partial

from .minicpmo_4_5_omni import llm2tts as _llm2tts
from .minicpmo_4_5_omni import tts2code2wav_async_chunk

# MiniCPM-o 5.5 checkpoint delimiters. Listen-only units can be present
# in the cumulative output even though they bypass the Talker.
_SPOKEN_END = 248160
_NON_SPOKEN_END = 248162


def spoken_tokens(ids: list[int]) -> list[int]:
    if not ids or ids[-1] != _NON_SPOKEN_END:
        return ids
    start = len(ids) - 1
    while start and ids[start - 1] != _NON_SPOKEN_END:
        start -= 1
    if _SPOKEN_END not in ids[start:]:
        raise ValueError("Missing MiniCPM-o 5.5 spoken slot boundary")
    return ids[start : ids.index(_SPOKEN_END, start)]


llm2tts = partial(_llm2tts, unit_aligned=True, spoken_tokens=spoken_tokens)
tts2code2wav = partial(tts2code2wav_async_chunk, unit_aligned=True)
