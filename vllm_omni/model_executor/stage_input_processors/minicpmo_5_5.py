# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Forward each completed Talker unit to the causal vocoder."""

from collections.abc import Mapping
from functools import partial

from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_BOS_ID, TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.units import parse_unit
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO55_VERIFIED_DRAFT_START_KEY

from .minicpmo_4_5_omni import llm2tts as _llm2tts
from .minicpmo_4_5_omni import tts2code2wav_async_chunk


def spoken_tokens(ids: list[int], special_token_ids: Mapping[str, int]) -> list[int]:
    stop = special_token_ids.get("non_spoken_end_token_id")
    spoken_end = special_token_ids.get("spoken_end_token_id")
    tools = special_token_ids.get("duplex_tools_enabled")
    if not ids or tools == 0:
        return ids
    if stop is None or spoken_end is None:
        raise ValueError("Incomplete MiniCPM-o 5.5 spoken slot metadata")
    if tools is None and ids[-1] != stop and spoken_end not in ids and stop not in ids:
        return ids
    unit = parse_unit(ids, spoken_end=spoken_end, stop=stop, listen=special_token_ids.get("listen_token_id"))
    if unit is None:
        raise ValueError("Missing MiniCPM-o 5.5 spoken slot boundary")
    return ids[unit.spoken]


llm2tts = partial(
    _llm2tts,
    unit_aligned=True,
    spoken_tokens=spoken_tokens,
    turn_tts_bos_id=TURN_TTS_BOS_ID,
    turn_tts_end_ids=TURN_TTS_STOP_IDS,
    verified_draft_start_key=MINICPMO55_VERIFIED_DRAFT_START_KEY,
)
tts2code2wav = partial(tts2code2wav_async_chunk, unit_aligned=True)
