# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Forward each completed Talker unit to the causal vocoder."""

import os
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache, partial
from typing import Any

from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.units import parse_unit

from .minicpmo_4_5_omni import llm2tts as _llm2tts
from .minicpmo_4_5_omni import tts2code2wav_async_chunk, tts2code2wav_async_chunk_batch


@lru_cache(maxsize=4)
def _supports_atomic_shm_dir(shm_dir: str) -> bool:
    if sys.platform != "linux" or not hasattr(os, "O_TMPFILE") or not os.path.isdir(shm_dir):
        return False
    try:
        fd = os.open(shm_dir, os.O_TMPFILE | os.O_WRONLY, 0o600)
    except OSError:
        return False
    os.close(fd)
    return True


def enable_atomic_shm_connector_spec(
    stage_config: Any,
    spec: dict[str, Any],
    local_stages: Sequence[Any],
    edge_spec: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    """Enable Linux O_TMPFILE atomic SHM chunks for MiniCPM-o 5.5 local edges.

    Respects explicit ``atomic_chunk_shm`` overrides in deploy configs and
    falls back cleanly on platforms/filesystems without ``O_TMPFILE``.
    """
    del stage_config, local_stages, edge_spec
    if spec.get("name") != "SharedMemoryConnector":
        return spec
    extra = dict(spec.get("extra") or {})
    if "atomic_chunk_shm" in extra:
        return spec
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

    if not _supports_atomic_shm_dir(SharedMemoryConnector.shm_directory):
        return spec
    extra["atomic_chunk_shm"] = True
    return {**spec, "extra": extra}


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
    turn_tts_bos_id=248100,
    turn_tts_end_ids=TURN_TTS_STOP_IDS,
)


def tts2code2wav(transfer_manager, multimodal_output, request, is_finished=False):
    return tts2code2wav_async_chunk(
        transfer_manager,
        multimodal_output,
        request,
        is_finished=is_finished,
        unit_aligned=True,
    )


if hasattr(tts2code2wav_async_chunk, "update_streaming_prompt_for_condition"):
    tts2code2wav.update_streaming_prompt_for_condition = (  # type: ignore[attr-defined]
        tts2code2wav_async_chunk.update_streaming_prompt_for_condition
    )


def tts2code2wav_batch(transfer_manager, pooling_outputs, requests, is_finished):
    return tts2code2wav_async_chunk_batch(
        transfer_manager,
        pooling_outputs,
        requests,
        is_finished,
        unit_aligned=True,
    )
