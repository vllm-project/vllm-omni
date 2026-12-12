# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import regex as re
from fastapi import HTTPException
from safetensors import SafetensorError
from vllm import SamplingParams
from vllm.inputs import EmbedsPrompt, TokensPrompt
from vllm.utils import random_uuid

from vllm_omni.model_executor.models.cosyvoice3.replay import build_replay_prompt, load_replay_trajectory

TRAJECTORY_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,128}$"


def _cosyvoice3_prompt(path: Path) -> EmbedsPrompt:
    tensors = load_replay_trajectory(path)
    return build_replay_prompt(tensors["prefix_embeddings"], tensors["generated_token_ids"].tolist())


_REPLAY_ADAPTERS: dict[str, Callable[[Path], TokensPrompt | EmbedsPrompt]] = {
    "cosyvoice3_talker": _cosyvoice3_prompt,
}


async def replay_trajectory(trajectory_id: str, engine: Any) -> dict[str, list[int]]:
    root = os.environ.get("VLLM_OMNI_REPLAY_DIR")
    if not root:
        raise HTTPException(status_code=404, detail="Trajectory replay is not enabled")

    stages: Sequence[Any] = getattr(engine, "stage_configs", ())
    if len(stages) != 1 or not stages[0].final_output or stages[0].final_output_type != "token":
        raise HTTPException(status_code=404, detail="Replay requires a single-stage token pipeline")
    adapter = _REPLAY_ADAPTERS.get(stages[0].model_stage)
    if adapter is None:
        raise HTTPException(status_code=404, detail="No replay adapter for this pipeline")

    if re.fullmatch(TRAJECTORY_ID_PATTERN, trajectory_id) is None:
        raise HTTPException(status_code=400, detail="Invalid trajectory ID")
    directory = Path(root).resolve()
    candidate = os.path.abspath(directory / f"{trajectory_id}.safetensors")
    if not candidate.startswith(os.path.join(directory, "")):
        raise HTTPException(status_code=404, detail="Trajectory not found")
    path = Path(candidate).resolve()
    if path.parent != directory:
        raise HTTPException(status_code=404, detail="Trajectory not found")
    try:
        prompt = await asyncio.to_thread(adapter, path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Trajectory not found") from exc
    except (OSError, SafetensorError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid trajectory data") from exc

    generator = engine.generate(
        prompt=prompt,
        request_id=f"replay-{random_uuid()}",
        sampling_params_list=[SamplingParams(max_tokens=1, temperature=0, detokenize=False)],
    )
    token_ids = None
    try:
        async for result in generator:
            if result.finished and result.final_output_type == "token" and result.outputs:
                token_ids = list(result.outputs[0].token_ids)
    finally:
        await generator.aclose()
    if token_ids is not None:
        return {"token_ids": token_ids}
    raise HTTPException(status_code=500, detail="Replay did not return a final token output")
