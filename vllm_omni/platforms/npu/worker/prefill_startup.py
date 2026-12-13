# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import os
import random
from contextlib import aclosing
from pathlib import Path

import torch
from filelock import AsyncFileLock
from vllm import SamplingParams
from vllm.logger import init_logger

from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor
from vllm_omni.platforms.npu.worker.prefill_graph import (
    TALKER_STARTUP_LENGTHS,
    TALKER_STARTUP_PREFIX,
    THINKER_STARTUP_LENGTHS,
    THINKER_STARTUP_PREFIX,
)

logger = init_logger(__name__)

# Synthetic startup requests can take well over 30 s on a cold NPU node:
# nightly #13986 aborted a talker precapture that was still progressing
# ("captured 16 frames") while its sibling node finished in ~4 s.
# Keep the budget bounded so a genuinely stuck request still fails fast.
PREFILL_STARTUP_TIMEOUT = 120


async def precapture_prefill(engine, *, shared_dir: str | None = None):
    if shared_dir is None:
        await _run_prefill_precapture(engine)
        return

    directory = Path(shared_dir)
    done = directory / "minicpmo-prefill.done"
    async with AsyncFileLock(directory / "minicpmo-prefill.lock"):
        if not done.exists():
            await _run_prefill_precapture(engine)
            done.touch()


async def _run_prefill_precapture(engine):
    if "MiniCPMO45" not in str(engine.model_config.architectures):
        raise ValueError("Prefill precapture requires MiniCPM-o 4.5")
    if marker := os.getenv("MINICPMO_NPU_THINKER_PREFILL_STARTUP"):
        await _precapture_thinker_prefill(engine, Path(marker))
    if marker := os.getenv("MINICPMO_NPU_TALKER_PREFILL_STARTUP"):
        await _precapture_talker_prefill(engine, Path(marker))


async def _drain_prefill(stream):
    async with aclosing(stream) as outputs:
        async for _ in outputs:
            pass


async def _precapture_thinker_prefill(engine, marker):
    """Capture and verify bounded single-row prompt lengths before HTTP serving."""
    tokenizer = await engine.get_tokenizer()
    tokens = tokenizer.encode(
        "A harbor pilot watches the wind turn while crews check the channel markers and write their notes.",
        add_special_tokens=False,
    )
    randomizer = random.Random(19)
    marker.touch(exist_ok=False)
    try:
        lengths = list(THINKER_STARTUP_LENGTHS) + [128, 144, 160]
        for index, length in enumerate(lengths):
            prompt = {"prompt_token_ids": randomizer.choices(tokens, k=length)}
            request_id = f"{THINKER_STARTUP_PREFIX}{index}"
            stream = engine.generate(
                prompt=prompt,
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                request_id=request_id,
                output_modalities=["text"],
            )
            await asyncio.wait_for(_drain_prefill(stream), timeout=PREFILL_STARTUP_TIMEOUT)
    finally:
        marker.unlink()
    logger.info("[thinker-prefill-startup] finished synthetic prefill requests")


async def _precapture_talker_prefill(engine, marker):
    """Qualify both Talker replicas on synthetic handoffs before HTTP serving."""
    tts_config = engine.model_config.hf_config.tts_config
    llm_dim = int(tts_config["llm_dim"] if isinstance(tts_config, dict) else tts_config.llm_dim)
    tokenizer = await engine.get_tokenizer()
    token_pool = tokenizer.encode(
        "The station reports a quiet afternoon as the boats return with their crew and supplies.",
        add_special_tokens=False,
    )
    rnd = random.Random(23)
    generator = torch.Generator(device="cpu").manual_seed(23)
    params = list(engine.default_sampling_params_list)
    params[1] = SamplingParams(temperature=0.0, min_tokens=0, max_tokens=16, detokenize=False)
    marker.touch(exist_ok=False)
    try:
        lengths = list(TALKER_STARTUP_LENGTHS) + list(reversed(TALKER_STARTUP_LENGTHS))
        for index, length in enumerate(lengths):
            # Allow both replicas extra time for their first end-to-end audio request.
            timeout = PREFILL_STARTUP_TIMEOUT if index == 0 else 30
            for copy in range(2):
                prompt = {
                    "prompt_token_ids": [0] * length,
                    "model_intermediate_buffer": {
                        "ids": {"tts": rnd.choices(token_pool, k=length - 2)},
                        "hidden_states": {
                            "tts": pack_handoff_tensor(
                                torch.randn(length - 2, llm_dim, generator=generator).mul_(0.125)
                            )
                        },
                    },
                }
                request_id = f"{TALKER_STARTUP_PREFIX}{index}-{copy}"
                stream = engine.generate(
                    prompt=prompt,
                    sampling_params_list=params,
                    request_id=request_id,
                    output_modalities=["audio"],
                    entry_stage_id=1,
                )
                await asyncio.wait_for(_drain_prefill(stream), timeout=timeout)
    finally:
        marker.unlink()
    logger.info("[talker-prefill-startup] finished synthetic handoffs")
