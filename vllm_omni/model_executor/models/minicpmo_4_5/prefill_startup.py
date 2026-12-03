# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import random
from contextlib import aclosing
from pathlib import Path

import torch
from vllm import SamplingParams
from vllm.logger import init_logger

from vllm_omni.inputs.data import PreprocessedStagePrompt
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    TALKER_STARTUP_LENGTHS,
    TALKER_STARTUP_PREFIX,
    THINKER_STARTUP_LENGTHS,
    THINKER_STARTUP_PREFIX,
    read_bool_flag,
)
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_PREFILL_REQUEST_TIMEOUT_S = 180


class MiniCPMOPrefillWarmup:
    @staticmethod
    def select_stages(stages) -> tuple[int, ...]:
        if current_omni_platform.device_name != "npu":
            return ()
        return tuple(
            stage.stage_id
            for stage in stages
            if stage.stage_id in (0, 1)
            and stage.model_config.model_arch == "MiniCPMO45OmniForConditionalGeneration"
            and stage.model_config.use_v2_model_runner
            and not stage.model_config.enforce_eager
            and read_bool_flag(
                stage.runtime_config.additional_config or {},
                "prefill_graph_warmup",
                True,
                legacy_key="minicpmo_prefill_precapture",
            )
        )

    @staticmethod
    async def run(engine, paths: dict[int, Path]) -> None:
        if thinker_path := paths.get(0):
            await _precapture_thinker_prefill(engine, thinker_path)
        if talker_path := paths.get(1):
            await _precapture_talker_prefill(engine, talker_path)


async def _drain_prefill(stream):
    async with aclosing(stream) as outputs:
        async for _ in outputs:
            pass


async def _precapture_thinker_prefill(engine, marker):
    """Capture and verify bounded single-row prompt lengths before HTTP serving."""
    max_tokens = 1
    max_prompt_len = engine.model_config.max_model_len - max_tokens
    lengths = [length for length in (*THINKER_STARTUP_LENGTHS, 128, 144, 160) if length <= max_prompt_len]
    if not lengths:
        return
    tokenizer = await engine.get_tokenizer()
    tokens = tokenizer.encode(
        "A harbor pilot watches the wind turn while crews check the channel markers and write their notes.",
        add_special_tokens=False,
    )
    randomizer = random.Random(19)
    marker.touch(exist_ok=False)
    try:
        for index, length in enumerate(lengths):
            prompt = {"prompt_token_ids": randomizer.choices(tokens, k=length)}
            request_id = f"{THINKER_STARTUP_PREFIX}{index}"
            stream = engine.generate(
                prompt=prompt,
                sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0),
                request_id=request_id,
                output_modalities=["text"],
            )
            await asyncio.wait_for(_drain_prefill(stream), timeout=_PREFILL_REQUEST_TIMEOUT_S)
    finally:
        marker.unlink()
    logger.info("[thinker-prefill-startup] finished synthetic prefill requests")


async def _precapture_talker_prefill(engine, marker):
    """Qualify the local Talker replicas on synthetic handoffs before HTTP serving."""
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
            for copy in range(2):
                prompt = PreprocessedStagePrompt(
                    {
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
                )
                request_id = f"{TALKER_STARTUP_PREFIX}{index}-{copy}"
                stream = engine.generate(
                    prompt=prompt,
                    sampling_params_list=params,
                    request_id=request_id,
                    output_modalities=["audio"],
                    entry_stage_id=1,
                )
                await asyncio.wait_for(_drain_prefill(stream), timeout=_PREFILL_REQUEST_TIMEOUT_S)
    finally:
        marker.unlink()
    logger.info("[talker-prefill-startup] finished synthetic handoffs")
