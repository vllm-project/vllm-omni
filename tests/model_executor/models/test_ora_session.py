# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for Ora episodes: the tokens each step sends, and the request that carries them."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.output_processor import StreamingInputOutputCollector
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.model_executor.models.ora import OraPolicyIO
from vllm_omni.model_executor.models.ora.session import OraEpisode, OraEpisodeFullError, OraSession

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

IMAGE_PAD = 3
SPECIALS = {"<|im_start|>": 1, "<|im_end|>": 2, "<|image_pad|>": IMAGE_PAD}
IMAGES = [Image.new("RGB", size) for size in ((64, 32), (32, 32), (32, 32))]
IMAGE_TOKENS = [2, 1, 1]
STATE = np.zeros(20, dtype=np.float32)


class Tokenizer:
    """One id per character or special token, with the layout of Ora's chat template."""

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        pieces = re.findall(r"<\|\w+\|>|.", text, flags=re.DOTALL)
        return [SPECIALS.get(piece) or 10 + ord(piece[0]) for piece in pieces]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] and kwargs["is_action_generation"]
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n<act>"


class ImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height, width):
        return (height // 16) * (width // 16)


def _io():
    io = OraPolicyIO.__new__(OraPolicyIO)
    io.state_text = lambda state: f"State: {state[0]:.0f};"
    io.decode_actions = lambda ids: np.full((5, 20), ids[0], dtype=np.float32)
    return io


def _episode(max_model_len=100_000):
    return OraEpisode(_io(), Tokenizer(), ImageProcessor(), "Uncap the pen.", max_model_len)


def _state(step):
    return STATE + step


def _action(step):
    return [5000 + 10 * step + i for i in range(5)]


def _expand(ids):
    """What the engine makes of one observation's image placeholders."""
    counts = iter(IMAGE_TOKENS)
    return [token for i in ids for token in [i] * (next(counts) if i == IMAGE_PAD else 1)]


def _conversation(episode, steps):
    """The history of ``steps`` observations, rendered without the episode's bookkeeping."""
    tokenizer, ids = Tokenizer(), []
    for k in range(steps):
        text = "<|im_end|>\n" if k else ""
        text += tokenizer.apply_chat_template(
            episode.io.build_messages(_state(k), "" if k else "Uncap the pen."),
            add_generation_prompt=True,
            is_action_generation=True,
        )
        ids += (_action(k - 1) if k else []) + _expand(tokenizer.encode(text, add_special_tokens=False))
    return ids


def _scheduler():
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=4096,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=4096, max_num_seqs=2, max_num_batched_tokens=64, is_encoder_decoder=False, async_scheduling=True
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 128
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    group = KVCacheGroup({"layer": layer.spec}, layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)
    kv_config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[group])
    return AsyncScheduler(config, kv_config, Mock(spec=StructuredOutputManager), 16)


def _run_turn(scheduler, request, action):
    """Run until the turn stops with one step always in flight; return the tokens computed."""
    in_flight, computed, sampled = [], 0, iter(action)
    while True:
        scheduled = scheduler.schedule()
        if n := scheduled.num_scheduled_tokens.get(request.request_id):
            computed += n
            in_flight.append((scheduled, request.is_prefill_chunk))
        if not in_flight:
            return computed
        if len(in_flight) == 2 or not n:
            scheduled, prefill_chunk = in_flight.pop(0)
            output = ModelRunnerOutput(
                req_ids=[request.request_id], sampled_token_ids=[[] if prefill_chunk else [next(sampled)]]
            )
            scheduler.update_from_output(scheduled, output)


def test_scheduler_holds_the_whole_conversation_and_computes_only_the_new_turn():
    """Fails if vLLM changes which sampled tokens a resumed request keeps, which would corrupt the history silently."""
    episode, scheduler = _episode(), _scheduler()
    session = None
    for k in range(4):
        chunk = _expand(episode.open_turn(IMAGES, _state(k))["prompt_token_ids"])
        params = SamplingParams(temperature=0.0, max_tokens=5)
        update = Request("robot", chunk, params, None, resumable=True)
        session = session or update
        scheduler.add_request(update)
        assert _run_turn(scheduler, session, _action(k)) == len(chunk) + 4
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        history = _conversation(episode, k + 1)
        assert list(session.prompt_token_ids) == history
        assert session.num_computed_tokens == len(history) + 4
        assert episode.num_tokens == len(history)
        episode.close_turn(_action(k))


def test_full_or_invalid_observation_leaves_the_episode_unchanged():
    first = _episode()
    first.open_turn(IMAGES, _state(0))
    with pytest.raises(OraEpisodeFullError, match="step 0"):
        _episode(max_model_len=first.num_tokens + 4).open_turn(IMAGES, _state(0))
    episode = _episode(max_model_len=first.num_tokens + 5)
    with pytest.raises(ValueError, match="3 images"):
        episode.open_turn(IMAGES[:2], _state(0))
    assert (episode.num_steps, episode.num_tokens) == (0, 0)
    episode.open_turn(IMAGES, _state(0))
    episode.close_turn(_action(0))
    before = episode.num_steps, episode.num_tokens
    for _ in range(2):
        with pytest.raises(OraEpisodeFullError, match="step 1"):
            episode.open_turn(IMAGES, _state(1))
        assert (episode.num_steps, episode.num_tokens) == before


class Engine:
    """``AsyncLLM.generate`` for a resumable request: vLLM's own output collector, without an engine behind it.

    The second and third tokens of a turn arrive as one delta.
    """

    def __init__(self, answer=lambda step: (_action(step), "length")):
        self.answer = answer
        self.chunks = []
        self.aborted = False
        self.turn_gate = asyncio.Event()
        self.turn_gate.set()
        self.abort_gate = asyncio.Event()
        self.abort_gate.set()

    async def generate(self, prompt, sampling_params, request_id):
        self.params = sampling_params
        collector = StreamingInputOutputCollector(sampling_params.output_kind, request_id)
        try:
            async for chunk in prompt:
                self.chunks.append(chunk.prompt["prompt_token_ids"])
                await self.turn_gate.wait()
                tokens, reason = self.answer(len(self.chunks) - 1)
                deltas = [([token], None) for token in tokens[:-1]] + [(tokens[-1:], reason)]
                for i, (delta, finish_reason) in enumerate(deltas):
                    completion = CompletionOutput(0, "", delta, None, None, finish_reason=finish_reason)
                    collector.put(RequestOutput(request_id, None, [], None, [completion], finished=False))
                    if i != 1:
                        yield collector.get_nowait()
        finally:
            await self.abort_gate.wait()
            self.aborted = True


def _raise(step):
    raise EngineDeadError()


async def test_session_appends_one_observation_per_step():
    engine, reference = Engine(), _episode()
    session = OraSession(engine.generate, _episode(), "robot")
    for k in range(3):
        actions = await session.step(IMAGES, _state(k))
        assert actions.shape == (5, 20) and actions[0, 0] == _action(k)[0]
        assert engine.chunks[k] == reference.open_turn(IMAGES, _state(k))["prompt_token_ids"]
        reference.close_turn(_action(k))
    assert engine.params.max_tokens == 5 and engine.params.extra_args == {"ora_action_turn": True}
    await session.close()
    assert engine.aborted
    with pytest.raises(RuntimeError, match="closed"):
        await session.step(IMAGES, _state(3))


async def test_full_episode_keeps_the_session_open():
    engine = Engine()
    first = _episode()
    first.open_turn(IMAGES, _state(0))
    session = OraSession(engine.generate, _episode(max_model_len=first.num_tokens + 5), "robot")
    await session.step(IMAGES, _state(0))
    with pytest.raises(OraEpisodeFullError):
        await session.step(IMAGES, _state(1))
    assert len(engine.chunks) == 1 and not engine.aborted
    await session.close()


@pytest.mark.parametrize(
    "answer, error, match",
    [
        (lambda step: (_action(step)[:3], "length"), ValueError, "5 action tokens"),
        (lambda step: ([], "abort"), RuntimeError, "ended the Ora session: abort"),
        (_raise, EngineDeadError, None),
    ],
)
async def test_failed_step_ends_the_session(answer, error, match):
    engine = Engine(answer)
    session = OraSession(engine.generate, _episode(), "robot")
    with pytest.raises(error, match=match):
        await session.step(IMAGES, _state(0))
    assert engine.aborted
    with pytest.raises(RuntimeError, match="closed"):
        await session.step(IMAGES, _state(1))


async def test_cancelled_step_ends_the_session():
    """A second cancellation, while the engine is aborting the request, must not interrupt the abort."""
    engine = Engine()
    engine.turn_gate.clear()
    engine.abort_gate.clear()
    session = OraSession(engine.generate, _episode(), "robot")
    step = asyncio.create_task(session.step(IMAGES, _state(0)))
    while not engine.chunks:
        await asyncio.sleep(0)
    for call in (session.step(IMAGES, _state(1)), session.close()):
        with pytest.raises(RuntimeError, match="one step at a time"):
            await call
    for _ in range(2):
        step.cancel()
        await asyncio.sleep(0.01)
    with pytest.raises(asyncio.CancelledError):
        await step
    assert not engine.aborted
    engine.abort_gate.set()
    await session.close()
    assert engine.aborted
    with pytest.raises(RuntimeError, match="closed"):
        await session.step(IMAGES, _state(1))
