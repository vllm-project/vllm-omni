# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for one-pass greedy verbatim verification."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.client_request_state import InternalAttemptCancelled
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_BOS_ID, TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import (
    MINICPMO55_ARCH,
    MINICPMO55_VERIFIED_DRAFT_START_KEY,
    MINICPMO_5_5_AUDIO_PIPELINE,
    MINICPMO_5_5_THINKER_ONLY_PIPELINE,
    MINICPMO_5_5_TURN_PIPELINE,
)
from vllm_omni.model_executor.models.minicpmo_5_5.turn_verify import (
    _is_verify_enabled,
    maybe_create_turn_greedy_verify_generator,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _FakeSamplingParams:
    temperature: float = 0.0
    n: int = 1
    max_tokens: int = 512
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    min_tokens: int = 0
    logit_bias: Any = None
    structured_outputs: Any = None
    logprobs: Any = None
    prompt_logprobs: Any = None
    prompt_logprob_start: int | None = None
    flat_logprobs: bool = False
    ignore_eos: bool = False
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None

    def clone(self) -> _FakeSamplingParams:
        return _FakeSamplingParams(
            temperature=self.temperature,
            n=self.n,
            max_tokens=self.max_tokens,
            repetition_penalty=self.repetition_penalty,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            min_tokens=self.min_tokens,
            logit_bias=self.logit_bias,
            structured_outputs=self.structured_outputs,
            logprobs=self.logprobs,
            prompt_logprobs=self.prompt_logprobs,
            prompt_logprob_start=self.prompt_logprob_start,
            flat_logprobs=self.flat_logprobs,
            ignore_eos=self.ignore_eos,
            stop=list(self.stop) if isinstance(self.stop, list) else self.stop,
            stop_token_ids=list(self.stop_token_ids) if self.stop_token_ids is not None else None,
        )


@dataclass
class _FakeCompletion:
    token_ids: list[int]
    text: str = ""
    finish_reason: str | None = "stop"
    stop_reason: int | None = None


@dataclass
class _FakeOutput:
    prompt_token_ids: list[int]
    outputs: list[_FakeCompletion]
    prompt_logprobs: list[Any] | None = None
    final_output_type: str = "text"
    finished: bool = True
    audio: str | None = None


class _FakeTokenizer:
    all_special_ids = [TURN_TTS_BOS_ID, *TURN_TTS_STOP_IDS]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens
        return "".join(chr(i) for i in ids)


def _engine_client(
    *,
    enabled: Any = True,
    max_model_len: int = 4096,
    pipeline_config: Any = MINICPMO_5_5_TURN_PIPELINE,
    session_mode: str = "turn",
    model_arch: str = MINICPMO55_ARCH,
    num_stages: int = 3,
) -> Any:
    additional_config: dict[str, Any] = {} if enabled is None else {"minicpmo_turn_greedy_verbatim_verify": enabled}
    stage0 = SimpleNamespace(
        runtime_config=SimpleNamespace(additional_config=additional_config),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            session_mode=session_mode,
            model_arch=model_arch,
        ),
    )
    stages = [stage0, *[SimpleNamespace(stage_id=i) for i in range(1, num_stages)]]
    return SimpleNamespace(stage_configs=stages, engine=SimpleNamespace(pipeline_config=pipeline_config))


def _request(
    text: str = "hi",
    *,
    ctk: dict[str, Any] | None = None,
    tools: Any = None,
    stop: Any = None,
    ignore_eos: bool = False,
) -> Any:
    return SimpleNamespace(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "read verbatim"}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ],
        chat_template_kwargs=ctk or {},
        tools=tools,
        stop=stop,
        ignore_eos=ignore_eos,
        echo=False,
        logprobs=False,
        prompt_logprobs=None,
    )


def _lp_rank1(tok: int) -> dict[int, Any]:
    return {tok: SimpleNamespace(rank=1, logprob=-0.01)}


@pytest.mark.asyncio
async def test_turn_verify_hit_patches_copy_without_mutating_shared_output():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    shared_text_out = _FakeOutput(
        prompt_token_ids=prefix + draft,
        outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]], text="", finish_reason="stop")],
        prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
        final_output_type="text",
        finished=True,
    )
    audio_out = _FakeOutput(
        prompt_token_ids=[],
        outputs=[],
        final_output_type="audio",
        finished=True,
        audio="pcm",
    )
    seen_calls: list[tuple[dict[str, Any], _FakeSamplingParams]] = []

    async def fake_generate(prompt, sp_list):
        seen_calls.append((dict(prompt), sp_list[0]))
        yield shared_text_out
        yield audio_out

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=True),
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams()],
        entry_stage_id=0,
        generate_fn=fake_generate,
    )
    assert gen is not None
    items = [item async for item in gen]

    assert len(seen_calls) == 1
    assert seen_calls[0][0]["prompt_token_ids"] == prefix + draft
    assert seen_calls[0][0][MINICPMO55_VERIFIED_DRAFT_START_KEY] == len(prefix)
    assert seen_calls[0][1].max_tokens == 1
    assert seen_calls[0][1].prompt_logprobs == 1
    assert seen_calls[0][1].prompt_logprob_start == len(prefix) - 1

    assert len(items) == 2
    assert items[0].prompt_token_ids == prefix
    assert items[0].prompt_logprobs is None
    assert items[0].outputs[0].token_ids == draft + [TURN_TTS_STOP_IDS[0]]
    assert items[0].outputs[0].text == "hi"
    assert items[1] is audio_out

    # Original output shared with orchestrator/llm2tts must remain untouched.
    assert shared_text_out.prompt_token_ids == prefix + draft
    assert shared_text_out.outputs[0].token_ids == [TURN_TTS_STOP_IDS[0]]
    assert shared_text_out.outputs[0].text == ""


@pytest.mark.asyncio
async def test_turn_verify_miss_aborts_and_falls_back():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    closed: list[bool] = []
    calls: list[list[int]] = []

    async def fake_generate(prompt, sp_list):
        ids = list(prompt["prompt_token_ids"])
        calls.append(ids)
        if len(calls) == 1:
            try:
                # Mismatch at second draft token (rank 2 + another argmax token).
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
                    prompt_logprobs=[
                        None,
                        None,
                        None,
                        _lp_rank1(draft[0]),
                        {draft[1]: SimpleNamespace(rank=2), 999: SimpleNamespace(rank=1)},
                    ],
                )
            finally:
                closed.append(True)
        else:
            yield _FakeOutput(
                prompt_token_ids=ids,
                outputs=[_FakeCompletion(token_ids=[99, TURN_TTS_STOP_IDS[0]], text="ok")],
            )

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=True),
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams()],
        entry_stage_id=0,
        generate_fn=fake_generate,
    )
    assert gen is not None
    items = [item async for item in gen]

    assert closed == [True]
    assert calls == [prefix + draft, prefix]
    assert len(items) == 1
    assert items[0].outputs[0].text == "ok"


def test_turn_verify_gating_rejects_ineligible_requests():
    prefix = [1, 2, TURN_TTS_BOS_ID]

    def noop(prompt, sp_list):
        raise AssertionError("generate_fn should not be called")

    # Disabled in both stage config and chat_template_kwargs.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=False),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Non-greedy temperature.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams(temperature=0.6)],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Prompt not ending in <|tts_bos|>.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": [1, 2, 3]},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Explicit per-request opt-in enables even when stage config is off.
    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=False),
        request=_request("hi", ctk={"minicpmo_verify_draft": True}),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": prefix},
        sampling_params_list=[_FakeSamplingParams(stop=[])],
        entry_stage_id=0,
        generate_fn=noop,
    )
    assert gen is not None
    # Stop token ID occurring inside the draft must fall back to normal decoding.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams(stop_token_ids=[ord("h")])],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Custom stop strings on SamplingParams or request must fall back to normal decoding.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams(stop=["h"])],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi", stop="h"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # ignore_eos on SamplingParams or request must fall back to normal decoding.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi"),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams(ignore_eos=True)],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi", ignore_eos=True),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", [1, 2, 3])
async def test_turn_verify_respects_max_tokens_budget_boundary(max_tokens: int):
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    shared_text_out = _FakeOutput(
        prompt_token_ids=prefix + draft,
        outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]], text="", finish_reason="stop")],
        prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
        final_output_type="text",
        finished=True,
    )
    called = False

    async def fake_generate(prompt, sp_list):
        nonlocal called
        called = True
        yield shared_text_out

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=True),
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams(max_tokens=max_tokens)],
        entry_stage_id=0,
        generate_fn=fake_generate,
    )
    if max_tokens < len(draft) + 1:
        assert gen is None
        assert not called
    else:
        assert gen is not None
        items = [item async for item in gen]
        assert called
        assert len(items) == 1
        assert items[0].outputs[0].token_ids == draft + [TURN_TTS_STOP_IDS[0]]
        assert items[0].outputs[0].text == "hi"
        assert items[0].outputs[0].finish_reason == "stop"


def test_serving_chat_dispatches_turn_verify_only_for_minicpmo55_turn_pipeline():
    unrelated_pipeline = PipelineConfig(
        model_type="unrelated_omni",
        model_arch="UnrelatedOmniModel",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="llm",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            ),
        ),
    )

    def _hook_for(pipeline: Any) -> Any:
        serving = OmniOpenAIServingChat.__new__(OmniOpenAIServingChat)
        serving.engine_client = SimpleNamespace(engine=SimpleNamespace(pipeline_config=pipeline))
        return serving._chat_generate_hook()

    assert _hook_for(MINICPMO_5_5_TURN_PIPELINE) is maybe_create_turn_greedy_verify_generator
    assert _hook_for(MINICPMO_5_5_AUDIO_PIPELINE) is None
    assert _hook_for(MINICPMO_5_5_THINKER_ONLY_PIPELINE) is None
    assert _hook_for(MINICPMO_4_5_PIPELINE) is None
    assert _hook_for(unrelated_pipeline) is None
    assert _hook_for(None) is None


def test_turn_verify_rejects_non_55_duplex_thinker_only_and_text_only_requests():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    req = _request("hi", ctk={"minicpmo_verify_draft": True})

    def noop(prompt, sp_list):
        raise AssertionError("generate_fn should not be called")

    # Non-5.5 model architecture or pipeline is rejected even with matching token 248100.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(pipeline_config=MINICPMO_4_5_PIPELINE, model_arch="UnrelatedModel"),
            request=req,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Duplex pipeline / session mode is rejected.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(pipeline_config=MINICPMO_5_5_AUDIO_PIPELINE, session_mode="duplex"),
            request=req,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Single-stage thinker-only deployment is rejected.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(pipeline_config=MINICPMO_5_5_THINKER_ONLY_PIPELINE, num_stages=1),
            request=req,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    # Text-only request (audio modality disabled) is rejected so Stage 0 is never the final e2e stage.
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=req,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            output_modalities=["text"],
            generate_fn=noop,
        )
        is None
    )


def _make_async_omni_for_accounting(aborted_ids: list[str], *, stages: list[Any]) -> AsyncOmni:
    omni = AsyncOmni.__new__(AsyncOmni)
    for stage in stages:
        stage.stage_type = "llm"
    omni.output_modalities = ["text", "audio"]
    omni.request_states = {}
    omni.log_stats = False
    omni.enable_execution_summary = False
    omni._idle_timeout_s = None
    omni._sleeping_tags = None
    omni._interaction_reservations = {}
    omni.prom_metrics = MagicMock()
    omni.mod_metrics = None
    omni.transfer_metrics = None
    omni.default_sampling_params_list = [_FakeSamplingParams() for _ in stages]
    counter = {"n": 0}

    def _unique_id(ext_id: str) -> str:
        counter["n"] += 1
        return f"{ext_id}-attempt-{counter['n']}"

    omni._get_unique_request_id = _unique_id
    omni._wait_for_admission = AsyncMock()
    omni._release_generate_admission = AsyncMock()
    omni._final_output_handler = MagicMock()
    omni.resolve_sampling_params_list = lambda sp_list, allow_delta_coercion=True: list(sp_list)
    omni._compute_final_stage_id = lambda modalities: 2
    omni._compute_final_output_stage_ids = lambda modalities: [0, 2]
    omni._resolve_transfer_replica = lambda *a, **kw: None
    omni._get_pd_separation_pair = lambda: None
    omni._submit_tracked = AsyncMock(return_value=False)
    omni._pending_submits = {}
    omni._stage_meta_list = ()
    omni._publish_request_gauges = MagicMock()
    omni._drain_interaction_error_tasks = AsyncMock()
    omni._arm_idle_sleep = MagicMock()

    async def _abort_async(request_ids: list[str], *, timeout: float | None = None) -> list[Any]:
        aborted_ids.extend(request_ids)
        return []

    omni.engine = SimpleNamespace(
        num_stages=len(stages),
        pipeline_config=MINICPMO_5_5_TURN_PIPELINE,
        stage_configs=stages,
        add_request_async=AsyncMock(),
        abort_async=_abort_async,
    )
    return omni


@pytest.mark.asyncio
async def test_turn_verify_miss_does_not_record_client_disconnect_and_counts_success_once():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    aborted_ids: list[str] = []
    stages = _engine_client(enabled=True).stage_configs
    omni = _make_async_omni_for_accounting(aborted_ids, stages=stages)
    attempt = {"count": 0}

    async def fake_process_results(request_id, metrics, final_stage_id, req_start_ts, wall_start_ts):
        attempt["count"] += 1
        if attempt["count"] == 1:
            # Verify attempt: Stage 0 emits a mismatched text output while Stage 2 audio is still in flight.
            yield _FakeOutput(
                prompt_token_ids=prefix + draft,
                outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
                prompt_logprobs=[
                    None,
                    None,
                    None,
                    _lp_rank1(draft[0]),
                    {draft[1]: SimpleNamespace(rank=2), 999: SimpleNamespace(rank=1)},
                ],
                final_output_type="text",
                finished=True,
            )
            # Downstream audio stage has not completed yet (metrics.e2e_done is still empty).
            yield _FakeOutput(prompt_token_ids=[], outputs=[], final_output_type="audio", finished=True, audio="stale")
        else:
            # Fallback attempt succeeds across Stage 0 text and Stage 2 audio.
            yield _FakeOutput(
                prompt_token_ids=prefix,
                outputs=[_FakeCompletion(token_ids=[99, TURN_TTS_STOP_IDS[0]], text="ok")],
                final_output_type="text",
                finished=True,
            )
            metrics.e2e_done.add(str(request_id))
            omni.prom_metrics.request_succeeded(0.1, finished_reason="stop")
            yield _FakeOutput(prompt_token_ids=[], outputs=[], final_output_type="audio", finished=True, audio="pcm")

    omni._process_orchestrator_results = fake_process_results

    def start_generate(prompt_arg, sp_list_arg):
        return omni.generate(
            prompt=prompt_arg,
            request_id="ext-req-1",
            sampling_params_list=sp_list_arg,
            output_modalities=["text", "audio"],
        )

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=omni,
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams(), _FakeSamplingParams(), _FakeSamplingParams()],
        entry_stage_id=0,
        output_modalities=["text", "audio"],
        generate_fn=start_generate,
    )
    assert gen is not None
    items = [item async for item in gen]

    assert [item.final_output_type for item in items] == ["text", "audio"]
    assert items[0].outputs[0].text == "ok"
    assert items[1].audio == "pcm"
    assert aborted_ids == ["ext-req-1-attempt-1"]
    assert omni.request_states == {}
    omni.prom_metrics.request_failed.assert_not_called()
    omni.prom_metrics.inc_requests_failed.assert_not_called()
    assert omni.prom_metrics.request_succeeded.call_count == 1


@pytest.mark.asyncio
async def test_turn_verify_client_disconnect_still_records_failure():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    aborted_ids: list[str] = []
    stages = _engine_client(enabled=True).stage_configs
    omni = _make_async_omni_for_accounting(aborted_ids, stages=stages)

    async def fake_process_results(request_id, metrics, final_stage_id, req_start_ts, wall_start_ts):
        # Verify hit: yield text, then pause before Stage 2 audio finishes.
        yield _FakeOutput(
            prompt_token_ids=prefix + draft,
            outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
            prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
            final_output_type="text",
            finished=True,
        )
        yield _FakeOutput(prompt_token_ids=[], outputs=[], final_output_type="audio", finished=True, audio="pcm")

    omni._process_orchestrator_results = fake_process_results

    def start_generate(prompt_arg, sp_list_arg):
        return omni.generate(
            prompt=prompt_arg,
            request_id="ext-req-2",
            sampling_params_list=sp_list_arg,
            output_modalities=["text", "audio"],
        )

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=omni,
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams(), _FakeSamplingParams(), _FakeSamplingParams()],
        entry_stage_id=0,
        output_modalities=["text", "audio"],
        generate_fn=start_generate,
    )
    assert gen is not None
    first = await anext(gen)
    assert first.outputs[0].text == "hi"
    # Client disconnects before audio finishes -> must still record client_disconnect.
    await gen.aclose()

    assert aborted_ids == ["ext-req-2-attempt-1"]
    omni.prom_metrics.request_failed.assert_called_once()
    omni.prom_metrics.inc_requests_failed.assert_called_once_with("client_disconnect")
    assert issubclass(InternalAttemptCancelled, BaseException)


@pytest.mark.asyncio
async def test_genuine_client_abort_records_single_failure():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    aborted_ids: list[str] = []
    stages = _engine_client(enabled=True).stage_configs
    omni = _make_async_omni_for_accounting(aborted_ids, stages=stages)

    async def fake_process_results(request_id, metrics, final_stage_id, req_start_ts, wall_start_ts):
        # Pause mid-generation so the client can issue an explicit abort().
        yield _FakeOutput(
            prompt_token_ids=prefix,
            outputs=[_FakeCompletion(token_ids=[ord("h")], text="h", finish_reason=None)],
            final_output_type="text",
            finished=False,
        )
        # Drain the synthetic terminal abort output enqueued by _abort().
        state = omni.request_states[request_id]
        terminal_msg = await state.queue.get()
        yield terminal_msg.engine_outputs

    omni._process_orchestrator_results = fake_process_results

    gen = omni.generate(
        prompt={"prompt_token_ids": list(prefix)},
        request_id="ext-req-3",
        sampling_params_list=[_FakeSamplingParams(), _FakeSamplingParams(), _FakeSamplingParams()],
        output_modalities=["text", "audio"],
    )
    first = await anext(gen)
    assert first.outputs[0].text == "h"

    await omni.abort("ext-req-3")
    remaining = [item async for item in gen]

    assert len(remaining) == 1
    assert remaining[0].outputs[0].finish_reason == "abort"
    assert aborted_ids == ["ext-req-3-attempt-1"]
    assert omni.request_states == {}
    omni.prom_metrics.request_failed.assert_called_once()
    omni.prom_metrics.inc_requests_failed.assert_called_once_with("client_abort")


@pytest.mark.asyncio
async def test_turn_verify_custom_stop_outside_turn_stops_falls_back_instead_of_missing_handoff():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    custom_stop_id = 999
    assert custom_stop_id not in TURN_TTS_STOP_IDS
    closed: list[bool] = []
    calls: list[list[int]] = []

    async def fake_generate(prompt, sp_list):
        ids = list(prompt["prompt_token_ids"])
        calls.append(ids)
        if len(calls) == 1:
            try:
                # All draft tokens match rank 1, but the terminal token is a
                # custom stop ID that llm2tts's verified-draft handoff does not recognize.
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[custom_stop_id])],
                    prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
                    final_output_type="text",
                    finished=True,
                )
            finally:
                closed.append(True)
        else:
            yield _FakeOutput(
                prompt_token_ids=ids,
                outputs=[_FakeCompletion(token_ids=[*draft, custom_stop_id], text="hi")],
                final_output_type="text",
                finished=True,
            )

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=True),
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams(stop_token_ids=[custom_stop_id])],
        entry_stage_id=0,
        generate_fn=fake_generate,
    )
    assert gen is not None
    items = [item async for item in gen]

    assert closed == [True]
    assert calls == [prefix + draft, prefix]
    assert len(items) == 1
    assert items[0].outputs[0].token_ids == [*draft, custom_stop_id]
    assert items[0].outputs[0].text == "hi"


@pytest.mark.asyncio
async def test_turn_verify_custom_stop_outside_draft_still_hits_on_turn_stop_id():
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    custom_stop_id = 999
    calls: list[list[int]] = []

    async def fake_generate(prompt, sp_list):
        ids = list(prompt["prompt_token_ids"])
        calls.append(ids)
        yield _FakeOutput(
            prompt_token_ids=ids,
            outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
            prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
            final_output_type="text",
            finished=True,
        )

    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=True),
        request=_request("hi"),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": list(prefix)},
        sampling_params_list=[_FakeSamplingParams(stop_token_ids=[custom_stop_id])],
        entry_stage_id=0,
        generate_fn=fake_generate,
    )
    assert gen is not None
    items = [item async for item in gen]

    assert calls == [prefix + draft]
    assert len(items) == 1
    assert items[0].outputs[0].token_ids == [*draft, TURN_TTS_STOP_IDS[0]]
    assert items[0].outputs[0].text == "hi"


@pytest.mark.parametrize("raw_false", [False, 0, "false", "0", "FALSE", " false "])
def test_is_verify_enabled_parses_false_values_strictly(raw_false: Any):
    req = _request("hi", ctk={"minicpmo_verify_draft": raw_false})
    # Stage option unset: falsy/quoted-false request values must not enable verification.
    assert _is_verify_enabled(req, _engine_client(enabled=None)) is False
    # Stage option enabled: quoted-false request override must disable verification.
    assert _is_verify_enabled(req, _engine_client(enabled=True)) is False
    assert _is_verify_enabled(req, _engine_client(enabled="true")) is False
    # Stage option itself parses quoted-false values strictly.
    assert _is_verify_enabled(_request("hi"), _engine_client(enabled=raw_false)) is False

    prefix = [1, 2, TURN_TTS_BOS_ID]

    def noop(prompt, sp_list):
        raise AssertionError("generate_fn should not be called")

    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=req,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )


@pytest.mark.parametrize("raw_true", [True, 1, "true", "1", "TRUE", " true "])
def test_is_verify_enabled_parses_true_values_strictly(raw_true: Any):
    req = _request("hi", ctk={"minicpmo_verify_draft": raw_true})
    assert _is_verify_enabled(req, _engine_client(enabled=None)) is True
    assert _is_verify_enabled(req, _engine_client(enabled=False)) is True
    assert _is_verify_enabled(_request("hi"), _engine_client(enabled=raw_true)) is True
    # Explicit None in chat_template_kwargs falls back to the stage default.
    none_req = _request("hi", ctk={"minicpmo_verify_draft": None})
    assert _is_verify_enabled(none_req, _engine_client(enabled=raw_true)) is True


@pytest.mark.parametrize("invalid", ["yes", "no", "invalid", "", 2])
def test_is_verify_enabled_rejects_invalid_boolean_values(invalid: Any):
    with pytest.raises(ValueError, match="minicpmo_verify_draft"):
        _is_verify_enabled(_request("hi", ctk={"minicpmo_verify_draft": invalid}), _engine_client(enabled=False))
    with pytest.raises(ValueError, match="minicpmo_turn_greedy_verbatim_verify"):
        _is_verify_enabled(_request("hi"), _engine_client(enabled=invalid))
