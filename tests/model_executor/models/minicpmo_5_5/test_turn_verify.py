# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for lossless one-pass greedy verbatim verification."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_BOS_ID, TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.turn_verify import (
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
    logits_processors: Any = None
    bad_words_token_ids: Any = None
    prompt_token_id_logprobs: Any = None
    skip_special_tokens: bool = True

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
            logits_processors=self.logits_processors,
            bad_words_token_ids=self.bad_words_token_ids,
            prompt_token_id_logprobs=self.prompt_token_id_logprobs,
            skip_special_tokens=self.skip_special_tokens,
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
    enabled: bool | str = True,
    max_model_len: int = 4096,
    model_arch: str = "MiniCPMO55OmniForConditionalGeneration",
    session_mode: str = "turn",
) -> Any:
    stage0 = SimpleNamespace(
        model_arch=model_arch,
        runtime_config=SimpleNamespace(additional_config={"minicpmo_turn_greedy_verbatim_verify": enabled}),
        model_config=SimpleNamespace(max_model_len=max_model_len, session_mode=session_mode),
    )
    return SimpleNamespace(stage_configs=[stage0])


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
        modalities=["text", "audio"],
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
    seen_calls: list[tuple[list[int], _FakeSamplingParams]] = []

    async def fake_generate(prompt, sp_list):
        seen_calls.append((list(prompt["prompt_token_ids"]), sp_list[0]))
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
    assert seen_calls[0][0] == prefix + draft
    assert seen_calls[0][1].max_tokens == 1
    assert seen_calls[0][1].prompt_logprobs == 1
    assert seen_calls[0][1].prompt_logprob_start == len(prefix) - 1

    assert len(items) == 2
    assert items[0].prompt_token_ids == prefix
    assert items[0].prompt_logprobs is None
    assert items[0].outputs[0].token_ids == draft + [TURN_TTS_STOP_IDS[0]]
    assert items[0].outputs[0].text == "hi"
    assert items[1] is audio_out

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


@pytest.mark.parametrize(
    ("stage", "override", "enabled"),
    [
        ("false", None, False),
        ("0", None, False),
        ("true", None, True),
        (True, "false", False),
        (True, "0", False),
        (True, "invalid", False),
        (False, "1", True),
    ],
)
def test_turn_verify_flag_precedence(stage, override, enabled):
    ctk = {} if override is None else {"minicpmo_verify_draft": override}
    gen = maybe_create_turn_greedy_verify_generator(
        engine_client=_engine_client(enabled=stage),
        request=_request("hi", ctk=ctk),
        tokenizer=_FakeTokenizer(),
        engine_prompt={"prompt_token_ids": [1, 2, TURN_TTS_BOS_ID]},
        sampling_params_list=[_FakeSamplingParams()],
        entry_stage_id=0,
        generate_fn=lambda *_: pytest.fail("gating must not generate"),
    )
    assert (gen is not None) is enabled


def test_only_turn_tts_selects_verification():
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import (
        MINICPMO_5_5_AUDIO_PIPELINE,
        MINICPMO_5_5_THINKER_ONLY_PIPELINE,
        MINICPMO_5_5_TURN_PIPELINE,
    )

    for pipeline in (MINICPMO_4_5_PIPELINE, MINICPMO_5_5_AUDIO_PIPELINE, MINICPMO_5_5_THINKER_ONLY_PIPELINE):
        assert pipeline.chat_generate_hook is None
    path = MINICPMO_5_5_TURN_PIPELINE.chat_generate_hook
    assert path and resolve_obj_by_qualname(path) is maybe_create_turn_greedy_verify_generator
    request = _request("hi", ctk={"minicpmo_verify_draft": True})
    request.modalities = ["text"]
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(),
            request=request,
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": [1, 2, TURN_TTS_BOS_ID]},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=lambda *_: pytest.fail("text-only requests bypass the verifier"),
        )
        is None
    )


def test_turn_verify_gating_rejects_ineligible_requests():
    prefix = [1, 2, TURN_TTS_BOS_ID]

    def noop(prompt, sp_list):
        raise AssertionError("generate_fn should not be called")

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


def test_turn_verify_model_session_and_sampling_guards():
    prefix = [1, 2, TURN_TTS_BOS_ID]

    def noop(prompt, sp_list):
        raise AssertionError("generate_fn should not be called")

    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True, model_arch="Qwen2_5OmniForConditionalGeneration"),
            request=_request("hi", ctk={"minicpmo_verify_draft": True}),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True, session_mode="duplex"),
            request=_request("hi", ctk={"minicpmo_verify_draft": True}),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    assert (
        maybe_create_turn_greedy_verify_generator(
            engine_client=_engine_client(enabled=True),
            request=_request("hi", ctk={"minicpmo_verify_draft": False}),
            tokenizer=_FakeTokenizer(),
            engine_prompt={"prompt_token_ids": prefix},
            sampling_params_list=[_FakeSamplingParams()],
            entry_stage_id=0,
            generate_fn=noop,
        )
        is None
    )
    for sp in (
        _FakeSamplingParams(logits_processors=[object()]),
        _FakeSamplingParams(bad_words_token_ids=[[1]]),
        _FakeSamplingParams(prompt_token_id_logprobs=[1]),
        _FakeSamplingParams(skip_special_tokens=False),
    ):
        assert (
            maybe_create_turn_greedy_verify_generator(
                engine_client=_engine_client(enabled=True),
                request=_request("hi"),
                tokenizer=_FakeTokenizer(),
                engine_prompt={"prompt_token_ids": prefix},
                sampling_params_list=[sp],
                entry_stage_id=0,
                generate_fn=noop,
            )
            is None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "non_stop_token",
        "rank_not_one_single_entry",
        "finish_reason_length",
        "audio_before_text_hit",
        "audio_before_text_miss",
    ],
)
async def test_turn_verify_edge_outcomes_and_audio_buffering(case: str):
    prefix = [1, 2, TURN_TTS_BOS_ID]
    draft = [ord("h"), ord("i")]
    early_audio = _FakeOutput(prompt_token_ids=[], outputs=[], final_output_type="audio", audio="early")
    fallback_out = _FakeOutput(
        prompt_token_ids=prefix,
        outputs=[_FakeCompletion(token_ids=[99, TURN_TTS_STOP_IDS[0]], text="fallback")],
    )
    calls = 0

    async def fake_generate(prompt, sp_list):
        nonlocal calls
        calls += 1
        ids = list(prompt["prompt_token_ids"])
        if calls == 1:
            if case == "non_stop_token":
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[ord("!")])],
                    prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
                )
            elif case == "rank_not_one_single_entry":
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
                    prompt_logprobs=[
                        None,
                        None,
                        None,
                        _lp_rank1(draft[0]),
                        {draft[1]: SimpleNamespace(rank=2, logprob=-0.5)},
                    ],
                )
            elif case == "finish_reason_length":
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]], finish_reason="length")],
                    prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
                )
            elif case == "audio_before_text_hit":
                yield early_audio
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[TURN_TTS_STOP_IDS[0]])],
                    prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
                )
            else:
                yield early_audio
                yield _FakeOutput(
                    prompt_token_ids=ids,
                    outputs=[_FakeCompletion(token_ids=[ord("!")])],
                    prompt_logprobs=[None, None, None, _lp_rank1(draft[0]), _lp_rank1(draft[1])],
                )
        else:
            yield fallback_out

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
    if case == "audio_before_text_hit":
        assert calls == 1
        assert len(items) == 2
        assert items[0].final_output_type == "text" and items[0].outputs[0].text == "hi"
        assert items[1] is early_audio
    else:
        assert calls == 2
        assert items == [fallback_out]
