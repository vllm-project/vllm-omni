# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ACE-Music-V1-Flash serving adapter for ``/v1/audio/speech``.

Maps ``instructions`` (music style caption) + ``input`` (lyrics or ``[Instrumental]``)
through Stage 0 (plan -> optional ABC score -> music tokens) and Stage 1 (2B DiT +
48 kHz stereo SpecDecoder) with streaming support.
"""

from __future__ import annotations

import copy
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any

from transformers import AutoTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    PreparedRequest,
    SpeechServingContext,
)
from vllm_omni.model_executor.models.ace_music_flash.constants import (
    MAX_CODE_NEW_TOKENS,
    MAX_DURATION_SECONDS,
    MAX_PROMPT_CHARS,
    PENALTY_EXTRA_ARG,
    SAMPLING_DEFAULTS,
    STAGE_HISTORY_EXTRA_ARG,
    STAGE_TOKEN_LIMITS,
    VOCAB_LIMIT_EXTRA_ARG,
    WINDOW_EXTRA_ARG,
)
from vllm_omni.model_executor.models.ace_music_flash.contract import (
    Condition,
    automatic_code_generation_budget,
    build_abc_prompt,
    build_condition_from_plan,
    build_music_prompt,
    build_plan_prompt,
    code_generation_budget,
    completed_abc_prefix,
    cot_retry_seed,
    cot_stop_token_ids,
    extract_cot,
    parse_cot_metadata,
    stop_token_ids,
    validate_music_tokenizer,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


_INTERNAL_EXTRA_ARGS = frozenset(
    {
        "ace_stage",
        "ace_condition_json",
        "ace_music_token_start",
        "ace_music_token_end",
        VOCAB_LIMIT_EXTRA_ARG,
        PENALTY_EXTRA_ARG,
        WINDOW_EXTRA_ARG,
        STAGE_HISTORY_EXTRA_ARG,
    }
)


@register_tts_adapter
class AceMusicFlashAdapter(ARTTSAdapter):
    """Caption (``instructions``) + lyrics (``input``) -> 48 kHz stereo song."""

    name = "ace_music_v1_flash"
    stage_keys = frozenset({"ace_music_flash_ar"})
    model_archs = frozenset({"AceMusicFlashARForConditionalGeneration"})
    supports_temperature = False
    max_new_tokens_min = 2
    max_new_tokens_max = MAX_CODE_NEW_TOKENS

    def __init__(self, ctx: SpeechServingContext) -> None:
        super().__init__(ctx)
        self._cached_tokenizer: PreTrainedTokenizerBase | None = None
        self._music_range: tuple[int, int] | None = None

    def _tokenizer(self) -> PreTrainedTokenizerBase:
        if self._cached_tokenizer is None:
            engine = self.ctx.engine_client
            assert engine is not None
            model_path = Path(engine.model_config.model)
            tok_path = model_path / "lm" if (model_path / "lm").is_dir() else model_path
            self._cached_tokenizer = AutoTokenizer.from_pretrained(str(tok_path), extra_special_tokens={})
            self._music_range = validate_music_tokenizer(self._cached_tokenizer)
        return self._cached_tokenizer

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        caption = (request.instructions or "").strip()
        if not caption:
            return "ACE-Music-V1-Flash requires 'instructions' carrying the song style caption"
        lyrics = (request.input or "").strip()
        if len(caption) + len(lyrics) > MAX_PROMPT_CHARS:
            return f"Combined 'instructions' and 'input' length exceeds {MAX_PROMPT_CHARS} characters"
        if request.duration_seconds is not None:
            if not 0.08 <= float(request.duration_seconds) <= MAX_DURATION_SECONDS:
                return f"'duration_seconds' must be in [0.08, {MAX_DURATION_SECONDS}]"
        extra = request.extra_params or {}
        score = extra.get("score")
        if score is not None and not isinstance(score, str):
            return "'extra_params.score' must be a string"
        plan = extra.get("plan")
        if plan is not None and not isinstance(plan, str):
            return "'extra_params.plan' must be a string"
        return self._validate_max_new_tokens(request)

    async def _run_text_stage(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        stage1_sampling_params: SamplingParams | None,
        request_id: str,
    ) -> list[int]:
        """Run Stage 0 only (output_modalities=['text']) for plan or ABC score sub-stages."""
        engine = self.ctx.engine_client
        assert engine is not None
        sp0 = copy.deepcopy(sampling_params)
        if hasattr(sp0, "output_kind"):
            sp0.output_kind = RequestOutputKind.FINAL_ONLY
        sp_list = [sp0, stage1_sampling_params] if stage1_sampling_params is not None else [sp0]
        final_ids: list[int] = []
        async for res in engine.generate(
            prompt={"prompt_token_ids": prompt_token_ids},
            request_id=request_id,
            sampling_params_list=sp_list,
            output_modalities=["text"],
        ):
            out = getattr(res, "request_output", res)
            outputs = getattr(out, "outputs", None)
            if outputs:
                final_ids = list(outputs[0].token_ids)
        return final_ids

    async def build(
        self,
        request: OpenAICreateSpeechRequest,
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        del has_inline_ref_audio
        tok = self._tokenizer()
        assert self._music_range is not None
        first_music, last_music = self._music_range

        caption = (request.instructions or "").strip()
        lyrics = (request.input or "").strip()
        extra = request.extra_params or {}
        use_abc = bool(extra.get("abc", False))
        seed = int(request.seed) if request.seed is not None else secrets.randbits(31)
        requested_duration = float(request.duration_seconds) if request.duration_seconds is not None else None
        base_sp = copy.deepcopy(sampling_params_list[0])
        stage1_sp = copy.deepcopy(sampling_params_list[1]) if len(sampling_params_list) > 1 else None

        # Step 1: Run plan stage (or construct minimal plan if caller supplies skip_plan=True).
        plan_text = extra.get("plan")
        condition: Condition | None = None
        if not isinstance(plan_text, str) or not plan_text.strip():
            plan_prompt = build_plan_prompt(caption, lyrics, use_abc=use_abc)
            plan_prompt_ids = tok.encode(plan_prompt, add_special_tokens=False)
            plan_stops = sorted(cot_stop_token_ids(tok))
            plan_cfg = SAMPLING_DEFAULTS["plan"]
            meta: dict[str, Any] = {}
            last_error: Exception | None = None
            for attempt in range(5):
                sp = copy.deepcopy(base_sp)
                sp.seed = cot_retry_seed(seed, attempt)
                sp.max_tokens = STAGE_TOKEN_LIMITS["plan"]
                sp.temperature = float(plan_cfg["temperature"])
                sp.top_k = int(plan_cfg["top_k"])
                sp.top_p = float(plan_cfg["top_p"])
                sp.stop_token_ids = plan_stops
                sp.detokenize = False
                sp.extra_args = {"ace_stage": "plan"}
                gen_ids = await self._run_text_stage(plan_prompt_ids, sp, stage1_sp, f"ace-plan-{secrets.token_hex(6)}")
                decoded = tok.decode(gen_ids, skip_special_tokens=False)
                # Mirror upstream stages.py:462-463: if stopped at </think> without
                # appending the stop token, close the think block before parsing.
                if "</think>" not in decoded and "<think>" in decoded and len(gen_ids) < sp.max_tokens:
                    decoded = decoded + "</think>"
                extracted, complete = extract_cot(decoded)
                if not complete:
                    last_error = ValueError("ACE-Music plan stage did not close </think>")
                    continue
                try:
                    meta = parse_cot_metadata(extracted)
                    if requested_duration is None:
                        # Validate duration is present & parseable just like upstream stages.py:480.
                        automatic_code_generation_budget(meta, units_per_second=1)
                    plan_text = extracted
                    break
                except (ValueError, TypeError) as exc:
                    last_error = exc
                    continue
            if not plan_text:
                raise RuntimeError(
                    "ACE-Music plan stage failed to produce valid CoT metadata after 5 attempts"
                ) from last_error
            condition, duration_s = build_condition_from_plan(
                meta,
                caption=caption,
                lyrics=lyrics,
                requested_duration=requested_duration,
            )
        else:
            meta = parse_cot_metadata(plan_text)
            condition, duration_s = build_condition_from_plan(
                meta,
                caption=caption,
                lyrics=lyrics,
                requested_duration=requested_duration,
            )

        # Step 2: Optional ABC score stage (with text-only vocab mask + window penalty).
        abc_score: str | None = extra.get("score")
        if use_abc and not abc_score:
            abc_prompt = build_abc_prompt(caption, lyrics, plan_text)
            abc_ids = tok.encode(abc_prompt, add_special_tokens=False)
            abc_cfg = SAMPLING_DEFAULTS["abc"]
            text_limit = tok.convert_tokens_to_ids("<|endoftext|>")
            sp = copy.deepcopy(base_sp)
            sp.seed = seed
            sp.max_tokens = STAGE_TOKEN_LIMITS["abc"]
            sp.temperature = float(abc_cfg["temperature"])
            sp.top_k = int(abc_cfg["top_k"])
            sp.top_p = float(abc_cfg["top_p"])
            sp.stop = ["</abc>"]
            sp.include_stop_str_in_output = True
            sp.detokenize = True
            sp.extra_args = {
                "ace_stage": "abc",
                VOCAB_LIMIT_EXTRA_ARG: int(text_limit),
                PENALTY_EXTRA_ARG: float(abc_cfg["penalty"]),
                WINDOW_EXTRA_ARG: int(abc_cfg["window"]),
                STAGE_HISTORY_EXTRA_ARG: 0,
            }
            gen_ids = await self._run_text_stage(abc_ids, sp, stage1_sp, f"ace-abc-{secrets.token_hex(6)}")
            raw_abc = tok.decode(gen_ids, skip_special_tokens=False)
            if "</abc>" in raw_abc:
                abc_score = raw_abc[: raw_abc.index("</abc>") + len("</abc>")]
            else:
                complete_bars = completed_abc_prefix(raw_abc)
                abc_score = (complete_bars + "\n</abc>") if complete_bars else None
                if abc_score is None:
                    use_abc = False

        # Step 3: Build final music-token prompt handed to Stage 0 -> Stage 1 (streaming).
        music_prompt = build_music_prompt(
            caption,
            lyrics,
            plan_text,
            use_abc=use_abc,
            abc_score=abc_score,
        )
        music_prompt_ids = tok.encode(music_prompt, add_special_tokens=False)
        if request.max_new_tokens is not None:
            max_music_tokens = int(request.max_new_tokens)
        elif requested_duration is not None:
            max_music_tokens = code_generation_budget(duration_s)
        else:
            max_music_tokens = code_generation_budget(MAX_DURATION_SECONDS)
        cond_json = condition.to_json()

        return PreparedRequest(
            prompt={
                "prompt_token_ids": music_prompt_ids,
                "additional_information": {
                    "ace_condition_json": [cond_json],
                    "ace_music_max_tokens": [max_music_tokens],
                    "ace_seed": [seed],
                },
            },
            tts_params={
                "ace_music_max_tokens": max_music_tokens,
                "ace_seed": seed,
                "ace_music_token_start": first_music,
                "ace_music_token_end": last_music,
                "ace_condition_json": cond_json,
            },
            model_type=self.name,
        )

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: OpenAICreateSpeechRequest,
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        del request, request_id
        tok = self._tokenizer()
        assert self._music_range is not None
        first_music, last_music = self._music_range
        params = copy.deepcopy(sampling_params_list)
        music_cfg = SAMPLING_DEFAULTS["music"]
        sp0 = params[0]
        add_info = (prompt or {}).get("additional_information") or {}
        max_tokens_list = add_info.get("ace_music_max_tokens")
        if max_tokens_list:
            sp0.max_tokens = int(max_tokens_list[0])
        seed_list = add_info.get("ace_seed")
        if seed_list:
            sp0.seed = int(seed_list[0]) + 1
        sp0.temperature = float(music_cfg["temperature"])
        sp0.top_k = int(music_cfg["top_k"])
        sp0.top_p = float(music_cfg["top_p"])
        sp0.stop_token_ids = sorted(stop_token_ids(tok))
        sp0.detokenize = False
        extra = {k: v for k, v in (sp0.extra_args or {}).items() if k not in _INTERNAL_EXTRA_ARGS}
        extra.update(
            {
                "ace_stage": "music",
                PENALTY_EXTRA_ARG: float(music_cfg["penalty"]),
                WINDOW_EXTRA_ARG: int(music_cfg["window"]),
                STAGE_HISTORY_EXTRA_ARG: 0,
                "ace_music_token_start": first_music,
                "ace_music_token_end": last_music,
            }
        )
        sp0.extra_args = extra
        if len(params) > 1:
            sp1 = params[1]
            if seed_list:
                sp1.seed = int(seed_list[0])
            if int(getattr(sp1, "max_tokens", 0) or 0) < 4096:
                sp1.max_tokens = 4096
        return params


__all__ = ["AceMusicFlashAdapter"]
