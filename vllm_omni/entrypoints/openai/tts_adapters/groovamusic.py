# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online GroovaMusic Producer. The optional score is an internal text request."""

import asyncio
import copy
import json
import secrets
from functools import cached_property
from pathlib import Path

from tokenizers import Tokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, resolve_stage_model_path


@register_tts_adapter
class GroovaMusicAdapter(ARTTSAdapter):
    name = "groovamusic"
    supports_temperature = False
    stage_keys = frozenset({"groovamusic"})
    model_archs = frozenset({"GroovaMusicForConditionalGeneration"})
    max_new_tokens_min = 11
    max_new_tokens_max = 2500

    @cached_property
    def assets(self):
        path = resolve_stage_model_path(self.engine)
        if not path:
            raise ValueError("Missing GroovaMusic stage model path")
        root = Path(path) / "groova"
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        tokens = json.loads((root / "tokenizer_config.json").read_text())["groova_special_tokens"]
        return tokenizer, tokens

    async def warmup(self):
        await asyncio.to_thread(lambda: self.assets)

    def validate(self, request):
        if not (request.instructions or "").strip() or not (request.input or "").strip():
            return "GroovaMusic requires instructions (style) and input (lyrics)"
        extra = request.extra_params or {}
        if extra.keys() - {"cot"} or not isinstance(extra.get("cot", False), bool):
            return "GroovaMusic accepts only a boolean extra_params.cot"
        if request.ref_audio or request.speaker_embedding:
            return "GroovaMusic does not support reference audio or speaker embeddings"
        return self._validate_max_new_tokens(request)

    async def _score(self, ids, end, budget, request):
        # ABC is submitted before the speech handler marks the audio request.
        extra_args: dict[str, str | bool] = {"groova_phase": "abc"}
        if request.seed is not None and request.seeded_isolation:
            extra_args["omni_user_seed"] = True
        key = "groova-abc-" + secrets.token_hex(12)
        sp = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            max_tokens=budget,
            seed=request.seed if request.seed is not None else 42,
            stop_token_ids=[end],
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            extra_args=extra_args,
        )
        tokens = []
        # A single audio stage still carries CompletionOutput.token_ids.
        # Request the stage's default modality rather than routing to a text stage.
        async for result in self.engine.generate(
            prompt={"prompt_token_ids": ids}, request_id=key, sampling_params_list=[sp]
        ):
            out = getattr(result, "request_output", result)
            if out.outputs:
                tokens = list(out.outputs[0].token_ids)
        if tokens and tokens[-1] == end:
            tokens.pop()
        if not tokens or any(t < 0 or t >= 151643 for t in tokens):
            raise ValueError("Invalid or missing GroovaMusic ABC token sequence")
        return tokens

    async def build(self, request, sampling_params_list, has_inline_ref_audio):
        tok, s = self.assets
        cfg = self.engine.model_config.hf_config
        lyrics = tok.encode(request.input).ids
        if not lyrics or lyrics[0] != s["lyrics_start_token"]:
            lyrics.insert(0, s["lyrics_start_token"])
        if lyrics[-1] != s["lyrics_end_token"]:
            lyrics.append(s["lyrics_end_token"])
        ids = [s["style_start_token"], *tok.encode(request.instructions).ids, s["style_end_token"], *lyrics]
        cot = (request.extra_params or {}).get("cot", False)
        limit = min(cfg.max_position_embeddings, self.engine.model_config.max_model_len)
        audio = request.max_new_tokens or self.max_new_tokens_max
        if len(ids) + 1 + audio > limit:
            raise ValueError("GroovaMusic prompt and audio exceed max_model_len")
        if cot:
            budget = min(3000, cfg.abc_max_tokens, limit - len(ids) - audio - 3)
            if budget < 1 or not cfg.abc_enabled:
                raise ValueError("GroovaMusic ABC unavailable or no context remaining")
            ids.append(s["abc_start_token"])
            ids.extend(await self._score(ids.copy(), s["abc_end_token"], budget, request))
            ids.append(s["abc_end_token"])
        ids.append(s["audio_start_token"])
        return PreparedRequest(prompt={"prompt_token_ids": ids}, tts_params={}, model_type=self.name)

    def apply_sampling_overrides(self, sampling_params_list, request, prompt=None, request_id=None):
        params = copy.deepcopy(sampling_params_list)
        params[0] = SamplingParams(
            temperature=0,
            max_tokens=request.max_new_tokens or self.max_new_tokens_max,
            stop_token_ids=[1],
            output_kind=sampling_params_list[0].output_kind,
            ignore_eos=True,
            detokenize=False,
            seed=request.seed if request.seed is not None else 42,
            extra_args={"groova_phase": "audio"},
        )
        return params
