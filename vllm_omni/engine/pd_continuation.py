# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The logical generation state handed from a PD producer to its consumer."""

from __future__ import annotations

import copy
import logging
import math
from typing import Any

import msgspec

PD_RESUME_KEY = "pd_resume_from_prefill"
PD_PREFILL_KEY = "pd_prefill_one_token"
PD_SAMPLING_TEMPERATURE_KEY = "temperature"

logger = logging.getLogger(__name__)


def apply_pd_sampling_intent(sp: Any, extra_args: dict[str, Any] | None = None) -> None:
    """Mirror a client temperature intent onto one PD AR sampling params object.

    The images protocol can carry the client's temperature only in
    ``extra_args``. Apply it before the prefill is admitted and again to the
    rebuilt decode params, so the first-token draw and the continuation stream
    share the same client intent. Explicit extra_args intent is authoritative in
    both directions (including rewrites to greedy temperature zero).
    """
    extra = extra_args if extra_args is not None else (getattr(sp, "extra_args", None) or {})
    raw_temperature = (extra or {}).get(PD_SAMPLING_TEMPERATURE_KEY)
    if raw_temperature is None or not hasattr(sp, "temperature"):
        return
    try:
        temperature = float(raw_temperature)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid PD sampling temperature %r", raw_temperature)
        return
    if not math.isfinite(temperature) or temperature < 0:
        logger.warning("Ignoring invalid PD sampling temperature %r", raw_temperature)
        return
    if getattr(sp, "temperature", None) == temperature:
        return
    sp.temperature = temperature
    if temperature <= 1e-5:
        # Match SamplingParams.__post_init__'s greedy-sampling invariant.
        sp.top_p = 1.0
        sp.top_k = 0
        sp.min_p = 0.0


def apply_pd_sampling_intent_to_pair(sampling_params_list: list[Any], pair: tuple[int, int] | None) -> None:
    """Apply the client temperature intent to both halves of a PD AR split.

    Replace each half with a private clone before changing it: the incoming
    objects may be engine defaults or caller-owned request params. Cloning also
    preserves any intent carried by P before the D-owned resume contract
    replaces P during PD resolution.
    """
    if pair is None:
        return
    p_id, d_id = pair
    temperature: Any = None
    for index in (d_id, p_id):
        if index >= len(sampling_params_list):
            continue
        extra = getattr(sampling_params_list[index], "extra_args", None) or {}
        if extra.get(PD_SAMPLING_TEMPERATURE_KEY) is not None:
            temperature = extra[PD_SAMPLING_TEMPERATURE_KEY]
            break
    if temperature is None:
        return
    for index in (p_id, d_id):
        if index < len(sampling_params_list):
            params = sampling_params_list[index]
            if hasattr(params, "clone"):
                params = params.clone()
            else:
                params = copy.deepcopy(params)
            apply_pd_sampling_intent(params, {PD_SAMPLING_TEMPERATURE_KEY: temperature})
            sampling_params_list[index] = params


def is_pd_prefill_params(params) -> bool:
    """True when the request acts as the PD prefill (P) side.

    The resumable-decode client flag (pd_resume_from_prefill) doubles as the
    P-side marker: the producer of a resume-KV handoff is by definition the
    prefill. This is the single source of truth for P-side PD semantics.
    """
    extra = getattr(params, "extra_args", None) or {}
    return bool(extra.get(PD_PREFILL_KEY) or extra.get(PD_RESUME_KEY))


class PDContinuation(msgspec.Struct):
    prompt_len: int
    token_ids: list[int]
    # Filled by the output processor before admission, using its tokenizer.
    stop_string: str | None = None

    def validate(self, prompt_ids: list[int] | None) -> None:
        # v0.34 passes an np.ndarray here (EngineCoreRequest.prompt_token_ids);
        # bool(np.array) is ambiguous, and the empty check is a None/length one.
        if prompt_ids is None or len(prompt_ids) != self.prompt_len:
            raise ValueError("PD continuation must retain the complete original prompt")
        if len(self.token_ids) != 1 or type(self.token_ids[0]) is not int or self.token_ids[0] < 0:
            raise ValueError("PD continuation requires exactly one producer output token")

    @classmethod
    def from_output(cls, output, prompt_ids: list[int]) -> PDContinuation:
        completions = getattr(output, "outputs", None) or []
        if len(completions) != 1:
            raise ValueError("PD continuation requires one prefill completion")
        completion = completions[0]
        if getattr(completion, "finish_reason", None) != "length":
            raise ValueError("PD producer did not complete the KV handoff")
        token_ids = getattr(completion, "cumulative_token_ids", None)
        if token_ids is None:
            token_ids = completion.token_ids
        result = cls(
            len(prompt_ids),
            list(token_ids),
        )
        result.validate(prompt_ids)
        return result


def validate_pd_sampling(params) -> None:
    """Single-output continuation with a fixed request seed for random sampling."""
    if params.n != 1:
        raise ValueError("PD first-token continuation requires n=1")
    if params.temperature != 0 and params.seed is None:
        raise ValueError("PD random sampling requires an explicit fixed seed")
    if params.logprobs is not None or params.prompt_logprobs is not None:
        raise ValueError("PD first-token continuation does not yet transfer logprobs")
    if getattr(params, "structured_outputs", None) is not None:
        raise ValueError("PD first-token continuation does not yet transfer grammar state")


def initial_output_tokens(request) -> list[int]:
    """Only continuation requests can arrive at a worker with output history."""
    if getattr(request, "pd_continuation", None) is None:
        return []
    return list(request.output_token_ids)


def prepend_initial_output(request, token_ids: list[int], stopped: bool) -> list[int]:
    """Emit imported output once, without appending it to model history twice."""
    if getattr(request, "pd_output_prefix_pending", False) and (token_ids or stopped):
        request.pd_output_prefix_pending = False
        return list(request.pd_continuation.token_ids) + list(token_ids)
    return token_ids
