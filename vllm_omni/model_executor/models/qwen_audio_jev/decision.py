# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Structured decision reader for Qwen-Audio-3.1-Jev-Tiny.

The model answers a question about one or two audio clips through three
decision heads instead of generating text: a ``choice`` head over 2-64 named
options, a ``noul`` head for the probability that a proposition is true, and
a ``score`` head over 2-10 ordered levels. This module turns requests of the
vLLM-Omni structured decisions API into the checkpoint's native packed prompt
and reads the pooled logits back into probabilities.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, ClassVar

import torch
from vllm.entrypoints.openai.decisions.question_types import (
    Question,
    StructuredDecisionError,
)
from vllm.entrypoints.openai.decisions.strategies import (
    DecisionLimits,
    QuestionRead,
    ReadContext,
    ReadStrategy,
)
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.pooling_params import PoolingParams
from vllm.tasks import SupportedTask

from vllm_omni.model_executor.models.qwen_audio_jev.processing import (
    AUDIO_PAD_TOKEN,
    DECISION_SPEC_KEY,
    DECISION_TOKEN,
    MAX_AUDIO_CLIPS,
)

logger = init_logger(__name__)

MODEL_NAME = "qwen-audio-jev"
STREAMING_DECISION_TOKEN = "<decide_streaming>"
SYSTEM_PROMPT = "You are an audio decision model. Base each answer on the supplied audio."
NOUL_DEFAULT_CRITERIA = {
    "true": "The proposition in the question is true.",
    "false": "The proposition in the question is false.",
}
AUDIO_ROLES = ("input", "reference", "comparison")
MAX_QUESTIONS = 64
MAX_SCORE_LEVELS = 10
MAX_CHOICE_OPTIONS = 64


def required_token_id(vocab: dict[str, int], token: str) -> int:
    """Return the id of a trained Jev token, rejecting unknown tokens."""
    token_id = vocab.get(token)
    if token_id is None:
        raise ValueError(f"The Qwen-Audio-3.1-Jev tokenizer is missing the trained token {token!r}")
    return int(token_id)


def build_jev_payload(
    question_id: str,
    task: str,
    instructions: str,
    criteria: Any,
    audio_state: dict[str, Any],
) -> dict[str, Any]:
    """Build the JSON request body the checkpoint was trained to read."""
    return {
        "state": audio_state,
        "model": MODEL_NAME,
        "questions": {question_id: {"type": task, "instructions": instructions, "criteria": criteria}},
    }


def build_jev_prompt_ids(
    tokenizer: Any,
    payload: dict[str, Any],
    num_audios: int,
    audio_pad_token_id: int,
) -> list[int]:
    """Pack the request JSON and audio placeholders into prompt token ids.

    Each audio attachment reserves a single ``<|audio_pad|>`` token between
    ``<|audio_start|>`` and ``<|audio_end|>``; the multimodal processor expands
    it to one placeholder per adapted audio frame. The prompt ends with the
    ``<decide>`` marker whose hidden state feeds the decision heads.
    """
    request_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if DECISION_TOKEN in request_text or STREAMING_DECISION_TOKEN in request_text:
        raise StructuredDecisionError("Question text must not contain a reserved decision token")
    encode = tokenizer.encode
    token_ids = list(encode(f"<|im_start|>system\n{SYSTEM_PROMPT}\n\n{request_text}<|im_end|>\n"))
    token_ids.extend(encode("<|im_start|>user\n"))
    audio_start = list(encode("<|audio_start|>"))
    audio_end = list(encode("<|audio_end|>"))
    for _ in range(num_audios):
        token_ids.extend(audio_start)
        token_ids.append(audio_pad_token_id)
        token_ids.extend(audio_end)
    token_ids.extend(encode(DECISION_TOKEN))
    return token_ids


def jev_question_spec(
    question: Question,
    *,
    max_choice_options: int = MAX_CHOICE_OPTIONS,
    max_score_levels: int = MAX_SCORE_LEVELS,
) -> tuple[str, Any, int]:
    """Translate one vLLM question into ``(task, criteria, option_count)``."""
    if not str(question.instructions).strip():
        raise StructuredDecisionError(f"question {question.id!r}: instructions must be a nonempty string")
    task = question.type.name
    options = question.options
    if task == "choice":
        if not 2 <= len(options) <= max_choice_options:
            raise StructuredDecisionError(
                f"question {question.id!r}: choice needs 2-{max_choice_options} options, got {len(options)}"
            )
        criteria: dict[str, str | None] = {}
        for option in options:
            name = str(option.name)
            description = option.description
            if not name.strip():
                raise StructuredDecisionError(f"question {question.id!r}: choice option names must be nonempty")
            if description is not None and not str(description).strip():
                raise StructuredDecisionError(
                    f"question {question.id!r}: choice option descriptions must be nonempty strings or null"
                )
            criteria[name] = None if description is None else str(description)
        return "choice", criteria, len(options)
    if task == "noul":
        if len(options) != 2:
            raise StructuredDecisionError(f"question {question.id!r}: noul needs a true and a false side")
        true_description = options[0].description
        false_description = options[1].description
        if true_description is None and false_description is None:
            return "noul", dict(NOUL_DEFAULT_CRITERIA), 1
        if (
            true_description is not None
            and false_description is not None
            and str(true_description).strip()
            and str(false_description).strip()
        ):
            return "noul", {"true": str(true_description), "false": str(false_description)}, 1
        raise StructuredDecisionError(
            f"question {question.id!r}: noul criteria must provide both true and false descriptions or neither"
        )
    if task == "score":
        if not 2 <= len(options) <= max_score_levels:
            raise StructuredDecisionError(
                f"question {question.id!r}: score needs 2-{max_score_levels} ordered levels, got {len(options)}"
            )
        levels = [str(option.name) for option in options]
        if any(not level.strip() for level in levels):
            raise StructuredDecisionError(f"question {question.id!r}: score levels must be nonempty strings")
        if len(set(levels)) != len(levels):
            raise StructuredDecisionError(f"question {question.id!r}: score levels must be distinct")
        return "score", levels, len(options)
    raise StructuredDecisionError(
        f"question {question.id!r}: Qwen-Audio-3.1-Jev answers choice, noul and score questions; got {task!r}"
    )


def parse_audio_state(state: str, num_audios: int) -> dict[str, Any]:
    """Validate the request state as Jev's audio attachment list.

    An empty state selects the default roles (``input`` for every clip).
    Otherwise the state must be the checkpoint's native
    ``{"audio": [{"id": "audio_0", "role": ...}, ...]}`` object matching the
    supplied clips in order.
    """
    if state in ("", "null", "{}"):
        return {"audio": [{"id": f"audio_{i}", "role": "input"} for i in range(num_audios)]}
    try:
        parsed = json.loads(state)
    except ValueError as exc:
        raise StructuredDecisionError(
            "state must be empty or an audio attachment list matching the audio field"
        ) from exc
    if not isinstance(parsed, dict) or set(parsed) != {"audio"} or not isinstance(parsed["audio"], list):
        raise StructuredDecisionError("state must be empty or {'audio': [{'id': 'audio_0', 'role': 'input'}]}")
    entries = parsed["audio"]
    if len(entries) != num_audios:
        raise StructuredDecisionError(
            f"state lists {len(entries)} audio attachment(s) but the request supplies {num_audios}"
        )
    normalized = []
    for index, entry in enumerate(entries):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"id", "role"}
            or entry["id"] != f"audio_{index}"
            or entry["role"] not in AUDIO_ROLES
        ):
            raise StructuredDecisionError(
                f"state.audio[{index}] must be {{'id': 'audio_{index}', 'role': one of {list(AUDIO_ROLES)}}}"
            )
        normalized.append({"id": entry["id"], "role": entry["role"]})
    return {"audio": normalized}


def decision_probabilities(task: str, logits: torch.Tensor, num_options: int) -> list[float]:
    """Convert raw decision-head logits into probabilities over the options."""
    values = logits.detach().to(torch.float32).reshape(-1)
    if task == "noul":
        if values.numel() != 1:
            raise ValueError(f"noul head returned {values.numel()} logits; expected 1")
        probability = torch.sigmoid(values[0]).item()
        return [probability, 1.0 - probability]
    if values.numel() < num_options:
        raise ValueError(f"{task} head returned {values.numel()} logits for {num_options} options")
    return torch.softmax(values[:num_options], dim=-1).tolist()


class JevDecisionStrategy(ReadStrategy):
    """Structured decision reader backed by the Jev pooling model."""

    task: ClassVar[SupportedTask] = "token_classify"
    modalities: frozenset[str] = frozenset({"audio"})

    def __init__(self, context: ReadContext) -> None:
        super().__init__(context)
        model_config = context.engine_client.model_config
        hf_config = model_config.hf_config
        self.tokenizer = context.online_renderer.renderer.get_tokenizer()
        vocab = self.tokenizer.get_vocab()
        self.audio_pad_token_id = required_token_id(vocab, AUDIO_PAD_TOKEN)
        required_token_id(vocab, DECISION_TOKEN)
        self.max_model_len = int(model_config.max_model_len)
        self.max_choice_options = min(MAX_CHOICE_OPTIONS, int(getattr(hf_config, "max_choice_options", 64)))
        self.max_score_levels = min(MAX_SCORE_LEVELS, int(getattr(hf_config, "max_score_levels", 10)))

    def limits(self) -> DecisionLimits:
        return DecisionLimits(
            max_questions=MAX_QUESTIONS,
            max_options=max(self.max_choice_options, self.max_score_levels),
            labeled=False,
        )

    def num_requests(self, questions: list[Question], joint: bool = False) -> int:
        """Admit one request slot because questions run sequentially."""
        del questions, joint
        return 1

    def render_state(self, state: Any) -> str:
        if state is None or state == "" or state == {}:
            return ""
        if isinstance(state, str):
            return state
        try:
            return json.dumps(state, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise StructuredDecisionError(f"state must be JSON-serializable: {exc}") from exc

    async def read(
        self,
        questions: list[Question],
        instructions: str | None,
        state: str,
        *,
        request_id: str,
        chat_template_kwargs: dict[str, Any] | None,
        lora_request: LoRARequest | None,
        priority: int,
        cache_salt: str | None = None,
        trace_headers: Any = None,
        media: Any = None,
    ) -> list[QuestionRead]:
        if instructions:
            raise StructuredDecisionError("Qwen-Audio-3.1-Jev reads a fixed prompt and takes no top-level instructions")
        if chat_template_kwargs:
            raise StructuredDecisionError("Qwen-Audio-3.1-Jev builds its own prompt and takes no chat_template_kwargs")
        media = dict(media or {})
        unsupported = set(media) - {"audio"}
        if unsupported:
            raise StructuredDecisionError(
                f"Qwen-Audio-3.1-Jev only takes audio inputs; got {', '.join(sorted(unsupported))}"
            )
        audio_urls = list(media.get("audio") or ())
        if not 1 <= len(audio_urls) <= MAX_AUDIO_CLIPS:
            raise StructuredDecisionError(
                f"audio: Qwen-Audio-3.1-Jev needs one or two audio clips, got {len(audio_urls)}"
            )
        audio_state = parse_audio_state(state, len(audio_urls))
        try:
            audio = list(await asyncio.gather(*(self._connector.fetch_audio_async(url) for url in audio_urls)))
        except ValueError as exc:
            raise StructuredDecisionError(f"audio: {exc}") from exc

        renderer = self.context.online_renderer.renderer
        reads: list[QuestionRead] = []
        for index, question in enumerate(questions):
            task, criteria, num_options = jev_question_spec(
                question,
                max_choice_options=self.max_choice_options,
                max_score_levels=self.max_score_levels,
            )
            payload = build_jev_payload(question.id, task, question.instructions, criteria, audio_state)
            prompt_ids = build_jev_prompt_ids(
                self.tokenizer,
                payload,
                len(audio_urls),
                self.audio_pad_token_id,
            )
            if len(prompt_ids) > self.max_model_len:
                raise StructuredDecisionError(
                    f"question {question.id!r}: prompt takes {len(prompt_ids)} tokens, "
                    f"more than max_model_len={self.max_model_len} before audio expansion"
                )
            prompt = TokensPrompt(
                prompt_token_ids=prompt_ids,
                multi_modal_data={"audio": audio},
            )
            if cache_salt is not None:
                prompt["cache_salt"] = cache_salt
            try:
                engine_input = await renderer.process_for_engine_async(prompt, time.time())
            except ValueError as exc:
                raise StructuredDecisionError(str(exc)) from exc
            expanded_ids = engine_input.get("prompt_token_ids") or prompt_ids
            if len(expanded_ids) > self.max_model_len:
                raise StructuredDecisionError(
                    f"question {question.id!r}: expanded prompt takes {len(expanded_ids)} tokens, "
                    f"more than max_model_len={self.max_model_len}"
                )
            pooling_params = PoolingParams(
                task=self.task,
                use_activation=False,
                extra_kwargs={DECISION_SPEC_KEY: {"task": task, "num_options": num_options}},
            )
            result = None
            async for result in self.context.engine_client.encode(
                engine_input,
                pooling_params,
                f"{request_id}-{index}",
                lora_request=lora_request,
                trace_headers=trace_headers,
                priority=priority,
            ):
                pass
            if result is None:
                raise ValueError(f"question {question.id!r}: the Jev decision model returned no output")
            error = getattr(result, "error", None)
            if error is not None:
                message = getattr(error, "message", None) or str(error)
                raise ValueError(f"question {question.id!r}: the Jev decision model failed: {message}")
            logits = torch.as_tensor(getattr(result.outputs, "data", result.outputs))
            probabilities = decision_probabilities(task, logits, num_options)
            input_tokens = len(expanded_ids)
            reads.append(
                QuestionRead(
                    probs=probabilities,
                    label_mass=1.0,
                    argmax_is_label=True,
                    input_tokens=input_tokens,
                )
            )
        return reads


def register_jev_decision_strategy() -> bool:
    """Register the Jev reader in vLLM's structured decisions registry."""
    try:
        from vllm.entrypoints.openai.decisions import strategies
    except ImportError:
        logger.warning("vLLM structured decisions API is unavailable; skipping Jev decision registration")
        return False
    strategies.READ_STRATEGIES["JevForAudioDecision"] = JevDecisionStrategy
    return True


__all__ = [
    "DECISION_SPEC_KEY",
    "DECISION_TOKEN",
    "JevDecisionStrategy",
    "MODEL_NAME",
    "SYSTEM_PROMPT",
    "build_jev_payload",
    "build_jev_prompt_ids",
    "decision_probabilities",
    "jev_question_spec",
    "parse_audio_state",
    "register_jev_decision_strategy",
    "required_token_id",
]
