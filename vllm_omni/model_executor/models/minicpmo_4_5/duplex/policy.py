# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from transformers import PreTrainedTokenizerBase

# Server-owned token IDs appended after the media in one native input unit.
APPEND_TEXT_TOKEN_IDS_KEY = "duplex_append_text_token_ids"
# Server-owned control carried on one append, echoed as row-local output metadata.
INTERRUPTION_KEY = "duplex_interruption"


@dataclass(kw_only=True)
class MiniCPMO45TurnState:
    """The native turn latches needed both while decoding and when cutting a replay."""

    current_turn_ended: bool = True
    pending_speech_context: bool = False
    pending_speech_response_open: bool = False
    explicit_response_awaiting_content: bool = False
    interrupted_turn: bool = False

    def interrupt(self) -> None:
        """Close the answer, retaining input, generated history and decoder KV."""
        self.current_turn_ended = True
        self.pending_speech_context = False
        self.pending_speech_response_open = False
        self.explicit_response_awaiting_content = False
        self.interrupted_turn = True

    def observe_text_prefill(self, *, force_listen: bool, backend_result: bool) -> None:
        """Apply the newly accepted client text or delegated result before sampling."""
        self.pending_speech_context = True
        if backend_result or (self.current_turn_ended and not force_listen):
            self.current_turn_ended = False
            self.pending_speech_response_open = True


def record_turn_sample(
    state: MiniCPMO45TurnState, sampled: int, token_ids: dict[str, int], payload: dict, *, terminator: bool
) -> None:
    if terminator:
        opening = getattr(state, "explicit_response_awaiting_content", False)
        if sampled == token_ids.get("listen_token_id") and (
            payload.get("force_listen") is True
            or opening
            or getattr(state, "allow_speech_interruption", False)
            or getattr(state, "keep_listen_on_speech", False)
        ):
            state.current_turn_ended = True
            state.explicit_response_awaiting_content = False
            state.pending_speech_response_open = False
    elif sampled == token_ids.get("turn_eos_token_id"):
        state.current_turn_ended = True
        state.explicit_response_awaiting_content = False
        state.pending_speech_response_open = False
    else:
        state.interrupted_turn = False
        # A seeded prefix can open a response before tts_bos. Its pending
        # input stays available until the first content token is accepted.
        opening = getattr(state, "pending_speech_response_open", False)
        ended = getattr(state, "current_turn_ended", True)
        if (
            sampled == token_ids.get("tts_bos_token_id")
            and (ended or opening)
            and getattr(state, "pending_speech_context", False)
        ):
            state.pending_speech_response_open = True
        elif opening or ended:
            state.pending_speech_response_open = False
            state.pending_speech_context = False
        if sampled != token_ids.get("tts_bos_token_id"):
            state.explicit_response_awaiting_content = False
        state.current_turn_ended = False


def accepted_tool_spans(total: int, lengths: tuple[int, ...], start: int, stop: int) -> list[tuple[int, int]]:
    """Intersect the accepted rows with whole backend frames at the end of a prefill."""
    cursor = total - sum(lengths)
    spans = []
    for size in lengths:
        if start <= cursor and cursor + size <= stop:
            spans.append((cursor, cursor + size))
        cursor += size
    return spans


def retained_tool_lengths(lengths: list[int]) -> list[int]:
    """Keep whole result frames, bounded independently of the media stream."""
    retained = lengths[-8:]
    while sum(retained) > 1024:
        retained.pop(0)
    return retained


@dataclass(frozen=True, slots=True)
class MiniCPMO45DuplexWindowConfig:
    """Stage-0 window settings.

    Sizes match the released checkpoint defaults. The checkpoint's mode is
    ``off``; serving defaults to ``basic`` to bound long-session context
    (#8879). Clients can explicitly select ``off`` to retain full history.
    """

    sliding_window_mode: str = "basic"
    basic_window_high_tokens: int = 8000
    basic_window_low_tokens: int = 6000
    context_previous_max_tokens: int = 500
    context_max_units: int = 24
    basic_dual_span: bool = False

    @classmethod
    def from_mapping(cls, value: object) -> MiniCPMO45DuplexWindowConfig:
        source = value if isinstance(value, dict) else {}

        def integer(name: str, default: int) -> int:
            raw = source.get(name, default)
            if isinstance(raw, bool):
                raise ValueError(f"{name} must be an integer")
            try:
                parsed = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if parsed <= 0:
                raise ValueError(f"{name} must be greater than zero")
            return parsed

        mode = source.get("sliding_window_mode", "basic")
        if mode not in {"off", "basic", "context"}:
            raise ValueError("sliding_window_mode must be one of: off, basic, context")
        dual = source.get("basic_dual_span", False)
        if not isinstance(dual, bool) or (dual and mode != "basic"):
            raise ValueError("basic_dual_span requires a boolean and basic mode")
        config = cls(
            basic_dual_span=dual,
            sliding_window_mode=str(mode),
            basic_window_high_tokens=integer("basic_window_high_tokens", 8000),
            basic_window_low_tokens=integer("basic_window_low_tokens", 6000),
            context_previous_max_tokens=integer("context_previous_max_tokens", 500),
            context_max_units=integer("context_max_units", 24),
        )
        if config.basic_window_low_tokens >= config.basic_window_high_tokens:
            raise ValueError("basic_window_low_tokens must be less than basic_window_high_tokens")
        return config

    def as_dict(self) -> dict[str, int | str | bool]:
        return {
            **({"basic_dual_span": True} if self.basic_dual_span else {}),
            "sliding_window_mode": self.sliding_window_mode,
            "basic_window_high_tokens": self.basic_window_high_tokens,
            "basic_window_low_tokens": self.basic_window_low_tokens,
            "context_previous_max_tokens": self.context_previous_max_tokens,
            "context_max_units": self.context_max_units,
        }


class MiniCPMO45DuplexPolicy:
    """MiniCPM-o 4.5 native duplex model policy.

    Keep model-specific token names, input modes, and handoff type strings out
    of the generic scheduler/orchestrator path. These names are part of the
    MiniCPM-o 4.5 remote-code contract, not a general vLLM-Omni duplex schema.
    """

    # Audio framing contract shared by serving, orchestrator, and worker.
    # MiniCPM-o consumes 1 s units at 16 kHz and pools audio to one embedding
    # per 100 ms, so a unit contributes exactly 10 audio embeddings plus the
    # <unit> open (and a </unit> closure for every unit after the first).
    # Scheduler token budgets must match the worker-built embeddings exactly:
    # surplus slots become pad embeddings inside the KV and measurably corrupt
    # the model's listen/speak behavior.
    SAMPLE_RATE_HZ = 16000
    CHUNK_SAMPLES = 16000
    SAMPLES_PER_AUDIO_TOKEN = 1600
    # Vision framing contract (omni duplex). Official streaming_prefill feeds
    # each frame as <image> + 64 resampler embeddings + </image> inside the
    # unit, ahead of the unit's audio embeddings. A lone frame is one block.
    # A unit carrying its base frame plus the stacked composite of the
    # sub-frames captured inside it is processed with the official HD
    # suggestion (max_slice_nums=[2, 1]): the base frame adds the patches the
    # processor cuts for its size (two for a 960x540 capture, none for a frame
    # that fits one 448x448 tile) and the composite adds one block.
    VISION_EMBEDS_PER_FRAME = 64
    VISION_TOKENS_PER_FRAME = VISION_EMBEDS_PER_FRAME + 2  # <image> + embeds + </image>
    DEFAULT_MAX_NEW_SPEAK_TOKENS_PER_CHUNK = 20
    # Official streaming_generate uses this token budget as its length limit;
    # sampled terminators can close the chunk earlier.
    # A 28-character cap fired earlier (16 tokens into "……数字") and the next
    # unit then sampled <|turn_eos|>, so the number never followed. 0 disables
    # the character cap; a positive max_speak_chars_per_chunk still opts in.
    DEFAULT_MAX_SPEAK_CHARS_PER_CHUNK = 0
    REPETITION_HISTORY_SIZE = 512
    # Talker handoff. A tail that still ends with one of these, after closing
    # quotes and brackets, has finished a sentence.
    SENTENCE_END_PUNCTUATION = "。！？.!?…"
    CLOSING_PUNCTUATION = "\"'”’」』）)】"
    TURN_TEXT_TAIL_CHARS = 16

    @staticmethod
    def turn_text_ends_sentence(text: str) -> bool:
        """Whether ``text`` ends a sentence, ignoring trailing closing punctuation."""
        tail = text.rstrip().rstrip(MiniCPMO45DuplexPolicy.CLOSING_PUNCTUATION)
        return bool(tail) and tail[-1] in MiniCPMO45DuplexPolicy.SENTENCE_END_PUNCTUATION

    @staticmethod
    def speech_unit_closed_by_listen(token_ids: Sequence[int], special_token_ids: Mapping[str, int]) -> bool:
        """Whether a unit ending in LISTEN closes speech rather than deciding to listen.

        ``<|turn_eos|>`` ends the turn but not the unit: the model keeps
        decoding until a unit terminator, and on silent input the policy forces
        that terminator to be LISTEN. Such a unit still carries the turn's final
        speech and ``<|turn_eos|>`` for the Talker, so it is not a LISTEN
        decision. Only the current unit counts: the scan stops at the previous
        unit terminator.
        """
        turn_eos_id = special_token_ids.get("turn_eos_token_id")
        unit = MiniCPMO45DuplexPolicy._current_unit(token_ids, special_token_ids)
        return turn_eos_id is not None and unit is not None and turn_eos_id in unit

    @staticmethod
    def listen_unit_carries_speech(token_ids: Sequence[int], special_token_ids: Mapping[str, int]) -> bool:
        """Whether a unit ending in LISTEN still carries speech for the Talker to drain.

        The Talker conditions on the tokens after the unit's opening decision
        (``<|speak|>``, or the first text token when no marker is emitted), so
        a current unit that is only that decision, or a bare LISTEN, has nothing
        to drain: a flagged yield of that shape is a LISTEN decision and closes
        the response directly. Anything after the decision is speech the Talker
        must deliver before the response closes. A unit carrying ``<|turn_eos|>``
        is speech under ``speech_unit_closed_by_listen``.
        """
        unit = MiniCPMO45DuplexPolicy._current_unit(token_ids, special_token_ids)
        return unit is not None and len(unit) > 1

    @staticmethod
    def unit_carries_speech(token_ids: Sequence[int], special_token_ids: Mapping[str, int]) -> bool:
        """Whether the last unit has tokens for the Talker after its opening decision.

        A chunk terminator alone, or ``<|speak|>`` straight into one, is forwarded as an empty hand-off.
        """
        return len(MiniCPMO45DuplexPolicy._last_unit(token_ids, special_token_ids)) > 1

    @staticmethod
    def _current_unit(token_ids: Sequence[int], special_token_ids: Mapping[str, int]) -> Sequence[int] | None:
        """The tokens after the previous unit terminator, for a unit that ends in LISTEN; else ``None``."""
        listen_id = special_token_ids.get("listen_token_id")
        if listen_id is None or not token_ids or token_ids[-1] != listen_id:
            return None
        return MiniCPMO45DuplexPolicy._last_unit(token_ids, special_token_ids)

    @staticmethod
    def _last_unit(token_ids: Sequence[int], special_token_ids: Mapping[str, int]) -> Sequence[int]:
        """The tokens after the previous unit terminator, without the unit's own terminator."""
        unit_terminators = {
            special_token_ids.get("listen_token_id"),
            special_token_ids.get("chunk_eos_token_id"),
            special_token_ids.get("chunk_tts_eos_token_id"),
        }
        end = len(token_ids)
        if end and token_ids[end - 1] in unit_terminators:
            end -= 1
        start = end
        while start > 0 and token_ids[start - 1] not in unit_terminators:
            start -= 1
        return token_ids[start:end]

    @classmethod
    def audio_token_count(cls, sample_count: int) -> int:
        """Audio embedding count for a clip of ``sample_count`` samples.

        The feature extractor's attention mask counts a partial 160-sample
        frame. The stride-2 CNN rounds up again, then stride-5 pooling rounds
        down. Keeping these boundaries avoids cropping reference audio just
        to make the scheduler's token budget exact.
        """
        mel_frames = (max(0, int(sample_count)) + 159) // 160
        cnn_frames = (mel_frames + 1) // 2
        return cnn_frames // 5

    @staticmethod
    def user_turn_text(text: str) -> str:
        return f"\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

    @staticmethod
    def session_context_texts(
        instructions: object,
        has_ref_audio: bool,
        initial_user_text: object = None,
    ) -> tuple[str, str]:
        """System-context prefix/suffix, matching MiniCPMODuplex.prepare()."""
        system_prompt = (
            instructions if isinstance(instructions, str) and instructions else "Streaming Omni Conversation."
        )
        prefix = f"<|im_start|>system\n{system_prompt}"
        suffix = "<|im_end|>"
        if has_ref_audio:
            prefix += "\n<|audio_start|>"
            suffix = "<|audio_end|>" + suffix
        if isinstance(initial_user_text, str) and initial_user_text:
            suffix += MiniCPMO45DuplexPolicy.user_turn_text(initial_user_text)
        return prefix, suffix

    SPECIAL_TOKEN_FIELDS: dict[str, str] = {
        "unit_token_id": "<unit>",
        "unit_end_token_id": "</unit>",
        "listen_token_id": "<|listen|>",
        "speak_token_id": "<|speak|>",
        "tts_bos_token_id": "<|tts_bos|>",
        "tts_eos_token_id": "<|tts_eos|>",
        "tts_pad_token_id": "<|tts_pad|>",
        "chunk_eos_token_id": "<|chunk_eos|>",
        "chunk_tts_eos_token_id": "<|chunk_tts_eos|>",
        "turn_eos_token_id": "<|turn_eos|>",
    }
    OPTIONAL_TOKEN_FIELDS: dict[str, str] = {
        "delegate_open_token_id": "<delegate>",
        "delegate_close_token_id": "</delegate>",
        "audio_placeholder_token_id": "<|audio|>",
        "audio_start_token_id": "<|audio_start|>",
        "audio_end_token_id": "<|audio_end|>",
        "delegate_token_id": "<|delegate|>",
        "image_start_token_id": "<image>",
        "image_end_token_id": "</image>",
        "slice_start_token_id": "<slice>",
        "slice_end_token_id": "</slice>",
    }

    @classmethod
    def token_ids_from_tokenizer(cls, tokenizer: PreTrainedTokenizerBase) -> dict[str, int]:
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)

        def token_id(token: str) -> int:
            if not callable(convert):
                value = None
            else:
                value = convert(token)
                if isinstance(value, list):
                    value = value[0] if len(value) == 1 else None
            unk_token_id = getattr(tokenizer, "unk_token_id", None)
            try:
                candidate = int(value) if value is not None else -1
            except (TypeError, ValueError):
                candidate = -1
            if candidate >= 0 and candidate != unk_token_id:
                return candidate

            encode = getattr(tokenizer, "encode", None)
            if callable(encode):
                try:
                    ids = list(encode(token, add_special_tokens=False))
                except TypeError:
                    ids = list(encode(token))
                if len(ids) == 1:
                    try:
                        candidate = int(ids[0])
                    except (TypeError, ValueError):
                        candidate = -1
                    if candidate >= 0 and candidate != unk_token_id:
                        return candidate
            return -1

        resolved = {field: token_id(token) for field, token in cls.SPECIAL_TOKEN_FIELDS.items()}
        resolved.update({field: token_id(token) for field, token in cls.OPTIONAL_TOKEN_FIELDS.items()})
        if resolved.get("listen_token_id", -1) < 0:
            eos_id = getattr(tokenizer, "eos_token_id", None)
            try:
                if eos_id is not None:
                    resolved["listen_token_id"] = int(eos_id)
            except (TypeError, ValueError):
                pass
        return resolved

    @staticmethod
    def native_forbidden_token_ids(
        token_ids: dict[str, int],
        *,
        bad_token_ids: list[int] | tuple[int, ...] = (),
    ) -> list[int]:
        return [
            token_ids.get("tts_pad_token_id", -1),
            *list(bad_token_ids),
            token_ids.get("chunk_eos_token_id", -1),
        ]

    @staticmethod
    def native_special_token_ids(
        token_ids: dict[str, int],
        *,
        tokenizer_special_ids: list[int] | tuple[int, ...] = (),
    ) -> set[int]:
        special = set(tokenizer_special_ids or [])
        special.update(value for value in token_ids.values() if isinstance(value, int) and value >= 0)
        return special
