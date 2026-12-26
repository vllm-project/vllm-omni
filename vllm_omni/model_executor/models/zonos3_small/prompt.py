# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prompt builders, delay-shear audio span tracking, and tokenizer helpers for Zonos3-Small."""

from __future__ import annotations

import enum
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import regex as re
import torch

from vllm_omni.model_executor.models.zonos3_small.constants import (
    ASSISTANT_TOKEN_ID,
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_TOKEN_ID,
    BOS_TOKEN_ID,
    BPE_OFFSET,
    CODEBOOK_SIZE,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    EOT_TOKEN_ID,
    FRAME_WIDTH,
    GENERATE_TOKEN_ID,
    MAX_PROMPT_ROWS,
    MORE_TOKEN_ID,
    NUM_CODEBOOKS,
    PAUSES_TOKEN_ID,
    REFCOMP_X_TTS,
    REFCOMP_X_USER,
    SPECIAL_TOKENS,
    STREAM_TOKEN_ID,
    SYSTEM_TOKEN_ID,
    TEXT_PAD_TOKEN_ID,
    TEXT_VOCAB_SIZE,
    TRANSLATE_INSTRUCTION,
    TTS_TOKEN_ID,
    USER_TOKEN_ID,
    pause_bucket,
    special_surface,
)

SPECIAL_SURFACE_RE = re.compile(r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]")

MASK_NAMES: tuple[str, ...] = ("PLAIN", "TRANSCRIPT", "RAW")
_TEXT_MASKS: dict[str, torch.Tensor] | None = None


class PromptTooLongError(ValueError):
    """Raised when a constructed prompt exceeds ``max_rows``."""


class TextEncoder(Protocol):
    """Minimal tokenizer interface used by prompt builders."""

    def text_ids(self, text: str) -> list[int]: ...

    def chat_text_ids(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class Zonos3TextTokenizer:
    """Adapter around a HuggingFace ``PreTrainedTokenizerBase`` or ``tokenizers.Tokenizer``.

    Handles both HF-exported Zonos3 tokenizers (where BPE IDs are already offset by ``+4``
    and ``<|zonos_bos|>`` is ID 2) and raw SuperBPE tokenizers (where BPE starts at 0 and
    needs ``+BPE_OFFSET``).
    """

    def __init__(self, backend: object, *, bpe_offset: int | None = None) -> None:
        self._backend = backend
        if bpe_offset is None:
            vocab_fn = getattr(backend, "get_vocab", None)
            vocab = vocab_fn() if callable(vocab_fn) else {}
            self._offset = 0 if vocab.get("<|zonos_bos|>") == BOS_TOKEN_ID else BPE_OFFSET
        else:
            self._offset = int(bpe_offset)

    def _encode_raw(self, text: str) -> list[int]:
        encode = getattr(self._backend, "encode")
        try:
            res = encode(text, add_special_tokens=False)
        except TypeError:
            res = encode(text)
        if hasattr(res, "ids"):
            return list(res.ids)
        return [int(i) for i in res]

    def text_ids(self, text: str) -> list[int]:
        if not text:
            return []
        ids = self._encode_raw(text)
        return [i + self._offset for i in ids] if self._offset else ids

    def chat_text_ids(self, text: str) -> list[int]:
        """Encode free text while mapping ``[speaker:k]`` / ``[pause:x]`` to special IDs."""
        out: list[int] = []
        pos = 0
        for match in SPECIAL_SURFACE_RE.finditer(text):
            if match.group("p") is not None:
                bucket = pause_bucket(float(match.group("p")))
                if bucket is None:
                    continue
                special = SPECIAL_TOKENS[f"pause:{bucket}"]
            else:
                spk = int(match.group("k"))
                if not 1 <= spk <= 16:
                    continue
                prefix = "backchannel" if match.group("bc") else "speaker"
                special = SPECIAL_TOKENS[f"{prefix}:{spk}"]
            if match.start() > pos:
                out.extend(self.text_ids(text[pos : match.start()]))
            out.append(special)
            pos = match.end()
        if pos < len(text):
            out.extend(self.text_ids(text[pos:]))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        parts: list[str] = []
        bpe_buf: list[int] = []

        def _flush() -> None:
            if not bpe_buf:
                return
            raw = [i - self._offset for i in bpe_buf] if self._offset else bpe_buf
            decode_fn = getattr(self._backend, "decode")
            try:
                parts.append(decode_fn(raw, skip_special_tokens=False))
            except TypeError:
                parts.append(decode_fn(raw))
            bpe_buf.clear()

        for tok in ids:
            tid = int(tok)
            surf = special_surface(tid)
            if surf is not None:
                _flush()
                parts.append(surf)
            elif BPE_OFFSET <= tid < SYSTEM_TOKEN_ID:
                bpe_buf.append(tid)
        _flush()
        return "".join(parts)


def normalize_text(text: str, language: str | None) -> str:
    """Optionally normalize text to spoken form using ``zyphra-textnorm`` if installed."""
    if not language or language.strip().lower() == "auto":
        return text
    try:
        import zyphra_textnorm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "Language text normalization requires the optional 'zyphra-textnorm' package "
            "(install with `pip install zyphra-textnorm`, or omit `language` / set `language='auto'`)."
        ) from exc
    return str(zyphra_textnorm.normalize(text, language))


def _build_text_masks() -> dict[str, torch.Tensor]:
    bpe = torch.zeros(TEXT_VOCAB_SIZE, dtype=torch.bool)
    bpe[BPE_OFFSET + 2 : SYSTEM_TOKEN_ID] = True
    plain = bpe.clone()
    plain[END_TOKEN_ID] = True
    transcript = plain.clone()
    for name, idx in SPECIAL_TOKENS.items():
        if ":" in name and name.split(":")[0] in ("speaker", "backchannel", "pause"):
            transcript[idx] = True
    raw = bpe.clone()
    raw[EOS_TOKEN_ID] = True
    return {"PLAIN": plain, "TRANSCRIPT": transcript, "RAW": raw}


def text_mask(name: str) -> torch.Tensor:
    """Return bool mask ``[TEXT_VOCAB_SIZE]`` where True indicates a token may be sampled."""
    global _TEXT_MASKS
    if _TEXT_MASKS is None:
        _TEXT_MASKS = _build_text_masks()
    return _TEXT_MASKS[name]


def text_row(token: int) -> torch.Tensor:
    row = torch.full((FRAME_WIDTH,), AUDIO_PAD_TOKEN_ID, dtype=torch.long)
    row[NUM_CODEBOOKS] = int(token)
    return row


def audio_row(codes: torch.Tensor | Sequence[int]) -> torch.Tensor:
    row = torch.empty(FRAME_WIDTH, dtype=torch.long)
    row[:NUM_CODEBOOKS] = torch.as_tensor(codes, dtype=torch.long).reshape(NUM_CODEBOOKS)
    row[NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
    return row


def chunk_max_frames(text: str) -> int:
    """Default frame budget for voicing ``text`` (capped at 600 s = 9000 frames)."""
    return min(600 * 15, math.ceil(15 * (5 + 0.3 * len(text))))


class Mode(enum.Enum):
    AUDIO = "audio"
    TEXT = "text"
    WAIT = "wait"
    DONE = "done"


class AudioSpan:
    """Delay-sheared 10-codebook audio span.

    Span row ``j`` holds codebook ``c`` of frame ``f = j - c``. Rows ``0..F0-1`` belong to
    the forced prefix; sampling starts at row ``F0``. EOA may be sampled in any codebook from
    frame ``max(F0, 1)`` onward, and codebook 0 is forced to EOA at ``max_frames``.
    """

    def __init__(self, max_frames: int, prefix: torch.Tensor | None = None) -> None:
        self.prefix = None if prefix is None or len(prefix) == 0 else prefix.to(torch.long)
        self.f0 = 0 if self.prefix is None else len(self.prefix)
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = self.f0 + int(max_frames)
        self.j = self.f0
        self.rows: list[torch.Tensor] = []
        self.end: int | None = None
        self.length_stop = False
        self.emitted = self.f0

    @property
    def complete(self) -> bool:
        return self.end is not None and self.j > self.end + NUM_CODEBOOKS - 1

    def controls(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(force [10], allow_eoa [10])`` for the current span row ``j``."""
        j = self.j
        force = torch.full((NUM_CODEBOOKS,), -1, dtype=torch.long)
        allow = torch.zeros(NUM_CODEBOOKS, dtype=torch.bool)
        for c in range(NUM_CODEBOOKS):
            f = j - c
            if self.prefix is not None and 0 <= f < self.f0:
                force[c] = self.prefix[f, c]
            else:
                allow[c] = f >= max(self.f0, 1)
        if self.end is None and j == self.max_frames:
            force[0] = AUDIO_EOS_TOKEN_ID
        return force, allow

    def push(self, codes: torch.Tensor | Sequence[int]) -> torch.Tensor | None:
        """Record one sampled row; return newly completed un-sheared ``int16 [F, 10]`` frames or None."""
        row = torch.as_tensor(codes, dtype=torch.long).reshape(NUM_CODEBOOKS).clone()
        j = self.j
        self.rows.append(row)
        if self.end is None:
            ended = (row == AUDIO_EOS_TOKEN_ID).nonzero().flatten()
            if len(ended):
                c_max = int(ended[-1])
                self.end = max(j - c_max, 0)
                self.length_stop = j == self.max_frames and c_max == 0
        self.j += 1
        last = j - (NUM_CODEBOOKS - 1)
        stop = last + 1 if self.end is None else min(last + 1, self.end)
        if stop <= self.emitted:
            return None
        frames = torch.empty(stop - self.emitted, NUM_CODEBOOKS, dtype=torch.long)
        for idx, f in enumerate(range(self.emitted, stop)):
            for c in range(NUM_CODEBOOKS):
                frames[idx, c] = self.rows[f + c - self.f0][c]
        self.emitted = stop
        return frames.clamp_(max=CODEBOOK_SIZE - 1).to(torch.int16)


@dataclass(frozen=True)
class TextOp:
    ids: tuple[int, ...]


@dataclass(frozen=True)
class CtxOp:
    codes: torch.Tensor
    x: int


@dataclass(frozen=True)
class SpanOp:
    codes: torch.Tensor
    closed: bool = True


PromptOp = TextOp | CtxOp | SpanOp


@dataclass(frozen=True)
class CtxSeg:
    codes: torch.Tensor
    row: int
    rows: int
    x: int


class Rows(NamedTuple):
    tokens: torch.Tensor
    ctx: list[CtxSeg]


@dataclass(frozen=True)
class Reference:
    codes: torch.Tensor
    transcript: str | None = None


@dataclass(frozen=True)
class HistoryTurn:
    text: str
    speaker: int
    codes: torch.Tensor | None = None


def parse_history_turns(raw_history: object) -> list[HistoryTurn]:
    """Parse OpenAI ``extra_params.history`` entries into ``HistoryTurn`` objects."""
    if not isinstance(raw_history, list):
        return []
    turns: list[HistoryTurn] = []
    for item in raw_history:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            speaker = int(item.get("speaker", 1))
            turns.append(HistoryTurn(text=item["text"], speaker=speaker, codes=None))
    return turns


@dataclass(frozen=True)
class ChatTurn:
    role: str
    parts: tuple[str | torch.Tensor, ...]


@dataclass(frozen=True)
class TaskPrompt:
    ops: list[PromptOp]
    mode: Mode
    max_steps: int
    text_mask_name: str = "PLAIN"
    stop_token_id: int = END_TOKEN_ID
    prefix_codes: torch.Tensor | None = None
    cut: int = 0


def _check_codes(codes: torch.Tensor) -> torch.Tensor:
    if codes.ndim != 2 or codes.shape[1] != NUM_CODEBOOKS or not len(codes):
        raise ValueError(f"expected non-empty codes [F, {NUM_CODEBOOKS}], got {tuple(codes.shape)}")
    return codes


def _check_ctx(frames: torch.Tensor) -> torch.Tensor:
    if frames.is_floating_point():
        if frames.ndim != 2 or not len(frames) or not frames.shape[1]:
            raise ValueError(f"expected non-empty latents [F, D], got {tuple(frames.shape)}")
        return frames
    return _check_codes(frames)


def op_rows(op: PromptOp) -> int:
    if isinstance(op, TextOp):
        return len(op.ids)
    if isinstance(op, CtxOp):
        return -(-len(op.codes) // op.x)
    if isinstance(op, SpanOp):
        return len(op.codes) + (NUM_CODEBOOKS if op.closed else 0)
    raise TypeError(op)


def count_rows(ops: Sequence[PromptOp]) -> int:
    return sum(op_rows(op) for op in ops)


def shear(codes: torch.Tensor, closed: bool) -> torch.Tensor:
    """Delay-shear ``codes [F, 10]`` into ``[F(+10), 10]`` rows (EOA at frame F if closed)."""
    num_frames = len(codes)
    cols = torch.full((num_frames + NUM_CODEBOOKS, NUM_CODEBOOKS), AUDIO_PAD_TOKEN_ID, dtype=torch.long)
    cols[:num_frames] = codes
    cols[num_frames] = AUDIO_EOS_TOKEN_ID
    n_rows = num_frames + NUM_CODEBOOKS if closed else num_frames
    j = torch.arange(n_rows)[:, None] - torch.arange(NUM_CODEBOOKS)[None, :]
    out = cols.gather(0, j.clamp(min=0))
    out[j < 0] = AUDIO_PAD_TOKEN_ID
    if not closed:
        out[j >= num_frames] = AUDIO_PAD_TOKEN_ID
    return out


def build_rows(ops: Sequence[PromptOp], max_rows: int = MAX_PROMPT_ROWS) -> Rows:
    total = count_rows(ops)
    if total > max_rows:
        raise PromptTooLongError(f"prompt has {total} rows, more than {max_rows}")
    tokens = torch.full((total, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.long)
    tokens[:, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
    ctx: list[CtxSeg] = []
    row = 0
    for op in ops:
        k = op_rows(op)
        if isinstance(op, TextOp):
            tokens[row : row + k, NUM_CODEBOOKS] = torch.tensor(op.ids, dtype=torch.long)
        elif isinstance(op, CtxOp):
            ctx.append(CtxSeg(_check_ctx(op.codes), row, k, op.x))
        else:
            tokens[row : row + k, :NUM_CODEBOOKS] = shear(_check_codes(op.codes).to(torch.long), op.closed)
        row += k
    return Rows(tokens, ctx)


def _t(*ids: int) -> TextOp:
    return TextOp(tuple(int(i) for i in ids))


def _append_text(ops: list[PromptOp], ids: Sequence[int]) -> None:
    if ids:
        ops.append(TextOp(tuple(int(i) for i in ids)))


def _normalize_instructions(instructions: str | Sequence[str] | None) -> list[str]:
    if instructions is None:
        return []
    return [instructions] if isinstance(instructions, str) else list(instructions)


def _append_references(
    tok: TextEncoder, ops: list[PromptOp], voices: Sequence[Reference], x_tts: int = REFCOMP_X_TTS
) -> None:
    for k, voice in enumerate(voices, 1):
        ops.append(_t(SPECIAL_TOKENS[f"speaker:{k}"]))
        if voice.transcript:
            _append_text(ops, tok.chat_text_ids(" " + voice.transcript))
        ops.append(_t(AUDIO_TOKEN_ID))
        ops.append(CtxOp(voice.codes, x_tts))


def build_tts_prompt(
    tok: TextEncoder,
    text: str,
    voices: Sequence[Reference] = (),
    instructions: str | Sequence[str] | None = None,
    pauses: bool = False,
    history: Sequence[HistoryTurn] = (),
    max_frames: int | None = None,
    *,
    x_tts: int = REFCOMP_X_TTS,
) -> TaskPrompt:
    ops: list[PromptOp] = [_t(SYSTEM_TOKEN_ID, TTS_TOKEN_ID)]
    if pauses:
        ops.append(_t(PAUSES_TOKEN_ID))
    _append_references(tok, ops, voices, x_tts=x_tts)
    cut = len(ops) if voices else 0
    for instr in _normalize_instructions(instructions):
        _append_text(ops, tok.chat_text_ids(" " + instr))
    for turn in history:
        ops.append(_t(USER_TOKEN_ID, SPECIAL_TOKENS[f"speaker:{int(turn.speaker)}"]))
        _append_text(ops, tok.chat_text_ids(turn.text))
        if turn.codes is not None:
            ops.extend([_t(ASSISTANT_TOKEN_ID, AUDIO_TOKEN_ID), SpanOp(turn.codes, closed=True), _t(END_TOKEN_ID)])
    ops.append(_t(USER_TOKEN_ID))
    _append_text(ops, tok.chat_text_ids(text))
    ops.append(_t(ASSISTANT_TOKEN_ID, AUDIO_TOKEN_ID))
    return TaskPrompt(ops=ops, mode=Mode.AUDIO, max_steps=max_frames or chunk_max_frames(text), cut=cut)


def build_tts_stream_prefix(
    tok: TextEncoder,
    voices: Sequence[Reference] = (),
    instructions: str | Sequence[str] | None = None,
    *,
    x_tts: int = REFCOMP_X_TTS,
) -> tuple[list[PromptOp], int]:
    ops: list[PromptOp] = [_t(SYSTEM_TOKEN_ID, TTS_TOKEN_ID, STREAM_TOKEN_ID)]
    _append_references(tok, ops, voices, x_tts=x_tts)
    cut = len(ops) if voices else 0
    for instr in _normalize_instructions(instructions):
        _append_text(ops, tok.chat_text_ids(" " + instr))
    return ops, cut


def build_tts_stream_chunk_rows(
    tok: TextEncoder,
    chunk_text: str,
    *,
    is_first: bool,
    eot: bool,
    speaker: int | None = None,
) -> list[torch.Tensor]:
    ids: list[int] = []
    if is_first:
        ids.append(USER_TOKEN_ID)
        if speaker is not None:
            ids.append(SPECIAL_TOKENS[f"speaker:{int(speaker)}"])
        ids.extend(tok.chat_text_ids(chunk_text))
    else:
        ids.append(MORE_TOKEN_ID)
        ids.extend(tok.chat_text_ids(" " + chunk_text))
    if eot:
        ids.append(EOT_TOKEN_ID)
    if is_first:
        ids.append(ASSISTANT_TOKEN_ID)
    ids.append(AUDIO_TOKEN_ID)
    return [text_row(t) for t in ids]


def build_asr_prompt(
    tok: TextEncoder,
    codes: torch.Tensor,
    instructions: str | Sequence[str] | None = None,
    pauses: bool = False,
    max_tokens: int = 1024,
    *,
    x_user: int = REFCOMP_X_USER,
) -> TaskPrompt:
    ops: list[PromptOp] = [_t(SYSTEM_TOKEN_ID, SPECIAL_TOKENS["asr"])]
    if pauses:
        ops.append(_t(PAUSES_TOKEN_ID))
    for instr in _normalize_instructions(instructions):
        _append_text(ops, tok.chat_text_ids(" " + instr))
    ops.extend([_t(USER_TOKEN_ID, AUDIO_TOKEN_ID), CtxOp(codes, x_user), _t(ASSISTANT_TOKEN_ID)])
    return TaskPrompt(
        ops=ops, mode=Mode.TEXT, max_steps=max_tokens, text_mask_name="TRANSCRIPT", stop_token_id=END_TOKEN_ID
    )


def build_translate_prompt(
    tok: TextEncoder,
    codes: torch.Tensor,
    language: str = "English",
    max_tokens: int = 1024,
    *,
    x_user: int = REFCOMP_X_USER,
) -> TaskPrompt:
    return build_asr_prompt(
        tok, codes, [TRANSLATE_INSTRUCTION.format(language=language)], max_tokens=max_tokens, x_user=x_user
    )


def build_chat_prompt(
    tok: TextEncoder,
    turns: Sequence[ChatTurn],
    task: str = "chat",
    max_tokens: int = 1024,
    *,
    x_user: int = REFCOMP_X_USER,
) -> TaskPrompt:
    if task not in ("chat", "caption"):
        raise ValueError(f"task must be 'chat' or 'caption', not {task!r}")
    if not turns or turns[-1].role != "user":
        raise ValueError("the last turn must be a user turn")
    ops: list[PromptOp] = [_t(SYSTEM_TOKEN_ID, SPECIAL_TOKENS[task])]
    for turn in turns:
        if turn.role == "user":
            ops.append(_t(USER_TOKEN_ID))
            for part in turn.parts:
                if isinstance(part, str):
                    _append_text(ops, tok.chat_text_ids(" " + part.strip()))
                else:
                    ops.extend([_t(AUDIO_TOKEN_ID), CtxOp(part, x_user)])
        elif turn.role == "assistant":
            ops.append(_t(ASSISTANT_TOKEN_ID))
            text = "".join(p for p in turn.parts if isinstance(p, str)).strip()
            _append_text(ops, tok.chat_text_ids(text))
            ops.append(_t(END_TOKEN_ID))
        else:
            raise ValueError(f"unknown role {turn.role!r}")
    ops.append(_t(ASSISTANT_TOKEN_ID))
    return TaskPrompt(ops=ops, mode=Mode.TEXT, max_steps=max_tokens, text_mask_name="PLAIN", stop_token_id=END_TOKEN_ID)


def build_generate_prompt(tok: TextEncoder, prompt: str, max_frames: int = 30 * 15) -> TaskPrompt:
    if not prompt.strip():
        return build_raw_audio_prompt(None, max_frames)
    ops: list[PromptOp] = [_t(SYSTEM_TOKEN_ID, GENERATE_TOKEN_ID)]
    _append_text(ops, tok.chat_text_ids(" " + prompt.strip()))
    ops.append(_t(ASSISTANT_TOKEN_ID, AUDIO_TOKEN_ID))
    return TaskPrompt(ops=ops, mode=Mode.AUDIO, max_steps=max_frames)


def build_raw_audio_prompt(prefix: torch.Tensor | None, max_frames: int = 30 * 15) -> TaskPrompt:
    ops: list[PromptOp] = [_t(BOS_TOKEN_ID, EOS_TOKEN_ID)]
    if prefix is not None and len(prefix):
        ops.append(SpanOp(prefix, closed=False))
    return TaskPrompt(ops=ops, mode=Mode.AUDIO, max_steps=max_frames, prefix_codes=prefix)


def build_raw_text_prompt(tok: TextEncoder, text: str, max_tokens: int = 256) -> TaskPrompt:
    ops: list[PromptOp] = [_t(BOS_TOKEN_ID, *tok.text_ids(text))]
    return TaskPrompt(ops=ops, mode=Mode.TEXT, max_steps=max_tokens, text_mask_name="RAW", stop_token_id=EOS_TOKEN_ID)


class StreamedTTSBuffer:
    """Incremental word-boundary chunker for streamed-text TTS (``<stream>`` layout)."""

    MIN_FIRST_WORDS = 3

    def __init__(
        self,
        tok: TextEncoder,
        *,
        speaker: int | None = None,
        max_frames_fn: Callable[[str], int] = chunk_max_frames,
        language: str | None = None,
    ) -> None:
        self.tok = tok
        self.speaker = speaker
        self.max_frames_fn = max_frames_fn
        self.language = language
        self._buf = ""
        self._ended = False
        self._chunks = 0
        self.pending_rows: deque[torch.Tensor] = deque()

    def feed(self, text: str) -> None:
        if self._ended:
            raise RuntimeError("feed() after end()")
        self._buf += text

    def end(self) -> None:
        self._ended = True

    def pop_chunk(self) -> tuple[list[torch.Tensor], int, bool] | None:
        """Pop the next ready chunk as ``(rows, max_frames, is_eot)``, or None if waiting."""
        if self._ended:
            words = self._buf.split()
            rest = ""
        else:
            cut = max((i for i, ch in enumerate(self._buf) if ch.isspace()), default=-1)
            words = self._buf[: cut + 1].split()
            rest = self._buf[cut + 1 :]
        if not words or (self._chunks == 0 and not self._ended and len(words) < self.MIN_FIRST_WORDS):
            return None
        self._buf = rest
        chunk_text = " ".join(words)
        if self.language:
            chunk_text = normalize_text(chunk_text, self.language)
        eot = self._ended and not rest
        rows = build_tts_stream_chunk_rows(
            self.tok,
            chunk_text,
            is_first=(self._chunks == 0),
            eot=eot,
            speaker=self.speaker,
        )
        self._chunks += 1
        return rows, self.max_frames_fn(chunk_text), eot
