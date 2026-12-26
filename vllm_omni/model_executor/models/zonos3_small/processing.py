# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small tokenization, prompt construction and multimodal processing."""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import numpy as np
import regex as re
import torch
from transformers import BatchFeature
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from vllm_omni.model_executor.models.zonos3_small.constants import (
    ASSISTANT_TOKEN_ID,
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_TOKEN_ID,
    BOS_TOKEN_ID,
    BPE_OFFSET,
    CONTEXT_AUDIO_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    FRAME_WIDTH,
    GENERATE_TOKEN_ID,
    MAX_PROMPT_ROWS,
    NUM_CODEBOOKS,
    PAUSES_TOKEN_ID,
    REFCOMP_X_TTS,
    REFCOMP_X_USER,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN_ID,
    TEXT_PAD_TOKEN_ID,
    TEXT_VOCAB_SIZE,
    TRANSLATE_INSTRUCTION,
    TTS_TOKEN_ID,
    USER_TOKEN_ID,
    audio_frames,
    compressed_rows,
    pause_bucket,
)

SPECIAL_SURFACE_RE = re.compile(r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]")

MASK_NAMES: tuple[str, ...] = ("PLAIN", "TRANSCRIPT", "RAW")


class PromptTooLongError(ValueError):
    """Raised when a constructed prompt exceeds ``max_rows``."""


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

    @classmethod
    def from_pretrained(cls, model: str) -> Zonos3TextTokenizer:
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(model))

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


@cache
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
    return _build_text_masks()[name]


def chunk_max_frames(text: str) -> int:
    """Default frame budget for voicing ``text`` (capped at 600 s = 9000 frames)."""
    return min(600 * 15, math.ceil(15 * (5 + 0.3 * len(text))))


class Mode(enum.Enum):
    AUDIO = "audio"
    TEXT = "text"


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
        return compressed_rows(len(op.codes), op.x)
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
    tok: Zonos3TextTokenizer, ops: list[PromptOp], voices: Sequence[Reference], x_tts: int = REFCOMP_X_TTS
) -> None:
    for k, voice in enumerate(voices, 1):
        ops.append(_t(SPECIAL_TOKENS[f"speaker:{k}"]))
        if voice.transcript:
            _append_text(ops, tok.chat_text_ids(" " + voice.transcript))
        ops.append(_t(AUDIO_TOKEN_ID))
        ops.append(CtxOp(voice.codes, x_tts))


def build_tts_prompt(
    tok: Zonos3TextTokenizer,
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
    return TaskPrompt(ops=ops, mode=Mode.AUDIO, max_steps=max_frames or chunk_max_frames(text))


def build_asr_prompt(
    tok: Zonos3TextTokenizer,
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
    tok: Zonos3TextTokenizer,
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
    tok: Zonos3TextTokenizer,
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


def build_generate_prompt(tok: Zonos3TextTokenizer, prompt: str, max_frames: int = 30 * 15) -> TaskPrompt:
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


def build_speech_prompt(
    tok: Zonos3TextTokenizer,
    info: Mapping[str, object],
    codes: torch.Tensor | None,
    *,
    x_tts: int = REFCOMP_X_TTS,
) -> TaskPrompt:
    """Use the same prompt for API row counting and runner materialization."""
    task = info.get("task")
    text = str(info.get("text", ""))
    limit = info.get("max_frames")
    max_frames = int(limit) if isinstance(limit, (int, float)) else None
    if task == "generate":
        return build_generate_prompt(tok, text, max_frames=max_frames or 300)
    if task == "continue":
        if codes is None:
            raise ValueError("task='continue' requires ref_audio_wav or ref_codes")
        return build_raw_audio_prompt(codes, max_frames=max_frames or 300)

    ref_text = info.get("ref_text")
    voices = [Reference(codes, str(ref_text) if ref_text else None)] if codes is not None else []
    instructions = info.get("instructions")
    return build_tts_prompt(
        tok,
        text,
        voices=voices,
        instructions=instructions if isinstance(instructions, (str, list)) else None,
        pauses=bool(info.get("pauses")),
        history=parse_history_turns(info.get("history")),
        max_frames=max_frames,
        x_tts=x_tts,
    )


def resample_to_44k(waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
    """Resample 1D float32 mono waveform to 44.1 kHz using ``soxr``."""
    if orig_sr == SAMPLE_RATE_HZ:
        return waveform.float()
    import soxr

    resampled = soxr.resample(waveform.detach().cpu().float().numpy(), orig_sr, SAMPLE_RATE_HZ)
    return torch.from_numpy(resampled).float()


def audio_context_rows(num_samples_44k: int, x: int = REFCOMP_X_USER) -> int:
    """Number of compressed ``refcomp`` context rows for a 44.1 kHz clip."""
    return compressed_rows(audio_frames(num_samples_44k), x)


class Zonos3SmallProcessingInfo(BaseProcessingInfo):
    """Multimodal processing metadata for Zonos3-Small (44.1 kHz mono audio)."""

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=SAMPLE_RATE_HZ, target_channels=1)


class Zonos3SmallDummyInputsBuilder(BaseDummyInputsBuilder[Zonos3SmallProcessingInfo]):
    """Synthetic audio inputs for vLLM multimodal profiling."""

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return "⟨audio⟩⟨context_audio⟩" * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        del seq_len
        num_audios = mm_counts.get("audio", 0)
        if num_audios == 0:
            return {}
        return {
            "audio": self._get_dummy_audios(
                length=SAMPLES_PER_FRAME * 300,
                num_audios=num_audios,
                overrides=(mm_options or {}).get("audio"),
            )
        }


class Zonos3SmallMultiModalProcessor(BaseMultiModalProcessor[Zonos3SmallProcessingInfo]):
    """Expands ``⟨context_audio⟩`` tokens to compressed ``refcomp`` rows and attaches 44.1 kHz waveforms."""

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        del hf_kwargs
        tokenizer = self.info.get_tokenizer()
        prompt = hf_data.get("text", "")
        prompt_text = prompt[0] if isinstance(prompt, list) and prompt else (prompt if isinstance(prompt, str) else "")
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        out: dict[str, object] = {"input_ids": torch.tensor([prompt_ids], dtype=torch.long)}

        raw_audios = hf_data.get("audios") or hf_data.get("audio")
        if isinstance(raw_audios, (list, tuple)) and raw_audios:
            wavs: list[torch.Tensor] = []
            lengths: list[int] = []
            for item in raw_audios:
                arr = item[0] if isinstance(item, tuple) else item
                wav = torch.as_tensor(np.asarray(arr, dtype=np.float32)).reshape(-1).contiguous()
                wavs.append(wav)
                lengths.append(int(wav.shape[0]))
            out["audio_wavs"] = wavs
            out["audio_num_samples"] = torch.tensor(lengths, dtype=torch.long)
        return BatchFeature(out)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        if "audio_wavs" not in hf_inputs:
            return {}
        return {
            "audio_wavs": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            "audio_num_samples": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        del mm_items, hf_processor_mm_kwargs
        if "audio" not in out_mm_kwargs:
            return []
        data = out_mm_kwargs.get_data()
        raw_lengths = data["audio_num_samples"]
        lengths = raw_lengths.tolist() if isinstance(raw_lengths, torch.Tensor) else [int(x) for x in raw_lengths]
        hf_cfg = self.info.get_hf_config()
        x_user = int(
            getattr(hf_cfg, "refcomp_x_user", None) or getattr(hf_cfg, "refcomp_x_asr", None) or REFCOMP_X_USER
        )

        def replacement(index: int) -> PromptUpdateDetails:
            n_rows = audio_context_rows(int(lengths[index]), x=x_user)
            return PromptUpdateDetails.select_token_id(
                [CONTEXT_AUDIO_TOKEN_ID] * n_rows, embed_token_id=CONTEXT_AUDIO_TOKEN_ID
            )

        return [
            PromptReplacement(
                modality="audio",
                target=[CONTEXT_AUDIO_TOKEN_ID],
                replacement=replacement,
            )
        ]
