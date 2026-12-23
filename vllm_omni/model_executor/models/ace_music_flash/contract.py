# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Byte-stable prompt format, plan/ABC parsing, and LM-to-DiT condition handoff."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import regex as re
import yaml

from .constants import (
    COT_RETRY_SEED_STRIDE,
    DEFAULT_MAX_CODE_NEW_TOKENS,
    MAX_CODE_NEW_TOKENS,
    MAX_DURATION_SECONDS,
    MAX_PROMPT_CHARS,
    MIN_AUTOMATIC_DURATION_SECONDS,
    MUSIC_TOKEN_RATE_HZ,
    MUSIC_TOKEN_TASK_INSTRUCTION,
    MUSIC_TOKEN_VOCAB,
    PLAN_FIELDS,
    SYSTEM_PROMPT,
)

CAPTION_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""

LYRIC_PROMPT = """# Languages
{}

# Lyric
{}<|endoftext|>
"""

# The vocal languages the DiT was trained with; "zxx" marks an instrumental.
TRAINING_LANGUAGES: tuple[str, ...] = (
    "en",
    "es",
    "pt",
    "ja",
    "fr",
    "ru",
    "ko",
    "de",
    "it",
    "tr",
    "id",
    "pl",
    "th",
    "hi",
    "sv",
    "vi",
    "ar",
    "he",
    "nl",
    "zh",
    "nb",
    "uk",
    "el",
    "tl",
    "fi",
    "hu",
    "cs",
    "hr",
    "da",
    "ca",
    "ro",
    "ms",
    "fa",
    "sr",
    "pa",
    "bn",
    "af",
    "ta",
    "az",
    "sk",
    "sw",
    "zu",
    "lv",
    "te",
    "bg",
    "lt",
    "kk",
    "is",
    "ur",
    "la",
)

_lang_identifier: Any = None


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def convert_tokens_to_ids(self, token: str) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


@dataclass(frozen=True)
class Condition:
    """Text and musical metadata handed from Stage 0 (LM) to Stage 1 (DiT)."""

    caption: str
    lyrics: str
    duration_seconds: float
    bpm: int | float | str | None = None
    timesignature: str | int | None = None
    keyscale: str | None = None
    vocal_language: str | None = None
    caption_source: str = "cot"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Condition:
        return cls(
            caption=str(data.get("caption") or ""),
            lyrics=str(data.get("lyrics") or ""),
            duration_seconds=float(data.get("duration_seconds") or MIN_AUTOMATIC_DURATION_SECONDS),
            bpm=data.get("bpm"),
            timesignature=data.get("timesignature"),
            keyscale=data.get("keyscale"),
            vocal_language=data.get("vocal_language"),
            caption_source=str(data.get("caption_source") or "cot"),
        )

    @classmethod
    def from_json(cls, payload: str) -> Condition:
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object for Condition, got {type(parsed).__name__}")
        return cls.from_dict(parsed)


def usable_caption(value: object) -> str | None:
    """Accept non-empty text conditions only; ignore placeholder CoT values."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


def is_instrumental_lyric(value: object) -> bool:
    """Return True when lyrics contain no singable words outside section tags."""
    text = str(value or "")
    if not text.strip():
        return True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    """Format the `# Caption` / `# Lyric` user prompt identically to training."""
    caption = caption.strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    normalized_lyrics = "\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"[:MAX_PROMPT_CHARS]


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Serialize without the tokenizer's default completed empty think block.

    The training template (Swift qwen3_5) strips trailing whitespace from the
    system message so the trained prompt ends with ``...conditions:<|im_end|>``.
    """
    return (
        f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_plan_prompt(caption: str, lyrics: str = "", *, use_abc: bool = True) -> str:
    """Build the initial Stage 0 prompt that begins the `<think>` plan stage."""
    user = prepare_user_prompt(caption, lyrics)
    return build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}")


def build_abc_prompt(caption: str, lyrics: str, plan_text: str) -> str:
    """Build the `<abc>` prompt from caption, lyrics, and completed `<think>...</think>` plan."""
    chat_prompt = build_plan_prompt(caption, lyrics, use_abc=True)
    return f"{chat_prompt}{plan_text}\n<abc>\n"


def build_music_prompt(
    caption: str,
    lyrics: str,
    plan_text: str,
    *,
    use_abc: bool = True,
    abc_score: str | None = None,
) -> str:
    """Build the prefix preceding the 25 Hz music-token stream."""
    has_abc = bool(use_abc and abc_score)
    chat_prompt = build_plan_prompt(caption, lyrics, use_abc=has_abc)
    if has_abc:
        score = abc_score if abc_score.endswith("</abc>") else f"{abc_score.rstrip()}\n</abc>"
        return f"{chat_prompt}{plan_text}\n<abc>\n{score}\n\n"
    return f"{chat_prompt}{plan_text}\n\n"


def validate_music_tokenizer(tokenizer: TokenizerLike) -> tuple[int, int]:
    """Validate and return the inclusive ``(first, last)`` music token ID range."""
    first = tokenizer.convert_tokens_to_ids("<|00000|>")
    last = tokenizer.convert_tokens_to_ids("<|32767|>")
    if first is None or last is None:
        raise ValueError(
            f"Checkpoint tokenizer does not expose the complete music-token range: first={first} last={last}"
        )
    first_id = int(first)
    last_id = int(last)
    if last_id - first_id + 1 != MUSIC_TOKEN_VOCAB:
        raise ValueError(
            f"Music-token range is not {MUSIC_TOKEN_VOCAB} contiguous IDs: first={first_id} last={last_id}"
        )
    for raw in (0, 1, 17, 1024, MUSIC_TOKEN_VOCAB - 1):
        token_id = tokenizer.convert_tokens_to_ids(f"<|{raw:05d}|>")
        if token_id != first_id + raw:
            raise ValueError(f"Music token <|{raw:05d}|> is not contiguous: id={token_id}")
    return first_id, last_id


def stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    """Return EOS / `<|im_end|>` token IDs that terminate music generation."""
    values = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
    return frozenset(int(value) for value in values if value is not None and int(value) >= 0)


def cot_stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    """Return stop IDs for the planning pass (EOS, `<|im_end|>`, `</think>`)."""
    marker_ids = tokenizer.encode("</think>", add_special_tokens=False)
    marker_id = tokenizer.convert_tokens_to_ids("</think>")
    if len(marker_ids) != 1 or marker_id is None or marker_ids[0] != int(marker_id):
        raise ValueError(
            "Checkpoint tokenizer must encode </think> as one exact special token: "
            f"encoded={marker_ids} converted={marker_id}"
        )
    return stop_token_ids(tokenizer) | {int(marker_id)}


def extract_cot(text: str) -> tuple[str, bool]:
    """Extract the `<think>...</think>` plan text and whether it closed cleanly."""
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    """Parse YAML fields from the `<think>...</think>` planning block."""
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def given_plan_prefix(text: str, given: dict[str, str]) -> str | None:
    """Return prefix cut at the first user-forced plan field that differs or is missing."""
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def completed_abc_prefix(text: str) -> str:
    """Recover an unclosed ABC score through its last complete bar separator."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end() :]
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def score_metas(abc: str) -> dict[str, Any]:
    """Extract key, metre, and tempo from an ABC score in plan-field format."""
    metas: dict[str, Any] = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def code_generation_budget(
    duration_seconds: float,
    *,
    configured_max: int = MAX_CODE_NEW_TOKENS,
) -> int:
    """Exact 25 Hz music-token decode ceiling for a target duration."""
    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration_seconds must be finite and in (0, {MAX_DURATION_SECONDS}]")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("duration_seconds must allow at least one music-token pair")
    if budget > configured_max:
        raise ValueError(f"duration requires {budget} tokens, exceeds configured_max={configured_max}")
    return budget


def inferred_duration_seconds(cot_metadata: dict[str, Any], *, units_per_second: int = 1) -> float:
    """Decode duration from parsed CoT metadata."""
    if units_per_second not in (1, 2):
        raise ValueError("units_per_second must be 1 or 2")
    value = cot_metadata.get("duration")
    if isinstance(value, bool):
        raise TypeError("CoT duration must be a finite number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CoT duration must be a finite number") from error
    if not math.isfinite(duration):
        raise ValueError("CoT duration must be a finite number")
    return duration // 2 if units_per_second == 2 else duration


def automatic_code_generation_budget(
    cot_metadata: dict[str, Any],
    *,
    units_per_second: int = 1,
    configured_max: int = DEFAULT_MAX_CODE_NEW_TOKENS,
) -> tuple[int, float]:
    """Return ``(token_ceiling, resolved_duration_seconds)`` from CoT metadata."""
    duration = inferred_duration_seconds(cot_metadata, units_per_second=units_per_second)
    ceiling = min(MAX_DURATION_SECONDS, configured_max / MUSIC_TOKEN_RATE_HZ)
    resolved = max(MIN_AUTOMATIC_DURATION_SECONDS, min(duration, ceiling))
    return code_generation_budget(ceiling, configured_max=configured_max), resolved


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Replace one YAML field value inside `<think>...</think>`, preserving layout."""
    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    node = yaml.compose(body)
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [v for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        field = matches[0]
        return cot_text[: start + field.start_mark.index] + value + cot_text[start + field.end_mark.index :]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_duration(cot_text: str, duration_seconds: float, *, units_per_second: int = 1) -> str:
    """Update only the YAML duration value before encoding the music prefix."""
    if units_per_second not in (1, 2):
        raise ValueError("units_per_second must be 1 or 2")
    code_generation_budget(duration_seconds)
    return replace_cot_field(cot_text, "duration", format(duration_seconds * units_per_second, ".15g"))


def cot_retry_seed(actual_seed: int, retry_index: int) -> int:
    if retry_index < 0:
        raise ValueError(f"retry_index must be non-negative, got {retry_index}")
    return actual_seed + retry_index * COT_RETRY_SEED_STRIDE


def raw_music_tokens_from_ids(
    token_ids: list[int],
    *,
    music_token_id_offset: int,
    music_token_id_max: int,
) -> list[int]:
    """Filter LM token IDs to raw 0..32767 music semantic codes."""
    return [
        token_id - music_token_id_offset
        for token_id in token_ids
        if music_token_id_offset <= token_id <= music_token_id_max
    ]


def dit_language(planned: str | None, lyrics: str) -> str:
    """Resolve the single DiT vocal language code (`zxx` for instrumental)."""
    global _lang_identifier
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    try:
        if _lang_identifier is None:
            from py3langid.langid import MODEL_FILE, LanguageIdentifier

            _lang_identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
            _lang_identifier.set_languages(list(TRAINING_LANGUAGES))
        return _lang_identifier.classify(words)[0]
    except ImportError:
        # Lightweight fallback when py3langid is not installed: CJK vs English.
        if re.search(r"[\u4e00-\u9fff]", words):
            return "zh"
        if re.search(r"[\u3040-\u30ff]", words):
            return "ja"
        if re.search(r"[\uac00-\ud7af]", words):
            return "ko"
        return "en"


def _meta_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def format_condition(condition: Condition) -> tuple[str, str]:
    """Format `(prompt_text, lyric_text)` for Stage 1 DiT text encoders."""
    timesignature = _meta_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(condition.bpm)}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {_meta_text(condition.keyscale)}\n"
        f"- duration: {math.ceil(condition.duration_seconds)} seconds\n"
    )
    prompt_text = CAPTION_PROMPT.format(
        MUSIC_TOKEN_TASK_INSTRUCTION,
        condition.caption,
        metadata,
    )
    lyric_text = LYRIC_PROMPT.format(
        dit_language(condition.vocal_language, condition.lyrics),
        condition.lyrics,
    )
    return prompt_text, lyric_text


def build_condition_from_plan(
    plan_metadata: dict[str, Any],
    *,
    caption: str,
    lyrics: str,
    requested_duration: float | None = None,
    max_duration: float = MAX_DURATION_SECONDS,
) -> tuple[Condition, float]:
    """Construct `(Condition, duration_seconds)` from parsed Stage 0 CoT metadata."""
    if requested_duration is not None:
        duration_seconds = min(float(requested_duration), max_duration)
    else:
        try:
            _, duration_seconds = automatic_code_generation_budget(plan_metadata, units_per_second=1)
            duration_seconds = min(duration_seconds, max_duration)
        except (ValueError, TypeError):
            duration_seconds = min(float(MIN_AUTOMATIC_DURATION_SECONDS), max_duration)
    planned_caption = usable_caption(plan_metadata.get("caption"))
    condition = Condition(
        caption=planned_caption or caption,
        lyrics=lyrics,
        duration_seconds=duration_seconds,
        bpm=plan_metadata.get("bpm"),
        timesignature=plan_metadata.get("timesignature"),
        keyscale=plan_metadata.get("keyscale"),
        vocal_language=plan_metadata.get("language"),
        caption_source="cot" if planned_caption else "user_input",
    )
    return condition, duration_seconds


__all__ = [
    "CAPTION_PROMPT",
    "Condition",
    "LYRIC_PROMPT",
    "TRAINING_LANGUAGES",
    "TokenizerLike",
    "automatic_code_generation_budget",
    "build_abc_prompt",
    "build_chat_prompt",
    "build_condition_from_plan",
    "build_music_prompt",
    "build_plan_prompt",
    "code_generation_budget",
    "completed_abc_prefix",
    "cot_retry_seed",
    "cot_stop_token_ids",
    "dit_language",
    "extract_cot",
    "format_condition",
    "given_plan_prefix",
    "inferred_duration_seconds",
    "is_instrumental_lyric",
    "parse_cot_metadata",
    "prepare_user_prompt",
    "raw_music_tokens_from_ids",
    "replace_cot_duration",
    "replace_cot_field",
    "score_metas",
    "stop_token_ids",
    "usable_caption",
    "validate_music_tokenizer",
]
