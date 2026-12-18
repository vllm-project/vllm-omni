# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS release, languages and text preparation, as in the reference package (``reverb_tts``).

Kept free of model imports, for the speech serving adapter. Reverb reads text
the way its training transcripts were written: numbers, dates, money, units and
symbols as words (Verbalis), without brackets, with single spaces. Verbalis is
an optional dependency: ``vllm-omni[reverb]``.
"""

from __future__ import annotations

import functools
import importlib.util
import os

import regex as re

REPOSITORY, REVISION = "software-mansion/Reverb-TTS", "v1.0.0"
VARIANT = "fp16"
LANGUAGES: dict[str, str] = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pl": "Polish",
    "pt": "Portuguese",
}
_CODES = {name.lower(): code for code, name in LANGUAGES.items()} | {code: code for code in LANGUAGES}
_HUB_SNAPSHOT = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/[^/]+/?$")
_BRACKETS = re.compile(r"[()\[\]{}]")

NO_INSTRUCTIONS = "Reverb-TTS does not take instructions"
VOICE_OR_REFERENCE = "Pass either a preset voice or a reference (ref_audio), not both"
VERBALIS_MISSING = (
    "Reverb-TTS reads text verbalized by Verbalis (numbers, dates and symbols as words). "
    "Install it with: pip install 'vllm-omni[reverb]', or send text that is already verbalized "
    "with prepare_text set to false (in extra_params for the speech API, in extra_args offline)."
)


def language_code(language: object) -> str:
    """A supported language as its code: "en", "EN" and "English" are all "en"."""
    code = _CODES.get(language.strip().lower()) if isinstance(language, str) else None
    if code is None:
        raise ValueError(f"Reverb-TTS does not support language {language!r}; expected one of: {', '.join(LANGUAGES)}")
    return code


def default_revision(model: str) -> str | None:
    """The released weights' tag for the official repo, otherwise the latest commit."""
    return REVISION if model.lower() == REPOSITORY.lower() else None


def release_snapshot(model: str, revision: str | None, patterns: list[str]) -> str:
    """``model`` when it is a local folder, else a local snapshot of its ``patterns`` files from the hub.

    ``revision`` defaults to the released weights' tag for the official repo.
    With HF_HUB_OFFLINE the engine passes the cached snapshot of the repo's
    default branch in place of the repo id; one without the release layout is
    looked up again by repo id, at ``revision`` or the released tag.
    """
    if os.path.isdir(model):
        cached = _HUB_SNAPSHOT.search(os.path.abspath(model))
        if cached is None or os.path.isdir(os.path.join(model, "model")):
            return model
        model = f"{cached[1]}/{cached[2]}"
    from vllm_omni.transformers_utils.repo_utils import hf_api

    return hf_api().snapshot_download(model, revision=revision or default_revision(model), allow_patterns=patterns)


def preset_voices(root: str) -> list[str]:
    """The names of a release's preset voices: its voices/*.json files."""
    folder = os.path.join(root, "voices")
    names = os.listdir(folder) if os.path.isdir(folder) else []
    return sorted(name.removesuffix(".json") for name in names if name.endswith(".json"))


def verbalis_available() -> bool:
    """Whether Verbalis, the optional text normalizer, is installed."""
    return importlib.util.find_spec("verbalis") is not None


@functools.cache
def _verbalizer(language: str):
    """One cached Verbalis normalizer per language; RuntimeError with install advice without Verbalis."""
    try:
        from verbalis import Verbalizer
    except ImportError as exc:
        raise RuntimeError(VERBALIS_MISSING) from exc
    return Verbalizer(language)


def prepare_text(text: str, language: str) -> str:
    """Text as Reverb was trained to read it: verbalized, without brackets, single-spaced."""
    text = _verbalizer(language_code(language)).process(text)
    return " ".join(_BRACKETS.sub("", text).split())
