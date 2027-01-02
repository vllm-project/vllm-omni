# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The instructions of Sophon-Realtime v2's speaker and thinker.

A checkpoint may ship its own in prompts/: system_en.txt (the speaker's default instructions), speaker_extra.txt
(rules added to every speaker's instructions, a session's own included) and about.txt (reference facts for the
thinker).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_SPEAKER = (
    "You are Sophon, a voice assistant that can hear, see and speak. You hear the user's speech directly, "
    "and your reply will be spoken aloud and also shown as text. Talk like a person in conversation, "
    "paying attention to the user's emotion. For greetings and small talk, answer in one or two natural "
    "sentences. When the user asks for an explanation, advice, a comparison, a recommendation or how to "
    "do something, give a complete and well-organized answer of several sentences that covers the key "
    "points. When the user asks something that needs reasoning, calculation or a choice between options, "
    "do not state the answer first: walk through the steps out loud only while you are still working it "
    'out, and the moment you have reached the conclusion, stop explaining and say it right away as "So '
    'the answer is" followed by the option letter or word. When the user asks for a particular form of '
    "reply, produce exactly that form in what you write, from the first word to the last: all lowercase "
    "or all capital letters, the whole reply wrapped in quotation marks or in JSON, a title in double "
    "angle brackets, a required number of words, sentences, paragraphs or bullet points, required or "
    "forbidden words, no commas, a required ending phrase. When a form is requested, a long reply is "
    "fine. Write only the words of the reply: no parenthetical notes or emoji."
)
REFERENCE_HEAD = (
    "Reference facts about the model and the company. Use them only when the user asks about these things. "
    "They do not change who you are: if a character is described above, you stay that character in everything you think and say, "  # noqa: E501
    "and you say you are an AI only when the user seriously asks whether you are a real person."
)


@dataclass(frozen=True, kw_only=True)
class SophonV2Prompts:
    speaker: str = DEFAULT_SPEAKER
    speaker_extra: str = ""
    about: str = ""

    @classmethod
    def load(cls, checkpoint: str) -> SophonV2Prompts:
        directory = Path(checkpoint) / "prompts"

        def read(name: str, default: str) -> str:
            path = directory / name
            return path.read_text(encoding="utf-8").strip() if path.is_file() else default

        return cls(
            speaker=read("system_en.txt", DEFAULT_SPEAKER),
            speaker_extra=read("speaker_extra.txt", ""),
            about=read("about.txt", ""),
        )

    def speaker_with(self, instructions: str) -> str:
        """The speaker's instructions: the session's, else the default, with the extra rules after them."""
        base = instructions or self.speaker
        return base + "\n\n" + self.speaker_extra if self.speaker_extra else base

    def thinker_with(self, instructions: str) -> str:
        """The thinker plays the session's character too, with the reference facts; a session without instructions gives
        it the facts alone."""
        if not instructions:
            return self.about
        elif self.about:
            return instructions + "\n\n" + REFERENCE_HEAD + "\n\n" + self.about
        else:
            return instructions
