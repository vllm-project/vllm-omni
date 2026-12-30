# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ChatML 400 ms framing and private task isolation for the greedy Thinker."""

import re
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from .audio import STEPS

MAX_OUTPUT = 13
STATES = ("silence", "response", "backchannel", "listen")
STYLES = (
    "喜悦 悲伤 生气 愤怒 懊悔 安慰 委屈 撒娇 恐惧 语速快 语速慢 语调高 语调低 音量大 音量小 "
    "四川话 粤语 上海话 湖南话 山东话 东北话 陕西话 河北话 安徽话 闽南语"
).split()


@dataclass(frozen=True)
class Decision:
    state: str
    speech_ids: tuple[int, ...]
    attributes: tuple[str, ...]
    turn_eos: bool
    delegations: tuple[str, ...]

    delegation_started: bool = False

    @property
    def ends_speech(self):
        return self.turn_eos or self.delegation_started or self.state in ("listen", "silence")


class SpeechText:
    """Keep split UTF-8 characters within one speech turn."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pending = []

    def push(self, decision: Decision) -> str:
        self.pending.extend(decision.speech_ids)
        text = self.tokenizer.decode(self.pending, skip_special_tokens=False) if self.pending else ""
        if text.endswith("\ufffd"):
            text = ""
        if text or decision.ends_speech:
            self.pending.clear()
        return text


class DuplexProtocol:
    """One parser per session. Never send unparsed completions to the client."""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids)
        spec = config.duplex["protocol"]
        ids = {name: self._single(f"<{name}>") for name in STATES}
        self.states = {value: key for key, value in ids.items()}
        self.end = self._single("<|im_end|>")
        self.turn = self._single("<|turn_eos|>")
        self.pad = self._single("<|audio_pad|>")
        if (
            spec["format"] != "chatml_duplex_imend_400ms5_strict_v2"
            or spec["ids"] != dict(ids, turn_eos=self.turn, im_end=self.end)
            or spec["chunk_ms"] != 400
            or spec["max_text_tokens"] != STEPS
            or spec.get("explicit_text_token_ids", True) is not True
            or self.end != tokenizer.eos_token_id
            or self.pad != config.audio_token_id
            or config.duplex["audio_left_context_chunks"] != 8
        ):
            raise ValueError("Mismatched LLaDA3-Live checkpoint and tokenizer")
        self.start = self._single("<|im_start|>")
        self.audio_start = self._single("<|audio_start|>")
        self.audio_end = self._single("<|audio_end|>")
        self.open_task = self._single("<delegation>")
        self.close_task = self._single("</delegation>")
        vocab = tokenizer.get_vocab()
        self.styles = {vocab[f"<|{s}|>"]: s for s in STYLES if f"<|{s}|>" in vocab}
        self.task: list[int] | None = None
        self.speaking = False

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _single(self, text):
        ids = self._encode(text)
        if len(ids) != 1 or ids[0] not in self.special:
            raise ValueError(f"Expected atomic special token {text}")
        return ids[0]

    def _content(self, text):
        ids = self._encode(text)
        if {self.start, self.end, self.audio_start, self.audio_end, self.pad}.intersection(ids):
            raise ValueError("Unexpected ChatML/audio boundary in content")
        return ids

    def system(self, template: str, now: datetime | None = None) -> list[int]:
        zone = ZoneInfo("Asia/Shanghai")
        day = (now.astimezone(zone) if now else datetime.now(zone)).date()
        weekday = "一二三四五六日"[day.weekday()]
        template = re.sub(
            r"\n\n当前日期（北京时间）：\d{4}年\d{1,2}月\d{1,2}日，星期[一二三四五六日]。$", "", template.strip()
        )
        stamp = f"当前日期（北京时间）：{day.year}年{day.month}月{day.day}日，星期{weekday}。"
        return (
            [self.start]
            + self._encode("system\n")
            + self._content(f"{template}\n\n{stamp}")
            + [self.end]
            + self._encode("\n")
        )

    def chunk(self, first: bool, feedback: str = "") -> tuple[list[int], int]:
        ids = [] if first else self._encode("\n")
        ids.extend([self.start, *self._encode("user\n"), self.audio_start])
        offset = len(ids)
        ids.extend([self.pad] * STEPS + [self.audio_end])
        if feedback:
            ids.extend(self._content("\n" + feedback))
        ids.extend([self.end, *self._encode("\n"), self.start, *self._encode("assistant\n")])
        return ids, offset

    def parse(self, tokens: list[int]) -> Decision:
        # Fail closed on malformed blocks. The caller discards the session
        # because the language cache already contains the malformed output.
        if not 2 <= len(tokens) <= MAX_OUTPUT or tokens[-1] != self.end or tokens[0] not in self.states:
            raise ValueError("Invalid state or missing im_end")
        state = self.states[tokens[0]]
        turn = tokens[-2] == self.turn
        if state in ("listen", "silence") and len(tokens) != 2:
            raise ValueError("Payload in quiet state")
        if state == "listen":
            self.task = None
            self.speaking = False
        body, attrs, tasks = [], [], []
        for token in tokens[1 : -2 if turn else -1]:
            if token == self.open_task and self.task is None:
                self.task = []
            elif token == self.close_task and self.task is not None:
                goal = self.tokenizer.decode(self.task, skip_special_tokens=False).strip()
                if not goal:
                    raise ValueError("Empty delegation")
                tasks.append(goal)
                self.task = None
            elif (
                token in self.styles
                and self.task is None
                and not self.speaking
                and not body
                and self.styles[token] not in attrs
            ):
                attrs.append(self.styles[token])
            elif token in self.special:
                raise ValueError("Unexpected control token")
            elif self.task is not None:
                self.task.append(token)
            else:
                body.append(token)
        if len(body) > STEPS or len(attrs) > 5 or (turn and self.task is not None):
            raise ValueError("Invalid speech or delegation boundary")
        self.speaking = bool((self.speaking or body) and not turn)
        return Decision(state, tuple(body), tuple(attrs), turn, tuple(tasks), self.open_task in tokens)
