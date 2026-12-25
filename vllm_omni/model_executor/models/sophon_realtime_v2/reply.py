# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One reply of Sophon-Realtime v2: think while speaking, on one weight.

The thinker writes its thought while the speaker writes the reply clause by clause; every clause sees the thought
that has really arrived (the speaker's think block holds it, marked unfinished with " …"). Before the thought is
complete, a clause that reaches a conclusion (an answer, a verdict or a number) is held: the speaker first buys time
out loud with a short filler it writes on itself, then waits at most hold_max seconds and writes the clause again
with the thought it has by then. A reply the speaker ends before the thought is complete goes on the same way. The
speaker writes ahead of the listener by at most lead seconds of speech, and the talker says the reply in segments:
the first clause at once, then whole sentences.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

import numpy as np
import regex as re

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import (
    SPEECH_SAMPLE_RATE_HZ,
    THINK_END,
    Brain,
    Conversation,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.tools import (
    DIRECT_TOOLS,
    GUIDES,
    MAX_CALLS_PER_ROUND,
    RESULT_CLAIM,
    TOOL_ROUNDS,
    TOOL_WAIT_S,
    call_note,
    fit_arguments,
    parse_calls,
    tool_mark,
    tool_name,
)

logger = logging.getLogger(__name__)

THINK_LEVEL = "[think-level: 1]"
UNFINISHED = " …"
CLAUSE_END = re.compile(r"[，。！？；!?;\n]|[,.](?=\s)")
SENTENCE_END = re.compile(r"[.!?。！？]\W*$")
HAN = re.compile(r"[\u4e00-\u9fff]")
CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")
CONCLUSION = re.compile(r"answer is|答案是", re.I)
VERDICT = re.compile(
    r"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W"
    r"|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b"
    r"|\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立",
    re.I,
)
NUMBER = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|[一二三四五六七八九十两]个",
    re.I,
)
MARKUP = re.compile(r"[*#_`~>]")
NOT_WORD = re.compile(r"[\W_]+")
FILLERS = {"en": [" Let me", " Hold on, let me"], "zh": [" 让我", " 等一下，我"]}
BUDGET_CLOSE = "\n\nI have used up my reasoning budget, so I commit to the most likely answer now. The answer is:"
MAX_CLAUSES = 80
# Thought tokens of one round of a thinker with tools
TOOL_THOUGHT_BUDGET = 1200
# With tools, the speaker goes on without a call once the opening has played but this much
TOOL_QUIET_S = 0.3
# Where a verbatim text is cut into sentences: after a Chinese end mark, or after an end mark and a space
SENTENCE_BREAK = re.compile(r"(?<=[。！？；\n])|(?<=[.!?;])\s+")
LEADING_MARKS = re.compile(r"^[\s。，、,.!！?？;；:：…]+")
PHRASE_END = "，。！？；：…,.!?;:"
MAX_REPLY_CHARACTERS = 2500
CLAUSE_TOKENS = 60
# Speech left to play below which the open segment is said before its sentence ends
STARVING_S = 0.3
FILLER_TOKENS = 30
# Spoken seconds per character, to tell how much written text is still to be heard
CJK_CHARACTER_S = 0.22
CHARACTER_S = 0.065


@dataclass(kw_only=True)
class ReplyOptions:
    """Seconds unless named otherwise."""

    # Thought tokens before the thinker must commit to an answer
    think_budget: int = 1600
    # Speech the speaker writes ahead of the listener
    lead: float = 1.2
    # The longest wait for the thought before a held conclusion is written again
    hold_max: float = 3.0
    # The longest wait for the thought after the speaker ended the reply early
    end_max: float = 8.0
    # A held conclusion waits in silence while this much speech is still to play; the filler is for when the voice would
    # stop
    quiet: float = 0.8
    # Words a clause needs before it ends at a clause mark (Chinese: twice as many characters)
    min_words: int = 6
    first_min_words: int = 6
    # A segment ends at the first clause end after this many characters
    segment_max_characters: int = 150
    # A segment ends when the next clause will only be written after more than lead + segment_lead seconds of speech
    segment_lead: float = 0.8
    # The longest wait for a tool call's result, the tools whose result is the answer, and those after whose call
    # nothing more is said
    tool_wait: float = TOOL_WAIT_S
    direct_tools: frozenset[str] = DIRECT_TOOLS
    silent_tools: frozenset[str] = frozenset()
    # A lead-in the session has already heard is not said again: the reply holds quietly for the thought instead
    fill_once: bool = False


@dataclass(kw_only=True)
class Thought:
    text: str = ""
    pieces: int = 0
    is_closed: bool = False
    is_done: bool = False
    is_cut: bool = False
    # The tools called so far
    calls: list[str] = field(default_factory=list)
    # A silent tool was called: nothing more is said in this reply
    is_silent: bool = False

    @property
    def is_answered(self) -> bool:
        """A silent tool's call ended the thought: nothing more is said."""
        return self.is_complete and self.is_silent

    @property
    def is_complete(self) -> bool:
        return self.is_done or self.is_closed

    def block(self) -> str:
        """The speaker's think block: the thought so far, marked unfinished while it is written."""
        if self.text:
            return THINK_LEVEL + "\n" + self.text + ("" if self.is_complete else UNFINISHED)
        else:
            return THINK_LEVEL


def clause_end(text: str, min_words: int) -> re.Match[str] | None:
    """Where the first clause of text ends: a clause mark after at least min_words words (Chinese: 2 x min_words
    characters)."""
    if len(text.strip()) < 2:
        return None
    position = len(text) - len(text.lstrip()) + 1
    while True:
        match = CLAUSE_END.search(text, position)
        if match is None or min_words <= 0:
            return match
        head = text[: match.end()]
        if len(head.split()) >= min_words or (HAN.search(head) and len(head.strip()) >= 2 * min_words):
            return match
        else:
            position = match.end()


def sentences(text: str) -> list[str]:
    """A verbatim text cut into sentences, each said as one segment."""
    return [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]


def filler_key(text: str) -> str:
    """A lead-in as fill_once compares it: lower case, without spaces or marks."""
    return NOT_WORD.sub("", text.lower())


def is_conclusion(text: str) -> bool:
    """A clause that states an answer, a verdict or a number: held while the thought is incomplete."""
    return bool(CONCLUSION.search(text) or VERDICT.search(text) or NUMBER.search(text))


def speech_seconds(text: str) -> float:
    return sum(CJK_CHARACTER_S if ord(character) > 0x2E80 else CHARACTER_S for character in text)


def language_of(text: str, default: str) -> str:
    """zh for Chinese text, otherwise the session's language (English when that is Chinese)."""
    if CJK.search(text):
        return "zh"
    elif default == "zh":
        return "en"
    else:
        return default


AudioSink = Callable[[np.ndarray], Awaitable[None]]


class Voice:
    """The reply's speech: written segments said one after another, in order; knows how much speech is still to be
    heard."""

    def __init__(
        self,
        brain: Brain,
        voice: str,
        language: str,
        emit: AudioSink,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.brain = brain
        self.voice = voice
        self.language = language
        self.emit = emit
        self.clock = clock
        self.open_text = ""
        self.queued: list[str] = []
        self.wakeup = asyncio.Event()
        self.is_finishing = False
        # The segment being said, and the speech it has produced so far
        self.saying = ""
        self.said_s = 0.0
        self.playback_end: float | None = None
        self.first_audio: float | None = None
        self.sent_s = 0.0
        self.segments = 0
        self.task: asyncio.Task[None] | None = None

    def add(self, text: str, is_first: bool) -> None:
        """A clause of the reply: the first is said at once, later ones by the sentence."""
        self.open_text += MARKUP.sub("", text)
        if is_first or SENTENCE_END.search(self.open_text.rstrip()):
            self.flush()

    @property
    def open_characters(self) -> int:
        return len(self.open_text)

    def flush(self) -> None:
        """End the open segment: it is said next."""
        if self.open_text.strip():
            self.queued.append(self.open_text.strip())
            self.wakeup.set()
            if self.task is None:
                self.task = asyncio.create_task(self.run())
        self.open_text = ""

    def check(self) -> None:
        """Raise the talker worker's failure: once it has failed, nothing more will be said."""
        task = self.task
        if task is not None and task.done() and not task.cancelled():
            error = task.exception()
            if error is not None:
                raise error

    def ahead(self) -> float:
        """Seconds of speech still to be heard, of the segments given to the talker: what was sent and not played yet,
        plus what is not said yet. Raises the talker's failure, so a wait on the speech ends with it."""
        self.check()
        now = self.clock()
        played_out = max(0.0, (self.playback_end or now) - now)
        in_progress = max(0.0, speech_seconds(self.saying) - self.said_s)
        return played_out + in_progress + speech_seconds("".join(self.queued))

    async def run(self) -> None:
        while True:
            if not self.queued:
                if self.is_finishing:
                    return
                else:
                    self.wakeup.clear()
                    await self.wakeup.wait()
                    continue
            text = self.queued.pop(0)
            self.saying = text
            self.said_s = 0.0
            self.segments += 1
            async with aclosing(self.brain.say(text, self.voice, language_of(text, self.language))) as audio:
                async for samples in audio:
                    if samples.size == 0:
                        continue
                    now = self.clock()
                    if self.first_audio is None:
                        self.first_audio = now
                    seconds = samples.size / SPEECH_SAMPLE_RATE_HZ
                    self.playback_end = max(now, self.playback_end or now) + seconds
                    self.sent_s += seconds
                    self.said_s += seconds
                    await self.emit(samples)
            self.saying = ""

    async def drain(self) -> None:
        """Say what is written, and wait until it has played."""
        self.flush()
        while self.queued or self.saying:
            if self.task is None or self.task.done():
                # The talker worker is gone: nothing more will be said.
                self.check()
                break
            await asyncio.sleep(0.02)
        while self.playback_end is not None and self.playback_end - self.clock() > 0.05:
            await asyncio.sleep(0.05)

    async def finish(self) -> None:
        """Say what is left, and wait until all of it is sent."""
        self.flush()
        self.is_finishing = True
        self.wakeup.set()
        if self.task is not None:
            await self.task

    async def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


class SilentVoice(Voice):
    """The voice of a text-only session: the reply is written, and nothing is said."""

    def flush(self) -> None:
        self.open_text = ""


@dataclass(kw_only=True)
class ReplyResult:
    said: str = ""
    fillers: list[str] = field(default_factory=list)
    thought: str = ""
    clauses: int = 0
    first_audio: float | None = None
    is_started: bool = False


class Reply:
    """Writes and says one reply. start is awaited before anything is said (it waits until the turn is taken and opens
    the response); text gets each written clause."""

    def __init__(
        self,
        *,
        brain: Brain,
        conversation: Conversation,
        voice: Voice,
        options: ReplyOptions,
        start: Callable[[], Awaitable[None]],
        released: asyncio.Event,
        text: Callable[[str], Awaitable[None]],
        said: str = "",
        call: Callable[[str, dict[str, object]], Awaitable[str]] | None = None,
        split: Callable[[], Awaitable[None]] | None = None,
        fillers_heard: set[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.brain = brain
        # The lead-ins this session has heard (fill_once), shared by its replies
        self.fillers_heard = fillers_heard if fillers_heard is not None else set()
        self.call = call
        self.split = split
        self.conversation = conversation
        self.voice = voice
        self.options = options
        self.on_start = start
        self.released = released
        self.on_text = text
        self.clock = clock
        self.thought = Thought()
        self.result = ReplyResult(said=said)
        # The response was closed for a call; the reply goes on in a new one
        self.is_after_split = False

    @property
    def fillers(self) -> list[str]:
        if language_of(self.result.said, self.conversation.language) == "zh":
            return FILLERS["zh"]
        else:
            return FILLERS.get(self.conversation.language, FILLERS["en"])

    @property
    def tools(self) -> list[dict[str, object]]:
        return self.conversation.tools

    async def think(self) -> None:
        if self.tools:
            await self.think_with_tools()
            return
        thought = self.thought
        text = ""
        try:
            async with aclosing(self.brain.think(self.conversation, self.options.think_budget)) as pieces:
                async for piece in pieces:
                    if not piece.text:
                        continue
                    text += piece.text
                    thought.pieces += 1
                    if THINK_END in text:
                        thought.is_closed = True
                        thought.text = text.split(THINK_END)[0].replace("<think>", "").strip()
                        break
                    else:
                        thought.text = text.replace("<think>", "").strip()
            if not thought.is_closed:
                line = await self.brain.close_thought(self.conversation, thought.text + BUDGET_CLOSE)
                thought.text += BUDGET_CLOSE + " " + (line or "unknown")
                thought.is_cut = True
        except asyncio.CancelledError:
            raise
        except (RuntimeError, ValueError) as error:
            logger.warning(f"the thinker failed: {error!r}")
        thought.is_done = True

    async def think_with_tools(self) -> None:
        """The thought with the client's tools: a call goes to the client and its result into the next round; a direct
        tool's result is the answer."""
        thought = self.thought
        language = language_of(self.result.said, self.conversation.language)
        instructions = self.conversation.instructions + GUIDES.get(language, GUIDES["en"])
        declared = {tool_name(tool) for tool in self.tools}
        rounds: list[dict[str, str]] = []
        base = ""
        try:
            for _ in range(TOOL_ROUNDS):
                text = ""
                async with aclosing(
                    self.brain.think_with_tools(self.conversation, instructions, rounds, TOOL_THOUGHT_BUDGET)
                ) as pieces:
                    async for piece in pieces:
                        if not piece.text:
                            continue
                        text += piece.text
                        thought.pieces += 1
                        head = text.split(THINK_END)[0].replace("<think>", "")
                        thought.text = (base + head).strip()
                if THINK_END in text:
                    reasoning, content = text.split(THINK_END, 1)
                elif "<tool_call>" in text:
                    reasoning, content = "", text
                else:
                    reasoning, content = text, ""
                reasoning = reasoning.replace("<think>", "")
                calls = parse_calls(content)
                if not calls:
                    conclusion = content.strip()
                    thought.text = (base + reasoning).strip() + ("\nConclusion: " + conclusion if conclusion else "")
                    break
                rounds.append({"role": "assistant", "content": content})
                is_direct = False
                for call in calls[:MAX_CALLS_PER_ROUND]:
                    # Never act on a turn that has not been taken.
                    await self.released.wait()
                    name = str(call["name"])
                    arguments = fit_arguments(dict(call["arguments"]), self.tools, name)
                    if name not in declared or self.call is None:
                        output = (
                            f"error: {name} is not one of your tools. If it is something the caller does on their own phone or computer, "  # noqa: E501
                            "tell them exactly what to do and ask what they see."
                        )
                    else:
                        thought.calls.append(name)
                        output = await self.call(name, arguments)
                        if name in self.options.silent_tools:
                            # Nothing more is said for this call: the client speaks for it (session.say) when it has to.
                            is_direct = True
                            thought.is_silent = True
                        elif name in self.options.direct_tools:
                            is_direct = True
                    rounds.append({"role": "tool", "content": output})
                    base += reasoning.strip() + "\n" + call_note(name, arguments, output) + "\n"
                    reasoning = ""
                thought.text = base.strip()
                if is_direct:
                    thought.text += "\nConclusion: tell the user what the result above says, in the session's language, keeping its facts, numbers and names."  # noqa: E501
                    break
        except asyncio.CancelledError:
            raise
        except (RuntimeError, ValueError) as error:
            logger.warning(f"the thinker with tools failed: {error!r}")
        thought.is_done = True
        thought.is_closed = True

    def is_held(self, text: str) -> bool:
        """A clause said only once the thought is complete: a conclusion, or with tools a result claim."""
        return is_conclusion(text) or bool(self.tools and RESULT_CLAIM.search(text))

    async def close_response_for_call(self) -> None:
        """A call has gone to the client: what the response has said plays out and the response ends, so a client
        that waits for response.done before it answers the call is not kept waiting. What is said after the call
        goes in a new response."""
        try:
            await self.voice.drain()
        except Exception:  # noqa: BLE001
            # The talker failed: the reply's own loop reports it.
            pass
        if self.split is not None:
            await self.split()
        self.result.is_started = False
        self.is_after_split = True

    async def wait_for_decision(self, calls_seen: int) -> int:
        """With tools, after the opening: while it plays, the thinker decides. A call closes the response; the answer
        comes as a new one. Returns the calls seen."""
        thought = self.thought
        start = self.clock()
        self.voice.flush()
        while not thought.is_complete and self.clock() - start < self.options.tool_wait:
            if not thought.calls and self.voice.ahead() < self.options.lead - TOOL_QUIET_S:
                break
            elif len(thought.calls) > calls_seen:
                calls_seen = len(thought.calls)
                await self.voice.drain()
                if self.split is not None and self.result.is_started:
                    await self.split()
                    self.result.is_started = False
                    self.is_after_split = True
            await asyncio.sleep(0.05)
        return calls_seen

    async def write(self, said: str, max_tokens: int, min_words: int) -> tuple[str, bool]:
        """The next clause after said, and whether the speaker ended the reply with it."""
        text = ""
        match = None
        is_end = False
        async with aclosing(self.brain.write(self.conversation, self.thought.block(), said, max_tokens)) as pieces:
            async for piece in pieces:
                text += piece.text
                is_end = is_end or piece.is_end
                match = clause_end(text, min_words)
                if match is not None:
                    break
        if match is not None:
            # Words after the clause mark: the reply goes on.
            is_end = is_end and match.end() >= len(text)
            return text[: match.end()], is_end
        else:
            return text, is_end

    async def wait_for_thought(self, seconds: float) -> None:
        start = self.clock()
        while not self.thought.is_complete and self.clock() - start < seconds:
            await asyncio.sleep(0.05)

    async def run(self) -> ReplyResult:
        options = self.options
        result = self.result
        thought = self.thought
        thinker = asyncio.create_task(self.think())
        held = False
        fill = 0
        n_end = 0
        n_empty = 0
        prefix: str | None = None
        is_decided = False
        calls_seen = 0
        try:
            for index in range(MAX_CLAUSES):
                if (
                    self.tools
                    and result.is_started
                    and not thought.is_complete
                    and (thought.calls or (not is_decided and result.said.rstrip()[-1:] in PHRASE_END))
                ):
                    # The decision wait after the opening happens once, at the end of a phrase.
                    is_decided = True
                    calls_seen = await self.wait_for_decision(calls_seen)
                if thought.is_answered:
                    break
                if index > 0:
                    if self.voice.open_characters > 0 and self.voice.ahead() < STARVING_S:
                        # The voice is about to run out: say the open segment now instead of waiting for its sentence to
                        # end.
                        self.voice.flush()
                    elif (
                        options.segment_lead > 0
                        and self.voice.open_characters > 0
                        and self.voice.ahead() > options.lead + options.segment_lead
                    ):
                        self.voice.flush()
                    while self.voice.ahead() > options.lead:
                        await asyncio.sleep(0.02)
                seen = thought.pieces
                written_with = thought.block()
                is_filler = False
                said = result.said
                if prefix is not None:
                    text, _ = await self.write(said + prefix, FILLER_TOKENS, 0)
                    text = prefix + text
                    is_end = False
                    prefix = None
                    is_filler = True
                else:
                    min_words = options.min_words if said.strip() else options.first_min_words
                    text, is_end = await self.write(said, CLAUSE_TOKENS, min_words)
                if self.is_after_split:
                    # The first words of a new response never start with the last sentence's punctuation.
                    text = LEADING_MARKS.sub("", text)
                if not text.strip() and not result.is_started and n_empty < 3:
                    # Nothing as the very first clause is not an answer: wait until the turn is taken, give the thought
                    # a moment, and write again.
                    n_empty += 1
                    await self.released.wait()
                    start = self.clock()
                    while not thought.is_complete and thought.pieces <= seen and self.clock() - start < 1.5:
                        await asyncio.sleep(0.03)
                    continue
                if not text.strip():
                    if (result.is_started or self.is_after_split) and not thought.is_complete and n_end < 2:
                        # Nothing more to say, but the thought is not complete: wait for it, then go on.
                        n_end = 2
                        self.voice.flush()
                        await self.wait_for_thought(options.tool_wait if self.tools else options.end_max)
                        continue
                    else:
                        break
                if self.is_held(text) and thought.is_complete and written_with != thought.block():
                    # The thought completed while this clause was written without it: write it again.
                    continue
                elif not held and not thought.is_complete and self.is_held(text):
                    # A conclusion before the thought is complete is not said yet.
                    await self.quiet_wait()
                    if thought.is_complete:
                        continue
                    elif self.tools:
                        # No filler with tools: it would invent results. Hold quietly for the thought, and say nothing
                        # while a call is out.
                        self.voice.flush()
                        await self.wait_for_thought(options.tool_wait)
                        continue
                    elif fill < len(self.fillers):
                        filler = self.fillers[fill]
                        more, _ = await self.write(said + filler, FILLER_TOKENS, 0)
                        text = filler + more
                        is_end = False
                        fill += 1
                        is_filler = True
                        if options.fill_once and filler_key(text) in self.fillers_heard:
                            # The session has heard this lead-in: hold quietly instead.
                            self.voice.flush()
                            held = True
                            await self.wait_for_thought(options.hold_max)
                            continue
                        elif self.is_held(text):
                            continue
                    else:
                        self.voice.flush()
                        held = True
                        await self.wait_for_thought(options.hold_max)
                        continue
                if self.tools and tool_mark(text, self.tools) is not None:
                    # A tool call the speaker copied from the thought is never said.
                    continue
                elif thought.is_answered:
                    # A silent tool was called while the clause was written: it is not said.
                    continue
                await self.say(text, is_filler)
                self.is_after_split = False
                if options.segment_max_characters > 0 and self.voice.open_characters >= options.segment_max_characters:
                    self.voice.flush()
                if is_end and not thought.is_complete and n_end < 2 and len(result.said) < MAX_REPLY_CHARACTERS:
                    # The speaker ended the reply before the thought was complete.
                    await self.quiet_wait()
                    if thought.is_complete:
                        n_end = 2
                        continue
                    n_end += 1
                    if self.tools and n_end == 1:
                        # No self-written filler while a call may be on its way: wait quietly.
                        n_end = 2
                    if n_end == 1:
                        prefix = self.fillers[0]
                    else:
                        self.voice.flush()
                        await self.wait_for_thought(options.end_max)
                    continue
                elif is_end or len(result.said) > MAX_REPLY_CHARACTERS:
                    break
            await self.voice.finish()
        finally:
            if not thinker.done():
                thinker.cancel()
                await asyncio.gather(thinker, return_exceptions=True)
            result.thought = thought.text
            result.first_audio = self.voice.first_audio
        return result

    async def quiet_wait(self) -> None:
        """While enough speech is still to play, wait for the thought in silence."""
        if self.options.quiet > 0 and not self.thought.is_complete:
            if self.voice.ahead() > self.options.quiet:
                self.voice.flush()
                while not self.thought.is_complete and self.voice.ahead() > self.options.quiet:
                    await asyncio.sleep(0.03)

    async def say(self, text: str, is_filler: bool) -> None:
        result = self.result
        if not result.is_started:
            await self.on_start()
            result.is_started = True
        if is_filler:
            result.fillers.append(text)
            self.fillers_heard.add(filler_key(text))
        result.said += text
        result.clauses += 1
        await self.on_text(text)
        if MARKUP.sub("", text).strip():
            self.voice.add(text, is_first=result.clauses == 1)
