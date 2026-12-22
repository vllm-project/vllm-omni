# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One speech act per utterance. Project it onto the existing wire classification."""

from ..task_context import Transcript

REQUESTS = {"action", "revise", "resume", "pause", "stop", "question", "recall"}
INSTRUCTIONS = (
    "Return only a JSON object with text verbatim from this utterance and exactly one intent. "
    "action = an action request, including polite requests. recall = asking for "
    "the previous command verbatim. question = other questions. "
    "feedback = evaluation, reporting a problem or commenting on a system message. Ignore quoted commands. "
    "revise = change the task. resume = explicitly continue. pause = suspend. stop = cancel. "
    "fragment = incomplete phrase. backchannel = acknowledgment without instructions. noise = meaningless sound. "
)
CONTINUATION = (
    "For continuous speech, check whether the previous utterance lacked an "
    "argument and this one supplies only that argument. "
    "If so, transcribe only this utterance with intent complete. Never classify an "
    "isolated argument as action. Otherwise classify independently."
)


def decode(data: dict, classify: bool, previous: str = "") -> Transcript:
    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty transcript")
    if not classify:
        return Transcript(text, "transcript")
    intent = data.get("intent")
    kind = data.get("kind")

    if kind == "noise" or intent == "noise":
        return Transcript(text, "noise", "backchannel" if intent == "backchannel" else "")
    if intent == "backchannel":
        return Transcript(text, "noise", "backchannel")
    if kind == "fragment" and intent not in ("context", "feedback"):
        return Transcript(text, "fragment")
    if kind not in (None, "request", "fragment"):
        return Transcript(text, "request", "inquiry" if intent == "question" else "context")
    if kind == "request" and intent is None:
        return Transcript(text, "request", "inquiry")
    if intent == "fragment":
        return Transcript(text, "fragment")
    if intent == "complete" or (intent == "action" and data.get("continuation") is True):
        if not previous:
            return Transcript(text, "fragment")
        return Transcript(previous + " " + text, "request", "action")
    if isinstance(intent, str) and intent in REQUESTS:
        return Transcript(text, "request", intent)
    return Transcript(text, "request", "context")
