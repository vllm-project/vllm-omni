# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Translate Realtime tools at the MiniCPM-o 5.5 protocol boundary."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from typing import Any
from xml.etree import ElementTree

from tokenizers.decoders import DecodeStream

from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError

from .tool_sampling import SlotDecoder
from .units import ToolUnit, parse_unit

TOOLS = "minicpmo55_tools"
EVENTS = "minicpmo55_events"
CONTEXT = "minicpmo55_context"


def tool_definitions(tools: list) -> list[dict]:
    result = []
    names = set()
    for item in tools:
        if not isinstance(item, Mapping) or item.get("type") != "function":
            raise DuplexRuntimeConfigError("Expected a function declaration")
        function = item.get("function", item)
        if not isinstance(function, Mapping):
            raise DuplexRuntimeConfigError("Invalid function definition")
        name = function.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise DuplexRuntimeConfigError("Tool names must be non-empty and unique")
        names.add(name)
        fields = {
            key: function[key]
            for key in ("name", "description", "parameters", "strict")
            if function.get(key) is not None
        }
        result.append({"type": "function", "function": fields})
    return result


class ToolProtocol:
    """Use the trusted checkpoint's schema-aware XML codec on the server only."""

    def __init__(self, tokenizer, codec):
        self.tokenizer = tokenizer
        self.codec = codec
        if hasattr(codec, "get_tool_serializer"):
            self.serializer = codec.get_tool_serializer("minicpm4_xml")
            self.ordinary = codec.OrdinaryTokenizer(tokenizer)
        else:
            self.serializer = codec.get_o5_tool_serializer("minicpm4_xml")
            self.ordinary = codec.O5OrdinaryTokenizer(tokenizer)
        self.start = self.token("<tool_call>")
        self.end = self.token("</tool_call>")
        try:
            slots = SlotDecoder.from_tokenizer(tokenizer)
        except ValueError as exc:
            raise DuplexRuntimeConfigError(str(exc)) from exc
        self.spoken_end = slots.spoken_end
        self.stop = slots.non_spoken_end
        self.abort = slots.abort
        self.budget_reached = slots.budget_reached
        self.listen = self.token("<|listen|>")
        self.turn_end = self.token("<|turn_eos|>")
        self.spoken_boundaries = frozenset(
            self.token(t)
            for t in (
                "<|listen|>",
                "<|tts_eos|>",
                "<|chunk_eos|>",
                "<|chunk_tts_eos|>",
                "<unit>",
                "</unit>",
            )
        )

    def parse_unit(self, ids: Sequence[int]) -> ToolUnit | None:
        return parse_unit(
            ids,
            spoken_end=self.spoken_end,
            stop=self.stop,
            listen=self.listen,
            spoken_boundaries=self.spoken_boundaries,
        )

    @classmethod
    def from_model(cls, tokenizer, model_config):
        import sys

        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        if not model_config.trust_remote_code:
            raise DuplexRuntimeConfigError("MiniCPM-o 5.5 tools require the checkpoint's trusted FC codec")
        definition = get_class_from_dynamic_module(
            "fc_protocol.OpenAIToolDefinition", model_config.model, revision=model_config.revision
        )
        return cls(tokenizer, sys.modules[definition.__module__])

    def token(self, text: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(text)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            raise DuplexRuntimeConfigError(f"Missing MiniCPM-o control token {text}")
        return int(token_id)

    def context(self, tools: list[dict], prefix: str, instructions: str, audio: bool) -> tuple[list[int], list[int]]:
        encode = self.ordinary.encode_ordinary
        try:
            definitions = self.codec.parse_and_validate_tools(tools)
            block = self.serializer.render_tool_system_block(definitions)
            before = [self.token("<|im_start|>"), *encode("system\n"), *encode(prefix)]
            after = []
            if audio:
                before.append(self.token("<|audio_start|>"))
                after.append(self.token("<|audio_end|>"))
            for part in (instructions, block.preamble, block.definitions, block.guidelines):
                after.extend(encode(part))
            after.append(self.token("<|im_end|>"))
            return before, after
        except (ValueError, TypeError) as exc:
            raise DuplexRuntimeConfigError("Invalid MiniCPM-o tool definitions or system prompt") from exc

    def events(self, pending: list[dict]) -> list[int]:
        ids = [self.token("<input_event_slot>")]
        for event in pending:
            ids.extend([self.token("<tool_response_event>"), self.token("<tool_call_id>")])
            ids.extend(self.ordinary.encode_ordinary(event["call_id"]))
            ids.append(self.token("</tool_call_id>"))
            if "output" in event:
                ids.append(self.token("<tool_response>"))
                ids.extend(self.ordinary.encode_ordinary(event["output"]))
                ids.append(self.token("</tool_response>"))
            else:
                ids.append(self.token("<|tool_started|>"))
            ids.append(self.token("</tool_response_event>"))
        ids.append(self.token("</input_event_slot>"))
        return ids


@dataclass
class ToolStream:
    """Keep only the current XML fragment, across non-spoken slot boundaries."""

    protocol: ToolProtocol
    definitions: dict[str, Any]
    fragment: list[int] | None = None
    sequence: Iterator[int] = field(default_factory=lambda: count(1))
    consumed: int = 0
    unit_finals: deque[bool] = field(default_factory=deque)
    decoder: DecodeStream | None = None

    @classmethod
    def create(cls, protocol, tools):
        definitions = protocol.codec.parse_and_validate_tools(tools)
        return cls(protocol, {tool.function.name: tool for tool in definitions})

    def feed(self, ids: Sequence[int]):
        """Consume one non-spoken slot, carrying unfinished XML only across budget cutoffs."""
        protocol = self.protocol
        for token in ids:
            if token == protocol.abort:
                self.fragment = None
            elif token == protocol.start:
                self.fragment = []
            elif token == protocol.end and self.fragment is not None:
                fragment, self.fragment = self.fragment, None
                call_number = next(self.sequence)
                wire = protocol.ordinary.decode_ordinary(fragment)
                try:
                    name = ElementTree.fromstring(wire).get("name")
                    if name not in self.definitions:
                        raise ValueError("Undeclared function")
                    call = protocol.serializer.deserialize_tool_call(wire, self.definitions[name])
                except (ElementTree.ParseError, ValueError, TypeError):
                    yield {"error_code": "invalid_tool_call", "error": "Invalid MiniCPM-o tool call"}
                    continue
                yield {
                    "function_call": {
                        "name": name,
                        "call_id": f"fc_call_{call_number:06d}",
                        "arguments": json.dumps(call.function.arguments, ensure_ascii=False),
                    }
                }
            elif self.fragment is not None and protocol.ordinary.is_ordinary_token_id(token):
                self.fragment.append(token)
        if not ids or ids[-1] != protocol.budget_reached:
            self.fragment = None
