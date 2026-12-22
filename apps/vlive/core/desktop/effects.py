# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Desktop effect identity and bounded, task-scoped replay protection."""

import hashlib
import json
from dataclasses import dataclass, field, replace

from apps.vlive.core.desktop.accessibility import OPERATIONS
from apps.vlive.core.desktop.state import DesktopState
from apps.vlive.core.tool_protocol import AwaitReceipt, Dispatch, Receipt, decode_receipt, parse_object


def effect_key(fn: dict, ui: DesktopState | None = None) -> bytes:
    """Use Omni's call identity but retain only a digest across interruptions."""
    arguments = fn["arguments"]
    parsed = parse_object(arguments)
    if ui and ui.window_token and ui.focus_token and fn["name"] == "type_text":
        parsed = dict(window=ui.window_token, focus=ui.focus_token, arguments=parsed)
        arguments = json.dumps(parsed)
    if ui and fn["name"] in OPERATIONS:
        # Frame-local IDs change even when the requested effect is identical.
        control = ui.target(parsed)
        parsed = dict(app=ui.app, role=control["role"], label=control["label"], path=control.get("path"))
        arguments = json.dumps(parsed)
    try:
        from vllm_omni.engine.duplex.session.tool_calls import tool_call_fingerprint
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "torch",
            "vllm",
            "vllm_omni",
            "vllm_omni.engine.duplex.session",
            "vllm_omni.engine.duplex.session.tool_calls",
        }:
            raise
        # The isolated Mac bundle omits the engine. Match upstream byte for byte.
        canonical = json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        fingerprint = fn["name"] + "\0" + canonical
    else:
        fingerprint = tool_call_fingerprint(fn["name"], arguments)
    return hashlib.sha256(fingerprint.encode("utf-8", errors="surrogatepass")).digest()


@dataclass(frozen=True)
class Step:
    call: dict
    receipt: Receipt
    output: str
    identity: bytes | None = None

    @property
    def observed(self) -> bool:
        return self.receipt.phase == Dispatch.OBSERVED

    def matches(self, fn: dict, identity: bytes | None = None) -> bool:
        return (self.identity or effect_key(self.call["function"])) == (identity or effect_key(fn))


@dataclass
class InterruptedEffects:
    """Keep only inert, task-scoped duplicate guards across attempts."""

    origin: int | None = None
    keys: set[bytes] = field(default_factory=set)
    pending: dict[str, tuple[AwaitReceipt, bytes]] = field(default_factory=dict)

    def remember(
        self, origin: int, history: list[Step], pending: AwaitReceipt | None = None, identity: bytes | None = None
    ) -> None:
        if pending and not identity:
            raise ValueError("pending action needs an effect identity")
        if not pending and not history:
            return
        if self.origin != origin:
            self.origin = origin
            self.keys.clear()
            self.pending.clear()
        for step in history:
            if step.receipt.phase in (Dispatch.UNKNOWN, Dispatch.POSTED):
                self.keys.add(step.identity or effect_key(step.call["function"]))
        if pending and identity:
            self.pending[pending.call_id] = (replace(pending, point=None), identity)

    def blocks(self, origin: int | None, identity: bytes) -> bool:
        return bool(
            origin is not None
            and self.origin == origin
            and (
                len(self.keys) + len(self.pending) >= 32
                or identity in self.keys
                or any(identity == key for _, key in self.pending.values())
            )
        )

    def settle(self, origin: int | None, item: dict) -> tuple[str, Receipt] | None:
        cid = item.get("call_id")
        if origin is None or origin != self.origin or not isinstance(cid, str) or cid not in self.pending:
            return None
        pending, key = self.pending[cid]
        try:
            receipt = decode_receipt(item.get("output"), pending)
        except (ValueError, TypeError, RecursionError):
            return None
        del self.pending[cid]
        if receipt.phase is not Dispatch.NOT_STARTED:
            self.keys.add(key)
        return pending.name, receipt
