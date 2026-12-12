# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session computed-row ledger, without owning an engine or model."""

from dataclasses import dataclass, field

from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState


@dataclass
class DuoSessionState(DefaultDuplexModelSessionState):
    request_id: str | None = None
    fence: int = -1
    connector: object = None
    serializer: object = None
    next_block: int = 0
    ledger: list[int] = field(default_factory=list)
    expected: list[int] = field(default_factory=list)
    reference: object = None
    description: dict | str = field(default_factory=dict)
    fragment: object = None
    busy: bool = False
    intent_done: bool = False
    generation_seed: int | None = None
    history_cursor: int = 0
    sampled_rows: int = 0
    current_text: str = ""
    last_frames: object = None
    session_id: str | None = None
    tenant: str = "official-duplex"
    consumed_input_items: set = field(default_factory=set)
    next_publish: int = 0
    inflight: dict = field(default_factory=dict)
    intent_ready: object = None
    capacity: object = None

    def close(self):
        if self.intent_ready is not None:
            self.intent_ready.set()
        self.inflight.clear()
        self.consumed_input_items.clear()
        if self.connector is not None:
            self.connector.close()
        self.ledger.clear()
        self.expected.clear()
        self.busy = False
        self.last_frames = None


@dataclass
class DuoChunkState:
    request_id: str
    parent_request_id: str
    owner: DuoSessionState
    session_id: str
    fence: int
    next_block: int
    tenant: str
    current_text: str
    busy: bool = True
    final: bool = False
