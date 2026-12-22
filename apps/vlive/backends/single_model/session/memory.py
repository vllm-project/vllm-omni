# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind reviewed observations to the same revision as their task turn."""

import asyncio
import base64
import io

from PIL import Image

from apps.vlive.core.context import TaskContext
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLedger, source_refs
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
from vllm_omni.engine.duplex.session.visual_history import SessionVisualHistory
from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage, VisualMemory


def _thumbnail(jpeg: str) -> EncodedVisualImage:
    with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True)), formats=["JPEG"]) as image:
        if max(image.size) > 2048:
            raise ValueError("oversized visual source")
        image.thumbnail((192, 128))
        return EncodedVisualImage.from_image(image.convert("RGB"))


class OmniTaskContext(TaskContext):
    """Only the live session owns visual data. No image or credential enters disk memory."""

    def __init__(self, restored: list):
        self.snapshot: DuplexHistorySnapshot | None = None
        self.revision = 0
        self.versions: dict[int, int] = {}
        self.frames: dict[int, tuple[str, EncodedVisualImage, str]] = {}
        self.ledger = DuplexContextLedger()
        self.visual = SessionVisualHistory(memory=VisualMemory(chunk_frames=1, mid_group=3, max_long=4))
        super().__init__(restored)

    def record(self, packet: int, **values: str) -> None:
        before = dict(self.rows.get(packet, {}))
        super().record(packet, **values)
        if before == self.rows.get(packet):
            return
        self.revision += 1
        self.frames.pop(packet, None)
        self.versions[packet] = self.revision
        for expired in self.versions.keys() - self.rows.keys():
            del self.versions[expired]
            self.frames.pop(expired, None)
        self._refresh()

    def _refresh(self) -> None:
        ids = tuple(sorted(self.rows))
        messages = []
        for key in ids:
            message = dict(self.rows[key])
            if key in self.frames:
                message["content"] = [dict(type="image_url", image_url=dict(url=self.frames[key][0]))]
            messages.append(message)
        snapshot = DuplexHistorySnapshot(
            messages=tuple(messages),
            source_ids=ids,
            item_ids=tuple(map(str, ids)),
            source_revisions=tuple(self.versions[k] for k in ids),
            history_revision=self.revision,
        )
        self.ledger.refresh(snapshot)
        self.visual.reconcile(snapshot.messages, source_refs(snapshot, *ids), self.ledger)
        self.snapshot = snapshot

        while work := self.visual.plan(required_end=len(ids), completed_end=len(ids), max_images=1):
            memory = self.visual.memory
            if work.source is None:
                item = work.inputs[work.start]
                _, image, _ = self.frames[item.source.source_id]
                if self.visual.commit_batch(work, [image]) is None:
                    raise ValueError("stale visual input")
                continue
            if work.source.kind == "frames":
                text = self.frames[work.inputs[-1].source.source_id][2]
            else:
                text = " | ".join(s.text for s in self.visual.resolved(memory.mid_term))

            if not self.visual.apply(work, snapshot, text=text, token_count=len(text.encode())):
                raise ValueError("inconsistent visual history")

    async def remember(self, packet: int, frame: str, jpeg: str, evidence: str) -> None:
        revision = self.versions.get(packet)
        if revision is None or not evidence.strip():
            return
        try:
            image = await asyncio.to_thread(_thumbnail, jpeg)
        except (ValueError, OSError, Image.DecompressionBombError):
            return
        if self.versions.get(packet) != revision:
            return
        self.revision += 1
        self.versions[packet] = self.revision
        self.frames[packet] = (frame, image, evidence.strip()[:160])
        self._refresh()

    def prior(self, packet: int) -> list:
        snapshot = self.snapshot
        if snapshot is None:
            return []
        prior = self.recent(packet, zip(snapshot.source_ids, snapshot.messages, strict=True))
        summaries = []
        for summary in self.visual.summaries():
            node = self.ledger.get(self.visual.nodes[summary.last_id].node_id)
            if node and all(ref.source_id < packet for ref in node.sources):
                summaries.append(dict(past_visual_review=summary.text))
        return summaries + prior
