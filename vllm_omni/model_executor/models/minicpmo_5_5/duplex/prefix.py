# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Static slot-context caching for local MiniCPM-o 5.5 duplex admissions."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from hashlib import sha256

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.request import Request
from vllm.v1.token_buffer import TokenBuffer

from vllm_omni.core.sched.output import DuplexPrefixHit
from vllm_omni.model_executor.common.audio.pcm import decode_pcm_f32le_base64, pcm_f32le_sample_count
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexPolicy

from .config import OPTIONS_KEY
from .tools import CONTEXT


@dataclass(frozen=True, slots=True)
class StaticContext:
    session_id: str
    epoch: int
    before: Sequence[int]
    after: Sequence[int]
    length: int
    audio_id: str | None

    @property
    def digest(self) -> bytes:
        parts = (self.before, self.after, self.length, self.audio_id)
        return sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()


def static_context(buffer: object, prompt_len: int) -> StaticContext | None:
    """Use the plugin's exact context and decoded reference PCM. Never hash a live frame as static."""
    env = buffer.get("duplex") if isinstance(buffer, dict) else None
    if not isinstance(env, dict) or not (
        env.get("data_plane") is True
        and env.get("seq") == 1
        and not env.get("stage0_window")
        and type(env.get("epoch")) is int
        and isinstance(env.get("session_id"), str)
        and env.get("session_id")
        and env.get("scheduler_token_budget") == prompt_len
    ):
        return None
    rt = env.get("runtime_config") or {}
    if not isinstance(rt, dict) or not isinstance(rt.get(OPTIONS_KEY), dict):
        return None
    ctx = rt.get(CONTEXT)
    if not isinstance(ctx, (tuple, list)) or len(ctx) != 2 or rt[OPTIONS_KEY].get("slot_protocol") is not True:
        return None
    if not all(
        isinstance(part, (tuple, list)) and all(type(t) is int and 0 <= t < 2**31 for t in part) for part in ctx
    ):
        return None
    before, after = ctx
    n = rt.get("duplex_first_append_context_tokens")
    if type(n) is not int or not 0 < n < prompt_len:
        return None
    audio_len = n - len(before) - len(after)
    pcm = rt.get("ref_audio_data")
    audio_id = None
    if pcm is not None:
        if rt.get("ref_audio_format") != "pcm_f32le" or rt.get("ref_audio_sample_rate_hz") != 16000:
            return None
        try:
            pcm = decode_pcm_f32le_base64(pcm)
        except ValueError:
            return None
        if audio_len <= 0 or MiniCPMO45DuplexPolicy.audio_token_count(pcm_f32le_sample_count(pcm)) != audio_len:
            return None
        audio_id = "minicpmo55-ref-16k-f32:" + sha256(pcm).hexdigest()
    elif audio_len:
        return None
    return StaticContext(env["session_id"], env["epoch"], before, after, n, audio_id)


def _prepare_static_prefix(scheduler, req: Request, bound: int | None) -> None:
    """Key the initial static prefix only. Do not change IDs presented to sampling or model code."""
    if (
        not getattr(scheduler.vllm_config.model_config, "use_v2_model_runner", True)
        or scheduler.connector is not None
        or scheduler.num_hash_lookahead_tokens
        or not req.resumable
        or req.prompt_token_ids is None
        or req.prompt_embeds is not None
        or req.mm_features
        or not req._block_hasher
        or req.num_output_tokens
        or req.num_computed_tokens
        or req.num_preemptions
        or req.lora_request is not None
    ):
        return
    groups = scheduler.kv_cache_manager.coordinator.single_type_managers
    if len(groups) < 2 or any(g.block_size != scheduler.block_size for g in groups):
        return
    kv = next((i for i, g in enumerate(groups) if isinstance(g, FullAttentionManager)), None)
    if kv is None or any(not isinstance(g, MambaManager) for i, g in enumerate(groups) if i != kv):
        return
    parsed = static_context(getattr(req, "model_intermediate_buffer", None), req.num_prompt_tokens)
    if parsed is None:
        return
    before, after, n = parsed.before, parsed.after, parsed.length
    audio_len = n - len(before) - len(after)
    view = copy(req)
    view.block_hashes = []
    view.cache_salt = "minicpmo55:duplex:v1:" + repr(req.cache_salt)
    view._all_token_ids = TokenBuffer([*before, *([0] * audio_len), *after, *req.prompt_token_ids[n:]])
    view.mm_features = []
    if parsed.audio_id is not None:
        view.mm_features.append(
            MultiModalFeatureSpec(
                modality="audio",
                data=None,
                identifier=parsed.audio_id,
                mm_position=PlaceholderRange(offset=len(before), length=audio_len),
                is_metadata_only=True,
            )
        )
    view.mm_features.append(
        MultiModalFeatureSpec(
            modality="duplex_live",
            data=None,
            identifier="minicpmo55-live:" + req.request_id,
            mm_position=PlaceholderRange(offset=n, length=req.num_prompt_tokens - n),
            is_metadata_only=True,
        )
    )
    req.block_hashes[:] = req._block_hasher(view)
    req.prefix_cache_hit_limit = n if bound is None else min(bound, n)
    req._local_duplex_static_tokens = n
    req._local_duplex_layout = (kv, scheduler.block_size, parsed.session_id, parsed.epoch, parsed.digest)


@dataclass(frozen=True, slots=True)
class _PendingChunk:
    start: int
    first_hash: bytes
    checkpoints: tuple[tuple[int, bytes], ...]


class MiniCPMO55SchedulerPrefixPolicy:
    """Admit verified slot context and keep unconfirmed prefill writes private."""

    def __init__(self) -> None:
        self._writes: dict[str, deque[_PendingChunk]] = defaultdict(deque)

    def prepare_lookup(self, scheduler, request: Request) -> None:
        bound = request.prefix_cache_hit_limit
        request._local_duplex_layout = None
        request._local_duplex_hit = None
        request.prefix_cache_hit_limit = 0
        _prepare_static_prefix(scheduler, request, bound)

    def book(self, scheduler, step) -> None:
        """Record static writes in scheduler order, including detached recurrent states."""
        for req_id, width in step.num_scheduled_tokens.items():
            req = scheduler.requests[req_id]
            start = req.num_computed_tokens - width
            if not 0 <= start < getattr(req, "_local_duplex_static_tokens", 0):
                continue
            index = start // scheduler.hash_block_size
            if index >= len(req.block_hashes):
                continue
            pool = scheduler.kv_cache_manager.block_pool
            checkpoints = []
            for group in (step.mamba_prefill_checkpoints or {}).values():
                if req_id in group:
                    block_id = group[req_id][1]
                    key = pool.blocks[block_id].block_hash
                    if key is not None:
                        checkpoints.append((block_id, key))
            self._writes[req_id].append(_PendingChunk(start, req.block_hashes[index], tuple(checkpoints)))

    def lookup_limit(self, scheduler, request: Request, bound: int | None) -> int:
        request._local_duplex_hit = None
        if request.num_preemptions or not getattr(request, "_local_duplex_layout", None):
            return 0
        limit = request.get_max_cache_hit_length(bound)
        for chunks in self._writes.values():
            first = chunks[0]
            if first.start >= limit:
                continue
            index = first.start // scheduler.hash_block_size
            if index < len(request.block_hashes) and request.block_hashes[index] == first.first_hash:
                limit = first.start
        return limit

    def validate_lookup(self, scheduler, request: Request, result) -> int:
        """Return the accepted length or a smaller bound for a fresh joint lookup."""
        blocks, n, _, divergent = result
        if divergent or not request._local_duplex_layout:
            return 0
        kv, b, session, epoch, signature = request._local_duplex_layout
        ids = blocks.get_block_ids()
        count = n // b
        if len(ids) != len(scheduler.kv_cache_manager.coordinator.single_type_managers):
            return 0
        if not count or n % b or n > request.prefix_cache_hit_limit or min(map(len, ids)) < count:
            return 0
        full = tuple(ids[kv][:count])
        states = tuple(group[count - 1] for i, group in enumerate(ids) if i != kv)
        if any(block <= 0 for block in full):
            return 0
        pool = scheduler.kv_cache_manager.block_pool
        for index in range(count):
            if pool.is_block_unmaterialized(blocks.blocks[kv][index]):
                return index * b
        if any(block <= 0 or pool.is_block_unmaterialized(pool.blocks[block]) for block in states):
            return n - b
        request._local_duplex_hit = DuplexPrefixHit(
            request.request_id, session, epoch, n, request.num_prompt_tokens, b, kv, full, states, signature
        )
        return n

    def confirm(self, req_id: str) -> None:
        chunks = self._writes.get(req_id)
        if not chunks:
            return
        chunks.popleft()
        if not chunks:
            del self._writes[req_id]

    def discard(self, scheduler, req_id: str) -> None:
        chunks = self._writes.pop(req_id, None)
        if not chunks:
            return
        first = chunks[0].start // scheduler.block_size
        groups = scheduler.kv_cache_manager.get_blocks(req_id).blocks
        invalid = {block.block_id for group in groups for block in group[first:] if not block.is_null}
        pool = scheduler.kv_cache_manager.block_pool
        for chunk in chunks:
            for block_id, key in chunk.checkpoints:
                if pool.blocks[block_id].block_hash == key:
                    invalid.add(block_id)
        scheduler.kv_cache_manager.evict_blocks(invalid)
