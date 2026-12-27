# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Static slot-context caching for local MiniCPM-o 5.5 duplex admissions."""

from __future__ import annotations

import json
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


def prepare_lookup(scheduler, req: Request) -> None:
    """Key the initial static prefix only. Do not change IDs presented to sampling or model code."""
    bound = req.prefix_cache_hit_limit
    req._local_duplex_layout = None
    req._local_duplex_hit = None
    req.prefix_cache_hit_limit = 0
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
    if len(groups) != 2 or any(g.block_size != scheduler.block_size for g in groups):
        return
    kv = next((i for i, g in enumerate(groups) if isinstance(g, FullAttentionManager)), None)
    if kv is None or not isinstance(groups[1 - kv], MambaManager):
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
    req._local_duplex_layout = (kv, scheduler.block_size, parsed.session_id, parsed.epoch, parsed.digest)


def record_lookup(req: Request, result) -> None:
    """Retain only the joint local hit, never the potentially larger single-group boundary."""
    blocks, n, _, divergent = result
    if not n or divergent:
        return
    kv, b, session, epoch, signature = req._local_duplex_layout
    ids = blocks.get_block_ids()
    count = n // b
    if len(ids) != 2 or not count or n % b or n > req.prefix_cache_hit_limit or min(map(len, ids)) < count:
        return
    full = tuple(ids[kv][:count])
    last = ids[1 - kv][count - 1]
    if last > 0 and all(block > 0 for block in full):
        req._local_duplex_hit = DuplexPrefixHit(
            req.request_id, session, epoch, n, req.num_prompt_tokens, b, kv, full, last, signature
        )
