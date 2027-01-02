# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import base64
import copy
import hashlib
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path, PurePosixPath
from threading import BoundedSemaphore, Event, Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from vllm.logger import init_logger
from vllm.multimodal.image import open_image

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork, duplex_input_work
from vllm_omni.core.sched.window_policy import WindowOperation
from vllm_omni.engine.duplex.token_log import TOKEN_LOG_RUNTIME_KEY, TokenLogConfig, log_token_record
from vllm_omni.model_executor.common.streaming_slice import VirtualPaddedPrompt, expand_pad_embed, optional_int
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    has_colocated_npu_duplex_placement,
    supports_npu_audio_batching_without_preparation,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import (
    INTERRUPTION_KEY,
    MiniCPMO45DuplexPolicy,
    MiniCPMO45TurnState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import EvictionCheckpoints
from vllm_omni.platforms.npu.graph_tools import NPUGraphCaptureError

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch import nn

logger = init_logger(__name__)

_MINICPMO45_SPECIAL_TOKEN_FIELDS = MiniCPMO45DuplexPolicy.SPECIAL_TOKEN_FIELDS
_MINICPMO45_OPTIONAL_TOKEN_FIELDS = MiniCPMO45DuplexPolicy.OPTIONAL_TOKEN_FIELDS
_MINICPMO45_FRAME_POOL_LOCK = Lock()
_MINICPMO45_FRAME_POOLS: dict[tuple[int, bool], ThreadPoolExecutor] = {}
_MAX_EARLY_FRAME_BATCHES = 32
_MAX_VISION_CPU_WORKERS = 8
_MINICPMO45_SHARED_CONTEXT_CACHE_MAX_SIZE = 32


def _vision_cpu_budget() -> int:
    """Bound both pools by process affinity and the visible Linux CPU quota."""
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        with suppress(OSError):
            available = len(os.sched_getaffinity(0))
    workers = min(_MAX_VISION_CPU_WORKERS, available)
    with suppress(OSError, ValueError):
        groups = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
        quota = _cgroup_cpu_budget(groups, mounts)
        if quota is not None:
            workers = min(workers, quota)
    return workers


def _unescape_mountinfo_path(path: str) -> str:
    return path.replace(r"\040", " ").replace(r"\011", "\t").replace(r"\012", "\n").replace(r"\134", "\\")


def _cgroup_cpu_budget(groups: str, mounts: str) -> int | None:
    memberships: dict[str, PurePosixPath] = {}
    for entry in groups.splitlines():
        _, controllers, membership = entry.split(":", 2)
        if not controllers or "cpu" in controllers.split(","):
            memberships["cgroup" if controllers else "cgroup2"] = PurePosixPath(membership)

    direct_mounts: dict[str, list[tuple[Path, Path]]] = {}
    relative_mounts: dict[str, list[tuple[Path, Path]]] = {}
    for entry in mounts.splitlines():
        mount, _, fs = entry.partition(" - ")
        kind, _, options = fs.split(maxsplit=2)
        if kind not in memberships or (kind == "cgroup" and "cpu" not in options.split(",")):
            continue
        mount_root, mount_point = mount.split()[3:5]
        root = PurePosixPath(_unescape_mountinfo_path(mount_root))
        group_path = memberships[kind]
        if not group_path.is_absolute() or ".." in group_path.parts:
            continue
        direct = group_path.is_relative_to(root)
        relative = group_path.relative_to(root if direct else "/")
        directory = Path(_unescape_mountinfo_path(mount_point))
        group = directory.joinpath(*relative.parts)
        if group.is_dir():
            resolved = direct_mounts if direct else relative_mounts
            resolved.setdefault(kind, []).append((directory, group))

    limits = []
    for kind in memberships:
        resolved_mounts = direct_mounts.get(kind, [])
        if not resolved_mounts and len(relative_mounts.get(kind, [])) == 1:
            resolved_mounts = relative_mounts[kind]
        for directory, group in resolved_mounts:
            limits.extend(_cgroup_mount_cpu_limits(kind, directory, group))
    return min(limits, default=None)


def _cgroup_mount_cpu_limits(kind: str, directory: Path, group: Path) -> Generator[int, None, None]:
    for path in (group, *group.parents):
        if not path.is_relative_to(directory):
            break
        with suppress(OSError, ValueError):
            if kind == "cgroup2":
                quota, period = (path / "cpu.max").read_text(encoding="utf-8").split()
                if quota == "max":
                    continue
            else:
                quota = (path / "cpu.cfs_quota_us").read_text(encoding="utf-8")
                period = (path / "cpu.cfs_period_us").read_text(encoding="utf-8")
            quota_us, period_us = int(quota), int(period)
            if quota_us > 0 and period_us > 0:
                yield max(1, quota_us // period_us)


def _frame_preprocess_pool(max_workers: int | None, *, prefetch: bool = False) -> ThreadPoolExecutor | None:
    """Keep incoming prefetch work separate from scheduled frame preparation."""
    available = os.cpu_count() or 1
    workers = min(4 if max_workers is None else max_workers, available)
    if workers <= 1:
        return None
    key = workers, prefetch
    with _MINICPMO45_FRAME_POOL_LOCK:
        pool = _MINICPMO45_FRAME_POOLS.get(key)
        if pool is None:
            name = "minicpmo45-prefetch" if prefetch else "minicpmo45-frames"
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
            _MINICPMO45_FRAME_POOLS[key] = pool
    return pool


class EncoderRequestError(RuntimeError):
    """The encoder failed a batch but can still serve other sessions."""


class _UnrecoverableWindowError(RuntimeError):
    """The admitted request cannot reproduce its accepted history."""


@dataclass
class _MiniCPMO45WindowUnit:
    embeds: list[Any] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    seq: int | None = None
    input_len: int | None = None
    history_before: list[int] | None = None
    tool_frames: list[list[int]] = field(default_factory=list)


@dataclass
class _MiniCPMO45CarriedWindow:
    """A finished Stage-0 request's completed window units, kept in host memory."""

    #: Every unit's embeds, concatenated; on the host, so no GPU memory is held.
    embeds: torch.Tensor | None
    #: Rows of each original embed tensor, unit after unit.
    rows: list[int]
    #: Embed tensors per unit.
    unit_sizes: list[int]
    token_ids: list[list[int]]
    device: torch.device | str | None
    #: Accepted physical prefix and suffix on either side of a context summary.
    header: _MiniCPMO45CarriedWindow | None = None
    sampling_history: list[int] = field(default_factory=list)
    archived_tools: list[list[int]] = field(default_factory=list)
    #: Units whose embeds could not be packed; kept as they are.
    units: list[_MiniCPMO45WindowUnit] | None = None
    tool_frames: list[list[list[int]]] = field(default_factory=list)

    @classmethod
    def pack(cls, units: list[_MiniCPMO45WindowUnit]) -> _MiniCPMO45CarriedWindow:
        import torch

        tensors = [embed for unit in units for embed in unit.embeds]
        first = tensors[0] if tensors else None
        if first is None or not all(
            isinstance(t, torch.Tensor)
            and t.dim() == 2
            and t.dtype == first.dtype
            and t.shape[1] == first.shape[1]
            and t.device == first.device
            for t in tensors
        ):
            if first is not None:
                logger.warning_once(
                    "MiniCPM-o carried window embeds are not uniform 2-D tensors; keeping them in place"
                )
            return cls(None, [], [], [], None, units=list(units))
        packed = torch.cat(tensors)
        # A pinned, stream-ordered copy: the step does not wait for it, and unpack's copy back runs after it.
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=packed.is_cuda)
        host.copy_(packed, non_blocking=packed.is_cuda)
        return cls(
            embeds=host,
            rows=[int(t.shape[0]) for t in tensors],
            unit_sizes=[len(unit.embeds) for unit in units],
            token_ids=[list(unit.token_ids) for unit in units],
            tool_frames=[list(unit.tool_frames) for unit in units],
            device=first.device,
        )

    def unpack(self) -> list[_MiniCPMO45WindowUnit]:
        if self.units is not None or self.embeds is None:
            return [
                _MiniCPMO45WindowUnit(unit.embeds, unit.token_ids, tool_frames=list(unit.tool_frames))
                for unit in self.units or ()
            ]
        parts = iter(self.embeds.to(self.device, non_blocking=True).split(self.rows))
        return [
            _MiniCPMO45WindowUnit(embeds=[next(parts) for _ in range(size)], token_ids=ids, tool_frames=tools)
            for size, ids, tools in zip(self.unit_sizes, self.token_ids, self.tool_frames, strict=True)
        ]


@dataclass
class _MiniCPMO45Stage0SessionState(MiniCPMO45TurnState):
    session_id: str
    #: Any: MiniCPM-o remote-code processor (transformers, no importable type).
    streaming_processor: Any | None = None
    audio_buffer: NDArray[np.float32] = field(default_factory=lambda: np.array([], dtype=np.float32))
    audio_chunk_idx: int = 0
    #: Streaming audio-encoder chunks only. VISION units advance
    #: ``audio_chunk_idx`` but leave the mel processor on its first window.
    audio_encoder_chunk_idx: int = 0
    context_embeds: list[torch.Tensor] = field(default_factory=list)
    context_token_ids: list[int] = field(default_factory=list)
    context_prefix_embeds: list[Any] = field(default_factory=list)
    context_prefix_token_ids: list[int] = field(default_factory=list)
    context_suffix_embeds: list[Any] = field(default_factory=list)
    context_suffix_token_ids: list[int] = field(default_factory=list)
    archived_tools: list[list[int]] = field(default_factory=list)
    window_units: list[_MiniCPMO45WindowUnit] = field(default_factory=list)
    evicted_sampling_history: EvictionCheckpoints[list[int] | None] = field(default_factory=EvictionCheckpoints)
    window_enabled: bool = False
    window_previous_ids: list[int] = field(default_factory=list)
    window_previous_marker: list[int] = field(default_factory=list)
    pending_window_unit: _MiniCPMO45WindowUnit | None = None
    pending_window_generated_tokens: list[int] = field(default_factory=list)
    #: Completed units of the session's previous Stage-0 request (a barge-in
    #: ended it), waiting for the scheduler's first window plan of this one.
    carried_window_units: list[_MiniCPMO45WindowUnit] = field(default_factory=list)
    # Only the latest two append versions can straddle an asynchronous cancel.
    replay_inputs: dict[
        int, tuple[list[_MiniCPMO45WindowUnit], int, list[int], torch.Tensor, tuple[int, ...], list[list[int]]]
    ] = field(default_factory=dict)
    opened_assistant_turn_segment: tuple[str, int] | None = None
    prepared_append_identity: tuple[int | None, int] | None = None
    prepared_inputs_embeds: torch.Tensor | None = None
    prepared_input_token_ids: list[int] = field(default_factory=list)
    prepared_result: dict[str, object] = field(default_factory=dict)
    #: Streaming-encoder state: a ``StreamingAudioKVCache`` on the batched
    #: path, else the opaque transformers cache handed back to the model.
    audio_past_key_values: object | None = None
    encoder_error: str | None = None
    #: Append identity of the last prefill that did work (successful or not).
    attempted_append_identity: tuple[int | None, int] | None = None
    #: This step's batched prefill result, taken by the append's own preprocess.
    staged_prefill: tuple[tuple[int | None, int], dict[str, object]] | None = None
    pending_terminator_token: int | None = None
    last_terminator_token: int | None = None
    #: Set from the server-owned ``duplex_token_log`` runtime key; ``None`` keeps the log off.
    token_log: TokenLogConfig | None = None
    #: ``(epoch, seq)`` of the last logged append; deduplicates chunked prefill
    #: slices and replays unless a preemption rebuild forces a fresh record.
    token_log_last_identity: tuple[int | None, int | None] | None = None
    quiet_audio_units: int = 0
    speech_after_idle: bool = False
    idle_reply_due: bool = False
    pending_speech_append_identity: tuple[int | None, int] | None = None
    generated_tokens: list[int] = field(default_factory=list)
    # Sage-Interaction protocol switches (default False so stock MiniCPM-o 4.5 is unchanged).
    wrap_unit_audio_markers: bool = False
    allow_speech_interruption: bool = False
    max_speak_tokens_per_chunk: int | None = None
    max_delegate_query_tokens: int | None = None
    in_delegate_unit: bool = False
    keep_listen_on_speech: bool = False
    #: Whether a listen returned by the current step is kept as a speech yield; rewritten every step.
    keep_listen_this_step: bool = False
    # Per-append raw draws and their returned IDs. A sampled listen can be
    # converted to tts_bos, and forced controls do not enter the penalty history.
    replay_samples: dict[int, tuple[list[int], list[tuple[int, int | None]]]] = field(default_factory=dict)
    last_raw_draw: int | None = None

    def accepted_sampling_history(self, seq: int, accepted) -> list[int] | None:
        base, draws = self.replay_samples.get(seq, ([], []))
        prefix = draws[: len(accepted)]
        if [final for final, _ in prefix] != list(accepted):
            return None
        return [*base, *(raw for _, raw in prefix if raw is not None)][
            -MiniCPMO45DuplexPolicy.REPETITION_HISTORY_SIZE :
        ]


@dataclass(frozen=True, slots=True)
class _MiniCPMO45AudioEncodeRequest:
    """One streaming unit a prefill needs encoded; ``_stage_prefill_steps`` yields it."""

    #: Any: transformers BatchFeature (or the dict fallback of _process_streaming_audio).
    batch_feature: Any
    state: _MiniCPMO45Stage0SessionState | None


_PrefillSteps = Generator[_MiniCPMO45AudioEncodeRequest, "torch.Tensor | None", dict[str, object]]


class MiniCPMO45Stage0DuplexRuntime:
    """Build scheduler-owned MiniCPM-o 4.5 Stage0 duplex inputs."""

    _reuse_running_vision = False
    _backend_text_opens_turn = True
    _overlap_camera_decode = False
    unit_token_id: int = -1
    unit_end_token_id: int = -1
    listen_token_id: int = -1
    speak_token_id: int = -1
    tts_bos_token_id: int = -1
    tts_eos_token_id: int = -1
    tts_pad_token_id: int = -1
    chunk_eos_token_id: int = -1
    chunk_tts_eos_token_id: int = -1
    turn_eos_token_id: int = -1
    audio_placeholder_token_id: int = -1
    audio_start_token_id: int = -1
    audio_end_token_id: int = -1
    delegate_token_id: int = -1
    image_start_token_id: int = -1
    image_end_token_id: int = -1

    def __init__(
        self,
        stage_model: nn.Module,
        *,
        model_path: str | None = None,
        device: str = "cuda",
        colocated_npu_duplex: bool = False,
        early_cpu_preprocessing: bool = False,
    ) -> None:
        self.stage_model = stage_model
        self.model_path = model_path
        self.device = device
        self._colocated_npu_duplex = colocated_npu_duplex
        self._whisper_paged_kv = colocated_npu_duplex and getattr(stage_model, "_whisper_paged_kv", False)
        self.sessions: dict[tuple[str, int], _MiniCPMO45Stage0SessionState] = {}
        # (session_id, epoch, seq) -> (frame payload, per-frame embeddings) of this runner step.
        self._prefetched_vision: dict[tuple[str, int | None, int], tuple[tuple[object, ...], list[Any]]] = {}
        self.thinker = getattr(stage_model, "thinker", None) or getattr(stage_model, "model", None) or stage_model
        self.processor = (
            getattr(stage_model, "processor", None)
            or getattr(self.thinker, "processor", None)
            or self._load_processor_from_path(model_path)
        )
        self.tokenizer = (
            getattr(self.processor, "tokenizer", None)
            if self.processor is not None
            else getattr(stage_model, "tokenizer", None)
        )
        self._init_token_ids()
        if self.tokenizer is not None:
            self._require_special_token_ids()
        # ``duplex_incremental_fbank`` (HF override, default off): see incremental_fbank.py.
        self._incremental_fbank = (
            getattr(getattr(stage_model, "config", None), "duplex_incremental_fbank", False) is True
        )
        from .duplex_ingress_fbank_prefetch import IngressFbankPrefetch

        self._ingress = None
        self._vision_cpu_workers = None
        self._vision_prefetch_workers = 0
        self._cube = None
        self._bf16_vision_processor = None
        if colocated_npu_duplex:
            from .vision_bf16 import BF16VisionFrameProcessor

            self._bf16_vision_processor = BF16VisionFrameProcessor.try_create(self.processor)
            if self._bf16_vision_processor is not None:
                from .duplex_cube_frame_preprocess import CubeFramePreprocessor

                self._cube = CubeFramePreprocessor(self._bf16_vision_processor)
                self._cube.warmup(device)
        if (
            colocated_npu_duplex
            or early_cpu_preprocessing
            or getattr(self.thinker, "uses_encoder_engine", False) is True
        ):
            total_workers = _vision_cpu_budget()
            self._vision_prefetch_workers = total_workers // 2 if total_workers >= 4 else 0
            if colocated_npu_duplex and self._vision_prefetch_workers:
                pool = _frame_preprocess_pool(self._vision_prefetch_workers, prefetch=True)
                if pool is not None:
                    self._ingress = IngressFbankPrefetch(pool)
            # Keep the scheduled pool bounded by the visible CPU quota even when
            # early prefetch falls back below the 4-core threshold.
            self._vision_cpu_workers = total_workers - self._vision_prefetch_workers
            if early_cpu_preprocessing and self._vision_prefetch_workers == 0:
                logger.warning_once(
                    "minicpmo_duplex_early_cpu_preprocessing requires a CPU budget of at least 4 cores "
                    "(detected %d). Using scheduled CPU frame preparation instead.",
                    total_workers,
                )
        self._early_vision_slots = BoundedSemaphore(_MAX_EARLY_FRAME_BATCHES)
        self._early_vision_frames_lock = Lock()
        self._early_vision_frames: dict[
            tuple[str, int | None, int], tuple[tuple[object, ...], Future[list[Any] | None], Event]
        ] = {}
        # Built with the model, before its weights load and it switches to eval mode:
        # the streaming encoder's CUDA graphs are captured later, by build_audio_cuda_graph().
        self._audio_graph_attempted = False
        # Cross-session Tier-0 immutable context embedding cache:
        # (instructions, has_ref_audio, initial_user_text, ref_audio_hash) ->
        #   (context_embeds, context_token_ids, prefix_embeds, prefix_token_ids,
        #    suffix_embeds, suffix_token_ids, has_streaming_side_effects)
        self._shared_context_cache: OrderedDict[
            tuple[Any, ...],
            tuple[list[Any], list[int], list[Any], list[int], list[Any], list[int], bool],
        ] = OrderedDict()
        # Barge-in carry, as the scheduler decides it (``apply_carry_ops``): session_id -> the completed
        # window units an aborted Stage-0 request left, and units handed to a session's new request until
        # that request's state is created.
        self._carried_window_units: dict[str, _MiniCPMO45CarriedWindow] = {}
        # session_id -> (request it was handed to, units).
        self._replay_sources: dict[str, str] = {}
        self._replay_windows: dict[str, _MiniCPMO45CarriedWindow] = {}
        self._handed_window_units: dict[str, tuple[str, _MiniCPMO45CarriedWindow]] = {}

    def apply_carry_ops(
        self,
        ops: list[WindowOperation],
        state_of_request: Callable[[str], _MiniCPMO45Stage0SessionState | None],
        live_state_of_session: Callable[[str], _MiniCPMO45Stage0SessionState | None],
    ) -> None:
        """Follow the scheduler's barge-in carry decisions for this step, in order.

        A managed session keeps its accepted input rows, native sampler history
        and the completed part of its open unit before the runner frees the old
        request. The scheduler binds that snapshot to its replacement by request
        ID before sizing the replacement's first prefill. Session teardown
        releases the stored snapshot, including any unused receiver reference.

        Independently managed replicas use the bounded completed-unit offer.
        Its hand and drop operations follow the scheduler's expiry decisions.
        """
        for operation in ops:
            op, session_id, request_id = operation[:3]
            cut = operation[3] if len(operation) > 3 else ()
            if op == "restore":
                if (record := self._replay_windows.get(operation.source_request_id)) is not None:
                    self._replay_windows[request_id] = record
                continue
            if op == "keep":
                state = state_of_request(request_id)
                units: list[_MiniCPMO45WindowUnit] = []
                if state is not None and state.window_enabled:
                    units = [*state.carried_window_units, *state.window_units]
                    if cut:
                        seq, start, rows, accepted, tail = cut
                        record = state.replay_inputs.get(seq)
                        if record is None:
                            logger.error("No accepted MiniCPM-o prefill record for %s, seq=%s", request_id, seq)
                            continue
                        closed, offset, ids, tensor, lengths, archived_tools = record
                        lo = start - offset
                        if lo < 0 or lo + rows > len(ids):
                            logger.error(
                                "Invalid MiniCPM-o accepted span for %s: offset=%s rows=%s", request_id, lo, rows
                            )
                            continue
                        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import accepted_tool_spans

                        spans = accepted_tool_spans(len(ids), lengths, lo, lo + rows)
                        last = _MiniCPMO45WindowUnit(
                            [tensor[lo : lo + rows], *(self._embed_token(t) for t in tail)],
                            [*ids[lo : lo + rows], *tail],
                            tool_frames=[ids[first:end] for first, end in spans],
                        )
                        units = [*closed, last]
                elif not cut and state is None and self._handed_window_units.get(session_id, ("",))[0] == request_id:
                    # Handed to this request but its state was never created: pass the same units on.
                    self._carried_window_units[session_id] = self._handed_window_units.pop(session_id)[1]
                    continue
                self._carried_window_units.pop(session_id, None)
                if not units:
                    # The scheduler keeps only windows with units, so the two sides disagree from here on.
                    logger.warning(
                        "MiniCPM-o barge-in carry: the scheduler kept request %s for session %s, "
                        "but this side has no units for it",
                        request_id,
                        session_id,
                    )
                    continue
                if cut:
                    # An admitted successor may still be waiting for its first GPU
                    # slice, so retain its reference when replacing the source.
                    packed = _MiniCPMO45CarriedWindow.pack(units)
                    history = state.accepted_sampling_history(seq, accepted)
                    if history is None:
                        logger.error("Missing accepted MiniCPM-o sampling history for %s seq=%s", request_id, seq)
                        continue
                    packed.sampling_history = history
                    packed.archived_tools = archived_tools
                    packed.header = _MiniCPMO45CarriedWindow.pack(
                        [
                            _MiniCPMO45WindowUnit(state.context_prefix_embeds, state.context_prefix_token_ids),
                            _MiniCPMO45WindowUnit(state.context_suffix_embeds, state.context_suffix_token_ids),
                        ]
                    )
                    prior_source = self._replay_sources.get(session_id)
                    if prior_source != request_id and prior_source is not None:
                        self._replay_windows.pop(prior_source, None)
                    self._replay_sources[session_id] = request_id
                    self._replay_windows[request_id] = packed
                else:
                    self._carried_window_units[session_id] = _MiniCPMO45CarriedWindow.pack(units)
            elif op == "drop":
                self._carried_window_units.pop(session_id, None)
            elif op == "hand":
                kept = self._carried_window_units.pop(session_id, None)
                if kept is None:
                    # The scheduler only hands what it told this side to keep; the plan check catches the rest.
                    logger.warning("MiniCPM-o barge-in carry: no kept units for session %s", session_id)
                    continue
                live = live_state_of_session(session_id)
                if live is not None:
                    live.carried_window_units = kept.unpack() if live.window_enabled else []
                else:
                    self._handed_window_units[session_id] = (request_id, kept)

    def release_session_window(self, session_id: str) -> None:
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import duplex_stage0_session_id

        self._carried_window_units.pop(session_id, None)
        self._handed_window_units.pop(session_id, None)
        self._replay_sources.pop(session_id, None)
        pending = getattr(self, "_early_vision_frames", None)
        if pending:
            with self._early_vision_frames_lock:
                for key in [key for key in pending if key[0] == session_id]:
                    _, _, discarded = pending.pop(key)
                    discarded.set()
        if getattr(self, "_ingress", None):
            self._ingress.release(session_id)
        for rid in list(self._replay_windows):
            if duplex_stage0_session_id(rid) == session_id:
                self._replay_windows.pop(rid, None)

    def restore_window_units(self, state: _MiniCPMO45Stage0SessionState) -> None:
        """Give a new request's state the units the scheduler handed to its session (:meth:`apply_carry_ops`)."""
        handed = self._handed_window_units.pop(state.session_id, None)
        state.carried_window_units = handed[1].unpack() if handed is not None and state.window_enabled else []

    def forget_handed_window_units(self, session_id: str, request_id: str) -> None:
        """Drop units handed to a request that finished before its state took them."""
        if getattr(self, "_replay_sources", {}).get(session_id) != request_id and hasattr(self, "_replay_windows"):
            self._replay_windows.pop(request_id, None)
        if self._handed_window_units.get(session_id, ("",))[0] == request_id:
            self._handed_window_units.pop(session_id)

    def build_audio_cuda_graph(self) -> bool:
        """Capture the streaming-encoder CUDA graphs once weights are loaded (idempotent; failures stay eager).

        The steady unit's mel-frame count comes from a probe processor configured like a session's: the
        shared processor's default chunk is no model unit, and a first unit has its own size.
        """
        thinker = getattr(self, "thinker", None)
        config = getattr(thinker, "config", None)
        attempted = getattr(self, "_audio_graph_attempted", False)
        self._audio_graph_attempted = True
        if attempted or not bool(getattr(config, "duplex_audio_encoder_cuda_graph", True)):
            return False
        apm = getattr(self.thinker, "apm", None)
        if getattr(apm, "training", False) is True and callable(getattr(apm, "eval", None)):
            apm.eval()  # inference only; the loader's model.eval() covers it as well
        build = getattr(self.thinker, "build_streaming_audio_graph_encoder", None)
        if not callable(build) or self.processor is None:
            return False
        try:
            probe = self._configure_streaming_processor(SimpleNamespace(streaming_processor=None))
            if probe is None:
                return False
            for _ in range(2):  # the first unit, then the steady one
                silence = np.zeros(self._streaming_chunk_size(probe), dtype=np.float32)
                feature = probe.process_audio_streaming(silence, reset=False)
            # A BatchFeature-like mapping or a (features, metadata) tuple, by processor version.
            frames = int((feature["audio_features"] if isinstance(feature, dict) else feature[0]).shape[-1])
        except Exception:
            logger.info(
                "MiniCPM-o could not derive the steady streaming-audio unit shape; "
                "the streaming audio encoder stays eager",
                exc_info=True,
            )
            return False
        return bool(build(unit_frames=frames))

    def _stage_runtime_ready(self) -> bool:
        return self.processor is not None and self.tokenizer is not None and self.thinker is not None

    def _configure_streaming_processor(
        self,
        state: _MiniCPMO45Stage0SessionState | None = None,
    ) -> Any | None:  # Any: MiniCPM-o remote-code processor
        processor = self.processor
        if processor is None:
            return None
        if state is not None:
            if state.streaming_processor is not None:
                return state.streaming_processor
            processor = copy.copy(processor)
            # The streaming mel processor sets its feature extractor's log-mel floor
            # on every chunk (set_spac_log_norm). The shallow copy would share that
            # extractor with self.processor, whose process_audio then normalises the
            # next session's reference voice under whatever floor the last chunk of
            # any session left. One memo also binds the copied mel processor to the
            # session's own extractor; set_streaming_mode rebuilds it on that one.
            memo: dict[int, Any] = {}
            shared_fe = getattr(self.processor, "audio_processor", None)
            if shared_fe is not None:
                processor.audio_processor = copy.deepcopy(shared_fe, memo)
            shared_mel = getattr(self.processor, "_streaming_mel_processor", None)
            if shared_mel is not None:
                processor._streaming_mel_processor = copy.deepcopy(shared_mel, memo)
            state.streaming_processor = processor
        if processor is None:
            return None
        set_streaming_mode = getattr(processor, "set_streaming_mode", None)
        if callable(set_streaming_mode):
            set_streaming_mode(
                mode="exact",
                chunk_ms=int(self._stage_param("chunk_ms", 1000)),
                first_chunk_ms=int(self._stage_param("first_chunk_ms", 1035)),
                cnn_redundancy_ms=int(self._stage_param("cnn_redundancy_ms", 20)),
                enable_sliding_window=True,
                slide_trigger_seconds=30.0,
                slide_stride_seconds=10.0,
            )
            # Match official init_streaming_processor: reset the streaming mel-processor
            # buffers at session init (modeling_minicpmo_unified.py:207).
            reset_streaming = getattr(processor, "reset_streaming", None)
            if callable(reset_streaming):
                reset_streaming()
            return self._maybe_enable_incremental_fbank(processor)
        configure_streaming = getattr(processor, "configure_streaming", None)
        if callable(configure_streaming):
            configure_streaming(
                chunk_ms=int(self._stage_param("chunk_ms", 1000)),
                enable_sliding_window=True,
                slide_trigger_seconds=30.0,
                slide_stride_seconds=10.0,
            )
        return self._maybe_enable_incremental_fbank(processor)

    def _maybe_enable_incremental_fbank(self, processor: Any) -> Any:  # Any: remote-code processor
        """Select an enabled streaming mel optimization for this session."""
        mel_processor = getattr(processor, "_streaming_mel_processor", None)
        if getattr(self, "_incremental_fbank", False) and mel_processor is not None:
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import enable_incremental_fbank

            if not enable_incremental_fbank(mel_processor):
                logger.warning_once(
                    "MiniCPM-o duplex_incremental_fbank: %s is not supported; the streaming fbank recomputes in full",
                    type(mel_processor).__name__,
                )
        elif mel_processor is not None and getattr(self, "_colocated_npu_duplex", False):
            from .duplex_zero_fbank import enable_zero_fbank

            if not enable_zero_fbank(mel_processor):
                logger.warning_once("MiniCPM-o exact all-zero fbank guard selected the original processor")
        return processor

    @staticmethod
    def _sync_session_runtime_config(
        state: _MiniCPMO45Stage0SessionState,
        runtime_config: dict[str, object],
    ) -> None:
        if "duplex_max_speak_tokens_per_chunk" in runtime_config:
            speak_cap = optional_int(runtime_config.get("duplex_max_speak_tokens_per_chunk"))
            state.max_speak_tokens_per_chunk = speak_cap if speak_cap is not None and speak_cap > 0 else None
        if "duplex_max_delegate_query_tokens" in runtime_config:
            delegate_cap = optional_int(runtime_config.get("duplex_max_delegate_query_tokens"))
            state.max_delegate_query_tokens = delegate_cap if delegate_cap is not None and delegate_cap > 0 else None

    def _prepare_session_context(
        self,
        state: _MiniCPMO45Stage0SessionState,
        session_config: dict[str, object],
        *,
        runtime_config: dict[str, object] | None = None,
    ) -> None:
        rt = runtime_config or {}
        window_config = rt.get("duplex_window_config")
        state.window_enabled = bool(rt.get("duplex_boundary_token_ids")) or (
            isinstance(window_config, dict) and window_config.get("sliding_window_mode") in {"basic", "context"}
        )
        state.wrap_unit_audio_markers = bool(rt.get("duplex_wrap_unit_audio_markers", False))
        state.token_log = TokenLogConfig.from_runtime(rt.get(TOKEN_LOG_RUNTIME_KEY))
        state.allow_speech_interruption = bool(rt.get("duplex_allow_speech_interruption", False))
        state.keep_listen_on_speech = bool(rt.get("duplex_keep_listen_on_speech", False))
        self._sync_session_runtime_config(state, rt)
        if not self._stage_runtime_ready():
            return
        self._require_special_token_ids()
        ref_audio = self._decode_ref_audio_from_session_config(runtime_config or {})
        # Matches MiniCPMODuplex.prepare() in the released checkpoint's
        # modeling_minicpmo.py: the <|audio_start|>/<|audio_end|> markers are
        # only present when reference audio is embedded between them. The
        # template is shared with the serving adapter so the first-append
        # scheduler reserve can count these tokens exactly.
        initial_user_text = (runtime_config or {}).get("initial_user_text")
        effective_instructions = (runtime_config or {}).get("instructions")
        if not (isinstance(effective_instructions, str) and effective_instructions):
            effective_instructions = session_config.get("instructions")
        enable_context_caching = bool((runtime_config or {}).get("duplex_context_caching", False))
        cache_key = None
        cached = None
        if enable_context_caching:
            ref_hash = None
            if ref_audio is not None:
                data = ref_audio.tobytes() if hasattr(ref_audio, "tobytes") else str(ref_audio).encode("utf-8")
                ref_hash = hashlib.sha256(data).hexdigest()
            cache_key = (effective_instructions, ref_audio is not None, initial_user_text, ref_hash)
            if cache_key in self._shared_context_cache:
                self._shared_context_cache.move_to_end(cache_key)
                cached = self._shared_context_cache[cache_key]
        if cached is not None:
            c_embeds, c_tokens, p_embeds, p_tokens, s_embeds, s_tokens, is_streaming_path = cached
            # Only replay side effects if the streaming fallback path was used
            if ref_audio is not None and is_streaming_path:
                try:
                    self._stage_ref_audio_embeddings(ref_audio, state=state)
                except EncoderRequestError as exc:
                    state.encoder_error = str(exc)
                    return
            state.context_embeds.extend(c_embeds)
            state.context_token_ids.extend(c_tokens)
            state.context_prefix_embeds.extend(p_embeds)
            state.context_prefix_token_ids.extend(p_tokens)
            state.context_suffix_embeds.extend(s_embeds)
            state.context_suffix_token_ids.extend(s_tokens)
        else:
            c_embeds, c_tokens = [], []
            p_embeds, p_tokens = [], []
            s_embeds, s_tokens = [], []
            is_streaming_path = False
            prefix, suffix = MiniCPMO45DuplexPolicy.session_context_texts(
                effective_instructions,
                ref_audio is not None,
                initial_user_text,
            )
            for token_id in self._encode_text(prefix):
                embed = self._embed_token(token_id)
                c_embeds.append(embed)
                c_tokens.append(token_id)
                p_embeds.append(embed)
                p_tokens.append(token_id)
            if ref_audio is not None:
                self._last_ref_audio_used_streaming = False
                try:
                    ref_audio_embeds = self._stage_ref_audio_embeddings(ref_audio, state=state)
                except EncoderRequestError as exc:
                    state.encoder_error = str(exc)
                    return
                is_streaming_path = bool(getattr(self, "_last_ref_audio_used_streaming", False))
                if ref_audio_embeds is not None:
                    ref_audio_embeds = self._as_2d_tensor(ref_audio_embeds)
                    placeholder_ids = [self.unit_token_id] * int(ref_audio_embeds.shape[0])
                    c_embeds.append(ref_audio_embeds)
                    c_tokens.extend(placeholder_ids)
                    p_embeds.append(ref_audio_embeds)
                    p_tokens.extend(placeholder_ids)
            for token_id in self._encode_text(suffix):
                embed = self._embed_token(token_id)
                c_embeds.append(embed)
                c_tokens.append(token_id)
                s_embeds.append(embed)
                s_tokens.append(token_id)
            if enable_context_caching and cache_key is not None:
                if len(self._shared_context_cache) >= _MINICPMO45_SHARED_CONTEXT_CACHE_MAX_SIZE:
                    self._shared_context_cache.popitem(last=False)
                self._shared_context_cache[cache_key] = (
                    c_embeds,
                    c_tokens,
                    p_embeds,
                    p_tokens,
                    s_embeds,
                    s_tokens,
                    is_streaming_path,
                )
            state.context_embeds.extend(c_embeds)
            state.context_token_ids.extend(c_tokens)
            state.context_prefix_embeds.extend(p_embeds)
            state.context_prefix_token_ids.extend(p_tokens)
            state.context_suffix_embeds.extend(s_embeds)
            state.context_suffix_token_ids.extend(s_tokens)
        if isinstance(initial_user_text, str) and initial_user_text:
            # Seeded text is pending user content just like a speech append.
            # Otherwise the turn-ended latch forces its silent input clock to
            # listen before the model can answer. Generated content clears it.
            state.pending_speech_context = True
            # The seeded template already opens the assistant turn. Match
            # that prefix in the native listen/speak state machine so silence
            # advances this response until the model emits turn_eos.
            state.current_turn_ended = False
            state.pending_speech_response_open = True

    def _stage_prefill_embeddings_only(self, state, audio_waveform, **kwargs: Any) -> dict[str, object]:
        """Run :meth:`_stage_prefill_steps` for one append, encoding its units one at a time."""
        steps = [self._stage_prefill_steps(state, audio_waveform, **kwargs)]
        graphs = getattr(getattr(self, "thinker", None), "_duplex_audio_cuda_graph_encoder", None)
        if (
            getattr(graphs, "isolated_pool", False) is True
            and (kwargs.get("video_frames") or kwargs.get("prepared_frames"))
            and kwargs.get("encoded_frames") is None
            and audio_waveform is not None
            and len(audio_waveform)
        ):
            import torch

            stream = getattr(self, "_audio_side_stream", None)
            if stream is None:
                self._audio_side_stream = stream = torch.Stream(device=graphs.device)
            # At this point no camera work for this append has been launched.
            # Prior audio caches or weights used by the singleton can come from the main stream.
            owner = torch.accelerator.current_stream(graphs.device)
            stream.wait_stream(owner)
            return self._run_prefill_steps(steps, streams=(stream, owner))[0]
        return self._run_prefill_steps(steps)[0]

    @staticmethod
    def take_staged_prefill(
        state: _MiniCPMO45Stage0SessionState, epoch: int | None, seq: int | None
    ) -> dict[str, object] | None:
        """Pop the append :meth:`stage_prefill_batch` built for ``(epoch, seq)`` this step, if any."""
        staged = state.staged_prefill
        if staged is None:
            return None
        state.staged_prefill = None
        if seq is None or staged[0] != (epoch, seq):
            return None
        return staged[1]

    def batches_audio_encoder(self) -> bool:
        """Whether the thinker can encode several sessions' audio units in one call."""
        return self._batched_audio_encoder() is not None

    def needs_prefill(self, state: _MiniCPMO45Stage0SessionState | None, epoch: int | None, seq: int | None) -> bool:
        """Whether an append has not been built (or attempted) for this session yet."""
        if seq is None or state is None:
            return seq is not None
        built = state.prepared_append_identity == (epoch, seq) and state.prepared_inputs_embeds is not None
        return not built and state.attempted_append_identity != (epoch, seq)

    def stage_prefill_batch(
        self,
        appends: list[tuple[_MiniCPMO45Stage0SessionState, NDArray[np.float32] | None, dict[str, Any]]],
    ) -> None:
        """Build distinct sessions' appends (each with a ``seq``), batching their ``k``-th unit encodes.

        Results are staged on the session for the append's own ``preprocess`` this step.
        """
        if len({id(state) for state, _, _ in appends}) != len(appends):
            raise ValueError("stage_prefill_batch needs one append per session")
        steps = [self._stage_prefill_steps(state, audio, **kwargs) for state, audio, kwargs in appends]
        for (state, _, kwargs), result in zip(appends, self._run_prefill_steps(steps), strict=True):
            state.staged_prefill = ((kwargs.get("epoch"), kwargs["seq"]), result)

    def _run_prefill_steps(
        self, steps: list[_PrefillSteps], *, streams: tuple[torch.Stream, torch.Stream] | None = None
    ) -> list[dict[str, object]]:
        """Drive prefills to completion, encoding each round's pending units together."""
        results: list[dict[str, object] | None] = [None] * len(steps)
        pending: list[tuple[int, _MiniCPMO45AudioEncodeRequest]] = []

        def advance(index: int, value: torch.Tensor | None, *, first: bool = False) -> None:
            try:
                request = next(steps[index]) if first else steps[index].send(value)
            except StopIteration as stop:
                results[index] = stop.value
                return
            pending.append((index, request))

        for index in range(len(steps)):
            advance(index, None, first=True)
        while pending:
            round_, pending = pending, []
            requests = [request for _, request in round_]
            try:
                embeds = self._stage_audio_embeddings_batch(requests, streams=streams)
            except EncoderRequestError as exc:
                for request in requests:
                    assert request.state is not None
                    request.state.encoder_error = str(exc)
                embeds = [None] * len(requests)
            # Only the first unit in an append carries the camera frames.
            streams = None
            for (index, _), embed in zip(round_, embeds, strict=True):
                advance(index, embed)
        return cast("list[dict[str, object]]", results)

    def _stage_prefill_steps(
        self,
        state: _MiniCPMO45Stage0SessionState,
        audio_waveform: NDArray[np.float32] | None,
        *,
        video_frames: list[Image.Image] | None = None,
        encoded_frames: list[list[torch.Tensor]] | None = None,
        prepared_frames: list[Any] | None = None,
        pending_frames: tuple[int, Future[list[Any] | None]] | None = None,
        first_audio: tuple[int, torch.Tensor] | None = None,
        input_text_token_ids: list[int] | None = None,
        text_before_unit: bool = False,
        epoch: int | None = None,
        seq: int | None = None,
        is_speech: bool = False,
        force_listen: bool = False,
        interruption: bool = False,
        interruption_turn_closed: bool = False,
        track_playback_history: bool = False,
        stage0_window: dict[str, object] | None = None,
        text_token_ids: list[int] | None = None,
        tool_frame_lengths: tuple[int, ...] = (),
        prepend_text_token_ids: list[int] | None = None,
    ) -> _PrefillSteps:
        """Build scheduler-owned Stage0 input embeddings for one input unit.

        Unlike the legacy worker-control path, this method never calls an eager
        model forward. The normal vLLM runner consumes the returned embeddings
        and owns attention metadata, block tables, KV cache, and sampling.
        Yields each unit's encoder request; the caller sends back its embeddings.
        """
        import torch

        start_time = time.time()

        def encoder_failure() -> dict[str, object]:
            result = self._stage_prefill_result(False, start_time, state.encoder_error or "")
            result.update(request_error=state.encoder_error, is_buffering=False)
            return result

        if state.encoder_error:
            return encoder_failure()
        processor = self._configure_streaming_processor(state)
        append_identity = (epoch, seq) if seq is not None else None
        if (
            append_identity is not None
            and state.prepared_append_identity == append_identity
            and state.prepared_inputs_embeds is not None
        ):
            result = dict(state.prepared_result)
            result["inputs_embeds"] = state.prepared_inputs_embeds
            result["input_token_ids"] = list(state.prepared_input_token_ids)
            return result
        state.attempted_append_identity = append_identity
        self._require_special_token_ids()
        if isinstance(stage0_window, dict):
            completed_ids = stage0_window.get("completed_token_ids")
            if isinstance(completed_ids, list):
                state.pending_window_generated_tokens = [int(token_id) for token_id in completed_ids]
                prior = state.prepared_append_identity
                if prior is not None and prior[1] in state.replay_samples:
                    accepted = list(completed_ids)
                    if isinstance(stop := stage0_window.get("completed_terminator_token_id"), int):
                        accepted.append(stop)
                    if (history := state.accepted_sampling_history(prior[1], accepted)) is not None:
                        state.generated_tokens = history
            completed_terminator = stage0_window.get("completed_terminator_token_id")
            if isinstance(completed_terminator, int):
                # Async sampling can overwrite the worker's pending token
                # after the scheduler accepted a segment stop. Rebuild from
                # the scheduler's canonical boundary, just like its content.
                state.pending_terminator_token = completed_terminator
            tail_rb = stage0_window.get("tail_rollback")
            if interruption and isinstance(tail_rb, dict):
                try:
                    return self._build_tail_rollback_prefill(
                        state,
                        tail_rb,
                        seq=seq,
                        append_identity=append_identity,
                        start_time=start_time,
                    )
                except _UnrecoverableWindowError as exc:
                    result = self._stage_prefill_result(False, start_time, str(exc))
                    result["request_error"] = str(exc)
                    return result
        num_frames = (
            pending_frames[0]
            if pending_frames is not None
            else len(encoded_frames if encoded_frames is not None else (prepared_frames or video_frames or ()))
        )
        # Client TEXT units are separate from server-owned result tokens
        # appended after the unit's media embeddings below.
        if interruption:
            input_text_token_ids = [self.turn_eos_token_id]
        has_text = bool(input_text_token_ids)
        if text_before_unit and input_text_token_ids:
            # The explicit user turn precedes its assistant unit. Embed the unit
            # opener with the text so it occupies exactly one scheduler row.
            input_text_token_ids = [*input_text_token_ids, self.unit_token_id]
        vision_only = audio_waveform is None or len(audio_waveform) == 0
        if vision_only and not num_frames and not has_text:
            return self._stage_prefill_result(False, start_time, "empty audio")
        if not vision_only:
            state.audio_buffer = np.concatenate([state.audio_buffer, np.asarray(audio_waveform, dtype=np.float32)])
        chunk_size = first_audio[0] if first_audio is not None else self._streaming_chunk_size(processor)
        if not vision_only:
            self._pad_first_audio_chunk_if_needed(state, processor)
        if not vision_only and len(state.audio_buffer) < chunk_size:
            if num_frames:
                # Frames belong to the unit this append closes, and the
                # scheduler already reserved their vision tokens against this
                # append. A frame arriving before its unit can close has
                # nowhere to go, so report it instead of dropping it under a
                # generic buffering result.
                return self._stage_prefill_result(
                    False,
                    start_time,
                    f"{num_frames} video frame(s) on an append that closes no model unit "
                    f"(need {chunk_size} samples, only {len(state.audio_buffer)}); "
                    "send frames on unit boundaries",
                )
            return self._stage_prefill_result(
                False,
                start_time,
                f"audio not enough: need {chunk_size} samples, only {len(state.audio_buffer)}",
            )
        # Omni duplex: encode this append's camera frames so the first unit can
        # carry them, mirroring official streaming_prefill (feed <unit>, then
        # every frame_list entry as its own <image> block, then the audio).
        frame_blocks: list[list[torch.Tensor]] = []
        if num_frames:
            self._require_vision_token_ids()
            if pending_frames is not None:
                if not vision_only and first_audio is None and not pending_frames[1].done():
                    features = self._streaming_audio_feature(
                        state.audio_buffer[:chunk_size], state.audio_encoder_chunk_idx, processor
                    )
                    encoded_audio = yield _MiniCPMO45AudioEncodeRequest(features, state)
                    if state.encoder_error or encoded_audio is None:
                        state.encoder_error = state.encoder_error or "streaming audio embedding failed"
                        return encoder_failure()
                    first_audio = (chunk_size, encoded_audio)
                prepared_frames = pending_frames[1].result()
                if not prepared_frames or len(prepared_frames) != num_frames:
                    state.encoder_error = "invalid omni duplex video frame payload"
                    return encoder_failure()
            if encoded_frames is None:
                try:
                    encoded_frames = (
                        self._encode_processed_vision_batch(prepared_frames)
                        if prepared_frames is not None
                        else self._stage_vision_embeddings(video_frames or [])
                    )
                except EncoderRequestError as exc:
                    state.encoder_error = str(exc)
                    return encoder_failure()
            if (
                encoded_frames is None
                or len(encoded_frames) != num_frames
                or any(not slices for slices in encoded_frames)
            ):
                reason = "streaming vision embedding failed"
                if first_audio is not None:
                    # The streaming processor and encoder have already advanced.
                    # Buffering this PCM would encode the same chunk twice.
                    state.encoder_error = reason
                    return encoder_failure()
                return self._stage_prefill_result(False, start_time, reason)
            frame_blocks = encoded_frames

        embed_parts: list[torch.Tensor] = []
        token_ids: list[int] = []
        if state.audio_chunk_idx == 0 and state.context_embeds:
            embed_parts.extend(state.context_embeds)
            token_ids.extend(state.context_token_ids)

        # Consume every complete processor chunk in the buffer so the appended
        # span and the scheduler's slot reservation agree exactly. The serving
        # PCM buffer pads a final real residual before it reaches Stage0. Do not
        # pad again here: the first processor chunk is hop-aligned below 1035ms
        # and intentionally leaves a small carry that is not another model unit.
        units_built = 0
        carried_terminator: int | None = None
        close_interrupted_unit = interruption and state.audio_chunk_idx > 0
        while True:
            if vision_only and units_built:
                break
            audio_embeds = None
            consumed_samples = 0
            if not vision_only:
                if len(state.audio_buffer) < chunk_size:
                    break
                audio_chunk = state.audio_buffer[:chunk_size]
                encoder_chunk_idx = state.audio_encoder_chunk_idx
                if first_audio is not None and units_built == 0:
                    audio_embeds = first_audio[1]
                else:
                    spec = (
                        self._ingress.take(state, append_identity, processor, audio_chunk, encoder_chunk_idx)
                        if getattr(self, "_ingress", None) and not units_built
                        else None
                    )
                    if spec is None:
                        batch_feature = self._streaming_audio_feature(audio_chunk, encoder_chunk_idx, processor)
                    else:
                        processor, batch_feature = spec
                        state.streaming_processor = processor
                        self._set_audio_chunk_metadata(batch_feature, encoder_chunk_idx)
                    audio_embeds = yield _MiniCPMO45AudioEncodeRequest(batch_feature, state)
                if state.encoder_error:
                    return encoder_failure()
                if audio_embeds is None:
                    if units_built == 0:
                        return self._stage_prefill_result(False, start_time, "streaming audio embedding returned empty")
                    break
                consumed_samples = self._consumed_audio_samples(
                    encoder_chunk_idx,
                    chunk_size,
                    processor=processor,
                )
                state.audio_encoder_chunk_idx += 1
            if state.audio_chunk_idx > 0:
                # Official duplex closes every unit (finalize_unit feeds the
                # sampled terminator + </unit>) before the next <unit> opens.
                # The scheduler session update discards the previous segment's
                # sampled terminator token, so it is re-injected here ahead of
                # the closure; the model's listen/speak policy depends on
                # seeing its own past decisions in context.
                pending_terminator = state.pending_terminator_token
                closure_token_ids: list[int] = []
                if close_interrupted_unit and units_built == 0:
                    # End the speech inside the unit that produced it, before
                    # </unit>, matching the official forced-listen tail:
                    # turn_eos + listen + </unit>. Its deferred speech
                    # terminator has not reached KV and must yield to LISTEN.
                    # EOS in the next unit leaves old speech as a continuation.
                    if not interruption_turn_closed:
                        embed_parts.append(self._embed_token(self.turn_eos_token_id))
                        token_ids.append(self.turn_eos_token_id)
                        closure_token_ids.append(self.turn_eos_token_id)
                    pending_terminator = self.listen_token_id
                if pending_terminator is not None and units_built == 0:
                    state.pending_terminator_token = None
                    if not close_interrupted_unit:
                        carried_terminator = int(pending_terminator)
                    embed_parts.append(self._embed_token(pending_terminator))
                    token_ids.append(int(pending_terminator))
                    closure_token_ids.append(int(pending_terminator))
                embed_parts.append(self._embed_token(self.unit_end_token_id))
                token_ids.append(self.unit_end_token_id)
                closure_token_ids.append(self.unit_end_token_id)
                if units_built == 0:
                    self._finalize_window_unit(state, closure_token_ids)
                elif state.pending_window_unit is not None:
                    # Internal processor chunks belong to this same append.
                    state.pending_window_unit.embeds.extend(
                        self._embed_token(token_id) for token_id in closure_token_ids
                    )
                    state.pending_window_unit.token_ids.extend(closure_token_ids)
            unit_embed_start = len(embed_parts)
            unit_token_start = len(token_ids)
            if units_built == 0 and prepend_text_token_ids:
                for prepend_token_id in prepend_text_token_ids:
                    embed_parts.append(self._embed_token(prepend_token_id))
                    token_ids.append(int(prepend_token_id))
            if not text_before_unit:
                embed_parts.append(self._embed_token(self.unit_token_id))
                token_ids.append(self.unit_token_id)
            if frame_blocks:
                # Official order inside a unit: every frame_list entry as
                # <image> + 64 embeds + </image>, then any HD patches as
                # <slice> + 64 embeds + </slice>, all ahead of this unit's
                # *one* second of audio. stack_frames never stacks audio.
                vision_placeholder = self._vision_embedding_placeholder_token_id()
                for frame_slices in frame_blocks:
                    for slice_index, frame_block in enumerate(frame_slices):
                        vision_block = self._as_2d_tensor(frame_block)
                        start_id, end_id = self._vision_slice_token_ids(is_source=slice_index == 0)
                        embed_parts.append(self._embed_token(start_id))
                        token_ids.append(int(start_id))
                        embed_parts.append(vision_block)
                        token_ids.extend([vision_placeholder] * int(vision_block.shape[0]))
                        embed_parts.append(self._embed_token(end_id))
                        token_ids.append(int(end_id))
                frame_blocks = []
            if audio_embeds is not None:
                if state.wrap_unit_audio_markers:
                    audio_start_id = self._required_optional_token_id("audio_start_token_id")
                    audio_end_id = self._required_optional_token_id("audio_end_token_id")
                    embed_parts.append(self._embed_token(audio_start_id))
                    token_ids.append(int(audio_start_id))
                    embed_parts.append(audio_embeds)
                    token_ids.extend(
                        [self._audio_embedding_placeholder_token_id()] * int(self._as_2d_tensor(audio_embeds).shape[0])
                    )
                    embed_parts.append(self._embed_token(audio_end_id))
                    token_ids.append(int(audio_end_id))
                else:
                    embed_parts.append(audio_embeds)
                    token_ids.extend(
                        [self._audio_embedding_placeholder_token_id()] * int(self._as_2d_tensor(audio_embeds).shape[0])
                    )
            if input_text_token_ids and units_built == 0 and not close_interrupted_unit:
                # Ordinary text appends follow the unit's media in native streaming_prefill order.
                text_ids = torch.tensor(input_text_token_ids, dtype=torch.long, device=self._model_device())
                embed_parts.append(self._token_embedder()(text_ids))
                token_ids.extend(input_text_token_ids)
            state.audio_buffer = state.audio_buffer[consumed_samples:]
            state.audio_chunk_idx += 1
            units_built += 1
            if state.window_enabled:
                if state.pending_window_unit is None:
                    state.pending_window_unit = _MiniCPMO45WindowUnit(seq=seq)
                elif state.pending_window_unit.seq is None:
                    state.pending_window_unit.seq = seq
                if track_playback_history and state.pending_window_unit.history_before is None:
                    state.pending_window_unit.history_before = list(state.generated_tokens)
                state.pending_window_unit.embeds.extend(embed_parts[unit_embed_start:])
                state.pending_window_unit.token_ids.extend(token_ids[unit_token_start:])
            chunk_size = self._streaming_chunk_size(processor)
        if text_token_ids and units_built:
            # Official mixed-mode prefill puts <backend> text after the media
            # and samples from its final token, in the same resident KV.
            import torch

            ids = torch.tensor(text_token_ids, dtype=torch.long, device=self._model_device())
            text_embeds = self._as_2d_tensor(self._token_embedder()(ids))
            embed_parts.append(text_embeds)
            token_ids.extend(text_token_ids)
            if state.pending_window_unit is not None:
                state.pending_window_unit.embeds.append(text_embeds)
                state.pending_window_unit.token_ids.extend(text_token_ids)
                from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import accepted_tool_spans

                size = len(text_token_ids)
                spans = accepted_tool_spans(size, tool_frame_lengths or (size,), 0, size)
                state.pending_window_unit.tool_frames.extend(text_token_ids[a:z] for a, z in spans)
        # Match official streaming_prefill: a unit carries media and optional text.
        # The assistant turn opens once at session init; re-emitting its prefix per chunk
        # re-opened the turn each chunk -> degenerate repetition. tts_bos/listen/turn_eos are
        # model-generated and tracked via current_turn_ended (mirrors streaming_generate).
        prompt_suffix_len = 0

        try:
            window_result = self._window_replacement_parts(state, stage0_window)
        except _UnrecoverableWindowError as exc:
            result = self._stage_prefill_result(False, start_time, str(exc))
            result["request_error"] = str(exc)
            return result
        if window_result is not None:
            embed_parts, token_ids = window_result
        inputs_embeds = torch.cat([self._as_2d_tensor(embed) for embed in embed_parts], dim=0)
        result = self._stage_prefill_result(True, start_time)
        result.update(
            {
                "inputs_embeds": inputs_embeds,
                "input_token_ids": token_ids,
                "special_token_ids": self._special_token_ids(),
                "num_input_tokens": int(inputs_embeds.shape[0]),
                "prompt_suffix_len": prompt_suffix_len,
                "uses_model_runner_scheduler": True,
                "runner_kv_backed": True,
                "runtime_impl": "scheduler_data_plane",
                "stage0_window_replaced": window_result is not None,
                "text_input": has_text and not force_listen,
                INTERRUPTION_KEY: interruption,
            }
        )
        if state.token_log is not None:
            # Which ids were re-fed from the previous unit's output, not generated for this one.
            result["carried_terminator_token_id"] = carried_terminator
            result["units_built"] = units_built
        # Standalone VISION input can open a response without speech. Camera
        # frames accompanying silent audio must retain the OMNI speech gate:
        # otherwise every frame can re-open a completed conversation turn.
        if append_identity is None or state.pending_speech_append_identity != append_identity:
            if has_text or (text_token_ids and self._backend_text_opens_turn):
                # Restore the previous window first, then apply this unit's text once.
                state.observe_text_prefill(force_listen=force_listen, backend_result=bool(text_token_ids))
                state.pending_speech_append_identity = append_identity
            elif is_speech or (vision_only and num_frames) or prepend_text_token_ids or text_token_ids:
                state.pending_speech_context = True
                state.pending_speech_append_identity = append_identity
        if interruption:
            state.interrupt()
        if is_speech:
            # The audio front end bounds its streaming history at 30 seconds.
            # Allow one reply at the end of the first voiced turn after that gap.
            state.speech_after_idle |= state.quiet_audio_units >= 30 and state.current_turn_ended
            state.quiet_audio_units = 0
            state.idle_reply_due = False
        elif not (num_frames or has_text or text_token_ids):
            state.quiet_audio_units += units_built
            state.idle_reply_due |= state.speech_after_idle
            state.speech_after_idle = False
        else:
            state.quiet_audio_units = 0
        if append_identity is not None:
            state.prepared_append_identity = append_identity
            state.prepared_inputs_embeds = inputs_embeds
            state.prepared_input_token_ids = list(token_ids)
            if getattr(self, "_ingress", None):
                self._ingress.publish(self, state, append_identity)
            state.prepared_result = {k: v for k, v in result.items() if k not in {"inputs_embeds", "input_token_ids"}}
        return result

    def _finalize_window_unit(
        self,
        state: _MiniCPMO45Stage0SessionState,
        closure_token_ids: list[int],
    ) -> None:
        pending = state.pending_window_unit
        if not state.window_enabled or pending is None:
            state.pending_window_unit = None
            state.pending_window_generated_tokens.clear()
            return
        input_len = len(pending.token_ids)
        generated = list(state.pending_window_generated_tokens)
        token_ids = [*pending.token_ids, *generated, *closure_token_ids]
        embeds = list(pending.embeds)
        embeds.extend(self._embed_token(token_id) for token_id in generated)
        embeds.extend(self._embed_token(token_id) for token_id in closure_token_ids)
        state.window_units.append(
            _MiniCPMO45WindowUnit(
                embeds=embeds,
                token_ids=token_ids,
                tool_frames=pending.tool_frames,
                seq=pending.seq,
                input_len=input_len,
                history_before=pending.history_before,
            )
        )
        state.pending_window_unit = None
        state.pending_window_generated_tokens.clear()

    def _build_tail_rollback_prefill(
        self,
        state: _MiniCPMO45Stage0SessionState,
        tail_rb: Mapping[str, object],
        *,
        seq: int | None,
        append_identity: tuple[int | None, int] | None,
        start_time: float,
    ) -> dict[str, object]:
        import torch

        raw_kept = tail_rb.get("kept_unit_count", 0)
        kept_count = max(0, int(raw_kept)) if isinstance(raw_kept, int) else 0
        reclose_last_kept = bool(tail_rb.get("reclose_last_kept", False))
        raw_drop_units = tail_rb.get("drop_units", 0)
        drop_units = max(0, int(raw_drop_units)) if isinstance(raw_drop_units, int) else 0
        in_place = tail_rb.get("in_place") is True

        mode = tail_rb.get("mode")
        carried = list(state.carried_window_units) if mode in {None, "basic", "context"} else []
        lengths = tail_rb.get("carried_unit_lengths", [])
        if [len(unit.token_ids) for unit in carried] != lengths:
            raise _UnrecoverableWindowError("MiniCPM-o tail rollback has inconsistent carried units")
        if carried:
            carried[-1] = copy.copy(carried[-1])
            self._end_carried_speech_with_listen(carried[-1])
        closed_units = [*carried, *state.window_units]
        kept_units = closed_units[:kept_count]
        if len(kept_units) != kept_count:
            raise _UnrecoverableWindowError(
                f"MiniCPM-o tail rollback expected {kept_count} kept units, found {len(kept_units)}"
            )
        rolled_units = closed_units[kept_count:]
        if state.pending_window_unit is not None:
            rolled_units.append(state.pending_window_unit)
        planned = tail_rb.get("rolled_unit_inputs")
        if not isinstance(planned, (list, tuple)) or not rolled_units or len(planned) != len(rolled_units):
            raise _UnrecoverableWindowError("MiniCPM-o tail rollback is missing cached window units")
        restored_history = rolled_units[0].history_before
        history_seq = tail_rb.get("first_rolled_evicted_seq")
        if isinstance(history_seq, int):
            restored_history = state.evicted_sampling_history.get(history_seq)
        if restored_history is None:
            raise _UnrecoverableWindowError(
                f"MiniCPM-o tail rollback missing history before seq={history_seq or rolled_units[0].seq}"
            )

        reclose_ids = [self.turn_eos_token_id, self.listen_token_id, self.unit_end_token_id]
        reclose_embeds = []
        if reclose_last_kept:
            if not kept_units or len(kept_units[-1].token_ids) <= 2:
                raise _UnrecoverableWindowError("MiniCPM-o tail rollback cannot reclose missing kept unit")
            reclose_embeds = [self._embed_token(tid) for tid in reclose_ids]
            last_kept = kept_units[-1]
            base_len = len(last_kept.token_ids) - 2
            kept_units[-1] = _MiniCPMO45WindowUnit(
                embeds=[*self._slice_embed_list(last_kept.embeds, 0, base_len), *reclose_embeds],
                token_ids=[*last_kept.token_ids[:base_len], *reclose_ids],
                seq=last_kept.seq,
                input_len=last_kept.input_len,
                history_before=last_kept.history_before,
            )

        listen_close_ids = [self.listen_token_id, self.unit_end_token_id]
        listen_close_embeds = []
        replayed_units: list[_MiniCPMO45WindowUnit] = []
        for src, (planned_seq, input_len) in zip(rolled_units, planned, strict=True):
            if src.seq != planned_seq:
                raise _UnrecoverableWindowError(f"MiniCPM-o tail rollback expected seq={planned_seq}, found {src.seq}")
            if input_len is None:
                continue
            cached_input_len = len(src.token_ids) if src is state.pending_window_unit else src.input_len
            if cached_input_len != input_len or len(src.token_ids) < input_len:
                raise _UnrecoverableWindowError(f"MiniCPM-o tail rollback input length mismatch for seq={planned_seq}")
            if sum(self._tensor_rows(t) for t in src.embeds) != len(src.token_ids):
                raise _UnrecoverableWindowError(f"MiniCPM-o tail rollback is missing embeddings for seq={planned_seq}")
            if not listen_close_embeds:
                listen_close_embeds = [self._embed_token(tid) for tid in listen_close_ids]
            replayed_units.append(
                _MiniCPMO45WindowUnit(
                    embeds=[*self._slice_embed_list(src.embeds, 0, input_len), *listen_close_embeds],
                    token_ids=[*src.token_ids[:input_len], *listen_close_ids],
                    seq=planned_seq,
                    input_len=input_len,
                    history_before=list(restored_history),
                )
            )

        retained_units = [*kept_units, *replayed_units][drop_units:]
        ctrl_embed = self._embed_token(self.unit_token_id)
        ctrl_id = self.unit_token_id
        embed_parts: list[torch.Tensor] = []
        token_ids: list[int] = []
        previous_ids = marker_ids = None
        if in_place:
            if reclose_last_kept:
                embed_parts.extend(reclose_embeds)
                token_ids.extend(reclose_ids)
            prefill_units = replayed_units
        else:
            if tail_rb.get("mode") == "context":
                embed_parts.extend(state.context_prefix_embeds)
                token_ids.extend(state.context_prefix_token_ids)
                previous = tail_rb.get("previous_token_ids")
                marker = tail_rb.get("previous_marker_token_ids")
                previous_ids = [int(tid) for tid in previous] if isinstance(previous, list) else []
                marker_ids = [int(tid) for tid in marker] if isinstance(marker, list) else []
                if previous_ids:
                    embed_parts.extend(self._embed_token(tid) for tid in [*marker_ids, *previous_ids])
                    token_ids.extend(marker_ids)
                    token_ids.extend(previous_ids)
                embed_parts.extend(state.context_suffix_embeds)
                token_ids.extend(state.context_suffix_token_ids)
            else:
                embed_parts.extend(state.context_embeds)
                token_ids.extend(state.context_token_ids)
            prefill_units = retained_units
        for unit in prefill_units:
            embed_parts.extend(unit.embeds)
            token_ids.extend(unit.token_ids)
        embed_parts.append(ctrl_embed)
        token_ids.append(ctrl_id)
        expected = tail_rb.get("new_tail_len" if in_place else "replacement_prompt_len")
        inputs_embeds = torch.cat([self._as_2d_tensor(embed) for embed in embed_parts], dim=0)
        if expected != len(token_ids) or inputs_embeds.shape[0] != expected:
            raise _UnrecoverableWindowError(
                f"MiniCPM-o tail rollback length mismatch: ids={len(token_ids)}, "
                f"embeddings={inputs_embeds.shape[0]}, scheduler={expected}"
            )
        state.evicted_sampling_history.clear()
        state.generated_tokens = list(restored_history)
        state.window_units = retained_units
        state.carried_window_units.clear()
        if previous_ids is not None and marker_ids is not None:
            state.window_previous_ids = previous_ids
            state.window_previous_marker = marker_ids
        state.pending_window_unit = (
            _MiniCPMO45WindowUnit(
                embeds=[ctrl_embed],
                token_ids=[ctrl_id],
                seq=seq,
                history_before=list(restored_history),
            )
            if state.window_enabled
            else None
        )
        state.pending_window_generated_tokens.clear()
        state.pending_terminator_token = None
        if state.audio_chunk_idx <= 0:
            state.audio_chunk_idx = 1
        state.replay_inputs.clear()
        state.replay_samples.clear()

        result = self._stage_prefill_result(True, start_time)
        result.update(
            {
                "inputs_embeds": inputs_embeds,
                "input_token_ids": token_ids,
                "special_token_ids": self._special_token_ids(),
                "num_input_tokens": int(inputs_embeds.shape[0]),
                "prompt_suffix_len": 0,
                "uses_model_runner_scheduler": True,
                "runner_kv_backed": True,
                "runtime_impl": "scheduler_data_plane",
                "stage0_window_replaced": not in_place,
                "text_input": False,
                INTERRUPTION_KEY: True,
            }
        )
        state.pending_speech_append_identity = append_identity
        state.interrupt()
        if tail_rb.get("replayed_has_speech_context") is True:
            state.pending_speech_context = True
        state.quiet_audio_units = 0
        if append_identity is not None:
            state.prepared_append_identity = append_identity
            state.prepared_inputs_embeds = inputs_embeds
            state.prepared_input_token_ids = list(token_ids)
            state.prepared_result = {k: v for k, v in result.items() if k not in {"inputs_embeds", "input_token_ids"}}
        return result

    @staticmethod
    def _tensor_rows(t: Any) -> int:
        if hasattr(t, "shape"):
            if getattr(t, "ndim", len(t.shape)) == 1:
                return 1
            if getattr(t, "ndim", len(t.shape)) == 3 and t.shape[0] == 1:
                return int(t.shape[1])
            return int(t.shape[0])
        return 1

    @classmethod
    def _slice_single_tensor(cls, t: Any, start_row: int, end_row: int) -> Any:
        if hasattr(t, "ndim"):
            if t.ndim == 1:
                return t
            if t.ndim == 3 and t.shape[0] == 1:
                return t[:, start_row:end_row]
            return t[start_row:end_row]
        return t

    @classmethod
    def _slice_embed_list(cls, embeds: list[Any], start_token: int, end_token: int) -> list[Any]:
        if start_token >= end_token or not embeds:
            return []
        result: list[Any] = []
        curr_offset = 0
        for t in embeds:
            num_rows = cls._tensor_rows(t)
            t_start = curr_offset
            t_end = curr_offset + num_rows
            curr_offset = t_end

            overlap_start = max(t_start, start_token)
            overlap_end = min(t_end, end_token)
            if overlap_start < overlap_end:
                local_start = overlap_start - t_start
                local_end = overlap_end - t_start
                if local_start == 0 and local_end == num_rows:
                    result.append(t)
                else:
                    result.append(cls._slice_single_tensor(t, local_start, local_end))
        return result

    def _evict_window_units_for_reanchor(
        self,
        state: _MiniCPMO45Stage0SessionState,
        stage0_reanchor: dict[str, Any],
    ) -> None:
        """Evict completed window units that were dropped by zero-copy KV re-anchor.

        Ensures worker history (state.window_units) stays bounded over long streaming sessions
        when zero-copy Re-RoPE KV reuse is active and prompt rebuild is bypassed.
        """
        reanchor_id = stage0_reanchor.get("reanchor_id")
        if reanchor_id:
            applied = getattr(state, "_applied_reanchor_ids", None)
            if applied is None:
                applied = state._applied_reanchor_ids = set()
            if reanchor_id in applied:
                return
            applied.add(reanchor_id)

        delta = int(stage0_reanchor.get("delta", 0) or 0)
        if delta <= 0 or not state.window_units:
            return

        moved_from = stage0_reanchor.get("moved_from")
        sink_end = stage0_reanchor.get("sink_end")
        if sink_end is None and moved_from is not None:
            sink_end = int(moved_from) - delta
        if sink_end is None:
            sink_blocks = int(stage0_reanchor.get("sink_blocks", 0) or 0)
            block_size = int(stage0_reanchor.get("block_size", 16) or 16)
            sink_end = sink_blocks * block_size

        prefix_tokens = int(stage0_reanchor.get("prefix_tokens", 0) or len(state.context_token_ids))
        if gaps := stage0_reanchor.get("span_gaps"):
            from .dual_span import partition_units

            units = state.window_units
            state.window_units, dropped = partition_units(units, [len(u.token_ids) for u in units], prefix_tokens, gaps)
            self._retain_evicted_history(state, dropped, stage0_reanchor)
            return
        drop_start = max(0, int(sink_end) - prefix_tokens)
        drop_end = drop_start + delta

        new_units: list[_MiniCPMO45WindowUnit] = []
        evicted_units: list[_MiniCPMO45WindowUnit] = []
        curr_offset = 0
        for unit in state.window_units:
            u_len = len(unit.token_ids)
            u_start = curr_offset
            u_end = curr_offset + u_len
            curr_offset = u_end

            local_drop_start = max(0, drop_start - u_start)
            local_drop_end = min(u_len, drop_end - u_start)

            if local_drop_start >= local_drop_end:
                new_units.append(unit)
            elif local_drop_start == 0 and local_drop_end == u_len:
                evicted_units.append(unit)
            else:
                kept_tokens = unit.token_ids[:local_drop_start] + unit.token_ids[local_drop_end:]
                kept_embeds = self._slice_embed_list(unit.embeds, 0, local_drop_start) + self._slice_embed_list(
                    unit.embeds, local_drop_end, u_len
                )
                unit.token_ids = kept_tokens
                unit.embeds = kept_embeds
                new_units.append(unit)

        self._retain_evicted_history(state, evicted_units, stage0_reanchor)
        state.window_units = new_units

    @staticmethod
    def _retain_evicted_history(
        state: _MiniCPMO45Stage0SessionState, evicted: list[_MiniCPMO45WindowUnit], plan: dict[str, Any]
    ) -> None:
        floor = plan.get("playback_rollback_floor_seq")
        if not isinstance(floor, int):
            return
        history = state.evicted_sampling_history
        history.prune(floor, plan.get("playback_rollback_idle_ranges", []))
        for unit in evicted:
            if unit.seq is not None:
                history.record(unit.seq, unit.history_before, floor)

    def _filler_units(self, lengths: list[Any], count: int) -> list[_MiniCPMO45WindowUnit]:
        """``count`` units of <|listen|> with the planned lengths, for carried units this side lacks."""
        sizes = [max(1, int(n)) for n in lengths][:count]
        sizes += [1] * (count - len(sizes))
        token = self.listen_token_id if self.listen_token_id >= 0 else 0
        if not sizes:
            return []
        embed = self._embed_token(token)
        return [_MiniCPMO45WindowUnit(embeds=[embed] * n, token_ids=[token] * n) for n in sizes]

    def _end_carried_speech_with_listen(self, unit: _MiniCPMO45WindowUnit) -> None:
        """Close the last unit before a cut as one where the model stopped speaking.

        A speech unit ends in <|chunk_eos|> or <|chunk_tts_eos|>, which tells the
        model it is still mid-turn. After a barge-in or cancel the next units are
        the user's, so the unit is closed with <|listen|> instead, as when the
        model yields on its own. The length is unchanged.
        """
        ids = unit.token_ids
        speech_terminators = {self.chunk_eos_token_id, self.chunk_tts_eos_token_id} - {-1}
        if len(ids) < 2 or len(unit.embeds) < 2 or ids[-1] != self.unit_end_token_id:
            return
        if ids[-2] not in speech_terminators or self.listen_token_id < 0:
            return
        if self.turn_eos_token_id >= 0 and len(ids) >= 3 and ids[-3] == self.turn_eos_token_id:
            # Only the final generated token decides whether the turn stayed ended;
            # text after an earlier turn_eos reopens it.
            return
        unit.token_ids = [*ids[:-2], self.listen_token_id, ids[-1]]
        unit.embeds = [*unit.embeds[:-2], self._embed_token(self.listen_token_id), unit.embeds[-1]]

    def _window_replacement_parts(
        self,
        state: _MiniCPMO45Stage0SessionState,
        stage0_window: dict[str, Any] | None,
    ) -> tuple[list[Any], list[int]] | None:
        if not isinstance(stage0_window, dict):
            return None
        # The first window plan of a request is the only one that can place carried units.
        carried, state.carried_window_units = state.carried_window_units, []
        target = stage0_window.get("replay_cut")
        if isinstance(target, str):
            record = self._replay_windows.pop(target, None)
            if record is None:
                raise _UnrecoverableWindowError(f"Missing admitted MiniCPM-o replay for {target}")
            carried = record.unpack()
            if record.header is not None:
                prefix, suffix = record.header.unpack()
                state.context_prefix_embeds, state.context_prefix_token_ids = prefix.embeds, prefix.token_ids
                state.context_suffix_embeds, state.context_suffix_token_ids = suffix.embeds, suffix.token_ids
                state.context_embeds = [*prefix.embeds, *suffix.embeds]
                state.context_token_ids = [*prefix.token_ids, *suffix.token_ids]
            state.generated_tokens = list(record.sampling_history)
            state.archived_tools = list(record.archived_tools)
            if state.pending_window_unit is not None and state.pending_window_unit.history_before is not None:
                state.pending_window_unit.history_before = list(record.sampling_history)
            state.explicit_response_awaiting_content = False
            state.current_turn_ended = True
            state.pending_speech_context = False
            state.pending_speech_response_open = False
        if stage0_window.get("replace") is not True:
            self._retain_evicted_history(state, [], stage0_window)
            return None
        try:
            drop_units = max(0, int(stage0_window.get("drop_units", 0)))
            carried_units = max(0, int(stage0_window.get("carried_units", 0) or 0))
        except (TypeError, ValueError):
            return None
        # The scheduler places the newest units: an older one it dropped is never more recent than these.
        placed = carried[len(carried) - carried_units :] if carried_units else []
        lengths = stage0_window.get("carried_unit_lengths")
        if carried_units and (
            len(placed) != carried_units
            or (isinstance(lengths, list) and [len(unit.token_ids) for unit in placed] != [int(n) for n in lengths])
        ):
            # This side doesn't have the units the scheduler planned. Fill their positions with <|listen|> so
            # the prompt still has the planned length, rather than failing the step for every session.
            logger.error(
                "MiniCPM-o barge-in carry for session %s does not match the plan (kept %d units, planned %d); "
                "placing filler units",
                state.session_id,
                len(carried),
                carried_units,
            )
            if target:
                raise _UnrecoverableWindowError(f"Inconsistent admitted MiniCPM-o replay for {target}")
            placed = self._filler_units(lengths if isinstance(lengths, list) else [], carried_units)
        elif placed and stage0_window.get("close_before_text"):
            # The parked terminator and </unit> are pending replay. Close the
            # old turn before that pair so the new text remains the decode position.
            last = placed[-1]
            placed[-1] = _MiniCPMO45WindowUnit(
                [*last.embeds[:-2], self._embed_token(self.turn_eos_token_id), *last.embeds[-2:]],
                [*last.token_ids[:-2], self.turn_eos_token_id, *last.token_ids[-2:]],
                tool_frames=last.tool_frames,
            )
        elif placed and not stage0_window.get("replay_cut"):
            self._end_carried_speech_with_listen(placed[-1])
        state.window_units[:0] = placed
        if drop_units > len(state.window_units):
            raise RuntimeError(
                "MiniCPM-o Stage-0 window history is shorter than the scheduler drop plan: "
                f"drop={drop_units}, completed={len(state.window_units)}"
            )
        skipped = int(stage0_window.get("evicted_at_cut", 0))
        if skipped and skipped + carried_units != len(carried):
            raise _UnrecoverableWindowError("Inconsistent carried unit count at admission")
        for dropped in [*carried[:skipped], *state.window_units[:drop_units]]:
            if dropped.tool_frames:
                state.archived_tools.extend(dropped.tool_frames)
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import retained_tool_lengths

        lengths = retained_tool_lengths([len(frame) for frame in state.archived_tools])
        state.archived_tools = state.archived_tools[-len(lengths) :] if lengths else []
        self._retain_evicted_history(state, state.window_units[:drop_units], stage0_window)
        del state.window_units[:drop_units]

        mode = stage0_window.get("mode")
        embeds: list[Any] = []
        token_ids: list[int] = []
        previous_ids: list[int] = []
        if mode == "context":
            embeds.extend(state.context_prefix_embeds)
            token_ids.extend(state.context_prefix_token_ids)
            previous = stage0_window.get("previous_token_ids")
            previous_ids = [int(token_id) for token_id in previous] if isinstance(previous, list) else []
            state.window_previous_ids = previous_ids
            state.window_previous_marker = list(stage0_window.get("previous_marker_token_ids") or ())
            if previous_ids:
                # The plan carries the marker ids the scheduler sized the
                # `previous` region from. Re-tokenizing here would be a second
                # source of truth and could disagree with that length.
                marker = stage0_window.get("previous_marker_token_ids")
                marker_ids = [int(token_id) for token_id in marker] if isinstance(marker, list) else []
                embeds.extend(self._embed_token(token_id) for token_id in [*marker_ids, *previous_ids])
                token_ids.extend(marker_ids)
                token_ids.extend(previous_ids)
            embeds.extend(state.context_suffix_embeds)
            token_ids.extend(state.context_suffix_token_ids)
        else:
            embeds.extend(state.context_embeds)
            token_ids.extend(state.context_token_ids)
        if state.archived_tools:
            logger.info(
                "Duplex window replay session=%s dropped_units=%d tool_frames=%d tool_tokens=%d",
                state.session_id,
                drop_units + skipped,
                len(state.archived_tools),
                sum(lengths),
            )
        for result in state.archived_tools:
            token_ids.extend(result)
            embeds.extend(self._embed_token(token_id) for token_id in result)
        for unit in state.window_units:
            embeds.extend(unit.embeds)
            token_ids.extend(unit.token_ids)
        if state.pending_window_unit is not None:
            if target or stage0_window.get("recompute"):
                # The replacement's new audio may have a conservative slot
                # budget. Put surplus rows before that audio, after the exact
                # accepted prefix, so chunked prefill sees the same cut.
                expected = int(stage0_window["replacement_prompt_len"])
                data = state.pending_window_unit
                budget = expected - len(token_ids) - int(bool(stage0_window.get("close_on_next_input")))
                if budget < 0:
                    raise _UnrecoverableWindowError("Accepted window exceeds the admitted replacement")
                if len(data.token_ids) < budget:
                    pad = self.stage_padding_token_id()
                    surplus = budget - len(data.token_ids)
                    data.embeds.insert(0, self._embed_token(pad).expand(surplus, -1))
                    data.token_ids[:0] = [pad] * surplus
                elif len(data.token_ids) > budget:
                    raise _UnrecoverableWindowError(
                        f"New input needs {len(data.token_ids)} rows, only {budget} reserved"
                    )
            if stage0_window.get("close_on_next_input"):
                state.pending_window_unit.embeds.append(self._embed_token(self.turn_eos_token_id))
                state.pending_window_unit.token_ids.append(self.turn_eos_token_id)
                state.current_turn_ended = True
            embeds.extend(state.pending_window_unit.embeds)
            token_ids.extend(state.pending_window_unit.token_ids)
        expected = stage0_window.get("replacement_prompt_len")
        if isinstance(expected, int) and expected != len(token_ids):
            unit_lengths = [len(unit.token_ids) for unit in state.window_units]
            pending_len = len(state.pending_window_unit.token_ids) if state.pending_window_unit is not None else 0
            error_type = _UnrecoverableWindowError if target or stage0_window.get("recompute") else RuntimeError
            raise error_type(
                "MiniCPM-o Stage-0 window rebuild length mismatch: "
                f"worker={len(token_ids)}, scheduler={expected}, mode={mode}, "
                f"prefix={len(state.context_prefix_token_ids)}, "
                f"suffix={len(state.context_suffix_token_ids)}, previous={len(previous_ids)}, "
                f"units={unit_lengths}, pending={pending_len}, drop={drop_units}"
            )
        return embeds, token_ids

    def log_input_tokens(
        self,
        state: _MiniCPMO45Stage0SessionState,
        result: dict[str, object],
        *,
        request_id: object,
        epoch: int | None,
        seq: int | None,
        force_listen: bool,
        turn: int | None = None,
        token_ids: Sequence[int] | None = None,
        window_replaced: bool | None = None,
        force_log: bool = False,
    ) -> None:
        """Log one finished append's input ids (after any window/preemption rebuild) with their decoded text."""
        config = state.token_log
        if config is None or result.get("success") is not True:
            return
        identity = (epoch, seq)
        if seq is not None and not force_log and state.token_log_last_identity == identity:
            return
        state.token_log_last_identity = identity
        raw_ids = result.get("input_token_ids") or () if token_ids is None else token_ids
        decode = self._token_log_decode
        carried = result.get("carried_terminator_token_id")
        try:
            logged_ids = [int(token_id) for token_id in raw_ids]
            carried_label = f"{carried}:{decode([carried])}" if isinstance(carried, int) else None
        except Exception:
            logger.warning_once("Failed to prepare duplex input token record; skipping debug output.")
            return
        replaced = (result.get("stage0_window_replaced") is True) if window_replaced is None else window_replaced
        fold_ids = {self.unit_token_id}
        for placeholder in (
            self._audio_embedding_placeholder_token_id,
            self._vision_embedding_placeholder_token_id,
            self.stage_padding_token_id,
        ):
            with suppress(Exception):
                fold_ids.add(placeholder())
        log_token_record(
            direction="input",
            kind="append",
            token_ids=logged_ids,
            decode=decode,
            config=config,
            fold_ids=fold_ids,
            fields={
                "session": state.session_id,
                "request": request_id,
                "stage": 0,
                "epoch": epoch,
                "turn": turn,
                "seq": seq,
                "units": result.get("units_built"),
                "force_listen": force_listen,
                "window_replaced": replaced,
                # Re-fed from the previous unit's output; it is not a token this unit generated.
                "carried_terminator": carried_label,
            },
        )

    def _token_log_decode(self, token_ids: list[int]) -> str:
        decode = getattr(self.tokenizer, "decode", None)
        if not callable(decode):
            return "<no decoder>"
        return decode(token_ids, skip_special_tokens=False)

    @staticmethod
    def _stage_prefill_result(success: bool, start_time: float, reason: str = "") -> dict[str, object]:
        return {
            "success": success,
            "prefill_success": success,
            "is_buffering": not success,
            "reason": reason,
            "cost_all": time.time() - start_time,
            "stage_runtime_ready": True,
        }

    @staticmethod
    def _as_2d_tensor(value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 1:
            return value.unsqueeze(0)
        if value.ndim == 3 and value.shape[0] == 1:
            return value.squeeze(0)
        return value

    def _embed_token(self, token_id: int) -> torch.Tensor:
        import torch

        # A device-side fill: ``torch.tensor(..., device=...)`` is a blocking copy, 2-3 per unit.
        token = torch.full((1,), int(token_id), dtype=torch.long, device=self._model_device())
        embedder = self._token_embedder()
        embeds = embedder(token)
        return self._as_2d_tensor(embeds)

    def _token_embedding_dtype(self) -> torch.dtype | None:
        """dtype of the decoder token embeddings, the unit's reference dtype.

        Official ``get_vllm_embedding`` casts vision hidden states to the token
        embedding dtype before they enter the sequence, so the vision tower's
        own dtype must not leak into the concatenated unit.
        """
        embedder = self._token_embedder()
        weight = getattr(embedder, "weight", None)
        dtype = getattr(weight, "dtype", None)
        if dtype is not None:
            return dtype
        return getattr(next(self.thinker.parameters()), "dtype", None)

    def _token_embedder(self) -> Callable[[torch.Tensor], torch.Tensor]:
        nested_embed = getattr(getattr(getattr(self.thinker, "llm", None), "model", None), "embed_tokens", None)
        if callable(nested_embed):
            return nested_embed
        for target in (self.thinker, self.stage_model):
            embedder = getattr(target, "get_input_embeddings", None)
            if callable(embedder):
                try:
                    embeddings = embedder()
                    if callable(embeddings):
                        return embeddings
                except TypeError:
                    return embedder
        raise AttributeError("MiniCPM-o stage0 model does not expose token embeddings")

    def _model_device(self) -> torch.device | str:
        try:
            return next(self.thinker.parameters()).device
        except Exception:
            pass
        try:
            return next(self.stage_model.parameters()).device
        except Exception:
            pass
        return self.device

    def _streaming_chunk_size(self, processor: Any | None = None) -> int:  # Any: remote-code processor
        processor = processor or self.processor
        get_chunk = getattr(processor, "get_streaming_chunk_size", None)
        if callable(get_chunk):
            return int(get_chunk())
        return 16000

    def _sample_rate(self, processor: Any | None = None) -> int:  # Any: remote-code processor
        processor = processor or self.processor
        return int(
            self._stage_param(
                "sample_rate",
                getattr(getattr(processor, "_streaming_mel_processor", None), "sample_rate", 16000),
            )
        )

    def _first_chunk_samples(self, default_chunk_size: int, processor: Any | None = None) -> int:  # Any: processor
        processor = processor or self.processor
        if getattr(processor, "_streaming_mel_processor", None) is None:
            return default_chunk_size
        return int(self._stage_param("first_chunk_ms", 1035) * self._sample_rate(processor) / 1000)

    def _pad_first_audio_chunk_if_needed(
        self,
        state: _MiniCPMO45Stage0SessionState,
        processor: Any | None = None,  # Any: remote-code processor
    ) -> None:
        if state.audio_encoder_chunk_idx != 0 or len(state.audio_buffer) == 0:
            return
        first_chunk_samples = self._first_chunk_samples(
            self._streaming_chunk_size(processor),
            processor,
        )
        if len(state.audio_buffer) >= first_chunk_samples:
            return
        padding: np.ndarray = np.zeros(first_chunk_samples - len(state.audio_buffer), dtype=np.float32)
        state.audio_buffer = np.concatenate([padding, state.audio_buffer])

    def _stage_param(self, name: str, default: object) -> Any:  # Any: attribute read off the remote-code model
        for target in (self.stage_model, self.thinker, getattr(self.thinker, "llm", None)):
            value = getattr(target, name, None)
            if value is not None:
                return value
            value = getattr(target, name.upper(), None)
            if value is not None:
                return value
        return default

    def _consumed_audio_samples(
        self,
        chunk_idx: int,
        default_chunk_size: int,
        *,
        processor: Any | None = None,  # Any: remote-code processor
    ) -> int:
        processor = processor or self.processor
        if chunk_idx != 0:
            chunk_ms = int(self._stage_param("chunk_ms", 1000))
            return int(chunk_ms * self._sample_rate(processor) / 1000)
        mel_processor = getattr(processor, "_streaming_mel_processor", None)
        get_config = getattr(mel_processor, "get_config", None)
        if callable(get_config):
            cfg = get_config()
            if isinstance(cfg, dict):
                consumed_ms = int(cfg.get("effective_first_chunk_ms", self._stage_param("first_chunk_ms", 1035)))
                return int(consumed_ms * self._sample_rate(processor) / 1000)
        return default_chunk_size

    def _streaming_audio_feature(self, audio_chunk, encoder_chunk_idx, processor):
        batch_feature = self._process_streaming_audio(audio_chunk, encoder_chunk_idx, processor=processor)
        self._set_audio_chunk_metadata(batch_feature, encoder_chunk_idx)
        return batch_feature

    @staticmethod
    def _set_audio_chunk_metadata(batch_feature, encoder_chunk_idx):
        for name, value in (
            ("chunk_idx", encoder_chunk_idx),
            ("use_extra_context", True),
            ("prefix_extra_frames", 0 if encoder_chunk_idx == 0 else 2),
            ("suffix_extra_frames", 2),
        ):
            with suppress(Exception):
                setattr(batch_feature, name, value)

    def _process_streaming_audio(
        self,
        audio_chunk: NDArray[np.float32],
        chunk_idx: int,
        *,
        processor: Any | None = None,  # Any: remote-code processor
    ) -> Any:  # Any: transformers BatchFeature (or the dict fallback below)
        processor = processor or self.processor
        process = getattr(processor, "process_audio_streaming", None)
        if callable(process):
            try:
                return process(audio_chunk, reset=False, return_batch_feature=True)
            except TypeError:
                return process(audio_chunk, chunk_idx=chunk_idx)
        return {"audio_features": audio_chunk, "audio_feature_lens": [[len(audio_chunk)]]}

    def _stage_audio_embeddings(
        self,
        batch_feature: Any,  # Any: transformers BatchFeature
        *,
        state: _MiniCPMO45Stage0SessionState | None = None,
    ) -> torch.Tensor | None:
        if hasattr(batch_feature, "to"):
            batch_feature = self._audio_feature_to_device(batch_feature)
        if state is not None and hasattr(state.audio_past_key_values, "to_legacy_cache"):
            # A batched-path session whose unit this path has to take: hand the
            # history over as the transformers cache the per-session path grows.
            state.audio_past_key_values = state.audio_past_key_values.to_legacy_cache()
        has_audio_cache = state is not None and hasattr(self.thinker, "audio_past_key_values")
        previous_audio_past_key_values = (
            getattr(self.thinker, "audio_past_key_values", None) if has_audio_cache else None
        )
        if has_audio_cache and state is not None:
            self.thinker.audio_past_key_values = state.audio_past_key_values
        try:
            for target in (self.stage_model, self.thinker):
                get_streaming = getattr(target, "get_audio_embedding_streaming", None)
                if callable(get_streaming):
                    try:
                        result = self._cat_nested_tensors(
                            get_streaming(
                                batch_feature,
                                use_extra_context=True,
                                prefix_extra_frames=0 if int(getattr(batch_feature, "chunk_idx", 0)) == 0 else 2,
                                suffix_extra_frames=2,
                            )
                        )
                        if has_audio_cache and state is not None:
                            state.audio_past_key_values = getattr(self.thinker, "audio_past_key_values", None)
                        return result
                    except TypeError:
                        result = self._cat_nested_tensors(get_streaming(batch_feature))
                        if has_audio_cache and state is not None:
                            state.audio_past_key_values = getattr(self.thinker, "audio_past_key_values", None)
                        return result
                get_hidden = getattr(target, "get_audio_hidden_states", None)
                if callable(get_hidden):
                    result = self._cat_nested_tensors(get_hidden(batch_feature))
                    if has_audio_cache and state is not None:
                        state.audio_past_key_values = getattr(self.thinker, "audio_past_key_values", None)
                    return result
            return None
        finally:
            if has_audio_cache:
                self.thinker.audio_past_key_values = previous_audio_past_key_values

    def _stage_audio_embeddings_batch(
        self,
        requests: list[_MiniCPMO45AudioEncodeRequest],
        *,
        streams: tuple[torch.Stream, torch.Stream] | None = None,
    ) -> list[torch.Tensor | None]:
        """Encode one unit per request (distinct sessions); those the batched encoder takes share one pass."""
        results: list[torch.Tensor | None] = [None] * len(requests)
        encoder = self._batched_audio_encoder()
        native_cache = self._use_native_audio_cache
        overflow: list[tuple[int, _MiniCPMO45AudioEncodeRequest]] = []
        self._encode_ready_audio(
            list(enumerate(requests)),
            results,
            encoder,
            streams,
            legacy=native_cache and not self._whisper_paged_kv,
            overflow=overflow,
        )
        if overflow:
            self._encode_ready_audio(overflow, results, self._native_audio_batch, None, legacy=True, overflow=None)
        return results

    def _native_audio_batch(self, chunks):
        from ..minicpmo_whisper_paged import PagedWhisperSession

        # Only the active pair needs dense history. Keep queued rows in their original slots.
        chunks = [
            replace(chunk, cache=chunk.cache.to_legacy_cache())
            if isinstance(chunk.cache, PagedWhisperSession)
            else chunk
            for chunk in chunks
        ]
        return self.thinker.get_audio_embedding_streaming_batch(chunks, native_cache=True)

    def _encode_ready_audio(
        self,
        requests: list[tuple[int, _MiniCPMO45AudioEncodeRequest]],
        results: list[torch.Tensor | None],
        encoder: Callable | None,
        streams: tuple[torch.Stream, torch.Stream] | None,
        *,
        legacy: bool,
        overflow: list[tuple[int, _MiniCPMO45AudioEncodeRequest]] | None,
    ) -> None:
        from transformers.cache_utils import EncoderDecoderCache

        from ..minicpmo_whisper_paged import PagedWhisperPoolFullError, PagedWhisperSession

        native_cache = self._use_native_audio_cache
        batched: list[tuple[int, _MiniCPMO45AudioEncodeRequest, Any]] = []
        for index, request in requests:
            if (
                native_cache
                and not legacy
                and encoder is not None
                and isinstance(getattr(request.state, "audio_past_key_values", None), EncoderDecoderCache)
            ):
                assert overflow is not None
                overflow.append((index, request))
                continue
            chunk = (
                self._batched_audio_chunk(request, native_cache=native_cache, legacy=legacy)
                if encoder is not None
                else None
            )
            if chunk is None:
                results[index] = self._stage_audio_embeddings(request.batch_feature, state=request.state)
            else:
                batched.append((index, request, chunk))
        if not batched:
            return
        groups = [batched]
        if native_cache:
            compatible: dict[tuple[object, ...], list[tuple[int, _MiniCPMO45AudioEncodeRequest, Any]]] = {}
            for item in batched:
                _, _, chunk = item
                key = (chunk.features.shape, chunk.features.dtype, chunk.features.device, chunk.prefix_extra_frames)
                compatible.setdefault(key, []).append(item)
            # Packing more than two units can select a different BF16 linear kernel on Ascend.
            groups = [group[i : i + 2] for group in compatible.values() for i in range(0, len(group), 2)]
        for group in groups:
            if encoder is not None and (not legacy or len(group) == 2):
                chunks = [chunk for _, _, chunk in group]
                try:
                    if streams is not None and len(requests) == 1 and chunks[0].features.device.type == "cpu":
                        audio_stream, owner = streams
                        try:
                            with audio_stream:
                                embeds, caches = encoder(chunks)
                        finally:
                            owner.wait_stream(audio_stream)
                        for embed in embeds:
                            if embed is not None:
                                embed.record_stream(owner)
                    else:
                        embeds, caches = encoder(chunks)
                except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                    if not native_cache or isinstance(exc, NPUGraphCaptureError):
                        raise
                    if isinstance(exc, PagedWhisperPoolFullError) and not legacy and overflow is not None:
                        overflow.extend((index, request) for index, request, _ in group)
                        continue
                    if overflow is not None:
                        self._batched_audio_encoder_fn = None
                    encoder = None
                    logger.warning("MiniCPM-o Whisper batch failed; encoding per session", exc_info=True)
                else:
                    for (index, request, _), embed, cache in zip(group, embeds, caches, strict=True):
                        assert request.state is not None
                        previous = request.state.audio_past_key_values
                        request.state.audio_past_key_values = cache
                        if isinstance(previous, PagedWhisperSession) and previous is not cache:
                            previous.pool.release(previous)
                        results[index] = embed
                    continue
            for index, request, chunk in group:
                state = request.state
                assert state is not None
                previous = state.audio_past_key_values
                if legacy and isinstance(previous, PagedWhisperSession):
                    pending = copy.copy(state)
                    pending.audio_past_key_values = chunk.cache
                    results[index] = self._stage_audio_embeddings(request.batch_feature, state=pending)
                    if results[index] is not None:
                        state.audio_past_key_values = pending.audio_past_key_values
                        previous.pool.release(previous)
                else:
                    results[index] = self._stage_audio_embeddings(request.batch_feature, state=state)

    @cached_property
    def _use_native_audio_cache(self) -> bool:
        if getattr(self, "_colocated_npu_duplex", False):
            return True
        vllm_config = getattr(getattr(self, "stage_model", None), "vllm_config", None)
        if not has_colocated_npu_duplex_placement(getattr(vllm_config, "additional_config", None) or {}):
            return False
        return supports_npu_audio_batching_without_preparation()

    def _batched_audio_encoder(self) -> Callable[[list[Any]], tuple[list[Any], list[Any]]] | None:
        encoder = getattr(self, "_batched_audio_encoder_fn", False)
        if encoder is False:
            if not getattr(self, "_audio_graph_attempted", False):
                self.build_audio_cuda_graph()
            thinker = getattr(self, "thinker", None)
            batch = getattr(thinker, "get_audio_embedding_streaming_batch", None)
            supported = getattr(thinker, "supports_streaming_audio_batch", None)
            encoder = None
            if callable(batch) and callable(supported):
                if self._use_native_audio_cache:
                    if self._whisper_paged_kv and getattr(thinker, "_enforce_eager", False):
                        self._batched_audio_encoder_fn = None
                        return None
                    if not supported(native_cache=True):
                        logger.info(
                            "MiniCPM-o duplex audio batching declined (duplex_audio_encoder_batching=%s, "
                            "requires BF16 Whisper with SDPA on NPU). Encoding per session.",
                            getattr(getattr(thinker, "config", None), "duplex_audio_encoder_batching", None),
                        )
                    elif not self._whisper_paged_kv:
                        encoder = partial(batch, native_cache=True)
                        logger.info("MiniCPM-o duplex audio batching enabled with per-session native KV caches")
                    else:
                        from vllm_omni.platforms.npu.models.minicpmo_whisper_paged_graph import (
                            PAGED_GRAPH_BATCHES,
                            PAGED_GRAPH_CAPS,
                            WhisperPagedTransformerGraph,
                        )

                        from ..minicpmo_whisper_paged import PAGED_SESSION_SLOTS, PagedWhisperHistory
                        from ..streaming_audio_encoder import encode_streaming_audio_batch

                        try:
                            pool = PagedWhisperHistory(thinker.apm, PAGED_SESSION_SLOTS)
                            graph = WhisperPagedTransformerGraph(thinker.apm, pool)
                            if not graph.precapture([(b, c) for b in PAGED_GRAPH_BATCHES for c in PAGED_GRAPH_CAPS]):
                                raise RuntimeError("paged Whisper graph capture is unavailable")
                        except NPUGraphCaptureError:
                            raise
                        except (RuntimeError, ValueError, AttributeError, TypeError):
                            logger.info(
                                "MiniCPM-o paged Whisper fast path unavailable; using per-session encoding",
                                exc_info=True,
                            )
                        else:
                            logger.info(
                                "MiniCPM-o paged Whisper graphs ready: %s, pool=%.1f MiB",
                                graph.runner.stats,
                                pool.storage.nbytes / (1 << 20),
                            )

                            def encoder(chunks):
                                if not pool.accepts(chunks):
                                    raise ValueError("paged Whisper history received a foreign cache")
                                return encode_streaming_audio_batch(
                                    thinker.apm,
                                    thinker.audio_projection_layer,
                                    thinker.audio_avg_pooler,
                                    chunks,
                                    pool_step=int(thinker.config.audio_pool_step),
                                    paged_graph=graph,
                                )

                elif supported():
                    encoder = batch
            self._batched_audio_encoder_fn = encoder
        return encoder

    @staticmethod
    def _batched_audio_chunk(
        request: _MiniCPMO45AudioEncodeRequest, *, native_cache: bool = False, legacy: bool = False
    ) -> Any | None:  # Any: StreamingAudioChunk
        import torch

        from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
            StreamingAudioChunk,
            StreamingAudioKVCache,
        )

        from ..minicpmo_whisper_paged import PagedWhisperSession

        cache = getattr(request.state, "audio_past_key_values", None)
        if legacy:
            from transformers.cache_utils import EncoderDecoderCache

            expected_cache = (EncoderDecoderCache, PagedWhisperSession)
        else:
            expected_cache = PagedWhisperSession if native_cache else StreamingAudioKVCache
        if request.state is None or (
            cache is not None
            and (not isinstance(cache, expected_cache) or (not native_cache and isinstance(cache, PagedWhisperSession)))
        ):
            return None
        feature = request.batch_feature
        try:
            features, lengths = feature["audio_features"], feature["audio_feature_lens"]
        except (KeyError, TypeError):
            return None
        if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[0] != 1:
            return None
        if isinstance(lengths, (list, tuple)) and len(lengths) == 1:
            lengths = lengths[0]
        if not isinstance(lengths, torch.Tensor) or lengths.numel() != 1:
            return None
        prefix = 0 if int(getattr(feature, "chunk_idx", 0)) == 0 else 2
        if legacy and (features.shape[-1] + 1) // 2 - prefix // 2 - 1 != 50:
            return None
        if legacy and isinstance(cache, PagedWhisperSession) and cache.length + 50 >= cache.max_positions:
            cache = None
        # Same extra-context frames the per-session call passes.
        return StreamingAudioChunk(
            features=features,
            cache=cache,
            prefix_extra_frames=prefix,
            suffix_extra_frames=2,
            feature_length=int(lengths.reshape(-1)[0]),
        )

    def _audio_feature_to_device(self, batch_feature: Any) -> Any:  # Any: transformers BatchFeature
        """Move one unit's log-mel features to the encoder without a host sync; integer lengths stay on the host."""
        import torch

        from vllm_omni.utils.device_copy import to_device_nonblocking

        data = getattr(batch_feature, "data", None)
        streaming = any(
            callable(getattr(target, "get_audio_embedding_streaming", None))
            for target in (self.stage_model, self.thinker)
        )
        if torch.device(self.device).type != "cuda" or not isinstance(data, dict) or not streaming:
            return batch_feature.to(self.device)
        batch_feature.data = {
            key: to_device_nonblocking(value, self.device)
            if isinstance(value, torch.Tensor) and torch.is_floating_point(value)
            else value
            for key, value in data.items()
        }
        return batch_feature

    @staticmethod
    def _decode_ref_audio_from_session_config(session_config: dict[str, object]) -> NDArray[np.float32] | None:
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import decode_native_ref_audio_from_config

        return decode_native_ref_audio_from_config({"extra_body": session_config})

    def _stage_ref_audio_embeddings(
        self,
        ref_audio: NDArray[np.float32],
        *,
        state: _MiniCPMO45Stage0SessionState | None = None,
    ) -> torch.Tensor | None:
        self._last_ref_audio_used_streaming = False
        process_audio = getattr(self.processor, "process_audio", None)
        if callable(process_audio):
            batch_feature = process_audio([ref_audio])
            if hasattr(batch_feature, "to"):
                batch_feature = batch_feature.to(self.device)
            for target in (self.stage_model, self.thinker):
                get_audio_embedding = getattr(target, "get_audio_embedding", None)
                if callable(get_audio_embedding):
                    try:
                        chunk_length = getattr(getattr(target, "config", None), "audio_chunk_length", None)
                        if chunk_length is not None:
                            return self._cat_nested_tensors(
                                get_audio_embedding(batch_feature, chunk_length=chunk_length)
                            )
                    except TypeError:
                        pass
                    return self._cat_nested_tensors(get_audio_embedding(batch_feature))
                # The split vLLM stage0 wrapper ports official
                # get_audio_embedding(chunk_length=...) as
                # get_audio_hidden_states (chunk_length comes from config).
                get_hidden = getattr(target, "get_audio_hidden_states", None)
                if callable(get_hidden):
                    return self._cat_nested_tensors(get_hidden(batch_feature))
        # The split vLLM stage0 wrapper may only expose the streaming encoder
        # path.  Use it as a fallback so the server-resolved reference audio is
        # still represented in the same system context location as official
        # MiniCPM-o prepare().
        self._last_ref_audio_used_streaming = True
        processor = state.streaming_processor if state is not None else self.processor
        batch_feature = self._streaming_audio_feature(ref_audio, 0, processor)
        return self._stage_audio_embeddings(batch_feature, state=state)

    @staticmethod
    def _cat_nested_tensors(value: object) -> torch.Tensor | None:
        import torch

        tensors: list[torch.Tensor] = []

        def collect(item: object) -> None:
            if item is None:
                return
            if hasattr(item, "detach"):
                tensors.append(cast("torch.Tensor", item))
                return
            if isinstance(item, dict):
                for child in item.values():
                    collect(child)
                return
            if isinstance(item, (list, tuple)):
                for child in item:
                    collect(child)

        collect(value)
        if not tensors:
            return None
        return torch.cat([tensor.reshape(-1, tensor.shape[-1]) for tensor in tensors], dim=0)

    def _encode_text(self, text: str) -> list[int]:
        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            return list(encode(text, add_special_tokens=False))
        return []

    def _special_token_ids(self) -> dict[str, int]:
        return {
            name: value
            for name, value in {
                "unit_token_id": self.unit_token_id,
                "unit_end_token_id": self.unit_end_token_id,
                "listen_token_id": self.listen_token_id,
                "speak_token_id": self.speak_token_id,
                "tts_bos_token_id": self.tts_bos_token_id,
                "tts_eos_token_id": self.tts_eos_token_id,
                "tts_pad_token_id": self.tts_pad_token_id,
                "chunk_eos_token_id": self.chunk_eos_token_id,
                "chunk_tts_eos_token_id": self.chunk_tts_eos_token_id,
                "turn_eos_token_id": self.turn_eos_token_id,
                "audio_start_token_id": self.audio_start_token_id,
                "audio_end_token_id": self.audio_end_token_id,
                "delegate_token_id": self.delegate_token_id,
                "delegate_open_token_id": getattr(self, "delegate_open_token_id", -1),
                "delegate_close_token_id": getattr(self, "delegate_close_token_id", -1),
            }.items()
            if isinstance(value, int) and value >= 0
        }

    @staticmethod
    def _load_processor_from_path(model_path: str | None) -> Any | None:  # Any: remote-code AutoProcessor
        if not model_path:
            return None
        try:
            from transformers import AutoProcessor

            from vllm_omni.model_executor.models.minicpmo_4_5.processor import legacy_image_processor_registration

            with legacy_image_processor_registration():
                processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to load MiniCPM-o duplex processor from {model_path!r}") from exc
        if getattr(processor, "tokenizer", None) is None:
            raise RuntimeError(f"MiniCPM-o duplex processor loaded from {model_path!r} does not expose a tokenizer")
        return processor

    def _init_token_ids(self) -> None:
        if self.tokenizer is None:
            for field_name in _MINICPMO45_SPECIAL_TOKEN_FIELDS:
                setattr(self, field_name, -1)
            for field_name in _MINICPMO45_OPTIONAL_TOKEN_FIELDS:
                setattr(self, field_name, -1)
        else:
            for field_name, token in _MINICPMO45_SPECIAL_TOKEN_FIELDS.items():
                setattr(self, field_name, self._resolve_special_token_id(token))
            for field_name, token in _MINICPMO45_OPTIONAL_TOKEN_FIELDS.items():
                setattr(self, field_name, self._resolve_special_token_id(token))

    def _resolve_special_token_id(self, token: str) -> int:
        if self.tokenizer is None:
            return -1

        unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
        candidate = None
        convert = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            value = convert(token)
            if isinstance(value, list):
                value = value[0] if len(value) == 1 else None
            with suppress(TypeError, ValueError):
                candidate = int(value)
        if candidate is not None and candidate >= 0 and candidate != unk_token_id:
            return candidate

        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            ids = list(encode(token, add_special_tokens=False))
            if len(ids) == 1:
                value = int(ids[0])
                if value >= 0 and value != unk_token_id:
                    return value
        return -1

    def _require_special_token_ids(self) -> None:
        missing = [
            token
            for field_name, token in _MINICPMO45_SPECIAL_TOKEN_FIELDS.items()
            if not isinstance(getattr(self, field_name, None), int) or getattr(self, field_name) < 0
        ]
        if missing:
            raise ValueError(
                "MiniCPM-o 4.5 native duplex requires tokenizer-defined special "
                f"tokens, missing or unknown: {', '.join(missing)}"
            )

    def _required_token_id(self, field_name: str) -> int:
        token_id = getattr(self, field_name, None)
        if not isinstance(token_id, int) or token_id < 0:
            token = _MINICPMO45_SPECIAL_TOKEN_FIELDS.get(field_name, field_name)
            raise ValueError(f"MiniCPM-o 4.5 missing required special token id for {token}")
        return token_id

    def stage_padding_token_id(self) -> int:
        return self._required_token_id("unit_end_token_id")

    def _audio_embedding_placeholder_token_id(self) -> int:
        token_id = getattr(self, "audio_placeholder_token_id", -1)
        if isinstance(token_id, int) and token_id >= 0:
            return token_id
        return self.stage_padding_token_id()

    @staticmethod
    def _decode_audio_payload(payload: dict[str, object]) -> NDArray[np.float32]:
        audio = payload.get("audio") or payload.get("data")
        if not audio and (
            payload.get("video_frames") or payload.get("text_token_ids") or payload.get(INTERRUPTION_KEY) is True
        ):
            return np.empty(0, dtype=np.float32)
        if not isinstance(audio, str):
            raise ValueError("audio append payload requires base64 audio")
        fmt = payload.get("format") or "pcm_f32le"
        if fmt != "pcm_f32le":
            raise ValueError(f"MiniCPM-o stage0 expects pcm_f32le audio, got {fmt!r}")
        return np.frombuffer(base64.b64decode(audio), dtype=np.float32)

    @staticmethod
    def _decode_video_frames_payload(payload: dict[str, object], *, lazy_jpeg: bool = False) -> list[Image.Image]:
        """Decode omni-duplex camera frames (base64 JPEG/PNG) to PIL images."""
        frames = payload.get("video_frames")
        if not isinstance(frames, list) or not frames:
            return []
        from io import BytesIO

        decoded: list[Image.Image] = []
        for frame_b64 in frames:
            if not isinstance(frame_b64, str) or not frame_b64:
                continue
            try:
                raw = base64.b64decode(frame_b64, validate=True)
                image = open_image(BytesIO(raw))
                if lazy_jpeg and image.format == "JPEG":
                    decoded.append(image)
                    continue
                image.load()
            except Exception as exc:  # noqa: BLE001 - normalized below
                raise ValueError("invalid omni duplex video frame payload") from exc
            decoded.append(image if image.mode == "RGB" and image.format == "JPEG" else image.convert("RGB"))
        return decoded

    def _vision_embedding_placeholder_token_id(self) -> int:
        unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
        if isinstance(unk_token_id, int) and unk_token_id >= 0:
            return unk_token_id
        return self._required_optional_token_id("image_start_token_id")

    def _required_optional_token_id(self, field_name: str) -> int:
        token_id = getattr(self, field_name, None)
        if not isinstance(token_id, int) or token_id < 0:
            token = _MINICPMO45_OPTIONAL_TOKEN_FIELDS.get(field_name, field_name)
            raise ValueError(f"MiniCPM-o 4.5 missing required special token id for {token}")
        return token_id

    def _require_vision_token_ids(self) -> None:
        missing = [
            _MINICPMO45_OPTIONAL_TOKEN_FIELDS[field_name]
            for field_name in ("image_start_token_id", "image_end_token_id")
            if not isinstance(getattr(self, field_name, None), int) or getattr(self, field_name) < 0
        ]
        if missing:
            raise ValueError(
                "MiniCPM-o 4.5 omni duplex requires tokenizer-defined image tokens, "
                f"missing or unknown: {', '.join(missing)}"
            )

    def _vision_slice_token_ids(self, *, is_source: bool) -> tuple[int, int]:
        if is_source:
            return int(self.image_start_token_id), int(self.image_end_token_id)
        start = getattr(self, "slice_start_token_id", None)
        end = getattr(self, "slice_end_token_id", None)
        if isinstance(start, int) and start >= 0 and isinstance(end, int) and end >= 0:
            return start, end
        return int(self.image_start_token_id), int(self.image_end_token_id)

    def _official_max_slice_nums(self, frame_count: int) -> list[int]:
        """Official stacked pair uses HD on the current frame only: ``[2, 1]``."""
        if frame_count <= 0:
            return []
        if frame_count == 1:
            return [1]
        return [2] + [1] * (frame_count - 1)

    def _vision_encoders(self) -> Generator[tuple[Callable, nn.Module], None, None]:
        targets = (self.stage_model, self.thinker, getattr(self.stage_model, "model", None))
        for target in targets:
            if target is None:
                continue
            get_hidden = getattr(target, "get_vision_hidden_states", None)
            vpm = getattr(target, "vpm", None)
            if callable(get_hidden) and vpm is not None:
                yield get_hidden, vpm

    def _vision_block_length(self, grid: torch.Tensor) -> int:
        return MiniCPMO45DuplexPolicy.VISION_EMBEDS_PER_FRAME

    def _encode_processed_vision_batch(self, processed: list[Any]) -> list[list[torch.Tensor]] | None:  # BatchFeature
        """Encode every slice of the ``processed`` frames in one vision-tower call."""
        for get_hidden, vpm in self._vision_encoders():
            try:
                import torch

                vpm_param = next(vpm.parameters())
                device, dtype = vpm_param.device, vpm_param.dtype
                flat_pixels: list[torch.Tensor] = []
                flat_tgt: list[torch.Tensor] = []
                slices_per_frame: list[int] = []
                for frame in processed:
                    if getattr(self, "_cube", None) is not None:
                        frame = self._cube.materialize(frame, device, dtype)
                    num_slices = 0
                    for image_slices, image_tgt in zip(frame["pixel_values"], frame["tgt_sizes"]):
                        for slice_pixels in image_slices:
                            flat_pixels.append(slice_pixels.to(device=device, dtype=dtype))
                            num_slices += 1
                        tgt_tensor = image_tgt if hasattr(image_tgt, "reshape") else torch.tensor(image_tgt)
                        flat_tgt.append(torch.as_tensor(tgt_tensor).reshape(-1, 2))
                    if num_slices == 0:
                        return None
                    slices_per_frame.append(num_slices)
                if not flat_pixels:
                    return None
                tgt_sizes = torch.cat(flat_tgt, dim=0).to(device="cpu", dtype=torch.int64)
                with torch.no_grad():
                    hidden = get_hidden({"pixel_values": flat_pixels, "tgt_sizes": tgt_sizes})
            except NPUGraphCaptureError:
                raise
            except Exception:
                logger.exception("Duplex vision encoding failed")
                return None
            embed_dtype = self._token_embedding_dtype()
            out: list[torch.Tensor] = []
            if len(hidden) != len(tgt_sizes):
                return None
            for block, grid in zip(hidden, tgt_sizes, strict=True):
                block_2d = self._as_2d_tensor(block)
                if int(block_2d.shape[0]) != self._vision_block_length(grid):
                    logger.error("Duplex vision grid %s produced %d rows", grid, block_2d.shape[0])
                    return None
                if embed_dtype is not None and block_2d.dtype != embed_dtype:
                    block_2d = block_2d.to(dtype=embed_dtype)
                out.append(block_2d)
            if len(out) != sum(slices_per_frame):
                return None
            blocks = iter(out)
            return [[next(blocks) for _ in range(num_slices)] for num_slices in slices_per_frame]
        return None

    def _stage_vision_embeddings(self, frames: list[Image.Image]) -> list[list[torch.Tensor]] | None:
        """Encode camera frames for omni duplex via the loaded vision tower.

        Official ``streaming_prefill`` encodes each ``frame_list`` entry as its
        own image (source + optional HD slices) and never stacks audio: the
        unit still carries one second of soundtrack. A stacked pair uses
        ``max_slice_nums=[2, 1]`` so the current frame keeps the elevator
        display readable and the composite stays a single 448-normalized tile.
        Frames are processed one at a time because ``process_image([a, b])``
        packs both PILs into one batch item.
        """
        processed = self._preprocess_frames(frames)
        return None if processed is None else self._encode_processed_vision_batch(processed)

    def _preprocess_frames(self, frames: list[Image.Image]) -> list[Any] | None:  # Any: BatchFeature
        """The CPU half of ``_stage_vision_embeddings``: each frame's processed slices; ``None`` on failure."""
        process_image = getattr(self.processor, "process_image", None)
        if not callable(process_image):
            return None
        fast = getattr(self, "_bf16_vision_processor", None)
        if fast is not None and self._colocated_npu_duplex:
            import torch

            encoder = next(self._vision_encoders(), None)
            weight = next(encoder[1].parameters(), None) if encoder is not None else None
            if weight is None or weight.device.type != "npu" or weight.dtype != torch.bfloat16:
                fast = None
        out: list[Any] = []
        for frame, max_slices in zip(frames, self._official_max_slice_nums(len(frames))):
            try:
                if fast is None:
                    out.append(process_image([frame], max_slice_nums=max_slices))
                else:
                    pinned = self._cube.stage(frame, max_slices) if getattr(self, "_cube", None) is not None else None
                    out.append(pinned if pinned is not None else fast.process(frame, max_slices))
            except Exception:
                logger.exception("Duplex vision preprocessing failed")
                return None
        return out

    def frame_kwargs(self, duplex: dict[str, Any], payload: dict[str, object]) -> dict[str, Any]:
        """Use device or host work already prepared for this append before decoding inline."""
        encoded = self.take_prefetched_vision(duplex)
        if encoded is not None:
            return {"encoded_frames": encoded}
        frames = payload.get("video_frames")
        if isinstance(frames, list) and frames:
            encoded_frames = tuple(frames)
            ready = self._take_early_vision_frames(self._vision_prefetch_key(duplex), encoded_frames)
            if ready is not None:
                if self._overlap_camera_decode and not ready.done():
                    return {"pending_frames": (len(frames), ready)}
                processed = ready.result()
                if processed is not None:
                    return {"prepared_frames": processed}
        return {"video_frames": self._decode_video_frames_payload(payload)}

    @staticmethod
    def _vision_prefetch_key(duplex: dict[str, Any]) -> tuple[str, int | None, int] | None:
        """``(session_id, epoch, seq)`` of an append, parsed like ``preprocess`` does; ``None`` if unkeyed."""
        session_id, seq = str(duplex.get("session_id") or ""), optional_int(duplex.get("seq"))
        return (session_id, optional_int(duplex.get("epoch")), seq) if session_id and seq is not None else None

    def prefetch_vision_cpu(self, buffer: dict[str, Any]) -> None:
        """Dispatch frame preparation without blocking the stage socket on encoding."""
        duplex = buffer.get("duplex")
        if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
            return
        key = self._vision_prefetch_key(duplex)
        payload = duplex.get("payload")
        if getattr(self, "_ingress", None):
            self._ingress.enqueue(self, key, payload)
        frames = payload.get("video_frames") if isinstance(payload, dict) else None
        if key is None or not isinstance(frames, list) or not frames:
            return
        pool = _frame_preprocess_pool(self._vision_prefetch_workers, prefetch=True)
        if pool is None:
            return
        with self._early_vision_frames_lock:
            pending = self._early_vision_frames
            if self._vision_prefetch_workers == 0 or key in pending:
                return
            if len(pending) >= _MAX_EARLY_FRAME_BATCHES:
                completed = next((old for old, (_, work, _) in pending.items() if work.done()), None)
                if completed is None:
                    return
                pending.pop(completed)[2].set()
            if not self._early_vision_slots.acquire(blocking=False):
                return
            inputs = tuple(frames)
            discarded = Event()
            try:
                future = pool.submit(self._prepare_early_vision_payload, inputs, discarded, duplex_input_work(buffer))
            except (OSError, RuntimeError):
                discarded.set()
                self._early_vision_slots.release()
                self._vision_prefetch_workers = 0
                logger.warning_once("MiniCPM-o early frame prefetch disabled after worker startup failure")
                return
            pending[key] = (inputs, future, discarded)
        future.add_done_callback(lambda _: self._early_vision_slots.release())

    def _take_early_vision_frames(
        self, key: tuple[str, int | None, int] | None, frames: tuple[object, ...]
    ) -> Future[list[Any] | None] | None:
        if key is None or not getattr(self, "_early_vision_frames", None):
            return None
        with self._early_vision_frames_lock:
            pending = self._early_vision_frames.get(key)
            if pending is None or pending[0] != frames:
                return None
            del self._early_vision_frames[key]
        _, future, discarded = pending
        if not (self._reuse_running_vision and future.running()) and not future.done():
            discarded.set()
            return None
        if future.cancelled():
            return None
        logger.info_once("MiniCPM-o early CPU frame preprocessing used")
        return future

    def _prepare_early_vision_payload(
        self, frames: tuple[object, ...], discarded: Event, work: DuplexInputWork | None = None
    ) -> list[Any] | None:
        if discarded.is_set():
            return None
        try:
            return self._prepare_vision_payload(frames)
        except Exception:  # noqa: BLE001
            logger.debug("MiniCPM-o early CPU frame preprocessing failed", exc_info=True)
            return None

    def _prepare_vision_payload(self, frames: tuple[object, ...]) -> list[Any] | None:
        try:
            decoded = self._decode_video_frames_payload({"video_frames": list(frames)})
        except ValueError:
            return None
        try:
            return self._preprocess_frames(decoded) if decoded else None
        except EncoderRequestError:
            return None

    def prefetch_vision(self, appends: list[dict[str, Any]]) -> None:
        """Encode this step's appends' camera frames in ``vision_batch_size``-append tower calls.

        Decode and slicing run on the frame pool, the next chunk's overlapping this chunk's encode.
        Results are keyed by append and checked against its frame payload on use.
        """
        self._prefetched_vision.clear()
        jobs: list[tuple[tuple[str, int | None, int], tuple[object, ...]]] = []
        for duplex in appends:
            key = self._vision_prefetch_key(duplex)
            payload = duplex.get("payload")
            frames = payload.get("video_frames") if isinstance(payload, dict) else None
            if key is None or not isinstance(frames, list) or not frames:
                continue
            state = self.sessions.get(key[0])
            if state is None or state.prepared_append_identity != key[1:] or state.prepared_inputs_embeds is None:
                jobs.append((key, tuple(frames)))  # else already built: preprocess replays the cached append
        if not jobs or not callable(getattr(self.processor, "process_image", None)):
            return

        pool = _frame_preprocess_pool(getattr(self, "_vision_cpu_workers", None)) if len(jobs) > 1 else None

        def start(chunk: list[tuple[Any, tuple[object, ...]]]) -> list[Any]:
            out = []
            for key, frames in chunk:
                early = self._take_early_vision_frames(key, frames)
                out.append(early or (pool.submit(self._prepare_vision_payload, frames) if pool is not None else frames))
            return out

        def finish(started: list[Any]) -> list[list[Any] | None]:
            ready = []
            for item in started:
                if not isinstance(item, Future):
                    ready.append(self._prepare_vision_payload(item))
                    continue
                ready.append(item.result())
            return ready

        size = self._vision_prefetch_chunk_size()
        chunks = [jobs[begin : begin + size] for begin in range(0, len(jobs), size)]
        started = start(chunks[0])
        for index, chunk in enumerate(chunks):
            # Submit the next chunk before this chunk's encode so they overlap.
            following = start(chunks[index + 1]) if index + 1 < len(chunks) else []
            ready = [(job, processed) for job, processed in zip(chunk, finish(started)) if processed is not None]
            items = [item for _, processed in ready for item in processed]
            encoded = self._encode_processed_vision_batch(items) if ready else None
            blocks = iter(encoded or ())
            for (key, frames), processed in ready if encoded is not None else ():
                self._prefetched_vision[key] = (frames, [next(blocks) for _ in processed])
            started = following

    def _vision_prefetch_chunk_size(self) -> int:
        """Jobs per ``prefetch_vision`` chunk: the checkpoint's ``vision_batch_size``, else 16."""
        for target in (self.stage_model, self.thinker, getattr(self.stage_model, "model", None)):
            size = getattr(getattr(target, "config", None), "vision_batch_size", None)
            if isinstance(size, int) and size > 0:
                return size
        return 16

    def take_prefetched_vision(self, duplex: dict[str, Any]) -> list[list[torch.Tensor]] | None:
        """Pop this append's prefetched per-frame embeddings if its frame payload still matches."""
        key = self._vision_prefetch_key(duplex)
        frames_payload, encoded = self._prefetched_vision.pop(key, (None, None)) if key is not None else (None, None)
        payload = duplex.get("payload")
        frames = payload.get("video_frames") if isinstance(payload, dict) else None
        return encoded if isinstance(frames, list) and tuple(frames) == frames_payload else None


def recover_preempted_stage0_prompt(
    helper: Any,
    state: _MiniCPMO45Stage0SessionState,
    duplex: dict[str, Any],
    *,
    prompt_len: int,
    device: Any,
    dtype: Any,
) -> tuple[Any, list[int]] | None:
    """Rebuild a full physical Stage-0 prompt after KV preemption resets ``token_offset`` to 0."""
    import torch

    cfg = duplex["runtime_config"]["duplex_window_config"]
    rebuild: dict[str, Any] = {
        "replace": True,
        "mode": cfg["sliding_window_mode"],
        "previous_token_ids": state.window_previous_ids,
        "previous_marker_token_ids": state.window_previous_marker,
        # Reserve surplus rows at the start of the pending unit so accepted
        # prefix rows stay at their original positions.
        "recompute": True,
        "replacement_prompt_len": prompt_len,
    }
    parts = helper._window_replacement_parts(state, rebuild)
    if parts is None:
        return None
    parts_embeds, rebuilt_ids = parts
    restored = torch.cat(parts_embeds, dim=0).to(device=device, dtype=dtype)
    state.prepared_inputs_embeds = restored
    state.prepared_input_token_ids = rebuilt_ids
    return restored, rebuilt_ids


def align_first_stage0_header(
    state: _MiniCPMO45Stage0SessionState,
    *,
    embeds: Any,
    token_ids: list[int],
    prompt_len: int,
    start: int,
    pad_token_id: int,
    pad_embed_fn: Any,
) -> tuple[Any, list[int], int]:
    """Align the first unit's context header + unit body to ``open_input_start``.

    Uses a single expanded 1-row pad embedding instead of embedding ``pad_len``
    tokens on device, and updates ``state.prepared_inputs_embeds`` /
    ``state.prepared_input_token_ids`` when padding is inserted.
    """
    import torch

    pad_len = max(0, prompt_len - int(embeds.shape[0]))
    if not pad_len:
        return embeds, token_ids, 0

    header_rows = len(state.context_token_ids)
    header_padding = min(pad_len, max(0, start - header_rows))
    unit_padding = pad_len - header_padding
    parts = []
    if header_padding:
        parts.append(expand_pad_embed(pad_embed_fn, header_padding))
    parts.append(embeds[:header_rows])
    if unit_padding:
        parts.append(expand_pad_embed(pad_embed_fn, unit_padding))
    parts.append(embeds[header_rows:])
    aligned_embeds = torch.cat(parts, dim=0)
    aligned_ids = (
        [pad_token_id] * header_padding
        + token_ids[:header_rows]
        + [pad_token_id] * unit_padding
        + token_ids[header_rows:]
    )
    state.prepared_inputs_embeds = aligned_embeds
    state.prepared_input_token_ids = aligned_ids
    return aligned_embeds, aligned_ids, header_padding


def record_stage0_replay_snapshot(
    state: _MiniCPMO45Stage0SessionState,
    duplex: dict[str, Any],
    prompt: VirtualPaddedPrompt,
    *,
    seq: int | None,
    start: int | None,
    first_header: bool,
    header_padding: int,
    pad_embed_fn: Any,
) -> None:
    """Capture the runner-aligned unit slice and context header for replay/barge-in."""
    if (
        seq is None
        or not state.window_enabled
        or isinstance(start, bool)
        or not isinstance(start, int)
        or seq in state.replay_inputs
    ):
        return
    # Use the positions the runner actually consumes, including reserved
    # padding. A single physical slice can end inside an audio tensor.
    if first_header:
        prefix_len = min(start, header_padding + len(state.context_prefix_token_ids))
        prefix_embeds, prefix_ids = prompt.slice_range(0, prefix_len, pad_embed_fn=pad_embed_fn)
        suffix_embeds, suffix_ids = prompt.slice_range(prefix_len, start, pad_embed_fn=pad_embed_fn)
        state.context_prefix_embeds = [prefix_embeds.clone()]
        state.context_prefix_token_ids = prefix_ids
        state.context_suffix_embeds = [suffix_embeds.clone()]
        state.context_suffix_token_ids = suffix_ids
        state.context_embeds = [*state.context_prefix_embeds, *state.context_suffix_embeds]
        state.context_token_ids = state.context_prefix_token_ids + state.context_suffix_token_ids

    rows = max(0, prompt.prompt_len - start)
    tensor, ids = prompt.slice_range(start, prompt.prompt_len, pad_embed_fn=pad_embed_fn)
    if rows == len(ids) == tensor.shape[0] and rows and state.pending_window_unit is not None:
        if tensor.untyped_storage().nbytes() > 2 * tensor.numel() * tensor.element_size():
            tensor = tensor.clone()
        state.pending_window_unit.embeds = [tensor]
        state.pending_window_unit.token_ids = ids
        lengths = tuple(duplex.get("runtime_config", {}).get("duplex_tool_frame_lengths", ()))
        state.replay_inputs[seq] = (
            list(state.window_units),
            start,
            ids,
            tensor,
            lengths,
            list(state.archived_tools),
        )
        state.replay_samples[seq] = (list(state.generated_tokens), [])
        if len(state.replay_samples) > 2:
            del state.replay_samples[min(state.replay_samples)]
        if len(state.replay_inputs) > 2:
            del state.replay_inputs[min(state.replay_inputs)]
