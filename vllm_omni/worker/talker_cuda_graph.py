# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger

from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    kstep_sampling_key as _normalize_kstep_sampling_key,
)
from vllm_omni.platforms.interface import pause_gc_during_capture

logger = init_logger(__name__)
NARROW_STATS: dict[str, int] = {}
_Result = TypeVar("_Result")
_State = TypeVar("_State")

_capture_gc_guard = pause_gc_during_capture


def _key_fingerprint(state_key: Any) -> str:
    """Compact, log-safe rendering of the fused-graph cache key components."""
    if not isinstance(state_key, tuple):
        return str(state_key)[:120]
    parts = []
    for item in state_key:
        text = repr(item)
        parts.append(text if len(text) <= 60 else text[:57] + "...")
    return "|".join(parts)


_SEQ_BOUND_CEIL = 4096
_MAX_NARROW_CACHE_ENTRIES = 128


def _graph_seq_bound(value: int) -> int:
    if value <= 512:
        return 512
    return max(1 << max(0, int(value) - 1).bit_length(), _SEQ_BOUND_CEIL)


def _decline(reason: str) -> None:
    key = "decline:" + reason
    NARROW_STATS[key] = NARROW_STATS.get(key, 0) + 1
    if NARROW_STATS[key] == 1:
        logger.info("[kstep-cuda-narrow] declined reason=%s", reason)
    return None


@dataclass
class FlashAttentionKVTransaction:
    caches: dict[str, torch.Tensor]
    slots: dict[str, torch.Tensor]

    def snapshot(self, *, first_frame_only: bool = False) -> dict[str, torch.Tensor]:
        saved = {}
        slot_groups = {}
        for name, cache in self.caches.items():
            if cache.ndim != 4:
                raise ValueError("CUDA K-step KV transaction requires [blocks, heads, tokens, 2*head_dim]")
            source = self.slots[name]
            key = (id(source), cache.shape[0], cache.shape[2])
            if key not in slot_groups:
                selected = source[:, 0] if first_frame_only else source
                slots = selected.reshape(-1).long()
                slots = torch.unique(slots[slots >= 0])
                if slots.numel() and bool((slots >= cache.shape[0] * cache.shape[2]).any()):
                    raise ValueError("CUDA K-step KV slot exceeds the bound cache")
                slot_groups[key] = slots
            slots = slot_groups[key]
            saved[name + ":slots"] = slots
            saved[name] = cache[slots // cache.shape[2], :, slots % cache.shape[2], :]
        return saved

    def restore(self, saved: dict[str, torch.Tensor]) -> None:
        for name, cache in self.caches.items():
            slots = saved[name + ":slots"]
            expected = (slots.numel(), cache.shape[1], cache.shape[3])
            if tuple(saved[name].shape) != expected:
                raise ValueError("CUDA K-step KV snapshot does not match the bound cache")
        for name, cache in self.caches.items():
            slots = saved[name + ":slots"]
            cache[slots // cache.shape[2], :, slots % cache.shape[2], :] = saved[name]


def capture_after_warmup(
    device: torch.device, forward: Callable[[], _Result], restore: Callable[[_State], None], initial: _State
) -> tuple[torch.cuda.CUDAGraph, _Result]:
    """Warm up on a side stream, then capture from the original state."""
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            forward()
    finally:
        current.wait_stream(stream)
    restore(initial)
    graph = torch.cuda.CUDAGraph()
    with pause_gc_during_capture(), torch.cuda.graph(graph):
        output = forward()
    return graph, output


@dataclass
class _CapturedCall:
    graph: Any
    output: Any
    replays: int = 0
    keepalive: Any = None


@dataclass
class CUDANarrowStep:
    rows: int
    frames: int
    inputs_embeds: torch.Tensor
    positions: torch.Tensor
    step_slots: torch.Tensor
    step_positions: torch.Tensor
    step_seq_lens: torch.Tensor
    metadata: dict[str, Any]
    layer_steps: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    graph_pool: Any = None
    context: Any = None
    saved_metadata: Any = None
    saved_slots: Any = None
    saved_mode: Any = None
    spans: list[tuple[int, int]] = field(default_factory=list)
    saved_descriptor: Any = None
    saved_runtime_mode: Any = None
    graphs: OrderedDict[Hashable, _CapturedCall] = field(default_factory=OrderedDict)
    capture_failures: set = field(default_factory=set)
    capture_failure_reasons: dict = field(default_factory=dict)
    capture_failure_eager: int = 0
    frame_zero_prepared: bool = True
    eager_calls: int = 0
    captures: int = 0
    replays: int = 0
    _fused_initial_embeds: torch.Tensor | None = field(default=None, init=False, repr=False)
    _unique_step_bindings: tuple[tuple[str, Any, torch.Tensor, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False
    )
    _slot_mapping_dict: dict[str, torch.Tensor] | None = field(default=None, init=False, repr=False)

    def select(self, frame: int) -> None:
        if not 0 <= frame < self.frames:
            raise IndexError(f"frame {frame} outside [0, {self.frames})")
        self.positions.copy_(self.step_positions[:, frame])
        bindings = self._unique_step_bindings
        if bindings is not None:
            for _, metadata, slots, seq_lens in bindings:
                metadata.slot_mapping.copy_(slots[:, frame])
                metadata.seq_lens.copy_(seq_lens[:, frame])
            return
        copied = set()
        for name, metadata in self.metadata.items():
            slots, seq_lens = self.layer_steps.get(name, (self.step_slots, self.step_seq_lens))
            buffers = (id(metadata.slot_mapping), id(metadata.seq_lens), id(slots), id(seq_lens))
            if buffers not in copied:
                metadata.slot_mapping.copy_(slots[:, frame])
                metadata.seq_lens.copy_(seq_lens[:, frame])
                copied.add(buffers)

    bind_frame = select

    def run_model(
        self,
        forward: Callable[[], Any],
        *,
        graph_key: Hashable = "forward",
        capture: bool = True,
        snapshot: Callable[[], Any] | None = None,
        restore: Callable[[Any], None] | None = None,
    ) -> Any:
        """Replay a raw, device-only forward over this object's persistent buffers.

        Host hooks, sampling and post-forward bookkeeping belong in the caller,
        outside this callback. The returned storage is overwritten by the next
        replay and must be cloned before retaining multiple frame outputs.
        """
        if not capture or self.inputs_embeds.device.type != "cuda":
            self.eager_calls += 1
            return forward()
        captured = self.graphs.get(graph_key)
        if captured is None:
            if snapshot is None or restore is None:
                raise RuntimeError("CUDA graph capture requires snapshot/restore of mutable state including KV slots")
            initial = snapshot()
            try:
                graph, output = capture_after_warmup(self.inputs_embeds.device, forward, restore, initial)
            finally:
                restore(initial)
            captured = self.graphs[graph_key] = _CapturedCall(graph, output, keepalive=(forward, snapshot, restore))
            self.captures += 1
        self.graphs.move_to_end(graph_key)
        if len(self.graphs) > 4:
            self.graphs.popitem(last=False)
        captured.graph.replay()
        captured.replays += 1
        self.replays += 1
        if captured.replays == 1 or captured.replays % 200 == 0:
            logger.info(
                "[kstep-cuda-graph] rows=%d frames=%d captures=%d replays=%d eager=%d",
                self.rows,
                self.frames,
                self.captures,
                self.replays,
                self.eager_calls,
            )
        return captured.output

    def _run_eager(self, forward_frames: Callable[[], _Result], repeats: int) -> _Result:
        self.eager_calls += repeats
        output = forward_frames()
        for _ in range(1, repeats):
            output = forward_frames()
        return output

    def run_fused(
        self,
        forward_frames: Callable[[], Any],
        *,
        state_key: Hashable,
        snapshot: Callable[[], Any],
        restore: Callable[[Any], None],
        generators: tuple = (),
        framewise: bool = False,
        capture_only: bool = False,
    ) -> Any:
        """Replay all K frames with device-only sampling and feedback.

        ``state_key`` must identify every captured state/output allocation and
        sampling branch. ``snapshot`` and ``restore`` must cover ALL mutable
        device state advanced by the callback (including RNG and EOS/history).
        They run outside capture; restore must copy into, not replace, storage.
        The callback binds metadata, updates embeddings and stores outputs
        without host reads or request-dictionary writes. With ``framewise``,
        capture one frame and replay it K times after one cache lookup.
        Capture-only calls never run eager fallback or expose unplayed output.
        """
        if self.frames < 1:
            raise ValueError("CUDA K-step frame count must be positive")
        repeats = self.frames if framewise else 1
        replay_frames = 1 if framewise else self.frames
        log_interval = 50 * repeats
        if self.inputs_embeds.device.type != "cuda":
            return None if capture_only else self._run_eager(forward_frames, repeats)
        key = ("fused", state_key)
        captured = self.graphs.get(key)
        if captured is None and key in self.capture_failures:
            if capture_only:
                return None
            self.capture_failure_eager += 1
            if self.capture_failure_eager == 1 or self.capture_failure_eager % 200 == 0:
                logger.info(
                    "[kstep-cuda-graph] capture-failure fallback rows=%d frames=%d step_frames=%d "
                    "failed_keys=%d eager_from_failure=%d eager=%d reason=%s",
                    self.rows,
                    replay_frames,
                    self.frames,
                    len(self.capture_failures),
                    self.capture_failure_eager,
                    self.eager_calls,
                    self.capture_failure_reasons.get(key, "unknown"),
                )
            return self._run_eager(forward_frames, repeats)
        if captured is None:
            capture_started = time.perf_counter()
            initial = snapshot()
            capture_error = None
            try:
                stream = torch.cuda.Stream(device=self.inputs_embeds.device)
                current = torch.cuda.current_stream(self.inputs_embeds.device)
                stream.wait_stream(current)
                try:
                    with torch.cuda.stream(stream):
                        forward_frames()
                finally:
                    current.wait_stream(stream)
            except Exception as exc:
                if capture_only:
                    raise
                capture_error = exc
            finally:
                restore(initial)
            if capture_error is None:
                try:
                    with _capture_gc_guard():
                        graph = torch.cuda.CUDAGraph()
                        for generator in generators:
                            if generator is not None:
                                graph.register_generator_state(generator)
                        stream.wait_stream(current)
                        with torch.cuda.stream(stream):
                            if self.graph_pool is not None:
                                graph.capture_begin(pool=self.graph_pool)
                            else:
                                graph.capture_begin()
                            try:
                                output = forward_frames()
                            finally:
                                graph.capture_end()
                        current.wait_stream(stream)
                except Exception as exc:
                    current.wait_stream(stream)
                    if capture_only:
                        raise
                    capture_error = exc
                finally:
                    restore(initial)
            if capture_error is not None:
                self.capture_failures.add(key)
                self.capture_failure_reasons[key] = f"{type(capture_error).__name__}: {capture_error}"
                logger.warning(
                    "[kstep-cuda-graph] capture failed rows=%d frames=%d step_frames=%d "
                    "(%s: %s); running eager frames for this shape",
                    self.rows,
                    replay_frames,
                    self.frames,
                    type(capture_error).__name__,
                    capture_error,
                )
                return self._run_eager(forward_frames, repeats)
            captured = self.graphs[key] = _CapturedCall(graph, output, keepalive=(forward_frames, snapshot, restore))
            self.captures += 1
            logger.info(
                "[kstep-cuda-graph] capture#%d rows=%d frames=%d step_frames=%d cost_ms=%.1f cached=%d key=%s",
                self.captures,
                self.rows,
                replay_frames,
                self.frames,
                (time.perf_counter() - capture_started) * 1e3,
                len(self.graphs),
                _key_fingerprint(state_key),
            )
        self.graphs.move_to_end(key)
        if len(self.graphs) > 4:
            _, dropped = self.graphs.popitem(last=False)
            logger.info(
                "[kstep-cuda-graph] evicted graph graph_replays=%d total_replays=%d cached=%d",
                dropped.replays,
                self.replays,
                len(self.graphs),
            )
        if capture_only:
            return None
        previous_replays = captured.replays
        for _ in range(repeats):
            captured.graph.replay()
        captured.replays += repeats
        self.replays += repeats
        if previous_replays == 0 or previous_replays // log_interval != captured.replays // log_interval:
            logger.info(
                "[kstep-cuda-graph] rows=%d frames=%d step_frames=%d captures=%d replays=%d eager=%d",
                self.rows,
                replay_frames,
                self.frames,
                self.captures,
                self.replays,
                self.eager_calls,
            )
        return captured.output

    def restore(self) -> None:
        context = self.context
        if context is None:
            return
        saved_metadata = self.saved_metadata
        saved_slots = self.saved_slots
        saved_mode = self.saved_mode
        saved_descriptor = self.saved_descriptor
        try:
            context.attn_metadata = saved_metadata
            context.slot_mapping = saved_slots
            context.cudagraph_runtime_mode = saved_mode
            if hasattr(context, "batch_descriptor"):
                context.batch_descriptor = saved_descriptor
        finally:
            self.context = None
            self.saved_metadata = None
            self.saved_slots = None
            self.saved_mode = None
            self.saved_descriptor = None
            self.saved_runtime_mode = None


def _sampling_owner(prepare: Any, model: Any) -> Any:
    """Object that actually owns prepare_cuda_kstep (the Talker, not its wrapper).

    The omni wrapper only re-exposes the Talker's bound method, so the sampling
    generators and sampling config live on the method's ``__self__``.
    """
    owner = getattr(prepare, "__self__", None)
    return owner if owner is not None else model


def _run_cuda_framewise_step(
    narrow: CUDANarrowStep,
    *,
    model: Any,
    owner: Any,
    workspace: Any,
    caches: dict[str, torch.Tensor] | None = None,
    state_key: Hashable,
    snapshot: Callable[[], Any],
    restore: Callable[[Any], None],
    capture_only: bool = False,
    exclude_storage_fields: frozenset[str] = frozenset(),
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Replay one frame K times with device-side frame selection and output IO."""
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.talker_frame_io import collect_frame, upload_frame

    mini = getattr(workspace, "_cuda_frame_view", None)
    if mini is None:
        mini = replace(
            workspace,
            uniforms=workspace.uniforms[:1].clone(),
            tokens=workspace.tokens[:1].clone(),
            emits=workspace.emits[:1].clone(),
            stops=workspace.stops[:1].clone(),
        )
        mini._replay_cursor = torch.zeros((), dtype=torch.long, device=narrow.inputs_embeds.device)
        mini._hidden_frames = narrow.inputs_embeds.new_empty(
            (narrow.rows, narrow.frames, narrow.inputs_embeds.shape[-1])
        )
        mini._stop_frames = narrow.inputs_embeds.new_empty((narrow.rows, narrow.frames, 2))
        workspace._cuda_frame_view = mini
    mini.exponential_noise = workspace.exponential_noise
    mini.rng_state = workspace.rng_state
    mini._native_prelude_eos = workspace._native_prelude_eos
    cursor = mini._replay_cursor
    cursor.zero_()

    def save_frame_state():
        return snapshot(), cursor.clone()

    def restore_frame_state(saved):
        restore(saved[0])
        cursor.copy_(saved[1])

    def forward_frame():
        binding = owner._cuda_kstep_binding
        owner._cuda_kstep_binding = (mini, *binding[1:])
        try:
            upload_frame(cursor, narrow)
            hidden = model.tts_model(
                input_ids=None,
                positions=narrow.positions,
                intermediate_tensors=None,
                inputs_embeds=narrow.inputs_embeds,
            )
            feedback, stop = model.cuda_kstep_frame(hidden, 0)
            narrow.inputs_embeds.copy_(feedback)
            collect_frame(cursor, hidden, stop, mini, workspace, mini._hidden_frames, mini._stop_frames)
            cursor.add_(1)
        finally:
            owner._cuda_kstep_binding = binding

    mini_storage_key = mini.storage_key(exclude=exclude_storage_fields)
    frame_key = ("device-frame", state_key, mini_storage_key)
    narrow.run_fused(
        forward_frame,
        state_key=frame_key,
        snapshot=save_frame_state,
        restore=restore_frame_state,
        framewise=True,
        capture_only=capture_only,
    )
    if capture_only:
        return None
    return mini._hidden_frames.reshape(-1, mini._hidden_frames.shape[-1]), mini._stop_frames


def run_cuda_fused_step(
    narrow: CUDANarrowStep,
    *,
    model: Any,
    model_kwargs: dict[str, Any],
    intermediate_tensors: Any,
    capture_only: bool = False,
) -> tuple[Any, torch.Tensor] | None:
    if capture_only and narrow.inputs_embeds.device.type != "cuda":
        return None
    if intermediate_tensors is not None:
        _decline("fused:model-interface:intermediate-tensors")
        return None
    # FULL cudagraph mode wraps the module in CUDAGraphWrapper (and friends),
    # which do not expose the Talker's k-step interfaces.
    unwrap = getattr(model, "unwrap", None)
    if callable(unwrap):
        model = unwrap()
    missing = [
        name
        for name in ("tts_model", "prepare_cuda_kstep", "cuda_kstep_frame", "commit_cuda_kstep")
        if not hasattr(model, name)
    ]
    if missing:
        _decline(f"fused:model-interface:missing={','.join(missing)}:type={type(model).__name__}")
        return None
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

    # The decline checks are pure interface validation over engine-lifetime
    # state; caching them keeps the launch path sub-millisecond. One data_ptr
    # probe guards against a KV-pool re-allocation.
    meta_key = tuple(narrow.metadata)
    # Re-read live KV bindings on the first real batch after startup.
    fast = None if capture_only else getattr(model, "_cuda_fused_step_cache", None)
    # fast tuple: (meta_key, probe_tensor, probe_ptr_at_build, caches, fingerprint)
    if (
        fast is not None
        and fast[0] == meta_key
        and getattr(narrow.context.no_compile_layers.get(meta_key[0]), "kv_cache", None) is fast[1]
        and fast[1].data_ptr() == fast[2]
    ):
        caches, cache_fingerprint = fast[3], fast[4]
    else:
        caches = {}
        for name in narrow.metadata:
            layer = narrow.context.no_compile_layers.get(name)
            if layer is None or getattr(layer, "attn_backend", None) is not FlashAttentionBackend:
                backend = getattr(layer, "attn_backend", None) if layer is not None else None
                _decline(f"fused:layer-interface:{name}:backend={type(backend).__name__}")
                return None
            cache = getattr(layer, "kv_cache", None)
            if not isinstance(cache, torch.Tensor) or cache.ndim != 4 or not cache.is_cuda:
                shape = tuple(cache.shape) if isinstance(cache, torch.Tensor) else None
                _decline(
                    f"fused:kv-layout:{name}:ndim={getattr(cache, 'ndim', None)}"
                    f":cuda={getattr(cache, 'is_cuda', None)}:shape={shape}"
                )
                return None
            caches[name] = cache
        cache_fingerprint = tuple(
            (name, cache.data_ptr(), tuple(cache.shape), cache.stride()) for name, cache in caches.items()
        )
        if not capture_only:
            probe = next(iter(caches.values()))
            model._cuda_fused_step_cache = (meta_key, probe, probe.data_ptr(), caches, cache_fingerprint)
    kwargs = dict(model_kwargs)
    kwargs["request_token_spans"] = [(row, row + 1) for row in range(narrow.rows)]
    prepare = getattr(model, "prepare_cuda_kstep", None)
    if not callable(prepare):
        _decline("fused:model-interface:no-prepare")
        return None
    workspace = prepare(narrow.inputs_embeds, narrow.frames, **kwargs)
    if workspace is None:
        _decline("fused:kstep-workspace")
        return None
    owner = _sampling_owner(prepare, model)
    transaction = FlashAttentionKVTransaction(caches, {name: slots for name, (slots, _) in narrow.layer_steps.items()})

    generators = tuple(g for g in getattr(owner, "_cuda_kstep_generators", ()) if g is not None)
    use_fused_nucleus = bool(
        getattr(owner, "_cuda_kstep_fused_nucleus", False) and getattr(workspace, "rng_state", None) is not None
    )
    framewise = bool(
        getattr(owner, "_cuda_kstep_rng_increment", 0)
        and (use_fused_nucleus or workspace.exponential_noise is not None)
        and not generators
        and torch.version.hip is None
    )
    exclude_storage_fields = frozenset(("exponential_noise",)) if use_fused_nucleus else frozenset()

    def snapshot():
        return (
            workspace.snapshot(),
            transaction.snapshot(first_frame_only=framewise),
            narrow.inputs_embeds.clone(),
            tuple(g.get_state() for g in generators),
        )

    def restore(saved):
        workspace.restore(saved[0])
        transaction.restore(saved[1])
        narrow.inputs_embeds.copy_(saved[2])
        for generator, state in zip(generators, saved[3]):
            generator.set_state(state)

    prelude_eos = getattr(workspace, "_native_prelude_eos", None)
    fused_prelude = (
        workspace.history.is_cuda and prelude_eos is not None and prelude_eos == getattr(owner, "_codec_eos_id", None)
    )
    state_key = (
        id(model),
        workspace.storage_key(exclude=exclude_storage_fields),
        tuple(id(g) for g in generators),
        (getattr(owner, "_codec_eos_id", None), fused_prelude, use_fused_nucleus),
        _normalize_kstep_sampling_key(
            getattr(owner, "_cuda_kstep_sampling", ()),
            fused_prelude=fused_prelude,
        ),
        cache_fingerprint,
    )
    if framewise:
        logger.info_once("[kstep-cuda-framewise] Replaying one frame graph with device-selected metadata/noise/output")
        out = _run_cuda_framewise_step(
            narrow,
            model=model,
            owner=owner,
            workspace=workspace,
            caches=caches,
            state_key=state_key,
            snapshot=snapshot,
            restore=restore,
            capture_only=capture_only,
            exclude_storage_fields=exclude_storage_fields,
        )
    else:
        initial = narrow._fused_initial_embeds
        if initial is None:
            initial = narrow.inputs_embeds.clone()
            narrow._fused_initial_embeds = initial
        else:
            initial.copy_(narrow.inputs_embeds)

        def forward_frames():
            narrow.inputs_embeds.copy_(initial)
            stops = []
            hidden_frames = []
            for frame in range(narrow.frames):
                narrow.select(frame)
                hidden = model.tts_model(
                    input_ids=None,
                    positions=narrow.positions,
                    intermediate_tensors=None,
                    inputs_embeds=narrow.inputs_embeds,
                )
                hidden_frames.append(hidden.clone())
                feedback, stop = model.cuda_kstep_frame(hidden, frame)
                narrow.inputs_embeds.copy_(feedback)
                stops.append(stop)
            return (
                torch.stack(hidden_frames, dim=1).reshape(-1, hidden.shape[-1]),
                torch.stack(stops, dim=1),
            )

        out = narrow.run_fused(
            forward_frames,
            state_key=(state_key, initial.data_ptr()),
            snapshot=snapshot,
            restore=restore,
            generators=generators,
            capture_only=capture_only,
        )
    if out is None:
        return None
    hidden, stops = out
    stops_copy = stops.clone()
    owner._cuda_kstep_precomputed_stops = stops_copy.reshape(-1, stops_copy.shape[-1])
    try:
        output = model.commit_cuda_kstep(hidden.clone())
    finally:
        owner._cuda_kstep_precomputed_stops = None
    return output, stops_copy


def begin_cuda_narrow_step(
    *,
    forward_context: Any,
    frames: int,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    spans: list[tuple[int, int]],
    graph_owner: Any = None,
) -> CUDANarrowStep | None:
    rows = len(spans)
    metadata = forward_context.attn_metadata
    if not rows or frames < 1 or not isinstance(metadata, dict) or positions.ndim != 1:
        _decline("layout")
        return None
    if spans != [(i * frames, (i + 1) * frames) for i in range(rows)]:
        _decline("nonuniform-spans")
        return None
    if inputs_embeds is None or positions.numel() < rows * frames or inputs_embeds.shape[0] < rows * frames:
        _decline("short-input")
        return None
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    if not metadata:
        _decline("attention-backend")
        return None
    source = next(iter(metadata.values()))
    all_aliased = True
    seen_ids: set[int] = set()
    for group, m in metadata.items():
        if m is not source:
            all_aliased = False
        mid = id(m)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        if not isinstance(m, FlashAttentionMetadata):
            _decline("attention-backend")
            return None
        if m.max_dcp_context_kv_len:
            _decline(f"attention-layout:dcp:{group}")
            return None
        if getattr(m, "mm_prefix_query_range_tensor", getattr(m, "mm_prefix_range_tensor", None)) is not None:
            _decline(f"attention-layout:mm-prefix:{group}")
            return None
        if m.rswa_prefix_lens is not None:
            _decline(f"attention-layout:rswa:{group}")
            return None
        if getattr(m, "use_cascade", False):
            _decline(f"attention-layout:cascade:{group}")
            return None
        if getattr(m, "local_attn_metadata", None) is not None:
            _decline(f"attention-layout:local:{group}")
            return None
        if not isinstance(m.causal, bool) or not m.causal:
            _decline(f"attention-layout:causal:{group}")
            return None
        if m.seq_lens.numel() < rows:
            _decline(f"attention-layout:seq-len:{group}")
            return None
        if m.slot_mapping.numel() < rows * frames:
            _decline(f"attention-layout:slots:{group}")
            return None
        if m.block_table.ndim != 2 or m.block_table.shape[0] < rows or not m.block_table.shape[1]:
            _decline(f"attention-layout:block-table:{group}")
            return None
    max_seq_len = _graph_seq_bound(source.max_seq_len)
    device = inputs_embeds.device
    replay_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    aliases: dict[str, int] | None = None
    key: tuple[Any, ...]
    if all_aliased:
        key = (
            rows,
            frames,
            device,
            replay_stream,
            inputs_embeds.dtype,
            tuple(inputs_embeds.shape[1:]),
            positions.dtype,
            max_seq_len,
            "aliased",
            tuple(metadata),
            tuple(source.block_table.shape[1:]),
            source.block_table.dtype,
            source.seq_lens.dtype,
            source.slot_mapping.dtype,
            source.max_num_splits,
            getattr(source, "common_prefix_len", 0),
        )
    else:
        groups: dict[int, int] = {}
        aliases = {name: groups.setdefault(id(m), len(groups)) for name, m in metadata.items()}
        key = (
            rows,
            frames,
            device,
            replay_stream,
            inputs_embeds.dtype,
            tuple(inputs_embeds.shape[1:]),
            positions.dtype,
            max_seq_len,
            tuple(
                (
                    name,
                    aliases[name],
                    tuple(m.block_table.shape[1:]),
                    m.block_table.dtype,
                    m.seq_lens.dtype,
                    m.slot_mapping.dtype,
                    m.max_num_splits,
                    _graph_seq_bound(m.max_seq_len),
                    getattr(m, "use_cascade", False),
                    getattr(m, "common_prefix_len", 0),
                    repr(getattr(m, "local_attn_metadata", None)),
                )
                for name, m in metadata.items()
            ),
        )
    owner = graph_owner if graph_owner is not None else forward_context
    cache = getattr(owner, "_talker_cuda_narrow_cache", None)
    if cache is None:
        cache = OrderedDict()
        owner._talker_cuda_narrow_cache = cache
    narrow = cache.get(key)
    if narrow is None:
        if aliases is None:
            aliases = dict.fromkeys(metadata, 0)
        narrow_metadata = {}
        group_metadata: dict[int, FlashAttentionMetadata] = {}
        query_start = torch.arange(rows + 1, dtype=torch.int32, device=positions.device)
        for name, original in metadata.items():
            group = aliases[name]
            if group in group_metadata:
                narrow_metadata[name] = group_metadata[group]
                continue
            item = copy.copy(original)
            item.num_actual_tokens = rows
            item.max_query_len = 1
            item.max_seq_len = _graph_seq_bound(original.max_seq_len)
            item.query_start_loc = query_start
            item.seq_lens = torch.empty_like(original.seq_lens[:rows])
            item.slot_mapping = torch.empty_like(original.slot_mapping[:rows])
            item.block_table = torch.empty_like(original.block_table[:rows], memory_format=torch.contiguous_format)
            item.num_decode_reqs = rows
            item.num_decode_tokens = rows
            item.num_prefill_reqs = item.num_prefill_tokens = 0
            item.scheduler_metadata = None
            narrow_metadata[name] = group_metadata[group] = item
        graph_pool = None
        if replay_stream is not None:
            # Only serialized replays may share scratch. Inputs, workspaces
            # and frame outputs all live outside the capture pool.
            pools = getattr(owner, "_talker_cuda_graph_pools", None)
            if pools is None:
                pools = owner._talker_cuda_graph_pools = {}
            pool_key = (device, replay_stream)
            if pool_key not in pools:
                pools[pool_key] = torch.cuda.graph_pool_handle()
            graph_pool = pools[pool_key]
        narrow = CUDANarrowStep(
            rows=rows,
            frames=frames,
            inputs_embeds=torch.empty_like(inputs_embeds[:rows], memory_format=torch.contiguous_format),
            positions=torch.empty_like(positions[:rows]),
            step_slots=torch.empty_like(source.slot_mapping[: rows * frames].reshape(rows, frames)),
            step_positions=torch.empty_like(positions[: rows * frames].reshape(rows, frames)),
            step_seq_lens=torch.empty((rows, frames), dtype=source.seq_lens.dtype, device=positions.device),
            metadata=narrow_metadata,
            graph_pool=graph_pool,
            spans=[(i, i + 1) for i in range(rows)],
        )
        group_steps = {0: (narrow.step_slots, narrow.step_seq_lens)}
        for name, original in metadata.items():
            group = aliases[name]
            if group not in group_steps:
                group_steps[group] = (
                    torch.empty_like(original.slot_mapping[: rows * frames].reshape(rows, frames)),
                    torch.empty((rows, frames), dtype=original.seq_lens.dtype, device=original.seq_lens.device),
                )
            narrow.layer_steps[name] = group_steps[group]
        seen_bind_items: set[int] = set()
        unique_bindings: list[tuple[str, Any, torch.Tensor, torch.Tensor]] = []
        for name, item in narrow.metadata.items():
            item_id = id(item)
            if item_id in seen_bind_items:
                continue
            seen_bind_items.add(item_id)
            slots, seq_lens = narrow.layer_steps[name]
            unique_bindings.append((name, item, slots, seq_lens))
        narrow._unique_step_bindings = tuple(unique_bindings)
        narrow._slot_mapping_dict = {name: item.slot_mapping for name, item in narrow.metadata.items()}
        if len(cache) >= _MAX_NARROW_CACHE_ENTRIES:
            # Drop a bucket that captured nothing first: evicting one that owns
            # graphs makes the next step of that shape re-capture silently.
            # Evict BEFORE inserting ``narrow`` (whose ``graphs`` is still empty)
            # so a freshly created bucket never evicts itself.
            victim = next((name for name, item in cache.items() if not item.graphs), None)
            if victim is None:
                victim = next(iter(cache))
                logger.info(
                    "[kstep-cuda-narrow] evicting bucket with captures=%d replays=%d",
                    cache[victim].captures,
                    cache[victim].replays,
                )
            # Captured callbacks hold the bucket itself alive.
            cache.pop(victim).graphs.clear()
        cache[key] = narrow
    else:
        cache.move_to_end(key)
    if narrow.context is not None:
        raise RuntimeError("CUDA narrow step must be restored before reusing its buffers")
    narrow.context = forward_context
    narrow.saved_metadata = metadata
    narrow.saved_slots = forward_context.slot_mapping
    narrow.saved_mode = forward_context.cudagraph_runtime_mode
    narrow.saved_descriptor = getattr(forward_context, "batch_descriptor", None)
    narrow.saved_runtime_mode = narrow.saved_mode
    try:
        narrow.step_positions.copy_(positions[: rows * frames].reshape(rows, frames))
        seq_offsets_cache = getattr(narrow, "_seq_offsets_cache", None)
        if seq_offsets_cache is None:
            seq_offsets_cache = {}
            narrow._seq_offsets_cache = seq_offsets_cache  # type: ignore[union-attr]
        bindings = narrow._unique_step_bindings
        if bindings is not None:
            for name, item, slots, seq_lens in bindings:
                original = metadata[name]
                slots.copy_(original.slot_mapping[: rows * frames].reshape(rows, frames))
                off_key = (seq_lens.dtype, seq_lens.device)
                seq_offsets = seq_offsets_cache.get(off_key)
                if seq_offsets is None:
                    seq_offsets = seq_offsets_cache[off_key] = torch.arange(
                        1 - frames, 1, dtype=seq_lens.dtype, device=seq_lens.device
                    )
                torch.add(original.seq_lens[:rows, None], seq_offsets, out=seq_lens)
                item.block_table.copy_(original.block_table[:rows])
        narrow.inputs_embeds.copy_(inputs_embeds[::frames][:rows])
        narrow.select(0)
        forward_context.attn_metadata = narrow.metadata
        forward_context.slot_mapping = narrow._slot_mapping_dict
        forward_context.cudagraph_runtime_mode = CUDAGraphMode.NONE
    except BaseException:
        narrow.restore()
        raise
    NARROW_STATS["engaged"] = NARROW_STATS.get("engaged", 0) + 1
    if NARROW_STATS["engaged"] == 1:
        logger.info(
            "[kstep-cuda-narrow] engaged rows=%d frames=%d device=%s; graph_replays=%d",
            rows,
            frames,
            inputs_embeds.device,
            narrow.replays,
        )
    return narrow


@contextmanager
def _precapture_request_state(owner: Any) -> Iterator[None]:
    """Isolate dummy request bindings while retaining fixed-address graph storage."""
    temporary = (
        "_request_audio_states",
        "_request_generators",
        "_cuda_kstep_workspaces",
        "_cuda_kstep_generator_cache",
        "_cuda_kstep_request_bank",
        "_cuda_kstep_binding",
        "_cuda_kstep_bank_indices",
        "_cuda_kstep_sampling",
        "_cuda_kstep_rng_increment",
        "_cuda_kstep_fused_nucleus",
        "_cuda_kstep_request_generators",
        "_cuda_kstep_generators",
        "_cuda_kstep_rng_bindings",
        "_cuda_kstep_rng_offsets",
        "_cuda_kstep_native_valid_counts",
        "_native_backbone_graphs",
    )
    missing = object()
    saved = {name: getattr(owner, name, missing) for name in temporary}
    stats = NARROW_STATS.copy()
    try:
        owner._request_audio_states = {}
        owner._request_generators = {}
        owner._cuda_kstep_workspaces = {}
        owner._cuda_kstep_generator_cache = {}
        owner._cuda_kstep_request_bank = None
        owner._cuda_kstep_rng_bindings = {}
        owner._native_backbone_graphs = None
        yield
        for workspace in owner._cuda_kstep_workspaces.values():
            workspace._bound_parameters = ()
        # Publish scratch storage only after the entire sweep succeeds.
        for name in ("_cuda_kstep_workspaces", "_cuda_kstep_generator_cache"):
            previous: Any = saved.pop(name)
            if previous is not missing:
                previous.update(getattr(owner, name))
                setattr(owner, name, previous)
    finally:
        for name, value in saved.items():
            if value is not missing:
                setattr(owner, name, value)
            elif hasattr(owner, name):
                delattr(owner, name)
        NARROW_STATS.clear()
        NARROW_STATS.update(stats)


@torch.inference_mode()
def precapture_talker_kstep_graphs(runner: Any, *, max_rows: int | None = None) -> int:
    """Pre-capture Talker K-step device-frame CUDA graphs at startup for widths 1..max_rows.

    Only run on an idle runner before its first narrow step. Return the
    number of cached graphs, or zero on skip or rollback to lazy capture.
    """
    frames = int(getattr(runner, "_kstep_frames", 0) or 0)
    if frames <= 1 or runner.device.type != "cuda" or torch.version.hip is not None:
        return 0
    config = getattr(getattr(runner, "vllm_config", None), "model_config", None)
    if getattr(config, "enforce_eager", False) or not getattr(runner, "kv_caches", None):
        return 0
    if getattr(runner, "_talker_cuda_narrow_cache", None) or getattr(runner, "pcp_manager", None) is not None:
        return 0

    model = runner.model
    unwrap = getattr(model, "unwrap", None)
    unwrapped = unwrap() if callable(unwrap) else model
    prepare = getattr(unwrapped, "prepare_cuda_kstep", None)
    if not callable(prepare):
        return 0
    owner = _sampling_owner(prepare, unwrapped)
    if getattr(owner, "_enforce_eager", False):
        return 0
    if getattr(getattr(owner, "config", None), "duplex_talker_nonterminal_graph", False) is not True:
        return 0
    # Avoid pushing colocated single-GPU deployments (e.g. 4.5 CI with low
    # Stage-1 gpu_memory_utilization) past the shared VRAM budget at startup.
    cache_cfg = getattr(getattr(runner, "vllm_config", None), "cache_config", None)
    gpu_util = getattr(cache_cfg, "gpu_memory_utilization", None)
    if isinstance(gpu_util, (int, float)) and gpu_util < 0.20:
        return 0

    if (
        getattr(owner, "_cuda_kstep_pending", None) is not None
        or getattr(owner, "_cuda_kstep_binding", None) is not None
        or getattr(owner, "_request_audio_states", None)
    ):
        return 0

    max_model_len = int(getattr(runner, "max_model_len", 0) or 0)
    kv_config = getattr(runner, "kv_cache_config", None)
    num_blocks = getattr(kv_config, "num_blocks", 0)
    if getattr(runner, "extensible_kv_cache", None) is not None:
        num_blocks = runner.extensible_kv_cache.num_committed_blocks
    if max_model_len < frames or int(num_blocks or 0) < 1:
        return 0
    limit = min(runner.max_num_reqs, runner.max_num_tokens // frames, 32)
    if max_rows is not None:
        limit = min(limit, int(max_rows))
    if limit <= 0:
        return 0

    try:
        with torch.accelerator.device_index(runner.device.index), _precapture_request_state(owner):
            try:
                return _capture_talker_widths(runner, owner, frames, limit)
            finally:
                runner.block_tables.get_dummy_block_tables(0)
    except Exception:
        # Release partial graphs (including callback cycles) before lazy
        # capture, particularly if startup exhausted the memory budget.
        cache = getattr(runner, "_talker_cuda_narrow_cache", None)
        if cache:
            for narrow in cache.values():
                narrow.graphs.clear()
            cache.clear()
        logger.warning("Talker K-step startup precapture aborted, using lazy capture", exc_info=True)
        return 0


def _capture_talker_widths(runner: Any, owner: Any, frames: int, limit: int) -> int:
    """Capture the common homogeneous sampling profiles on dummy FlashAttention metadata."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

    warmup = getattr(owner, "warmup_kstep_sampling_kernels", None)
    if callable(warmup):
        warmup(
            runner.device,
            dtype=runner.dtype,
            frames=frames,
            max_rows=limit,
            vocab_size=getattr(runner, "vocab_size", None),
        )

    emb_code = getattr(owner, "emb_code", None)
    hidden_size = (
        int(emb_code[0].embedding_dim)
        if emb_code is not None and len(emb_code) > 0 and hasattr(emb_code[0], "embedding_dim")
        else int(getattr(owner, "_hidden_size", 0) or runner.model_config.get_hidden_size())
    )

    # FlashAttention takes its launch bound from the CPU upper bound.
    # Keep actual lengths short, block IDs zero and KV writes padded.
    seq_bounds = [frames]
    if frames <= 512 < runner.max_model_len:
        seq_bounds.append(513)

    default_temp = float(getattr(owner, "_codec_temperature", 0.8))
    default_top_k = int(getattr(owner, "_codec_top_k", 0))
    default_top_p = float(getattr(owner, "_codec_top_p", 1.0))
    default_rep_pen = float(getattr(owner, "_codec_repetition_penalty", 1.0))
    default_min_tokens = int(getattr(owner, "_codec_min_tokens", 0))
    default_max_tokens = max(int(getattr(owner, "_codec_max_tokens", 2048)), frames + 2)

    candidate_profiles: list[tuple[float, int, float]] = [(default_temp, default_top_k, default_top_p)]
    if default_temp > 0.0:
        # Also cover the standard unfiltered stochastic profile (top_k=-1/0,
        # top_p=1.0) used by vLLM default SamplingParams and duplex deploy YAMLs.
        candidate_profiles.append((default_temp, 0, 1.0))
    deploy_defaults = getattr(getattr(runner, "vllm_config", None), "model_config", None)
    deploy_sp = getattr(deploy_defaults, "default_sampling_params", None)
    if isinstance(deploy_sp, dict):
        deploy_sp = {key: value for key, value in deploy_sp.items() if value is not None}
        candidate_profiles.append(
            (
                float(deploy_sp.get("temperature", default_temp)),
                int(deploy_sp.get("top_k", default_top_k)),
                float(deploy_sp.get("top_p", default_top_p)),
            )
        )
    profiles: list[tuple[float, int, float]] = []
    seen_profile_keys: set[Any] = set()
    for cand in candidate_profiles:
        cand_key = _normalize_kstep_sampling_key(((*cand, ()),), fused_prelude=True)
        if cand_key not in seen_profile_keys:
            seen_profile_keys.add(cand_key)
            profiles.append(cand)

    started = time.perf_counter()
    captured_count = 0
    inputs_buf = torch.zeros((limit * frames, hidden_size), dtype=runner.dtype, device=runner.device)
    for seq_bound in seq_bounds:
        for rows in range(1, limit + 1):
            num_tokens = rows * frames
            input_batch = runner._make_dummy_input_batch(rows, num_tokens, max_query_len=frames, is_padding=True)
            input_batch.seq_lens_cpu_upper_bound[:rows].fill_(seq_bound)
            block_tables, slot_mappings = runner.prepare_dummy_attn(input_batch, False)
            slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, runner.kv_cache_config)
            attn_metadata = runner.model_state.prepare_attn(
                input_batch,
                CUDAGraphMode.NONE,
                block_tables,
                slot_mappings,
                runner.attn_groups,
                runner.kv_cache_config,
                for_capture=False,
            )
            spans = [(i * frames, (i + 1) * frames) for i in range(rows)]
            inputs_embeds = inputs_buf[:num_tokens]
            positions = input_batch.positions[:num_tokens]
            for p_idx, (temp, top_k, top_p) in enumerate(profiles):
                infos = [
                    {
                        "req_id": f"__precapture_kstep_{p_idx}_{i}",
                        "native_duplex": True,
                        "duplex": {"epoch": 0, "turn_id": 0},
                        "meta": {"unit_aligned": True},
                        "audio_state": {
                            "step": 1,
                            "min_tokens": default_min_tokens,
                            "max_tokens": default_max_tokens,
                            "codec_temperature": temp,
                            "codec_top_k": top_k,
                            "codec_top_p": top_p,
                            "codec_repetition_penalty": default_rep_pen,
                        },
                    }
                    for i in range(rows)
                ]
                with runner._forward_context(
                    attn_metadata,
                    runner.vllm_config,
                    num_tokens=num_tokens,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    slot_mapping=slot_mappings_by_layer,
                ):
                    narrow = begin_cuda_narrow_step(
                        forward_context=get_forward_context(),
                        frames=frames,
                        positions=positions,
                        inputs_embeds=inputs_embeds,
                        spans=spans,
                        graph_owner=runner,
                    )
                    if narrow is None:
                        continue
                    before = narrow.captures
                    try:
                        run_cuda_fused_step(
                            narrow,
                            model=runner.model,
                            model_kwargs={
                                "model_intermediate_buffer": infos,
                                "request_sample_eligible": [True] * rows,
                            },
                            intermediate_tensors=None,
                            capture_only=True,
                        )
                    finally:
                        narrow.restore()
                    if narrow.captures > before:
                        captured_count += narrow.captures - before
    if captured_count:
        logger.info(
            "[kstep-cuda-graph] precaptured %d Talker K-step graphs (rows=1..%d, frames=%d, profiles=%d) in %.2fs",
            captured_count,
            limit,
            frames,
            len(profiles),
            time.perf_counter() - started,
        )
    prewarm_host = getattr(owner, "prewarm_cuda_host_buffers", None)
    if callable(prewarm_host):
        try:
            prewarm_host(runner.device, max_rows=limit, frames=frames)
        except Exception:
            logger.warning("Talker pinned host buffer prewarm skipped", exc_info=True)
    return captured_count
