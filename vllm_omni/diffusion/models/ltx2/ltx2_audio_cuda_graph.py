# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Runtime-owned CUDA Graph replay for the LTX2 audio Transformer."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch._dynamo.exc import BackendCompilerFailed
from vllm.distributed.parallel_state import get_tp_group, graph_capture, model_parallel_is_initialized
from vllm.logger import init_logger
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture

from .ltx2_audio_transformer import LTX2AudioStaticConditioning

logger = init_logger(__name__)


@dataclass(frozen=True)
class LTX2AudioCUDAGraphConfig:
    """Model-local configuration parsed from ``additional_config``."""

    enabled: bool = False
    max_entries: int = 4

    @classmethod
    def from_additional_config(cls, additional_config: Mapping[str, Any] | None) -> LTX2AudioCUDAGraphConfig:
        if additional_config is None:
            return cls()
        if not isinstance(additional_config, Mapping):
            raise TypeError("additional_config must be a mapping or None")

        if "ltx2_audio_cuda_graph" not in additional_config:
            return cls()
        raw = additional_config["ltx2_audio_cuda_graph"]
        if not isinstance(raw, Mapping):
            raise TypeError("additional_config.ltx2_audio_cuda_graph must be a mapping")

        unknown = set(raw) - {"enabled", "max_entries"}
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise ValueError(f"Unknown LTX2 audio CUDA Graph option(s): {names}")

        enabled = raw.get("enabled", False)
        max_entries = raw.get("max_entries", 4)
        if type(enabled) is not bool:
            raise TypeError("additional_config.ltx2_audio_cuda_graph.enabled must be a bool")
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("additional_config.ltx2_audio_cuda_graph.max_entries must be a positive integer")
        return cls(enabled=enabled, max_entries=max_entries)


@dataclass(frozen=True)
class LTX2AudioGraphKey:
    """Structural fields that determine buffers and Python control flow."""

    hidden_shape: tuple[int, ...]
    context_shape: tuple[int, ...]
    rotary_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None
    has_audio_attention_mask: bool
    has_perturbation_mask: bool
    stg_blocks: tuple[int, ...] | None


@dataclass
class LTX2AudioGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_hidden_states: torch.Tensor
    static_context: torch.Tensor
    static_timestep: torch.Tensor
    static_sigma: torch.Tensor
    static_coords: torch.Tensor | None
    static_rotary_cos: torch.Tensor | None
    static_rotary_sin: torch.Tensor | None
    static_attention_mask: torch.Tensor | None
    static_perturbation_mask: torch.Tensor | None
    static_output: torch.Tensor
    request_generation: int | None = None


def make_ltx2_audio_graph_key(
    hidden_states: torch.Tensor,
    context: torch.Tensor,
    audio_attention_mask: torch.Tensor | None,
    perturbation_mask: torch.Tensor | None,
    stg_blocks: Sequence[int] | None,
    static_conditioning: LTX2AudioStaticConditioning | None = None,
    hidden_batch_repeats: int = 1,
) -> LTX2AudioGraphKey:
    blocks = None if stg_blocks is None else tuple(sorted(set(int(block) for block in stg_blocks)))
    rotary_shapes = (
        None if static_conditioning is None else tuple(tuple(value.shape) for value in static_conditioning.rotary_emb)
    )
    return LTX2AudioGraphKey(
        hidden_shape=(hidden_states.shape[0] * hidden_batch_repeats, *hidden_states.shape[1:]),
        context_shape=tuple(
            context.shape if static_conditioning is None else static_conditioning.encoder_hidden_states.shape
        ),
        rotary_shapes=rotary_shapes,
        has_audio_attention_mask=audio_attention_mask is not None,
        has_perturbation_mask=perturbation_mask is not None,
        stg_blocks=blocks,
    )


def _static_copy(value: torch.Tensor) -> torch.Tensor:
    static = torch.empty_like(value, memory_format=torch.contiguous_format)
    static.copy_(value)
    return static


def _copy_repeated_batch_(destination: torch.Tensor, source: torch.Tensor, repeats: int) -> None:
    if repeats == 1:
        destination.copy_(source)
        return
    destination.unflatten(0, (repeats, source.shape[0])).copy_(source.unsqueeze(0))


@contextmanager
def _capture_stream_context(device: torch.device):
    """Enter vLLM's distributed capture stream, or a private stream standalone."""
    caller_stream = torch.cuda.current_stream(device)
    if model_parallel_is_initialized():
        capture_stream = None
        try:
            with graph_capture(device=device) as capture_context:
                capture_stream = capture_context.stream
                yield capture_stream, caller_stream
        finally:
            if capture_stream is not None:
                caller_stream.wait_stream(capture_stream)
        return
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller_stream)
    try:
        with torch.cuda.stream(stream):
            yield stream, caller_stream
    finally:
        caller_stream.wait_stream(stream)


def _has_tensor_metadata(
    value: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...] | None = None,
) -> bool:
    """Check CUDA Graph input metadata without constraining source strides."""
    return value.device == device and value.dtype == dtype and (shape is None or tuple(value.shape) == shape)


def _same_tensor_metadata(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.layout == right.layout
    )


class LTX2AudioCUDAGraphRunner:
    """Capture and replay complete LTX2 audio Transformer forwards.

    A runner is owned by one diffusion worker and is accessed serially by that
    worker. Captures share one runner-owned graph pool. PyTorch frees a pool
    once its last graph is destroyed, so a fresh handle is taken whenever no
    cached graph holds the current one.
    Replay returns the graph's static output. Downstream consumers must enqueue
    their work on the same CUDA stream before the next replay overwrites it.
    Concurrent calls are unsupported because entries reuse mutable buffers.
    """

    def __init__(
        self,
        transformer: Any,
        *,
        max_graphs: int = 4,
        device: torch.device | str | None = None,
    ) -> None:
        if type(max_graphs) is not int or max_graphs < 1:
            raise ValueError("max_graphs must be a positive integer")
        self.transformer = transformer
        self.restore_eager: Callable[[], None] | None = None
        self.max_graphs = max_graphs
        if device is None:
            try:
                device = next(transformer.parameters()).device
            except (AttributeError, StopIteration):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self._cache: OrderedDict[LTX2AudioGraphKey, LTX2AudioGraphEntry] = OrderedDict()
        self._failed_keys: OrderedDict[LTX2AudioGraphKey, None] = OrderedDict()
        self._graph_pool: Any | None = None
        # In-memory observability counters for CUDA Graph usage and eager fallbacks.
        self._stats = {
            "calls": 0,
            "hits": 0,
            "captures": 0,
            "capture_failures": 0,
            "evictions": 0,
            "eager": 0,
            "eager_incompatible_inputs": 0,
            "eager_active_capture": 0,
            "eager_previous_capture_failure": 0,
            "eager_capture_failure": 0,
        }
        self.last_call_info: dict[str, Any] = {}
        self.last_request_stats: dict[str, int] = {}
        self._request_generation = 0
        self._active_request_generation: int | None = None

    def stats_snapshot(self) -> dict[str, int]:
        return {
            **self._stats,
            "cache_size": len(self._cache),
            "failed_key_count": len(self._failed_keys),
            "max_graphs": self.max_graphs,
        }

    def record_request_stats(self, before: Mapping[str, int]) -> dict[str, int]:
        """Record counter deltas for one completed request without synchronizing."""
        current = self.stats_snapshot()
        self.last_request_stats = {
            **{name: current[name] - before.get(name, 0) for name in self._stats},
            "cache_size": current["cache_size"],
            "failed_key_count": current["failed_key_count"],
            "max_graphs": current["max_graphs"],
        }
        return dict(self.last_request_stats)

    @contextmanager
    def request_scope(self):
        """Mark request-invariant graph inputs so replay can elide their copies."""
        if self._active_request_generation is not None:
            raise RuntimeError("LTX2 audio CUDA Graph request scopes cannot be nested")
        before = self.stats_snapshot()
        self._request_generation += 1
        self._active_request_generation = self._request_generation
        try:
            yield
        finally:
            self.record_request_stats(before)
            self._active_request_generation = None

    @staticmethod
    def _canonical_blocks(stg_blocks: Sequence[int] | None) -> tuple[int, ...] | None:
        return None if stg_blocks is None else tuple(sorted(set(int(block) for block in stg_blocks)))

    def _inputs_are_compatible(
        self,
        *,
        hidden_states: torch.Tensor,
        context: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        coords: torch.Tensor | None,
        rotary_cos: torch.Tensor | None,
        rotary_sin: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        perturbation_mask: torch.Tensor | None,
        hidden_batch_repeats: int = 1,
    ) -> bool:
        expected_device = self.device
        if expected_device.type != "cuda" or not torch.cuda.is_available():
            return False
        if expected_device.index is None:
            expected_device = torch.device("cuda", torch.accelerator.current_device_index())

        if hidden_states.ndim != 3 or not _has_tensor_metadata(
            hidden_states,
            device=expected_device,
            dtype=torch.bfloat16,
        ):
            return False

        if type(hidden_batch_repeats) is not int or hidden_batch_repeats < 1:
            return False
        source_batch, audio_tokens, _ = hidden_states.shape
        batch = source_batch * hidden_batch_repeats
        if context.ndim != 3 or context.shape[0] != batch:
            return False

        required_inputs = [
            (context, torch.bfloat16, None),
            (timestep, torch.float32, (batch, audio_tokens)),
            (sigma, torch.float32, (batch,)),
        ]
        if coords is None:
            if rotary_cos is None or rotary_sin is None:
                return False
            required_inputs.extend(
                [
                    (rotary_cos, torch.bfloat16, None),
                    (rotary_sin, torch.bfloat16, None),
                ]
            )
        else:
            if rotary_cos is not None or rotary_sin is not None:
                return False
            required_inputs.append((coords, torch.float32, (batch, 1, audio_tokens, 2)))
        if not all(
            _has_tensor_metadata(value, device=expected_device, dtype=dtype, shape=shape)
            for value, dtype, shape in required_inputs
        ):
            return False

        if attention_mask is not None and not _has_tensor_metadata(
            attention_mask,
            device=expected_device,
            dtype=torch.bool,
            shape=(batch, audio_tokens),
        ):
            return False

        return perturbation_mask is None or _has_tensor_metadata(
            perturbation_mask,
            device=expected_device,
            dtype=torch.bfloat16,
            shape=(batch, 1, 1),
        )

    @staticmethod
    def _entry_matches(
        entry: LTX2AudioGraphEntry,
        *,
        hidden_states: torch.Tensor,
        context: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        coords: torch.Tensor | None,
        rotary_cos: torch.Tensor | None,
        rotary_sin: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        perturbation_mask: torch.Tensor | None,
        hidden_batch_repeats: int = 1,
    ) -> bool:
        expected_hidden_shape = (hidden_states.shape[0] * hidden_batch_repeats, *hidden_states.shape[1:])
        if not _has_tensor_metadata(
            entry.static_hidden_states,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            shape=expected_hidden_shape,
        ):
            return False
        pairs = (
            (entry.static_context, context),
            (entry.static_timestep, timestep),
            (entry.static_sigma, sigma),
            (entry.static_coords, coords),
            (entry.static_rotary_cos, rotary_cos),
            (entry.static_rotary_sin, rotary_sin),
            (entry.static_attention_mask, attention_mask),
            (entry.static_perturbation_mask, perturbation_mask),
        )
        for static, current in pairs:
            if static is None or current is None:
                if static is not current:
                    return False
                continue
            if not _same_tensor_metadata(static, current):
                return False
        return True

    def _call_transformer(
        self,
        *,
        hidden_states: torch.Tensor,
        context: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        coords: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        perturbation_mask: torch.Tensor | None,
        stg_blocks: tuple[int, ...] | None,
        rotary_cos: torch.Tensor | None = None,
        rotary_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention_kwargs: dict[str, Any] = {}
        if perturbation_mask is not None:
            attention_kwargs["ltx_perturbation_kwargs"] = {
                "audio_self_attention_mask": perturbation_mask,
                "audio_self_attention_blocks": stg_blocks,
            }
        transformer_kwargs: dict[str, Any] = {}
        if rotary_cos is not None and rotary_sin is not None:
            transformer_kwargs["audio_static_conditioning"] = LTX2AudioStaticConditioning(
                encoder_hidden_states=context,
                rotary_emb=(rotary_cos, rotary_sin),
            )
        return self.transformer(
            audio_hidden_states=hidden_states,
            audio_encoder_hidden_states=context,
            audio_timestep=timestep,
            audio_sigma=sigma,
            audio_coords=coords,
            audio_attention_mask=attention_mask,
            attention_kwargs=attention_kwargs,
            **transformer_kwargs,
        )

    def _recover_compile_failure(self, error: Exception) -> bool:
        """Restore original forwards once when a lazy compilation fails."""
        if not isinstance(error, BackendCompilerFailed) or self.restore_eager is None:
            return False
        self.restore_eager()
        self.restore_eager = None
        logger.warning("LTX2 audio lazy compilation failed; restored eager Transformer forwards: %s", error)
        return True

    def _eager_forward(self, reason: str, *, hidden_batch_repeats: int = 1, **kwargs: Any) -> torch.Tensor:
        self._stats["eager"] += 1
        reason_counter = f"eager_{reason}"
        if reason_counter in self._stats:
            self._stats[reason_counter] += 1
        if hidden_batch_repeats != 1:
            hidden_states = kwargs["hidden_states"]
            kwargs["hidden_states"] = hidden_states.repeat((hidden_batch_repeats,) + (1,) * (hidden_states.ndim - 1))
        try:
            return self._call_transformer(**kwargs)
        except BackendCompilerFailed as exc:
            if not self._recover_compile_failure(exc):
                raise
            return self._call_transformer(**kwargs)

    def _capture(self, *, hidden_batch_repeats: int = 1, **inputs: Any) -> tuple[LTX2AudioGraphEntry, torch.Tensor]:
        static_inputs = {
            name: (
                _static_copy(value)
                if isinstance(value, torch.Tensor) and not (name == "hidden_states" and hidden_batch_repeats != 1)
                else value
            )
            for name, value in inputs.items()
        }
        hidden_states = inputs["hidden_states"]
        if hidden_batch_repeats != 1:
            static_hidden_states = torch.empty(
                (hidden_states.shape[0] * hidden_batch_repeats, *hidden_states.shape[1:]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            _copy_repeated_batch_(static_hidden_states, hidden_states, hidden_batch_repeats)
            static_inputs["hidden_states"] = static_hidden_states
        if self._graph_pool is None or not self._cache:
            self._graph_pool = torch.cuda.graph_pool_handle()
        with torch.no_grad(), _capture_stream_context(self.device) as (capture_stream, caller_stream):
            # Warm up lazy attention, compiled kernels, and NCCL state on the
            # same distributed capture stream before capture begins.
            initial_output = self._call_transformer(**static_inputs)
            if initial_output.is_cuda:
                initial_output.record_stream(caller_stream)
            graph = torch.cuda.CUDAGraph()
            # torch.cuda.graph waits for pending warmup work before capture.
            with (
                freeze_gc_for_cudagraph_capture(),
                torch.cuda.graph(
                    graph,
                    pool=self._graph_pool,
                    stream=capture_stream,
                    # This controls capture-time error detection only; it does not
                    # bind the resulting graph to the capturing Python thread.
                    capture_error_mode="thread_local",
                ),
            ):
                static_output = self._call_transformer(**static_inputs)
        return (
            LTX2AudioGraphEntry(
                graph=graph,
                static_hidden_states=static_inputs["hidden_states"],
                static_context=static_inputs["context"],
                static_timestep=static_inputs["timestep"],
                static_sigma=static_inputs["sigma"],
                static_coords=static_inputs["coords"],
                static_rotary_cos=static_inputs["rotary_cos"],
                static_rotary_sin=static_inputs["rotary_sin"],
                static_attention_mask=static_inputs["attention_mask"],
                static_perturbation_mask=static_inputs["perturbation_mask"],
                static_output=static_output,
            ),
            initial_output,
        )

    @staticmethod
    def _synchronize_capture_result(key: LTX2AudioGraphKey, capture_error: Exception | None) -> None:
        """Keep capture success and failed-key state aligned across TP ranks."""
        if not dist.is_available() or not dist.is_initialized():
            if capture_error is not None:
                raise capture_error
            return

        tp_group = get_tp_group()
        if tp_group.world_size == 1:
            if capture_error is not None:
                raise capture_error
            return

        local_status = (key, None if capture_error is None else f"{type(capture_error).__name__}: {capture_error}")
        rank_statuses: list[tuple[LTX2AudioGraphKey, str | None] | None] = [None] * tp_group.world_size
        dist.all_gather_object(rank_statuses, local_status, group=tp_group.cpu_group)

        rank_keys = [status[0] for status in rank_statuses if status is not None]
        if any(rank_key != key for rank_key in rank_keys):
            raise RuntimeError(f"LTX2 audio CUDA Graph keys differ across TP ranks: {rank_keys}")

        failures = [f"rank {rank}: {status[1]}" for rank, status in enumerate(rank_statuses) if status and status[1]]
        if failures:
            if capture_error is not None:
                raise capture_error
            raise RuntimeError("LTX2 audio CUDA Graph capture failed on " + "; ".join(failures))

    def _copy_and_replay(
        self,
        entry: LTX2AudioGraphEntry,
        *,
        hidden_states: torch.Tensor,
        context: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        coords: torch.Tensor | None,
        rotary_cos: torch.Tensor | None,
        rotary_sin: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        perturbation_mask: torch.Tensor | None,
        stg_blocks: tuple[int, ...] | None,
        hidden_batch_repeats: int = 1,
    ) -> torch.Tensor:
        del stg_blocks
        _copy_repeated_batch_(entry.static_hidden_states, hidden_states, hidden_batch_repeats)
        entry.static_timestep.copy_(timestep)
        entry.static_sigma.copy_(sigma)
        copy_request_inputs = (
            self._active_request_generation is None or entry.request_generation != self._active_request_generation
        )
        if copy_request_inputs:
            entry.static_context.copy_(context)
            if entry.static_coords is not None:
                assert coords is not None
                entry.static_coords.copy_(coords)
            if entry.static_rotary_cos is not None:
                assert rotary_cos is not None
                entry.static_rotary_cos.copy_(rotary_cos)
            if entry.static_rotary_sin is not None:
                assert rotary_sin is not None
                entry.static_rotary_sin.copy_(rotary_sin)
            if entry.static_attention_mask is not None:
                assert attention_mask is not None
                entry.static_attention_mask.copy_(attention_mask)
            if entry.static_perturbation_mask is not None:
                assert perturbation_mask is not None
                entry.static_perturbation_mask.copy_(perturbation_mask)
            entry.request_generation = self._active_request_generation
        entry.graph.replay()
        return entry.static_output

    def __call__(
        self,
        *,
        audio_hidden_states: torch.Tensor,
        audio_hidden_states_repeats: int = 1,
        audio_encoder_hidden_states: torch.Tensor,
        audio_timestep: torch.Tensor,
        audio_sigma: torch.Tensor,
        audio_coords: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
        perturbation_mask: torch.Tensor | None = None,
        stg_blocks: Sequence[int] | None = None,
        audio_static_conditioning: LTX2AudioStaticConditioning | None = None,
    ) -> torch.Tensor:
        self._stats["calls"] += 1
        blocks = self._canonical_blocks(stg_blocks)
        context = (
            audio_encoder_hidden_states
            if audio_static_conditioning is None
            else audio_static_conditioning.encoder_hidden_states
        )
        rotary_cos, rotary_sin = (
            (None, None) if audio_static_conditioning is None else audio_static_conditioning.rotary_emb
        )
        inputs = {
            "hidden_states": audio_hidden_states,
            "context": context,
            "timestep": audio_timestep,
            "sigma": audio_sigma,
            "coords": audio_coords if audio_static_conditioning is None else None,
            "rotary_cos": rotary_cos,
            "rotary_sin": rotary_sin,
            "attention_mask": audio_attention_mask,
            "perturbation_mask": perturbation_mask,
            "stg_blocks": blocks,
        }
        tensor_inputs = {k: v for k, v in inputs.items() if k != "stg_blocks"}
        if not self._inputs_are_compatible(
            **tensor_inputs,
            hidden_batch_repeats=audio_hidden_states_repeats,
        ):
            self.last_call_info = {"mode": "eager", "reason": "incompatible_inputs"}
            return self._eager_forward(
                "incompatible_inputs",
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )

        if torch.cuda.is_current_stream_capturing():
            self.last_call_info = {"mode": "eager", "reason": "active_capture"}
            return self._eager_forward(
                "active_capture",
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )

        key = make_ltx2_audio_graph_key(
            audio_hidden_states,
            audio_encoder_hidden_states,
            audio_attention_mask,
            perturbation_mask,
            blocks,
            audio_static_conditioning,
            audio_hidden_states_repeats,
        )
        entry = self._cache.get(key)
        if entry is not None:
            if not self._entry_matches(
                entry,
                **tensor_inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            ):
                self.last_call_info = {"mode": "eager", "reason": "incompatible_inputs", "key": key}
                return self._eager_forward(
                    "incompatible_inputs",
                    **inputs,
                    hidden_batch_repeats=audio_hidden_states_repeats,
                )
            self._cache.move_to_end(key)
            self._stats["hits"] += 1
            self.last_call_info = {"mode": "replay", "reason": "cache_hit", "key": key}
            return self._copy_and_replay(
                entry,
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )

        if key in self._failed_keys:
            self._failed_keys.move_to_end(key)
            self.last_call_info = {"mode": "eager", "reason": "previous_capture_failure", "key": key}
            return self._eager_forward(
                "previous_capture_failure",
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )

        captured: tuple[LTX2AudioGraphEntry, torch.Tensor] | None = None
        capture_error: Exception | None = None
        try:
            captured = self._capture(
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )
        except Exception as exc:
            capture_error = exc

        try:
            self._synchronize_capture_result(key, capture_error)
            assert captured is not None
            entry, initial_output = captured
            entry.request_generation = self._active_request_generation
            self._stats["captures"] += 1
            self._cache[key] = entry
            while len(self._cache) > self.max_graphs:
                _, evicted = self._cache.popitem(last=False)
                del evicted
                self._stats["evictions"] += 1
            self.last_call_info = {"mode": "capture", "reason": "cache_miss", "key": key}
            # The warmup already produced the result for these inputs.
            # Captured graph outputs are not populated until their first
            # replay, so use the warmup result to avoid that redundant replay.
            return initial_output
        except Exception as exc:
            captured = None
            # Capture has unwound before changing Python forwards. Ordinary
            # graph failures retain compilation; backend failures must not
            # retry the same broken compiled callable in the eager fallback.
            self._recover_compile_failure(exc)
            self._stats["capture_failures"] += 1
            self._failed_keys[key] = None
            self._failed_keys.move_to_end(key)
            while len(self._failed_keys) > self.max_graphs:
                self._failed_keys.popitem(last=False)
            self.last_call_info = {"mode": "eager", "reason": "capture_failure", "key": key}
            logger.warning(
                "LTX2 audio CUDA Graph capture failed; using eager execution for this signature",
                exc_info=True,
            )
            return self._eager_forward(
                "capture_failure",
                **inputs,
                hidden_batch_repeats=audio_hidden_states_repeats,
            )

    def clear(self) -> None:
        """Synchronously release captured graphs and reset the lifecycle."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.accelerator.synchronize(self.device)
        self._cache.clear()
        self._failed_keys.clear()
        self._graph_pool = None
        for name in self._stats:
            self._stats[name] = 0
        self.last_call_info = {}
        self.last_request_stats = {}
        self._request_generation = 0
        self._active_request_generation = None
