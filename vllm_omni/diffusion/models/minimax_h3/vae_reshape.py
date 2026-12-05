# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local cross-chunk scheduling for the released H3 tiled decoder.

The native temporal loop and spatial merge execute unchanged. Only tile
network work is scheduled ahead, then replayed into the native spatial merge.
Each adapter permits one decode at a time: temporary model/projection methods
are shared by the instance and restored when its decode scope exits.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from functools import cached_property, wraps

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)
_MISSING = object()


def configure_video_decode_tiles(model: torch.nn.Module, config: Mapping[str, object] | None) -> int | None:
    """Apply optional decoder grid overrides and return the explicit packing limit.

    Omitted values retain the checkpoint geometry or legacy packing policy.
    Malformed values or an invalid resolved grid raise before mutating the model.
    """
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("video_vae_decode must be a JSON object")

    values: dict[str, int] = {}
    for key, value in config.items():
        if key == "cross_chunk":
            if type(value) is not bool:
                raise ValueError("video_vae_decode.cross_chunk must be a boolean")
            continue
        if key not in ("tile_batch_size", "tile_size", "tile_min_overlap"):
            raise ValueError(f"Unknown video_vae_decode option: {key}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"video_vae_decode.{key} must be a positive integer")
        values[key] = value

    if "tile_size" in values or "tile_min_overlap" in values:
        tile_size = values.get("tile_size", model.decoder_tile_size)
        min_overlap = values.get("tile_min_overlap", model.decoder_tile_overlap_min)
        ratio = model.vae_ratio
        if not 0 < min_overlap < tile_size or tile_size % ratio or min_overlap % ratio:
            raise ValueError(
                "video_vae_decode requires 0 < tile_min_overlap < tile_size "
                f"and both values divisible by the VAE spatial ratio ({ratio})"
            )
        model.decoder_tile_size = tile_size
        model.decoder_tile_overlap_min = min_overlap
    return values.get("tile_batch_size")


def _native_stacking_enabled(adapter) -> bool:
    """Match the checkpoint flag and mainline adapter's request-scoped stacking."""
    model = adapter.model
    return hasattr(model, "stack_tiling") and (model.stack_tiling or getattr(adapter, "stack_decode_tiles", False))


def _reference_projection_modules(model, *, stack_tiling: bool):
    """Preserve shape-sensitive FFN and attention output Linear calls."""
    for block in getattr(model.decoder, "transformer_blocks", ()):
        projections = [
            getattr(getattr(block, "ff", None), "w1", None),
            getattr(getattr(block, "attn", None), "to_out", None),
        ]
        if not stack_tiling:
            projections.extend(
                [
                    getattr(getattr(block, "attn", None), "to_qkv", None),
                    getattr(getattr(block, "ff", None), "w2", None),
                ]
            )
        for projection in projections:
            if isinstance(projection, torch.nn.Linear):
                yield projection
    projection = getattr(model.decoder, "proj_out", None)
    if isinstance(projection, torch.nn.Linear):
        yield projection


def _replaced_reference_projection(model) -> bool:
    """Detect a decoder projection that is no longer a plain Linear, such as MXFP8."""
    projections = [getattr(model.decoder, "proj_out", None)]
    for block in getattr(model.decoder, "transformer_blocks", ()):
        for owner, name in (("ff", "w1"), ("ff", "w2"), ("attn", "to_qkv"), ("attn", "to_out")):
            projections.append(getattr(getattr(block, owner, None), name, None))
    return any(p is not None and not isinstance(p, torch.nn.Linear) for p in projections)


@contextmanager
def _reference_ffn_projection_batches(model, reference_batch_size):
    """Keep the sensitive decoder projections' original NPU GEMM batch shapes.

    The released unstacked decoder invokes w1 with one sample batch per
    spatial tile. Combining tiles changes that Linear's floating-point
    result on Ascend even when each sample's input is identical. The FFN expansion and attention output
    projections use reference batches; the remaining network work stays
    packed. No dtype, weight, input value or output coordinate changes.
    """
    previous = []

    def wrap(original):
        @wraps(original)
        def forward(value):
            if value.ndim != 3:
                return original(value)
            if callable(reference_batch_size):
                groups = reference_batch_size()
                if not groups:
                    return original(value)
                if sum(groups) != value.shape[0]:
                    raise RuntimeError("Packed FFN input disagrees with native stack groups")
                if len(groups) == 1:
                    return original(value)
            else:
                if value.shape[0] <= reference_batch_size:
                    return original(value)
                if value.shape[0] % reference_batch_size:
                    raise RuntimeError("Packed FFN input disagrees with the native tile batch")
                groups = reference_batch_size
            return torch.cat([original(part) for part in value.split(groups, dim=0)], dim=0)

        return forward

    try:
        for projection in _reference_projection_modules(model, stack_tiling=False):
            saved = projection.__dict__.get("forward", _MISSING)
            previous.append((projection, saved))
            projection.forward = wrap(projection.forward)
        yield len(previous)
    finally:
        for projection, saved in reversed(previous):
            if saved is _MISSING:
                del projection.forward
            else:
                projection.forward = saved


@contextmanager
def _reference_ffn_projection_outputs(model, reference_groups):
    """Evaluate native GEMMs into disjoint slices without a concatenation copy."""
    previous = []
    activity = {"fast_calls": 0, "gemm_calls": 0, "weight_prepares": 0, "fallback_calls": 0, "native_output_calls": 0}
    previous_activity = model.__dict__.get("_h3_projection_out_activity", _MISSING)
    model._h3_projection_out_activity = activity

    def wrap(projection, original, standard, native_only=False):
        cached_key = cached_weight = cached_bias = None

        @wraps(original)
        def forward(value):
            nonlocal cached_key, cached_weight, cached_bias
            groups = reference_groups()
            if value.ndim != 3 or not groups:
                return original(value)
            if sum(groups) != value.shape[0]:
                raise RuntimeError("Packed FFN input disagrees with native stack groups")
            if native_only:
                activity["native_output_calls"] += 1
                activity["gemm_calls"] += len(groups)
                if len(groups) == 1:
                    return original(value)
                return torch.cat([original(part) for part in value.split(groups, dim=0)], dim=0)
            enabled = torch.is_autocast_enabled(value.device.type)
            dtype = torch.get_autocast_dtype(value.device.type) if enabled else value.dtype
            supported = (
                standard
                and projection.bias is not None
                and value.is_contiguous()
                and not torch.is_grad_enabled()
                and value.dtype != torch.float64
                and projection.weight.dtype != torch.float64
                and (enabled or (projection.weight.dtype == value.dtype and projection.bias.dtype == value.dtype))
            )
            if not supported:
                activity["fallback_calls"] += 1
                return torch.cat([original(part) for part in value.split(groups, dim=0)], dim=0)
            activity["fast_calls"] += 1
            key = (projection.weight.data_ptr(), projection.bias.data_ptr(), value.device, dtype)
            if cached_key != key:
                cached_weight = projection.weight.to(dtype=dtype)
                cached_bias = projection.bias.to(dtype=dtype)
                cached_key = key
                activity["weight_prepares"] += 1
            inputs = value.to(dtype=dtype)
            result = torch.empty((*value.shape[:-1], projection.out_features), device=value.device, dtype=dtype)
            with torch.autocast(device_type=value.device.type, enabled=False):
                for part, output in zip(inputs.split(groups, dim=0), result.split(groups, dim=0)):
                    activity["gemm_calls"] += 1
                    torch.addmm(
                        cached_bias,
                        part.reshape(-1, part.shape[-1]),
                        cached_weight.t(),
                        out=output.view(-1, projection.out_features),
                    )
            return result

        return forward

    try:
        for projection in _reference_projection_modules(model, stack_tiling=True):
            saved = projection.__dict__.get("forward", _MISSING)
            previous.append((projection, saved))
            standard = type(projection) is torch.nn.Linear and saved is _MISSING
            projection.forward = wrap(
                projection,
                projection.forward,
                standard,
                native_only=projection is getattr(model.decoder, "proj_out", None),
            )
        yield len(previous)
    finally:
        for projection, saved in reversed(previous):
            if saved is _MISSING:
                del projection.forward
            else:
                projection.forward = saved
        if previous_activity is _MISSING:
            del model._h3_projection_out_activity
        else:
            model._h3_projection_out_activity = previous_activity


class _TilePool:
    def __init__(self, adapter, latent, *, all_outputs):
        """Plan tile work over the native latent without materializing temporal padding."""
        self.adapter, self.model = adapter, adapter.model
        self.raw, self.all_outputs = latent, all_outputs
        model = self.model
        self.step = int(model.tokens_chunk_size)
        self.pad_tokens = -(int(latent.shape[2]) + int(model.token_drop)) % self.step
        self.length = self.step + int(model.token_overlap)
        self.chunks = (int(latent.shape[2]) + self.pad_tokens + int(model.token_drop)) // self.step - int(
            model.token_drop > 0
        )
        self.y = model.split_tiles(int(latent.shape[-2]) * model.vae_ratio, True)
        self.x = model.split_tiles(int(latent.shape[-1]) * model.vae_ratio, True)
        self.tiles = len(self.y[0]) * len(self.x[0])
        self.total = self.chunks * self.tiles
        configured_batch = getattr(adapter, "_h3_decode_tile_batch_size", None)
        if configured_batch is not None:
            self.batch = configured_batch
            self.batching = configured_batch > 1
        else:
            self.batching = os.environ.get("H3_VIDEO_DECODER_TILE_BATCHING", "1") == "1"
            self.batch = int(os.environ.get("H3_VIDEO_DECODER_TILE_BATCH_SIZE", "4")) if self.batching else 1
            if self.batch <= 0:
                raise ValueError("H3_VIDEO_DECODER_TILE_BATCH_SIZE must be a positive integer")
        if _native_stacking_enabled(adapter) and getattr(adapter, "stack_decode_tiles", False):
            cap = adapter.max_stacked_decode_tiles
            if cap is not None:
                self.batch = min(self.batch, cap)
        self.next_item = self.next_chunk = 0
        self.pending = {}
        self.state = None
        self.output_spec = None
        self.original_tiled = model.tiled_decode
        self.stats = {
            "active": True,
            "chunks": self.chunks,
            "tiles": self.tiles,
            "total_items": self.total,
            "max_tile_batch": self.batch,
            "reference_ffn_batch_size": int(latent.shape[0]),
            "wave_items": [],
            "local_batch_sizes": [],
        }

    @cached_property
    def latent(self):
        """Use native padded storage, or prepare padding for a direct pool call."""
        if self.pad_tokens:
            return torch.cat((self.raw, self.raw[:, :, -1:].repeat(1, 1, self.pad_tokens, 1, 1)), dim=2)
        return self.raw

    def _tile(self, item):
        chunk, tile = divmod(item, self.tiles)
        row, col = divmod(tile, len(self.x[0]))
        ratio = self.model.vae_ratio
        y, h = self.y[0][row] // ratio, self.y[1][row] // ratio
        x, w = self.x[0][col] // ratio, self.x[1][col] // ratio
        begin = chunk * self.step
        return self.latent[:, :, begin : begin + self.length, y : y + h, x : x + w]

    def _wave(self):
        model = self.model
        if self.state is None:
            self.state = dict(self.adapter._native_parallel_state())
            self.size = int(self.state["sp_size"]) if model.parallel_tiling else 1
            self.rank = int(self.state["sp_rank"]) if model.parallel_tiling else 0
            self.stats.update(cards=self.size, rank=self.rank)
        begin = self.next_item
        end = min(begin + self.size * self.batch, self.total)
        views = [self._tile(item) for item in range(begin, end)]
        indices = list(range(self.rank, len(views), self.size))
        outputs = model._run_tile_tasks(views, indices, model.decode, self.batching)
        if self.size > 1:
            dist.barrier(group=self.state["sp_process_group"])
            outputs = self._gather(outputs, len(views))
        for offset, output in enumerate(outputs):
            self.pending[begin + offset] = output
        self.stats["wave_items"].append(end - begin)
        self.stats["local_batch_sizes"].append(len(indices))
        self.next_item = end

    def _gather(self, outputs, count):
        """Gather a round-robin wave, including ranks with an empty tail.

        The checkpoint's original gather rejects an empty local task list.
        This request-owned equal-shape gather pads only the rank-local task
        dimension and restores the original global tile order. Metadata is
        shared once because eligible temporal/spatial tiles have fixed shape.
        """
        group = self.state["sp_process_group"]
        dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.uint8)
        if self.output_spec is None:
            metadata = torch.zeros(7, device=self.latent.device, dtype=torch.int64)
            if self.rank == 0:
                output = outputs[0]
                metadata[0] = output.ndim
                metadata[1] = dtypes.index(output.dtype) if output.dtype in dtypes else -1
                if output.ndim <= 5:
                    metadata[2 : 2 + output.ndim] = metadata.new_tensor(output.shape)
            dist.broadcast(metadata, src=dist.get_global_rank(group, 0), group=group)
            values = metadata.tolist()
            if not 0 < values[0] <= 5 or not 0 <= values[1] < len(dtypes):
                raise RuntimeError("Unsupported native cross-chunk tile output")
            self.output_spec = (tuple(values[2 : 2 + values[0]]), dtypes[values[1]])
        shape, dtype = self.output_spec
        max_local = (count + self.size - 1) // self.size
        local = torch.zeros((max_local, *shape), dtype=dtype, device=self.latent.device)
        if outputs:
            local[: len(outputs)].copy_(torch.stack(outputs))
        gathered = [torch.empty_like(local) for _ in range(self.size)]
        dist.all_gather(gathered, local, group=group)
        return [gathered[item % self.size][item // self.size] for item in range(count)]

    def decode_chunk(self, clip):
        """Replay a native clip, retaining native execution if prepared storage is unavailable."""
        chunk = self.next_chunk
        if chunk >= self.chunks or int(clip.shape[2]) != self.length:
            raise RuntimeError("H3 cross-chunk scheduler disagrees with the native temporal plan")
        if self.pad_tokens and "latent" not in self.__dict__:
            self.next_chunk += 1
            self.next_item += self.tiles
            self.native_fallback = True
            self.stats.update(
                active=False, status="native-temporal-fallback", reason="Native padded latent was not exposed"
            )
            return self.original_tiled(clip)
        target = (chunk + 1) * self.tiles
        while self.next_item < target:
            self._wave()
        ordered = [self.pending.pop(item) for item in range(chunk * self.tiles, target)]
        self.next_chunk += 1
        skip = getattr(self.model, "_skip_decode_output", None)
        if not self.all_outputs and skip is not None and skip():
            return None
        model = self.model
        previous_parallel = model.parallel_tiling
        previous_tasks = model.__dict__.get("_run_tile_tasks", _MISSING)
        model.parallel_tiling = False
        model._run_tile_tasks = lambda *args, **kwargs: ordered
        try:
            return self.original_tiled(clip)
        finally:
            model.parallel_tiling = previous_parallel
            if previous_tasks is _MISSING:
                del model._run_tile_tasks
            else:
                model._run_tile_tasks = previous_tasks


class _NativeStackTilePool(_TilePool):
    """Pack adjacent chunks while retaining each rank's native tile groups."""

    def __init__(self, adapter, latent, *, all_outputs):
        super().__init__(adapter, latent, all_outputs=all_outputs)
        self.reference_groups = None
        self.native_fallback = False
        self.stats.update(native_stack_groups=True, reference_group_batches=[])

    def _initialize_native_plan(self):
        if self.state is not None:
            return
        self.state = dict(self.adapter._native_parallel_state())
        self.size = int(self.state["sp_size"]) if self.model.parallel_tiling else 1
        self.rank = int(self.state["sp_rank"]) if self.model.parallel_tiling else 0
        self.native_indices = [self.model._local_tile_indices(self.tiles, rank, self.size) for rank in range(self.size)]
        largest = max(map(len, self.native_indices))
        self.chunk_batch = max(1, self.batch // largest)
        self.native_fallback = not self.batching or largest > self.batch
        self.stats.update(
            cards=self.size,
            rank=self.rank,
            native_tile_group_sizes=list(map(len, self.native_indices)),
            max_chunks_per_wave=self.chunk_batch,
        )
        if self.native_fallback:
            self.stats.update(
                active=False,
                status="native-group-fallback",
                reason="Native stack group exceeds the requested packing limit",
            )

    def decode_chunk(self, clip):
        self._initialize_native_plan()
        if self.native_fallback:
            self.next_chunk += 1
            self.next_item += self.tiles
            return self.original_tiled(clip)
        return super().decode_chunk(clip)


def _pack_native_groups(groups, size, limit):
    bins = [[] for _ in range(size)]
    counts = [0] * size
    for group in sorted(groups, key=lambda item: -len(item)):
        choices = [rank for rank in range(size) if counts[rank] + len(group) <= limit]
        if not choices:
            return None
        rank = max(choices, key=lambda item: (counts[item], -item))
        bins[rank].append(group)
        counts[rank] += len(group)
    return tuple(tuple(items) for items in bins)


class _BalancedNativeStackTilePool(_NativeStackTilePool):
    """Move indivisible native groups across replicated decoder ranks."""

    def __init__(self, adapter, latent, *, all_outputs):
        super().__init__(adapter, latent, all_outputs=all_outputs)
        self.wave_index = 0
        self.stats.update(schedule="balanced-native-groups", native_groups_per_wave=[])

    def _initialize_native_plan(self):
        super()._initialize_native_plan()
        if hasattr(self, "wave_plans") or self.native_fallback:
            return
        self.stats.pop("max_chunks_per_wave", None)
        key = (self.size, self.batch, self.chunks, tuple(tuple(items) for items in self.native_indices))
        cached = self.model.__dict__.get("_h3_native_group_plan_cache")
        if cached is not None and cached[0] == key:
            self.wave_plans = cached[1]
            self._check_schedule_benefit()
            return
        groups = [
            tuple(chunk * self.tiles + tile for tile in items)
            for chunk in range(self.chunks)
            for items in self.native_indices
            if items
        ]
        plans = []
        cursor = 0
        while cursor < len(groups):
            selected = []
            packed = None
            while cursor < len(groups):
                trial = selected + [groups[cursor]]
                trial_plan = _pack_native_groups(trial, self.size, self.batch)
                if trial_plan is None:
                    break
                selected, packed = trial, trial_plan
                cursor += 1
            if not selected:
                raise RuntimeError("Native group cannot fit its packing limit")
            if cursor == len(groups):
                total = sum(map(len, selected))
                limit = max(max(map(len, selected)), (total + self.size - 1) // self.size)
                while limit < self.batch:
                    compact = _pack_native_groups(selected, self.size, limit)
                    if compact is not None:
                        packed = compact
                        break
                    limit += 1
            plans.append(packed)
        self.wave_plans = tuple(plans)
        self.model._h3_native_group_plan_cache = (key, self.wave_plans)
        self._check_schedule_benefit()

    def _check_schedule_benefit(self):
        """Retain native scheduling unless wave count or synchronized tile load improves."""
        native_max_load = max(map(len, self.native_indices)) * self.chunks
        planned_max_load = sum(max(sum(map(len, groups)) for groups in wave) for wave in self.wave_plans)
        if len(self.wave_plans) >= self.chunks and planned_max_load >= native_max_load:
            self.native_fallback = True
            self.stats.update(
                active=False,
                status="native-group-no-gain",
                reason="Native groups already have the same wave count and maximum tile load",
            )

    def _wave(self):
        self._initialize_native_plan()
        groups_by_rank = self.wave_plans[self.wave_index]
        plan = [[item for group in groups for item in group] for groups in groups_by_rank]
        local = plan[self.rank]
        views = [self._tile(item) for item in local]
        reference = tuple(len(group) * int(self.latent.shape[0]) for group in groups_by_rank[self.rank])
        self.reference_groups = reference
        try:
            outputs = self.model._run_tile_tasks(views, list(range(len(views))), self.model.decode, True)
        finally:
            self.reference_groups = None
        if self.size > 1:
            dist.barrier(group=self.state["sp_process_group"])
            max_local = max(map(len, plan))
            gathered = _TilePool._gather(self, outputs, self.size * max_local)
            for rank, items in enumerate(plan):
                for offset, item in enumerate(items):
                    self.pending[item] = gathered[rank + offset * self.size]
        else:
            self.pending.update(zip(local, outputs))
        count = sum(map(len, plan))
        self.next_item += count
        self.wave_index += 1
        self.stats["wave_items"].append(count)
        self.stats["local_batch_sizes"].append(len(local))
        self.stats["reference_group_batches"].append(list(reference))
        self.stats["native_groups_per_wave"].append(len(groups_by_rank[self.rank]))


def _supported(model, latent, *, stack_tiling: bool | None = None, pad_tokens: int = 0):
    """Check native capabilities against the planned, unmaterialized temporal shape."""
    if stack_tiling is None:
        stack_tiling = getattr(model, "stack_tiling", False)
    return (
        latent.ndim == 5
        and not getattr(model, "training", True)
        and getattr(model, "use_3d_conv", False)
        and getattr(model, "use_vit_decoder", False)
        and getattr(model, "decoder_tiling", False)
        and (not stack_tiling or callable(getattr(model, "_local_tile_indices", None)))
        and not getattr(getattr(model, "decoder", None), "spatial_parallel", False)
        and not getattr(model, "isolated_first_frame", False)
        and not getattr(model, "isolated_last_frame", False)
        and int(getattr(model, "tokens_chunk_size", 0)) > 0
        and (int(latent.shape[2]) + pad_tokens + int(model.token_drop)) % int(model.tokens_chunk_size) == 0
        and int(latent.shape[2]) + pad_tokens >= int(model.tokens_chunk_size) + int(model.token_overlap)
        and all(
            callable(getattr(model, name, None))
            for name in ("split_tiles", "decode", "tiled_decode", "_run_tile_tasks")
        )
    )


@contextmanager
def _cross_chunk_tiling(adapter, latent, *, all_outputs):
    """Share native storage and projection groups, restoring request-local bindings on exit."""
    model = adapter.model
    original_tokens = int(latent.shape[2]) if latent.ndim == 5 else None
    pad_tokens = 0
    if (
        latent.ndim == 5
        and latent.shape[2] > 0
        and not getattr(model, "training", True)
        and not getattr(model, "isolated_first_frame", False)
        and not getattr(model, "isolated_last_frame", False)
        and int(getattr(model, "tokens_chunk_size", 0)) > 0
    ):
        pad_tokens = -(int(latent.shape[2]) + int(model.token_drop)) % int(model.tokens_chunk_size)
    stack_tiling = _native_stacking_enabled(adapter)
    if not _supported(model, latent, stack_tiling=stack_tiling, pad_tokens=pad_tokens):
        reason = "unsupported native boundary/parallel mode"
    elif _replaced_reference_projection(model):
        reason = "replaced reference projection"
    else:
        reason = None
    if reason:
        model._h3_vae_reshape_last_stats = {"active": False, "reason": reason}
        logger.info("H3_VAE_RESHAPE inactive: %s", reason)
        del latent
        yield
        return
    pool_class = _BalancedNativeStackTilePool if stack_tiling else _TilePool
    pool = pool_class(adapter, latent, all_outputs=all_outputs)
    pool.stats.update(original_latent_tokens=original_tokens, native_pad_tokens=pad_tokens)
    if not stack_tiling and pool.batch == 1:
        size = int(adapter._native_parallel_state()["sp_size"]) if model.parallel_tiling else 1
        waves = (pool.total + size - 1) // size
        native_load = ((pool.tiles + size - 1) // size) * pool.chunks
        if pool.tiles < size or waves >= native_load:
            pool.stats.update(
                active=False, status="native-unstacked-no-gain", reason="K1 has idle ranks or no tile-load gain"
            )
            model._h3_vae_reshape_last_stats = pool.stats
            del pool, latent
            yield
            return
    del latent
    previous = model.__dict__.get("tiled_decode", _MISSING)
    frame_plan = getattr(model, "_decode_temporal_output_frame_plan", None)
    previous_frame_plan = model.__dict__.get("_decode_temporal_output_frame_plan", _MISSING)

    def capture_native_latent(prepared, *args, **kwargs):
        """Share the exact padded latent consumed by the native temporal loop."""
        pool.raw = prepared
        pool.latent = prepared
        return frame_plan(prepared, *args, **kwargs)

    if callable(frame_plan):
        model._decode_temporal_output_frame_plan = capture_native_latent
    model.tiled_decode = pool.decode_chunk
    try:
        reference = (
            (lambda: pool.reference_groups) if isinstance(pool, _NativeStackTilePool) else int(pool.raw.shape[0])
        )
        context = (
            _reference_ffn_projection_outputs
            if isinstance(pool, _NativeStackTilePool)
            else _reference_ffn_projection_batches
        )
        with context(model, reference) as projections:
            pool.stats["reference_projection_count"] = projections
            pool.stats["reference_ffn_projections"] = sum(
                isinstance(getattr(getattr(block, "ff", None), "w1", None), torch.nn.Linear)
                for block in getattr(model.decoder, "transformer_blocks", ())
            )
            pool.stats["reference_attention_output_projections"] = sum(
                isinstance(getattr(getattr(block, "attn", None), "to_out", None), torch.nn.Linear)
                for block in getattr(model.decoder, "transformer_blocks", ())
            )
            pool.stats["reference_final_output_projections"] = int(
                isinstance(getattr(model.decoder, "proj_out", None), torch.nn.Linear)
            )
            pool.stats["reference_attention_qkv_projections"] = (
                sum(
                    isinstance(getattr(getattr(block, "attn", None), "to_qkv", None), torch.nn.Linear)
                    for block in getattr(model.decoder, "transformer_blocks", ())
                )
                if not stack_tiling
                else 0
            )
            pool.stats["reference_ffn_contraction_projections"] = (
                sum(
                    isinstance(getattr(getattr(block, "ff", None), "w2", None), torch.nn.Linear)
                    for block in getattr(model.decoder, "transformer_blocks", ())
                )
                if not stack_tiling
                else 0
            )
            if isinstance(pool, _NativeStackTilePool):
                pool.stats["projection_out"] = model._h3_projection_out_activity
            yield
            if getattr(pool, "native_fallback", False):
                return
            if pool.next_chunk == 0:
                pool.stats.update(active=False, status="native-rank-skip")
                return
            if pool.next_chunk != pool.chunks or pool.next_item != pool.total or pool.pending:
                raise RuntimeError("H3 cross-chunk decode did not consume its complete native plan")
            pool.stats["status"] = "complete"
            pool.stats["idle_item_slots"] = (-pool.total) % pool.size
    finally:
        if callable(frame_plan):
            if previous_frame_plan is _MISSING:
                del model._decode_temporal_output_frame_plan
            else:
                model._decode_temporal_output_frame_plan = previous_frame_plan
        if previous is _MISSING:
            del model.tiled_decode
        else:
            model.tiled_decode = previous
        model._h3_vae_reshape_last_stats = pool.stats
        logger.info("H3_VAE_RESHAPE %s", json.dumps(pool.stats, sort_keys=True))


def install_cross_chunk_tiling(adapter, *, tile_batch_size: int | None = None, cross_chunk: bool | None = None) -> None:
    """Enable cross-chunk decode with an optional instance-local packing limit.

    Explicit JSON options take precedence over their legacy environment variables.
    Packing is installed on npu only; other devices keep the checkpoint gather.
    """
    enabled = os.environ.get("H3_VIDEO_DECODER_CROSS_CHUNK", "0") == "1" if cross_chunk is None else cross_chunk
    if not enabled:
        return
    target = getattr(adapter, "_device_target", None)
    if target is None or target.type != "npu":
        logger.info(
            "H3_VAE_RESHAPE not installed: device %s is outside the validated npu envelope", target and target.type
        )
        return
    if getattr(adapter, "_h3_vae_reshape_installed", False):
        return
    adapter._h3_decode_tile_batch_size = tile_batch_size
    grid_is_uniform = getattr(adapter, "_decoder_tile_grid_uniform", None)
    for name in ("decode_latent", "decode_with_chunks"):
        original = getattr(adapter, name, None)
        if original is None:
            continue

        def wrap(function, all_outputs):
            def run(latent, *args, **kwargs):
                """Enter scheduling when the native entry point prepares its latent."""
                if latent.ndim == 5 and grid_is_uniform is not None and not grid_is_uniform(latent):
                    adapter.model._h3_vae_reshape_last_stats = {"active": False, "reason": "nonuniform tile grid"}
                    logger.info("H3_VAE_RESHAPE inactive: nonuniform tile grid")
                    return function(latent, *args, **kwargs)
                original_denormalize = adapter._denormalize_latent
                saved_denormalize = adapter.__dict__.get("_denormalize_latent", _MISSING)
                with ExitStack() as scope:

                    def denormalize(value):
                        """Reuse the native conversion instead of computing a scheduler copy."""
                        prepared = original_denormalize(value)
                        scope.enter_context(_cross_chunk_tiling(adapter, prepared, all_outputs=all_outputs))
                        return prepared

                    adapter._denormalize_latent = denormalize
                    try:
                        return function(latent, *args, **kwargs)
                    finally:
                        if saved_denormalize is _MISSING:
                            del adapter._denormalize_latent
                        else:
                            adapter._denormalize_latent = saved_denormalize

            if all_outputs:

                def decode(z, *args, **kwargs):
                    """Retain the streaming protocol's z keyword."""
                    return run(z, *args, **kwargs)
            else:

                def decode(latent, *args, **kwargs):
                    """Retain the full decoder's latent keyword."""
                    return run(latent, *args, **kwargs)

            return wraps(function)(torch.inference_mode()(decode))

        setattr(adapter, name, wrap(original, name == "decode_with_chunks"))
    adapter._h3_vae_reshape_installed = True


__all__ = ["configure_video_decode_tiles", "install_cross_chunk_tiling"]
