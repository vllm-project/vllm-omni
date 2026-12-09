# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local cross-chunk scheduling for the native H3 video decoder.

Preserves native group order and restores request-local bindings on exit.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from functools import wraps

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)
_MISSING = object()
_STACKED_BLOCK_PROJECTIONS = (
    ("reference_ffn_projections", "ff", "w1"),
    ("reference_attention_output_projections", "attn", "to_out"),
)
_ALL_BLOCK_PROJECTIONS = _STACKED_BLOCK_PROJECTIONS + (
    ("reference_attention_qkv_projections", "attn", "to_qkv"),
    ("reference_ffn_contraction_projections", "ff", "w2"),
)


@contextmanager
def _temporary_bindings(bindings):
    previous = []
    try:
        for owner, name, value in bindings:
            saved = owner.__dict__.get(name, _MISSING)
            previous.append((owner, name, saved))
            setattr(owner, name, value)
        yield
    finally:
        for owner, name, saved in reversed(previous):
            if saved is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, saved)


def configure_video_decode_tiles(model: torch.nn.Module, config: Mapping[str, object] | None) -> int | None:
    """Apply optional decoder grid overrides and return the explicit packing limit.

    Omitted geometry keeps checkpoint values; an explicit tile_batch_size enables
    scheduling. Invalid values raise before mutating the model.
    """
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("video_vae_decode must be a JSON object")

    values: dict[str, int] = {}
    for key, value in config.items():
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


def _native_stacking_enabled(adapter):
    model = adapter.model
    return hasattr(model, "stack_tiling") and (model.stack_tiling or getattr(adapter, "stack_decode_tiles", False))


def _reference_projections(model, *, stack_tiling):
    fields = _STACKED_BLOCK_PROJECTIONS if stack_tiling else _ALL_BLOCK_PROJECTIONS
    for block in getattr(model.decoder, "transformer_blocks", ()):
        for key, owner, name in fields:
            yield key, getattr(getattr(block, owner, None), name, None)
    yield "reference_final_output_projections", getattr(model.decoder, "proj_out", None)


@contextmanager
def _reference_ffn_projection_batches(model, reference_batch_size):
    def wrap(original):
        @wraps(original)
        def forward(value):
            if value.ndim != 3 or value.shape[0] <= reference_batch_size:
                return original(value)
            if value.shape[0] % reference_batch_size:
                raise RuntimeError("Packed FFN input disagrees with the native tile batch")
            return torch.cat([original(part) for part in value.split(reference_batch_size, dim=0)], dim=0)

        return forward

    bindings = [
        (projection, "forward", wrap(projection.forward))
        for _, projection in _reference_projections(model, stack_tiling=False)
        if isinstance(projection, torch.nn.Linear)
    ]
    with _temporary_bindings(bindings):
        yield len(bindings)


@contextmanager
def _reference_ffn_projection_outputs(model, reference_groups):
    activity = {"fast_calls": 0, "gemm_calls": 0, "weight_prepares": 0, "fallback_calls": 0, "native_output_calls": 0}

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

    bindings = []
    for _, projection in _reference_projections(model, stack_tiling=True):
        if not isinstance(projection, torch.nn.Linear):
            continue
        saved = projection.__dict__.get("forward", _MISSING)
        standard = type(projection) is torch.nn.Linear and saved is _MISSING
        bindings.append(
            (
                projection,
                "forward",
                wrap(
                    projection,
                    projection.forward,
                    standard,
                    native_only=projection is getattr(model.decoder, "proj_out", None),
                ),
            )
        )
    with _temporary_bindings(bindings):
        yield len(bindings), activity


class _TilePool:
    def __init__(self, adapter, latent, *, all_outputs):
        self.adapter, self.model = adapter, adapter.model
        self.all_outputs = all_outputs
        self.reference_batch_size = int(latent.shape[0])
        model = self.model
        self.step = int(model.tokens_chunk_size)
        self.pad_tokens = -(int(latent.shape[2]) + int(model.token_drop)) % self.step
        self.latent = None if self.pad_tokens else latent
        self.length = self.step + int(model.token_overlap)
        self.chunks = (int(latent.shape[2]) + self.pad_tokens + int(model.token_drop)) // self.step - int(
            model.token_drop > 0
        )
        self.y = model.split_tiles(int(latent.shape[-2]) * model.vae_ratio, True)
        self.x = model.split_tiles(int(latent.shape[-1]) * model.vae_ratio, True)
        self.tiles = len(self.y[0]) * len(self.x[0])
        self.total = self.chunks * self.tiles
        self.batch = adapter._h3_decode_tile_batch_size
        self.batching = self.batch > 1
        if hasattr(model, "stack_tiling") and getattr(adapter, "stack_decode_tiles", False):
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
            "reference_ffn_batch_size": self.reference_batch_size,
            "wave_items": [],
            "local_batch_sizes": [],
        }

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
        chunk = self.next_chunk
        if chunk >= self.chunks or int(clip.shape[2]) != self.length:
            raise RuntimeError("H3 cross-chunk scheduler disagrees with the native temporal plan")
        if self.latent is None:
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
        with _temporary_bindings(
            [(model, "parallel_tiling", False), (model, "_run_tile_tasks", lambda *args, **kwargs: ordered)]
        ):
            return self.original_tiled(clip)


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


class _BalancedNativeStackTilePool(_TilePool):
    def __init__(self, adapter, latent, *, all_outputs):
        super().__init__(adapter, latent, all_outputs=all_outputs)
        self.reference_groups = None
        self.native_fallback = False
        self.wave_index = 0
        self.stats.update(
            native_stack_groups=True,
            reference_group_batches=[],
            schedule="balanced-native-groups",
            native_groups_per_wave=[],
        )

    def _initialize_native_plan(self):
        if self.state is not None:
            return
        self.state = dict(self.adapter._native_parallel_state())
        self.size = int(self.state["sp_size"]) if self.model.parallel_tiling else 1
        self.rank = int(self.state["sp_rank"]) if self.model.parallel_tiling else 0
        self.native_indices = [self.model._local_tile_indices(self.tiles, rank, self.size) for rank in range(self.size)]
        self.native_fallback = not self.batching or max(map(len, self.native_indices)) > self.batch
        self.stats.update(
            cards=self.size,
            rank=self.rank,
            native_tile_group_sizes=list(map(len, self.native_indices)),
        )
        if self.native_fallback:
            self.stats.update(
                active=False,
                status="native-group-fallback",
                reason="Native stack group exceeds the requested packing limit",
            )
            return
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
            selected = [groups[cursor]]
            packed = _pack_native_groups(selected, self.size, self.batch)
            cursor += 1
            while cursor < len(groups):
                trial = selected + [groups[cursor]]
                trial_plan = _pack_native_groups(trial, self.size, self.batch)
                if trial_plan is None:
                    break
                selected, packed = trial, trial_plan
                cursor += 1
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

    def decode_chunk(self, clip):
        self._initialize_native_plan()
        if self.native_fallback:
            self.next_chunk += 1
            self.next_item += self.tiles
            return self.original_tiled(clip)
        return super().decode_chunk(clip)

    def _check_schedule_benefit(self):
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


def _supported(model, latent, *, stack_tiling):
    if not (
        latent.ndim == 5
        and latent.shape[2] > 0
        and not getattr(model, "training", True)
        and getattr(model, "use_3d_conv", False)
        and getattr(model, "use_vit_decoder", False)
        and getattr(model, "decoder_tiling", False)
        and (not stack_tiling or callable(getattr(model, "_local_tile_indices", None)))
        and not getattr(getattr(model, "decoder", None), "spatial_parallel", False)
        and not getattr(model, "isolated_first_frame", False)
        and not getattr(model, "isolated_last_frame", False)
        and all(
            callable(getattr(model, name, None))
            for name in ("split_tiles", "decode", "tiled_decode", "_run_tile_tasks")
        )
    ):
        return False
    step = int(getattr(model, "tokens_chunk_size", 0))
    if step <= 0:
        return False
    tokens = int(latent.shape[2])
    padding = -(tokens + int(model.token_drop)) % step
    return tokens + padding >= step + int(model.token_overlap)


@contextmanager
def _cross_chunk_tiling(adapter, latent, *, all_outputs):
    model = adapter.model
    stack_tiling = _native_stacking_enabled(adapter)
    if not _supported(model, latent, stack_tiling=stack_tiling):
        reason = "unsupported native boundary/parallel mode"
    elif any(
        projection is not None and not isinstance(projection, torch.nn.Linear)
        for _, projection in _reference_projections(model, stack_tiling=False)
    ):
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
    pool.stats.update(original_latent_tokens=int(latent.shape[2]), native_pad_tokens=pool.pad_tokens)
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
    frame_plan = getattr(model, "_decode_temporal_output_frame_plan", None)

    def capture_native_latent(prepared, *args, **kwargs):
        pool.latent = prepared
        return frame_plan(prepared, *args, **kwargs)

    bindings = [(model, "tiled_decode", pool.decode_chunk)]
    if callable(frame_plan):
        bindings.append((model, "_decode_temporal_output_frame_plan", capture_native_latent))
    try:
        with _temporary_bindings(bindings), ExitStack() as scope:
            if stack_tiling:
                projections, activity = scope.enter_context(
                    _reference_ffn_projection_outputs(model, lambda: pool.reference_groups)
                )
                pool.stats["projection_out"] = activity
            else:
                projections = scope.enter_context(_reference_ffn_projection_batches(model, pool.reference_batch_size))
            pool.stats["reference_projection_count"] = projections
            pool.stats.update(dict.fromkeys((key for key, _, _ in _ALL_BLOCK_PROJECTIONS), 0))
            for key, projection in _reference_projections(model, stack_tiling=stack_tiling):
                pool.stats[key] = pool.stats.get(key, 0) + int(isinstance(projection, torch.nn.Linear))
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
        model._h3_vae_reshape_last_stats = pool.stats
        logger.info("H3_VAE_RESHAPE %s", json.dumps(pool.stats, sort_keys=True))


def prepare_decode_latent_with_tiling(adapter, latent, decode_scope, *, all_outputs):
    prepared = adapter._denormalize_latent(latent)
    if getattr(adapter, "_h3_decode_tile_batch_size", None) is None:
        return prepared
    if latent.ndim == 5 and not adapter._decoder_tile_grid_uniform(latent):
        adapter.model._h3_vae_reshape_last_stats = {"active": False, "reason": "nonuniform tile grid"}
        logger.info("H3_VAE_RESHAPE inactive: nonuniform tile grid")
        return prepared
    decode_scope.enter_context(_cross_chunk_tiling(adapter, prepared, all_outputs=all_outputs))
    return prepared


__all__ = ["configure_video_decode_tiles", "prepare_decode_latent_with_tiling"]
