# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep the H3 residual token rows local between native TP projections."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)

# Each of the twelve left-associated and three balanced BF16 addition trees for
# four ranks, and a single final rounding, has a different pair of results.
# These rank-local constants test the collective independently of the model.
_ORDER_WITNESSES = (
    (-0.0228271484375, 4.25, -3.921875, -0.2021484375),
    (10.125, -1.2890625, 0.140625, -7.34375),
)


def _peer_order(rank: int, band: int) -> tuple[int, ...]:
    # CANN AllReduceChunkMesh assigns three bands to each owning rank. It
    # starts from that rank's partial and rotates the three peers by band.
    return (rank, *((rank + (i + band) % 3 + 1) % 4 for i in range(3)))


def _sum_order(parts: torch.Tensor | tuple[torch.Tensor, ...], order: tuple[int, ...]) -> torch.Tensor:
    first, second, third, fourth = order
    return ((parts[first] + parts[second]) + parts[third]) + parts[fourth]


class RowParallelResidual:
    """Use ordinary HCCL and native linear layers around a row-sharded residual."""

    def __init__(self, group, *, rows: int, width: int) -> None:
        self.group = group
        self.rows = rows
        self.width = width
        self.rank = group.rank_in_group
        self.comm_name: str | None = None
        self._verified_column_shapes: dict[tuple[int, int], bool] = {}
        self._verified_grouped_shapes: set[tuple[int, int]] | None = None
        # AllReduceChunkMesh rounds each subrange up to 128 bytes (64 BF16
        # elements). The last subrange consumes the remaining elements.
        count = rows * width // 4
        chunk = ((count + 191) // 192) * 64
        self.bands = (chunk, min(chunk, count - chunk), max(0, count - 2 * chunk))
        self.orders = tuple(_peer_order(self.rank, band) for band in range(3))

    def verify(self, sample: torch.Tensor) -> bool:
        for witness in _ORDER_WITNESSES:
            ready = True
            try:
                full = sample.new_full((self.rows, self.width), witness[self.rank])
                values = sample.new_tensor(witness)
            except torch.OutOfMemoryError:
                ready = False
            vote = torch.tensor(ready, dtype=torch.int32, device="cpu")
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
            if not vote.item():
                return False

            reference = self.shard(self.group.all_reduce(full)).flatten()
            try:
                matches = torch.ones((), dtype=torch.bool, device=sample.device)
                for band, order in zip(reference.split(self.bands), self.orders, strict=True):
                    matches &= (band.view(torch.int16) == _sum_order(values, order).view(torch.int16)).all()
                vote = matches.to(device="cpu", dtype=torch.int32)
            except torch.OutOfMemoryError:
                vote.zero_()
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
            if not vote.item():
                return False
            del full, reference
        return True

    def _projection_witness(
        self, shape: tuple[int, int], sample: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Each device builds the same full input. A private generator leaves the
        # request's sampler unchanged. Both operators receive the production
        # strides and dimensions, including any partially populated final tile.
        output_width, input_width = shape
        weight = torch.randn(output_width, input_width, device=sample.device, dtype=sample.dtype, generator=generator)
        pattern = torch.randn(64, input_width, device=sample.device, dtype=sample.dtype, generator=generator)
        inputs = pattern.repeat((self.rows + 63) // 64, 1)[: self.rows].contiguous()
        return inputs, weight, torch.nn.functional.linear(inputs, weight)

    def _grouped_matches(self, shape: tuple[int, int], sample: torch.Tensor, generator: torch.Generator) -> bool:
        import torch_npu

        inputs, weight, reference = self._projection_witness(shape, sample, generator)
        shards = list(inputs.chunk(self.group.world_size))
        actual = torch_npu.npu_grouped_matmul(shards, [weight.t()] * len(shards), split_item=0, group_type=-1)
        return all(
            torch.equal(x.view(torch.int16), y.view(torch.int16))
            for x, y in zip(actual, reference.chunk(self.group.world_size), strict=True)
        )

    def verified_grouped_shapes(self, shapes: set[tuple[int, int]], sample: torch.Tensor) -> set[tuple[int, int]]:
        if self._verified_grouped_shapes is not None:
            return self._verified_grouped_shapes

        # Small or irregular GEMMs can select a different inner reduction in
        # the grouped kernel. Keep the native full-row projection in that case.
        ordered = sorted(shapes)
        generator = torch.Generator(device=sample.device).manual_seed(9187461)
        results = []
        for shape in ordered:
            try:
                same = self._grouped_matches(shape, sample, generator)
            except torch.OutOfMemoryError:
                same = False
            results.append(same)
        agreement = torch.tensor(results, dtype=torch.int32, device="cpu")
        dist.all_reduce(agreement, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        self._verified_grouped_shapes = {shape for shape, ok in zip(ordered, agreement.tolist(), strict=True) if ok}
        if self.rank == 0:
            for shape in ordered:
                if shape not in self._verified_grouped_shapes:
                    logger.info_once("MiniMax H3 grouped projection witness rejected weight shape %s", shape)
        return self._verified_grouped_shapes

    def shard(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.chunk(4, dim=0)[self.rank]

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        full = tensor.new_empty((self.rows, *tensor.shape[1:]))
        dist.all_gather_into_tensor(full, tensor.contiguous(), group=self.group.device_group)
        return full

    def _gather_mm(self, tensor: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        import torch_npu

        if self.comm_name is None:
            backend = self.group.device_group._get_backend(tensor.device)
            self.comm_name = backend.get_hccl_comm_name(self.rank)
        return torch_npu.npu_all_gather_base_mm(
            tensor.contiguous(), rhs, self.comm_name, self.group.world_size, gather_output=False
        )[0]

    def _column_matches(self, shape: tuple[int, int], sample: torch.Tensor) -> bool:
        generator = torch.Generator(device=sample.device).manual_seed(917031)
        witness = None
        try:
            inputs, weight, reference = self._projection_witness(shape, sample, generator)
            witness = self.shard(inputs), weight.t(), reference
        except torch.OutOfMemoryError:
            pass
        ready = torch.tensor(witness is not None, dtype=torch.int32, device="cpu")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        if not ready.item():
            return False
        assert witness is not None
        local, rhs, ref = witness
        actual = self._gather_mm(local, rhs)
        match = torch.tensor(
            torch.equal(actual.view(torch.int16), ref.view(torch.int16)), dtype=torch.int32, device="cpu"
        )
        dist.all_reduce(match, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(match.item())

    def column(self, layer, tensor: torch.Tensor) -> torch.Tensor:
        shape = tuple(layer.weight.shape)
        if shape not in self._verified_column_shapes:
            self._verified_column_shapes[shape] = self._column_matches(shape, tensor)
            if not self._verified_column_shapes[shape] and self.rank == 0:
                logger.info_once("MiniMax H3 gather-matmul witness rejected weight shape %s", shape)
        if self._verified_column_shapes[shape]:
            # The native collective accepts a transposed view. Rebuilding a
            # contiguous copy here would move the full weight on every step.
            return self._gather_mm(tensor, layer.weight.t())
        return layer.quant_method.apply(layer, self.gather(tensor), bias=None)

    def row(self, layer, tensor: torch.Tensor) -> torch.Tensor:
        local = layer.quant_method.apply(layer, tensor, bias=None)
        received = torch.empty_like(local)
        dist.all_to_all_single(received, local, group=self.group.device_group)
        parts = received.view(4, -1)
        return torch.cat(
            [_sum_order(band, order) for band, order in zip(parts.split(self.bands, dim=1), self.orders, strict=True)]
        ).view(-1, self.width)

    def project_attention(self, heads: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        import torch_npu

        # Exchange local heads before expanding their width in the output
        # projection. Each owner keeps the original four independent GEMMs.
        received = torch.empty_like(heads, memory_format=torch.contiguous_format)
        dist.all_to_all_single(received, heads.contiguous(), group=self.group.device_group)
        partials = torch_npu.npu_grouped_matmul(
            list(received.chunk(self.group.world_size)), [w.t() for w in weights], split_item=0, group_type=-1
        )
        return self.fold_partials(partials)

    def replicated_mlp(self, mlp, tensor: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        import torch_npu

        up, down = weights
        projected = torch_npu.npu_grouped_matmul([tensor] * len(up), [w.t() for w in up], split_item=0, group_type=-1)
        partials = torch_npu.npu_grouped_matmul(
            [mlp.act_fn(y) for y in projected], [w.t() for w in down], split_item=0, group_type=-1
        )
        return self.fold_partials(partials)

    def fold_partials(self, partials: list[torch.Tensor]) -> torch.Tensor:
        per_peer = [part.flatten().split(self.bands) for part in partials]
        results = [
            _sum_order(band, order) for band, order in zip(zip(*per_peer, strict=True), self.orders, strict=True)
        ]
        return torch.cat(results).view_as(partials[0])


def native_residual(model, tensor: torch.Tensor, *, eligible_step: bool) -> RowParallelResidual | None:
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        _NATIVE_LINEAR_APPLY,
        _NATIVE_PROJECT_QKV,
        _NATIVE_ROW_FORWARDS,
        MiniMaxH3Attention,
        MiniMaxH3DiTBlock,
        MiniMaxH3MLP,
    )
    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import MiniMaxH3ImageNPUAttention

    tp = get_tp_group()
    rows, width = tensor.shape
    if tp.world_size != 4:
        return None
    autocast_dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else None
    key = (id(tp), rows, width, tensor.device, autocast_dtype)
    cache = getattr(model, "_native_residual_layouts", None)
    if cache is None:
        cache = model._native_residual_layouts = {}
    deterministic = os.environ.get("HCCL_DETERMINISTIC", "").lower() == "true"
    if not deterministic:
        logger.info_once("MiniMax H3 native row reduction requires HCCL_DETERMINISTIC=true")
    eligible = (
        eligible_step
        and tensor.device.type == "npu"
        and rows % 4 == 0
        and rows * width >= 4 * 192
        and (rows * width) % (4 * 64) == 0
        and tensor.dtype == torch.bfloat16
        and autocast_dtype in (None, torch.bfloat16)
        and deterministic
        and torch.npu.get_device_name(tensor.device.index) == "Ascend910B1"
        and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
        and hasattr(tp.device_group._get_backend(tensor.device), "get_hccl_comm_name")
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not any(
            layer._forward_hooks or layer._forward_pre_hooks or hasattr(layer, "_diffusion_lora_active_slices")
            for layer in model.modules()
        )
        and all(
            type(block) is MiniMaxH3DiTBlock
            and type(block.attn) in (MiniMaxH3Attention, MiniMaxH3ImageNPUAttention)
            and getattr(block.attn._project_qkv, "__func__", None) is _NATIVE_PROJECT_QKV
            and type(block.mlp) is MiniMaxH3MLP
            and getattr(block.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[MiniMaxH3DiTBlock]
            and getattr(block.attn.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[MiniMaxH3Attention]
            and getattr(block.mlp.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[MiniMaxH3MLP]
            and type(block.attn.qkv_proj) is QKVParallelLinear
            and type(block.mlp.fc1) is MergedColumnParallelLinear
            and all(
                getattr(layer.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[type(layer)]
                and not layer.gather_output
                and layer.tp_size == tp.world_size
                and layer.weight.is_contiguous()
                and all(size % 16 == 0 for size in layer.weight.shape)
                for layer in (block.attn.qkv_proj, block.mlp.fc1)
            )
            and block.attn.vdn is None
            and block.attn.to_gate_compress is None
            and all(
                type(layer) is RowParallelLinear
                and getattr(layer.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[RowParallelLinear]
                and layer.input_is_parallel
                and layer.reduce_results
                and layer.tp_size == tp.world_size
                for layer in (block.attn.out_proj, block.mlp.fc2)
            )
            and all(
                type(layer.quant_method) is UnquantizedLinearMethod
                and getattr(layer.quant_method.apply, "__func__", None) is _NATIVE_LINEAR_APPLY
                and layer.weight.device == tensor.device
                and layer.bias is None
                and layer.weight.is_contiguous()
                and torch_npu.get_npu_format(layer.weight) == 2  # ACL_FORMAT_ND
                and layer.weight.dtype == torch.bfloat16
                for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)
            )
            for block in model.blocks
        )
    )
    # A cached veto, an eviction and a local model override must produce
    # the same collective sequence on every peer. Also agree on dimensions.
    amp = int(autocast_dtype is not None)
    votes = torch.tensor(
        [eligible, key not in cache or cache[key] is not None, key in cache, rows, -rows, width, -width, amp, -amp],
        dtype=torch.int64,
        device="cpu",
    )
    dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    allowed, usable, all_cached, min_rows, neg_max_rows, min_width, neg_max_width, min_amp, neg_max_amp = votes.tolist()
    if not allowed or min_rows != -neg_max_rows or min_width != -neg_max_width or min_amp != -neg_max_amp:
        # A hook can update live weights during a fallback step. A fresh layout
        # makes the next native step revalidate any request-held snapshots.
        cache.clear()
        model._native_projection_replicas = None
        return None
    if not usable:
        return None
    if not all_cached:
        layout = RowParallelResidual(tp, rows=rows, width=width)
        if key not in cache and len(cache) >= 8:
            cache.pop(next(iter(cache)))
        cache[key] = layout if layout.verify(tensor) else None
        if tp.rank_in_group == 0:
            logger.info("MiniMax H3 native row reduction for %d x %d verified=%s", rows, width, cache[key] is not None)
    return cache[key]


def _same_weight_bits(source: torch.Tensor, snapshot: torch.Tensor) -> torch.Tensor:
    """Compare every byte, including NaN payloads and both signs of zero."""
    if source.shape != snapshot.shape or source.dtype != snapshot.dtype or source.device != snapshot.device:
        return source.new_zeros((), dtype=torch.bool)
    # The 910B vector compare handles 32-bit integers efficiently. The byte
    # view also supports an odd last dimension or an unaligned sliced weight.
    aligned = (
        source.shape[-1] * source.element_size() % 4 == 0
        and source.storage_offset() * source.element_size() % 4 == 0
        and snapshot.storage_offset() * snapshot.element_size() % 4 == 0
    )
    dtype = torch.int32 if aligned else torch.uint8
    return (source.contiguous().view(dtype) == snapshot.contiguous().view(dtype)).all()


class RequestProjectionReplicas:
    """A request holds immutable gathered weights while the model serves other requests."""

    def __init__(self) -> None:
        self.weights: dict[torch.nn.Module, tuple[torch.Tensor, ...]] = {}
        self._layout: RowParallelResidual | None = None

    def prepare(self, model, layout: RowParallelResidual, tensor: torch.Tensor) -> None:
        ready = torch.tensor(self._layout is layout, dtype=torch.int32, device="cpu")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=layout.group.cpu_group)
        if ready.item():
            return
        self._layout = layout
        self.weights = {}
        import torch_npu

        from vllm_omni.diffusion.layers.activation import SiluAndMul

        from ..minimax_h3_blocks import _NATIVE_ROW_FORWARDS

        group = layout.group
        saved = getattr(model, "_native_projection_replicas", None)
        previous = saved[2].copy() if saved and saved[0] is group and saved[1] == tensor.device else {}
        model._native_projection_replicas = None
        del saved
        eligible = callable(getattr(torch_npu, "npu_grouped_matmul", None)) and all(
            type(block.mlp.act_fn) is SiluAndMul
            and getattr(block.mlp.act_fn.forward, "__func__", None) is _NATIVE_ROW_FORWARDS[SiluAndMul]
            for block in model.blocks
        )
        capacity = 0
        if eligible:
            free = torch.npu.mem_get_info(tensor.device)[0]
            resident = sum(w.nbytes for shards in previous.values() for w in shards)
            capacity = (free + resident) // 2
        budget = torch.tensor(capacity, dtype=torch.int64, device="cpu")
        dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=group.cpu_group)
        remaining = int(budget.item())
        # These smaller attention matrices avoid exchanging the wide projected
        # residual. Keep them first when only part of the model fits.
        projections = [(b.attn, (b.attn.out_proj.weight,)) for b in model.blocks]
        projections.extend((b.mlp, (b.mlp.fc1.weight, b.mlp.fc2.weight)) for b in model.blocks)
        if not remaining:
            return
        verified = layout.verified_grouped_shapes(
            {tuple(w.shape) for _, weights in projections for w in weights}, tensor
        )
        layers = {}
        for layer, weights in projections:
            if any(tuple(w.shape) not in verified for w in weights):
                continue
            cost = group.world_size * sum(w.nbytes for w in weights)
            if cost > remaining:
                break
            remaining -= cost
            layers[layer] = weights
        if not layers:
            return

        # A mutation on any one peer invalidates the whole layer on every rank.
        # Validate the actual contents even for inference parameters, which lack
        # a version counter, and for writers that update a parameter through .data.
        try:
            missing = tensor.new_zeros((), dtype=torch.bool)
            flags = []
            for layer, weights in layers.items():
                cached = previous.get(layer, ())
                if len(cached) != len(weights):
                    flags.append(missing)
                    continue
                flags.append(
                    torch.stack(
                        [_same_weight_bits(w, packed[layout.rank]) for w, packed in zip(weights, cached, strict=True)]
                    ).all()
                )
            unchanged = torch.stack(flags).to(device="cpu", dtype=torch.int32)
        except torch.OutOfMemoryError:
            unchanged = torch.zeros(len(layers), dtype=torch.int32, device="cpu")
        dist.all_reduce(unchanged, op=dist.ReduceOp.MIN, group=group.cpu_group)
        for layer, valid in zip(layers, unchanged.tolist(), strict=True):
            if valid:
                self.weights[layer] = previous[layer]
        previous.clear()

        # Invalidated copies can still be pinned by another active request.
        # Limit new storage using current free memory on the smallest peer.
        # Reused snapshots need no fresh reservation.
        fresh_bytes = 0
        if len(self.weights) < len(layers):
            free = torch.npu.mem_get_info(tensor.device)[0]
            fresh = torch.tensor(free // 2, dtype=torch.int64, device="cpu")
            dist.all_reduce(fresh, op=dist.ReduceOp.MIN, group=group.cpu_group)
            fresh_bytes = int(fresh.item())
        for layer, weights in layers.items():
            if layer in self.weights:
                continue
            cost = group.world_size * sum(w.nbytes for w in weights)
            if cost > fresh_bytes:
                continue
            fresh_bytes -= cost
            buffers = None
            try:
                buffers = tuple(w.new_empty((group.world_size * w.shape[0], *w.shape[1:])) for w in weights)
            except torch.OutOfMemoryError:
                pass
            available = torch.tensor(buffers is not None, dtype=torch.int32, device="cpu")
            dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group.cpu_group)
            if not available.item():
                break
            assert buffers is not None
            for target, source in zip(buffers, weights, strict=True):
                dist.all_gather_into_tensor(target, source.contiguous(), group=group.device_group)
            self.weights[layer] = tuple(buf.view(-1, *w.shape) for buf, w in zip(buffers, weights, strict=True))
        model._native_projection_replicas = group, tensor.device, self.weights.copy()
