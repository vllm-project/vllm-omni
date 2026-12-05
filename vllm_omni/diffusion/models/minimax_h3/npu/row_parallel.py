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
        # AllReduceChunkMesh rounds each subrange up to 128 bytes (64 BF16
        # elements). The last subrange consumes the remaining elements.
        count = rows * width // 4
        chunk = ((count + 191) // 192) * 64
        self.bands = (chunk, min(chunk, count - chunk), max(0, count - 2 * chunk))
        self.orders = tuple(_peer_order(self.rank, band) for band in range(3))

    def verify(self, sample: torch.Tensor) -> bool:
        matches = torch.ones((), dtype=torch.bool, device=sample.device)
        for witness in _ORDER_WITNESSES:
            values = sample.new_tensor(witness)
            full = sample.new_full((self.rows, self.width), witness[self.rank])
            reference = self.shard(self.group.all_reduce(full)).flatten()
            for band, order in zip(reference.split(self.bands), self.orders, strict=True):
                matches &= (band.view(torch.int16) == _sum_order(values, order).view(torch.int16)).all()
        agreement = matches.to(device="cpu", dtype=torch.int32)
        dist.all_reduce(agreement, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(agreement.item())

    def shard(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.chunk(4, dim=0)[self.rank]

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        full = tensor.new_empty((self.rows, *tensor.shape[1:]))
        dist.all_gather_into_tensor(full, tensor.contiguous(), group=self.group.device_group)
        return full

    def column(self, layer, tensor: torch.Tensor) -> torch.Tensor:
        import torch_npu

        if self.comm_name is None:
            backend = self.group.device_group._get_backend(tensor.device)
            self.comm_name = backend.get_hccl_comm_name(self.rank)
        # The native collective feeds gathered token blocks to GEMM as they
        # arrive. Read the live projection weight on every call, including
        # after checkpoint reloads.
        result, _ = torch_npu.npu_all_gather_base_mm(
            tensor.contiguous(),
            layer.weight.t().contiguous(),
            self.comm_name,
            self.group.world_size,
            gather_output=False,
        )
        return result

    def row(self, layer, tensor: torch.Tensor) -> torch.Tensor:
        local = layer.quant_method.apply(layer, tensor, bias=None)
        received = torch.empty_like(local)
        dist.all_to_all_single(received, local, group=self.group.device_group)
        parts = received.view(4, -1)
        return torch.cat(
            [_sum_order(band, order) for band, order in zip(parts.split(self.bands, dim=1), self.orders, strict=True)]
        ).view(-1, self.width)

    def replicated_mlp(self, mlp, tensor: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        import torch_npu

        up, down = weights
        projected = torch_npu.npu_grouped_matmul([tensor] * len(up), [w.t() for w in up], split_item=0, group_type=-1)
        partials = torch_npu.npu_grouped_matmul(
            [mlp.act_fn(y) for y in projected], [w.t() for w in down], split_item=0, group_type=-1
        )
        per_peer = [part.flatten().split(self.bands) for part in partials]
        results = [
            _sum_order(band, order) for band, order in zip(zip(*per_peer, strict=True), self.orders, strict=True)
        ]
        return torch.cat(results).view_as(partials[0])


def native_residual(model, tensor: torch.Tensor) -> RowParallelResidual | None:
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear, UnquantizedLinearMethod

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3Attention,
        MiniMaxH3DiTBlock,
        MiniMaxH3MLP,
    )

    tp = get_tp_group()
    rows, width = tensor.shape
    if (
        tensor.device.type != "npu"
        or tp.world_size != 4
        or rows % 4
        or rows * width < 4 * 192
        or (rows * width) % (4 * 64)
        or tensor.dtype != torch.bfloat16
    ):
        return None
    key = (id(tp), rows, width, tensor.device)
    cache = getattr(model, "_native_residual_layouts", None)
    if cache is None:
        cache = model._native_residual_layouts = {}
    if key in cache and cache[key] is None:
        return None
    eligible = (
        os.environ.get("HCCL_DETERMINISTIC", "").lower() == "true"
        and torch.npu.get_device_name(tensor.device.index) == "Ascend910B1"
        and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
        and hasattr(tp.device_group._get_backend(tensor.device), "get_hccl_comm_name")
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.blocks.modules())
        and all(
            type(block) is MiniMaxH3DiTBlock
            and type(block.attn) is MiniMaxH3Attention
            and type(block.mlp) is MiniMaxH3MLP
            and getattr(block.forward, "__func__", None) is MiniMaxH3DiTBlock.forward
            and getattr(block.attn.forward, "__func__", None) is MiniMaxH3Attention.forward
            and getattr(block.mlp.forward, "__func__", None) is MiniMaxH3MLP.forward
            and all(
                getattr(layer.forward, "__func__", None) is ColumnParallelLinear.forward
                and not layer.gather_output
                and layer.tp_size == tp.world_size
                and layer.weight.is_contiguous()
                and all(size % 16 == 0 for size in layer.weight.shape)
                for layer in (block.attn.qkv_proj, block.mlp.fc1)
            )
            and block.attn.vdn is None
            and block.attn.to_gate_compress is None
            and all(
                getattr(layer.forward, "__func__", None) is RowParallelLinear.forward
                and layer.input_is_parallel
                and layer.reduce_results
                and layer.tp_size == tp.world_size
                for layer in (block.attn.out_proj, block.mlp.fc2)
            )
            and all(
                type(layer.quant_method) is UnquantizedLinearMethod
                and layer.weight.device == tensor.device
                and layer.bias is None
                and layer.weight.dtype == torch.bfloat16
                for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)
            )
            for block in model.blocks
        )
    )
    allowed = torch.tensor([eligible], dtype=torch.int32, device="cpu")
    dist.all_reduce(allowed, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    if not allowed.item():
        return None
    if key not in cache:
        layout = RowParallelResidual(tp, rows=rows, width=width)
        if len(cache) >= 8:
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


class RequestFFNReplicas:
    """A request holds immutable gathered weights while the model serves other requests."""

    def __init__(self) -> None:
        self.weights: dict[torch.nn.Module, tuple[torch.Tensor, torch.Tensor]] = {}
        self.prepared = False

    def prepare(self, model, layout: RowParallelResidual, tensor: torch.Tensor) -> None:
        if self.prepared:
            return
        self.prepared = True
        import torch_npu

        from vllm_omni.diffusion.layers.activation import SiluAndMul

        group = layout.group
        saved = getattr(model, "_native_ffn_replicas", None)
        previous = saved[2].copy() if saved and saved[0] is group and saved[1] == tensor.device else {}
        model._native_ffn_replicas = None
        del saved
        eligible = callable(getattr(torch_npu, "npu_grouped_matmul", None)) and all(
            type(block.mlp.act_fn) is SiluAndMul
            and getattr(block.mlp.act_fn.forward, "__func__", None) is SiluAndMul.forward
            for block in model.blocks
        )
        capacity = 0
        if eligible:
            free = torch.npu.mem_get_info(tensor.device)[0]
            resident = sum(up.nbytes + down.nbytes for up, down in previous.values())
            capacity = (free + resident) // 2
        budget = torch.tensor(capacity, dtype=torch.int64, device="cpu")
        dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=group.cpu_group)
        remaining = int(budget.item())
        layers = []
        for block in model.blocks:
            mlp = block.mlp
            cost = group.world_size * (mlp.fc1.weight.nbytes + mlp.fc2.weight.nbytes)
            if cost > remaining:
                break
            remaining -= cost
            layers.append(mlp)
        if not layers:
            return

        # A mutation on any one peer invalidates the whole layer on every rank.
        # Validate the actual contents even for inference parameters, which lack
        # a version counter, and for writers that update a parameter through .data.
        try:
            missing = tensor.new_zeros((), dtype=torch.bool)
            unchanged = torch.stack(
                [
                    _same_weight_bits(mlp.fc1.weight, previous[mlp][0][layout.rank])
                    & _same_weight_bits(mlp.fc2.weight, previous[mlp][1][layout.rank])
                    if mlp in previous
                    else missing
                    for mlp in layers
                ]
            ).to(device="cpu", dtype=torch.int32)
        except torch.OutOfMemoryError:
            unchanged = torch.zeros(len(layers), dtype=torch.int32, device="cpu")
        dist.all_reduce(unchanged, op=dist.ReduceOp.MIN, group=group.cpu_group)
        for mlp, valid in zip(layers, unchanged.tolist(), strict=True):
            if valid:
                self.weights[mlp] = previous[mlp]
        previous.clear()

        for mlp in layers:
            if mlp in self.weights:
                continue
            up, down = mlp.fc1.weight, mlp.fc2.weight
            buffers = None
            try:
                buffers = (
                    up.new_empty((group.world_size * up.shape[0], up.shape[1])),
                    down.new_empty((group.world_size * down.shape[0], down.shape[1])),
                )
            except torch.OutOfMemoryError:
                pass
            available = torch.tensor(buffers is not None, dtype=torch.int32, device="cpu")
            dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group.cpu_group)
            if not available.item():
                break
            assert buffers is not None
            for target, source in zip(buffers, (up, down), strict=True):
                dist.all_gather_into_tensor(target, source.contiguous(), group=group.device_group)
            self.weights[mlp] = buffers[0].view(-1, *up.shape), buffers[1].view(-1, *down.shape)
        model._native_ffn_replicas = group, tensor.device, self.weights.copy()
