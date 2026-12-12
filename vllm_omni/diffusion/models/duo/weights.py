# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fail-closed original Realization base and single fixed native-layout LoRA loading.

No adapter merging, framework reference imports, or implicit adapter stacking.
Adapter B uses the trained in-memory [Q;K;V]/[gate;up] layout,
not the raw base checkpoint's per-head QKV interleave.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MINIMAX_H3_FP32_PARAM_NAMES,
    _reorder_grouped_qkv_to_qkv,
)

from .kernels import lora_epilogue


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logical_weight_shape(module):
    """Checkpoint shape, never the rank-local parameter shape."""
    if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
        return (module.output_size, module.input_size)
    return tuple(module.weight.shape)


def local_column_rows(module, value):
    """Shard each packed logical projection independently, not the whole pack."""
    if isinstance(module, QKVParallelLinear):
        if module.total_num_kv_heads != module.total_num_heads:
            raise ValueError("Realization requires equal Q/K/V head counts")
        widths = [module.total_num_heads * module.head_size] * 3
    elif isinstance(module, MergedColumnParallelLinear):
        widths = module.output_sizes
    else:
        widths = [module.output_size]
    return torch.cat([part.chunk(module.tp_size, 0)[module.tp_rank] for part in value.split(widths, 0)], 0)


class FixedRealizationLoRALinear(nn.Module):
    """Preserve PEFT FP32 branch + output cast/add order and native tuple API."""

    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base_layer = base
        self.row_parallel = isinstance(base, RowParallelLinear) and base.tp_size > 1
        if self.row_parallel:
            a = a.chunk(base.tp_size, 1)[base.tp_rank].contiguous()
        elif isinstance(base, ColumnParallelLinear) and base.tp_size > 1 and not base.gather_output:
            b = local_column_rows(base, b)
        # Gather-output small replicated projections retain a full adapter B.
        # This preserves native base gather and PEFT add/cast semantics without
        # changing the shared linear module's collective contract.
        self.lora_a = nn.Parameter(a.to(device=base.weight.device).clone(), requires_grad=False)
        self.lora_b = nn.Parameter(b.to(device=base.weight.device).clone(), requires_grad=False)
        self.scale = scale

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, value):
        output, bias = self.base_layer(value)
        adapter_input = value
        if self.row_parallel and not self.base_layer.input_is_parallel:
            adapter_input = value.chunk(self.base_layer.tp_size, -1)[self.base_layer.tp_rank].contiguous()
        rank_hidden = torch.nn.functional.linear(adapter_input.float(), self.lora_a)
        if self.row_parallel:
            # Sum rank-space in FP32 BEFORE B; do not reduce cast local deltas
            # or combine LoRA with the BF16 base partial outputs.
            rank_hidden = tensor_model_parallel_all_reduce(rank_hidden)
        delta = torch.nn.functional.linear(rank_hidden, self.lora_b)
        # PEFT adds in adapter precision, then casts the result back. Casting
        # delta to BF16 BEFORE addition is NOT equivalent.
        return lora_epilogue(output, delta, self.scale), bias


def canonical_rope(arch):
    width = arch.rope_inv_freq_len
    return 1 / (10000 ** (torch.arange(0, 2 * width, 2, dtype=torch.float32, device="cpu") / (2 * width)))


def base_inventory(model):
    if getattr(model, "_realization_adapter_loaded", False):
        raise ValueError("Cannot reload base after adapter activation")
    params = {n: p for n, p in model.named_parameters() if n != "role_embeddings.weight"}
    params["rope.inv_freq"] = model.rope.inv_freq
    return params


@torch.no_grad()
def load_original_stream(model, weights):
    """Failure poisons load status; never permits forward with partial weights."""
    params = base_inventory(model)
    model._realization_base_loaded = False
    seen = set()
    for name, value in weights:
        if name not in params or name in seen:
            raise ValueError(f"Unexpected or duplicate Realization base tensor: {name}")
        target = params[name]
        module_name, _, field = name.rpartition(".")
        module = model.get_submodule(module_name)
        dtype = (
            torch.float32
            if name in MINIMAX_H3_FP32_PARAM_NAMES or name in ("rope.inv_freq", "role_embeddings.weight")
            else torch.bfloat16
        )
        shape = logical_weight_shape(module) if field == "weight" and target.ndim == 2 else tuple(target.shape)
        if field == "bias" and isinstance(module, ColumnParallelLinear):
            shape = (module.output_size,)
        if tuple(value.shape) != tuple(shape) or value.dtype != dtype or target.dtype != dtype:
            raise ValueError(f"Realization base shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite Realization base tensor: {name}")
        if name == "rope.inv_freq" and not torch.equal(value.cpu(), canonical_rope(model.arch)):
            raise ValueError("Realization base RoPE differs from canonical frequencies")
        if module_name.endswith(".attn.qkv_proj") and field in ("weight", "weight_scale"):
            value = _reorder_grouped_qkv_to_qkv(
                value,
                num_query_groups=model.arch.num_attention_heads,
                heads_per_group=1,
                head_dim=model.arch.attention_head_dim,
            )
        loader = getattr(target, "weight_loader", None)
        if loader is None:
            target.copy_(value.to(target.device))
        elif module_name.endswith(".mlp.fc1") and field in ("weight", "weight_scale"):
            gate, up = value.chunk(2, 0)
            loader(target, gate, 0)
            loader(target, up, 1)
        else:
            # Full logical tensors enter native loaders exactly once.
            loader(target, value)
        seen.add(name)
    if seen != set(params):
        raise ValueError(f"Missing Realization base tensors: {sorted(set(params) - seen)}")
    model.post_load_weights()
    model._realization_base_loaded = True
    return seen
