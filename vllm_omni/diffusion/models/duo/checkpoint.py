# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict BF16 Realization backbone loader and exported split-QKV causal-base student LoRA."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

from vllm_omni.diffusion.models.minimax_h3.fasth3 import _resolve_native_target
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MINIMAX_H3_FP32_PARAM_NAMES,
    _reorder_grouped_qkv_to_qkv,
)

from .bundle import DUO_CAUSAL_BASE_RELEASES, DUO_EXPECTED_LORA_MODULES, DuoBundlePlan, is_hex64
from .kernels import lora_epilogue, packed_lora_epilogue


def logical_weight_shape(module: nn.Module) -> tuple[int, ...]:
    """Checkpoint shape, never the rank-local parameter shape."""
    if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
        return (module.output_size, module.input_size)
    return tuple(module.weight.shape)


def local_column_rows(module: nn.Module, value: torch.Tensor) -> torch.Tensor:
    """Shard each packed logical projection independently, not the whole pack."""
    if isinstance(module, QKVParallelLinear):
        if module.total_num_kv_heads != module.total_num_heads:
            raise ValueError("Realization requires equal Q/K/V head counts")
        widths = [module.total_num_heads * module.head_size] * 3
    else:
        widths = module.output_sizes if isinstance(module, MergedColumnParallelLinear) else [module.output_size]
    return torch.cat([part.chunk(module.tp_size, 0)[module.tp_rank] for part in value.split(widths, 0)], 0)


def canonical_rope(arch) -> torch.Tensor:
    w = arch.rope_inv_freq_len
    return 1 / (10000 ** (torch.arange(0, 2 * w, 2, dtype=torch.float32, device="cpu") / (2 * w)))


def base_inventory(model: nn.Module) -> dict[str, torch.Tensor]:
    if getattr(model, "_realization_adapter_loaded", False):
        raise ValueError("Cannot reload base after adapter activation")
    params = {n: p for n, p in model.named_parameters() if n != "role_embeddings.weight"}
    params["rope.inv_freq"] = model.rope.inv_freq
    return params


@torch.no_grad()
def load_original_stream(model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    """Load the original BF16 MiniMax-H3 backbone strictly; failure poisons load status."""
    params, seen = base_inventory(model), set()
    model._realization_base_loaded = False
    for name, value in weights:
        if name not in params or name in seen:
            raise ValueError(f"Unexpected or duplicate Realization base tensor: {name}")
        target = params[name]
        mod_name, _, field = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        is_fp32 = name in MINIMAX_H3_FP32_PARAM_NAMES or name in ("rope.inv_freq", "role_embeddings.weight")
        dtype = torch.float32 if is_fp32 else torch.bfloat16
        if field == "weight" and target.ndim == 2:
            shape = logical_weight_shape(mod)
        elif field == "bias" and isinstance(mod, ColumnParallelLinear):
            shape = (mod.output_size,)
        else:
            shape = tuple(target.shape)
        if (
            tuple(value.shape) != tuple(shape)
            or value.dtype != dtype
            or target.dtype != dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Realization base shape/dtype/finiteness mismatch: {name}")
        if name == "rope.inv_freq" and not torch.equal(value.cpu(), canonical_rope(model.arch)):
            raise ValueError("Realization base RoPE differs from canonical frequencies")
        if mod_name.endswith(".attn.qkv_proj") and field == "weight":
            arch = model.arch
            value = _reorder_grouped_qkv_to_qkv(
                value, num_query_groups=arch.num_attention_heads, heads_per_group=1, head_dim=arch.attention_head_dim
            )
        if (loader := getattr(target, "weight_loader", None)) is None:
            target.copy_(value.to(target.device))
        elif mod_name.endswith(".mlp.fc1") and field == "weight":
            if value.shape[0] % 2:
                raise ValueError(f"Realization fc1 weight rows must be even: {name} {tuple(value.shape)}")
            for i, part in enumerate(value.chunk(2, 0)):
                loader(target, part, i)
        else:
            loader(target, value)
        seen.add(name)
    if seen != set(params):
        raise ValueError(f"Missing Realization base tensors: {sorted(set(params) - seen)}")
    model.post_load_weights()
    model._realization_base_loaded = True
    return seen


class FixedRealizationLoRALinear(nn.Module):
    """Preserve PEFT FP32 branch + output cast/add order and native tuple API."""

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.base_layer, self.scale = base, scale
        self.row_parallel = isinstance(base, RowParallelLinear) and base.tp_size > 1
        if self.row_parallel:
            a = a.chunk(base.tp_size, 1)[base.tp_rank].contiguous()
        elif isinstance(base, ColumnParallelLinear) and base.tp_size > 1 and not base.gather_output:
            b = local_column_rows(base, b)
        self.lora_a = nn.Parameter(a.to(device=base.weight.device).clone(), requires_grad=False)
        self.lora_b = nn.Parameter(b.to(device=base.weight.device).clone(), requires_grad=False)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    def forward(self, value: torch.Tensor):
        output, bias = self.base_layer(value)
        bl = self.base_layer
        inp = (
            value.chunk(bl.tp_size, -1)[bl.tp_rank].contiguous()
            if self.row_parallel and not bl.input_is_parallel
            else value
        )
        rh = F.linear(inp.float(), self.lora_a)
        if self.row_parallel:
            rh = tensor_model_parallel_all_reduce(rh)
        return lora_epilogue(output, F.linear(rh, self.lora_b), self.scale), bias


class SplitQKVRealizationLoRALinear(nn.Module):
    """Keep independent trained A/B per Q/K/V and native column TP shards."""

    def __init__(self, base: nn.Module, pairs: list[tuple[torch.Tensor, torch.Tensor]], scale: float) -> None:
        super().__init__()
        self.base_layer, self.scale = base, scale
        dev, tp = base.weight.device, getattr(base, "tp_size", 1)
        self.lora_a = nn.ParameterList([nn.Parameter(a.to(dev).clone(), requires_grad=False) for a, _ in pairs])
        self.lora_b = nn.ParameterList(
            [
                nn.Parameter(
                    (b.chunk(tp, 0)[base.tp_rank].contiguous() if tp > 1 else b).to(dev).clone(), requires_grad=False
                )
                for _, b in pairs
            ]
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    def forward(self, value: torch.Tensor):
        base, bias = self.base_layer(value)
        x = value.float()
        deltas = tuple(F.linear(F.linear(x, a), b) for a, b in zip(self.lora_a, self.lora_b, strict=True))
        return packed_lora_epilogue(base, deltas, self.scale), bias


def _local_lora_pairs(
    module: nn.Module, pairs: list[tuple[torch.Tensor, torch.Tensor]]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    weight, tp = module.weight, getattr(module, "tp_size", 1)
    if len(pairs) == 3:
        local = [(a, b.chunk(tp, 0)[module.tp_rank] if tp > 1 else b) for a, b in pairs]
        rows, cols = sum(b.shape[0] for _, b in local), local[0][0].shape[1]
    else:
        a, b = pairs[0]
        if isinstance(module, RowParallelLinear) and tp > 1:
            a = a.chunk(tp, 1)[module.tp_rank]
        elif isinstance(module, ColumnParallelLinear) and tp > 1:
            b = local_column_rows(module, b)
        local, rows, cols = [(a, b)], b.shape[0], a.shape[1]
    if (rows, cols) != tuple(weight.shape):
        raise ValueError(f"Merged LoRA shape mismatch: {(rows, cols)} vs {tuple(weight.shape)}")
    return local


def _validate_adapter_metadata(meta: dict[str, str], *, checkpoint_id: str, manifest_sha256: str) -> None:
    req = (
        ("layout", "diffusers_split_qkv"),
        ("stage", "causal"),
        ("rank", "128"),
        ("alpha", "128"),
        ("role_embedding", "false"),
        ("checkpoint_id", checkpoint_id),
        ("source_manifest_sha256", manifest_sha256),
    )
    for k, v in req:
        if meta.get(k) != v:
            raise ValueError(f"Adapter {k} mismatch: expected {v!r}")
    try:
        steps, shift = int(meta["sampling_steps"]), float(meta["flow_shift"])
    except (KeyError, ValueError) as exc:
        raise ValueError("Missing or invalid causal sampling_steps/flow_shift adapter metadata") from exc
    if steps != 50 or not math.isfinite(shift) or shift != 1.0:
        raise ValueError(f"Adapter causal schedule mismatch: expected (50, 1.0), got ({steps}, {shift})")


@torch.no_grad()
def load_training_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    plan: DuoBundlePlan | None = None,
    expected_checkpoint_id: str | None = None,
    expected_manifest_sha256: str | None = None,
    target_modules: Sequence[str] | None = None,
    rank: int = 128,
    alpha: int = 128,
    role_embedding: bool = False,
    merge: bool = False,
) -> None:
    if type(merge) is not bool:
        raise ValueError("Training adapter merge flag must be explicit bool")
    if not getattr(model, "_realization_base_loaded", False) or getattr(model, "_realization_adapter_loaded", False):
        raise ValueError("Training adapter requires complete base and cannot be stacked")
    if plan is not None:
        expected_checkpoint_id, expected_manifest_sha256 = plan.release_name, plan.complete_manifest_sha256
        target_modules, rank, alpha, role_embedding = (
            plan.lora_modules,
            plan.lora_rank,
            plan.lora_alpha,
            plan.role_embedding,
        )
    if type(expected_checkpoint_id) is not str or expected_checkpoint_id not in DUO_CAUSAL_BASE_RELEASES:
        raise ValueError(f"Adapter requires mandatory causal-base checkpoint_id, got {expected_checkpoint_id!r}")
    if not is_hex64(expected_manifest_sha256):
        raise ValueError("Adapter requires mandatory 64-hex source_manifest_sha256 binding")
    assert isinstance(expected_manifest_sha256, str)
    if type(rank) is not int or type(alpha) is not int or rank != 128 or alpha != 128 or role_embedding is not False:
        raise ValueError("Exported causal student requires rank=alpha=128 and role_embedding=False")
    if target_modules is not None and (
        len(target_modules) != 317 or tuple(sorted(target_modules)) != DUO_EXPECTED_LORA_MODULES
    ):
        raise ValueError("Adapter requires the exact 317 Duo causal logical targets")

    grouped: dict[str, list[tuple[str, str]]] = {}
    for target in DUO_EXPECTED_LORA_MODULES:
        if (resolved := _resolve_native_target(target)) is None:
            raise ValueError(f"Unmapped Duo causal LoRA target: {target}")
        grouped.setdefault(resolved[0], []).append((target, resolved[1]))
    named_mods, qkv = dict(model.named_modules()), {"q": 0, "k": 1, "v": 2}
    modules: dict[str, tuple[nn.Module, list[tuple[str, str]]]] = {}
    for native, items in grouped.items():
        if (mod := named_mods.get(native)) is None or not hasattr(mod, "weight") or mod.weight.ndim != 2:
            raise ValueError(f"Model does not expose all 317 Duo causal LoRA targets (missing {native})")
        modules[native] = (mod, sorted(items, key=lambda it: qkv[it[1]]) if len(items) == 3 else items)

    expected = {"role_embeddings.weight"} | {
        f"{t}.lora_{s}.default.weight" for t in DUO_EXPECTED_LORA_MODULES for s in ("A", "B")
    }
    replacements: dict[str, nn.Module] = {}
    staged_merge: list[tuple[nn.Module, list[tuple[torch.Tensor, torch.Tensor]]]] = []
    scale = alpha / rank
    with safe_open(str(path), framework="pt", device="cpu") as src:
        _validate_adapter_metadata(
            src.metadata() or {}, checkpoint_id=expected_checkpoint_id, manifest_sha256=expected_manifest_sha256
        )
        if set(src.keys()) != expected:
            miss = sorted(expected - set(src.keys()))[:4]
            raise ValueError(f"Training adapter inventory mismatch (expected 635): missing={miss}")
        for name, (module, items) in modules.items():
            rows, cols = logical_weight_shape(module)
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for target, layout in items:
                a = src.get_tensor(f"{target}.lora_A.default.weight")
                b = src.get_tensor(f"{target}.lora_B.default.weight")
                if a.shape != (rank, cols) or b.shape != (rows // len(items), rank):
                    raise ValueError(f"Training adapter geometry mismatch: {target}")
                if not (a.dtype == b.dtype == torch.float32 and torch.isfinite(a).all() and torch.isfinite(b).all()):
                    raise ValueError(f"Training adapter requires finite FP32: {target}")
                if layout == "swap_halves":
                    value, gate = b.chunk(2, dim=0)
                    b = torch.cat((gate, value), dim=0).contiguous()
                pairs.append((a, b))
            if merge:
                staged_merge.append((module, _local_lora_pairs(module, pairs)))
            else:
                cls = SplitQKVRealizationLoRALinear if len(pairs) == 3 else FixedRealizationLoRALinear
                replacements[name] = cls(module, pairs, scale) if len(pairs) == 3 else cls(module, *pairs[0], scale)
        role = src.get_tensor("role_embeddings.weight")
        if (
            role.shape != model.role_embeddings.weight.shape
            or role.dtype != torch.float32
            or not torch.isfinite(role).all()
        ):
            raise ValueError("Invalid student role embedding tensor")

    if merge:
        model._realization_base_loaded = False  # Poison through all mutations so failure cannot retry/double-merge.
        for module, local_pairs in staged_merge:
            w = module.weight
            parts = [torch.matmul(b.to(w.device), a.to(w.device)) * scale for a, b in local_pairs]
            merged = (w.data.float() + (torch.cat(parts, dim=0) if len(parts) > 1 else parts[0])).to(w.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError(f"Merged LoRA weight overflowed to nonfinite values for dtype {w.dtype}")
            w.data.copy_(merged)
    else:
        for name, replacement in replacements.items():
            model.set_submodule(name, replacement)
    model.role_embeddings.weight.copy_(role.to(model.role_embeddings.weight.device))
    model.role_embedding_enabled = False
    if hasattr(model, "invalidate_adaln_cache"):
        model.invalidate_adaln_cache()
    model._realization_base_loaded = model._realization_adapter_loaded = True
