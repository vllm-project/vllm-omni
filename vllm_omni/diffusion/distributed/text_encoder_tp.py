# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tensor parallelism for Hugging Face text encoders.

Diffusion pipelines usually load their text encoder with
``transformers.PreTrainedModel.from_pretrained`` and keep a full copy on every
DiT rank.  For large VLM encoders (e.g. the ~15 GB Qwen2.5-VL used by
Qwen-Image) that copy dominates per-device memory regardless of the DiT
parallel layout.

:func:`maybe_shard_text_encoder` shards such an encoder in place with the
model's own ``base_model_tp_plan`` (the plan transformers ships for its
``tp_plan="auto"`` support; :data:`_FALLBACK_TP_PLANS` supplies it for text
configs that ship none): ``colwise`` linears keep a slice of their output
features and ``rowwise`` linears keep a slice of their input features and
all-reduce their output.  Transformers attention reshapes projections with
``-1`` heads, so the attention modules work on the local heads unchanged.

``colwise_gather_output`` linears (Qwen3.5 Gated DeltaNet projections) keep a
slice of their output features and all-gather the output, so the recurrent
core still sees every head.  ``replicated*`` entries (per-head q/k norms) stay
whole.  With ``replicate_kv=True`` an encoder whose KV heads are fewer than the
TP size (GQA, e.g. 4 KV heads at TP8) keeps one whole KV head per rank, shared
by the ``tp_size / num_key_value_heads`` ranks that hold its query heads.

Requirements for the caller:

- shard before moving the encoder to the device, so the full copy never
  occupies device memory;
- every rank of a text-encoder TP group must run the encoder in lockstep with
  identical inputs (the encoder output is replicated across the group).
"""

from __future__ import annotations

from typing import Any

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import skip_init
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.distributed.parallel_state import get_text_encoder_tp_group

logger = init_logger(__name__)

# Plans for text configs whose transformers class ships no ``base_model_tp_plan``,
# keyed by ``model_type``. Qwen3-VL (Qwen-Image-2.1's encoder) uses the same
# decoder-layer projection names as Qwen2.5-VL; its per-head q/k RMSNorms run on
# ``head_dim`` and stay replicated.
_QWEN_DECODER_TP_PLAN = {
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.mlp.gate_proj": "colwise",
    "layers.*.mlp.up_proj": "colwise",
    "layers.*.mlp.down_proj": "rowwise",
}
_FALLBACK_TP_PLANS: dict[str, dict[str, str]] = {
    "qwen3_vl_text": _QWEN_DECODER_TP_PLAN,
}

_COLWISE = "colwise"
_ROWWISE = "rowwise"
_COLWISE_GATHER = "colwise_gather_output"
_SUPPORTED_STYLES = (_COLWISE, _ROWWISE, _COLWISE_GATHER)
_REPLICATED_PREFIX = "replicated"
_KV_PROJECTIONS = ("k_proj", "v_proj")


class RowShardedLinear(nn.Linear):
    """``nn.Linear`` holding an input-feature shard; all-reduces its output."""

    tp_group: GroupCoordinator

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        output = self.tp_group.all_reduce(F.linear(input_, self.weight))
        # Add the bias once, after the reduction.
        if self.bias is not None:
            output = output + self.bias
        return output


class GatherShardedLinear(nn.Linear):
    """``nn.Linear`` holding an output-feature shard; all-gathers its output."""

    tp_group: GroupCoordinator

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        return self.tp_group.all_gather(F.linear(input_, self.weight, self.bias), dim=-1)


class WeightGatherLinear(nn.Linear):
    """Gather output rows of a projection before the full-size linear operation.

    This trades weight traffic for the unsharded GEMM shape and reduction
    order. KV head counts and activations stay unchanged on every rank.
    """

    tp_group: GroupCoordinator

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        weight = self.tp_group.all_gather(self.weight, dim=0)
        bias = self.tp_group.all_gather(self.bias, dim=0) if self.bias is not None else None
        return F.linear(input_, weight, bias)


def _shard_linear(src: nn.Linear, style: str, group: GroupCoordinator, *, gather_weights: bool = False) -> nn.Linear:
    tp_size, tp_rank = group.world_size, group.rank_in_group
    if style in (_COLWISE, _COLWISE_GATHER):
        cls = GatherShardedLinear if style == _COLWISE_GATHER else nn.Linear
        if gather_weights:
            cls = WeightGatherLinear
        in_features, out_features = src.in_features, src.out_features // tp_size
        part = slice(tp_rank * out_features, (tp_rank + 1) * out_features)
        weight, bias = src.weight[part], None if src.bias is None else src.bias[part]
    else:
        cls, in_features, out_features = RowShardedLinear, src.in_features // tp_size, src.out_features
        part = slice(tp_rank * in_features, (tp_rank + 1) * in_features)
        weight, bias = src.weight[:, part], src.bias
    options = dict(bias=src.bias is not None, device=src.weight.device, dtype=src.weight.dtype)
    if src.weight.is_meta:
        dst = cls(in_features, out_features, **options)
    else:
        dst = skip_init(cls, in_features, out_features, **options)
        with torch.no_grad():
            dst.weight.copy_(weight)
            if bias is not None:
                dst.bias.copy_(bias)
    dst.requires_grad_(src.weight.requires_grad)
    if isinstance(dst, (RowShardedLinear, GatherShardedLinear, WeightGatherLinear)):
        dst.tp_group = group
    return dst


def _replicate_kv_linear(src: nn.Linear, head_dim: int, num_kv_heads: int, group: GroupCoordinator) -> nn.Linear:
    """Keep the single KV head this rank's query heads attend to (``tp_size > num_kv_heads``)."""
    kv_index = group.rank_in_group * num_kv_heads // group.world_size
    part = slice(kv_index * head_dim, (kv_index + 1) * head_dim)
    dst = skip_init(
        nn.Linear,
        src.in_features,
        head_dim,
        bias=src.bias is not None,
        device=src.weight.device,
        dtype=src.weight.dtype,
    )
    with torch.no_grad():
        dst.weight.copy_(src.weight[part])
        if src.bias is not None:
            dst.bias.copy_(src.bias[part])
    dst.requires_grad_(src.weight.requires_grad)
    return dst


def _find_tp_plan(model: nn.Module) -> tuple[dict[str, str], Any]:
    """Return the text model's ``base_model_tp_plan`` and the config owning it."""
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError(f"{type(model).__name__} has no Hugging Face config; text encoder TP is unsupported")
    candidates = []
    if hasattr(config, "get_text_config"):
        candidates.append(config.get_text_config(decoder=True))
    candidates.append(config)
    for cfg in candidates:
        plan = getattr(cfg, "base_model_tp_plan", None)
        if plan and any(style in _SUPPORTED_STYLES for style in plan.values()):
            return dict(plan), cfg
        fallback = _FALLBACK_TP_PLANS.get(getattr(cfg, "model_type", ""))
        if fallback:
            return dict(fallback), cfg
        if plan:
            return dict(plan), cfg
    raise ValueError(
        f"{type(model).__name__} does not define a base_model_tp_plan; text encoder TP is unsupported for this model"
    )


def _plan_regex(pattern: str) -> re.Pattern[str]:
    # Plan keys are relative to the base text model ("layers.*.self_attn.q_proj");
    # match them as a dotted suffix of the full module name.
    return re.compile(r"(?:^|\.)" + re.escape(pattern).replace(r"\*", r"\d+") + "$")


def _validate_tp_size(cfg: Any, tp_size: int, replicate_kv: bool = False) -> None:
    for attr in ("num_attention_heads", "num_key_value_heads"):
        value = getattr(cfg, attr, None)
        if value is None or value % tp_size == 0:
            continue
        # GQA with fewer KV heads than ranks: whole KV heads are replicated, which needs the
        # ranks to split evenly over them.
        if attr == "num_key_value_heads" and replicate_kv and tp_size % value == 0:
            continue
        raise ValueError(f"text_encoder_tp_size ({tp_size}) must divide the text encoder's {attr} ({value})")


def shard_text_encoder(
    model: nn.Module, group: GroupCoordinator, *, replicate_kv: bool = False, gather_weights: bool = False
) -> nn.Module:
    """Shard ``model``'s linears in place across ``group`` using its TP plan.

    ``replicate_kv`` lets the TP size exceed the number of KV heads (see module docstring).
    """
    tp_size = group.world_size
    if tp_size == 1:
        return model
    plan, plan_config = _find_tp_plan(model)
    # Replicated entries (per-head norms) stay whole: there is nothing to shard.
    plan = {pattern: style for pattern, style in plan.items() if not style.startswith(_REPLICATED_PREFIX)}
    unsupported = sorted({style for style in plan.values() if style not in _SUPPORTED_STYLES})
    if unsupported:
        raise NotImplementedError(
            f"{type(model).__name__} TP plan uses unsupported styles {unsupported}; "
            f"text encoder TP supports only {list(_SUPPORTED_STYLES)}"
        )
    if gather_weights:
        plan = dict.fromkeys(plan, _COLWISE)
    else:
        _validate_tp_size(plan_config, tp_size, replicate_kv)
    num_heads = plan_config.num_attention_heads
    num_kv_heads = getattr(plan_config, "num_key_value_heads", None) or num_heads
    head_dim = getattr(plan_config, "head_dim", None) or plan_config.hidden_size // num_heads
    kv_replicated = not gather_weights and num_kv_heads % tp_size != 0

    rules = [(_plan_regex(pattern), style) for pattern, style in plan.items()]
    targets: list[tuple[str, str]] = []
    for name, module in model.named_modules():
        for regex, style in rules:
            if regex.search(name):
                if type(module) is not nn.Linear:
                    raise NotImplementedError(
                        f"text encoder TP expects nn.Linear at {name!r}, got {type(module).__name__}"
                    )
                dim = module.in_features if style == _ROWWISE else module.out_features
                if kv_replicated and name.rpartition(".")[2] in _KV_PROJECTIONS:
                    targets.append((name, style))
                    break
                if dim % tp_size != 0:
                    raise ValueError(f"text_encoder_tp_size ({tp_size}) must divide {name} features ({dim})")
                targets.append((name, style))
                break
    if not targets:
        raise ValueError(f"no linear in {type(model).__name__} matched its TP plan; text encoder TP is unsupported")

    for name, style in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        src = getattr(parent, child_name)
        if kv_replicated and child_name in _KV_PROJECTIONS:
            setattr(parent, child_name, _replicate_kv_linear(src, head_dim, num_kv_heads, group))
            # One local KV head serves all of this rank's query heads.
            parent.num_key_value_groups = num_heads // tp_size
        else:
            setattr(parent, child_name, _shard_linear(src, style, group, gather_weights=gather_weights))

    logger.info(
        "Sharded %s across text-encoder TP group %s: %d linears",
        type(model).__name__,
        group.ranks,
        len(targets),
    )
    return model


def maybe_shard_text_encoder(model: nn.Module, od_config: Any, *, replicate_kv: bool = False) -> nn.Module:
    """Shard ``model`` if ``parallel_config.text_encoder_tp_size`` > 1."""
    parallel_config = getattr(od_config, "parallel_config", None)
    tp_size = int(getattr(parallel_config, "text_encoder_tp_size", 1) or 1)
    if tp_size == 1:
        return model
    return shard_text_encoder(model, get_text_encoder_tp_group(tp_size), replicate_kv=replicate_kv)
