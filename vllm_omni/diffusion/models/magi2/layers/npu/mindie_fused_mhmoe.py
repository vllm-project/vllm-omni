# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Thin adapter between MAGI-2 MHMoE layers and MindIE-SD fused_mhmoe.

This module intentionally does not import :mod:`mindiesd` at import time.
The dependency is resolved lazily when an adapter is constructed.
"""

from __future__ import annotations

import logging
import os
import weakref
from typing import Any

import torch

try:  # normal package import
    from ...mhmoe_quant import (
        SHARED_SHAPES,
        STATE_KEYS,
        quant_buffer_name,
        quantize_mhmoe_layer_weights,
        validate_mhmoe_quant_config,
    )
except ImportError:  # standalone file-based loading used by the CPU adapter tests
    import importlib.util as _importlib_util
    from pathlib import Path as _Path

    _quant_spec = _importlib_util.spec_from_file_location(
        "magi2_mhmoe_quant_for_adapter",
        _Path(__file__).resolve().parents[2] / "mhmoe_quant.py",
    )
    if _quant_spec is None or _quant_spec.loader is None:  # pragma: no cover
        raise
    _quant_module = _importlib_util.module_from_spec(_quant_spec)
    _quant_spec.loader.exec_module(_quant_module)
    SHARED_SHAPES = _quant_module.SHARED_SHAPES
    STATE_KEYS = _quant_module.STATE_KEYS
    quant_buffer_name = _quant_module.quant_buffer_name
    quantize_mhmoe_layer_weights = _quant_module.quantize_mhmoe_layer_weights
    validate_mhmoe_quant_config = _quant_module.validate_mhmoe_quant_config

logger = logging.getLogger(__name__)

FUSED_MHMOE_ENV = "VLLM_OMNI_MAGI2_MINDIE_FUSED_MHMOE"
# Development isolation default: S01-S07 stay off unless explicitly enabled.
# Flip to True only at the final M5 acceptance before delivery.
_DEV_DEFAULT_ENABLED = False

_TRUE_VALUES = frozenset({"1", "true", "on", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "off", "no"})
_HEAD_PARALLEL_GROUP_CACHE: dict[tuple, tuple[Any, ...]] = {}


def _weak_or_strong(obj: Any) -> Any:
    """Return a zero-strong-ref accessor for ``obj`` when weakref is supported.

    Production layers are ``nn.Module`` instances and support weak references;
    lightweight test doubles (e.g. ``SimpleNamespace``) do not, so keep a callable
    closure for them.  The adapter itself never caches tensors here, so neither
    variant pins device storage on its own.
    """
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


class _BoundFusedView:
    """Transient, per-device view of the owning layers' live tensors.

    Deliberately a plain class (not a dataclass) so the test harness can load
    this module through ``spec_from_file_location`` without registering it in
    ``sys.modules``.
    """

    __slots__ = (
        "signature",
        "router_weight",
        "expert_bias",
        "weight_refs",
        "split_weight",
        "split_bias",
        "merge_weight",
        "merge_bias",
        "shared_fc1",
        "shared_fc2",
        "modality_fc1",
        "modality_fc2",
        "quant_shared_fc1",
        "quant_shared_fc1_scale",
        "quant_shared_fc2",
        "quant_shared_fc2_scale",
    )

    def __init__(
        self,
        *,
        signature: tuple[Any, ...],
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor | None,
        weight_refs: dict[str, Any],
    ) -> None:
        self.signature = signature
        self.router_weight = router_weight
        self.expert_bias = expert_bias
        self.weight_refs = weight_refs
        self.split_weight: Any = None
        self.split_bias: torch.Tensor | None = None
        self.merge_weight: Any = None
        self.merge_bias: torch.Tensor | None = None
        self.shared_fc1: torch.Tensor | None = None
        self.shared_fc2: torch.Tensor | None = None
        self.modality_fc1: torch.Tensor | None = None
        self.modality_fc2: torch.Tensor | None = None
        self.quant_shared_fc1: torch.Tensor | None = None
        self.quant_shared_fc1_scale: torch.Tensor | None = None
        self.quant_shared_fc2: torch.Tensor | None = None
        self.quant_shared_fc2_scale: torch.Tensor | None = None


def fused_mhmoe_enabled() -> bool:
    """Return whether the fused_mhmoe path is enabled for this process.

    Unset/empty uses the development default (off).  Invalid values raise
    ``ValueError`` instead of being silently treated as enabled or disabled.
    """
    raw = os.environ.get(FUSED_MHMOE_ENV)
    if raw is None or not raw.strip():
        return _DEV_DEFAULT_ENABLED
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{FUSED_MHMOE_ENV} must be one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}, got {raw!r}")


def _load_fused_mhmoe_entry():
    """Lazily resolve ``mindiesd.fused_mhmoe``; never swallow missing deps."""
    try:
        import mindiesd
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(
            "MindIE-SD with the fused_mhmoe entry is required when "
            f"{FUSED_MHMOE_ENV} is enabled; install MindIE-SD or set "
            f"{FUSED_MHMOE_ENV}=0 to use the original NPU path"
        ) from exc
    entry = getattr(mindiesd, "fused_mhmoe", None)
    if entry is None or not callable(entry):
        raise ImportError(
            "The installed MindIE-SD does not export fused_mhmoe; upgrade MindIE-SD "
            f"or set {FUSED_MHMOE_ENV}=0 to use the original NPU path"
        )
    return mindiesd, entry


def _resolve_head_parallel_config(
    mindiesd: Any,
    *,
    world_size: int,
    rank: int,
    head_group: int,
) -> Any:
    """Build the MindIE-SD HEAD-parallel config and cache the exchange group."""

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "HEAD parallel adapter requires an initialized torch.distributed process group; "
            "pass parallel_config explicitly for offline validation"
        )
    if dist.get_world_size() != world_size or dist.get_rank() != rank:
        raise ValueError(
            "HEAD parallel layer rank mapping must match torch.distributed: layer expects "
            f"world_size={world_size}, rank={rank}, distributed has world_size={dist.get_world_size()}, "
            f"rank={dist.get_rank()}"
        )
    layout = mindiesd.MHMoEParallelConfig(
        world_size=world_size,
        head_group=head_group,
        rank=rank,
    )
    exchange_ranks = layout.exchange_groups()
    cache_key = (world_size, head_group, exchange_ranks)
    cached = _HEAD_PARALLEL_GROUP_CACHE.get(cache_key)
    if cached is None:
        # Every rank creates the complete deterministic set in the same order.
        cached = tuple(dist.new_group(ranks=list(group)) for group in exchange_ranks)
        _HEAD_PARALLEL_GROUP_CACHE[cache_key] = cached
    return mindiesd.MHMoEParallelConfig(
        world_size=world_size,
        head_group=head_group,
        rank=rank,
        exchange_group=cached[layout.position],
    )


class MindieFusedMHMoEAdapter:
    """BF16 parameter/weight mapping for one MAGI-2 MHMoE layer.

    The adapter never owns a long-lived tensor reference.  It holds weak
    references to the owning layer (and the optional full layer) and resolves
    detached, zero-copy views on demand from whatever tensors are currently
    attached to those layers.  When the owning module moves devices (for
    example ``transformer.to("cpu")`` inside the conditioning memory window),
    ``release_device_state`` drops the cached views so the old NPU storages can
    actually be freed; the next forward rebuilds the views from the new device.
    """

    def __init__(
        self,
        *,
        mh_config: Any,
        fused_entry: Any,
        layer: Any,
        parallel_config: Any = None,
        local_heads: int | None = None,
        mindiesd: Any = None,
        full_layer: Any = None,
        head_range: tuple[int, int] | None = None,
        expert_bias_source: str | None = None,
        quant_config: Any = None,
        layer_id: int | None = None,
    ) -> None:
        self.mh_config = mh_config
        self.quant_config = quant_config
        self.parallel_config = parallel_config
        self.local_heads = int(local_heads if local_heads is not None else mh_config.num_heads)
        self.expert_bias_source = expert_bias_source
        self.layer_id = layer_id
        self._fused_entry = fused_entry
        self._mindiesd = mindiesd
        self._layer_ref = _weak_or_strong(layer)
        self._full_layer_ref = _weak_or_strong(full_layer)
        self._head_range = head_range
        self._expert_range = (0, self.local_heads * int(mh_config.num_experts))
        self._view: _BoundFusedView | None = None
        self._unavailable_warned = False
        self._active_logged = False

    @staticmethod
    def _resolve_bias(layer: Any) -> tuple[torch.Tensor, str] | tuple[None, None]:
        raw_source = (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower()
        # Keep exact parity with the native layer: only "main" selects the main
        # bias tensor; any other value uses the EMA tensor.
        source = "main" if raw_source == "main" else "ema"
        attr = "expert_bias" if source == "main" else "expert_bias_ema"
        router = getattr(layer, "router", None)
        bias = getattr(router, attr, None) if router is not None else None
        if bias is None:
            return None, None
        if not isinstance(bias, torch.Tensor):
            raise TypeError(f"layer.router.{attr} must be a torch.Tensor, got {type(bias).__name__}")
        return bias, source

    @classmethod
    def from_layer(cls, layer: Any, *, parallel_config: Any = None) -> MindieFusedMHMoEAdapter:
        """Validate a layer and build BF16 weight views without copying weights."""
        mindiesd, entry = _load_fused_mhmoe_entry()
        config = layer.config

        raw_quant_config = getattr(layer, "mhmoe_quant_config", None)
        quant_config = None
        if raw_quant_config is not None:
            # omni owns the MAGI-2 quantization business logic; MindIE-SD only
            # consumes the already packed weights/scales.
            quant_config = validate_mhmoe_quant_config(raw_quant_config)
        quant_state_present = getattr(layer, quant_buffer_name("w_down_scale"), None) is not None
        needs_bf16_moe = quant_config is None or not quant_state_present

        w_gate = getattr(layer, "W_gate", None)
        if needs_bf16_moe:
            if not isinstance(w_gate, torch.Tensor):
                raise TypeError(f"layer.W_gate must be a torch.Tensor, got {type(w_gate).__name__}")
            if w_gate.dtype != torch.bfloat16:
                raise ValueError(f"layer.W_gate must be torch.bfloat16, got {w_gate.dtype}")
        elif w_gate is not None and not isinstance(w_gate, torch.Tensor):
            raise TypeError(f"layer.W_gate must be a torch.Tensor or None, got {type(w_gate).__name__}")

        num_heads = int(layer.num_heads)
        num_experts = int(layer.num_experts)
        top_k = int(layer.top_k)
        d_head = int(layer.d_head)
        d_expert = int(layer.d_expert)
        hidden_size = int(config.hidden_size)
        if num_heads * d_head != hidden_size:
            raise ValueError(
                f"layer config mismatch: num_heads*d_head={num_heads * d_head} != hidden_size={hidden_size}"
            )
        if config.params_dtype != torch.bfloat16:
            raise ValueError(f"adapter only supports torch.bfloat16 weights, got {config.params_dtype}")

        if parallel_config is not None and not isinstance(parallel_config, mindiesd.MHMoEParallelConfig):
            raise TypeError(
                f"parallel_config must be a mindiesd.MHMoEParallelConfig, got {type(parallel_config).__name__}"
            )
        declared_head_groups = int(getattr(config, "head_parallel_size", 1) or 1)
        if parallel_config is None and declared_head_groups > 1:
            group = getattr(layer, "ep_group", None)
            if group is None or not hasattr(group, "world_size") or not hasattr(group, "rank"):
                raise ValueError(
                    "layer must expose ep_group.world_size/rank to auto-build the HEAD-parallel process group"
                )
            parallel_config = _resolve_head_parallel_config(
                mindiesd,
                world_size=int(group.world_size),
                rank=int(group.rank),
                head_group=declared_head_groups,
            )
        head_parallel = parallel_config is not None and int(parallel_config.head_group) > 1
        if head_parallel and declared_head_groups > 1 and declared_head_groups != parallel_config.head_group:
            raise ValueError(
                f"layer.config.head_parallel_size={declared_head_groups} does not match "
                f"parallel_config.head_group={parallel_config.head_group}"
            )

        # The layer may already be sharded across heads by the native EP path
        # (``_local_forward`` receives only this rank's heads).  Without HEAD
        # parallel routing runs on the local head slice; with HEAD parallel it
        # receives all global heads and exchanges head blocks internally.
        local_heads_field = int(getattr(layer, "local_num_heads", num_heads))
        if head_parallel:
            head_group = int(parallel_config.head_group)
            if num_heads % head_group:
                raise ValueError(f"layer num_heads={num_heads} must be divisible by head_group={head_group}")
            local_heads = num_heads // head_group
            if local_heads_field != local_heads:
                raise ValueError(
                    f"layer.local_num_heads={local_heads_field} != num_heads/head_group={local_heads} for HEAD parallel"
                )
        else:
            local_heads = local_heads_field
            if local_heads < 1 or local_heads > num_heads:
                raise ValueError(f"layer.local_num_heads must be in [1, {num_heads}], got {local_heads}")
        total = local_heads * num_experts
        declared_local = int(getattr(layer, "local_flatten_num_experts", total))
        if declared_local != total:
            raise ValueError(f"layer.local_flatten_num_experts={declared_local} != local_num_heads*num_experts={total}")
        routed_rows = total
        if w_gate is not None and w_gate.shape[0] != total:
            raise ValueError(
                f"layer.W_gate has {w_gate.shape[0]} flattened experts, expected local_num_heads*num_experts={total}"
            )
        if head_parallel:
            expected_gate_shape = (routed_rows, d_head, d_expert)
            expected_down_shape = (routed_rows, d_expert, d_head)
            if w_gate is not None:
                if tuple(w_gate.shape) != expected_gate_shape:
                    raise ValueError(
                        f"layer.W_gate shape must be {expected_gate_shape} in HEAD parallel, got {tuple(w_gate.shape)}"
                    )
                for name, expected_shape in (
                    ("W_up", expected_gate_shape),
                    ("W_down", expected_down_shape),
                ):
                    tensor = getattr(layer, name, None)
                    if not isinstance(tensor, torch.Tensor):
                        raise TypeError(f"layer.{name} must be a torch.Tensor, got {type(tensor).__name__}")
                    if tuple(tensor.shape) != expected_shape:
                        raise ValueError(
                            f"layer.{name} shape must be {expected_shape} in HEAD parallel, got {tuple(tensor.shape)}"
                        )

        mindiesd_config = mindiesd.MHMoEConfig(
            num_heads=num_heads if head_parallel else local_heads,
            head_dim=d_head,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=d_expert,
            score_func=str(config.score_func),
            route_norm=bool(config.route_norm),
            route_scale=float(config.route_scale),
        )
        if head_parallel:
            parallel_config.validate_for(mindiesd_config)

        _, bias_source = cls._resolve_bias(layer)
        group_id = int(parallel_config.group_id) if head_parallel else 0
        head_range = (group_id * local_heads, (group_id + 1) * local_heads)
        layer_id = getattr(layer, "layer_id", None)

        router_weight = layer.gate
        if not isinstance(router_weight, torch.Tensor):
            raise TypeError(f"layer.gate must be a torch.Tensor, got {type(router_weight).__name__}")
        if head_parallel and tuple(router_weight.shape) != (total, d_head):
            raise ValueError(
                f"layer.gate shape must be {(total, d_head)} in HEAD parallel, got {tuple(router_weight.shape)}"
            )

        # T3/S05: lift the fused_mhmoe call boundary to Magi2MultiHeadMoELayer;
        # split/merge linear and shared/modality experts run inside fused_mhmoe.
        full_layer = getattr(layer, "full_layer", None)
        if full_layer is None:
            raise ValueError("fused_mhmoe requires the owning Magi2MultiHeadMoELayer full_layer")
        # Eager validation only: these detached values are transient locals
        # and are re-resolved from the live layer on every forward.
        split_weight, _ = cls._linear_weight("split_linear", getattr(full_layer, "split_linear", None), hidden_size)
        cls._linear_weight("merge_linear", getattr(full_layer, "merge_linear", None), hidden_size)
        if needs_bf16_moe:
            cls._shared_weight_pair(
                full_layer,
                "shared_expert_fc1",
                "shared_expert_fc2",
                expected_experts=1,
                device=split_weight.device,
            )
            cls._shared_weight_pair(
                full_layer,
                "modality_specific_shared_expert_fc1",
                "modality_specific_shared_expert_fc2",
                expected_experts=3,
                device=split_weight.device,
            )
        if quant_state_present:
            cls._validate_quant_state_tensors(layer, routed_rows)

        return cls(
            mh_config=mindiesd_config,
            fused_entry=entry,
            layer=layer,
            full_layer=full_layer,
            parallel_config=parallel_config if head_parallel else None,
            local_heads=local_heads,
            mindiesd=mindiesd,
            head_range=head_range,
            expert_bias_source=bias_source,
            quant_config=quant_config,
            layer_id=layer_id,
        )

    @staticmethod
    def _validate_quant_state_tensors(layer: Any, routed_rows: int) -> None:
        expected: dict[str, tuple[int, ...]] = {
            "w_gate_q": (routed_rows, 1280, 128),
            "w_gate_scale": (routed_rows, 1280, 8),
            "w_up_q": (routed_rows, 1280, 128),
            "w_up_scale": (routed_rows, 1280, 8),
            "w_down_q": (routed_rows, 256, 640),
            "w_down_scale": (routed_rows, 256, 40),
        }
        expected.update(SHARED_SHAPES)
        for key in STATE_KEYS:
            tensor = getattr(layer, quant_buffer_name(key), None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"quantized layer is missing buffer {quant_buffer_name(key)} ({type(tensor).__name__})"
                )
            if tuple(tensor.shape) != expected[key]:
                raise ValueError(f"quantized buffer {key} shape must be {expected[key]}, got {tuple(tensor.shape)}")
            if tensor.dtype != torch.uint8:
                raise ValueError(f"quantized buffer {key} must be torch.uint8, got {tensor.dtype}")

    @staticmethod
    def _linear_weight(name: str, module: Any, hidden_size: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if module is None:
            raise ValueError(f"full pipeline requires Magi2MultiHeadMoELayer.{name}")
        tp_group = getattr(module, "tp_group", None)
        if tp_group is not None and int(getattr(tp_group, "world_size", 1)) != 1:
            raise ValueError(
                "fused_mhmoe full pipeline requires TP=1 for split/merge linear "
                f"(HEAD parallel is orthogonal to TP); {name} has tp world_size={tp_group.world_size}"
            )
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"full pipeline {name}.weight must be a torch.Tensor")
        if tuple(weight.shape) != (hidden_size, hidden_size):
            raise ValueError(
                f"full pipeline {name}.weight shape must be {(hidden_size, hidden_size)}, got {tuple(weight.shape)}"
            )
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError(f"full pipeline {name}.weight must be contiguous bfloat16")
        bias = getattr(module, "bias", None)
        if bias is not None:
            if not isinstance(bias, torch.Tensor):
                raise TypeError(f"full pipeline {name}.bias must be a torch.Tensor or None")
            if tuple(bias.shape) != (hidden_size,) or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
                raise ValueError(f"full pipeline {name}.bias must be contiguous bf16 [hidden]")
            bias = bias.detach()
        # detach() keeps the original storage (no long-lived copy).
        return weight.detach(), bias

    @staticmethod
    def _shared_weight_pair(
        full_layer: Any,
        fc1_name: str,
        fc2_name: str,
        *,
        expected_experts: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fc1 = getattr(full_layer, fc1_name, None)
        fc2 = getattr(full_layer, fc2_name, None)
        if fc1 is None or fc2 is None:
            raise ValueError(f"full pipeline requires Magi2MultiHeadMoELayer.{fc1_name}/{fc2_name}")
        if getattr(fc1, "bias", None) is not None or getattr(fc2, "bias", None) is not None:
            raise ValueError(f"full pipeline shared experts {fc1_name}/{fc2_name} must be bias-free")
        if (
            int(getattr(fc1, "num_experts", 1)) != expected_experts
            or int(getattr(fc2, "num_experts", 1)) != expected_experts
        ):
            raise ValueError(
                f"full pipeline {fc1_name} expects {expected_experts} experts, "
                f"got {getattr(fc1, 'num_experts', 1)}/{getattr(fc2, 'num_experts', 1)}"
            )
        w1 = fc1.weight
        w2 = fc2.weight
        expected_w1 = (expected_experts * 2560, 3072)
        expected_w2 = (expected_experts * 3072, 1280)
        if tuple(w1.shape) != expected_w1 or tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"full pipeline {fc1_name}/{fc2_name} weights must be {expected_w1}/{expected_w2}, "
                f"got {tuple(w1.shape)}/{tuple(w2.shape)}"
            )
        for tensor in (w1, w2):
            if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
                raise ValueError(f"full pipeline shared weights {fc1_name}/{fc2_name} must be contiguous bf16")
            if tensor.device != device:
                raise ValueError(
                    f"full pipeline shared weights {fc1_name}/{fc2_name} are on {tensor.device}, expected {device}"
                )
        return w1.detach(), w2.detach()

    # ------------------------------------------------------- lazy device bind
    @staticmethod
    def _tensor_key(tensor: Any) -> tuple[Any, ...] | None:
        if not isinstance(tensor, torch.Tensor):
            return None
        return (int(tensor.data_ptr()), str(tensor.device))

    def _resolve_layer(self) -> Any:
        layer = self._layer_ref() if self._layer_ref is not None else None
        if layer is None:
            raise RuntimeError("fused_mhmoe adapter's owning MHMoE layer is no longer alive")
        return layer

    def _resolve_full_layer(self) -> Any:
        full = self._full_layer_ref() if self._full_layer_ref is not None else None
        if full is None:
            raise RuntimeError("fused_mhmoe adapter's owning full MoE layer is no longer alive")
        return full

    def _collect_sources(self) -> dict[str, Any]:
        """Read the live tensors from the owning layers (never cached here)."""
        layer = self._resolve_layer()
        sources: dict[str, Any] = {
            "w_gate": getattr(layer, "W_gate", None),
            "w_up": getattr(layer, "W_up", None),
            "w_down": getattr(layer, "W_down", None),
            "router": getattr(layer, "gate", None),
            "bias": None,
        }
        router = getattr(layer, "router", None)
        if self.expert_bias_source == "main":
            sources["bias"] = getattr(router, "expert_bias", None) if router is not None else None
        elif self.expert_bias_source == "ema":
            sources["bias"] = getattr(router, "expert_bias_ema", None) if router is not None else None
        full = self._resolve_full_layer()
        split = getattr(full, "split_linear", None)
        merge = getattr(full, "merge_linear", None)
        sh1 = getattr(full, "shared_expert_fc1", None)
        sh2 = getattr(full, "shared_expert_fc2", None)
        md1 = getattr(full, "modality_specific_shared_expert_fc1", None)
        md2 = getattr(full, "modality_specific_shared_expert_fc2", None)
        sources.update(
            {
                "split_w": getattr(split, "weight", None),
                "split_b": getattr(split, "bias", None),
                "merge_w": getattr(merge, "weight", None),
                "merge_b": getattr(merge, "bias", None),
                "shared_fc1": getattr(sh1, "weight", None),
                "shared_fc2": getattr(sh2, "weight", None),
                "modality_fc1": getattr(md1, "weight", None),
                "modality_fc2": getattr(md2, "weight", None),
            }
        )
        for key in STATE_KEYS:
            sources["q_" + key] = getattr(layer, quant_buffer_name(key), None)
        return sources

    @classmethod
    def _sources_signature(cls, sources: dict[str, Any]) -> tuple[Any, ...]:
        return tuple((name, cls._tensor_key(sources.get(name))) for name in sorted(sources))

    def _make_weight_ref(self, name: str, tensor: Any) -> Any:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"layer.{name} must be a torch.Tensor, got {type(tensor).__name__}")
        # detach() is a read-only view: same storage, zero copy.
        return self._mindiesd.MHMoEWeight(
            tensor=tensor.detach(),
            expert_range=self._expert_range,
            head_range=self._head_range,
            layer_id=self.layer_id,
        )

    @staticmethod
    def _optional_detach(tensor: Any, name: str) -> torch.Tensor | None:
        if tensor is None:
            return None
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor or None, got {type(tensor).__name__}")
        return tensor.detach()

    @staticmethod
    def _required_detach(tensor: Any, name: str) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        return tensor.detach()

    def _build_quant_weight_ref(self, key: str, sources: dict[str, Any]) -> Any:
        weight = sources.get("q_" + key + "_q")
        scale = sources.get("q_" + key + "_scale")
        if not isinstance(weight, torch.Tensor) or not isinstance(scale, torch.Tensor):
            raise RuntimeError(
                f"quantized MHMoE layer is missing {key} weight/scale buffers; "
                "load the offline quant checkpoint or run online quantization first"
            )
        return self._mindiesd.MHMoEQuantWeight(
            weight=weight.detach(),
            scale=scale.detach(),
            expert_range=self._expert_range,
            head_range=self._head_range,
            layer_id=self.layer_id,
            packing="mxfp4_e2m1",
            layout="row_major",
        )

    def _build_view(self, sources: dict[str, Any], signature: tuple[Any, ...]) -> _BoundFusedView:
        if self.quant_config is not None:
            weight_refs = {
                "gate_weight": self._build_quant_weight_ref("w_gate", sources),
                "up_weight": self._build_quant_weight_ref("w_up", sources),
                "down_weight": self._build_quant_weight_ref("w_down", sources),
            }
        else:
            weight_refs = {
                "gate_weight": self._make_weight_ref("W_gate", sources.get("w_gate")),
                "up_weight": self._make_weight_ref("W_up", sources.get("w_up")),
                "down_weight": self._make_weight_ref("W_down", sources.get("w_down")),
            }
        router_weight = self._required_detach(sources.get("router"), "layer.gate")
        expert_bias = self._optional_detach(sources.get("bias"), "layer.router bias")
        view = _BoundFusedView(
            signature=signature,
            router_weight=router_weight,
            expert_bias=expert_bias,
            weight_refs=weight_refs,
        )
        view.split_weight = self._mindiesd.MHMoEWeight(
            self._required_detach(sources.get("split_w"), "split_linear.weight")
        )
        view.split_bias = self._optional_detach(sources.get("split_b"), "split_linear.bias")
        view.merge_weight = self._mindiesd.MHMoEWeight(
            self._required_detach(sources.get("merge_w"), "merge_linear.weight")
        )
        view.merge_bias = self._optional_detach(sources.get("merge_b"), "merge_linear.bias")
        if self.quant_config is not None:
            for field, key in (
                ("quant_shared_fc1", "w_shared_fc1_q"),
                ("quant_shared_fc1_scale", "w_shared_fc1_scale"),
                ("quant_shared_fc2", "w_shared_fc2_q"),
                ("quant_shared_fc2_scale", "w_shared_fc2_scale"),
            ):
                tensor = sources.get("q_" + key)
                if not isinstance(tensor, torch.Tensor):
                    raise RuntimeError(f"quantized MHMoE layer is missing shared buffer {key}")
                setattr(view, field, tensor.detach())
            return view
        view.shared_fc1 = self._required_detach(sources.get("shared_fc1"), "shared_expert_fc1.weight")
        view.shared_fc2 = self._required_detach(sources.get("shared_fc2"), "shared_expert_fc2.weight")
        view.modality_fc1 = self._required_detach(
            sources.get("modality_fc1"), "modality_specific_shared_expert_fc1.weight"
        )
        view.modality_fc2 = self._required_detach(
            sources.get("modality_fc2"), "modality_specific_shared_expert_fc2.weight"
        )
        return view

    def _ensure_online_quant_buffers(self, layer: Any) -> None:
        """Quantize this layer's local BF16 weights in place when online quant is pending."""
        if self.quant_config is None:
            return
        if getattr(layer, quant_buffer_name("w_down_scale"), None) is not None:
            return
        layer_mode = getattr(layer, "mhmoe_quant_mode", None)
        if layer_mode is not None and layer_mode != "online":
            return
        w_gate = getattr(layer, "W_gate", None)
        w_up = getattr(layer, "W_up", None)
        w_down = getattr(layer, "W_down", None)
        if not all(isinstance(t, torch.Tensor) for t in (w_gate, w_up, w_down)):
            raise RuntimeError("online quantization requires BF16 layer.W_gate/W_up/W_down tensors")
        full = self._resolve_full_layer()
        device = w_gate.device
        sh1, sh2 = self._shared_weight_pair(
            full, "shared_expert_fc1", "shared_expert_fc2", expected_experts=1, device=device
        )
        md1, md2 = self._shared_weight_pair(
            full,
            "modality_specific_shared_expert_fc1",
            "modality_specific_shared_expert_fc2",
            expected_experts=3,
            device=device,
        )
        w_shared_fc1 = torch.cat((sh1.unsqueeze(0), md1.view(3, *sh1.shape)), dim=0).contiguous()
        w_shared_fc2 = torch.cat((sh2.unsqueeze(0), md2.view(3, *sh2.shape)), dim=0).contiguous()
        state = quantize_mhmoe_layer_weights(
            w_gate,
            w_up,
            w_down,
            w_shared_fc1=w_shared_fc1,
            w_shared_fc2=w_shared_fc2,
            modality_group_sizes=(0, 0, 0),
            shared_fc1_interleaved=True,
        )
        del w_shared_fc1, w_shared_fc2
        for key, tensor in state.items():
            layer.register_buffer(quant_buffer_name(key), tensor.detach().contiguous(), persistent=False)

    def _ensure_view(self) -> _BoundFusedView:
        layer = self._resolve_layer()
        self._ensure_online_quant_buffers(layer)
        sources = self._collect_sources()
        signature = self._sources_signature(sources)
        view = self._view
        if view is None or view.signature != signature:
            view = self._build_view(sources, signature)
            self._view = view
        return view

    def release_device_state(self) -> None:
        """Drop cached device views so staged weights can leave the NPU.

        Called when the owning module moves devices (for example
        ``transformer.to("cpu")`` inside the conditioning memory window).  The
        next forward re-binds from the live layer tensors on the new device.
        """
        self._view = None

    # -------------------------------------------- attribute views for callers
    @property
    def weight_refs(self) -> dict[str, Any]:
        return self._ensure_view().weight_refs

    @property
    def router_weight(self) -> torch.Tensor:
        return self._ensure_view().router_weight

    @property
    def expert_bias(self) -> torch.Tensor | None:
        return self._ensure_view().expert_bias

    @property
    def split_weight(self) -> Any:
        return self._ensure_view().split_weight

    @property
    def split_bias(self) -> torch.Tensor | None:
        return self._ensure_view().split_bias

    @property
    def merge_weight(self) -> Any:
        return self._ensure_view().merge_weight

    @property
    def merge_bias(self) -> torch.Tensor | None:
        return self._ensure_view().merge_bias

    @property
    def shared_fc1(self) -> torch.Tensor | None:
        return self._ensure_view().shared_fc1

    @property
    def shared_fc2(self) -> torch.Tensor | None:
        return self._ensure_view().shared_fc2

    @property
    def modality_fc1(self) -> torch.Tensor | None:
        return self._ensure_view().modality_fc1

    @property
    def modality_fc2(self) -> torch.Tensor | None:
        return self._ensure_view().modality_fc2

    def forward_full(
        self,
        hidden_states: torch.Tensor,
        modality_group_sizes: Any,
        *,
        token_state: dict | None = None,
    ) -> torch.Tensor | None:
        """Run the fused_mhmoe pipeline for one layer; return ``None`` once if unavailable."""
        if modality_group_sizes is None:
            raise ValueError("modality_group_sizes is required for the fused_mhmoe full pipeline")
        groups = tuple(int(value) for value in modality_group_sizes)
        if len(groups) != 3 or any(value < 0 for value in groups):
            raise ValueError(f"modality_group_sizes must be 3 non-negative ints, got {modality_group_sizes!r}")
        if self._mindiesd is None:
            raise RuntimeError("fused_mhmoe adapter is missing the mindiesd module handle")
        view = self._ensure_view()
        if self.quant_config is not None:
            shared_spec = self._mindiesd.SharedExpertWeights(
                w_fc1=view.quant_shared_fc1,
                w_fc2=view.quant_shared_fc2,
                w_fc1_scale=view.quant_shared_fc1_scale,
                w_fc2_scale=view.quant_shared_fc2_scale,
                modality_group_sizes=groups,
            )
        else:
            # Checkpoint stores the shared and modality experts as separate parameters,
            # while the kernel takes one stacked [4, ...] operand.  The stack is
            # transient (released after this call); no long-lived copy is kept.
            w_fc1 = torch.cat(
                (view.shared_fc1.unsqueeze(0), view.modality_fc1.view(3, *view.shared_fc1.shape)),
                dim=0,
            ).contiguous()
            w_fc2 = torch.cat(
                (view.shared_fc2.unsqueeze(0), view.modality_fc2.view(3, *view.shared_fc2.shape)),
                dim=0,
            ).contiguous()
            shared_spec = self._mindiesd.SharedExpertWeights(
                w_fc1=w_fc1,
                w_fc2=w_fc2,
                modality_group_sizes=groups,
            )
        try:
            entry_kwargs: dict[str, Any] = dict(
                mh_config=self.mh_config,
                split_weight=view.split_weight,
                split_bias=view.split_bias,
                merge_weight=view.merge_weight,
                merge_bias=view.merge_bias,
                router_weight=view.router_weight,
                expert_bias=view.expert_bias,
                gate_weight=view.weight_refs["gate_weight"],
                up_weight=view.weight_refs["up_weight"],
                down_weight=view.weight_refs["down_weight"],
                shared_expert=shared_spec,
                parallel_config=self.parallel_config,
            )
            if token_state is not None:
                entry_kwargs["token_state"] = token_state
            result = self._fused_entry(hidden_states, **entry_kwargs)
        except NotImplementedError as exc:
            if self.quant_config is not None:
                raise RuntimeError(
                    "fused_mhmoe quantized backend is unavailable; refusing to fall back to BF16"
                ) from exc
            if not self._unavailable_warned:
                logger.warning(
                    "fused_mhmoe backend unavailable (%s); falling back to the original NPU path for this layer",
                    exc,
                )
                self._unavailable_warned = True
            return None
        if not self._active_logged:
            quant_label = (
                str(getattr(self._resolve_layer(), "mhmoe_quant_mode", None) or "quantized")
                if self.quant_config is not None
                else "bf16"
            )
            logger.info(
                "fused_mhmoe full backend executed for local_heads=%d experts=%d top_k=%d hidden=%d quant=%s",
                self.local_heads,
                self.mh_config.num_experts,
                self.mh_config.top_k,
                int(hidden_states.shape[-1]),
                quant_label,
            )
            self._active_logged = True
        return result


__all__ = [
    "FUSED_MHMOE_ENV",
    "MindieFusedMHMoEAdapter",
    "fused_mhmoe_enabled",
]
