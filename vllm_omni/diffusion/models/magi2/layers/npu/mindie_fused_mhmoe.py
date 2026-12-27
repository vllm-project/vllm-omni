# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Thin adapter between MAGI-2 MHMoE layers and MindIE-SD ``fused_mhmoe``.

This module intentionally does not import :mod:`mindiesd` at import time.
The dependency is resolved lazily when an adapter is constructed.

The adapter now follows the two-phase MindIE-SD entry:

* :func:`mindiesd.prepare_mhmoe_weights` turns the live flat weights of one
  layer into an opaque ``MHMoEWeights`` bundle (validated once, rebuilt only
  when a tensor or device changes);
* :func:`mindiesd.fused_mhmoe` runs one forward with ``hidden_states``, that
  bundle and the per-request ``modality_group_sizes`` / ``token_state``.
"""

from __future__ import annotations

import logging
import os
import weakref
from dataclasses import dataclass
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
    raise ValueError(
        f"{FUSED_MHMOE_ENV} must be one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}, got {raw!r}"
    )


def _load_fused_mhmoe_entry():
    """Lazily resolve ``mindiesd.fused_mhmoe`` + ``prepare_mhmoe_weights``."""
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
    prepare = getattr(mindiesd, "prepare_mhmoe_weights", None)
    if prepare is None or not callable(prepare):
        raise ImportError(
            "The installed MindIE-SD does not export prepare_mhmoe_weights; upgrade MindIE-SD "
            f"or set {FUSED_MHMOE_ENV}=0 to use the original NPU path"
        )
    return mindiesd, entry, prepare


@dataclass(frozen=True)
class _MHConfig:
    """Layer-level MoE shape/routing snapshot kept by the adapter.

    The adapter only needs these scalar fields to call ``prepare_mhmoe_weights``
    and to size the online-quant buffers; it deliberately does not depend on
    a MindIE-SD config class (only the two public entry points are required).
    """

    num_heads: int
    head_dim: int
    num_experts: int
    top_k: int
    intermediate_size: int
    score_func: str
    route_norm: bool
    route_scale: float

    @property
    def hidden_size(self) -> int:
        return self.num_heads * self.head_dim


class MindieFusedMHMoEAdapter:
    """Weight mapping for one MAGI-2 MHMoE layer on the fused_mhmoe backend.

    The adapter never owns a long-lived tensor reference.  It holds weak
    references to the owning layer (and the optional full layer) and resolves
    detached, zero-copy views on demand from whatever tensors are currently
    attached to those layers.  When the owning module moves devices (for
    example ``transformer.to("cpu")`` inside the conditioning memory window),
    ``release_device_state`` drops the cached weight bundle so the old NPU
    storages can actually be freed; the next forward rebuilds it from the new
    device.
    """

    def __init__(
        self,
        *,
        mh_config: Any,
        fused_entry: Any,
        prepare_entry: Any,
        layer: Any,
        local_heads: int | None = None,
        mindiesd: Any = None,
        full_layer: Any = None,
        head_parallel_size: int = 1,
        expert_bias_source: str | None = None,
        quant_config: Any = None,
        layer_id: int | None = None,
    ) -> None:
        self.mh_config = mh_config
        self.quant_config = quant_config
        self.head_parallel_size = int(head_parallel_size)
        self.local_heads = int(local_heads if local_heads is not None else mh_config.num_heads)
        self.expert_bias_source = expert_bias_source
        self.layer_id = layer_id
        self._fused_entry = fused_entry
        self._prepare_entry = prepare_entry
        self._mindiesd = mindiesd
        self._layer_ref = _weak_or_strong(layer)
        self._full_layer_ref = _weak_or_strong(full_layer)
        self._weights: Any = None
        self._weights_signature: tuple[Any, ...] | None = None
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
    def from_layer(cls, layer: Any) -> MindieFusedMHMoEAdapter:
        """Validate a layer once and build the lazy fused_mhmoe adapter."""
        mindiesd, entry, prepare = _load_fused_mhmoe_entry()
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

        head_parallel_size = int(getattr(config, "head_parallel_size", 1) or 1)
        if head_parallel_size < 1:
            raise ValueError(f"head_parallel_size must be >= 1, got {head_parallel_size}")

        head_parallel = head_parallel_size > 1
        if head_parallel:
            # Fail fast: the exchange group is created by
            # prepare_mhmoe_weights from torch.distributed, so the layer's
            # ep_group rank mapping must match it.
            import torch.distributed as dist

            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "HEAD parallel adapter requires an initialized torch.distributed process group"
                )
            ep_group = getattr(layer, "ep_group", None)
            if ep_group is None or not hasattr(ep_group, "world_size") or not hasattr(ep_group, "rank"):
                raise ValueError(
                    "layer must expose ep_group.world_size/rank to auto-build the "
                    "HEAD-parallel process group"
                )
            if dist.get_world_size() != int(ep_group.world_size) or dist.get_rank() != int(ep_group.rank):
                raise ValueError(
                    "HEAD parallel layer rank mapping must match torch.distributed: layer expects "
                    f"world_size={int(ep_group.world_size)}, rank={int(ep_group.rank)}, distributed has "
                    f"world_size={dist.get_world_size()}, rank={dist.get_rank()}"
                )

        # The layer may already be sharded across heads by the native EP path
        # (``_local_forward`` receives only this rank's heads).  Without HEAD
        # parallel routing runs on the local head slice; with HEAD parallel it
        # receives all global heads and exchanges head blocks inside fused_mhmoe.
        local_heads_field = int(getattr(layer, "local_num_heads", num_heads))
        if head_parallel:
            if num_heads % head_parallel_size:
                raise ValueError(
                    f"layer num_heads={num_heads} must be divisible by head_parallel_size={head_parallel_size}"
                )
            local_heads = num_heads // head_parallel_size
            if local_heads_field != local_heads:
                raise ValueError(
                    f"layer.local_num_heads={local_heads_field} != num_heads/head_parallel_size={local_heads} "
                    "for HEAD parallel"
                )
        else:
            local_heads = local_heads_field
            if local_heads < 1 or local_heads > num_heads:
                raise ValueError(f"layer.local_num_heads must be in [1, {num_heads}], got {local_heads}")
        total = local_heads * num_experts
        declared_local = int(getattr(layer, "local_flatten_num_experts", total))
        if declared_local != total:
            raise ValueError(
                f"layer.local_flatten_num_experts={declared_local} != local_num_heads*num_experts={total}"
            )
        if w_gate is not None and w_gate.shape[0] != total:
            raise ValueError(
                f"layer.W_gate has {w_gate.shape[0]} flattened experts, expected "
                f"local_num_heads*num_experts={total}"
            )

        expected_gate_shape = (total, d_head, d_expert)
        expected_down_shape = (total, d_expert, d_head)
        for name, expected in (
            ("W_gate", expected_gate_shape),
            ("W_up", expected_gate_shape),
            ("W_down", expected_down_shape),
        ):
            tensor = getattr(layer, name, None)
            if tensor is None and not needs_bf16_moe:
                continue
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"layer.{name} must be a torch.Tensor, got {type(tensor).__name__}")
            if tuple(tensor.shape) != expected:
                suffix = " in HEAD parallel" if head_parallel else ""
                raise ValueError(
                    f"layer.{name} shape must be {expected}{suffix}, got {tuple(tensor.shape)}"
                )

        mindiesd_config = _MHConfig(
            num_heads=num_heads if head_parallel else local_heads,
            head_dim=d_head,
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=d_expert,
            score_func=str(config.score_func),
            route_norm=bool(config.route_norm),
            route_scale=float(config.route_scale),
        )

        _, bias_source = cls._resolve_bias(layer)
        layer_id = getattr(layer, "layer_id", None)

        router_weight = layer.gate
        if not isinstance(router_weight, torch.Tensor):
            raise TypeError(f"layer.gate must be a torch.Tensor, got {type(router_weight).__name__}")
        if tuple(router_weight.shape) != (total, d_head):
            raise ValueError(
                f"layer.gate shape must be {(total, d_head)}, got {tuple(router_weight.shape)}"
            )

        # T3/S05: lift the fused_mhmoe call boundary to Magi2MultiHeadMoELayer;
        # split/merge linear and shared/modality experts run inside fused_mhmoe.
        full_layer = getattr(layer, "full_layer", None)
        if full_layer is None:
            raise ValueError("fused_mhmoe requires the owning Magi2MultiHeadMoELayer full_layer")
        # Eager validation only: these detached values are transient locals
        # and are re-resolved from the live layer on every weights build.
        split_weight, _ = cls._linear_weight(
            "split_linear", getattr(full_layer, "split_linear", None), hidden_size
        )
        cls._linear_weight("merge_linear", getattr(full_layer, "merge_linear", None), hidden_size)
        if needs_bf16_moe:
            cls._shared_weight_pair(
                full_layer,
                "shared_expert_fc1",
                "shared_expert_fc2",
                expected_experts=1,
                device=split_weight.device,
                hidden_size=hidden_size,
                intermediate=d_expert,
            )
            cls._shared_weight_pair(
                full_layer,
                "modality_specific_shared_expert_fc1",
                "modality_specific_shared_expert_fc2",
                expected_experts=3,
                device=split_weight.device,
                hidden_size=hidden_size,
                intermediate=d_expert,
            )
        if quant_state_present:
            cls._validate_quant_state_tensors(layer, total)

        return cls(
            mh_config=mindiesd_config,
            fused_entry=entry,
            prepare_entry=prepare,
            layer=layer,
            full_layer=full_layer,
            local_heads=local_heads,
            mindiesd=mindiesd,
            head_parallel_size=head_parallel_size if head_parallel else 1,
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
                    f"quantized layer is missing buffer {quant_buffer_name(key)} "
                    f"({type(tensor).__name__})"
                )
            if tuple(tensor.shape) != expected[key]:
                raise ValueError(
                    f"quantized buffer {key} shape must be {expected[key]}, "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.dtype != torch.uint8:
                raise ValueError(
                    f"quantized buffer {key} must be torch.uint8, got {tensor.dtype}"
                )

    @staticmethod
    def _linear_weight(
        name: str, module: Any, hidden_size: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
                f"full pipeline {name}.weight shape must be {(hidden_size, hidden_size)}, "
                f"got {tuple(weight.shape)}"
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
        hidden_size: int,
        intermediate: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fc1 = getattr(full_layer, fc1_name, None)
        fc2 = getattr(full_layer, fc2_name, None)
        if fc1 is None or fc2 is None:
            raise ValueError(f"full pipeline requires Magi2MultiHeadMoELayer.{fc1_name}/{fc2_name}")
        if getattr(fc1, "bias", None) is not None or getattr(fc2, "bias", None) is not None:
            raise ValueError(f"full pipeline shared experts {fc1_name}/{fc2_name} must be bias-free")
        if int(getattr(fc1, "num_experts", 1)) != expected_experts or int(getattr(fc2, "num_experts", 1)) != expected_experts:
            raise ValueError(
                f"full pipeline {fc1_name} expects {expected_experts} experts, "
                f"got {getattr(fc1, 'num_experts', 1)}/{getattr(fc2, 'num_experts', 1)}"
            )
        w1 = fc1.weight
        w2 = fc2.weight
        expected_w1 = (expected_experts * 2 * intermediate, hidden_size)
        expected_w2 = (expected_experts * hidden_size, intermediate)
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

    def _quant_pair(self, sources: dict[str, Any], key: str) -> tuple[torch.Tensor, torch.Tensor]:
        weight = sources.get("q_" + key + "_q")
        scale = sources.get("q_" + key + "_scale")
        if not isinstance(weight, torch.Tensor) or not isinstance(scale, torch.Tensor):
            raise RuntimeError(
                f"quantized MHMoE layer is missing {key} weight/scale buffers; "
                "load the offline quant checkpoint or run online quantization first"
            )
        return weight.detach(), scale.detach()

    def _build_weights(self, sources: dict[str, Any]) -> Any:
        assert self._prepare_entry is not None and self._mindiesd is not None
        prepare_kwargs: dict[str, Any] = {
            "split_weight": self._required_detach(sources.get("split_w"), "split_linear.weight"),
            "split_bias": self._optional_detach(sources.get("split_b"), "split_linear.bias"),
            "merge_weight": self._required_detach(sources.get("merge_w"), "merge_linear.weight"),
            "merge_bias": self._optional_detach(sources.get("merge_b"), "merge_linear.bias"),
            "router_weight": self._required_detach(sources.get("router"), "layer.gate"),
            "expert_bias": self._optional_detach(sources.get("bias"), "layer.router bias"),
            "top_k": int(self.mh_config.top_k),
            "score_func": str(self.mh_config.score_func),
            "route_norm": bool(self.mh_config.route_norm),
            "route_scale": float(self.mh_config.route_scale),
            "head_parallel_size": int(self.head_parallel_size),
        }
        if self.quant_config is not None:
            # Quant buffers are stacked [4, ...] (slot 0 = global shared,
            # slots 1..3 = modality experts).  Pass the two logical groups as
            # adjacent slices; prepare_mhmoe_weights recognises the shared
            # storage and rebuilds the original [4, ...] operand as a
            # zero-copy view (no extra buffer).
            q_sh1 = self._required_detach(sources.get("q_w_shared_fc1_q"), "quantized w_shared_fc1_q")
            q_sh2 = self._required_detach(sources.get("q_w_shared_fc2_q"), "quantized w_shared_fc2_q")
            q_sh1_s = self._required_detach(
                sources.get("q_w_shared_fc1_scale"), "quantized w_shared_fc1_scale"
            )
            q_sh2_s = self._required_detach(
                sources.get("q_w_shared_fc2_scale"), "quantized w_shared_fc2_scale"
            )
            shared = (q_sh1[0:1], q_sh2[0:1], q_sh1_s[0:1], q_sh2_s[0:1])
            modality = (q_sh1[1:4], q_sh2[1:4], q_sh1_s[1:4], q_sh2_s[1:4])
            gate_key, up_key, down_key = "w_gate", "w_up", "w_down"
            gate = self._quant_pair(sources, gate_key)
            up = self._quant_pair(sources, up_key)
            down = self._quant_pair(sources, down_key)
        else:
            # Checkpoint stores the shared (1 expert) and modality (3 experts)
            # experts as separate parameters.  They are handed to
            # prepare_mhmoe_weights as two logical stacks; stacking into the
            # kernel's [4, ...] operand happens once inside prepare.
            sh1 = self._required_detach(sources.get("shared_fc1"), "shared_expert_fc1.weight")
            sh2 = self._required_detach(sources.get("shared_fc2"), "shared_expert_fc2.weight")
            md1 = self._required_detach(
                sources.get("modality_fc1"), "modality_specific_shared_expert_fc1.weight"
            )
            md2 = self._required_detach(
                sources.get("modality_fc2"), "modality_specific_shared_expert_fc2.weight"
            )
            shared = (sh1, sh2)
            modality = (md1.view(3, *sh1.shape), md2.view(3, *sh2.shape))
            gate = self._required_detach(sources.get("w_gate"), "layer.W_gate")
            up = self._required_detach(sources.get("w_up"), "layer.W_up")
            down = self._required_detach(sources.get("w_down"), "layer.W_down")
        return self._prepare_entry(
            gate_weight=gate,
            up_weight=up,
            down_weight=down,
            shared_expert=shared,
            modality_expert=modality,
            **prepare_kwargs,
        )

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
            raise RuntimeError(
                "online quantization requires BF16 layer.W_gate/W_up/W_down tensors"
            )
        full = self._resolve_full_layer()
        device = w_gate.device
        hidden_size = int(self.mh_config.hidden_size)
        intermediate = int(self.mh_config.intermediate_size)
        sh1, sh2 = self._shared_weight_pair(
            full,
            "shared_expert_fc1",
            "shared_expert_fc2",
            expected_experts=1,
            device=device,
            hidden_size=hidden_size,
            intermediate=intermediate,
        )
        md1, md2 = self._shared_weight_pair(
            full,
            "modality_specific_shared_expert_fc1",
            "modality_specific_shared_expert_fc2",
            expected_experts=3,
            device=device,
            hidden_size=hidden_size,
            intermediate=intermediate,
        )
        w_shared_fc1 = torch.cat(
            (sh1.unsqueeze(0), md1.view(3, *sh1.shape)), dim=0
        ).contiguous()
        w_shared_fc2 = torch.cat(
            (sh2.unsqueeze(0), md2.view(3, *sh2.shape)), dim=0
        ).contiguous()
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
            layer.register_buffer(
                quant_buffer_name(key), tensor.detach().contiguous(), persistent=False
            )

    def _ensure_weights(self) -> Any:
        layer = self._resolve_layer()
        self._ensure_online_quant_buffers(layer)
        sources = self._collect_sources()
        signature = self._sources_signature(sources)
        if self._weights is None or self._weights_signature != signature:
            self._weights = self._build_weights(sources)
            self._weights_signature = signature
        return self._weights

    def release_device_state(self) -> None:
        """Drop the cached weight bundle so staged weights can leave the NPU.

        Called when the owning module moves devices (for example
        ``transformer.to("cpu")`` inside the conditioning memory window).  The
        next forward re-binds from the live layer tensors on the new device.
        """
        self._weights = None
        self._weights_signature = None

    @property
    def weights(self) -> Any:
        """Return the cached ``MHMoEWeights`` bundle (building it when stale)."""
        return self._ensure_weights()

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
        weights = self._ensure_weights()
        try:
            if token_state is None:
                result = self._fused_entry(
                    hidden_states,
                    weights,
                    modality_group_sizes=groups,
                )
            else:
                result = self._fused_entry(
                    hidden_states,
                    weights,
                    modality_group_sizes=groups,
                    token_state=token_state,
                )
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
