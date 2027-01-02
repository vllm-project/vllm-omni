# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from typing import Any, Protocol, get_args

import msgspec
import torch
import torch.nn as nn
from vllm.config.lora import LoRAConfig, MaxLoRARanks
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA, LoRAMapping
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.lora.utils import (
    get_adapter_absolute_path,
    get_supported_lora_modules,
    replace_submodule,
)
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear

from vllm_omni.lora.binding import (
    MOE_LORA_UNAVAILABLE_ERROR,
    _expand_expected_modules_for_packed_layers,
    build_target_module_matcher,
    detach_moe_lora_context,
    from_layer,
    moe_lora_kernel_requires_context,
    normalize_target_modules,
    select_linear_lora_wrapper,
)
from vllm_omni.lora.capability import MergedLoRASpec, resolve_merged_lora_spec
from vllm_omni.lora.merged_weights import MergedLinearWeights
from vllm_omni.lora.request import TensorLoRARequest
from vllm_omni.lora.utils import round_lora_scale, stable_lora_int_id

logger = init_logger(__name__)
RUNTIME_LORA_FINGERPRINT_SIZE = hashlib.sha256().digest_size


class _RuntimeAdapterSnapshot(msgspec.Struct, frozen=True):
    adapter_id: int
    rank: int
    fingerprint: bytes
    factors: bytes
    format: str


def repack_lora_weights(
    loras: dict[str, LoRALayerWeights],
    packed_slices: dict[str, list[str]],
    rank: int,
) -> dict[str, LoRALayerWeights]:
    """Reassemble composed slices into packed layers without changing the input mapping."""
    composed_loras = dict(loras)
    for name, slice_names in packed_slices.items():
        if name in composed_loras:
            raise ValueError(f"Cannot mix packed and fused LoRA layouts for {name}")
        slices = [composed_loras.pop(slice_name, None) for slice_name in slice_names]
        composed_loras[name] = PackedLoRALayerWeights(
            module_name=name,
            rank=rank,
            lora_alphas=[None if weights is None else weights.rank for weights in slices],
            lora_a=[None if weights is None else weights.lora_a for weights in slices],
            lora_b=[None if weights is None else weights.lora_b for weights in slices],
            scaling=[1.0] * len(slices),
        )

    return composed_loras


def invalidate_denoise_graphs(reason: str) -> None:
    """Drop captured diffusion denoise graphs that froze the previous adapter state.

    Imported lazily so the shared manager does not load diffusion code at import
    time; with no denoise graph runner in the process this is a no-op.
    """
    from vllm_omni.diffusion.graph import invalidate_denoise_graphs as invalidate

    invalidate(reason)


def _moe_lora_proj_names(moe_config: object | None) -> list[str]:
    """Map PEFT projection names to upstream ``[w1, w2, w3]`` order.

    Gated MoE uses gate/down/up. Non-gated MoE uses up/down with an unused
    up placeholder for w3. Shared by checkpoint validation and weight binding.
    """
    is_gated = bool(getattr(moe_config, "is_act_and_mul", True))
    if is_gated:
        return ["gate_proj", "down_proj", "up_proj"]
    return ["up_proj", "down_proj", "up_proj"]


def _moe_lora_target_names(full_module_name: str, module: nn.Module) -> list[str]:
    projections = list(dict.fromkeys(_moe_lora_proj_names(getattr(module, "moe_config", None))))
    global_num_experts = getattr(module, "global_num_experts", None)
    if global_num_experts is None:
        global_num_experts = getattr(getattr(module, "moe_config", None), "num_experts", 0)
    if not global_num_experts:
        return projections
    return [
        f"{full_module_name}.{expert_id}.{projection}"
        for expert_id in range(global_num_experts)
        for projection in projections
    ]


class LoRABackend(str, Enum):
    PEFT = "peft"
    DISTILL = "distill"


class MergedLoRAWeights(Protocol):
    def activate(self) -> None: ...
    def suspend(self) -> None: ...
    def close(self) -> None: ...


class LoRAManager:
    """Manager for LoRA adapters attached to model components.

    Reuses vLLM's LoRA infrastructure for runtime and globally merged adapters.
    Pipeline-specific module selection and packing are supplied by hooks.
    """

    # vLLM types ``max_lora_rank`` as a closed Literal that stops at 512. The
    # rank only sizes the per-layer A/B buffers, so diffusion adapters may go
    # higher: a fused few-step adapter concatenates its sources' factors (Pika
    # Flex Turbo is rank 768 on H3's packed QKV), and so does request stacking.
    _EXTENDED_MAX_RANKS: tuple[int, ...] = (768, 1024)
    # Buffer ranks an adapter's rank is rounded up to.
    _VALID_MAX_RANKS: list[int] = sorted({*get_args(MaxLoRARanks), *_EXTENDED_MAX_RANKS})

    # Adapter whose weights are still uploaded while gated off. Class-level so
    # a manager built without __init__ (some tests use object.__new__) reads as
    # "nothing suspended" instead of raising.
    _active_adapter_id: int | None = None
    _suspended_adapter_id: int | None = None
    _max_num_batched_tokens: int | None = None
    lora_application: str = "runtime"
    _merged_bank: MergedLinearWeights | None = None
    _merged_spec: MergedLoRASpec | None = None
    _defer_moe_wrap: bool = False

    def __init__(
        self,
        pipeline: nn.Module,
        device: torch.device,
        dtype: torch.dtype,
        max_cached_adapters: int = 1,
        lora_path: str | None = None,
        lora_scale: float = 1.0,
        max_num_batched_tokens: int | None = None,
        lora_application: str = "runtime",
    ):
        """
        Initialize the LoRAManager.

        Args:
            max_cached_adapters: Maximum number of LoRA adapters to keep in the
                CPU-side cache (LRU). This mirrors vLLM's `max_cpu_loras` and is
                exposed to users via `OmniDiffusionConfig.max_cpu_loras`.
            max_num_batched_tokens: Preallocated token-mapping capacity for MoE
                LoRA forwards.
            lora_application: Runtime adapters or one globally merged policy.
        """
        self.pipeline = pipeline
        self.device = device
        if lora_application not in ("runtime", "merged"):
            raise ValueError("lora_application must be 'runtime' or 'merged'")
        self.lora_application = lora_application
        self.dtype = torch.float32 if lora_application == "merged" else dtype
        self._merged_bank = MergedLinearWeights() if lora_application == "merged" else None
        self._merged_spec = self._resolve_merged_spec() if lora_application == "merged" else None
        if max_num_batched_tokens is not None and (
            type(max_num_batched_tokens) is not int or max_num_batched_tokens <= 0
        ):
            raise ValueError("max_num_batched_tokens must be a positive integer")
        self._max_num_batched_tokens = max_num_batched_tokens
        # LoRA sidecars are allocated outside the base-weight lifecycle, so no
        # sleep/offload path knows to move them. Keep them resident on the
        # execution device under every offload strategy: buffers created or
        # re-created while the base weights sit on CPU (the standard RL
        # weight-sync moment) would otherwise stay there after wake, and
        # apply() would matmul device activations against host buffers.
        self._resident_lora_device = device

        # Cache supported/expected module suffixes once, before any layer
        # replacement happens. After LoRA layers are injected, the original
        # LinearBase layers become submodules named "*.base_layer", and calling
        # vLLM's get_supported_lora_modules() again would incorrectly yield
        # "base_layer" instead of the real target module suffixes.
        self._supported_lora_modules = self._compute_supported_lora_modules()
        self._packed_modules_mapping = self._compute_packed_modules_mapping()
        self._expected_lora_modules = _expand_expected_modules_for_packed_layers(
            self._supported_lora_modules,
            self._packed_modules_mapping,
        )
        # Include indexed expert suffixes before replacing MoE runners.
        self._expected_lora_modules = self._expand_expected_modules_for_moe(self._expected_lora_modules)

        # LRU-style cache management
        self.max_cached_adapters = max_cached_adapters  # max_cpu_loras
        self._registered_adapters: dict[int, LoRAModel] = {}  # adapter_id -> LoRAModel
        self._active_adapter_id: int | None = None
        self._active_scale = 1.0
        self._adapter_scales: dict[int, float] = {}  # adapter_id -> external scale

        # LRU cache tracking (adapter_id -> last_used_time)
        self._adapter_access_order: OrderedDict[int, float] = OrderedDict()
        # Pinned adapters are not evicted
        self._pinned_adapters: set[int] = set()
        # Composed multi-adapter LRU: sorted ((adapter_id, rounded_scale), ...)
        # key -> registered adapter id of the composed LoRAModel.
        self._composed_adapters: OrderedDict[tuple[tuple[int, float], ...], int] = OrderedDict()

        # track replaced modules
        # key: full module name (component.module.path); value: LoRA layer
        self._lora_modules: dict[str, BaseLayerWithLoRA] = {}
        # Track the maximum LoRA rank we've allocated buffers for.
        self._max_lora_rank: int = 0
        # Lazily created token-to-slot mapping shared by all MoE wrappers.
        self._moe_punica_wrapper = None
        self._merged_adapters: dict[int, MergedLoRAWeights] = {}
        self._closed = False
        self._fixed_adapter = getattr(pipeline, "diffusion_lora_fixed_adapter", False) is True
        self._fixed_adapter_request: LoRARequest | None = None
        # A fixed-adapter pipeline may ship several pinned banks (role -> request)
        # and choose the active one itself; see _fixed_bank_paths().
        self._fixed_bank_requests: dict[str, LoRARequest] = {}
        self._scale_in_epilogue = getattr(pipeline, "diffusion_lora_scale_in_epilogue", False) is True
        if lora_application == "merged" and (self._fixed_adapter or self._scale_in_epilogue):
            raise ValueError("Generic merged LoRA does not support a pipeline's fixed-adapter specialization")
        # Pipelines that own their MoE quant-method dispatch opt out of the eager
        # no-adapter MoE runner wrap. Runners are still wrapped when a loaded
        # adapter targets them.
        self._defer_moe_wrap = getattr(pipeline, "diffusion_lora_defer_moe_wrap", False) is True

        logger.info(
            "Initializing LoRAManager: device=%s, dtype=%s, max_cached_adapters=%d, static_lora_path=%s",
            device,
            dtype,
            max_cached_adapters,
            lora_path,
        )

        try:
            bank_paths = self._fixed_bank_paths(lora_path) if lora_path is not None else None
            if bank_paths:
                logger.info("Loading %d fixed LoRA banks from %s: %s", len(bank_paths), lora_path, sorted(bank_paths))
                # Every bank stays registered and pinned; the cache must hold them all.
                self.max_cached_adapters = max(self.max_cached_adapters, len(bank_paths))
                for role, bank_path in bank_paths.items():
                    request = LoRARequest(
                        lora_name=f"static:{role}",
                        lora_int_id=stable_lora_int_id(bank_path),
                        lora_path=bank_path,
                    )
                    self.add_adapter(request)
                    self.pin_adapter(request.lora_int_id)
                    self._fixed_bank_requests[role] = request
                self.set_active_adapter(self._fixed_request(), 1.0)
            elif lora_path is not None:
                logger.info("Loading LoRA during initialization from %s with scale %.2f", lora_path, lora_scale)
                init_request = LoRARequest(
                    lora_name="static",
                    lora_int_id=stable_lora_int_id(lora_path),
                    lora_path=lora_path,
                )
                self._fixed_adapter_request = init_request if self._fixed_adapter else None
                self.set_active_adapter(init_request, 1.0 if self._fixed_adapter else lora_scale)
                if self._fixed_adapter:
                    self.pin_adapter(init_request.lora_int_id)
            # MoE kernels are LoRA-capable as soon as vllm_config.lora_config is
            # set, including HunyuanImage3 baseline generate() before any
            # adapter is loaded. Wrap runners and publish a no-adapter mapping
            # so TRTLLM LoRA experts have a context on that first forward,
            # unless the pipeline sets diffusion_lora_defer_moe_wrap.
            self._ensure_moe_lora_context()
            bind = getattr(pipeline, "_bind_diffusion_lora_manager", None)
            if callable(bind):
                bind(self)
        except BaseException:
            self.close()
            raise

    def set_request_adapter(self, request: LoRARequest | None, scale: float = 1.0) -> None:
        """Apply request selection, preserving a pipeline's fixed student."""
        if self.lora_application == "merged":
            if request is not None:
                raise ValueError("Merged LoRA uses a global policy; generate without a LoRARequest")
            return
        if self._fixed_adapter:
            request, scale = self._fixed_request(), 1.0
        self.set_active_adapter(request, scale)

    def _fixed_bank_paths(self, lora_path: str) -> dict[str, str] | None:
        """Banks a fixed-adapter pipeline derives from ``--lora-path``, or None for a single adapter.

        A pipeline opts in with ``diffusion_lora_fixed_banks(lora_path) ->
        {role: adapter_dir}`` and ``diffusion_lora_active_bank() -> role``.
        """
        resolve = getattr(self.pipeline, "diffusion_lora_fixed_banks", None)
        if not self._fixed_adapter or not callable(resolve):
            return None
        if not callable(getattr(self.pipeline, "diffusion_lora_active_bank", None)):
            raise ValueError("A pipeline with fixed LoRA banks must define diffusion_lora_active_bank()")
        banks = resolve(lora_path)
        if not banks:
            raise ValueError(f"{type(self.pipeline).__name__} found no LoRA banks under {lora_path}")
        paths = {str(role): str(path) for role, path in dict(banks).items()}
        if len(set(paths.values())) != len(paths):
            raise ValueError("Fixed LoRA banks must use distinct adapter paths")
        return paths

    def _fixed_request(self) -> LoRARequest | None:
        """The fixed adapter a request runs with: the single static adapter or the pipeline's active bank."""
        if not self._fixed_bank_requests:
            return self._fixed_adapter_request
        role = str(self.pipeline.diffusion_lora_active_bank())
        request = self._fixed_bank_requests.get(role)
        if request is None:
            raise ValueError(f"Unknown fixed LoRA bank {role!r}; registered banks: {sorted(self._fixed_bank_requests)}")
        return request

    def set_request_adapters(
        self,
        requests: LoRARequest | list[LoRARequest | None] | tuple[LoRARequest | None, ...] | None,
        scales: float | list[float] | tuple[float, ...] = 1.0,
    ) -> None:
        """Multi-adapter counterpart of set_request_adapter: a pipeline's fixed
        student (if any) wins over any request-specified adapters."""
        if self.lora_application == "merged":
            if requests is not None:
                raise ValueError("Merged LoRA uses a global policy; generate without a LoRARequest")
            return
        if self._fixed_adapter:
            self.set_request_adapter(None)
            return
        self.set_active_adapters(requests, scales)

    @contextmanager
    def suspended(self) -> Iterator[None]:
        """Temporarily run the base model, restoring the previous adapter."""
        active = self._active_adapter_id
        scale = self._active_scale
        self._deactivate_all_adapters()
        try:
            yield
        finally:
            if not self._closed:
                if active is not None:
                    self._activate_adapter(active, scale)
                else:
                    self._deactivate_all_adapters()

    def close(self) -> None:
        """Invalidate graph consumers, restore base layers and release adapters."""
        if self._closed:
            return
        self._closed = True
        if self._merged_bank is not None:
            self._merged_bank.close()
        unbind = getattr(self.pipeline, "_bind_diffusion_lora_manager", None)
        try:
            if callable(unbind):
                unbind(None)
        except Exception:
            logger.exception("Failed to detach LoRA consumers")
        for bank in self._merged_adapters.values():
            try:
                bank.close()
            except Exception:
                logger.exception("Failed to release merged LoRA weights")
        if self.lora_application == "runtime":
            for name, layer in self._lora_modules.items():
                replace_submodule(self.pipeline, name, layer.base_layer)
        self._merged_adapters.clear()
        self._lora_modules.clear()
        self._registered_adapters.clear()
        self._adapter_scales.clear()
        self._adapter_access_order.clear()
        self._pinned_adapters.clear()
        self._active_adapter_id = self._suspended_adapter_id = None
        invalidate_denoise_graphs("LoRA manager closed")

    def _compute_supported_lora_modules(self) -> set[str]:
        """Compute supported LoRA module suffixes for this pipeline.

        vLLM's get_supported_lora_modules() returns suffixes for LinearBase
        modules. After this manager replaces layers with BaseLayerWithLoRA
        wrappers, those LinearBase modules become nested under ".base_layer",
        which would cause get_supported_lora_modules() to return "base_layer".
        To make adapter loading stable across multiple adapters, we also accept
        suffixes from existing BaseLayerWithLoRA wrappers and drop "base_layer"
        when appropriate.
        """
        supported = set(get_supported_lora_modules(self.pipeline))

        has_lora_wrappers = False
        for name, module in self.pipeline.named_modules():
            if isinstance(module, BaseLayerWithLoRA):
                has_lora_wrappers = True
                supported.add(name.split(".")[-1])

        if has_lora_wrappers:
            supported.discard("base_layer")

        return supported

    def _resolve_merged_spec(self) -> MergedLoRASpec:
        """Resolve and validate the merged-LoRA capability contract."""
        return resolve_merged_lora_spec(self.pipeline, stage="diffusion")

    def _compute_packed_modules_mapping(self) -> dict[str, list[str]]:
        """Collect packed->sublayer mappings from the model.

        Models often use packed (fused) projections like `to_qkv` or
        `w13`, while LoRA checkpoints are typically saved against the logical
        sub-projections (e.g. `to_q`/`to_k`/`to_v`, `w1`/`w3`). Many diffusion
        model implementations already define these relationships in
        `load_weights()` via `stacked_params_mapping`. To avoid duplicating the
        mapping in multiple places, we derive packed→sublayer mappings from the
        model's `stacked_params_mapping`.
        """
        if self._merged_spec is not None:
            return {name: list(parts) for name, parts in self._merged_spec.packed_modules_mapping.items()}

        def _derive_from_stacked_params_mapping(stacked: object) -> dict[str, list[str]]:
            if not isinstance(stacked, (list, tuple)):
                return {}
            derived: dict[str, list[str]] = {}
            for item in stacked:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                packed_suffix, sub_suffix = item[0], item[1]
                if not isinstance(packed_suffix, str) or not packed_suffix:
                    continue
                if not isinstance(sub_suffix, str) or not sub_suffix:
                    continue
                # The mapping strings are usually suffix patterns (e.g. ".to_qkv"),
                # but some models scope them under submodules (e.g. ".attn1.to_qkv").
                # For LoRA we only care about the leaf module names.
                packed_name = packed_suffix.strip(".").split(".")[-1]
                sub_name = sub_suffix.strip(".").split(".")[-1]
                existing = derived.get(packed_name)
                if existing is None:
                    derived[packed_name] = [sub_name]
                elif sub_name not in existing:
                    existing.append(sub_name)
            return derived

        mapping: dict[str, list[str]] = {}
        for module in self.pipeline.modules():
            derived = _derive_from_stacked_params_mapping(getattr(module, "stacked_params_mapping", None))
            for packed_name, sub_names in derived.items():
                if not isinstance(packed_name, str) or not packed_name:
                    continue
                if not isinstance(sub_names, (list, tuple)) or not all(isinstance(s, str) for s in sub_names):
                    continue
                sub_names_list = list(sub_names)
                if not sub_names_list:
                    continue

                existing = mapping.get(packed_name)
                if existing is None:
                    mapping[packed_name] = sub_names_list
                elif existing != sub_names_list:
                    logger.warning(
                        "Conflicting packed module mapping for %s: %s vs %s; using %s",
                        packed_name,
                        existing,
                        sub_names_list,
                        existing,
                    )

        return mapping

    def _expand_expected_modules_for_moe(self, expected: set[str]) -> set[str]:
        """Whitelist indexed PEFT suffixes such as ``experts.0.gate_proj``.

        The loader requires indexed suffixes instead of bare projection names.
        Enumerate all global experts before layer replacement; EP slicing is
        applied later while binding adapter weights.
        """
        expanded = set(expected)
        from vllm.model_executor.layers.fused_moe import MoERunner

        for _, module in self.pipeline.named_modules():
            if not isinstance(module, MoERunner):
                continue
            moe_config = getattr(module, "moe_config", None)
            global_num_experts = getattr(module, "global_num_experts", None)
            if global_num_experts is None:
                global_num_experts = getattr(moe_config, "num_experts", 0)
            if not global_num_experts:
                continue
            for proj in set(_moe_lora_proj_names(moe_config)):
                for ei in range(global_num_experts):
                    expanded.add(f"experts.{ei}.{proj}")
        return expanded

    def _get_packed_sublayer_suffixes(self, packed_module_suffix: str, n_slices: int) -> list[str] | None:
        sub_suffixes = self._packed_modules_mapping.get(packed_module_suffix)
        if not sub_suffixes:
            return None
        if len(sub_suffixes) != n_slices:
            logger.warning(
                "Packed module mapping[%s] has %d slices but layer expects %d; skipping sublayer lookup",
                packed_module_suffix,
                len(sub_suffixes),
                n_slices,
            )
            return None
        return sub_suffixes

    def set_active_adapter(self, lora_request: LoRARequest | None, lora_scale: float = 1.0) -> None:
        """Set the active LoRA adapter for the pipeline.

        Args:
            lora_request: The LoRA request, or None to deactivate all adapters.
            lora_scale: The external scale for the LoRA adapter.
        """
        if self._closed:
            raise RuntimeError("LoRA manager is closed")
        if self.lora_application == "merged":
            if lora_request is None:
                return
            else:
                self.merge_adapter(lora_request, lora_scale)
            return
        if lora_request is None:
            if self._active_adapter_id is None:
                logger.debug("No lora_request provided and adapters are already inactive")
                return
            logger.debug("No lora_request provided, deactivating all LoRA adapters")
            self._deactivate_all_adapters()
            return
        elif math.isclose(0.0, lora_scale):
            if self._active_adapter_id is None:
                logger.debug("Received LoRA scale 0 with adapters already inactive")
                return
            logger.warning("Received a request with LoRA scale 0; deactivating all LoRA adapters")
            self._deactivate_all_adapters()
            return

        adapter_id = lora_request.lora_int_id
        logger.debug(
            "Setting active adapter: id=%d, name=%s, path=%s, scale=%.2f, cache_size=%d/%d",
            adapter_id,
            lora_request.lora_name,
            lora_request.lora_path,
            lora_scale,
            len(self._registered_adapters),
            self.max_cached_adapters,
        )
        if adapter_id not in self._registered_adapters:
            logger.info("Loading new adapter: id=%d, name=%s", adapter_id, lora_request.lora_name)
            # Add the adapter + add to the cache
            self.add_adapter(lora_request)
        else:
            # Just touch the cache access order
            self._touch_adapter_info(adapter_id)

        self._activate_adapter(adapter_id, lora_scale)

    def set_active_adapters(
        self,
        lora_requests: LoRARequest | list[LoRARequest | None] | tuple[LoRARequest | None, ...] | None,
        lora_scales: float | list[float] | tuple[float, ...] = 1.0,
    ) -> None:
        """Set the active LoRA adapter(s) for the pipeline.

        A single request (or None) behaves exactly like set_active_adapter().
        Multiple requests are composed into one rank-sum adapter whose deltas
        equal sum(scale_i * B_i @ A_i @ x); see _compose_lora_models().
        """
        if lora_requests is None or isinstance(lora_requests, LoRARequest):
            scale = lora_scales[0] if isinstance(lora_scales, (list, tuple)) else lora_scales
            self.set_active_adapter(lora_requests, scale)
            return

        requests = list(lora_requests)
        if isinstance(lora_scales, (list, tuple)):
            scales = list(lora_scales)
        else:
            scales = [lora_scales] * len(requests)
        if len(scales) != len(requests):
            raise ValueError(f"Got {len(requests)} LoRA requests but {len(scales)} scales")

        # Reject duplicate adapters before the zero-scale filter below, so a
        # stack that names the same adapter twice is an error even when one of
        # the entries would be scaled away.
        seen_ids: set[int] = set()
        for req in requests:
            if req is None:
                continue
            if req.lora_int_id in seen_ids:
                raise ValueError(f"Duplicate LoRA adapter in stack: id={req.lora_int_id}")
            seen_ids.add(req.lora_int_id)

        pairs = [
            (req, scale) for req, scale in zip(requests, scales) if req is not None and not math.isclose(0.0, scale)
        ]
        if not pairs:
            self.set_active_adapter(None)
            return
        if len(pairs) == 1:
            self.set_active_adapter(pairs[0][0], pairs[0][1])
            return
        if self.lora_application == "merged":
            raise ValueError("Merged LoRA uses a global policy; stacking multiple LoRA adapters is not supported")

        key = tuple(sorted((req.lora_int_id, LoRAManager._get_rounded_scale(scale)) for req, scale in pairs))
        composed_id = self._composed_adapters.get(key)
        if composed_id is not None and composed_id in self._registered_adapters:
            self._composed_adapters.move_to_end(key)
            self._touch_adapter_info(composed_id)
        else:
            self._composed_adapters.pop(key, None)
            composed_id = self._register_composed_adapter(key, pairs)

        self._activate_adapter(composed_id, 1.0)

    def _register_composed_adapter(
        self,
        key: tuple[tuple[int, float], ...],
        pairs: list[tuple[LoRARequest, float]],
    ) -> int:
        """Load the source adapters, compose them, and register the result as
        a regular adapter so the standard activation/cache paths apply.

        Source adapters are used only until ``torch.cat`` in
        ``_compose_lora_models``: cached ones are reused, missing ones are
        loaded transiently without entering the LRU cache, so stacking works
        with any ``max_cached_adapters`` value (including the default of 1).
        """
        specs: list[tuple[LoRAModel, float]] = []
        validate_composition = getattr(self.pipeline, "_validate_diffusion_lora_composition", None)
        for request, scale in pairs:
            lora_model = self._registered_adapters.get(request.lora_int_id)
            if lora_model is not None:
                self._touch_adapter_info(request.lora_int_id)
            else:
                # Transient load for composition only; never registered, so it
                # cannot evict (or be evicted from) the adapter cache.
                lora_model, _ = self._load_adapter(request)
            if callable(validate_composition):
                validate_composition(lora_model=lora_model)
            specs.append((lora_model, scale))

        composed_key_repr = repr(key)
        composed_id = stable_lora_int_id(composed_key_repr)
        composed_model, peft_helper = self._compose_lora_models(composed_id, specs)

        self._evict_for_new_adapter()
        self._registered_adapters[composed_id] = composed_model
        self._touch_adapter_info(composed_id)
        try:
            self._replace_layers_with_lora(peft_helper)
        except Exception:
            # As in add_adapter: a stack the layers cannot hold must not stay cached.
            self._registered_adapters.pop(composed_id, None)
            self._adapter_access_order.pop(composed_id, None)
            raise

        self._composed_adapters[key] = composed_id
        self._composed_adapters.move_to_end(key)
        while len(self._composed_adapters) > self.max_cached_adapters:
            _, evicted_id = self._composed_adapters.popitem(last=False)
            if evicted_id != composed_id and evicted_id != self._active_adapter_id:
                self.remove_adapter(evicted_id)

        logger.info(
            "Registered composed adapter: id=%d, sources=%s, cache_size=%d/%d",
            composed_id,
            [request.lora_int_id for request, _ in pairs],
            len(self._registered_adapters),
            self.max_cached_adapters,
        )
        return composed_id

    def unpack_lora_projections(
        self, specs: list[tuple[LoRAModel, float]]
    ) -> tuple[list[tuple[LoRAModel, float]], dict[str, list[str]]]:
        """Normalize packed and separate projections to named slices for composition."""
        repack: dict[str, list[str]] = {}
        normalized_specs: list[tuple[LoRAModel, float]] = []
        for model, scale in specs:
            normalized = dict(model.loras)
            for name, weights in model.loras.items():
                if not isinstance(weights, PackedLoRALayerWeights):
                    continue
                prefix, _, suffix = name.rpartition(".")
                mapping = self._packed_modules_mapping.get(suffix)
                if mapping is not None and len(mapping) != len(weights.lora_a):
                    raise ValueError(f"Packed LoRA slice count does not match mapping for {name}")
                names = (
                    [f"{prefix}.{sub}" if prefix else sub for sub in mapping]
                    if mapping is not None
                    else [f"{name}.__slice_{index}" for index in range(len(weights.lora_a))]
                )
                if mapping is None:
                    repack[name] = names
                del normalized[name]
                for index, sub_name in enumerate(names):
                    a, b = weights.lora_a[index], weights.lora_b[index]
                    if a is None or b is None:
                        continue
                    if sub_name in normalized:
                        raise ValueError(f"LoRA contains both packed and separate weights for {sub_name}")
                    normalized[sub_name] = LoRALayerWeights(
                        module_name=sub_name,
                        rank=a.shape[0],
                        lora_alpha=weights.lora_alphas[index],
                        lora_a=a,
                        lora_b=b,
                        scaling=weights.scaling[index],
                    )
            normalized_specs.append((LoRAModel(lora_model_id=model.id, rank=model.rank, loras=normalized), scale))
        return normalized_specs, repack

    def _compose_lora_models(
        self,
        composed_id: int,
        specs: list[tuple[LoRAModel, float]],
    ) -> tuple[LoRAModel, PEFTHelper]:
        """Compose k adapters into one rank-sum adapter per covered module.

        For each module covered by any source adapter, concatenate the A
        matrices along the rank dim and the scale-weighted B matrices along
        the output dim: sum(scale_i * B_i @ A_i @ x) == B_cat @ A_cat @ x.
        Modules covered by only some adapters take just their contributions.
        """
        specs, repack = self.unpack_lora_projections(specs)
        module_names: set[str] = set()
        for lora_model, _ in specs:
            module_names.update(lora_model.loras.keys())

        max_composed_rank = 0
        max_supported_rank = self._VALID_MAX_RANKS[-1]
        composed_loras: dict[str, LoRALayerWeights] = {}
        for module_name in sorted(module_names):
            lora_a_parts: list[torch.Tensor] = []
            lora_b_parts: list[torch.Tensor] = []
            for lora_model, scale in specs:
                weights = lora_model.loras.get(module_name)
                if weights is None:
                    continue
                lora_a_parts.append(weights.lora_a)
                # Fold the checkpoint scaling into B: pipelines with
                # scale-in-epilogue skip optimize(), so weights.scaling may
                # still be non-1 and must not be dropped here.
                lora_b_parts.append(weights.lora_b * (weights.scaling * scale))
            if not lora_a_parts:
                continue
            composed_rank = sum(part.shape[0] for part in lora_a_parts)
            if composed_rank > max_supported_rank:
                raise ValueError(
                    f"Combined LoRA rank for module {module_name} is {composed_rank}, "
                    f"exceeding the maximum supported rank of {max_supported_rank}; "
                    "reduce the number of stacked adapters or their ranks."
                )
            max_composed_rank = max(max_composed_rank, composed_rank)
            # scaling=1.0: the per-adapter scale is already folded into B, so
            # the composed adapter must not be scaled again at bind time.
            composed_loras[module_name] = LoRALayerWeights(
                module_name=module_name,
                rank=composed_rank,
                lora_alpha=composed_rank,
                lora_a=torch.cat(lora_a_parts, dim=0),
                lora_b=torch.cat(lora_b_parts, dim=1),
                scaling=1.0,
            )

        composed_loras = repack_lora_weights(composed_loras, repack, max_composed_rank)

        if not composed_loras:
            raise ValueError("Cannot compose LoRA adapters: none of the adapters cover any module.")

        composed_model = LoRAModel(lora_model_id=composed_id, rank=max_composed_rank, loras=composed_loras)
        peft_helper = PEFTHelper.from_dict(
            {
                "r": max_composed_rank,
                "lora_alpha": max_composed_rank,
                "target_modules": sorted({name.split(".")[-1] for name in composed_loras}),
            }
        )
        return composed_model, peft_helper

    def prepare_merged_adapter(
        self, request: LoRARequest, scale: float = 1.0
    ) -> tuple[LoRAModel, dict[str, torch.Tensor]]:
        """Prepare an adapter without changing the live dense policy.

        Args:
            request: A checkpoint or native tensor adapter request.
            scale: External multiplier applied in fp32.

        Returns:
            Loaded adapter and complete dense values for ``commit_merged_adapter``.

        Raises:
            ValueError: Adapter configuration, names, shapes or values are invalid.
        """
        if self._merged_bank is None or self._closed:
            raise ValueError("An open manager with lora_application='merged' is required")
        if not math.isfinite(scale):
            raise ValueError("Merged LoRA scale must be finite")
        model, config = self._load_adapter(request)
        self._replace_layers_with_lora(config)
        try:
            self._bind_adapter_weights(model, scale)
            prepared = self._merged_bank.prepare(self._lora_modules)
        finally:
            for layer in self._lora_modules.values():
                layer.suspend_lora()
        return model, prepared

    def commit_merged_adapter(
        self,
        model: LoRAModel,
        prepared: dict[str, torch.Tensor],
        group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        """Commit a prepared adapter after every participating rank validated it.

        Args:
            model: Adapter returned by ``prepare_merged_adapter``.
            prepared: Dense values returned alongside that adapter.
            group: Optional CPU process group coordinating commit failures.
        """
        assert self._merged_bank is not None
        self._merged_bank.apply(prepared, group=group)
        self._registered_adapters = {model.id: model}

    def merge_adapter(self, request: LoRARequest, scale: float = 1.0) -> None:
        """Merge a static adapter while inference is quiescent.

        Args:
            request: Checkpoint or tensor adapter request.
            scale: External multiplier applied in fp32.
        """
        model, prepared = self.prepare_merged_adapter(request, scale)
        self.commit_merged_adapter(model, prepared)

    def reset_merged_adapter(self) -> None:
        """Restore the pristine base and discard policy state before a base reload."""
        if self._merged_bank is not None:
            self._merged_bank.close()
        self._registered_adapters.clear()
        self._adapter_scales.clear()
        self._adapter_access_order.clear()
        self._pinned_adapters.clear()

    def _touch_adapter_info(self, adapter_id):
        """Update the current caching ordering info."""
        self._adapter_access_order[adapter_id] = time.time()
        self._adapter_access_order.move_to_end(adapter_id)

    def _update_adapter_scale(self, adapter_id: int, lora_scale: float):
        """Update the adapter scale for a given adapter ID."""
        scale = LoRAManager._get_rounded_scale(lora_scale)
        self._adapter_scales[adapter_id] = scale

    @staticmethod
    def _get_rounded_scale(lora_scale: float):
        """Normalizes a lora scale for use as a key in the _adapter_scales
        dict and in composed-adapter keys. Delegates to the canonical
        ``round_lora_scale`` so manager identity always matches the scheduler
        batch key and KV-cache namespace quantization.
        """
        return round_lora_scale(lora_scale)

    def _validate_pipeline_lora_load(self) -> None:
        load_validator = getattr(self.pipeline, "_validate_diffusion_lora_load", None)
        if callable(load_validator):
            load_validator()

    def _load_adapter(
        self,
        lora_request: LoRARequest,
    ) -> tuple[LoRAModel, PEFTHelper]:
        self._validate_pipeline_lora_load()
        if not self._expected_lora_modules:
            raise ValueError("No supported LoRA modules found in the pipeline.")

        logger.debug("Supported LoRA modules: %s", self._expected_lora_modules)

        if isinstance(lora_request, TensorLoRARequest):
            if self.lora_application != "merged":
                raise ValueError("TensorLoRARequest requires lora_application='merged'")
            if not lora_request.lora_tensors or not lora_request.peft_config:
                raise ValueError("TensorLoRARequest requires lora_tensors and peft_config")
            if not isinstance(lora_request.peft_config, dict):
                raise ValueError(
                    f"TensorLoRARequest.peft_config must be a dict, got {type(lora_request.peft_config).__name__}"
                )
            # Normalize target_modules once at ingest (fail-closed) before
            # handing off to upstream's pass-through PEFTHelper.from_dict.
            normalized_peft_config = dict(lora_request.peft_config)
            normalized_peft_config["target_modules"] = normalize_target_modules(
                normalized_peft_config.get("target_modules"),
                allow_none=False,
            )
            peft_helper = PEFTHelper.from_dict(normalized_peft_config)
            peft_helper.validate_legal(
                self._lora_config(self._get_smallest_valid_max_rank(peft_helper.r), lora_dtype=self.dtype)
            )
            if peft_helper.modules_to_save:
                raise ValueError("Merged LoRA supports A/B adapters only, without modules_to_save")
            weights_mapper = (
                self._merged_spec.weights_mapper
                if self._merged_spec is not None
                else getattr(self.pipeline, "hf_to_vllm_mapper", None)
            )
            lora_model = LoRAModel.from_lora_tensors(
                lora_model_id=lora_request.lora_int_id,
                tensors={
                    name: tensor.to(device="cpu", dtype=self.dtype, copy=True)
                    for name, tensor in lora_request.lora_tensors.items()
                },
                peft_helper=peft_helper,
                device="cpu",
                dtype=self.dtype,
                weights_mapper=weights_mapper,
            )
            for weights in lora_model.loras.values():
                if weights.lora_a is None or weights.lora_b is None:
                    raise ValueError(f"Missing A/B pair for {weights.module_name}")
                if weights.lora_a.ndim != 2 or weights.lora_b.ndim != 2:
                    raise ValueError(f"LoRA factors must be matrices: {weights.module_name}")
                if weights.lora_a.shape[0] != weights.rank or weights.lora_b.shape[1] != weights.rank:
                    raise ValueError(f"LoRA factor rank does not match PEFT config: {weights.module_name}")
            return lora_model, peft_helper

        lora_path = get_adapter_absolute_path(lora_request.lora_path)
        logger.debug("Resolved LoRA path: %s", lora_path)

        model_loader = getattr(self.pipeline, "_load_diffusion_lora_adapter", None)
        loaded = None
        if callable(model_loader):
            loaded = model_loader(
                lora_request=lora_request,
                lora_path=lora_path,
                dtype=self.dtype,
            )

        if loaded is None:
            peft_helper = PEFTHelper.from_local_dir(
                lora_path,
                max_position_embeddings=None,  # no need in diffusion
            )

            lora_model = LoRAModel.from_local_checkpoint(
                lora_path,
                expected_lora_modules=self._expected_lora_modules,
                peft_helper=peft_helper,
                lora_model_id=lora_request.lora_int_id,
                device="cpu",  # consistent w/ vllm's behavior
                dtype=self.dtype,
                model_vocab_size=None,
                weights_mapper=None,
            )
        else:
            lora_model, peft_helper = loaded

        logger.info(
            "Loaded PEFT config: r=%d, lora_alpha=%d, target_modules=%s",
            peft_helper.r,
            peft_helper.lora_alpha,
            peft_helper.target_modules,
        )

        logger.info(
            "Loaded LoRA model: id=%d, num_modules=%d, modules=%s",
            lora_model.id,
            len(lora_model.loras),
            list(lora_model.loras.keys()),
        )

        if self.lora_application == "runtime" and not getattr(self, "_scale_in_epilogue", False):
            for lora in lora_model.loras.values():
                lora.optimize()  # ref: _create_merged_loras_inplace, internal scaling

        return lora_model, peft_helper

    def _get_packed_modules_list(self, module: nn.Module) -> list[str]:
        """Return a packed_modules_list suitable for vLLM LoRA can_replace_layer().

        Transformers frequently use packed projection layers like
        QKVParallelLinear (fused QKV). vLLM's LoRA replacement logic relies on
        `packed_modules_list` length to decide between single-slice vs packed
        LoRA layer implementations.
        """
        if isinstance(module, QKVParallelLinear):
            # Treat QKV as a 3-slice packed projection by default.
            return ["q", "k", "v"]
        if isinstance(module, MergedColumnParallelLinear):
            # 2-slice packed projection (e.g. fused MLP projections).
            return ["0", "1"]
        return []

    def _iter_lora_components(self) -> Iterator[tuple[str, nn.Module]]:
        """Yield named denoiser modules that may contain LoRA-capable layers.

        Framework defaults only cover generic diffusers names: ``transformer``
        (plus ``transformer_2`` for dual-DiT pipelines such as Wan2.2) and
        ``unet`` for SDXL-style pipelines. Model-specific attribute names must
        be declared via ``_dit_modules`` or ``_lora_components``. If the
        denoiser is not scanned, adapters can load while applying to zero
        layers and produce base-identical output.
        """
        if self._merged_spec is not None:
            for component_name in self._merged_spec.components:
                if component_name == "":
                    yield "", self.pipeline
                elif hasattr(self.pipeline, component_name):
                    component = getattr(self.pipeline, component_name)
                    if isinstance(component, nn.Module):
                        yield component_name, component
            return
        default_components = (
            "transformer",
            "transformer_2",
            "unet",
        )
        declared_components = tuple(getattr(self.pipeline, "_dit_modules", ()) or ())
        extra_components = tuple(getattr(self.pipeline, "_lora_components", ()) or ())
        for component_name in dict.fromkeys((*default_components, *declared_components, *extra_components)):
            if not hasattr(self.pipeline, component_name):
                continue
            component = getattr(self.pipeline, component_name)
            if isinstance(component, nn.Module):
                yield component_name, component

    def _get_lora_name_aliases(self, full_module_name: str) -> list[str]:
        name_aliases = (
            self._merged_spec.name_aliases
            if self._merged_spec is not None
            else getattr(self.pipeline, "_get_diffusion_lora_name_aliases", None)
        )
        if callable(name_aliases):
            return list(name_aliases(full_module_name) or ())
        return []

    def _validate_adapter_targets(self, peft_helper: PEFTHelper) -> None:
        """Reject MoE adapters before cache or layer state is mutated."""
        if self._max_num_batched_tokens is not None:
            return

        _matches_target, _ = build_target_module_matcher(
            getattr(peft_helper, "target_modules", None),
            allow_none=self.lora_application != "merged",
        )

        from vllm.model_executor.layers.fused_moe import MoERunner

        for component_name, component in self._iter_lora_components():
            for module_name, module in component.named_modules(remove_duplicate=False):
                if not isinstance(module, MoERunner):
                    continue
                full_module_name = f"{component_name}.{module_name}" if component_name else module_name
                if _matches_target(full_module_name) or any(
                    _matches_target(name) for name in _moe_lora_target_names(full_module_name, module)
                ):
                    raise RuntimeError(MOE_LORA_UNAVAILABLE_ERROR)

    def _replace_layers_with_lora(self, peft_helper: PEFTHelper, *, snapshot: LoRAModel | None = None) -> None:
        """Wrap the layers ``peft_helper`` targets, growing the buffers to its rank first.

        All or nothing: when a wrapper cannot be built (its buffers are
        allocated at the maximum rank, and rank 768 or 1024 can run out of
        memory partway), the wrappers this call installed are removed and the
        previous rank is restored. Otherwise the next adapter, whatever its
        rank, would allocate the remaining layers at the rank that just failed.
        """
        self._validate_adapter_targets(peft_helper)
        previous_rank = self._max_lora_rank
        installed: list[tuple[str, nn.Module, str]] = []
        targets = self._iter_lora_targets(peft_helper)
        if snapshot is not None:
            pending = list(targets)
            self._validate_snapshot_targets(snapshot, pending)
            targets = iter(pending)
        try:
            self._ensure_max_lora_rank(peft_helper.r)
            config = self._buffer_lora_config()
            for component, module_name, full_module_name, module, packed in targets:
                layer = from_layer(
                    layer=module,
                    max_loras=1,
                    lora_config=config,
                    packed_modules_list=packed,
                    model_config=None,
                    max_num_batched_tokens=self._max_num_batched_tokens,
                )
                if layer is module or not isinstance(layer, BaseLayerWithLoRA):
                    if snapshot is not None:
                        raise ValueError(f"Cannot install runtime LoRA target {full_module_name}")
                    continue
                set_buffer_device = getattr(layer, "_set_diffusion_lora_buffer_device", None)
                if callable(set_buffer_device):
                    set_buffer_device(self._resident_lora_device)
                if self.lora_application == "runtime":
                    replace_submodule(component, module_name, layer)
                self._lora_modules[full_module_name] = layer
                installed.append((full_module_name, component, module_name))
                logger.debug("Replaced layer: %s -> %s", full_module_name, type(layer).__name__)
        except Exception:
            for full_module_name, component, module_name in reversed(installed):
                lora_layer = self._lora_modules.pop(full_module_name)
                if self.lora_application == "runtime":
                    replace_submodule(component, module_name, lora_layer.base_layer)
            if self._max_lora_rank != previous_rank:
                self._restore_max_lora_rank(previous_rank)
            elif installed:
                invalidate_denoise_graphs("LoRA layer installation failed")
            raise

    def _iter_lora_targets(self, peft_helper: PEFTHelper) -> Iterator[tuple[nn.Module, str, str, nn.Module, list[str]]]:
        """Find matching unwrapped modules without allocating buffers or installing hooks."""
        _matches_target, is_filtered = build_target_module_matcher(
            getattr(peft_helper, "target_modules", None),
            allow_none=self.lora_application != "merged",
        )

        for component_name, component in self._iter_lora_components():
            # Collect replacements first to avoid mutating the module tree
            # while iterating over named_modules().
            pending_replacements: list[tuple[str, str, nn.Module, list[str]]] = []
            from vllm.model_executor.layers.fused_moe import MoERunner

            moe_runner_module_names: set[str] = set()

            for module_name, module in component.named_modules(remove_duplicate=False):
                # Don't recurse into already-replaced LoRA wrappers. Their
                # original LinearBase lives under "base_layer", and replacing
                # that again would nest LoRA wrappers and break execution.
                if isinstance(module, BaseLayerWithLoRA) or "base_layer" in module_name.split("."):
                    continue

                # Wrapping a runner moves its children under base_layer.
                # Skip collected runners and descendants to avoid duplicate wrapping.
                if any(module_name == p or module_name.startswith(p + ".") for p in moe_runner_module_names):
                    continue

                full_module_name = f"{component_name}.{module_name}" if component_name else module_name
                if full_module_name in self._lora_modules:
                    logger.debug("Layer %s already replaced, skipping", full_module_name)
                    continue

                packed_modules_list = self._get_packed_modules_list(module)
                select_packed = getattr(self.pipeline, "_get_diffusion_lora_packed_modules", None)
                if callable(select_packed):
                    selected = select_packed(full_module_name, module)
                    if selected is not None:
                        packed_modules_list = selected

                # Match MoE targets by logical projection names, not the runner name.
                is_moe_runner = isinstance(module, MoERunner)
                moe_target_names: list[str] | None = None
                if is_moe_runner:
                    moe_target_names = _moe_lora_target_names(full_module_name, module)

                if is_filtered:
                    should_replace = _matches_target(full_module_name)
                    if not should_replace:
                        should_replace = any(
                            _matches_target(alias) for alias in self._get_lora_name_aliases(full_module_name)
                        )
                    if not should_replace and len(packed_modules_list) > 1:
                        prefix, _, packed_suffix = full_module_name.rpartition(".")
                        sub_suffixes = self._get_packed_sublayer_suffixes(packed_suffix, len(packed_modules_list))
                        if sub_suffixes is not None:
                            for sub_suffix in sub_suffixes:
                                sub_full_name = f"{prefix}.{sub_suffix}" if prefix else sub_suffix
                                if _matches_target(sub_full_name) or any(
                                    _matches_target(alias) for alias in self._get_lora_name_aliases(sub_full_name)
                                ):
                                    should_replace = True
                                    break
                    if not should_replace and moe_target_names is not None:
                        should_replace = any(_matches_target(name) for name in moe_target_names)
                    if not should_replace:
                        continue

                if is_moe_runner:
                    moe_runner_module_names.add(module_name)

                pending_replacements.append((module_name, full_module_name, module, packed_modules_list))

            for module_name, full_module_name, module, packed_modules_list in pending_replacements:
                if self.lora_application == "merged":
                    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

                    if isinstance(module, MoERunner) or not isinstance(
                        getattr(module, "quant_method", None), UnquantizedLinearMethod
                    ):
                        raise ValueError(f"Merged LoRA requires unquantized linear layers: {full_module_name}")
                yield component, module_name, full_module_name, module, packed_modules_list

    def _ensure_moe_lora_context(self) -> None:
        """Wrap MoE runners and publish mapping before the first forward.

        ``configure_diffusion_vllm_config`` sets ``lora_config`` when MoE PEFT
        has a startup adapter or ``enable_moe_lora``. TRTLLM LoRA experts then
        require a context on every apply(), including baseline generate().

        Skipped when the pipeline sets ``diffusion_lora_defer_moe_wrap``; its
        runners are then wrapped only when a loaded adapter targets them.
        """
        if self._max_num_batched_tokens is None or self._defer_moe_wrap:
            return
        if self._max_lora_rank <= 0:
            self._ensure_max_lora_rank(min(self._VALID_MAX_RANKS))
        if self.lora_application == "merged":
            return
        self._replace_moe_runners_with_lora()
        self._publish_moe_lora_context()

    def _replace_moe_runners_with_lora(self) -> None:
        """Replace every MoE runner so LoRA-capable kernels get a mapping."""
        from vllm.model_executor.layers.fused_moe import MoERunner

        lora_config = self._buffer_lora_config()
        for component_name, component in self._iter_lora_components():
            pending: list[tuple[str, str, nn.Module]] = []
            runner_names: set[str] = set()
            for module_name, module in component.named_modules(remove_duplicate=False):
                if isinstance(module, BaseLayerWithLoRA) or "base_layer" in module_name.split("."):
                    continue
                if any(module_name == p or module_name.startswith(p + ".") for p in runner_names):
                    continue
                if not isinstance(module, MoERunner):
                    continue
                full_module_name = f"{component_name}.{module_name}"
                if full_module_name in self._lora_modules:
                    continue
                runner_names.add(module_name)
                pending.append((module_name, full_module_name, module))
            for module_name, full_module_name, module in pending:
                lora_layer = from_layer(
                    layer=module,
                    max_loras=1,
                    lora_config=lora_config,
                    packed_modules_list=[],
                    model_config=None,
                    max_num_batched_tokens=self._max_num_batched_tokens,
                )
                if lora_layer is not module and isinstance(lora_layer, BaseLayerWithLoRA):
                    set_buffer_device = getattr(lora_layer, "_set_diffusion_lora_buffer_device", None)
                    if callable(set_buffer_device):
                        set_buffer_device(self._resident_lora_device)
                    replace_submodule(component, module_name, lora_layer)
                    self._lora_modules[full_module_name] = lora_layer
                    logger.debug("Replaced MoE runner: %s -> %s", full_module_name, type(lora_layer).__name__)

    @staticmethod
    def _lora_config(max_lora_rank: int, **fields: Any) -> LoRAConfig:
        """A vLLM ``LoRAConfig`` whose rank may be one of ``_EXTENDED_MAX_RANKS``.

        The config validates its rank against vLLM's Literal on construction
        only, so an extended rank is assigned afterwards; every consumer reads
        it as a plain buffer size.
        """
        vllm_max_rank = max(get_args(MaxLoRARanks))
        config = LoRAConfig(max_lora_rank=min(max_lora_rank, vllm_max_rank), **fields)
        if max_lora_rank > vllm_max_rank:
            config.max_lora_rank = max_lora_rank
        return config

    def _buffer_lora_config(self, max_rank: int | None = None) -> LoRAConfig:
        """The config per-layer LoRA buffers are allocated from."""
        return self._lora_config(
            self._max_lora_rank if max_rank is None else max_rank,
            max_loras=1,
            max_cpu_loras=self.max_cached_adapters,
            lora_dtype=self.dtype,
            fully_sharded_loras=False,
        )

    def _ensure_max_lora_rank(self, min_rank: int) -> None:
        """Ensure LoRA buffers can accommodate adapters up to `min_rank`.

        We allocate per-layer LoRA buffers once when we first replace layers.
        If a later adapter has a larger rank, we need to reinitialize those
        buffers and re-apply the currently active adapter.
        """
        if min_rank <= self._max_lora_rank:
            return

        valid_max_rank = self._get_smallest_valid_max_rank(min_rank)

        logger.info("Increasing max LoRA rank: %d -> %d", self._max_lora_rank, valid_max_rank)
        previous_rank = self._max_lora_rank
        self._max_lora_rank = valid_max_rank
        self._moe_punica_wrapper = None

        if not self._lora_modules:
            return

        # Recreate per-layer buffers with the new maximum rank. The previous
        # upload is gone, so nothing may be re-armed afterwards.
        try:
            lora_config = self._buffer_lora_config()
            for lora_layer in self._lora_modules.values():
                lora_layer.create_lora_weights(max_loras=1, lora_config=lora_config, model_config=None)
        except Exception:
            # A growth that fails partway (an allocation at rank 768 or 1024 can)
            # leaves layers at two ranks.
            self._restore_max_lora_rank(previous_rank)
            raise
        self._suspended_adapter_id = None
        invalidate_denoise_graphs("LoRA buffers reallocated")

        # Re-apply active adapter if needed (buffers were reset).
        if self._active_adapter_id is not None:
            active_id = self._active_adapter_id
            active_scale = self._adapter_scales[active_id]
            self._active_adapter_id = None
            self._activate_adapter(active_id, active_scale)
        else:
            self._publish_moe_lora_context()

    def _restore_max_lora_rank(self, previous_rank: int) -> None:
        """Put every wrapped layer back at ``previous_rank`` with nothing uploaded.

        A retry then grows again from a consistent state instead of binding
        into buffers of another rank.
        """
        self._max_lora_rank = previous_rank
        self._moe_punica_wrapper = None
        self._suspended_adapter_id = None
        self._active_adapter_id = None
        if previous_rank > 0:
            lora_config = self._buffer_lora_config()
            for lora_layer in self._lora_modules.values():
                lora_layer.create_lora_weights(max_loras=1, lora_config=lora_config, model_config=None)
        invalidate_denoise_graphs("LoRA buffer growth failed")

    @classmethod
    def _get_smallest_valid_max_rank(cls, min_rank: int) -> int:
        """Given a LoRA rank, get the smallest max rank that can support it."""
        if min_rank <= 0:
            raise ValueError(f"Invalid LoRA rank: {min_rank}")

        allowed_ranks = [rank for rank in cls._VALID_MAX_RANKS if rank >= min_rank]
        if not allowed_ranks:
            raise ValueError(f"LoRA rank of {min_rank} exceeds max allowed rank of {max(cls._VALID_MAX_RANKS)}")

        return min(allowed_ranks)

    def _get_lora_weights(
        self,
        lora_model: LoRAModel,
        full_module_name: str,
    ) -> LoRALayerWeights | PackedLoRALayerWeights | None:
        """Best-effort lookup for LoRA weights by name.

        Tries:
        - Full module name (e.g. transformer.blocks.0.attn.to_qkv)
        - Relative name without the top-level component (e.g. blocks.0.attn.to_qkv)
        - Suffix-only name (e.g. to_qkv)
        """
        lora_weights = lora_model.get_lora(full_module_name)
        if lora_weights is not None:
            return lora_weights

        component_relative_name = full_module_name.split(".", 1)[-1] if "." in full_module_name else full_module_name
        lora_weights = lora_model.get_lora(component_relative_name)
        if lora_weights is not None:
            return lora_weights

        module_suffix = full_module_name.split(".")[-1]
        lora_weights = lora_model.get_lora(module_suffix)
        if lora_weights is not None:
            return lora_weights

        # Model-scoped namespace aliases (declared on MergedLoRASpec or the
        # pipeline's _get_diffusion_lora_name_aliases hook).
        for alias in self._get_lora_name_aliases(full_module_name):
            lora_weights = lora_model.get_lora(alias)
            if lora_weights is not None:
                return lora_weights

        return None

    def _is_active_at_scale(self, adapter_id: int, scale: float) -> bool:
        """True if the adapter_id is active and the current scale matches."""
        rounded_scale = LoRAManager._get_rounded_scale(scale)
        is_active = self._active_adapter_id == adapter_id
        matches_scale = self._adapter_scales.get(adapter_id) == rounded_scale
        return is_active and matches_scale

    @staticmethod
    def _validate_factor_shapes(
        base: nn.Module,
        weights: LoRALayerWeights | PackedLoRALayerWeights,
        slice_index: int | None = None,
    ) -> None:
        """Reject malformed global factors before slot copying can pad them."""
        if isinstance(base, QKVParallelLinear):
            output_sizes = [
                base.total_num_heads * base.head_size,
                base.total_num_kv_heads * base.head_size,
                base.total_num_kv_heads * base.v_head_size,
            ]
        elif isinstance(base, MergedColumnParallelLinear):
            output_sizes = base.output_sizes
        else:
            output_sizes = [base.output_size]
        if isinstance(weights, PackedLoRALayerWeights):
            factors = list(zip(weights.lora_a, weights.lora_b))
            if len(factors) != len(output_sizes):
                raise ValueError("LoRA factor shapes do not match packed output slices")
        else:
            factors = [(weights.lora_a, weights.lora_b)]
            output_sizes = [sum(output_sizes) if slice_index is None else output_sizes[slice_index]]
        for (a, b), rows in zip(factors, output_sizes):
            if a is None and b is None:
                continue
            if (
                a is None
                or b is None
                or a.ndim != 2
                or b.ndim != 2
                or a.shape[1] != base.input_size
                or b.shape[0] != rows
                or a.shape[0] != b.shape[1]
            ):
                raise ValueError(f"LoRA factor shapes require A[rank, {base.input_size}] and B[{rows}, rank]")

    def _packed_lora_weights(self, model: LoRAModel, name: str, slices: int) -> list[LoRALayerWeights | None]:
        prefix, _, suffix = name.rpartition(".")
        result: list[LoRALayerWeights | None] = []
        for sub in self._get_packed_sublayer_suffixes(suffix, slices) or ():
            weights = self._get_lora_weights(model, f"{prefix}.{sub}" if prefix else sub)
            result.append(None if isinstance(weights, PackedLoRALayerWeights) else weights)
        return result

    def _bind_adapter_weights(self, lora_model: LoRAModel, scale: float) -> None:
        binding_validator = (
            self._merged_spec.validate_binding
            if self._merged_spec is not None
            else getattr(self.pipeline, "_validate_diffusion_lora_binding", None)
        )
        # Track successful bindings for generic and model-specific validation.
        lora_names_by_id = {id(weights): name for name, weights in lora_model.loras.items()}
        bound_lora_names: set[str] = set()
        binding_scale = 1.0 if self.lora_application == "merged" else scale

        def _record_bound(weights: LoRALayerWeights | PackedLoRALayerWeights) -> None:
            name = lora_names_by_id.get(id(weights))
            if name is not None:
                bound_lora_names.add(name)

        # activate weights in each LoRA layer
        for full_module_name, lora_layer in self._lora_modules.items():
            lora_weights = self._get_lora_weights(lora_model, full_module_name)
            if self.lora_application == "merged" and lora_weights is not None:
                self._validate_factor_shapes(lora_layer.base_layer, lora_weights)
                scaling = (
                    lora_weights.scaling
                    if isinstance(lora_weights, PackedLoRALayerWeights)
                    else [lora_weights.scaling] * getattr(lora_layer, "n_slices", 1)
                )
                lora_layer._merged_lora_scales = tuple(0.0 if value is None else value * scale for value in scaling)
            # MoE weights need per-expert gathering before the dense binding path.
            if self._bind_moe_adapter_weights(
                full_module_name=full_module_name,
                lora_layer=lora_layer,
                lora_model=lora_model,
                scale=scale,
                bound_lora_names_cb=_record_bound,
            ):
                continue

            if lora_weights is None:
                n_slices = getattr(lora_layer, "n_slices", 1)
                if n_slices > 1:
                    sub_loras = self._packed_lora_weights(lora_model, full_module_name, n_slices)
                    if not any(sub is not None for sub in sub_loras):
                        lora_layer.reset_lora(0)
                        continue

                    lora_a_list: list[torch.Tensor | None] = []
                    lora_b_list: list[torch.Tensor | None] = []
                    for slice_index, sub_lora in enumerate(sub_loras):
                        if sub_lora is None:
                            lora_a_list.append(None)
                            lora_b_list.append(None)
                            continue
                        if self.lora_application == "merged":
                            self._validate_factor_shapes(lora_layer.base_layer, sub_lora, slice_index)
                        lora_a_list.append(sub_lora.lora_a)
                        lora_b_list.append(sub_lora.lora_b * binding_scale)

                    lora_layer.set_lora(index=0, lora_a=lora_a_list, lora_b=lora_b_list)
                    if self.lora_application == "merged":
                        lora_layer._merged_lora_scales = tuple(
                            0.0 if sub is None else sub.scaling * scale for sub in sub_loras
                        )
                    for sub_lora in sub_loras:
                        if sub_lora is not None:
                            _record_bound(sub_lora)
                    logger.debug(
                        "Activated packed LoRA for %s via submodules (scale=%.2f)",
                        full_module_name,
                        scale,
                    )
                else:
                    lora_layer.reset_lora(0)
                continue

            if getattr(self, "_scale_in_epilogue", False):
                if isinstance(lora_weights, PackedLoRALayerWeights) or getattr(lora_layer, "n_slices", 1) != 1:
                    raise ValueError("Epilogue-scaled LoRA requires one fused A/B pair per layer")
                lora_layer.set_lora(index=0, lora_a=lora_weights.lora_a, lora_b=lora_weights.lora_b)
                setattr(lora_layer, "_diffusion_lora_epilogue_scale", float(lora_weights.scaling) * scale)
                _record_bound(lora_weights)
                continue

            # Packed LoRA weights already provide per-slice tensors.
            if isinstance(lora_weights, PackedLoRALayerWeights):
                lora_a_list = lora_weights.lora_a
                lora_b_list = [
                    None if b is None else b * binding_scale  # type: ignore[operator]
                    for b in lora_weights.lora_b
                ]
                lora_layer.set_lora(index=0, lora_a=lora_a_list, lora_b=lora_b_list)
                _record_bound(lora_weights)
                logger.debug(
                    "Activated packed LoRA for %s (scale=%.2f)",
                    full_module_name,
                    scale,
                )
                continue

            # Fused (non-packed) weights: if the layer is multi-slice, split B.
            n_slices = getattr(lora_layer, "n_slices", 1)
            if n_slices > 1:
                output_slices = getattr(lora_layer, "output_slices", None)
                if output_slices is None:
                    lora_layer.reset_lora(0)
                    continue

                # HunyuanImage-3 fused ``qkv_proj`` LoRA-B rows are
                # GQA-interleaved in the checkpoint (per-KV-head
                # [Q-group, K, V]); de-interleave them to the block layout
                # [all Q, all K, all V] the QKV output slices expect. The
                # checkpoint sizes exclude replicated KV heads; set_lora()
                # selects the appropriate Q shard and shared KV shard.
                deinterleave = (
                    self._merged_spec.deinterleave_fused_qkv_lora_b
                    if self._merged_spec is not None
                    else getattr(self.pipeline, "_deinterleave_fused_qkv_lora_b", None)
                )
                if isinstance(getattr(lora_layer, "base_layer", None), QKVParallelLinear) and callable(deinterleave):
                    deinterleaved = deinterleave(lora_weights.lora_b)
                    base = lora_layer.base_layer
                    output_sizes = (
                        base.total_num_heads * base.head_size,
                        base.total_num_kv_heads * base.head_size,
                        base.total_num_kv_heads * base.v_head_size,
                    )
                    if (
                        deinterleaved is None
                        or len(output_sizes) != n_slices
                        or deinterleaved.shape[0] != sum(output_sizes)
                    ):
                        raise ValueError(
                            f"LoRA adapter {lora_model.id} binding is incomplete for {full_module_name}: "
                            "cannot establish HunyuanImage-3 fused-QKV layout "
                            f"(lora_b.shape[0]={lora_weights.lora_b.shape[0]}, "
                            f"expected output_sizes={output_sizes})"
                        )
                    b_splits = list(torch.split(deinterleaved, list(output_sizes), dim=0))
                else:
                    base = getattr(lora_layer, "base_layer", None)
                    if isinstance(base, MergedColumnParallelLinear):
                        # Adapter B contains global rows. The LoRA layer
                        # slices each packed segment for its TP rank below.
                        output_slices = base.output_sizes
                    elif isinstance(base, QKVParallelLinear):
                        if base.v_head_size != base.head_size:
                            raise ValueError(
                                f"LoRA adapter {lora_model.id} cannot bind {full_module_name}: "
                                f"v_head_size={base.v_head_size} differs from head_size={base.head_size}"
                            )
                        output_slices = (
                            base.total_num_heads * base.head_size,
                            base.total_num_kv_heads * base.head_size,
                            base.total_num_kv_heads * base.head_size,
                        )
                    total = sum(output_slices)
                    if lora_weights.lora_b.shape[0] != total:
                        raise ValueError(
                            f"LoRA adapter {lora_model.id} binding is incomplete for {full_module_name}: "
                            f"lora_b.shape[0]={lora_weights.lora_b.shape[0]} != "
                            f"sum(output_slices)={total} for output_slices={tuple(output_slices)}"
                        )
                    b_splits = list(torch.split(lora_weights.lora_b, list(output_slices), dim=0))

                lora_a_list = [lora_weights.lora_a] * n_slices
                lora_b_list = [b * binding_scale for b in b_splits]
                lora_layer.set_lora(index=0, lora_a=lora_a_list, lora_b=lora_b_list)
                _record_bound(lora_weights)
                logger.debug(
                    "Activated fused LoRA for packed layer %s (scale=%.2f)",
                    full_module_name,
                    scale,
                )
                continue

            scaled_lora_b = lora_weights.lora_b * binding_scale
            lora_layer.set_lora(index=0, lora_a=lora_weights.lora_a, lora_b=scaled_lora_b)
            _record_bound(lora_weights)
            logger.debug(
                "Activated LoRA for %s: lora_a shape=%s, lora_b shape=%s, scale=%.2f",
                full_module_name,
                lora_weights.lora_a.shape,
                lora_weights.lora_b.shape,
                scale,
            )

        all_lora_names = set(lora_model.loras)
        # Exclude only confirmed remote experts of known MoE layers under EP.
        from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
        from vllm.model_executor.layers.fused_moe import MoERunner

        non_local_expert_names: set[str] = set()
        for full_module_name, lora_layer in self._lora_modules.items():
            base_layer = getattr(lora_layer, "base_layer", None)
            if not isinstance(base_layer, MoERunner):
                continue
            if not isinstance(lora_layer, FusedMoEWithLoRA):
                continue
            local_num_experts = getattr(lora_layer, "local_num_experts", None)
            if not local_num_experts:
                continue
            if not getattr(lora_layer, "use_ep", False):
                continue
            ep_rank = getattr(lora_layer, "ep_rank", 0)
            global_num_experts = lora_layer.global_num_experts
            local_start = ep_rank * local_num_experts
            proj_names = _moe_lora_proj_names(getattr(base_layer, "moe_config", None))
            for global_ei in range(global_num_experts):
                if local_start <= global_ei < local_start + local_num_experts:
                    continue
                for proj in proj_names:
                    cand = f"{full_module_name}.{global_ei}.{proj}"
                    # Resolve to the PEFT namespace exactly as binding does.
                    sub = self._get_lora_weights(lora_model, cand)
                    if sub is not None:
                        name = lora_names_by_id.get(id(sub))
                        if name is not None:
                            non_local_expert_names.add(name)
        non_local_expert_names -= bound_lora_names
        unbound_lora_names = sorted(all_lora_names - bound_lora_names - non_local_expert_names)
        expected_count = len(all_lora_names) - len(non_local_expert_names)
        # A sparse adapter can target only remote experts on this rank. That
        # is a valid local no-op, unlike an empty or wholly unmatched adapter.
        if not all_lora_names or unbound_lora_names or (expected_count and not bound_lora_names):
            raise ValueError(
                f"LoRA adapter {lora_model.id} binding is incomplete: "
                f"bound={len(bound_lora_names)}/{expected_count}, "
                f"unbound modules={unbound_lora_names}; "
                f"expected target modules in {sorted(self._expected_lora_modules)}"
            )

        if callable(binding_validator):
            binding_validator(
                lora_model=lora_model,
                bound_lora_names=frozenset(bound_lora_names),
            )

    def _bind_moe_adapter_weights(
        self,
        *,
        full_module_name: str,
        lora_layer,
        lora_model: LoRAModel,
        scale: float,
        bound_lora_names_cb,
    ) -> bool:
        """Bind per-expert PEFT weights to a MoE LoRA wrapper.

        Returns ``False`` for non-MoE layers. For MoE layers, gathers this
        rank's expert factors in upstream ``[w1, w2, w3]`` order, zero-fills
        missing factors, and writes them to slot 0.
        """
        from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
        from vllm.model_executor.layers.fused_moe import MoERunner

        base_layer = getattr(lora_layer, "base_layer", None)
        if not isinstance(base_layer, MoERunner):
            return False
        if not isinstance(lora_layer, FusedMoEWithLoRA):
            return False

        moe_config = getattr(base_layer, "moe_config", None)
        local_num_experts = getattr(lora_layer, "local_num_experts", None)
        use_ep = bool(getattr(lora_layer, "use_ep", False))
        ep_rank = getattr(lora_layer, "ep_rank", 0)
        is_gated = bool(getattr(moe_config, "is_act_and_mul", True))
        proj_names = _moe_lora_proj_names(moe_config)  # [w1, w2, w3]

        prefix = full_module_name
        per_proj: list[list] = []  # per-projection list of (lora_a, lora_b) or None
        any_found = False
        for proj in proj_names:
            expert_factors: list = []
            if local_num_experts is None:
                per_proj.append(expert_factors)
                continue
            for ei in range(local_num_experts):
                # PEFT uses global expert IDs; convert local IDs under EP.
                global_ei = ep_rank * local_num_experts + ei if use_ep else ei
                cand = f"{prefix}.{global_ei}.{proj}"
                sub = self._get_lora_weights(lora_model, cand)
                if sub is not None and not isinstance(sub, PackedLoRALayerWeights):
                    expert_factors.append((sub.lora_a, sub.lora_b))
                    any_found = True
                    bound_lora_names_cb(sub)
                else:
                    expert_factors.append(None)
            per_proj.append(expert_factors)

        if not any_found:
            lora_layer.reset_lora(0)
            return True

        # Upstream requires every slot and expert; missing factors mean zero delta.
        reference_a, reference_b = next(f for factors in per_proj for f in factors if f is not None)
        hidden = lora_layer.hidden_size
        intermediate = lora_layer.intermediate_size_per_partition * lora_layer.tp_size
        lora_a_list: list[torch.Tensor] = []
        lora_b_list: list[torch.Tensor] = []
        for proj, factors in zip(proj_names, per_proj):
            template = next((f for f in factors if f is not None), None)
            if template is None:
                rank = reference_a.shape[0]
                in_features, out_features = (intermediate, hidden) if proj == "down_proj" else (hidden, intermediate)
                zero_a = reference_a.new_zeros((rank, in_features))
                zero_b = reference_b.new_zeros((out_features, rank))
            else:
                zero_a, zero_b = (torch.zeros_like(t) for t in template)
            a_stack = torch.stack([zero_a if f is None else f[0] for f in factors], dim=0)
            b_stack = torch.stack([zero_b if f is None else f[1] for f in factors], dim=0)
            lora_a_list.append(a_stack)
            # Scaling B yields scale * (B @ A).
            lora_b_list.append(b_stack * scale)

        lora_layer.set_lora(index=0, lora_a=lora_a_list, lora_b=lora_b_list)
        logger.debug(
            "Activated MoE LoRA for %s (local_experts=%d, gated=%s, ep=%s, scale=%.2f)",
            full_module_name,
            local_num_experts,
            is_gated,
            use_ep,
            scale,
        )
        return True

    def _reset_lora_layers(self) -> None:
        for lora_layer in self._lora_modules.values():
            lora_layer.reset_lora(0)
        self._suspended_adapter_id = None
        invalidate_denoise_graphs("LoRA layers reset")

    def _moe_token_lora_mapping(self) -> tuple[LoRAMapping, list[int | None]]:
        """Build a uniform token mapping for the current adapter state.

        Slot 0 is the no-adapter sentinel. Punica maps it to ``-1``, which sets
        ``no_lora_flag`` so TRTLLM LoRA experts take the base-model fast path.
        """
        max_tokens = self._max_num_batched_tokens
        if max_tokens is None:
            raise RuntimeError(MOE_LORA_UNAVAILABLE_ERROR)
        slot = 1 if self._active_adapter_id is not None else 0
        mapping = LoRAMapping(
            index_mapping=(slot,) * max_tokens,
            prompt_mapping=(slot,),
            is_prefill=False,
        )
        lora_index_to_id: list[int | None] = [1] if slot == 1 else [None]
        return mapping, lora_index_to_id

    def _get_moe_punica_wrapper(self):
        """Lazily create the shared MoE token-to-slot mapping."""
        if self._moe_punica_wrapper is not None:
            return self._moe_punica_wrapper
        from vllm.lora.punica_wrapper import get_punica_wrapper

        max_tokens = self._max_num_batched_tokens
        if max_tokens is None:
            raise RuntimeError(MOE_LORA_UNAVAILABLE_ERROR)
        # GPU Punica requires LoRAConfig; also pass it to NPU.
        lora_config = self._buffer_lora_config()
        punica = get_punica_wrapper(max_tokens, max_batches=1, device=self.device, lora_config=lora_config)
        mapping, lora_index_to_id = self._moe_token_lora_mapping()
        punica.update_metadata(mapping, lora_index_to_id, 1, 0)
        self._moe_punica_wrapper = punica
        return punica

    def _publish_moe_lora_context(self) -> None:
        """Publish weight buffers and enablement through each MoE wrapper's mapping.

        Republish after buffer reallocation so kernels reference the current tensors.
        Refresh the punica token mapping so baseline (no adapter) and adapted
        forwards select the matching TRTLLM path.
        """
        from vllm.lora.layers.fused_moe import FusedMoEWithLoRA

        moe_wrappers = [ll for ll in self._lora_modules.values() if isinstance(ll, FusedMoEWithLoRA)]
        if not moe_wrappers:
            return
        if self._active_adapter_id is None:
            # Some kernels treat a published context as the LoRA enable switch.
            # Detach it while idle where possible, but retain a mapping for
            # kernels that require a context to take their no-adapter fast path.
            needs_context = [
                layer
                for layer in moe_wrappers
                if moe_lora_kernel_requires_context(layer) or not detach_moe_lora_context(layer)
            ]
            detached = len(moe_wrappers) - len(needs_context)
            if detached:
                logger.debug("Detached idle MoE LoRA context on %d wrapper(s)", detached)
            if not needs_context:
                return
            moe_wrappers = needs_context
        punica = self._get_moe_punica_wrapper()
        mapping, lora_index_to_id = self._moe_token_lora_mapping()
        punica.update_metadata(mapping, lora_index_to_id, 1, 0)
        for lora_layer in moe_wrappers:
            lora_layer.set_mapping(punica)
        logger.debug("Published MoE LoRA context on %d wrapper(s)", len(moe_wrappers))

    def _activate_adapter(self, adapter_id: int, scale: float) -> None:
        if self._is_active_at_scale(adapter_id, scale):
            logger.debug("Adapter %d already active at scale %.3f skipping", adapter_id, scale)
            return

        merged_adapters = getattr(self, "_merged_adapters", {})
        if self._suspended_adapter_id == adapter_id and self._adapter_scales.get(
            adapter_id
        ) == LoRAManager._get_rounded_scale(scale):
            # Weights are still uploaded from an earlier activation; re-arming
            # the masks avoids rebuilding and re-uploading every layer.
            if adapter_id in merged_adapters:
                merged_adapters[adapter_id].activate()
            else:
                for lora_layer in self._lora_modules.values():
                    lora_layer.resume_lora()
            self._suspended_adapter_id = None
            self._active_adapter_id = adapter_id
            self._publish_moe_lora_context()
            invalidate_denoise_graphs(f"LoRA adapter {adapter_id} re-armed")
            logger.debug("Re-armed suspended adapter %d", adapter_id)
            return

        bank = merged_adapters.get(adapter_id)
        if bank is not None and self._adapter_scales.get(adapter_id) != self._get_rounded_scale(scale):
            raise ValueError("A merged LoRA adapter cannot change scale after preparation")
        logger.info("Activating adapter: id=%d", adapter_id)
        lora_model = self._registered_adapters[adapter_id]
        if self._active_adapter_id in merged_adapters:
            self._deactivate_all_adapters()
        # Binding overwrites slot 0 incrementally. Invalidate the fast-path
        # state before the first mutation and leave every wrapper inactive if
        # any set_lora() call or model validator fails.
        self._active_adapter_id = None
        self._suspended_adapter_id = None
        try:
            self._bind_adapter_weights(lora_model, scale)
            # Publish after binding so kernels see the current weight buffers.
            self._publish_moe_lora_context()
            create_merged = getattr(self.pipeline, "_create_diffusion_merged_lora", None)
            if bank is None and callable(create_merged):
                bank = create_merged(lora_model=lora_model, modules=self._lora_modules, scale=scale)
                if bank is not None:
                    merged_adapters[adapter_id] = bank
            if bank is not None:
                for layer in self._lora_modules.values():
                    layer.suspend_lora()
                bank.activate()
        except Exception:
            bank = merged_adapters.pop(adapter_id, None)
            if bank is not None:
                bank.close()
            self._reset_lora_layers()
            # Roll back to the no-adapter mapping: the token mapping is derived
            # from ``_active_adapter_id``, which is still None here.
            self._publish_moe_lora_context()
            raise

        self._active_adapter_id = adapter_id
        self._active_scale = scale
        self._update_adapter_scale(adapter_id, scale)
        # Republish now that the adapter state is committed. The mapping is
        # derived from ``_active_adapter_id``, so the publish inside ``try``
        # still binds slot 0; without this the MoE kernels would keep taking
        # the no-LoRA path and silently skip the expert contribution.
        self._publish_moe_lora_context()
        invalidate_denoise_graphs(f"LoRA adapter {adapter_id} activated")

    def _deactivate_all_adapters(self) -> None:
        if self._active_adapter_id is None:
            logger.debug("All adapters already inactive")
            return
        logger.info("Suspending all adapters: %d layers", len(self._lora_modules))
        bank = getattr(self, "_merged_adapters", {}).get(self._active_adapter_id)
        if bank is not None:
            bank.suspend()
        for lora_layer in self._lora_modules.values():
            lora_layer.suspend_lora()
        self._suspended_adapter_id = self._active_adapter_id
        self._active_adapter_id = None
        self._publish_moe_lora_context()
        invalidate_denoise_graphs("LoRA adapters suspended")
        logger.debug("All adapters deactivated")

    def _evict_for_new_adapter(self) -> None:
        """Evict unpinned registered adapters until we have room for a new
        adapter to be loaded."""
        while len(self._registered_adapters) > (self.max_cached_adapters - 1):
            # Pick LRU among non-pinned adapters
            evict_candidates = [aid for aid in self._adapter_access_order.keys() if aid not in self._pinned_adapters]
            if not evict_candidates:
                logger.warning(
                    "Cache full (%d) but all adapters are pinned; cannot evict. "
                    "Increase max_cached_adapters or unpin adapters.",
                    self.max_cached_adapters,
                )
                break

            lru_adapter_id = evict_candidates[0]
            logger.info(
                "Evicting LRU adapter: id=%d (cache: %d/%d)",
                lru_adapter_id,
                len(self._registered_adapters),
                self.max_cached_adapters,
            )
            self.remove_adapter(lru_adapter_id)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        """
        Add a new adapter to the cache without activating it.
        """
        if self.lora_application == "merged":
            raise ValueError("Use a weight-update session for merged LoRA; add_lora is for runtime adapters")
        adapter_id = lora_request.lora_int_id

        if adapter_id in self._registered_adapters:
            logger.debug("Adapter %d already registered, skipping", adapter_id)
            return False

        logger.info("Adding new adapter: id=%d, name=%s", adapter_id, lora_request.lora_name)

        lora_model, peft_helper = self._load_adapter(lora_request)
        self._register_runtime_adapter(lora_model, peft_helper)
        return True

    def _register_runtime_adapter(
        self,
        lora_model: LoRAModel,
        peft_helper: PEFTHelper,
        *,
        validate_snapshot_targets: bool = False,
    ) -> None:
        adapter_id = lora_model.id
        if validate_snapshot_targets:
            self._replace_layers_with_lora(peft_helper, snapshot=lora_model)
        else:
            self._validate_adapter_targets(peft_helper)

        # Evict only after validation so a rejected adapter cannot displace a
        # working cached adapter.
        self._evict_for_new_adapter()
        self._touch_adapter_info(adapter_id)

        self._registered_adapters[adapter_id] = lora_model

        try:
            if not validate_snapshot_targets:
                self._replace_layers_with_lora(peft_helper)
        except Exception:
            # An adapter the buffers cannot hold must not stay cached: a retry
            # would skip loading and fail while binding instead.
            self._registered_adapters.pop(adapter_id, None)
            self._adapter_access_order.pop(adapter_id, None)
            raise

        logger.debug(
            "Adapter %d added, cache size: %d/%d",
            adapter_id,
            len(self._registered_adapters),
            self.max_cached_adapters,
        )

    def _validate_snapshot_targets(
        self,
        lora_model: LoRAModel,
        pending: list[tuple[nn.Module, str, str, nn.Module, list[str]]],
    ) -> None:
        from vllm.model_executor.layers.fused_moe import MoERunner

        config = self._buffer_lora_config(max(self._max_lora_rank, self._get_smallest_valid_max_rank(lora_model.rank)))
        layers = {name: (layer.base_layer, getattr(layer, "n_slices", 1)) for name, layer in self._lora_modules.items()}
        for _, _, name, module, packed in pending:
            if not isinstance(module, MoERunner) and not callable(getattr(module, "_create_omni_lora_layer", None)):
                if select_linear_lora_wrapper(module, config, packed) is None:
                    raise ValueError(f"Unsupported runtime LoRA target {name}")
            layers[name] = (module, len(module.output_sizes) if len(packed) > 1 else 1)

        unbound = set(lora_model.loras)
        for name, (base, slices) in layers.items():
            if isinstance(base, MoERunner):
                for target in _moe_lora_target_names(name, base):
                    weights = self._get_lora_weights(lora_model, target)
                    if weights is None:
                        continue
                    if weights.scaling != 1:
                        raise ValueError(f"MoE LoRA projection {target} requires scaling folded into B")
                    cfg = base.moe_config
                    hidden = getattr(cfg, "hidden_dim_unpadded", None) or cfg.hidden_dim
                    intermediate = getattr(cfg, "intermediate_size_per_partition_unpadded", None)
                    width = intermediate * cfg.moe_parallel_config.tp_size if intermediate else cfg.intermediate_size
                    inputs, outputs = (width, hidden) if target.endswith("down_proj") else (hidden, width)
                    if weights.lora_a.shape[1] != inputs or weights.lora_b.shape[0] != outputs:
                        raise ValueError(f"Invalid runtime LoRA factor shapes for {target}")
                    unbound.discard(weights.module_name)
                continue

            weights = self._get_lora_weights(lora_model, name)
            if weights is not None:
                if self._scale_in_epilogue and slices != 1:
                    raise ValueError("Epilogue-scaled LoRA requires one fused A/B pair per layer")
                self._validate_factor_shapes(base, weights)
                unbound.discard(weights.module_name)
            elif slices > 1:
                for index, sub in enumerate(self._packed_lora_weights(lora_model, name, slices)):
                    if sub is None:
                        continue
                    if sub.scaling != 1:
                        raise ValueError(f"Packed LoRA sublayer {sub.module_name} requires scaling folded into B")
                    self._validate_factor_shapes(base, sub, index)
                    unbound.discard(sub.module_name)

        if not lora_model.loras or unbound:
            raise ValueError(f"Runtime adapter snapshot has unbound modules: {sorted(unbound)}")
        binding_validator = getattr(self.pipeline, "_validate_diffusion_lora_binding", None)
        if callable(binding_validator):
            binding_validator(lora_model=lora_model, bound_lora_names=frozenset(lora_model.loras))

    def remove_adapter(self, adapter_id: int) -> bool:
        """
        Remove an adapter from the cache.
        """
        if adapter_id not in self._registered_adapters:
            logger.debug("Adapter %d not found, cannot remove", adapter_id)
            return False
        if self.lora_application == "merged":
            self.reset_merged_adapter()
            return True
        if self._fixed_adapter_request is not None and adapter_id == self._fixed_adapter_request.lora_int_id:
            return False
        if any(adapter_id == request.lora_int_id for request in self._fixed_bank_requests.values()):
            return False

        logger.info("Removing adapter: id=%d", adapter_id)
        if self._active_adapter_id == adapter_id:
            self._deactivate_all_adapters()

        if self._suspended_adapter_id == adapter_id:
            # The adapter is going away, so the upload can never be resumed.
            # Tear it down instead of leaving it in the stacked buffers.
            self._reset_lora_layers()
        bank = self._merged_adapters.pop(adapter_id, None)
        if bank is not None:
            bank.close()

        del self._registered_adapters[adapter_id]
        self._adapter_scales.pop(adapter_id, None)
        self._adapter_access_order.pop(adapter_id, None)
        self._pinned_adapters.discard(adapter_id)
        stale_composed_keys = [
            key
            for key, cid in self._composed_adapters.items()
            if cid == adapter_id or any(src_id == adapter_id for src_id, _ in key)
        ]
        for key in stale_composed_keys:
            # A recursive remove_adapter() below may have dropped this key
            # already when two stack keys resolve to the same composed id.
            composed_id = self._composed_adapters.pop(key, None)
            if composed_id is None:
                continue
            if composed_id != adapter_id and composed_id in self._registered_adapters:
                self.remove_adapter(composed_id)
        logger.debug(
            "Adapter %d removed, cache size: %d/%d",
            adapter_id,
            len(self._registered_adapters),
            self.max_cached_adapters,
        )
        return True

    def list_adapters(self) -> list[int]:
        """Return list of registered adapter ids."""
        return list(self._registered_adapters.keys())

    def pin_adapter(self, adapter_id: int) -> bool:
        """Mark an adapter as pinned so it will not be evicted."""
        if adapter_id not in self._registered_adapters:
            logger.debug("Adapter %d not found, cannot pin", adapter_id)
            return False
        self._pinned_adapters.add(adapter_id)
        # Touch access order so it is most recently used
        self._adapter_access_order[adapter_id] = time.time()
        self._adapter_access_order.move_to_end(adapter_id)
        logger.info("Pinned adapter id=%d (won't be evicted)", adapter_id)
        return True

    def installed_runtime_adapter(self, adapter_id: int | None) -> LoRAModel | None:
        """Resolve the current adapter without loading or activating one."""
        if self.lora_application != "runtime" or self._fixed_adapter or adapter_id in self._merged_adapters:
            raise ValueError("Only ordinary runtime LoRA adapters support snapshots")
        if adapter_id is None:
            return None
        model = self._registered_adapters.get(adapter_id)
        if model is None:
            raise ValueError(f"Runtime LoRA snapshot requires installed adapter {adapter_id}")
        return model

    def runtime_adapter_fingerprint(self, adapter_id: int | None) -> bytes:
        """Fingerprint the installed runtime factors, independently of their reusable adapter ID."""
        model = self.installed_runtime_adapter(adapter_id)
        if model is None:
            return bytes(RUNTIME_LORA_FINGERPRINT_SIZE)
        return self._fingerprint_runtime_adapter(model)

    @staticmethod
    def _fingerprint_runtime_adapter(model: LoRAModel) -> bytes:
        if not model.loras or model.modules_to_save:
            raise ValueError("Runtime LoRA snapshots require A/B factors only")

        digest = hashlib.sha256(b"vllm-omni-runtime-lora-v1")
        for name, weights in sorted(model.loras.items()):
            digest.update(msgspec.msgpack.encode((name, weights.rank, weights.scaling, weights.is_packed)))
            for factors in (weights.lora_a, weights.lora_b):
                tensors = factors if weights.is_packed else (factors,)
                digest.update(msgspec.msgpack.encode(len(tensors)))
                for tensor in tensors:
                    if tensor is None:
                        digest.update(msgspec.msgpack.encode(None))
                        continue
                    digest.update(msgspec.msgpack.encode((str(tensor.dtype), tuple(tensor.shape))))
                    digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        return digest.digest()

    def export_runtime_adapter(self, adapter_id: int, *, max_bytes: int) -> bytes:
        """Serialize the installed A/B factors with their existing dtype and scaling."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackEncoder

        model = self.installed_runtime_adapter(adapter_id)
        if model is None or not model.loras or model.modules_to_save:
            raise ValueError("Adapter persistence requires an installed A/B-only runtime LoRA")
        factors = {}
        max_rank = model.rank
        remaining = max_bytes
        for name, weights in model.loras.items():
            a, b = weights.lora_a, weights.lora_b
            if weights.is_packed or a is None or b is None:
                raise ValueError("Adapter persistence requires unpacked A/B factors")
            remaining -= a.nbytes + b.nbytes
            if remaining < 0:
                raise ValueError("Runtime adapter snapshot exceeds its byte budget")
            max_rank = max(max_rank, weights.rank)
            factors[name] = (weights.rank, weights.lora_alpha, weights.scaling, a, b)
        envelope = _RuntimeAdapterSnapshot(
            adapter_id,
            max_rank,
            self._fingerprint_runtime_adapter(model),
            OmniMsgpackEncoder().encode(factors),
            "runtime-lora-v1",
        )
        payload = msgspec.msgpack.encode(envelope)
        if len(payload) > max_bytes:
            raise ValueError("Runtime adapter snapshot exceeds its byte budget")
        return payload

    def restore_runtime_adapter(self, payload: bytes, *, max_bytes: int) -> bool:
        """Register previously served factors without applying PEFT scaling again."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder

        self.installed_runtime_adapter(None)
        self._validate_pipeline_lora_load()
        if not 0 < len(payload) <= max_bytes:
            raise ValueError("Runtime adapter snapshot exceeds its byte budget")
        snapshot: _RuntimeAdapterSnapshot = msgspec.msgpack.decode(payload, type=_RuntimeAdapterSnapshot)
        if snapshot.format != "runtime-lora-v1" or snapshot.adapter_id <= 0 or snapshot.rank <= 0:
            raise ValueError("Invalid runtime adapter snapshot metadata")
        self._get_smallest_valid_max_rank(snapshot.rank)
        factors = OmniMsgpackDecoder().decode(snapshot.factors)
        if not isinstance(factors, dict):
            raise ValueError("Invalid runtime LoRA factor payload")
        loras = {}
        for name, entry in factors.items():
            if not isinstance(name, str) or not name or not isinstance(entry, (list, tuple)) or len(entry) != 5:
                raise ValueError("Invalid runtime LoRA factor entry")
            rank, alpha, scale, a, b = entry
            if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
                raise ValueError(f"Runtime LoRA factors for {name!r} must be tensors")
            if type(rank) is not int or type(alpha) not in (int, float) or type(scale) not in (int, float):
                raise ValueError(f"Invalid runtime LoRA factor metadata for {name!r}")
            if a.dtype != self.dtype or b.dtype != self.dtype or a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Runtime adapter factors for {name!r} do not match the engine dtype or layout")
            if not 0 < rank <= snapshot.rank or a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError(f"Invalid runtime adapter rank for {name!r}")
            if not math.isfinite(scale) or (not self._scale_in_epilogue and scale != 1):
                raise ValueError(f"Invalid runtime adapter scaling for {name!r}")
            loras[name] = LoRALayerWeights(name, rank, alpha, a, b, scaling=scale)
        model = LoRAModel(snapshot.adapter_id, snapshot.rank, loras)
        if self._fingerprint_runtime_adapter(model) != snapshot.fingerprint:
            raise ValueError("Runtime adapter snapshot fingerprint does not match its factors")
        if snapshot.adapter_id in self._registered_adapters:
            if self.runtime_adapter_fingerprint(snapshot.adapter_id) == snapshot.fingerprint:
                self._touch_adapter_info(snapshot.adapter_id)
                return True
            raise ValueError(f"A different runtime adapter is already installed under ID {snapshot.adapter_id}")
        self._register_runtime_adapter(
            model,
            PEFTHelper.from_dict({"r": model.rank, "lora_alpha": model.rank, "target_modules": list(loras)}),
            validate_snapshot_targets=True,
        )
        return True


# Compatibility for existing diffusion call sites while the implementation
# and binding primitives live in the shared LoRA package.
DiffusionLoRAManager = LoRAManager
