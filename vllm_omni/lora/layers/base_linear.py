# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from functools import lru_cache

import torch
import vllm.envs as envs
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.model_executor.determinism.batch_invariant import addmm_out_batch_invariant, mm_batch_invariant

# JSON object mapping a base-layer class name (or "default") to the largest LoRA
# rank that class' stacked A/B buffers must hold. Adapters whose rank differs
# per projection (for example a fused QKV at rank 384 next to rank-128
# projections) otherwise allocate every layer at the global max_lora_rank.
PER_LAYER_MAX_RANK_ENV = "VLLM_OMNI_LORA_PER_LAYER_MAX_RANK"


@lru_cache(maxsize=1)
def _per_layer_max_rank() -> dict[str, int]:
    """Parse the per-layer rank caps from the environment."""
    spec = os.environ.get(PER_LAYER_MAX_RANK_ENV, "").strip()
    if not spec:
        return {}
    try:
        parsed = json.loads(spec)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{PER_LAYER_MAX_RANK_ENV} must be a JSON object, got {spec!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{PER_LAYER_MAX_RANK_ENV} must be a JSON object, got {spec!r}")
    caps: dict[str, int] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"{PER_LAYER_MAX_RANK_ENV} entries must map a layer class name to a positive integer, "
                f"got {key!r}: {value!r}"
            )
        caps[key] = value
    return caps


class OmniBaseLinearLayerWithLoRA(BaseLinearLayerWithLoRA):
    """
    Diffusion-specific base that overrides apply() to use direct torch matmul
    instead of punica_wrapper.

    punica_wrapper is used to hold multiple LoRA slots and slices efficiently.

    This matches the semantics of PunicaWrapperGPU.add_lora_linear():
    - Shrink: buffer = (x @ lora_a.T)
    - Expand: y += buffer @ lora_b.T

    All other functionality (weight management, TP slicing, forward logic)
    is inherited from vLLM's BaseLinearLayerWithLoRA.
    """

    lora_a_stacked: tuple[torch.Tensor, ...]
    lora_b_stacked: tuple[torch.Tensor, ...]

    _omni_lora_expand: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None

    # Mask saved while the adapter is suspended; None means "not suspended".
    _diffusion_lora_suspended_slices: tuple[bool, ...] | None = None

    def _move_lora_buffers(self, device: torch.device) -> None:
        self.lora_a_stacked = tuple(tensor.to(device=device) for tensor in self.lora_a_stacked)
        self.lora_b_stacked = tuple(tensor.to(device=device) for tensor in self.lora_b_stacked)

    def _set_diffusion_lora_buffer_device(self, device: torch.device) -> None:
        """Keep dynamic LoRA sidecars resident on the compute device."""

        self._diffusion_lora_buffer_device = device
        self._move_lora_buffers(device)

    def _capped_lora_config(self, lora_config):
        """Return a config whose rank is capped to what this layer class needs.

        The original config is returned when no cap applies, when the cap is at
        or above the global rank, or when the environment does not configure one.
        """
        caps = _per_layer_max_rank()
        if not caps:
            return lora_config
        cap = caps.get(type(self.base_layer).__name__, caps.get("default"))
        if cap is None or cap >= lora_config.max_lora_rank:
            return lora_config
        capped = copy.copy(lora_config)
        capped.max_lora_rank = cap
        return capped

    def _check_adapter_rank(self, lora_a) -> None:
        """Fail before upload when a factor does not fit its capped buffer."""
        buffers = getattr(self, "lora_a_stacked", ())
        factors = lora_a if isinstance(lora_a, (list, tuple)) else [lora_a]
        for slice_idx, factor in enumerate(factors):
            if factor is None or slice_idx >= len(buffers):
                continue
            capacity = buffers[slice_idx].shape[2]
            if factor.shape[0] > capacity:
                raise ValueError(
                    f"LoRA rank {factor.shape[0]} exceeds the {capacity}-row buffer of "
                    f"{type(self.base_layer).__name__} slice {slice_idx}; raise or remove the "
                    f"{PER_LAYER_MAX_RANK_ENV} cap for this layer class."
                )

    def _allocate_lora_buffers(self, max_loras: int, lora_config, model_config=None) -> None:
        super().create_lora_weights(max_loras, self._capped_lora_config(lora_config), model_config)

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config,
        model_config=None,
    ) -> None:
        self._allocate_lora_buffers(max_loras, lora_config, model_config)
        buffer_device = getattr(self, "_diffusion_lora_buffer_device", None)
        if buffer_device is not None:
            self._move_lora_buffers(buffer_device)
        # Keep a direct reference for attribute forwarding: `base_layer` is a
        # registered submodule (stored under `_modules`), so direct access via
        # `object.__getattribute__` will not find it. We stash a ref in
        # `__dict__` for robust lookups in `__getattr__`.
        modules = object.__getattribute__(self, "_modules")
        base_layer = modules.get("base_layer") or object.__getattribute__(self, "__dict__").get("base_layer")
        object.__setattr__(self, "_diffusion_base_layer_ref", base_layer)
        self._omni_lora_expand = vars(base_layer).get("_omni_lora_expand") if base_layer is not None else None
        n_slices = getattr(self, "n_slices", 1)
        self._diffusion_lora_active_slices = (False,) * int(n_slices)
        self._diffusion_lora_suspended_slices = None
        self._diffusion_lora_epilogue_scale: float | None = None

    def reset_lora(self, index: int):
        super().reset_lora(index)
        n_slices = getattr(self, "n_slices", 1)
        self._diffusion_lora_active_slices = (False,) * int(n_slices)
        # The upload is gone, so a saved mask no longer describes the buffers.
        self._diffusion_lora_suspended_slices = None
        self._diffusion_lora_epilogue_scale = None

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor | None],
        lora_b: torch.Tensor | list[torch.Tensor | None],
    ):
        self._check_adapter_rank(lora_a)
        super().set_lora(index, lora_a, lora_b)  # type: ignore[arg-type]

        n_slices = getattr(self, "n_slices", 1)
        if isinstance(lora_a, list) or isinstance(lora_b, list):
            assert isinstance(lora_a, list)
            assert isinstance(lora_b, list)
            active_slices = []
            for a_i, b_i in zip(lora_a[:n_slices], lora_b[:n_slices]):
                active_slices.append(a_i is not None and b_i is not None)
            if len(active_slices) < n_slices:
                active_slices.extend([False] * (n_slices - len(active_slices)))
            self._diffusion_lora_active_slices = tuple(active_slices)
        else:
            # Single-slice layer.
            self._diffusion_lora_active_slices = (True,)

    def suspend_lora(self) -> None:
        """Gate every slice off without dropping the uploaded weights.

        `apply()` reads the stacked buffers only for slices this mask marks
        active, so a suspended adapter costs nothing while staying resident.
        A saved mask means the layer is already suspended; keep the original
        rather than overwriting it with the all-False mask now in place.
        """
        if self._diffusion_lora_suspended_slices is not None:
            return
        self._diffusion_lora_suspended_slices = self._diffusion_lora_active_slices
        self._diffusion_lora_active_slices = (False,) * len(self._diffusion_lora_active_slices)

    def resume_lora(self) -> None:
        """Restore the mask captured by `suspend_lora()`.

        A layer registered after the suspend, or one whose buffers were torn
        down meanwhile, has no mask to restore and keeps its own inactive one.
        """
        saved = self._diffusion_lora_suspended_slices
        if saved is not None:
            self._diffusion_lora_active_slices = saved
            self._diffusion_lora_suspended_slices = None

    def _base_output(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.base_layer.quant_method.apply(self.base_layer, x, bias)

    def _add_lora_delta(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        override: Use simple matmul instead of punica_wrapper.add_lora_linear().

        This matches the exact computation in PunicaWrapperGPU.add_lora_linear()
        for the single-LoRA case. For packed projections (e.g. fused QKV), we
        apply LoRA per-slice using `output_slices`.
        """
        if not hasattr(self, "lora_a_stacked") or not hasattr(self, "lora_b_stacked"):
            return output
        if not self.lora_a_stacked or not self.lora_b_stacked:
            return output
        # Fast path: if no LoRA is active for this layer, skip matmuls.
        active_slices = getattr(self, "_diffusion_lora_active_slices", None)
        if active_slices is not None and not any(active_slices):
            return output

        # In fully-sharded LoRA mode, vLLM uses an all-gather between shrink and
        # expand for ColumnParallelLinear variants. This diffusion path doesn't
        # implement that communication yet.
        if getattr(self, "lora_config", None) is not None:
            if self.lora_config.fully_sharded_loras and self.tp_size > 1:
                raise NotImplementedError(
                    "Omni LoRA apply() does not support fully_sharded_loras with tensor parallelism yet."
                )

        original_shape = output.shape
        x_flat = x.reshape(-1, x.shape[-1])
        y_flat = output.reshape(-1, output.shape[-1])

        output_slices = getattr(self, "output_slices", None)
        if output_slices is None:
            # Fallback: infer slice sizes from the allocated tensors.
            output_slices = tuple(lora_b.shape[2] for lora_b in self.lora_b_stacked)

        if len(output_slices) != len(self.lora_a_stacked) or len(output_slices) != len(self.lora_b_stacked):
            raise RuntimeError(
                "LoRA slice metadata mismatch: "
                f"output_slices={len(output_slices)}, "
                f"lora_a_stacked={len(self.lora_a_stacked)}, "
                f"lora_b_stacked={len(self.lora_b_stacked)}"
            )

        # cuBLAS picks its kernel from the row count, so the same row can round
        # differently when a call carries fewer rows, for example a forward
        # that reuses cached condition tokens. VLLM_BATCH_INVARIANT switches
        # both GEMMs to fixed-tile kernels whose result per row does not
        # depend on the row count.
        batch_invariant = envs.VLLM_BATCH_INVARIANT and x_flat.is_cuda

        offset = 0
        for slice_idx, slice_size in enumerate(output_slices):
            if active_slices is not None and slice_idx < len(active_slices) and not active_slices[slice_idx]:
                offset += slice_size
                continue

            A = self.lora_a_stacked[slice_idx][0, 0, :, :]  # (rank, in_dim)
            B = self.lora_b_stacked[slice_idx][0, 0, :, :]  # (out_dim, rank)

            if A.numel() == 0 or B.numel() == 0:
                offset += slice_size
                continue

            # LoRA shrink & expand as in add_lora_linear():
            #   buffer = (x @ A.T)
            #   y += buffer @ B.T
            epilogue_scale = getattr(self, "_diffusion_lora_epilogue_scale", None)
            if epilogue_scale is None:
                shrink_input = x_flat
            else:
                shrink_input = x_flat.to(A.dtype)
            if batch_invariant:
                buffer = mm_batch_invariant(shrink_input, A.t())
            else:
                buffer = shrink_input @ A.t()
            y_slice = y_flat[:, offset : offset + slice_size]

            # In inference, accumulate the expand GEMM directly into the base
            # output. This avoids materializing both a full-width delta and the
            # result of the following elementwise addition. ``out=`` does not
            # support autograd, so training keeps the functional fallback.
            if not torch.is_grad_enabled() and y_slice.dtype == buffer.dtype == B.dtype:
                if batch_invariant:
                    if epilogue_scale is None:
                        addmm_out_batch_invariant(y_slice, buffer, B.t(), out=y_slice)
                    else:
                        addmm_out_batch_invariant(y_slice, buffer, B.t(), alpha=epilogue_scale, out=y_slice)
                elif epilogue_scale is None and self._omni_lora_expand is not None:
                    self._omni_lora_expand(y_slice, buffer, B)
                elif epilogue_scale is None:
                    torch.addmm(y_slice, buffer, B.t(), out=y_slice)
                else:
                    torch.addmm(y_slice, buffer, B.t(), alpha=epilogue_scale, out=y_slice)
            else:
                if batch_invariant:
                    delta = mm_batch_invariant(buffer, B.t())
                else:
                    delta = buffer @ B.t()
                if epilogue_scale is not None:
                    if epilogue_scale != 1.0:
                        delta = delta * epilogue_scale
                    delta = delta.to(y_slice.dtype)
                y_slice[:] = y_slice + delta
            offset += slice_size

        return y_flat.view(original_shape)

    def apply(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        output = self._base_output(x, bias)
        return self._add_lora_delta(x, output)

    def __getattr__(self, name: str):
        # The diffusion model implementations may access attributes directly
        # from linear layers (e.g. QKVParallelLinear.num_heads). vLLM's LoRA
        # wrappers don't forward these attributes by default, so we delegate
        # missing attribute lookups to the underlying base_layer.
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            base_layer = object.__getattribute__(self, "__dict__").get("_diffusion_base_layer_ref")
            if base_layer is None:
                base_layer = object.__getattribute__(self, "_modules").get("base_layer")
            if base_layer is None:
                raise exc
            try:
                return getattr(base_layer, name)
            except AttributeError:
                raise exc


# Keep the prior diffusion-specific symbol available to existing integrations.
DiffusionBaseLinearLayerWithLoRA = OmniBaseLinearLayerWithLoRA
