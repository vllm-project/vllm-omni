# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Structure-time overlays and reversible native-writer layer exposure."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.utils import get_adapter_absolute_path, replace_submodule

from vllm_omni.lora.binding import from_layer_diffusion
from vllm_omni.lora.manager import LoRAManager

from ..components import (
    _DECLARATIONS,
    DynamicLoraSpec,
    OverlaySlotDecl,
)
from ..errors import ConstructionError
from .catalog import (
    _contains,
    _declarations,
    _join,
    _matches,
    _resolve,
    build_catalog,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from .adapters.types import AdapterEntry, AdapterManifest, LowRank
    from .reader import NativeReader


def canonical_name(path: str, wrapped_layers: tuple[str, ...], depths: Mapping[str, int] | None = None) -> str:
    """Remove base-layer segments only directly below recorded wrapper paths."""
    limits = dict.fromkeys(wrapped_layers, 1) if depths is None else depths
    result: list[str] = []
    removed: dict[str, int] = {}
    for segment in path.split("."):
        parent = ".".join(result)
        count = removed.get(parent, 0)
        if segment == "base_layer" and count < limits.get(parent, 0):
            removed[parent] = count + 1
        else:
            result.append(segment)
    return ".".join(result)


def dynamic_lora_spec(config: OmniDiffusionConfig, *, startup_fused: bool = False) -> DynamicLoraSpec | None:
    """Resolve the flag or PEFT startup rank without reading adapter payloads."""
    peft = getattr(config, "lora_backend", "peft") == "peft"
    path = getattr(config, "lora_path", None) if peft and not startup_fused else None
    if isinstance(path, list):
        if len(path) != 1:
            raise ConstructionError("Dynamic PEFT LoRA requires a single startup adapter")
        path = path[0]
    rank = getattr(config, "max_lora_rank", None)
    if rank is not None:
        return DynamicLoraSpec(LoRAManager._get_smallest_valid_max_rank(rank), True, path)
    if path:
        absolute = Path(get_adapter_absolute_path(path))
        if absolute.is_file():
            from .checkpoint import read_safetensors

            headers, _, _, _ = read_safetensors(absolute)
            suffixes = tuple(
                prefix + suffix
                for prefix in (".lora_A", ".lora_down")
                for suffix in (".weight", ".default.weight", "", ".default")
            )
            ranks = [h.shape[0] for key, h in headers.items() if len(h.shape) == 2 and key.endswith(suffixes)]
            if not ranks:
                raise ConstructionError("startup PEFT adapter has no rank-bearing A headers", where=path)
            rank = max(ranks)
        else:
            helper = PEFTHelper.from_local_dir(str(absolute), max_position_embeddings=None)
            rank = helper.r
        return DynamicLoraSpec(LoRAManager._get_smallest_valid_max_rank(rank), False, path)
    return None


class OverlayPlan:
    """Own wrapper objects until Loader finishes writing; catalog retains metadata only."""

    def __init__(self, pipeline: nn.Module, config: OmniDiffusionConfig) -> None:
        """Wrap all discovered replaceable linears using meta A/B tensors."""
        self.pipeline = pipeline
        self.dynamic_lora = dynamic_lora_spec(config, startup_fused=bool(getattr(pipeline, "lora_is_fused", False)))
        self.wrappers: dict[str, nn.Module] = {}
        self._all_wrappers: dict[str, nn.Module] = {}
        self.fixed_tensors: set[int] = set()
        self.fixed_manifests: list[tuple[str, str, AdapterManifest]] = []
        self.fixed_writes: list[tuple[FixedOverlayLinear, _FixedPiece, tuple[LowRank, AdapterEntry], int]] = []
        self._exposed = False
        self.overlay_slots: tuple[OverlaySlotDecl, ...] = ()
        self.overlay_tensors: tuple[torch.Tensor, ...] = ()
        declarations = _declarations(pipeline)
        extra = getattr(pipeline, "_lora_components", ()) or ()
        declared_roots = {}
        roots = []
        for declaration in declarations:
            paths = (declaration.path,) if isinstance(declaration.path, str) else declaration.path
            for path in paths:
                declared_roots[path] = _resolve(pipeline, path)
                if declaration.role == "dit":
                    roots.append(path)
        for path in extra:
            declared_roots[path] = _resolve(pipeline, path)
        roots.extend(extra)
        self._layers: dict[str, nn.Module] = {}
        self._locations: dict[str, tuple[object, str]] = {}
        for root_path, root in (*declared_roots.items(), ("", pipeline)):
            if not isinstance(root, nn.Module):
                continue
            for name, layer in root.named_modules(remove_duplicate=False):
                path = f"{root_path}.{name}" if root_path and name else root_path or name
                self._layers.setdefault(path, layer)
                if name:
                    parent, _, child = name.rpartition(".")
                    self._locations.setdefault(path, (root.get_submodule(parent), child))
                elif root_path:
                    parent, _, child = root_path.rpartition(".")
                    self._locations.setdefault(path, (_resolve(pipeline, parent), child))
        if self.dynamic_lora is not None:
            self._dynamic(config, roots, declared_roots)
        self._fixed(config)
        self._locations = {path: self._locations[path] for path in self._all_wrappers}
        del self._layers

    def _dynamic(self, config: OmniDiffusionConfig, roots: list[str], declared_roots: Mapping[str, object]) -> None:
        assert self.dynamic_lora is not None
        config_lora = LoRAManager._lora_config(
            self.dynamic_lora.slot_rank, max_loras=1, lora_dtype=config.dtype, fully_sharded_loras=False
        )
        seen: set[int] = set()
        aliases: dict[int, list[str]] = {}
        for path, layer in self._layers.items():
            aliases.setdefault(id(layer), []).append(path)
        slots = []
        tensors = []
        for root_path in dict.fromkeys(roots):
            root = declared_roots[root_path]
            if not isinstance(root, nn.Module):
                continue
            supported = LoRAManager._compute_supported_lora_modules(root)
            for path, layer in tuple(self._layers.items()):
                if not _contains(root_path, path):
                    continue
                if id(layer) in seen:
                    continue
                seen.add(id(layer))
                name = path[len(root_path) :].removeprefix(".")
                if name.rsplit(".", 1)[-1] not in supported:
                    continue
                packed = LoRAManager._get_packed_modules_list(layer)
                select = getattr(self.pipeline, "_get_diffusion_lora_packed_modules", None)
                if callable(select):
                    selected = select(path, layer)
                    if selected is not None:
                        packed = selected
                wrapper = from_layer_diffusion(layer, 1, config_lora, packed, model_config=None)
                if wrapper is layer or not isinstance(wrapper, BaseLayerWithLoRA):
                    continue
                self.wrappers[path] = wrapper
                for alias in aliases[id(layer)]:
                    self._install(alias, wrapper)
                for kind in ("lora_a", "lora_b"):
                    for index, tensor in enumerate(getattr(wrapper, kind + "_stacked")):
                        if not tensor.is_meta:
                            raise ConstructionError("dynamic LoRA construction allocated real slot data", where=path)
                        tensors.append(tensor)
                        slots.append(OverlaySlotDecl(f"{path}.{kind}.{index}", path, tuple(tensor.shape), tensor.dtype))
        self.overlay_slots = tuple(slots)
        self.overlay_tensors = tuple(tensors)

    def _install(self, path: str, wrapper: nn.Module) -> None:
        self._layers[path] = self._all_wrappers[path] = wrapper
        self._replace(path, wrapper)

    def _replace(self, path: str, layer: nn.Module) -> None:
        """Mutate a captured parent, including declared roots behind ordinary objects."""
        parent, name = self._locations[path]
        if isinstance(parent, nn.Module):
            replace_submodule(parent, name, layer)
        else:
            setattr(parent, name, layer)

    def _fixed(self, config: OmniDiffusionConfig) -> None:
        """Resolve registry manifests and install fixed factors as base content."""
        declarations = _DECLARATIONS.get(self.pipeline, ())
        if not any(adapter.apply == "overlay" for decl in declarations for adapter in decl.fixed_adapters):
            return
        from .adapters import formats
        from .adapters.types import LowRank

        temporary = build_catalog(self.pipeline, overlay=self)
        for component in temporary.entries.values():
            for adapter in component.decl.fixed_adapters:
                if adapter.apply != "overlay":
                    continue
                converter = next((value for value in formats() if value.name == adapter.source.format), None)
                if converter is None or not converter.overlayable:
                    raise ConstructionError("adapter format does not support fixed overlays", where=adapter.name)
                manifest = converter.manifest(adapter.source, temporary)
                qualified = []
                for entry in manifest.entries:
                    path = entry.checkpoint_name.removesuffix(".weight")
                    matches = [
                        (root, path[len(root) + 1 :] if root and path.startswith(root + ".") else path)
                        for root in component.roots
                        if not root or path.startswith(root + ".") or len(component.roots) == 1
                    ]
                    if len(matches) != 1:
                        raise ConstructionError("fixed overlay key needs an unambiguous component", where=path)
                    root, relative = matches[0]
                    layer_path = _join(root, relative)
                    index = 0
                    if _resolve(self.pipeline, layer_path) is None:
                        for packed, suffix, shard in getattr(
                            _resolve(self.pipeline, root), "stacked_params_mapping", ()
                        ):
                            if suffix in relative:
                                candidate = relative.replace(suffix, packed)
                                full = _join(root, candidate)
                                if _resolve(self.pipeline, full) is not None:
                                    layer_path = full
                                    index = {"q": 0, "k": 1, "v": 2}.get(shard, shard)
                                    break
                    if not isinstance(index, int) or index < 0:
                        raise ConstructionError("fixed overlay has an invalid packed slice", where=layer_path)
                    layer = _resolve(self.pipeline, layer_path)
                    if not isinstance(layer, nn.Module) or not entry.checkpoint_name.endswith(".weight"):
                        raise ConstructionError("fixed overlay target is not a supported linear", where=layer_path)
                    aliases = []
                    selected = False
                    declared_roots = component.decl.path
                    for declared_root in (declared_roots,) if isinstance(declared_roots, str) else declared_roots:
                        root_module = _resolve(self.pipeline, declared_root)
                        if not isinstance(root_module, nn.Module):
                            continue
                        for relative_path, module in root_module.named_modules(remove_duplicate=False):
                            if module is layer:
                                aliases.append(
                                    f"{declared_root}.{relative_path}"
                                    if declared_root and relative_path
                                    else declared_root or relative_path
                                )
                                selected |= any(_matches(pattern, relative_path) for pattern in adapter.targets)
                    if not selected:
                        raise ConstructionError("fixed overlay key is outside declared targets", where=path)
                    canonical = next((name for name, value in self.wrappers.items() if value is layer), aliases[0])
                    for term in entry.terms:
                        if (
                            not isinstance(term, LowRank)
                            or term.layout != "plain"
                            and not term.layout.startswith("longcat:")
                        ):
                            raise ConstructionError(
                                "fixed overlays require supported low-rank factor pairs", where=layer_path
                            )
                        if not isinstance(layer, FixedOverlayLinear):
                            original = layer.base_layer if isinstance(layer, BaseLayerWithLoRA) else layer
                            packed = LoRAManager._get_packed_modules_list(original)
                            wrapper = FixedOverlayLinear(layer, term.a.header.shape[0], config.dtype, packed)
                            self.wrappers[canonical] = wrapper
                            aliases.extend(path for path, module in self._layers.items() if module is layer)
                            for alias in dict.fromkeys(aliases):
                                self._install(alias, wrapper)
                            layer = wrapper
                        a = torch.empty(term.a.header.shape, device="meta", dtype=config.dtype)
                        b = torch.empty(term.b.header.shape, device="meta", dtype=config.dtype)
                        a, b = self._factor_layout(term, entry, a, b)
                        piece = layer.add_piece(adapter.name, a, b, index)
                        self.fixed_tensors.update((id(piece.a), id(piece.b), id(piece.scale)))
                        self.fixed_writes.append((layer, piece, (term, entry), index))
                    qualified.append(replace(entry, checkpoint_name=canonical + ".weight"))
                self.fixed_manifests.append(
                    (component.decl.name, adapter.name, replace(manifest, entries=tuple(qualified)))
                )

    def content_metadata(self, component: str) -> list[dict[str, object]]:
        """Include fixed source headers, names and overlay application in base identity."""
        if not self.fixed_manifests:
            return []
        from .adapters.types import manifest_identity

        return [
            dict(manifest_identity(manifest), mode="overlay", name=name)
            for owner, name, manifest in self.fixed_manifests
            if owner == component
        ]

    @staticmethod
    def _factor_layout(
        term: LowRank, entry: AdapterEntry, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Express split DMD projections as ordinary full-output low-rank pairs."""
        from .adapters.types import LowRank

        if term.layout.startswith("longcat:"):
            _, index, count = term.layout.split(":")
            if int(count) > 1:
                a = a.chunk(int(count), dim=0)[int(index)]
                start = sum(
                    value.b.header.shape[0] for value in entry.terms[: int(index)] if isinstance(value, LowRank)
                )
                b = torch.nn.functional.pad(b, (0, 0, start, entry.shape[0] - start - b.shape[0]))
        return a, b

    def write_fixed(self, reader: NativeReader) -> None:
        """Stream each persistent A/B pair into its already bound final destination."""
        if not self.fixed_writes:
            return
        from .adapters.types import TensorRef

        def factor(ref: TensorRef, target: torch.Tensor) -> torch.Tensor:
            if target.is_meta:
                return torch.empty(ref.header.shape, dtype=ref.header.dtype, device="meta")
            return reader.read_adapter(ref, target.device)

        for layer, piece, (term, entry), index in self.fixed_writes:
            a = factor(term.a, piece.a)
            b = factor(term.b, piece.b)
            if isinstance(term.scale, TensorRef):
                scale = factor(term.scale, piece.scale).reshape(())
                if term.layout == "plain":
                    scale = scale / a.shape[0]
            else:
                scale = torch.tensor(term.scale, dtype=piece.scale.dtype, device=piece.scale.device)
            a, b = self._factor_layout(term, entry, a, b)
            a, b, _ = layer.slice_factors(a, b, index)
            piece.a.copy_(a)
            piece.b.copy_(b)
            piece.scale.copy_(scale)

    @property
    def wrapper_depths(self) -> Mapping[str, int]:
        """Count only Loader-created wrappers, preserving genuine base_layer children."""
        return {
            path: 2 if isinstance(wrapper, FixedOverlayLinear) and wrapper.dynamic_lora_layer is not None else 1
            for path, wrapper in self._all_wrappers.items()
        }

    @property
    def wrapper_paths(self) -> tuple[str, ...]:
        """Return all recorded wrapper aliases for exact name normalization."""
        return tuple(self._all_wrappers)

    @property
    def wrapped_layers(self) -> tuple[str, ...]:
        """Return pre-wrapping canonical paths in structure discovery order."""
        return tuple(self.wrappers)

    def expose_bases(self) -> None:
        """Temporarily expose the same original layers to native model writers."""
        self._set_exposed(True)

    def restore_wrappers(self) -> None:
        """Restore final structure before eval and runtime hooks observe the model."""
        self._set_exposed(False)

    def _set_exposed(self, exposed: bool) -> None:
        if self._exposed == exposed:
            return
        for path, wrapper in self._all_wrappers.items():
            base = wrapper.base_layer
            if isinstance(wrapper, FixedOverlayLinear):
                if isinstance(base, BaseLayerWithLoRA):
                    base = base.base_layer
                if exposed:
                    base.add_module("fixed_overlays", wrapper.fixed_overlays)
                else:
                    base._modules.pop("fixed_overlays", None)
            self._replace(path, base if exposed else wrapper)
        self._exposed = exposed


class _FixedPiece(nn.Module):
    """One persistent pair and its local output slice, owned by base content."""

    def __init__(self, name: str, a: torch.Tensor, b: torch.Tensor, offset: int) -> None:
        """Declare only final meta factor layouts; Loader later writes their bytes."""
        super().__init__()
        self.name = name
        self.enabled = False
        self.offset = offset
        self.a = nn.Parameter(torch.empty_like(a, device="meta"), requires_grad=False)
        self.b = nn.Parameter(torch.empty_like(b, device="meta"), requires_grad=False)
        self.scale = nn.Parameter(torch.empty((), dtype=a.dtype, device="meta"), requires_grad=False)

    def add_delta(self, x: torch.Tensor, output: torch.Tensor) -> None:
        """Accumulate this enabled adapter into its rank-local output segment."""
        if self.enabled:
            end = self.offset + self.b.shape[0]
            delta = ((x.to(self.a.dtype) @ self.a.T) @ self.b.T).to(output.dtype)
            output[..., self.offset : end] += delta * self.scale


class FixedOverlayLinear(nn.Module):
    """Fixed A/B content on nn.Linear or the existing vLLM TP forward path."""

    def __init__(self, base_layer: nn.Module, rank: int, dtype: torch.dtype, packed: list[str]) -> None:
        """Retain the original base object and reuse its supported TP wrapper."""
        super().__init__()
        self.base_layer = base_layer
        self.fixed_overlays = nn.ModuleList()
        original = base_layer.base_layer if isinstance(base_layer, BaseLayerWithLoRA) else base_layer
        if isinstance(original, nn.Linear):
            kernel = None
        else:
            config = LoRAManager._lora_config(
                LoRAManager._get_smallest_valid_max_rank(rank), max_loras=1, lora_dtype=dtype
            )
            kernel = from_layer_diffusion(original, 1, config, packed, model_config=None)
            if kernel is original or not isinstance(kernel, BaseLayerWithLoRA):
                raise ConstructionError("fixed overlay requires a supported LinearBase or nn.Linear target")
            kernel.apply = self._apply_with_overlays
        object.__setattr__(self, "_kernel", kernel)

    @property
    def dynamic_lora_layer(self) -> nn.Module | None:
        """Return the prewrapped dynamic producer, when the target has both kinds."""
        return self.base_layer if isinstance(self.base_layer, BaseLayerWithLoRA) else None

    def add_piece(self, name: str, a: torch.Tensor, b: torch.Tensor, index: int) -> _FixedPiece:
        """Use existing TP factor slicing and register persistent final meta factors."""
        local_a, local_b, offset = self.slice_factors(a, b, index)
        piece = _FixedPiece(name, local_a, local_b, offset)
        self.fixed_overlays.append(piece)
        return piece

    def slice_factors(self, a: torch.Tensor, b: torch.Tensor, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Apply exactly the TP slices used by the existing dynamic linear wrapper."""
        kernel = self._kernel
        base = self.base_layer.base_layer if isinstance(self.base_layer, BaseLayerWithLoRA) else self.base_layer
        input_size = base.in_features if isinstance(base, nn.Linear) else base.input_size
        if isinstance(base, nn.Linear):
            output_size = base.out_features
        elif hasattr(base, "total_num_heads"):
            output_size = (
                base.total_num_heads * base.head_size,
                base.total_num_kv_heads * base.head_size,
                base.total_num_kv_heads * base.v_head_size,
            )[index]
        else:
            output_size = base.output_sizes[index] if hasattr(base, "output_sizes") else base.output_size
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != input_size or b.shape != (output_size, a.shape[0]):
            raise ConstructionError(f"fixed overlay requires A[rank, {input_size}] and B[{output_size}, rank]")
        if kernel is None:
            local_a, local_b, offset = a, b, 0
        elif kernel.n_slices == 1:
            local_a = kernel.slice_lora_a(a) if kernel.tp_size > 1 else a
            local_b = kernel.slice_lora_b(b) if kernel.tp_size > 1 else b
            offset = 0
        else:
            factors_a = [None] * kernel.n_slices
            factors_b = [None] * kernel.n_slices
            factors_a[index], factors_b[index] = a, b
            local_a = kernel.slice_lora_a(factors_a)[index]
            local_b = kernel.slice_lora_b(factors_b)[index]
            offset = sum(kernel.output_slices[:index])
        assert local_a is not None and local_b is not None
        return local_a, local_b, offset

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable every piece of a named fixed adapter without writes."""
        pieces = [piece for piece in self.fixed_overlays if piece.name == name]
        if not pieces:
            raise KeyError(name)
        if type(enabled) is not bool:
            raise TypeError("fixed overlay enablement must be bool")
        for piece in pieces:
            piece.enabled = enabled

    def _apply_with_overlays(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Add fixed deltas before the base wrapper's TP gather or reduction."""
        if isinstance(self.base_layer, BaseLayerWithLoRA):
            output = self.base_layer.apply(x, bias)
        else:
            output = self.base_layer.quant_method.apply(self.base_layer, x, bias)
        for piece in self.fixed_overlays:
            piece.add_delta(x, output)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Preserve the target's forward result and TP communication semantics."""
        if self._kernel is not None:
            return self._kernel(x)
        output = self.base_layer(x)
        for piece in self.fixed_overlays:
            piece.add_delta(x, output)
        return output

    def __getattr__(self, name: str) -> Any:
        """Forward base attributes, including dynamic slot binding, through this wrapper."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base_layer"), name)
