# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Execute immutable rules through the existing construction/reader/writer seams."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Protocol

import regex
import torch
from torch import nn
from vllm.utils.import_utils import resolve_obj_by_qualname

from ...errors import ConstructionError, PreflightError
from ..catalog import ComponentFacts, _infer, _resolve
from .types import RuleTable, RuntimeDtype

if TYPE_CHECKING:
    from vllm_omni.diffusion.model_loader.construct import WeightDeclaration

    from ...interfaces import StartupContext
    from ..loader import StructureFacts


class DtypeConfig(Protocol):
    """Configuration dtype consumed by an explicit constructor dtype rule."""

    dtype: torch.dtype | str | None


def constructor_dtype(
    table: RuleTable, config: Mapping[str, object] | DtypeConfig, argument: torch.dtype | str | None
) -> torch.dtype:
    """Resolve the explicit constructor dtype rule without inspecting model metadata."""
    value = argument
    if table.dtype.source == "fixed":
        value = table.dtype.dtype
    elif table.dtype.source == "config" or argument == "auto":
        if isinstance(config, Mapping):
            value = config.get("dtype", config.get("torch_dtype"))
        else:
            value = config.dtype
    if isinstance(value, str):
        value = getattr(torch, value.removeprefix("torch."), None)
    elif value is None:
        value = torch.get_default_dtype()
    if not isinstance(value, torch.dtype) or not value.is_floating_point:
        raise ConstructionError("construction dtype must be a floating torch dtype", where=table.cls)
    return value


def _runtime_matches(rule: RuntimeDtype, name: str, platform: str) -> bool:
    """Match a parameter's module or any ancestor against a runtime dtype rule."""
    parts = name.split(".")[:-1]
    paths = ("", *(".".join(parts[:end]) for end in range(1, len(parts) + 1)))
    return (not rule.platforms or platform in rule.platforms) and any(
        fnmatch.fnmatchcase(path, rule.module) for path in paths
    )


def _dtype_override(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str] | None:
    """The last runtime match overrides all checkpoint preservation rules."""
    for runtime in reversed(table.runtime_dtype):
        if _runtime_matches(runtime, name, platform):
            return runtime.dtype, runtime.value
    for rule in reversed(table.keep_fp32):
        if fnmatch.fnmatchcase(name, rule.pattern) and (not rule.stage_dtypes or stage in rule.stage_dtypes):
            return torch.float32, rule.value
    return None


def value_dtype(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str]:
    """Resolve checkpoint dtype and rounding for both preflight and writes."""
    return _dtype_override(table, name, stage, platform) or (stage, "checkpoint")


def construction_facts(
    model: nn.Module, ctx: StartupContext, declarations: tuple[WeightDeclaration, ...]
) -> StructureFacts:
    """Set meta layout/ties and return catalog identity and no-quantization diagnostics."""
    from ...components import _DECLARATIONS
    from ..loader import StructureFacts, _modules, _sources
    from . import resolve_table

    modules = _modules(model)
    source_owners, _ = _sources(modules, {id(item.module): item for item in declarations})
    paths = {id(module): path for path, module in reversed(tuple(modules.items()))}
    buffers: dict[int, list[tuple[str, nn.Module, str, torch.Tensor]]] = {}
    buffer_specs: dict[tuple[int, str], tuple[torch.dtype, torch.memory_format]] = {}
    for path, module in modules.items():
        for name, tensor in module._buffers.items():
            if tensor is not None:
                full_name = f"{path}.{name}" if path else name
                buffers.setdefault(id(tensor), []).append((full_name, module, name, tensor))
    dtypes: dict[str, torch.dtype] = {}
    identities: dict[str, list[str]] = {}
    violations: list[str] = []
    no_quantization: list[str] = []
    components = _DECLARATIONS.get(model)
    if components is None:
        components = _infer(model)
    for declaration in declarations:
        if declaration.rules is None:
            continue
        table = resolve_table(declaration.rules)
        root = paths[id(declaration.module)]
        subtree = {id(module) for module in declaration.module.modules()}
        carved = {
            id(child)
            for other in declarations
            if other is not declaration and id(other.module) in subtree
            for child in other.module.modules()
        }
        prefix = root + "." if root else ""
        for alias, canonical in table.tied:
            target = _resolve(declaration.module, canonical)
            original = _resolve(declaration.module, alias)
            if (
                not isinstance(target, nn.Parameter)
                or not isinstance(original, nn.Parameter)
                or target.shape != original.shape
                or target.dtype != original.dtype
            ):
                raise ConstructionError("invalid rule parameter tie", where=prefix + alias)
            owner_path, _, key = alias.rpartition(".")
            owner = _resolve(declaration.module, owner_path) if owner_path else declaration.module
            owner._parameters[key] = target
        stage = declaration.stage_dtype
        aliases = dict(table.tied)
        for name, parameter in declaration.module.named_parameters(remove_duplicate=False):
            if source_owners.get(prefix + name) != f"declared:{root}":
                continue
            canonical_name = aliases.get(name, name)
            override = _dtype_override(table, canonical_name, stage, ctx.device.type)
            if parameter.is_floating_point():
                dtypes[prefix + name] = override[0] if override else stage
            if override and override[0] == torch.float32:
                parent_path = name.rpartition(".")[0]
                owner = declaration.module.get_submodule(parent_path)
                method = getattr(owner, "quant_method", None)
                if method is not None:
                    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
                    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

                    if type(method) not in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
                        path = f"{prefix}{parent_path}".rstrip(".")
                        no_quantization.append(path)
                        violations.append(f"{path}: fp32 rule conflicts with {type(method).__qualname__}")
        for path, module in declaration.module.named_modules():
            if id(module) in carved:
                continue
            for name, tensor in module._buffers.items():
                relative = f"{path}.{name}" if path else name
                if tensor is None or not tensor.is_floating_point():
                    continue
                if override := _dtype_override(table, relative, stage, ctx.device.type):
                    buffer_specs[id(module), name] = (override[0], torch.preserve_format)
        for rule in table.memory_format:
            if rule.platforms and ctx.device.type not in rule.platforms:
                continue
            if any(getattr(ctx.od_config, key, None) != value for key, value in rule.config):
                continue
            module_type = resolve_obj_by_qualname(rule.module_type) if rule.module_type else nn.Module
            selected_modules = {
                id(child)
                for name, module in declaration.module.named_modules()
                if fnmatch.fnmatchcase(name, rule.module) and isinstance(module, module_type)
                for child in module.modules()
            }
            memory_format = getattr(torch, rule.format)

            def convert(tensor: torch.Tensor) -> torch.Tensor:
                """Convert parameters here; buffers are validated and converted by alias group."""
                return (
                    tensor.to(memory_format=memory_format)
                    if tensor.ndim in (4, 5) and id(tensor) not in buffers
                    else tensor
                )

            for path, module in declaration.module.named_modules():
                if id(module) not in carved and id(module) in selected_modules:
                    for name, tensor in module._buffers.items():
                        if tensor is not None and tensor.ndim in (4, 5):
                            dtype, _ = buffer_specs.get((id(module), name), (tensor.dtype, torch.preserve_format))
                            buffer_specs[id(module), name] = (dtype, memory_format)
                    module._apply(convert, recurse=False)
        for component in components:
            roots = (component.path,) if isinstance(component.path, str) else component.path
            if any(
                not root or not path or root == path or root.startswith(path + ".") or path.startswith(root + ".")
                for path in roots
            ):
                identities.setdefault(component.name, []).append(table.identity)
    conversions: dict[int, tuple[torch.dtype, torch.memory_format]] = {}
    for identity, entries in buffers.items():
        selected_specs = [
            buffer_specs[id(module), name] for _, module, name, _ in entries if (id(module), name) in buffer_specs
        ]
        if not selected_specs:
            continue
        expected = None
        for path, module, name, tensor in entries:
            dtype, memory_format = buffer_specs.get((id(module), name), (tensor.dtype, torch.preserve_format))
            layout_target = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device="meta").to(
                dtype=dtype, memory_format=memory_format
            )
            layout = (layout_target.dtype, layout_target.stride())
            if expected is not None and layout != expected:
                raise ConstructionError("aliased buffer has conflicting final dtype or layout", where=path)
            expected = layout
        conversions[identity] = selected_specs[0]
    for identity, (dtype, memory_format) in conversions.items():
        replacement = buffers[identity][0][3].to(dtype=dtype, memory_format=memory_format)
        for _, module, name, _ in buffers[identity]:
            module._buffers[name] = replacement
    return StructureFacts(
        final_dtypes=dtypes,
        components={name: ComponentFacts(tuple(dict.fromkeys(values))) for name, values in identities.items()},
        dtype_violations=tuple(violations),
        no_quantization=tuple(dict.fromkeys(no_quantization)),
    )


def configuration(module: nn.Module) -> dict[str, object] | None:
    """Snapshot JSON configuration so config-derived values cannot reuse other bytes."""
    from diffusers import ModelMixin
    from transformers import PretrainedConfig

    config = module.config if isinstance(module, ModelMixin) else vars(module).get("config")
    if config is None:
        return None
    if isinstance(config, PretrainedConfig):
        return config.to_dict()
    if isinstance(config, Mapping):
        return dict(config)
    raise ConstructionError("rule configuration must be JSON mapping data or PretrainedConfig")


def convert_keys(table: RuleTable, tensors: Iterable[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Apply ordered conversions to metadata or lazy tensor wrappers, never payloads."""
    from ..reader import _natural_key

    values: dict[str, torch.Tensor] = {}
    for name, tensor in tensors:
        if not any(regex.search(pattern, name) for pattern in table.ignore_on_load):
            values[name] = tensor
    for rule in table.conversions:
        if rule.kind == "rename":
            renamed: dict[str, torch.Tensor] = {}
            for name, tensor in values.items():
                target = regex.sub(rule.src, rule.dst, name)
                if target in renamed:
                    raise PreflightError("rule conversion produces duplicate key", where=target)
                renamed[target] = tensor
            values = renamed
        else:
            patterns = rule.srcs if rule.kind == "merge" else (rule.src,)
            groups: dict[str, list[list[str]]] = {}
            for index, pattern in enumerate(patterns):
                for name in sorted(values, key=_natural_key):
                    match = regex.fullmatch(pattern, name)
                    if match is None:
                        continue
                    target = match.expand(rule.dst)
                    groups.setdefault(target, [[] for _ in patterns])[index].append(name)
            if not groups:
                raise PreflightError("rule conversion inputs missing", where=rule.dst)
            outputs: dict[str, torch.Tensor] = {}
            for target, buckets in groups.items():
                if any(not bucket for bucket in buckets):
                    raise PreflightError("rule conversion inputs missing", where=target)
                names = [name for bucket in buckets for name in bucket]
                if len(set(names)) != len(names) or any(name not in values for name in names):
                    raise PreflightError("rule conversion consumes an input twice", where=target)
                operands = [values.pop(name) for name in names]
                try:
                    outputs[target] = (
                        torch.cat(operands, dim=rule.dim)
                        if rule.kind == "merge"
                        else torch.stack(operands, dim=rule.dim)
                    )
                except RuntimeError as exc:
                    raise PreflightError(f"invalid rule conversion layout: {exc}", where=target) from exc
            for target, value in outputs.items():
                if target in values:
                    raise PreflightError("rule conversion produces duplicate key", where=target)
                values[target] = value
    for alias, canonical in table.tied:
        if alias in values:
            if canonical not in values:
                values[canonical] = values[alias]
            del values[alias]
    return values


def transform_values(
    table: RuleTable,
    values: dict[str, torch.Tensor],
    device: torch.device,
    meta_targets: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Execute declared final-storage transforms, including device-specific callbacks."""
    from ..reader import lazy_transform

    for rule in table.write_transforms:
        for target in rule.targets:
            if meta_targets is not None and target in meta_targets:
                for source in rule.sources:
                    values.pop(source, None)
                values[target] = meta_targets[target]
                continue
            if rule.kind == "fold_weight_norm":
                if len(rule.sources) != 2 or any(name not in values for name in rule.sources):
                    raise PreflightError("weight norm transform requires g/v sources", where=target)
                g, v = (values.pop(name) for name in rule.sources)
                value = lazy_transform(
                    partial(torch._weight_norm, dim=rule.dim), (v, g), device if rule.on_execution_device else None
                )
            else:
                if target not in values:
                    raise PreflightError("write transform target missing", where=target)
                value = values[target]
                if rule.kind == "transpose":
                    operation = partial(torch.transpose, dim0=rule.dims[0], dim1=rule.dims[1])
                elif rule.kind == "reshape":
                    operation = partial(torch.reshape, shape=rule.shape)
                else:
                    operation = resolve_obj_by_qualname(rule.fn)
                if rule.kind == "custom" or rule.on_execution_device:
                    value = lazy_transform(operation, (value,), device if rule.on_execution_device else None)
                else:
                    value = operation(value)
            values[target] = value
    return values
